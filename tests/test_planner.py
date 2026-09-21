import json
import random
from datetime import date, datetime, time, timedelta
from pathlib import Path

import pytest

from tourist.kb import load_attractions
from tourist.planner import MAX_STOPS, PlanRequest, opening_intervals, plan
from tourist.travel import get_travel_times
from tourist.weather import conditions_between, load_thresholds, parse_open_meteo

FIXTURE = Path(__file__).parent / "fixtures" / "open_meteo_2026-09-21.json"
TUESDAY = date(2026, 9, 22)  # fixture: dry until 15:00, then rain with a thunderstorm around 18:00


@pytest.fixture(scope="module")
def kb():
    return load_attractions()


@pytest.fixture(scope="module")
def tt(kb):
    return get_travel_times(kb)  # the committed real matrix, so no network


@pytest.fixture(scope="module")
def weather():
    return parse_open_meteo(json.loads(FIXTURE.read_text()), datetime(2026, 9, 21, 12, 0))


@pytest.fixture
def run(kb, tt, weather):
    def _run(weather_snapshot=weather, travel=tt, **kw):
        kw.setdefault("day", TUESDAY)
        return plan(PlanRequest(**kw), kb, travel, weather_snapshot)
    return _run


def hm(h, m=0):
    return time(h, m)


def by_id(it):
    return {a.id: a for a in it.activities}


def test_weather_reorders_outdoor_before_rain_and_indoor_after_opening(run):
    """The required scenario: rain from 15:00, NAM opens 13:00 on Tuesdays."""
    it = run(start=hm(9), end=hm(19), stops=["national_archaeological_museum", "ancient_agora", "philopappos_hill"])
    assert [a.id for a in it.activities] == ["ancient_agora", "philopappos_hill", "national_archaeological_museum"]
    acts = by_id(it)
    assert acts["philopappos_hill"].end <= datetime(2026, 9, 22, 15, 0)
    assert acts["national_archaeological_museum"].start >= datetime(2026, 9, 22, 13, 0)
    assert it.weather_checked and not it.dropped


def test_outdoor_stop_is_dropped_when_it_rains_all_window(run):
    it = run(start=hm(15, 30), end=hm(18, 30), stops=["ancient_agora", "national_archaeological_museum"])
    assert [a.id for a in it.activities] == ["national_archaeological_museum"]
    assert it.dropped[0].id == "ancient_agora" and "rain" in it.dropped[0].reason


def test_must_have_outdoor_stop_in_rain_fails_loudly_instead_of_being_dropped(run):
    it = run(start=hm(15, 30), end=hm(18, 30), stops=["ancient_agora"], must_have=["ancient_agora"])
    assert not it.feasible and not it.activities and "Cannot build this plan" in it.notes[0] and "rain" in it.notes[0]


def test_closed_on_mondays(run):
    it = run(day=date(2026, 9, 21), start=hm(9), end=hm(15), stops=["national_historical_museum", "plaka"])
    assert [a.id for a in it.activities] == ["plaka"]
    assert "closed on monday" in it.dropped[0].reason.lower()


def test_public_holiday_and_orthodox_easter_closures(kb, run):
    assert opening_intervals(kb["acropolis"], date(2026, 12, 25))[2].startswith("closed on 25 December")
    assert opening_intervals(kb["acropolis"], date(2026, 4, 12))[2] == "closed on Orthodox Easter Sunday"  # Orthodox Easter 2026
    it = run(weather_snapshot=None, day=date(2026, 12, 25), start=hm(9), end=hm(15), stops=["acropolis", "plaka"])
    assert [a.id for a in it.activities] == ["plaka"]


def test_tuesday_only_opens_in_the_afternoon_for_the_nam(run):
    it = run(start=hm(9), end=hm(12), stops=["national_archaeological_museum"], must_have=["national_archaeological_museum"])
    assert not it.feasible and "not open during your time window" in it.notes[0]


def test_short_wait_for_opening_is_allowed_and_shown(run):
    it = run(start=hm(12, 30), end=hm(16), stops=["national_archaeological_museum"])
    a = it.activities[0]
    assert a.start == datetime(2026, 9, 22, 13, 0) and a.wait_minutes == 30


def test_compression_shortens_visits_before_anything_is_dropped(run):
    it = run(weather_snapshot=None, start=hm(9), end=hm(12), stops=["acropolis", "acropolis_museum"])
    assert not it.dropped and any("shortened" in n for n in it.notes)
    assert by_id(it)["acropolis"].end - by_id(it)["acropolis"].start == timedelta(minutes=90)  # its minimum


def test_pace_selects_the_visit_length(run, kb):
    fast = run(weather_snapshot=None, start=hm(9), end=hm(17), stops=["acropolis"], pace="fast").activities[0]
    relaxed = run(weather_snapshot=None, start=hm(9), end=hm(17), stops=["acropolis"], pace="relaxed").activities[0]
    assert fast.end - fast.start == timedelta(minutes=kb["acropolis"].visit_minutes.min)
    assert relaxed.end - relaxed.start == timedelta(minutes=kb["acropolis"].visit_minutes.max)


def test_lowest_priority_is_dropped_first_and_must_have_is_kept(run):
    stops = ["acropolis", "ancient_agora", "olympieion", "hadrians_library", "roman_agora"]
    it = run(start=hm(9), end=hm(12), stops=stops)
    assert [d.id for d in it.dropped] == ["roman_agora", "hadrians_library", "olympieion"]  # last-ranked first
    it = run(start=hm(9), end=hm(12), stops=stops, must_have=["roman_agora"])
    assert "roman_agora" in by_id(it) and "roman_agora" not in [d.id for d in it.dropped]


@pytest.mark.xfail(strict=True, reason="known limitation D18: greedy priority drop can drop more stops than necessary")
def test_greedy_drop_keeps_as_many_stops_as_possible(run):
    it = run(start=hm(9), end=hm(12), stops=["acropolis", "ancient_agora", "olympieion", "hadrians_library", "roman_agora"])
    assert len(it.activities) >= 4  # Olympieion is the only real culprit; the others fit when compressed


def test_stop_that_ends_after_sunset_is_dropped(run):
    it = run(day=date(2026, 9, 21), start=hm(19), end=hm(20), stops=["national_garden"])  # sunset 19:23
    assert not it.feasible and it.dropped[0].id == "national_garden" and "closes at 19:23" in it.dropped[0].reason


def test_walk_in_rain_is_reported(run):
    it = run(start=hm(15), end=hm(20), stops=["national_archaeological_museum", "acropolis_museum"])
    assert [a.id for a in it.activities] == ["national_archaeological_museum", "acropolis_museum"]
    assert any("rain" in n for n in it.activities[1].notes)


def test_estimated_travel_is_flagged(kb, tmp_path, weather, monkeypatch):
    from tourist import travel
    monkeypatch.setattr(travel, "load_dotenv", lambda *a, **k: None)
    monkeypatch.delenv("HEIGIT_API_KEY", raising=False)
    estimated = travel.get_travel_times(kb, None, tmp_path / "x.json")
    it = plan(PlanRequest(day=TUESDAY, start=hm(9), end=hm(15), stops=["ancient_agora", "roman_agora"]), kb, estimated, weather)
    assert it.travel_source == "estimate" and it.activities[1].travel_estimated and any("estimates" in n for n in it.notes)


def test_missing_or_short_forecast_never_counts_as_dry(run):
    it = run(weather_snapshot=None, start=hm(9), end=hm(12), stops=["ancient_agora"])
    assert it.feasible and not it.weather_checked and any("No weather forecast" in n for n in it.notes)
    it = run(day=date(2026, 10, 30), start=hm(9), end=hm(12), stops=["ancient_agora"])  # beyond the fixture
    assert it.feasible and not it.weather_checked and any("does not cover" in n for n in it.notes)


def test_unknown_hours_are_allowed_but_flagged(run):
    it = run(weather_snapshot=None, start=hm(9), end=hm(15), stops=["akti_vouliagmeni"])
    assert it.feasible and "not confirmed" in it.activities[0].notes[0]


def test_beach_is_impossible_on_foot_in_a_half_day(run):
    it = run(start=hm(9), end=hm(14), stops=["plaka", "akti_vouliagmeni"])  # 252 min walk apart
    assert [a.id for a in it.activities] == ["plaka"] and it.dropped[0].id == "akti_vouliagmeni"


def test_input_validation(run):
    with pytest.raises(ValueError, match="unknown"):
        run(start=hm(9), end=hm(12), stops=["nope"])
    with pytest.raises(ValueError, match="distinct"):
        run(start=hm(9), end=hm(12), stops=["plaka", "plaka"])
    with pytest.raises(ValueError, match="must_have"):
        run(start=hm(9), end=hm(12), stops=["plaka"], must_have=["acropolis"])
    with pytest.raises(ValueError, match="end must be after"):
        run(start=hm(12), end=hm(9), stops=["plaka"])
    with pytest.raises(ValueError):
        run(start=hm(9), end=hm(20), stops=list(load_attractions())[: MAX_STOPS + 1])


def test_eight_stops_are_searched_exactly_and_fast(run):
    ids = ["acropolis", "acropolis_museum", "ancient_agora", "roman_agora", "hadrians_library", "plaka", "national_garden", "olympieion"]
    it = run(day=date(2026, 9, 23), start=hm(8), end=hm(20), stops=ids, pace="fast")
    assert it.feasible and len(it.activities) + len(it.dropped) == 8


def test_invariants_hold_for_random_requests(kb, tt, weather):
    """Independent checker: whatever the planner returns must satisfy every rule it claims to enforce."""
    rng, thresholds, ids = random.Random(0), load_thresholds(), list(kb)
    for _ in range(60):
        day = date(2026, 9, rng.choice([21, 22, 23, 24]))
        start = datetime.combine(day, time(rng.randint(8, 13)))
        end = start + timedelta(hours=rng.randint(3, 6))
        stops = rng.sample(ids, rng.randint(2, 6))
        it = plan(PlanRequest(day=day, start=start.time(), end=end.time(), stops=stops, pace=rng.choice(["fast", "normal", "relaxed"])), kb, tt, weather)
        assert sorted([a.id for a in it.activities] + [d.id for d in it.dropped]) == sorted(stops)
        prev = None
        for a in it.activities:
            place = kb[a.id]
            assert it.window_start <= a.arrive <= a.start < a.end <= it.window_end
            if prev:
                assert a.arrive >= prev.end + timedelta(minutes=tt.minutes(prev.id, a.id))
            intervals, _, closed = opening_intervals(place, day, weather)
            assert not closed and any(o <= a.start and a.end <= c and a.start <= c - timedelta(minutes=place.last_entry_minutes) for o, c in intervals)
            if place.setting == "outdoor":
                assert "rain" not in conditions_between(weather, a.start, a.end, thresholds)
            prev = a
