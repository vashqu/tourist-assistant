import json
import random
from datetime import date, datetime, time
from pathlib import Path

import pytest

from tourist import retrieval
from tourist.kb import load_attractions
from tourist.planner import format_itinerary
from tourist.proposer import _eligible, _why, apply_proposal, build_plan, propose
from tourist.state import SessionState, Slot, Window
from tourist.travel import get_travel_times
from tourist.weather import conditions_between, load_thresholds, parse_open_meteo

FIXTURE = Path(__file__).parent / "fixtures" / "open_meteo_2026-09-21.json"
NOW = datetime(2026, 9, 21, 15, 7)
TUESDAY = date(2026, 9, 22)  # dry until 15:00, then rain and a thunderstorm around 18:00


@pytest.fixture(scope="module")
def kb():
    return load_attractions()


@pytest.fixture(scope="module")
def tt(kb):
    return get_travel_times(kb)


@pytest.fixture(scope="module")
def weather():
    return parse_open_meteo(json.loads(FIXTURE.read_text()), datetime(2026, 9, 21, 12, 0))


@pytest.fixture(scope="module")
def index(kb, tmp_path_factory):
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(retrieval, "CHROMA_DIR", tmp_path_factory.mktemp("chroma"))
        retrieval.build_index(kb)
        yield retrieval.retrieve


def state(day=TUESDAY, start=None, end=None, minutes=None, **kw) -> SessionState:
    return SessionState(window=Window(day=day, start=start, end=end, duration_minutes=minutes), **kw)


def ids(built):
    return [a.id for a in built.itinerary.activities]


# ---- hard filters ----

def test_excluded_types_places_and_the_existing_plan_are_never_proposed(kb, tt, index):
    s = state(minutes=600, excluded_types=["museum"], excluded_places=["acropolis"], plan_stops=["ancient_agora"])
    p = propose(s.model_copy(update={"plan_stops": []}), kb, index, tt, 600)
    assert p.stops and all(kb[i].type != "museum" and i != "acropolis" for i in p.stops)
    assert "ancient_agora" not in propose(s, kb, index, tt, 600).stops  # a place already in the plan is not proposed again


def test_wheelchair_only_ever_gets_full_access_places(kb, tt, index, weather):
    built = build_plan(state(minutes=480, mobility="wheelchair"), kb, index, tt, weather, NOW)
    assert built.state.plan_stops and all(kb[i].accessibility == "full" for i in built.state.plan_stops)


def test_wheelchair_filter_is_never_relaxed_even_when_the_user_wants_a_beach(kb, tt, index, weather):
    built = build_plan(state(minutes=480, mobility="wheelchair", wanted_types=["beach"]), kb, index, tt, weather, NOW)
    assert all(kb[i].accessibility == "full" for i in built.state.plan_stops)  # the beach has unknown access
    assert any("could not find a beach place" in n for n in built.notes)  # said out loud; access was never relaxed to get one


def test_limited_walking_excludes_only_places_with_no_access(kb):
    s = state(minutes=600, mobility="limited_walking")
    for level, allowed in (("none", False), ("partial", True), ("unknown", True), ("full", True)):
        assert _eligible(s, kb["plaka"].model_copy(update={"accessibility": level}), None, set(), set()) is allowed, level


def test_wheelchair_allows_full_access_only(kb):
    s = state(minutes=600, mobility="wheelchair")
    for level, allowed in (("none", False), ("unknown", False), ("partial", False), ("full", True)):
        assert _eligible(s, kb["plaka"].model_copy(update={"accessibility": level}), None, set(), set()) is allowed, level


@pytest.mark.parametrize("requested", [False, True])
def test_named_or_current_non_full_access_stop_gets_an_explicit_warning(kb, tt, weather, requested):
    stops = ["acropolis"]
    s = state(day=date(2026, 9, 23), start=time(9), end=time(13), mobility="wheelchair", plan_stops=stops,
              requested_stops=stops if requested else [])
    built = build_plan(s, kb, None, tt, weather, NOW)
    assert "acropolis" in built.state.plan_stops  # an explicit/current stop is allowed, but never silently
    warning = next(n for n in built.notes if n.startswith("Accessibility warning for Acropolis"))
    assert "recorded as partial" in warning and "Confirm access" in warning


def test_fixed_event_only_places_are_not_automatic_candidates(kb):
    guard = kb["changing_of_the_guard"]
    assert guard.scheduled_events
    assert not _eligible(state(minutes=480), guard, None, set(), set())


def test_price_ceiling_is_a_hard_filter(kb, tt, index, weather):
    built = build_plan(state(minutes=480, max_price_tier="free"), kb, index, tt, weather, NOW)
    assert built.state.plan_stops and all(kb[i].price_verified and kb[i].price_tier == "free" for i in built.state.plan_stops)


@pytest.mark.parametrize("ceiling", ["free", "low", "medium", "high"])
def test_an_unverified_editorial_tier_never_satisfies_a_hard_price_ceiling(kb, ceiling):
    lycabettus = kb["lycabettus_hill"]
    assert lycabettus.price_tier == "free" and not lycabettus.price_verified
    assert not _eligible(state(minutes=480, max_price_tier=ceiling), lycabettus, None, set(), set())


def test_a_current_unverified_stop_is_removed_and_explained_under_a_hard_budget(kb, tt, index, weather):
    built = build_plan(state(minutes=480, plan_stops=["lycabettus_hill"], requested_stops=["lycabettus_hill"],
                             max_price_tier="free"), kb, index, tt, weather, NOW)
    assert "lycabettus_hill" not in built.state.plan_stops and "lycabettus_hill" not in built.state.requested_stops
    assert all(kb[pid].price_verified and kb[pid].price_tier == "free" for pid in built.state.plan_stops)
    assert any("ticket price is unverified" in note for note in built.notes)


def test_an_event_only_request_is_remembered_but_not_left_as_an_active_plan(kb, tt, weather):
    built = build_plan(state(minutes=180, plan_stops=["changing_of_the_guard"],
                             requested_stops=["changing_of_the_guard"]), kb, None, tt, weather, NOW)
    assert built.itinerary is None and built.state.plan_stops == []
    assert built.state.requested_stops == ["changing_of_the_guard"]
    assert any("fixed event times" in note for note in built.notes)


def test_children_exclude_places_that_are_not_child_friendly(kb, tt, index):
    changed = {**kb, "acropolis": kb["acropolis"].model_copy(update={"child_friendly": False})}
    assert "acropolis" not in propose(state(minutes=600, with_children=True), changed, index, tt, 600).stops
    assert "acropolis" in propose(state(minutes=600), changed, index, tt, 600).stops


def test_excluded_interest_words_match_tags_and_types(kb, tt, index):
    p = propose(state(minutes=900, excluded_interests=["park", "Viewpoint"]), kb, index, tt, 900)
    assert p.stops and all("park" not in kb[i].tags and kb[i].type not in ("park", "viewpoint") for i in p.stops)


def test_setting_preference_and_its_relaxation_are_reported(kb, tt, index):
    only_indoor = propose(state(minutes=600, setting_preference="indoor"), kb, index, tt, 600)
    assert only_indoor.stops and all(kb[i].setting == "indoor" for i in only_indoor.stops)
    impossible = propose(state(minutes=600, setting_preference="indoor", excluded_types=["museum"]), kb, index, tt, 600)
    assert impossible.stops and any("loosened" in n for n in impossible.notes)  # no indoor non-museum exists, so the preference was loosened


def test_nothing_left_is_reported_not_invented(kb, tt, index, weather):
    s = state(minutes=300, excluded_types=["museum", "monument", "park", "viewpoint", "neighbourhood", "food", "beach", "other"])
    built = build_plan(s, kb, index, tt, weather, NOW)
    assert built.itinerary is None and any("could not find" in n for n in built.notes)


# ---- ranking ----

def test_interests_steer_the_choice(kb, tt, index):
    p = propose(state(minutes=300, interests=["ancient history"]), kb, index, tt, 300)
    assert len(p.stops) >= 3 and all("history" in kb[i].tags for i in p.stops[:3])


def test_with_no_interests_headline_sights_come_first(kb, tt, index):
    p = propose(state(minutes=300), kb, index, tt, 300)
    assert kb[p.stops[0]].importance == 3


def test_walking_distance_keeps_the_plan_geographically_coherent(kb, tt, index):
    p = propose(state(minutes=900), kb, index, tt, 900, pace="fast")
    assert len(p.stops) >= 5 and "akti_vouliagmeni" not in p.stops  # 4 hours away on foot
    assert all(min(tt.minutes(a, b) for b in p.stops if b != a) <= 30 for a in p.stops)  # everything has a near neighbour


def test_reasons_are_recorded_for_the_answer_writer(kb, tt, index):
    p = propose(state(minutes=300, with_children=True), kb, index, tt, 300)
    assert all(p.reasons[i] for i in p.stops) and any("child-friendly" in r for i in p.stops for r in p.reasons[i])


def test_reasons_do_not_present_an_unverified_editorial_price_as_fact(kb):
    reasons = _why(SessionState(), kb["lycabettus_hill"], None, kb)
    assert "outdoor, price unverified" in reasons and "outdoor, free price" not in reasons


def test_a_failing_retriever_degrades_to_importance_ranking(kb, tt):
    def broken(*args):
        raise RuntimeError("index unavailable")
    p = propose(state(minutes=300, interests=["history"]), kb, broken, tt, 300)
    assert p.stops and any("unavailable" in n for n in p.notes)
    assert propose(state(minutes=300), kb, None, tt, 300).stops  # no retriever at all is fine too


def test_propose_does_not_mutate_the_state(kb, tt, index):
    s = state(minutes=300)
    before = s.model_dump()
    propose(s, kb, index, tt, 300)
    assert s.model_dump() == before


# ---- slots ----

def test_replace_with_indoor_fills_the_slot_with_an_indoor_place(kb, tt, index):
    s = state(minutes=300, plan_stops=["ancient_agora"], open_slots=[Slot(replaces="plaka", setting="indoor")])
    p = propose(s, kb, index, tt, 300)
    assert len(p.stops) == 1 and kb[p.stops[0]].setting == "indoor" and p.stops[0] != "plaka"
    apply_proposal(s, p)
    assert s.open_slots == [] and s.plan_stops[0] == "ancient_agora" and len(s.plan_stops) == 2


def test_two_identical_slots_are_two_different_gaps(kb, tt, index):
    s = state(minutes=300, plan_stops=["plaka"], open_slots=[Slot(replaces="x"), Slot(replaces="x")])
    p = propose(s, kb, index, tt, 300)
    assert len(set(p.stops)) == 2
    apply_proposal(s, p)
    assert s.open_slots == []


def test_a_slot_that_cannot_be_filled_stays_open_with_an_honest_note(kb, tt, index):
    s = state(minutes=300, plan_stops=["ancient_agora"], excluded_types=["museum"],
              open_slots=[Slot(replaces="plaka", setting="indoor")])  # the only indoor places are museums
    p = propose(s, kb, index, tt, 300)
    assert p.stops == [] and p.unfilled == s.open_slots and any("gap stays open" in n for n in p.notes)


# ---- build_plan: proposer + planner together ----

def test_continuity_example_end_to_end(kb, tt, index, weather):
    """5 h tomorrow, 'no museum', a 10-year-old: the rest of the plan is preserved and nothing in it is a museum."""
    s = state(minutes=300, plan_stops=["ancient_agora", "plaka"], excluded_types=["museum"], with_children=True,
              children_ages=[10], open_slots=[Slot(replaces="acropolis_museum")])
    built = build_plan(s, kb, index, tt, weather, NOW)
    assert built.itinerary.feasible and "ancient_agora" in ids(built) and "plaka" in ids(built)
    assert all(kb[i].type != "museum" for i in ids(built)) and built.state.open_slots == []
    assert built.state.plan_stops == ids(built) and built.state.last_listed == ids(built)  # what is shown is what the state holds


def test_weather_puts_outdoor_before_the_rain_and_indoor_after(kb, tt, index, weather):
    built = build_plan(state(start=time(12), end=time(18)), kb, index, tt, weather, NOW)
    thresholds = load_thresholds()
    assert built.itinerary.feasible and built.itinerary.weather_status == "checked"
    for a in built.itinerary.activities:
        if a.setting == "outdoor":
            assert "rain" not in conditions_between(weather, a.start, a.end, thresholds)
    assert any(a.setting == "indoor" and a.start >= datetime(2026, 9, 22, 15, 0) for a in built.itinerary.activities)
    nam = [a for a in built.itinerary.activities if a.id == "national_archaeological_museum"]
    assert not nam or nam[0].start >= datetime(2026, 9, 22, 13, 0)  # it only opens at 13:00 on Tuesdays


def test_gaps_left_by_rain_are_filled_with_indoor_places(kb, tt, index, weather):
    s = state(start=time(15, 30), end=time(18, 30), plan_stops=["ancient_agora", "olympieion"])  # raining throughout
    built = build_plan(s, kb, index, tt, weather, NOW)
    assert built.itinerary.feasible and not {"ancient_agora", "olympieion"} & set(ids(built))
    assert all(kb[i].setting == "indoor" for i in ids(built)) and any("rain" in n for n in built.notes)


def test_a_users_own_list_is_never_padded(kb, tt, index, weather):
    built = build_plan(state(minutes=480, plan_stops=["ancient_agora"]), kb, index, tt, weather, NOW)
    assert ids(built) == ["ancient_agora"] and not any("added" in n for n in built.notes)


def test_a_fresh_plan_uses_the_time_it_has_without_squeezing_visits(kb, tt, index, weather):
    built = build_plan(state(minutes=300, interests=["ancient history"]), kb, index, tt, weather, NOW)
    it = built.itinerary
    assert len(it.activities) >= 4 and not any("shortened" in n for n in it.notes)
    assert (it.window_end - it.activities[-1].end).total_seconds() / 60 < 60


def test_must_have_that_cannot_be_planned_fails_loudly_and_leaves_the_state_alone(kb, tt, index, weather):
    s = state(start=time(15, 30), end=time(18, 30), plan_stops=["ancient_agora"], must_have=["ancient_agora"])
    built = build_plan(s, kb, index, tt, weather, NOW)
    assert not built.itinerary.feasible and built.state.plan_stops == ["ancient_agora"] and built.state.must_have == ["ancient_agora"]


def test_missing_time_information_asks_instead_of_planning(kb, tt, index, weather):
    built = build_plan(SessionState(plan_stops=["plaka"]), kb, index, tt, weather, NOW)
    assert built.clarification.kind == "missing_time" and built.itinerary is None


def test_no_forecast_still_gives_an_unverified_plan(kb, tt, index):
    built = build_plan(state(minutes=300), kb, index, tt, None, NOW)
    assert built.itinerary.feasible and built.itinerary.weather_status == "unverified"


def test_the_input_state_is_not_modified_by_build_plan(kb, tt, index, weather):
    s = state(minutes=300)
    before = s.model_dump()
    build_plan(s, kb, index, tt, weather, NOW)
    assert s.model_dump() == before


# ---- invariant: whatever the proposer chose, every stop satisfies every hard filter ----

def test_every_planned_stop_respects_the_hard_filters_for_random_requests(kb, tt, index, weather):
    rng = random.Random(3)
    for _ in range(40):
        s = state(day=date(2026, 9, rng.choice([21, 22, 23, 24])), start=time(rng.randint(8, 12)), end=time(rng.randint(15, 20)),
                  excluded_types=rng.sample(["museum", "monument", "park", "food"], rng.randint(0, 2)),
                  max_price_tier=rng.choice([None, "free", "low", "medium"]),
                  mobility=rng.choice([None, None, "wheelchair", "limited_walking"]),
                  with_children=rng.choice([None, True]),
                  interests=rng.sample(["history", "food", "views", "architecture"], rng.randint(0, 2)),
                  setting_preference=rng.choice([None, None, "indoor", "outdoor"]))
        built = build_plan(s, kb, index, tt, weather, NOW)
        for pid in built.state.plan_stops:
            # setting/wanted_types may be relaxed (with a note); nothing else may
            check = s.model_copy(update={"setting_preference": None, "wanted_types": []})
            assert _eligible(check, kb[pid], None, set(), set()), f"{pid} violates a hard filter for {s.model_dump(exclude_defaults=True)}"



# ---- wanted types in a plan mean "at least one of each", not a filter ----

WED = date(2026, 9, 23)  # dry all day in the fixture


def wed(**kw):
    return state(day=WED, start=time(10), end=time(19), **kw)


def test_important_sites_and_a_place_to_eat_gives_one_of_each_including_a_headline_monument(kb, tt, index, weather):
    """Live: wanted types [monument, museum, food] produced 7 stops without the Acropolis."""
    built = build_plan(wed(wanted_types=["monument", "museum", "food"]), kb, index, tt, weather, NOW)
    types = [kb[i].type for i in built.state.plan_stops]
    assert {"monument", "museum", "food"} <= set(types)
    assert any(kb[i].type == "monument" and kb[i].importance == 3 for i in built.state.plan_stops)  # a headline site, not only museums
    assert len(built.state.plan_stops) >= 5


def test_the_other_stops_are_not_restricted_to_the_wanted_types(kb, tt, index, weather):
    built = build_plan(wed(wanted_types=["food"]), kb, index, tt, weather, NOW)
    types = {kb[i].type for i in built.state.plan_stops}
    assert "food" in types and len(types) >= 3  # one food place, and the rest is the usual plan


def test_type_words_never_enter_the_retrieval_query_of_a_plan(kb, tt):
    queries = []

    def spy(terms, k, where):
        queries.append(terms)
        return []
    propose(state(minutes=300, wanted_types=["monument", "food"]), kb, spy, tt, 300)
    assert queries == []  # no interests, so no interest query: the type words are structural
    propose(state(minutes=300, wanted_types=["monument"], interests=["history"]), kb, spy, tt, 300)
    assert queries and all("monument" not in q and "history" in q for q in queries)


def test_a_type_that_cannot_be_fitted_is_reported_not_dropped_silently(kb, tt, index, weather):
    built = build_plan(state(day=WED, start=time(10), end=time(15), wanted_types=["beach"]), kb, index, tt, weather, NOW)
    assert "akti_vouliagmeni" not in built.state.plan_stops and built.state.plan_stops  # a normal plan, not a beach-only trip
    assert any("could not find a beach place" in n or "could not fit a beach place" in n for n in built.notes)


def test_suggestions_still_filter_by_type(kb, tt, index):
    from tourist.proposer import suggest
    ids, _, _ = suggest(SessionState(wanted_types=["viewpoint"]), kb, index, tt, "viewpoint", n=5)
    assert ids and all(kb[i].type == "viewpoint" for i in ids)


def test_asking_for_a_kind_of_place_later_adds_one_to_an_existing_plan(kb, tt, index, weather):
    s = wed(plan_stops=["ancient_agora", "roman_agora"], wanted_types=["museum"])
    built = build_plan(s, kb, index, tt, weather, NOW, ensure_types=["museum"])  # the museum was asked for in THIS message
    assert any(kb[i].type == "museum" for i in built.state.plan_stops)
    assert {"ancient_agora", "roman_agora"} <= set(built.state.plan_stops)  # the rest is preserved
    assert any("You asked for a museum place, so I added" in n for n in built.notes)


def test_a_wanted_type_from_an_earlier_question_does_not_change_a_later_plan(kb, tt, index, weather):
    s = wed(plan_stops=["ancient_agora", "roman_agora"], wanted_types=["viewpoint"])  # left over from "where is a free viewpoint?"
    built = build_plan(s, kb, index, tt, weather, NOW)
    assert not any(kb[i].type == "viewpoint" for i in built.state.plan_stops)
