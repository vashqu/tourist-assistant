import json
from datetime import date, datetime
from pathlib import Path

import httpx
import pytest

from tourist.kb import load_notes, notes_for
from tourist.weather import (WeatherUnavailable, conditions_between, dry_windows, fetch_snapshot, hour_conditions,
                             is_fresh, load_thresholds, parse_open_meteo, sunrise_sunset)

FIXTURE = Path(__file__).parent / "fixtures" / "open_meteo_2026-09-21.json"  # recorded real response
FETCHED = datetime(2026, 9, 21, 12, 0)


def dt(day: str, hhmm: str) -> datetime:
    return datetime.fromisoformat(f"2026-09-{day}T{hhmm}")


@pytest.fixture
def payload() -> dict:
    return json.loads(FIXTURE.read_text())


@pytest.fixture
def snap(payload):
    return parse_open_meteo(payload, FETCHED)


@pytest.fixture
def thresholds():
    return load_thresholds()


def test_fixture_parses(snap):
    assert len(snap.days) == 4 and len(snap.hours) == 96


def test_rain_uses_probability_and_amount(snap, thresholds):
    hour = {h.time: h for h in snap.hours}
    assert "rain" not in hour_conditions(hour[dt("22", "13:00")], thresholds)  # 43% but only 0.1 mm
    assert "rain" in hour_conditions(hour[dt("22", "16:00")], thresholds)  # 45%, 0.6 mm
    assert {"rain", "storm"} <= hour_conditions(hour[dt("22", "18:00")], thresholds)  # thunderstorm code


def test_dry_window_before_afternoon_rain(snap, thresholds):
    assert dry_windows(snap, dt("22", "08:00"), dt("22", "20:00"), thresholds) == [(dt("22", "08:00"), dt("22", "15:00"))]


def test_dry_day_is_one_window(snap, thresholds):
    assert dry_windows(snap, dt("21", "09:00"), dt("21", "18:00"), thresholds) == [(dt("21", "09:00"), dt("21", "18:00"))]


def test_window_is_clipped_to_the_requested_range(snap, thresholds):
    assert dry_windows(snap, dt("22", "09:30"), dt("22", "14:15"), thresholds) == [(dt("22", "09:30"), dt("22", "14:15"))]


def test_thresholds_come_from_config_and_change_the_result(snap, thresholds):
    stricter = thresholds.model_copy(update={"rain_min_mm": 0.05})  # 13:00 (43%, 0.1 mm) now counts as rain
    assert dry_windows(snap, dt("22", "08:00"), dt("22", "20:00"), stricter) == [
        (dt("22", "08:00"), dt("22", "13:00")),
        (dt("22", "14:00"), dt("22", "15:00")),  # 14:00 stays dry: 38% is below the 40% probability threshold
    ]
    hot = thresholds.model_copy(update={"hot_apparent_c": 30})
    assert "heat" in conditions_between(snap, dt("21", "12:00"), dt("21", "15:00"), hot)
    assert "heat" not in conditions_between(snap, dt("21", "12:00"), dt("21", "15:00"), thresholds)


def test_conditions_attach_the_matching_note(snap, thresholds):
    hot = thresholds.model_copy(update={"hot_apparent_c": 30})
    flags = conditions_between(snap, dt("21", "12:00"), dt("21", "15:00"), hot)
    assert [n.id for n in notes_for(flags, load_notes())] == ["heat_safety"]


def test_sunrise_sunset_for_sunrise_sunset_sites(snap):
    assert sunrise_sunset(snap, date(2026, 9, 21)) == (dt("21", "07:11"), dt("21", "19:23"))


def test_forecast_gaps_raise_instead_of_assuming_dry(snap, thresholds):
    with pytest.raises(WeatherUnavailable):
        dry_windows(snap, dt("30", "09:00"), dt("30", "12:00"), thresholds)  # beyond the fetched days
    with pytest.raises(WeatherUnavailable):
        dry_windows(snap, dt("24", "20:00"), dt("25", "02:00"), thresholds)  # window runs past the forecast
    with pytest.raises(WeatherUnavailable):
        sunrise_sunset(snap, date(2026, 10, 30))


def test_snapshots_go_stale(snap, thresholds):
    assert is_fresh(snap, thresholds, now=dt("21", "12:30"))
    assert not is_fresh(snap, thresholds, now=dt("21", "13:30"))


def test_null_values_are_rejected_not_treated_as_dry(payload):
    payload["hourly"]["precipitation"][5] = None
    with pytest.raises(WeatherUnavailable):
        parse_open_meteo(payload, FETCHED)


def test_missing_sections_are_rejected():
    with pytest.raises(WeatherUnavailable):
        parse_open_meteo({"hourly": {}}, FETCHED)


def _client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_fetch_success(payload):
    snap = fetch_snapshot(client=_client(lambda request: httpx.Response(200, json=payload)))
    assert len(snap.days) == 4


def test_fetch_retries_once_on_a_network_error(payload):
    calls = []

    def handler(request):
        calls.append(1)
        if len(calls) == 1:
            raise httpx.ConnectError("boom")
        return httpx.Response(200, json=payload)

    assert len(fetch_snapshot(client=_client(handler)).days) == 4 and len(calls) == 2


@pytest.mark.parametrize("handler", [
    lambda request: httpx.Response(500),
    lambda request: httpx.Response(200, text="<html>not json</html>"),
    lambda request: (_ for _ in ()).throw(httpx.ConnectTimeout("slow")),
])
def test_fetch_failures_raise_weather_unavailable(handler):
    with pytest.raises(WeatherUnavailable):
        fetch_snapshot(client=_client(handler))
