import json

import httpx
import pytest

from tourist import travel
from tourist.kb import load_attractions
from tourist.travel import TravelApiError, estimate_seconds, get_travel_times, haversine_m


@pytest.fixture
def kb():
    full = load_attractions()
    return {k: full[k] for k in ["acropolis", "acropolis_museum", "national_garden"]}


@pytest.fixture(autouse=True)
def no_dotenv(monkeypatch):
    monkeypatch.setattr(travel, "load_dotenv", lambda *a, **k: None)  # tests must not pick up the real key
    monkeypatch.delenv("HEIGIT_API_KEY", raising=False)


def matrix(n, value=600.0):
    return [[0.0 if i == j else value for j in range(n)] for i in range(n)]


def client_returning(durations, calls, status=200):
    def handler(request):
        calls.append(json.loads(request.content))
        return httpx.Response(status, json={"durations": durations})
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_haversine_one_degree_of_latitude():
    assert haversine_m(37.0, 23.0, 38.0, 23.0) == pytest.approx(111_195, rel=0.001)


def test_estimate_uses_circuity_and_walking_speed(kb):
    a, b = kb["acropolis"], kb["acropolis_museum"]
    expected = haversine_m(a.lat, a.lon, b.lat, b.lon) * 1.3 / (4.5 * 1000 / 3600)
    assert estimate_seconds(a, b) == pytest.approx(expected)


def test_fetch_success_sends_lon_lat_and_writes_cache(kb, tmp_path):
    calls, path = [], tmp_path / "m.json"
    tt = get_travel_times(kb, client_returning(matrix(3), calls), path, api_key="k")
    assert tt.source == "heigit" and tt.minutes("acropolis", "national_garden") == 10 and tt.minutes("acropolis", "acropolis") == 0
    first = kb["acropolis"]
    assert calls[0]["locations"][0] == [first.lon, first.lat]  # ORS expects [lon, lat]
    assert path.exists() and "openrouteservice" in json.loads(path.read_text())["attribution"]


def test_second_call_uses_the_cache_without_http(kb, tmp_path):
    calls, path = [], tmp_path / "m.json"
    get_travel_times(kb, client_returning(matrix(3), calls), path, api_key="k")
    tt = get_travel_times(kb, client_returning(matrix(3), calls), path, api_key="k")
    assert tt.source == "heigit-cache" and len(calls) == 1


def test_moving_an_attraction_invalidates_the_cache(kb, tmp_path):
    calls, path = [], tmp_path / "m.json"
    get_travel_times(kb, client_returning(matrix(3), calls), path, api_key="k")
    kb["acropolis"] = kb["acropolis"].model_copy(update={"lat": kb["acropolis"].lat + 0.01})
    get_travel_times(kb, client_returning(matrix(3), calls), path, api_key="k")
    assert len(calls) == 2


@pytest.mark.parametrize("status", [429, 500])
def test_api_errors_fall_back_to_estimates_and_are_not_cached(kb, tmp_path, status):
    path = tmp_path / "m.json"
    tt = get_travel_times(kb, client_returning(matrix(3), [], status), path, api_key="k")
    assert tt.source == "estimate" and "routing API failed" in tt.note and tt.is_estimate("acropolis", "national_garden")
    assert tt.minutes("acropolis", "national_garden") > 0 and not path.exists()


def test_missing_key_falls_back_with_a_reason(kb, tmp_path):
    tt = get_travel_times(kb, None, tmp_path / "m.json")
    assert tt.source == "estimate" and "HEIGIT_API_KEY" in tt.note


def test_null_pairs_are_estimated_individually(kb, tmp_path):
    durations = matrix(3)
    durations[0][2] = None
    tt = get_travel_times(kb, client_returning(durations, []), tmp_path / "m.json", api_key="k")
    assert tt.source == "heigit" and tt.is_estimate("acropolis", "national_garden") and not tt.is_estimate("acropolis", "acropolis_museum")


def test_wrong_shape_falls_back(kb, tmp_path):
    tt = get_travel_times(kb, client_returning(matrix(2), []), tmp_path / "m.json", api_key="k")
    assert tt.source == "estimate"


def test_committed_cache_matches_the_current_records():
    kb = load_attractions()
    assert get_travel_times(kb, client=None, api_key=None).source == "heigit-cache"  # demo works offline
