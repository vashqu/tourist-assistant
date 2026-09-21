"""Walking times between attractions. Travel time is a deterministic tool result: the LLM never estimates it.

One HeiGIT (openrouteservice) matrix call covers every pair of attractions, so results are cached on disk
and the API is only called again when an attraction is added or moves. If the API fails, is rate limited
or has no key, we fall back to straight-line distance x circuity / walking speed and say it is an estimate.
See DECISIONS.md D17.
"""
import hashlib
import json
import math
import os
from datetime import datetime
from pathlib import Path

import httpx
from dotenv import load_dotenv

from tourist.models import Attraction

ROOT = Path(__file__).resolve().parent.parent
API_URL = "https://api.heigit.org/openrouteservice/v2/matrix/foot-walking"
CACHE_PATH = ROOT / "data" / "cache" / "travel_matrix.json"
ATTRIBUTION = "openrouteservice.org | OpenStreetMap contributors"  # required by the API terms
CIRCUITY = 1.3  # street distance / straight-line distance, typical for a city (calibrated in D17)
WALK_KMH = 4.5


class TravelApiError(Exception):
    """The routing API could not give us a usable matrix."""


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 2 * 6_371_000 * math.asin(math.sqrt(a))


def estimate_seconds(a: Attraction, b: Attraction) -> float:
    return haversine_m(a.lat, a.lon, b.lat, b.lon) * CIRCUITY / (WALK_KMH * 1000 / 3600)


class TravelTimes:
    """Walking minutes between attraction ids, plus where the numbers came from."""

    def __init__(self, seconds: dict[str, dict[str, float]], source: str, estimated_pairs: set[tuple[str, str]] | None = None, note: str = ""):
        self.seconds = seconds
        self.source = source  # "heigit" | "heigit-cache" | "estimate"
        self.estimated_pairs = estimated_pairs or set()
        self.note = note

    def minutes(self, a: str, b: str) -> int:
        return 0 if a == b else math.ceil(self.seconds[a][b] / 60)

    def is_estimate(self, a: str, b: str) -> bool:
        return self.source == "estimate" or (a, b) in self.estimated_pairs


def _fingerprint(kb: dict[str, Attraction]) -> str:
    rows = sorted((a.id, round(a.lat, 5), round(a.lon, 5)) for a in kb.values())
    return hashlib.sha1(json.dumps(rows).encode()).hexdigest()


def _fetch_matrix(kb: dict[str, Attraction], client: httpx.Client | None, api_key: str | None) -> list[list[float | None]]:
    load_dotenv(ROOT / ".env")
    api_key = api_key or os.getenv("HEIGIT_API_KEY")
    if not api_key:
        raise TravelApiError("HEIGIT_API_KEY is not set")
    owns_client = client is None
    client = client or httpx.Client(timeout=30)
    try:
        response = client.post(  # ORS wants [lon, lat], not [lat, lon]
            API_URL, headers={"Authorization": api_key},
            json={"locations": [[a.lon, a.lat] for a in kb.values()], "metrics": ["duration"]},
        )
        response.raise_for_status()
        durations = response.json()["durations"]
        if len(durations) != len(kb) or any(len(row) != len(kb) for row in durations):
            raise TravelApiError("matrix has the wrong shape")
        return durations
    except (httpx.HTTPError, ValueError, KeyError) as e:  # includes 429 rate limits and bad JSON
        raise TravelApiError(f"routing API failed: {e}") from e
    finally:
        if owns_client:
            client.close()


def _read_cache(path: Path, fingerprint: str) -> dict | None:
    try:
        cached = json.loads(path.read_text())
        return cached if cached["fingerprint"] == fingerprint else None
    except (OSError, ValueError, KeyError):
        return None  # a missing or corrupt cache just means "fetch again"


def get_travel_times(kb: dict[str, Attraction], client: httpx.Client | None = None,
                     cache_path: Path = CACHE_PATH, api_key: str | None = None) -> TravelTimes:
    fingerprint = _fingerprint(kb)
    if cached := _read_cache(cache_path, fingerprint):
        pairs = {tuple(p) for p in cached["estimated_pairs"]}
        return TravelTimes(cached["seconds"], "heigit-cache", pairs)
    try:
        durations = _fetch_matrix(kb, client, api_key)
    except TravelApiError as e:
        seconds = {a.id: {b.id: estimate_seconds(a, b) for b in kb.values()} for a in kb.values()}
        return TravelTimes(seconds, "estimate", note=str(e))  # estimates are never written to the cache
    ids, estimated = list(kb), set()
    seconds: dict[str, dict[str, float]] = {}
    for i, a in enumerate(ids):
        seconds[a] = {}
        for j, b in enumerate(ids):
            if durations[i][j] is None:  # the API could not route this pair (e.g. an unsnappable point)
                seconds[a][b] = estimate_seconds(kb[a], kb[b])
                estimated.add((a, b))
            else:
                seconds[a][b] = durations[i][j]
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps({
        "fingerprint": fingerprint, "fetched_at": datetime.now().isoformat(timespec="seconds"),
        "attribution": ATTRIBUTION, "seconds": seconds, "estimated_pairs": sorted(estimated),
    }, indent=1))
    return TravelTimes(seconds, "heigit", estimated)
