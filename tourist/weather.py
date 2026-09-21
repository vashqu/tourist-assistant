"""Live weather from Open-Meteo, turned into validated data plus condition flags computed by code.

The LLM never sees raw hourly numbers and never decides what counts as "rain" or "heat":
thresholds live in config/weather.yaml, and the flags use the same names as PracticalNote.triggers
so tourist.kb.notes_for() can attach safety notes. If the forecast is missing or stale we raise
WeatherUnavailable instead of guessing. See DECISIONS.md D16.
"""
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx
import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

API_URL = "https://api.open-meteo.com/v1/forecast"
ATHENS = (37.9838, 23.7275)  # city centre; one forecast for the whole city (a known simplification)
TIMEZONE = "Europe/Athens"
THRESHOLDS_PATH = Path(__file__).resolve().parent.parent / "config" / "weather.yaml"
STORM_CODES = {95, 96, 99}  # WMO weather codes: thunderstorm (with hail)


class WeatherUnavailable(Exception):
    """The forecast could not be fetched, parsed, or does not cover the requested time."""


class WeatherThresholds(BaseModel):
    model_config = ConfigDict(extra="forbid")

    hot_apparent_c: float
    cold_apparent_c: float
    rain_probability_pct: float = Field(ge=0, le=100)
    rain_min_mm: float = Field(ge=0)
    strong_wind_kmh: float = Field(gt=0)
    max_snapshot_age_minutes: int = Field(gt=0)


def load_thresholds(path: Path = THRESHOLDS_PATH) -> WeatherThresholds:
    return WeatherThresholds.model_validate(yaml.safe_load(path.read_text()))


class Hour(BaseModel):
    time: datetime  # local Athens time, start of the hour
    temperature_c: float
    apparent_temperature_c: float
    precipitation_probability_pct: float
    precipitation_mm: float
    weather_code: int
    wind_kmh: float
    uv_index: float


class Day(BaseModel):
    day: date
    sunrise: datetime
    sunset: datetime
    temperature_max_c: float
    precipitation_sum_mm: float
    uv_index_max: float


class WeatherSnapshot(BaseModel):
    fetched_at: datetime
    latitude: float
    longitude: float
    hours: list[Hour]
    days: list[Day]
    source: str = "open-meteo"


def _now() -> datetime:
    return datetime.now(ZoneInfo(TIMEZONE)).replace(tzinfo=None)  # naive local time, like the forecast


def request_params(lat: float, lon: float, forecast_days: int) -> dict:
    return {
        "latitude": lat, "longitude": lon, "timezone": TIMEZONE, "forecast_days": forecast_days,
        "hourly": "temperature_2m,apparent_temperature,precipitation_probability,precipitation,"
                  "weather_code,wind_speed_10m,uv_index",
        "daily": "sunrise,sunset,temperature_2m_max,precipitation_sum,uv_index_max",
    }


def parse_open_meteo(payload: dict, fetched_at: datetime, lat: float = ATHENS[0], lon: float = ATHENS[1]) -> WeatherSnapshot:
    """Validate the raw response. Missing or null values fail here rather than becoming 'dry' by default."""
    try:
        h, d = payload["hourly"], payload["daily"]
        hours = [
            Hour(time=h["time"][i], temperature_c=h["temperature_2m"][i],
                 apparent_temperature_c=h["apparent_temperature"][i],
                 precipitation_probability_pct=h["precipitation_probability"][i],
                 precipitation_mm=h["precipitation"][i], weather_code=h["weather_code"][i],
                 wind_kmh=h["wind_speed_10m"][i], uv_index=h["uv_index"][i])
            for i in range(len(h["time"]))
        ]
        days = [
            Day(day=d["time"][i], sunrise=d["sunrise"][i], sunset=d["sunset"][i],
                temperature_max_c=d["temperature_2m_max"][i], precipitation_sum_mm=d["precipitation_sum"][i],
                uv_index_max=d["uv_index_max"][i])
            for i in range(len(d["time"]))
        ]
        return WeatherSnapshot(fetched_at=fetched_at, latitude=lat, longitude=lon, hours=hours, days=days)
    except (KeyError, IndexError, TypeError, ValidationError) as e:
        raise WeatherUnavailable(f"unexpected Open-Meteo response: {e}") from e


def fetch_snapshot(lat: float = ATHENS[0], lon: float = ATHENS[1], forecast_days: int = 4,
                   client: httpx.Client | None = None) -> WeatherSnapshot:
    owns_client = client is None
    client = client or httpx.Client(timeout=10)
    try:
        for attempt in (1, 2):  # one retry for a transient network error
            try:
                response = client.get(API_URL, params=request_params(lat, lon, forecast_days))
                response.raise_for_status()
                payload = response.json()
                break
            except (httpx.HTTPError, ValueError) as e:
                if attempt == 2:
                    raise WeatherUnavailable(f"Open-Meteo request failed: {e}") from e
        return parse_open_meteo(payload, _now(), lat, lon)
    finally:
        if owns_client:
            client.close()


def is_fresh(snapshot: WeatherSnapshot, thresholds: WeatherThresholds, now: datetime | None = None) -> bool:
    return (now or _now()) - snapshot.fetched_at <= timedelta(minutes=thresholds.max_snapshot_age_minutes)


def hour_conditions(hour: Hour, t: WeatherThresholds) -> set[str]:
    """Condition flags for one forecast hour; names match PracticalNote.triggers."""
    flags: set[str] = set()
    if hour.weather_code in STORM_CODES:
        flags |= {"storm", "rain"}
    if hour.precipitation_probability_pct >= t.rain_probability_pct and hour.precipitation_mm >= t.rain_min_mm:
        flags.add("rain")
    if hour.apparent_temperature_c >= t.hot_apparent_c:
        flags.add("heat")
    if hour.apparent_temperature_c <= t.cold_apparent_c:
        flags.add("cold")
    if hour.wind_kmh >= t.strong_wind_kmh:
        flags.add("wind")
    return flags


def _hours_overlapping(snapshot: WeatherSnapshot, start: datetime, end: datetime) -> list[Hour]:
    hours = [h for h in snapshot.hours if h.time < end and h.time + timedelta(hours=1) > start]
    covered = {h.time for h in hours}
    needed = start.replace(minute=0, second=0, microsecond=0)
    while needed < end:  # every hour of the window must exist in the forecast: never assume dry
        if needed not in covered:
            raise WeatherUnavailable(f"forecast does not cover {needed:%Y-%m-%d %H:%M}")
        needed += timedelta(hours=1)
    return hours


def conditions_between(snapshot: WeatherSnapshot, start: datetime, end: datetime, t: WeatherThresholds) -> set[str]:
    flags: set[str] = set()
    for hour in _hours_overlapping(snapshot, start, end):
        flags |= hour_conditions(hour, t)
    return flags


def dry_windows(snapshot: WeatherSnapshot, start: datetime, end: datetime, t: WeatherThresholds) -> list[tuple[datetime, datetime]]:
    """Contiguous stretches inside [start, end) with no rain or storm, for placing outdoor activities."""
    windows: list[tuple[datetime, datetime]] = []
    for hour in _hours_overlapping(snapshot, start, end):
        if "rain" in hour_conditions(hour, t):
            continue
        s, e = max(hour.time, start), min(hour.time + timedelta(hours=1), end)
        if windows and windows[-1][1] == s:
            windows[-1] = (windows[-1][0], e)
        else:
            windows.append((s, e))
    return windows


def sunrise_sunset(snapshot: WeatherSnapshot, day: date) -> tuple[datetime, datetime]:
    """Used for hours_type == 'sunrise_sunset' sites such as the National Garden."""
    for d in snapshot.days:
        if d.day == day:
            return d.sunrise, d.sunset
    raise WeatherUnavailable(f"forecast does not cover {day}")
