"""Deterministic text for everything that must be exact: timetable, hours, prices, forecast, sources.
No language model touches these strings (DECISIONS.md D22)."""
from datetime import date, datetime, time, timedelta

from tourist.models import Attraction
from tourist.planner import Itinerary, opening_intervals
from tourist.weather import (Hour, WeatherSnapshot, WeatherThresholds, WeatherUnavailable, hour_conditions, sunrise_sunset)

ROUTING_ATTRIBUTION = "walking times: openrouteservice.org | OpenStreetMap contributors"
WEATHER_ATTRIBUTION = "weather: Open-Meteo"


def fmt_day(d: date) -> str:
    return f"{d:%A} {d.day} {d:%B}"


def render_plan(it: Itinerary) -> str:
    lines = [f"Your plan for {fmt_day(it.day)}:"] if it.activities else []
    prev_end = None
    for a in it.activities:
        if a.travel_minutes and prev_end:
            lines.append(f"      walk {a.travel_minutes} min{' (estimate)' if a.travel_estimated else ''}")
        if a.wait_minutes:
            lines.append(f"      wait {a.wait_minutes} min for it to open")
        lines.append(f"  {a.start:%H:%M}-{a.end:%H:%M}  {a.name} ({a.setting})")
        lines += [f"      - {n}" for n in a.notes]
        prev_end = a.end
    if it.dropped:
        lines.append("Left out:")
        lines += [f"  - {d.name}: {d.reason}" for d in it.dropped]
    return "\n".join(lines)


def render_suggestions(ids: list[str], kb: dict[str, Attraction]) -> str:
    return "\n".join(f"  {i}. {kb[p].name}: {kb[p].summary} ({kb[p].setting}, {kb[p].price_tier} price)" for i, p in enumerate(ids, 1))


def _clock(intervals: list[tuple[datetime, datetime]]) -> str:
    return ", ".join(f"{o:%H:%M}-{c:%H:%M}" for o, c in intervals)


def render_place_facts(a: Attraction, day: date, at: time | None, weather: WeatherSnapshot | None) -> str:
    """At-a-glance practical facts for one place on one day, from the validated record."""
    intervals, unconfirmed, closed = opening_intervals(a, day, weather)
    if closed:
        hours = f"closed on {fmt_day(day)} ({closed})"
    elif a.hours_type == "always_open":
        hours = "a public place, always accessible"
    elif unconfirmed:
        hours = "opening hours are not confirmed"
    else:
        hours = f"open {_clock(intervals)} on {fmt_day(day)}" + (f" (last entry {a.last_entry_minutes} min before closing)" if a.last_entry_minutes else "")
        if at is not None:
            when = datetime.combine(day, at)
            open_then = any(o <= when <= c - timedelta(minutes=a.last_entry_minutes) for o, c in intervals)
            hours += f"; at {at:%H:%M} it is {'open' if open_then else 'closed or too late to enter'}"
    cost = a.cost_note.replace("as of last_verified", f"as of {a.last_verified}" if a.last_verified else "not verified")
    lines = [f"{a.name}: {hours}.", f"  Price: {cost}", f"  Access: {a.accessibility} - {a.accessibility_note}"]
    if a.hours_note:
        lines.append(f"  Note: {a.hours_note}")
    if a.requires_booking:
        lines.append("  Booking: needed" + (f" ({a.booking_url})" if a.booking_url and a.verified else ""))
    for e in a.scheduled_events:
        lines.append(f"  Event: {e.note} ({', '.join(e.days)} from {e.start}" + (f", every {e.repeat_every_minutes} min" if e.repeat_every_minutes else "") + ")")
    lines.append(f"  Information last verified {a.last_verified}." if a.verified and a.last_verified else "  This information is NOT verified.")
    return "\n".join(lines)


def _ranges(hours: list[Hour]) -> str:
    out, start, prev = [], None, None
    for h in hours:
        if start is None:
            start = h.time
        elif h.time != prev + timedelta(hours=1):
            out.append((start, prev + timedelta(hours=1)))
            start = h.time
        prev = h.time
    if start is not None:
        out.append((start, prev + timedelta(hours=1)))
    return ", ".join(f"{s:%H:%M}-{e:%H:%M}" for s, e in out)


def forecast_summary(snap: WeatherSnapshot, day: date, start: time, end: time, t: WeatherThresholds) -> tuple[str, set[str]]:
    """(text, condition flags) for [start, end) on `day`. Raises WeatherUnavailable if the forecast does not cover it."""
    lo, hi = datetime.combine(day, start), datetime.combine(day, end)
    hours = [h for h in snap.hours if h.time < hi and h.time + timedelta(hours=1) > lo]
    if not hours or not any(d.day == day for d in snap.days):
        raise WeatherUnavailable(f"forecast does not cover {day}")
    flags = set().union(*(hour_conditions(h, t) for h in hours))
    sunrise, sunset = sunrise_sunset(snap, day)
    parts = [f"{min(h.temperature_c for h in hours):.0f}-{max(h.temperature_c for h in hours):.0f} C (feels like up to {max(h.apparent_temperature_c for h in hours):.0f} C)"]
    for flag, label in (("rain", "rain"), ("storm", "thunderstorm"), ("heat", "extreme heat"), ("wind", "strong wind"), ("cold", "cold")):
        chosen = [h for h in hours if flag in hour_conditions(h, t)]
        if chosen:
            parts.append(f"{label} expected {_ranges(chosen)}")
    if not flags:
        parts.append("no rain, storm, heat or strong wind expected")
    parts.append(f"sunrise {sunrise:%H:%M}, sunset {sunset:%H:%M}")
    return f"Forecast for {fmt_day(day)}, {start:%H:%M}-{end:%H:%M}: " + "; ".join(parts) + ".", flags


def sources_footer(places: list[Attraction], used_weather: bool, used_routing: bool, notes_sources: list[str] | None = None) -> str:
    items = [f"{a.name} ({a.source_url})" for a in places if a.source_url]
    items += notes_sources or []
    if used_weather:
        items.append(WEATHER_ATTRIBUTION)
    if used_routing:
        items.append(ROUTING_ATTRIBUTION)
    return "Sources: " + "; ".join(items) if items else ""
