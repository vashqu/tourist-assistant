"""Itinerary planner. The LLM only proposes a ranked list of attraction ids; this module builds every time,
checks every constraint and repairs the plan. Nothing here calls an LLM. See DECISIONS.md D18.

Search: depth-first over orderings with pruning (exact, so it always finds the best feasible ordering; 8 stops max).
Repair: (1) drop stops that can never fit (closed, no dry window, outside the window) unless must-have;
(2) search at the requested pace; (3) search with every visit shortened to its minimum; (4) drop the
lowest-priority non-must-have stop and start again. "Reorder" is inside every search.
"""
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from typing import Literal

from dateutil.easter import EASTER_ORTHODOX, easter
from pydantic import BaseModel

from tourist.models import WEEKDAYS, Attraction
from tourist.travel import TravelTimes
from tourist.weather import (WeatherSnapshot, WeatherThresholds, WeatherUnavailable, conditions_between,
                             load_thresholds, sunrise_sunset)

MAX_STOPS = 8  # depth-first search stays instant at this size
MAX_WAIT_MINUTES = 60  # arriving early and waiting for opening is fine, up to this long
GRID_MINUTES = 15  # step used when asking "could this stop fit at any time in the window?"


class PlanRequest(BaseModel):
    day: date
    start: time
    end: time
    stops: list[str]  # attraction ids proposed by the LLM, ranked by importance (last is dropped first)
    must_have: list[str] = []  # never dropped silently
    pace: Literal["fast", "normal", "relaxed"] = "normal"  # fast = min visit, normal = typical, relaxed = max


class Activity(BaseModel):
    id: str
    name: str
    setting: str
    arrive: datetime
    start: datetime
    end: datetime
    travel_minutes: int
    travel_estimated: bool
    wait_minutes: int
    notes: list[str] = []


class Dropped(BaseModel):
    id: str
    name: str
    reason: str


class Itinerary(BaseModel):
    day: date
    window_start: datetime
    window_end: datetime
    activities: list[Activity]
    dropped: list[Dropped]
    notes: list[str]
    feasible: bool
    travel_source: str
    weather_checked: bool


@dataclass
class _Placed:
    id: str
    arrive: datetime
    start: datetime
    end: datetime
    travel: int
    wait: int


class _Ctx:
    def __init__(self, req: PlanRequest, kb: dict[str, Attraction], travel: TravelTimes,
                 weather: WeatherSnapshot | None, thresholds: WeatherThresholds):
        self.kb, self.travel, self.weather, self.thresholds, self.day = kb, travel, weather, thresholds, req.day
        self.window_start = datetime.combine(req.day, req.start)
        self.window_end = datetime.combine(req.day, req.end)
        self._hours: dict[str, tuple] = {}

    def hours(self, a: Attraction):
        if a.id not in self._hours:
            self._hours[a.id] = opening_intervals(a, self.day, self.weather)
        return self._hours[a.id]


def _at(day: date, hhmm: str) -> datetime:
    return datetime.combine(day, time(int(hhmm[:2]), int(hhmm[3:])))


def opening_intervals(a: Attraction, day: date, weather: WeatherSnapshot | None = None
                      ) -> tuple[list[tuple[datetime, datetime]], str | None, str | None]:
    """(open intervals that day, 'unconfirmed' note or None, reason it is closed or None)."""
    if f"{day:%m-%d}" in a.closed_dates:
        return [], None, f"closed on {day:%d %B} (public holiday)"
    if "orthodox_easter_sunday" in a.closed_movable and day == easter(day.year, EASTER_ORTHODOX):
        return [], None, "closed on Orthodox Easter Sunday"
    whole_day = [(datetime.combine(day, time.min), datetime.combine(day, time.min) + timedelta(days=1))]
    if a.hours_type == "fixed":
        period = next(p for p in a.hours_periods if p.contains(day))  # the model guarantees exactly one
        intervals = period.hours[WEEKDAYS[day.weekday()]]
        if not intervals:
            return [], None, f"closed on {day:%A}s"
        return [(_at(day, s), _at(day, e)) for s, e in intervals], None, None
    if a.hours_type == "sunrise_sunset":
        try:
            assert weather is not None
            return [sunrise_sunset(weather, day)], None, None
        except (WeatherUnavailable, AssertionError):
            return whole_day, "opening hours (sunrise to sunset) could not be confirmed", None
    if a.hours_type == "unknown":
        return whole_day, "opening hours are not confirmed; check before you go", None
    return whole_day, None, None  # always_open


def _weather_block(a: Attraction, start: datetime, end: datetime, ctx: _Ctx) -> tuple[str | None, bool]:
    """(reason the visit is blocked by weather or None, whether the forecast could be checked)."""
    if ctx.weather is None:
        return None, False
    try:
        flags = conditions_between(ctx.weather, start, end, ctx.thresholds)
    except WeatherUnavailable:
        return None, False
    if a.setting == "outdoor" and "rain" in flags:
        return "rain is forecast during the visit", True
    if a.heat_sensitive and "heat" in flags:
        return "extreme heat is forecast during the visit", True
    return None, True


def _place(a: Attraction, arrive: datetime, minutes: int, ctx: _Ctx, weather: bool = True) -> tuple[datetime, datetime] | str:
    """Earliest legal (start, end) for a visit arriving at `arrive`, or the reason there is none."""
    intervals, _, closed = ctx.hours(a)
    if not intervals:
        return closed or "closed"
    reason = "not open in the time available"
    for open_, close in intervals:
        start = max(arrive, open_)
        end = start + timedelta(minutes=minutes)
        if start - arrive > timedelta(minutes=MAX_WAIT_MINUTES):
            reason = f"would have to wait for it to open at {open_:%H:%M}"
        elif start > close - timedelta(minutes=a.last_entry_minutes) or end > close:
            reason = f"does not fit before it closes at {close:%H:%M}"
        elif end > ctx.window_end:
            reason = "does not fit in your time window"
        elif weather and (blocked := _weather_block(a, start, end, ctx)[0]):
            reason = blocked
        else:
            return start, end
    return reason


def _search(stops: list[str], minutes: dict[str, int], ctx: _Ctx) -> list[_Placed] | None:
    """Exact search over orderings. Best = least (travel + waiting), then closest to the proposed order."""
    proposed = {s: i for i, s in enumerate(stops)}
    best: dict = {"score": None, "placed": None}

    def go(placed: list[_Placed], remaining: list[str], t: datetime, last: str | None, cost: int) -> None:
        if best["score"] is not None and cost > best["score"][0]:
            return  # cannot beat the best plan found so far
        if not remaining:
            score = (cost, sum(abs(i - proposed[p.id]) for i, p in enumerate(placed)))
            if best["score"] is None or score < best["score"]:
                best.update(score=score, placed=placed)
            return
        for sid in remaining:
            travel = 0 if last is None else ctx.travel.minutes(last, sid)
            arrive = t + timedelta(minutes=travel)
            result = _place(ctx.kb[sid], arrive, minutes[sid], ctx)
            if isinstance(result, str):
                continue
            wait = int((result[0] - arrive).total_seconds() // 60)
            go(placed + [_Placed(sid, arrive, result[0], result[1], travel, wait)],
               [r for r in remaining if r != sid], result[1], sid, cost + travel + wait)

    go([], list(stops), ctx.window_start, None, 0)
    return best["placed"]


def _why_never(sid: str, ctx: _Ctx) -> str | None:
    """Reason this stop cannot fit at any time in the window, even alone at minimum duration; else None."""
    a, minutes = ctx.kb[sid], ctx.kb[sid].visit_minutes.min
    for use_weather in (True, False):
        t = ctx.window_start
        while t + timedelta(minutes=minutes) <= ctx.window_end:
            if not isinstance(_place(a, t, minutes, ctx, weather=use_weather), str):
                if use_weather:
                    return None  # fits somewhere
                cause = "rain" if a.setting == "outdoor" else "extreme heat"
                return f"it is an outdoor stop and {cause} is forecast whenever it could fit in your window"
            t += timedelta(minutes=GRID_MINUTES)
    intervals, _, closed = ctx.hours(a)
    if closed:
        return closed
    if not any(o < ctx.window_end and c > ctx.window_start for o, c in intervals):
        return "not open during your time window (open " + ", ".join(f"{o:%H:%M}-{c:%H:%M}" for o, c in intervals) + ")"
    return f"it does not fit before it closes at {max(c for _, c in intervals):%H:%M} within your time window"


def _build(ctx: _Ctx, placed: list[_Placed], dropped: list[Dropped], notes: list[str]) -> Itinerary:
    activities, weather_checked, unchecked, prev = [], False, [], None
    for p in placed:
        a = ctx.kb[p.id]
        estimated = prev is not None and ctx.travel.is_estimate(prev.id, p.id)
        act_notes = []
        if ctx.hours(a)[1]:
            act_notes.append(ctx.hours(a)[1][0].upper() + ctx.hours(a)[1][1:] + ".")
        if prev is not None and p.travel and ctx.weather is not None:
            try:
                if "rain" in conditions_between(ctx.weather, prev.end, p.arrive, ctx.thresholds):
                    act_notes.append(f"The walk here from {ctx.kb[prev.id].name} ({p.travel} min) is expected to be in rain: bring an umbrella.")
            except WeatherUnavailable:
                pass
        checked = _weather_block(a, p.start, p.end, ctx)[1]
        weather_checked |= checked
        if not checked and a.setting == "outdoor":
            unchecked.append(a.name)
        activities.append(Activity(id=p.id, name=a.name, setting=a.setting, arrive=p.arrive, start=p.start, end=p.end,
                                   travel_minutes=p.travel, travel_estimated=estimated, wait_minutes=p.wait, notes=act_notes))
        prev = p
    notes = list(notes)
    if any(x.travel_estimated for x in activities):
        notes.append("Some walking times are estimates from straight-line distance (routing was unavailable); real walks may take longer, especially uphill.")
    if ctx.weather is None:
        notes.append("No weather forecast was available, so outdoor stops were not checked against rain or heat.")
    elif unchecked:
        notes.append("The forecast does not cover the time of: " + ", ".join(unchecked) + "; rain and heat were not checked for them.")
    return Itinerary(day=ctx.day, window_start=ctx.window_start, window_end=ctx.window_end, activities=activities,
                     dropped=dropped, notes=notes, feasible=bool(activities), travel_source=ctx.travel.source,
                     weather_checked=weather_checked)


def plan(req: PlanRequest, kb: dict[str, Attraction], travel: TravelTimes,
         weather: WeatherSnapshot | None = None, thresholds: WeatherThresholds | None = None) -> Itinerary:
    if len(set(req.stops)) != len(req.stops) or not 0 < len(req.stops) <= MAX_STOPS:
        raise ValueError(f"stops must be 1 to {MAX_STOPS} distinct ids")
    if unknown := [s for s in req.stops if s not in kb]:
        raise ValueError(f"unknown attraction ids: {unknown}")
    if not set(req.must_have) <= set(req.stops):
        raise ValueError("must_have must be a subset of stops")
    if req.end <= req.start:
        raise ValueError("end must be after start")
    ctx = _Ctx(req, kb, travel, weather, thresholds or load_thresholds())
    pace_minutes = {"fast": "min", "normal": "typical", "relaxed": "max"}[req.pace]
    stops, dropped, notes = list(req.stops), [], []

    def drop(sid: str, reason: str) -> None:
        stops.remove(sid)
        dropped.append(Dropped(id=sid, name=kb[sid].name, reason=reason[0].upper() + reason[1:] + "."))

    def failure(sid_list: list[str], why: str) -> Itinerary:
        names = ", ".join(kb[s].name for s in sid_list)
        return _build(ctx, [], dropped, [f"Cannot build this plan: must-have stop(s) {names} cannot fit ({why})."])

    for sid in list(stops):  # step 1: stops that can never fit
        if reason := _why_never(sid, ctx):
            if sid in req.must_have:
                return failure([sid], reason)
            drop(sid, reason)
    while stops:
        for compressed in (False, True):
            minutes = {s: getattr(kb[s].visit_minutes, "min" if compressed else pace_minutes) for s in stops}
            if compressed and minutes == {s: getattr(kb[s].visit_minutes, pace_minutes) for s in stops}:
                continue  # already at minimum, nothing to shrink
            if placed := _search(stops, minutes, ctx):
                if compressed:
                    notes.append("Visits were shortened to their minimum time to fit your window.")
                return _build(ctx, placed, dropped, notes)
        candidates = [s for s in reversed(stops) if s not in req.must_have]
        if not candidates:
            return failure(stops, "together they do not fit your time window and opening hours")
        drop(candidates[0], "dropped to make the rest fit your time window and opening hours (lowest priority)")
    return _build(ctx, [], dropped, ["None of the requested places can be visited in this window."])


def format_itinerary(it: Itinerary) -> str:
    lines, prev_end = [], None
    for a in it.activities:
        if a.travel_minutes and prev_end:
            lines.append(f"{prev_end:%H:%M}-{a.arrive:%H:%M} Walk to {a.name} ({a.travel_minutes} min{', estimate' if a.travel_estimated else ''})")
        if a.wait_minutes:
            lines.append(f"{a.arrive:%H:%M}-{a.start:%H:%M} Wait for {a.name} to open")
        lines.append(f"{a.start:%H:%M}-{a.end:%H:%M} {a.name} ({a.setting})")
        lines += [f"    note: {n}" for n in a.notes]
        prev_end = a.end
    lines += [f"dropped: {d.name}: {d.reason}" for d in it.dropped]
    lines += [f"note: {n}" for n in it.notes]
    return "\n".join(lines)
