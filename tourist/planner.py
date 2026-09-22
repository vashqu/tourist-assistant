"""Itinerary planner. The deterministic proposer supplies candidate attraction ids; this module builds every time,
checks every constraint and repairs the plan. Nothing here calls an LLM. See DECISIONS.md D18.

Search: depth-first over orderings with pruning (exact, so it always finds the best feasible ordering; 8 stops max).
Repair: (1) drop stops that can never fit (closed, no dry window, outside the window) unless must-have;
(2) for k = 0, 1, 2 ... stops dropped: search at the requested pace, then with every visit shortened to its
minimum, over every k-subset of droppable stops, cheapest first, where dropping a higher-priority stop costs more.
The first feasible plan therefore drops the fewest stops, and among those the lowest-priority ones.
"Reorder" is inside every search.
"""
import itertools
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from typing import Literal

from dateutil.easter import EASTER_ORTHODOX, easter
from pydantic import BaseModel

from tourist.models import WEEKDAYS, Attraction
from tourist.travel import TravelTimes
from tourist.weather import (WeatherSnapshot, WeatherThresholds, WeatherUnavailable, conditions_between,
                             fetch_snapshot, load_thresholds, sunrise_sunset)

MAX_STOPS = 8  # depth-first search stays instant at this size
MAX_WAIT_MINUTES = 60  # RULE 1: waiting for a site to open is fine up to this long; more makes the slot infeasible
RAIN_BLOCKED_SETTINGS = {"outdoor"}  # RULE 2: rain blocks or re-plans outdoor stops only; indoor stops ignore rain
RAIN_NOTE_SETTINGS = {"mixed"}  # ... mixed stops are kept but get a "partly outdoors, bring an umbrella" note
WEATHER_SENSITIVE_SETTINGS = RAIN_BLOCKED_SETTINGS | RAIN_NOTE_SETTINGS
GRID_MINUTES = 15  # step used when asking "could this stop fit at any time in the window?"


class PlanRequest(BaseModel):
    day: date
    start: time
    end: time
    stops: list[str]  # attraction ids proposed by the LLM, ranked by importance (last is dropped first)
    must_have: list[str] = []  # never dropped silently
    pace: Literal["fast", "normal", "relaxed"] = "normal"  # fast = min visit, normal = typical, relaxed = max
    order_locked: list[str] = []  # stops that must keep this relative order (the plan the user has already seen)
    requested: list[str] = []  # places the user explicitly named: anchors, dropped last and never without a concrete reason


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
    user_requested: bool = False


class Dropped(BaseModel):
    id: str
    name: str
    reason: str
    user_requested: bool = False


class Itinerary(BaseModel):
    day: date
    window_start: datetime
    window_end: datetime
    activities: list[Activity]
    dropped: list[Dropped]
    notes: list[str]
    feasible: bool
    travel_source: str
    # RULE 3: "checked" = forecast covered every weather-sensitive stop; "partial" = some stops could not be
    # checked; "unverified" = no forecast (API down, no coverage): the plan is still produced, never assumed dry.
    weather_status: Literal["checked", "partial", "unverified"]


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
        self.locked = list(req.order_locked)
        self.requested = set(req.requested)
        self._hours: dict[str, tuple] = {}

    def hours(self, a: Attraction):
        if a.id not in self._hours:
            self._hours[a.id] = opening_intervals(a, self.day, self.weather)
        return self._hours[a.id]


def requires_event_alignment(a: Attraction) -> bool:
    """True when a place is an event whose fixed start times the planner cannot yet align.

    Such records remain available for factual answers, but treating their venue as open all day would
    produce a plausible-looking visit at a time when the event is not happening.
    """
    return bool(a.scheduled_events)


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


def _flags(ctx: _Ctx, start: datetime, end: datetime) -> set[str] | None:
    """Weather condition flags for [start, end), or None when they cannot be checked (never 'assume dry')."""
    if ctx.weather is None:
        return None
    try:
        return conditions_between(ctx.weather, start, end, ctx.thresholds)
    except WeatherUnavailable:
        return None


def _weather_block(a: Attraction, start: datetime, end: datetime, ctx: _Ctx) -> str | None:
    """Reason the weather blocks this visit, or None (also None when the weather could not be checked)."""
    flags = _flags(ctx, start, end)
    if flags is None:
        return None
    if a.setting in RAIN_BLOCKED_SETTINGS and "rain" in flags:
        return "rain is forecast during the visit"
    if a.heat_sensitive and "heat" in flags:
        return "extreme heat is forecast during the visit"
    return None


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
        elif weather and (blocked := _weather_block(a, start, end, ctx)):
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
        next_locked = next((x for x in ctx.locked if x in remaining), None)
        for sid in remaining:
            if sid in ctx.locked and sid != next_locked:
                continue  # locked stops keep their relative order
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
    if requires_event_alignment(a):
        return "it has fixed event times that this planner cannot align yet, so I cannot schedule it reliably"
    weather_blocks: set[str] = set()
    t = ctx.window_start
    while t + timedelta(minutes=minutes) <= ctx.window_end:
        without_weather = _place(a, t, minutes, ctx, weather=False)
        if not isinstance(without_weather, str):
            blocked = _weather_block(a, without_weather[0], without_weather[1], ctx)
            if blocked is None:
                return None  # fits somewhere, or the forecast cannot cover this slot
            weather_blocks.add(blocked)
        t += timedelta(minutes=GRID_MINUTES)
    if weather_blocks:
        rain = any("rain" in reason for reason in weather_blocks)
        heat = any("heat" in reason for reason in weather_blocks)
        if rain and heat:
            return "it is weather-sensitive and rain or extreme heat is forecast whenever it could fit in your window"
        if heat:
            return "it is heat-sensitive and extreme heat is forecast whenever it could fit in your window"
        return "it is an outdoor stop and rain is forecast whenever it could fit in your window"
    intervals, _, closed = ctx.hours(a)
    if closed:
        return closed
    window = int((ctx.window_end - ctx.window_start).total_seconds() // 60)
    if window < minutes:
        return f"it needs at least {minutes} min there and your window is only {window} min"
    if not any(o < ctx.window_end and c > ctx.window_start for o, c in intervals):
        return "not open during your time window (open " + ", ".join(f"{o:%H:%M}-{c:%H:%M}" for o, c in intervals) + ")"
    return f"it does not fit before it closes at {max(c for _, c in intervals):%H:%M} within your time window"


def _capacity_reason(sid: str, placed: list[_Placed], ctx: _Ctx) -> str:
    """A concrete, checkable reason a stop did not fit alongside the others (not a generic 'fewest stops dropped')."""
    visit = ctx.kb[sid].visit_minutes.min
    if not placed:
        return f"it needs about {visit} min there and does not fit your time window"
    walk, near = min((ctx.travel.minutes(p.id, sid), p.id) for p in placed)
    remaining = max(0, int((ctx.window_end - max(p.end for p in placed)).total_seconds() // 60))
    return (f"it needs about {visit} min there plus {walk} min of walking from {ctx.kb[near].name}, "
            f"but only {remaining} min of your window is left after the other stops")


def _build(ctx: _Ctx, placed: list[_Placed], dropped: list[Dropped], notes: list[str]) -> Itinerary:
    activities, sensitive, unchecked, prev = [], 0, [], None
    for p in placed:
        a = ctx.kb[p.id]
        estimated = prev is not None and ctx.travel.is_estimate(prev.id, p.id)
        act_notes = []
        if unconfirmed := ctx.hours(a)[1]:
            act_notes.append(unconfirmed[0].upper() + unconfirmed[1:] + ".")
        if prev is not None and p.travel and "rain" in (_flags(ctx, prev.end, p.arrive) or set()):
            act_notes.append(f"The walk here from {ctx.kb[prev.id].name} ({p.travel} min) is expected to be in rain: bring an umbrella.")
        if a.setting in WEATHER_SENSITIVE_SETTINGS or a.heat_sensitive:
            sensitive += 1
            flags = _flags(ctx, p.start, p.end)
            if flags is None:
                unchecked.append(a.name)
            elif a.setting in RAIN_NOTE_SETTINGS and "rain" in flags:
                act_notes.append("Partly outdoors: rain is forecast during this visit; bring an umbrella.")
        activities.append(Activity(id=p.id, name=a.name, setting=a.setting, arrive=p.arrive, start=p.start, end=p.end,
                                   travel_minutes=p.travel, travel_estimated=estimated, wait_minutes=p.wait, notes=act_notes,
                                   user_requested=p.id in ctx.requested))
        prev = p
    notes = list(notes)
    if any(x.travel_estimated for x in activities):
        notes.append("Some walking times are estimates from straight-line distance (routing was unavailable); real walks may take longer, especially uphill.")
    if ctx.weather is None:
        status = "unverified"
        notes.append("No weather forecast was available, so outdoor stops were not checked against rain or heat.")
    elif not unchecked:
        status = "checked"
    else:
        status = "unverified" if len(unchecked) == sensitive else "partial"
        notes.append("The forecast does not cover the time of: " + ", ".join(unchecked) + "; rain and heat were not checked for them.")
    return Itinerary(day=ctx.day, window_start=ctx.window_start, window_end=ctx.window_end, activities=activities,
                     dropped=dropped, notes=notes, feasible=bool(activities), travel_source=ctx.travel.source,
                     weather_status=status)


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
    if not set(req.order_locked) <= set(req.stops) or not set(req.requested) <= set(req.stops):
        raise ValueError("order_locked and requested must be subsets of stops")
    ctx = _Ctx(req, kb, travel, weather, thresholds or load_thresholds())
    pace_minutes = {"fast": "min", "normal": "typical", "relaxed": "max"}[req.pace]
    stops, dropped, notes = list(req.stops), [], []

    def drop(sid: str, reason: str) -> None:
        stops.remove(sid)
        dropped.append(Dropped(id=sid, name=kb[sid].name, reason=reason[0].upper() + reason[1:] + ".", user_requested=sid in req.requested))

    def failure(sid_list: list[str], why: str) -> Itinerary:
        names = ", ".join(kb[s].name for s in sid_list)
        return _build(ctx, [], dropped, [f"Cannot build this plan: must-have stop(s) {names} cannot fit ({why})."])

    for sid in list(stops):  # step 1: stops that can never fit
        if reason := _why_never(sid, ctx):
            if sid in req.must_have:
                return failure([sid], reason)
            drop(sid, reason)
    priority = [*req.requested, *[s for s in req.stops if s not in req.requested]]  # what the user named ranks above everything else
    rank = {sid: i for i, sid in enumerate(priority)}  # 0 = highest priority
    droppable = [sid for sid in stops if sid not in req.must_have]
    window_minutes = (ctx.window_end - ctx.window_start).total_seconds() / 60

    def attempt(protected: frozenset[str] = frozenset()):
        """Best plan by (fewest drops, then lowest-priority drops), never dropping `protected`: (dropset, placed, compressed)."""
        pool = [sid for sid in droppable if sid not in protected]
        for k in range(len(pool) + 1):  # fewest drops first
            # dropping a higher-priority stop costs more, so ties keep the important (and the user-named) stops
            subsets = sorted(itertools.combinations(pool, k), key=lambda ds: sum(len(priority) - rank[d] for d in ds))
            for dropset in subsets:  # priority dominates: try each drop set at full length, then compressed
                keep = [sid for sid in stops if sid not in dropset]
                if not keep or sum(kb[sid].visit_minutes.min for sid in keep) > window_minutes:
                    continue  # cheap lower bound: even minimum visits do not fit
                for compressed in (False, True):  # k = 0 tries compression before any stop is dropped
                    minutes = {sid: getattr(kb[sid].visit_minutes, "min" if compressed else pace_minutes) for sid in keep}
                    if compressed and minutes == {sid: getattr(kb[sid].visit_minutes, pace_minutes) for sid in keep}:
                        continue  # already at minimum, nothing to shrink
                    if placed := _search(keep, minutes, ctx):
                        return dropset, placed, compressed
        return None

    if found := attempt():
        dropset, placed, compressed = found
        reasons = {}
        for sid in dropset:  # every reason is computed BEFORE anything is dropped, so alternatives are searched over the full stop list
            reasons[sid] = _capacity_reason(sid, placed, ctx)
            if sid in req.requested:  # a place the user named is never dropped quietly: say what keeping it would cost
                alternative = attempt(frozenset({sid}))
                reasons[sid] += (f". Keeping it would mean leaving out {', '.join(kb[o].name for o in sorted(alternative[0], key=lambda d: rank[d]))}"
                                 if alternative else ". It cannot fit in this window even if every other stop were left out")
        for sid in sorted(dropset, key=lambda d: -rank[d]):  # lowest priority first
            drop(sid, reasons[sid])
        if compressed:
            notes.append("Visits were shortened to their minimum time to fit your window.")
        return _build(ctx, placed, dropped, notes)
    if kept_must := [sid for sid in stops if sid in req.must_have]:
        return failure(kept_must, "together they do not fit your time window and opening hours")
    for sid in list(stops):  # nothing fits: still say why each one was left out
        why = _place(kb[sid], ctx.window_start, kb[sid].visit_minutes.min, ctx)
        drop(sid, why if isinstance(why, str) else "it could not be fitted into your time window and opening hours")
    return _build(ctx, [], dropped, ["None of the requested places can be visited in this window."])


def plan_live(req: PlanRequest, kb: dict[str, Attraction], travel: TravelTimes, fetch=fetch_snapshot) -> Itinerary:
    """Plan with the live forecast. If the forecast cannot be fetched or validated the plan is still produced,
    flagged weather_status == 'unverified' with the reason: it never crashes and never assumes clear skies."""
    try:
        snapshot, reason = fetch(), None
    except WeatherUnavailable as e:
        snapshot, reason = None, str(e)
    itinerary = plan(req, kb, travel, snapshot)
    if reason:
        itinerary.notes.insert(0, f"The live forecast could not be used ({reason}).")
    return itinerary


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
