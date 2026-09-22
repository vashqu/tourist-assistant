"""Structured session state and the deterministic merge of extracted deltas into it (DECISIONS.md D20).

The state is a small typed object, never a transcript and never an LLM-written summary, so it is bounded by
construction: lists are de-duplicated and capped, and "the last list shown" is replaced each time. Dates are
resolved to calendar dates the moment they are merged ("tomorrow" must not drift across midnight). Anything the
code cannot resolve safely becomes a Clarification question; the resolvable rest of the message is still applied,
and the restatement shows the user exactly what was applied.
"""
from datetime import date, datetime, time, timedelta
from typing import Literal

from pydantic import BaseModel, Field

from tourist.extraction import Extraction, TimeWindow
from tourist.models import Attraction
from tourist.places import resolve_place
from tourist.planner import MAX_STOPS, Itinerary, PlanRequest, requires_event_alignment

MAX_ITEMS = 10  # cap for every free-text list; the oldest entries fall off
MAX_LISTED = 8  # how many numbered items are ever shown or sent to the model
DEFAULT_START = time(9, 0)
PART_OF_DAY = {"morning": (time(9), time(12)), "afternoon": (time(14), time(18)), "evening": (time(18), time(21))}
HALF_DAY_MINUTES, FULL_DAY_MINUTES = 240, 480
WEEKDAYS = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]


class Clarification(BaseModel):
    kind: Literal["ambiguous_place", "unknown_place", "bad_reference", "conflict", "past_date", "missing_time"]
    question: str
    options: list[str] = []


class Window(BaseModel):
    day: date | None = None
    start: time | None = None
    end: time | None = None  # an explicit end and a duration replace each other
    duration_minutes: int | None = None
    part_of_day: Literal["morning", "afternoon", "evening"] | None = None


class Slot(BaseModel):
    """A gap in the plan that something else should fill (created by 'replace' and by exclusions)."""
    replaces: str
    setting: Literal["indoor", "outdoor"] | None = None
    types: list[str] = []


class SessionState(BaseModel):
    window: Window = Field(default_factory=Window)
    interests: list[str] = []
    excluded_interests: list[str] = []
    wanted_types: list[str] = []
    excluded_types: list[str] = []
    adults: int | None = None
    with_children: bool | None = None
    children_ages: list[int] = []
    mobility: Literal["none", "limited_walking", "wheelchair"] | None = None
    has_car: bool | None = None
    pace: Literal["fast", "normal", "relaxed"] | None = None
    max_price_tier: Literal["free", "low", "medium", "high"] | None = None
    setting_preference: Literal["indoor", "outdoor"] | None = None
    plan_stops: list[str] = []  # attraction ids, in plan order
    must_have: list[str] = []
    requested_stops: list[str] = []  # places the user explicitly named: anchors that are dropped last and never replaced silently
    excluded_places: list[str] = []
    open_slots: list[Slot] = []
    itinerary: Itinerary | None = None  # the plan as last shown (times, left-out stops, notes): what the meta-questions are about
    previous_plan: list[str] = []  # the stop order before the last change, for "why did you move ...?"
    plan_notes: list[str] = []  # the notes of the last build (replacements, rain, shortened visits): the reasons for the plan
    last_listed: list[str] = []  # the last numbered list shown to the user: what "the second one" refers to
    last_place: str | None = None  # the last place discussed: what "it" refers to

    def show(self, ids: list[str]) -> None:
        """Record the numbered list the user has just been shown (the plan, or a list of suggestions)."""
        self.last_listed = list(ids)[:MAX_LISTED]


class TurnUpdate(BaseModel):
    changes: list[str] = []  # what this message changed, for the restatement
    clarifications: list[Clarification] = []
    resolved: list[dict] = []  # each place the user named, as {asked_as, id, role}: what the answer must account for
    unresolved: list[str] = []  # places asked about in a weather/safety question that are not in the data (said, not asked about)


# ---------- small helpers ----------

def _add(items: list, values: list) -> list:
    for v in values:
        v = v.strip().lower() if isinstance(v, str) else v
        if v not in items and v != "":
            items.append(v)
    return items[-MAX_ITEMS:]


def _remove(items: list, values: list) -> list:
    drop = {v.strip().lower() if isinstance(v, str) else v for v in values}
    return [i for i in items if i not in drop]


def _fmt_day(d: date) -> str:
    return f"{d:%A} {d.day} {d:%B}"


def _resolve_day(spec, today: date) -> date | None:
    """Calendar date for the user's words, or None if it is in the past."""
    if spec.kind == "today":
        return today
    if spec.kind == "tomorrow":
        return today + timedelta(days=1)
    if spec.kind == "weekday":  # the next such day, today included
        return today + timedelta(days=(WEEKDAYS.index(spec.weekday) - today.weekday()) % 7)
    day = date.fromisoformat(spec.date)
    return day if day >= today else None


def _duration_minutes(tw: TimeWindow) -> int | None:
    if tw.duration_amount is not None:
        return round(tw.duration_amount * (60 if tw.duration_unit == "hours" else 1))
    return {"half_day": HALF_DAY_MINUTES, "full_day": FULL_DAY_MINUTES}.get(tw.duration_label)


def _window_text(w: Window) -> str:
    parts = [_fmt_day(w.day)] if w.day else []
    if w.start:
        parts.append(f"from {w.start:%H:%M}")
    if w.end:
        parts.append(f"until {w.end:%H:%M}")
    if w.duration_minutes:
        h, m = divmod(w.duration_minutes, 60)
        parts.append("for " + (f"{h} h" if h else "") + (f" {m} min" if m else ""))
    if w.part_of_day:
        parts.append(f"in the {w.part_of_day}")
    return " ".join(parts).strip()


def _merge_window(state: SessionState, tw: TimeWindow | None, today: date, up: TurnUpdate) -> None:
    if tw is None:
        return
    w = state.window
    if tw.day is not None:
        day = _resolve_day(tw.day, today)
        if day is None:
            up.clarifications.append(Clarification(kind="past_date", question="That date has already passed. Which day did you mean?"))
        else:
            w.day = day
    if tw.start:
        w.start = time.fromisoformat(tw.start)
    duration = _duration_minutes(tw)
    if tw.end:  # explicit end and duration replace each other; a stated end wins if both are given
        w.end, w.duration_minutes = time.fromisoformat(tw.end), None
    elif duration:
        w.duration_minutes, w.end = duration, None
    if tw.part_of_day:
        w.part_of_day = tw.part_of_day


def _end_after(day: date, start: time, minutes: int) -> time:
    """start + minutes, clamped to 23:59 on the same day (a plan never crosses midnight)."""
    end = datetime.combine(day, start) + timedelta(minutes=minutes)
    return end.time() if end.date() == day else time(23, 59)


def window_from(tw: TimeWindow | None, today: date) -> Window:
    """The window a single message states, on its own (used to scope a question, never merged into the plan)."""
    scratch = SessionState()
    _merge_window(scratch, tw, today, TurnUpdate())
    return scratch.window


def resolve_window(state: SessionState, now: datetime) -> tuple[date, time, time] | Clarification:
    """Concrete (day, start, end) from the stored pieces, or the question to ask. Deterministic time arithmetic."""
    w, day = state.window, state.window.day or now.date()
    pod = PART_OF_DAY.get(w.part_of_day) if w.part_of_day else None
    if pod and not (w.start or w.end or w.duration_minutes):
        start, end = pod
    else:
        start = w.start or (pod[0] if pod else DEFAULT_START)
        if w.end:
            end = w.end
        elif w.duration_minutes:
            end = _end_after(day, start, w.duration_minutes)
        elif pod:
            end = pod[1]
        else:
            return Clarification(kind="missing_time", question="How much time do you have, and when would you like to start?")
    if day == now.date() and w.start is None:  # a plan for today cannot start in the past
        earliest = (now + timedelta(minutes=(-now.minute) % 15)).replace(second=0, microsecond=0).time()
        if start < earliest:
            start = earliest
            if w.duration_minutes:
                end = _end_after(day, start, w.duration_minutes)
    if end <= start:
        return Clarification(kind="missing_time", question="That time window does not work (it ends before it starts). What time range do you have?")
    return day, start, end


# ---------- the merge ----------

def apply_extraction(state: SessionState, ex: Extraction, kb: dict[str, Attraction], today: date) -> TurnUpdate:
    up, c, plan_before = TurnUpdate(), ex.constraints, list(state.plan_stops)
    if ex.start_over:
        state.plan_stops, state.must_have, state.open_slots, state.last_listed, state.requested_stops = [], [], [], [], []
        state.itinerary, state.previous_plan, state.plan_notes = None, [], []
        up.changes.append("Started a new plan (your preferences are kept)")
    _merge_window(state, c.time_window, today, up)
    _merge_preferences(state, c, up)
    conditions_question = bool(set(ex.intents) & {"safety", "weather"})
    for mention in ex.place_mentions:
        _merge_mention(state, mention, kb, up, soft_unknown=conditions_question and mention.role == "ask_about")
    _apply_type_exclusions(state, kb, up)
    if ex.refers_to_previous_place:
        if state.last_place is None:
            up.clarifications.append(Clarification(kind="bad_reference", question="Which place do you mean? I have not discussed a specific place yet."))
    if state.plan_stops != plan_before:
        state.show(state.plan_stops)  # after a plan edit the plan is what "the second one" refers to; a preference tweak must not overwrite a list of suggestions
    return up


def _merge_preferences(state: SessionState, c, up: TurnUpdate) -> None:
    if c.interests.add or c.interests.remove:
        state.interests = _remove(_add(state.interests, c.interests.add), c.interests.remove)
        up.changes += [f"Interested in: {i}" for i in c.interests.add] + [f"No longer prioritising: {i}" for i in c.interests.remove]
    if c.excluded_interests.add or c.excluded_interests.remove:
        state.excluded_interests = _remove(_add(state.excluded_interests, c.excluded_interests.add), c.excluded_interests.remove)
        state.interests = _remove(state.interests, c.excluded_interests.add)  # avoiding X cancels liking X
        up.changes += [f"Avoiding: {i}" for i in c.excluded_interests.add]
    for delta, mine, other, verb in ((c.wanted_types, "wanted_types", "excluded_types", "Looking for"), (c.excluded_types, "excluded_types", "wanted_types", "Avoiding")):
        if delta.add or delta.remove:
            setattr(state, mine, _remove(_add(getattr(state, mine), delta.add), delta.remove))
            setattr(state, other, _remove(getattr(state, other), delta.add))  # wanting X cancels avoiding X, and vice versa
            up.changes += [f"{verb}: {t} places" for t in delta.add]
    if c.with_children is not None and c.with_children != state.with_children:
        state.with_children = c.with_children
        if not c.with_children:
            state.children_ages = []
        up.changes.append("Travelling with children" if c.with_children else "No children in the group")
    if c.children_ages.add or c.children_ages.remove:
        state.children_ages = _remove(_add(state.children_ages, c.children_ages.add), c.children_ages.remove)
        if c.children_ages.add:
            state.with_children = True
            up.changes.append("Child aged " + ", ".join(map(str, c.children_ages.add)))
    for name, label in (("adults", "Adults"), ("mobility", "Mobility"), ("has_car", "Has a car"), ("pace", "Pace"),
                        ("max_price_tier", "Budget (max price tier)"), ("setting_preference", "Preferred setting")):
        value = getattr(c, name)
        if value is not None and value != getattr(state, name):
            setattr(state, name, value)
            up.changes.append(f"{label}: {value}")


def _resolve_mention(state: SessionState, mention, kb, up: TurnUpdate, soft_unknown: bool = False) -> str | None:
    """One id or None (a Clarification was recorded). Ordinals point into the last numbered list shown."""
    if mention.ordinal is not None:
        if not state.last_listed:
            up.clarifications.append(Clarification(kind="bad_reference", question=f"I have not shown you a list yet, so I cannot tell which is number {mention.ordinal}. Which place do you mean?"))
        elif mention.ordinal > len(state.last_listed):
            up.clarifications.append(Clarification(kind="bad_reference", question=f"There are only {len(state.last_listed)} items in the list. Which one do you mean?", options=[kb[i].name for i in state.last_listed]))
        else:
            return state.last_listed[mention.ordinal - 1]
        return None
    res = resolve_place(mention.text, kb, prefer=state.plan_stops)
    if res.status == "resolved":
        return res.ids[0]
    if res.status == "ambiguous" and mention.role in ("include", "must_have") and all(kb[i].type in state.excluded_types for i in res.ids):
        up.clarifications.append(Clarification(kind="conflict", question=f'You asked me to skip {kb[res.ids[0]].type} places, but "{mention.text}" would be one. Have you changed your mind? If so, which one?', options=[kb[i].name for i in res.ids]))
    elif res.status == "ambiguous":
        up.clarifications.append(Clarification(kind="ambiguous_place", question=f'"{mention.text}" could be several places. Which one do you mean?', options=[kb[i].name for i in res.ids]))
    elif soft_unknown:  # a safety or weather question does not need the place: answer generally and say so
        up.unresolved.append(mention.text)
    else:
        up.clarifications.append(Clarification(kind="unknown_place", question=f'I do not have "{mention.text}" in my Athens data, so I cannot plan with it. Would you like a different place?'))
    return None


def _merge_mention(state: SessionState, mention, kb, up: TurnUpdate, soft_unknown: bool = False) -> None:
    pid = _resolve_mention(state, mention, kb, up, soft_unknown)
    if pid is None:
        return
    name = kb[pid].name
    up.resolved.append({"asked_as": mention.text or f"number {mention.ordinal}", "id": pid, "role": mention.role})
    if mention.role == "ask_about":
        state.last_place = pid
    elif mention.role in ("include", "must_have"):
        if kb[pid].type in state.excluded_types:
            up.clarifications.append(Clarification(kind="conflict", question=f"You asked me to skip {kb[pid].type} places, but {name} is one. Should I include it anyway?"))
            return
        state.excluded_places = _remove(state.excluded_places, [pid])
        if pid not in state.requested_stops:
            state.requested_stops.append(pid)
            up.changes.append(f"Requested: {name}")  # the restatement upgrades this once the plan confirms or refuses it
        if pid not in state.plan_stops:
            state.plan_stops = (state.plan_stops + [pid])
        if mention.role == "must_have" and pid not in state.must_have:
            state.must_have.append(pid)
            up.changes.append(f"Must-have: {name}")
        state.last_place = pid
    elif mention.role == "exclude":
        state.excluded_places = _add(state.excluded_places, [pid])
        if pid in state.plan_stops:
            state.plan_stops.remove(pid)
            state.must_have = _remove(state.must_have, [pid])
        state.requested_stops = _remove(state.requested_stops, [pid])
        up.changes.append(f"Removed: {name}")
    elif mention.role == "replace":
        if pid not in state.plan_stops:
            up.clarifications.append(Clarification(kind="bad_reference", question=f"{name} is not in your current plan. Which stop should I replace?", options=[kb[i].name for i in state.plan_stops]))
            return
        state.plan_stops.remove(pid)
        state.must_have = _remove(state.must_have, [pid])
        state.requested_stops = _remove(state.requested_stops, [pid])
        r = mention.replacement
        state.open_slots.append(Slot(replaces=pid, setting=r.setting if r else None, types=list(r.types) if r else []))
        up.changes.append(f"Replacing {name}" + (f" with something {r.setting}" if r and r.setting else ""))


def _apply_type_exclusions(state: SessionState, kb, up: TurnUpdate) -> None:
    """Preserve the rest of the plan; remove only the stops the exclusions rule out, and open a slot for each."""
    for pid in list(state.plan_stops):
        a = kb[pid]
        if a.type in state.excluded_types or pid in state.excluded_places:
            state.plan_stops.remove(pid)
            state.must_have = _remove(state.must_have, [pid])
            state.requested_stops = _remove(state.requested_stops, [pid])
            state.open_slots.append(Slot(replaces=pid))
            up.changes.append(f"Removed {a.name} from the plan ({'you do not want ' + a.type + ' places' if a.type in state.excluded_types else 'excluded'})")


# ---------- what the user sees, what the model sees, what the planner gets ----------

def describe_state(state: SessionState, kb: dict[str, Attraction], update: TurnUpdate | None = None, show_plan: bool = True) -> str:
    """The restatement for stateful replies, built by code so it cannot be reworded or omitted."""
    lines = []
    if update and update.changes:
        lines.append("Understood this turn: " + "; ".join(update.changes) + ".")
    if state.window.day or state.window.start or state.window.end or state.window.duration_minutes or state.window.part_of_day:
        lines.append("Planning for: " + _window_text(state.window) + ".")
    prefs = []
    if state.interests:
        prefs.append("interests: " + ", ".join(state.interests))
    avoid = state.excluded_interests + [f"{t} places" for t in state.excluded_types]
    if avoid:
        prefs.append("avoiding: " + ", ".join(avoid))
    if state.wanted_types:
        prefs.append("looking for: " + ", ".join(state.wanted_types))
    if state.with_children:
        prefs.append("with children" + (f" (ages {', '.join(map(str, state.children_ages))})" if state.children_ages else ""))
    for label, value in (("mobility", state.mobility), ("pace", state.pace), ("budget", state.max_price_tier), ("preferring", state.setting_preference)):
        if value:
            prefs.append(f"{label}: {value}")
    if state.has_car is False:
        prefs.append("no car")
    if prefs:
        lines.append("Preferences: " + "; ".join(prefs) + ".")
    if state.plan_stops and show_plan:
        lines.append("Current plan: " + "  ".join(f"{i}. {kb[s].name}" for i, s in enumerate(state.plan_stops, 1)) + (f" (must-have: {', '.join(kb[s].name for s in state.must_have)})" if state.must_have else ""))
    if state.open_slots:
        lines.append(f"Still to fill: {len(state.open_slots)} stop(s).")
    return "\n".join(lines)


def context_line(state: SessionState, kb: dict[str, Attraction]) -> str:
    """The only session context the extraction model sees: two short lines, so the token cost stays flat."""
    listed = "  ".join(f"{i}. {kb[s].name}" for i, s in enumerate(state.last_listed[:MAX_LISTED], 1))
    first = f"Numbered list the user can refer to: {listed}." if listed else "No numbered list shown yet."
    place = f" Last place discussed: {kb[state.last_place].name}." if state.last_place else " No place discussed yet."
    return first + place


def to_plan_request(state: SessionState, kb: dict[str, Attraction], now: datetime) -> PlanRequest | Clarification:
    """The planner's input from the state. `plan_stops` must be non-empty (proposing stops is a separate step)."""
    window = resolve_window(state, now)
    if isinstance(window, Clarification):
        return window
    day, start, end = window
    wanted = [r for r in state.requested_stops
              if r not in state.excluded_places and not requires_event_alignment(kb[r])]
    # Named event-only records remain remembered as requests, but are not presented to the planner until it can
    # align fixed event starts. Other named places stay in play until the user drops them.
    stops = (wanted + [s for s in state.plan_stops if s not in wanted])[:MAX_STOPS]
    return PlanRequest(day=day, start=start, end=end, stops=stops, must_have=[m for m in state.must_have if m in stops],
                       pace=state.pace or "normal", requested=[r for r in wanted if r in stops])
