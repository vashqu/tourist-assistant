"""Deterministic stop proposer (DECISIONS.md D21): code, not an LLM, chooses which places go into a plan.

Why code: a third model call per turn does not fit the 8,000 token/minute limit, and every hard requirement
(exclusions, price, children, wheelchair access) becomes a filter that cannot be forgotten by a model.
  1. hard filters from the session state, applied to the validated records;
  2. score = interest similarity (vector index) blended with the editorial `importance` rating;
  3. greedy selection that penalises walking time from the stops already chosen (no cross-city plans);
  4. honest failure: nothing fits -> say so, keep the slot open; never relax exclusions, access, children or price.
build_plan() ties it to the planner and refills gaps left by weather or closures.
"""
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime

from tourist.models import Attraction
from tourist.planner import MAX_STOPS, Itinerary, PlanRequest, plan, requires_event_alignment
from tourist.places import normalize
from tourist.state import Clarification, SessionState, Slot, resolve_window, to_plan_request
from tourist.travel import TravelTimes
from tourist.weather import WeatherSnapshot, WeatherThresholds

Retriever = Callable[[str, int, dict | None], list[dict]]  # (query, k, where) -> [{"id", "distance", ...}]
TIER = {"free": 0, "low": 1, "medium": 2, "high": 3}
INTEREST_WEIGHT = 0.7  # share of the score that comes from interest similarity, when the user gave interests
TRAVEL_PENALTY_PER_HOUR = 0.5  # score lost per hour of walking from the nearest chosen stop (capped at one hour)
MAX_TRIES = 6  # candidates the planner is asked to verify per added stop
MIN_GAP_MINUTES = 30  # only refill when at least this much of the window is unused
FILL_FRACTION = 0.85  # fill this share of the window with estimated visits+walks: the planner needs room for real routes
PACE_FIELD = {"fast": "min", "normal": "typical", "relaxed": "max"}
RELAXABLE = ("wanted_types", "setting")  # the only filters we may loosen, and we say so; never access, children, price or exclusions


@dataclass
class Proposal:
    stops: list[str] = field(default_factory=list)  # ids to add, in rank order
    filled: list[tuple[Slot, str]] = field(default_factory=list)  # which slot each stop fills
    reasons: dict[str, list[str]] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    unfilled: list[Slot] = field(default_factory=list)


@dataclass
class BuiltPlan:
    state: SessionState  # the state after proposing and planning (plan_stops = what the user is shown)
    itinerary: Itinerary | None = None
    clarification: Clarification | None = None
    notes: list[str] = field(default_factory=list)


def _clear_plan_view(state: SessionState) -> None:
    """No rendered itinerary means no stale itinerary or numbered plan may remain in session state."""
    state.itinerary = None
    state.previous_plan = []
    state.plan_notes = []
    state.show([])


def _visit(a: Attraction, pace: str) -> int:
    return getattr(a.visit_minutes, PACE_FIELD[pace])


def _excluded_by_interest(state: SessionState, a: Attraction) -> bool:
    words = {normalize(w) for w in state.excluded_interests}
    return bool(words & ({normalize(t) for t in a.tags} | {normalize(a.type)}))


def _price_issue(state: SessionState, a: Attraction) -> str | None:
    if state.max_price_tier is None:
        return None
    if not a.price_verified:
        return f"its ticket price is unverified, so I cannot confirm it meets your {state.max_price_tier} budget"
    if TIER[a.price_tier] > TIER[state.max_price_tier]:
        return f"its {a.price_tier} price tier exceeds your {state.max_price_tier} budget"
    return None


def _eligible(state: SessionState, a: Attraction, slot: Slot | None, avoid: set[str], relaxed: set[str]) -> bool:
    if a.id in state.plan_stops or a.id in state.excluded_places or a.id in avoid:
        return False
    if a.type in state.excluded_types or _excluded_by_interest(state, a):
        return False
    if requires_event_alignment(a):
        return False  # factual answers are fine; automatic plans must wait for event-aware scheduling
    if state.with_children and not a.child_friendly:
        return False
    if state.mobility == "wheelchair" and a.accessibility != "full":
        return False  # only places whose source states full access are ever proposed
    if state.mobility == "limited_walking" and a.accessibility == "none":
        return False
    if _price_issue(state, a):
        return False  # a hard budget cannot be satisfied by an editorial, unverified tier
    if "wanted_types" not in relaxed and state.wanted_types and a.type not in state.wanted_types:
        return False
    if slot and slot.types and a.type not in slot.types:
        return False
    setting = slot.setting if slot and slot.setting else (None if "setting" in relaxed else state.setting_preference)
    if setting == "indoor" and a.setting != "indoor":
        return False
    if setting == "outdoor" and a.setting == "indoor":
        return False
    return True


def _pool(state, kb, slot, avoid, used=frozenset(), types_filter=True) -> tuple[list[Attraction], list[str]]:
    """Eligible places; if none, loosen wanted_types then the standing setting preference, and say so.
    `types_filter=False` (plans) ignores wanted_types here: for a plan they mean "at least one of each", handled by seeding."""
    relaxed: set[str] = set() if types_filter else {"wanted_types"}
    notes: list[str] = []
    while True:
        pool = [a for a in kb.values() if _eligible(state, a, slot, avoid | set(used), relaxed)]
        if not pool and any(_eligible(state.model_copy(update={"plan_stops": []}), a, slot, avoid, relaxed) for a in kb.values()):
            return pool, notes  # matches exist but are already in the plan: used up, not "nothing matched", so no relaxing
        if pool or len(relaxed) == len(RELAXABLE):
            return pool, notes
        step = next(r for r in RELAXABLE if r not in relaxed)
        relaxed.add(step)
        applies = (step == "wanted_types" and state.wanted_types) or (step == "setting" and state.setting_preference and not (slot and slot.setting))
        if applies:
            notes.append("Nothing matched " + ("the kind of place you asked for" if step == "wanted_types" else f"your {state.setting_preference} preference") + ", so I loosened it.")


def _scores(state: SessionState, pool: list[Attraction], retriever: Retriever | None, query: str | None, notes: list[str],
            types_filter: bool = True) -> dict[str, float]:
    importance = {a.id: (a.importance - 1) / 2 for a in pool}
    # type words are structural, not interests: they only steer suggestions (where they are also a filter), never a plan
    terms = " ".join([*state.interests, *(state.wanted_types if types_filter else []), query or ""]).strip()
    if not terms or retriever is None:
        return importance
    try:
        found = {r["id"]: 1 - r["distance"] for r in retriever(terms, len(pool) + 50, None)}
    except Exception as e:  # ranking must not take the whole plan down
        notes.append(f"Interest matching was unavailable ({type(e).__name__}), so places were ranked by importance only.")
        return importance
    sims = {a.id: found.get(a.id, 0.0) for a in pool}
    low, high = min(sims.values()), max(sims.values())
    norm = {i: (s - low) / (high - low) if high > low else 0.5 for i, s in sims.items()}
    return {i: INTEREST_WEIGHT * norm[i] + (1 - INTEREST_WEIGHT) * importance[i] for i in norm}


def _why(state: SessionState, a: Attraction, near: tuple[str, int] | None, kb) -> list[str]:
    reasons = []
    if a.importance == 3:
        reasons.append("a headline sight for a first visit")
    if state.interests and set(state.interests) & {normalize(t) for t in a.tags}:
        reasons.append("matches your interest in " + ", ".join(sorted(set(state.interests) & {normalize(t) for t in a.tags})))
    reasons.append(f"{a.setting}, " + (f"{a.price_tier} price" if a.price_verified else "price unverified"))
    if state.with_children and a.child_friendly:
        reasons.append("child-friendly")
    if state.mobility and a.accessibility == "full":
        reasons.append("step-free access")
    if near:
        reasons.append(f"about {near[1]} min on foot from {kb[near[0]].name}")
    return reasons


def _accessibility_warnings(state: SessionState, kb: dict[str, Attraction]) -> list[str]:
    """Warnings for retained or explicitly named stops that bypass proposal-time wheelchair filtering."""
    if state.mobility != "wheelchair":
        return []
    warnings = []
    for pid in state.plan_stops:
        a = kb[pid]
        if a.accessibility == "full":
            continue
        status = "not confirmed" if a.accessibility == "unknown" else f"recorded as {a.accessibility}"
        warnings.append(
            f"Accessibility warning for {a.name}: wheelchair access is {status}. "
            f"{a.accessibility_note} Confirm access before relying on this stop."
        )
    return warnings


def _central(pid: str, kb: dict[str, Attraction], travel: TravelTimes) -> bool:
    """A place is central if the median walk to the other places is at most an hour. A far place (the beach) must never be the
    first stop of a plan: everything else would then be hours away from it."""
    walks = sorted(travel.minutes(pid, other) for other in kb if other != pid)
    return walks[len(walks) // 2] <= 60


def _nearest(a: str, chosen: list[str], travel: TravelTimes) -> tuple[str, int] | None:
    return min(((c, travel.minutes(c, a)) for c in chosen), key=lambda x: x[1]) if chosen else None


def _ranked(state: SessionState, kb, retriever, travel, slot: Slot | None, avoid: set[str], query: str | None,
            pace: str, remaining: int | None, notes: list[str], used: set[str] = frozenset(),
            types_filter: bool = True) -> list[tuple[str, float]]:
    """Eligible places, best first, as (id, adjusted score). `remaining` (minutes) is only an estimate: the planner,
    which knows opening hours and the forecast, is the real judge."""
    pool, pool_notes = _pool(state, kb, slot, avoid, used, types_filter)
    notes += [n for n in pool_notes if n not in notes]
    if not pool:
        return []
    scores = _scores(state, pool, retriever, query, notes, types_filter)
    ranked = []
    for a in pool:
        near = _nearest(a.id, state.plan_stops, travel)
        walk = near[1] if near else 0
        if remaining is not None and _visit(a, pace) + walk > remaining:
            continue
        ranked.append((a.id, scores[a.id] - TRAVEL_PENALTY_PER_HOUR * min(walk, 60) / 60))
    return sorted(ranked, key=lambda r: -r[1])


def propose(state: SessionState, kb: dict[str, Attraction], retriever: Retriever | None, travel: TravelTimes,
            budget_minutes: int, pace: str = "normal", avoid: set[str] | None = None, query: str | None = None,
            ensure_types: list[str] | None = None) -> Proposal:
    """Fill each open slot with one place; if the plan is empty, build one that fits the time budget (an estimate;
    build_plan verifies it with the planner). For a plan, wanted types mean "at least one of each": the plan is seeded
    with the best place of each wanted type, then filled freely. Does not mutate `state`."""
    out, avoid = Proposal(), set(avoid or ()) | {s.replaces for s in state.open_slots}
    chosen = list(state.plan_stops)

    def pick(slot: Slot | None, remaining: int | None) -> str | None:
        ranked = _ranked(state.model_copy(update={"plan_stops": chosen}), kb, retriever, travel, slot, avoid,
                         query, pace, remaining, out.notes, used=set(out.stops), types_filter=False)
        if not ranked:
            return None
        best = ranked[0][0]
        out.reasons[best] = _why(state, kb[best], _nearest(best, chosen, travel), kb)
        return best

    for slot in state.open_slots:  # fixing a plan: one replacement per gap, in order
        chosen_id = pick(slot, None)
        if chosen_id is None:
            out.unfilled.append(slot)
            out.notes.append("I could not find another place that fits" + (f" ({slot.setting})" if slot.setting else "") + " within your preferences, so that gap stays open.")
            continue
        out.stops.append(chosen_id)
        out.filled.append((slot, chosen_id))
        chosen.append(chosen_id)
    if not state.plan_stops and not state.open_slots:  # a fresh plan: fill the time budget
        used = 0
        deferred = []

        def seed_type(wanted: str, allow_far_first: bool) -> bool:
            nonlocal used
            if any(kb[c].type == wanted for c in chosen):
                return True
            seed = pick(Slot(replaces="", types=[wanted]), int(budget_minutes * FILL_FRACTION) - used)
            if seed is None:
                out.notes.append(f"I could not find a {wanted} place that fits your preferences and the time you have.")
                return False
            if not chosen and not allow_far_first and not _central(seed, kb, travel):
                deferred.append(wanted)  # a far place cannot anchor the plan; it is tried again once the plan exists
                return False
            near = _nearest(seed, chosen, travel)
            used += _visit(kb[seed], pace) + (near[1] if near else 0)
            out.reasons[seed].insert(0, f"you asked for a {wanted} place")
            out.stops.append(seed)
            chosen.append(seed)
            return True

        for wanted in (state.wanted_types if ensure_types is None else ensure_types):  # "a place to eat", "important sites": one of each kind
            seed_type(wanted, allow_far_first=False)
        while len(chosen) < MAX_STOPS:
            chosen_id = pick(None, int(budget_minutes * FILL_FRACTION) - used)
            if chosen_id is None:
                break
            near = _nearest(chosen_id, chosen, travel)
            used += _visit(kb[chosen_id], pace) + (near[1] if near else 0)
            out.stops.append(chosen_id)
            chosen.append(chosen_id)
        for wanted in deferred:  # far kinds of place (a beach) only if they still fit next to the plan that now exists
            seed_type(wanted, allow_far_first=True)
        if not out.stops:
            out.notes.append("I could not find places that match your preferences and fit the time you have.")
    return out


def apply_proposal(state: SessionState, proposal: Proposal) -> None:
    state.open_slots = [s for s in state.open_slots if not any(s is filled for filled, _ in proposal.filled)]  # by identity: equal slots are distinct gaps
    state.plan_stops = state.plan_stops + [s for s in proposal.stops if s not in state.plan_stops]


def _slack(itinerary: Itinerary) -> int:
    last = itinerary.activities[-1].end if itinerary.activities else itinerary.window_start
    return int((itinerary.window_end - last).total_seconds() // 60)


def _replan(state: SessionState, kb, travel, weather, now, thresholds, lock: list[str]) -> Itinerary:
    """Plan the state's stops; if some are already shown to the user (`lock`), keep their relative order unless
    that would cost a stop or force shorter visits."""
    request = to_plan_request(state, kb, now)
    free = plan(request, kb, travel, weather, thresholds)
    lock = [i for i in lock if i in request.stops]
    if len(lock) < 2:
        return free
    locked = plan(request.model_copy(update={"order_locked": lock}), kb, travel, weather, thresholds)
    shortened = lambda it: any("shortened" in n for n in it.notes)
    keep = len(locked.activities) >= len(free.activities) and not (shortened(locked) and not shortened(free))
    return locked if keep else free


def build_plan(state: SessionState, kb: dict[str, Attraction], retriever: Retriever | None, travel: TravelTimes,
               weather: WeatherSnapshot | None, now: datetime, thresholds: WeatherThresholds | None = None,
               query: str | None = None, ensure_types: list[str] | None = None) -> BuiltPlan:
    """State -> plan. A fresh plan is proposed to ~85% of the window and then topped up. An existing plan is kept as
    it is (same stops, same relative order) and only its gaps are filled: slots opened by 'replace' or an
    exclusion, and stops the planner had to drop. Every candidate is verified by the planner before it is accepted.
    Works on a copy of the state."""
    s = state.model_copy(deep=True)
    window = resolve_window(s, now)
    if isinstance(window, Clarification):
        return BuiltPlan(s, clarification=window)
    day, start, end = window
    minutes = int((datetime.combine(day, end) - datetime.combine(day, start)).total_seconds() // 60)
    pace = s.pace or "normal"
    built = BuiltPlan(s)
    original = list(s.plan_stops)
    events = [pid for pid in original if requires_event_alignment(kb[pid])]
    price_rejections = {pid: reason for pid in original if (reason := _price_issue(s, kb[pid]))}

    for pid in events:
        s.plan_stops.remove(pid)
        s.must_have = [item for item in s.must_have if item != pid]
        built.notes.append(f"I cannot schedule {kb[pid].name} reliably because it has fixed event times that this planner cannot align yet.")
    for pid, reason in price_rejections.items():
        if pid in s.plan_stops:
            s.plan_stops.remove(pid)
        s.must_have = [item for item in s.must_have if item != pid]
        s.requested_stops = [item for item in s.requested_stops if item != pid]
        if not any(slot.replaces == pid for slot in s.open_slots):
            s.open_slots.append(Slot(replaces=pid))
        built.notes.append(f"I left out {kb[pid].name} because {reason}.")
    if events or price_rejections:
        s.show(s.plan_stops)

    built.notes += _accessibility_warnings(s, kb)
    if original and len(events) == len(original):
        _clear_plan_view(s)
        return built  # retain the request, but do not present an event as an active itinerary stop
    fresh = not s.plan_stops  # only plans the proposer built are topped up; a user's own list is never padded
    if fresh:
        s.open_slots = []
        proposal = propose(s, kb, retriever, travel, minutes, pace, query=query, ensure_types=ensure_types)
        built.notes += proposal.notes
        apply_proposal(s, proposal)
        if not s.plan_stops:
            _clear_plan_view(s)
            return built
    shown = list(s.plan_stops)  # the order the user has seen (empty for a fresh plan)
    itinerary = _replan(s, kb, travel, weather, now, thresholds, [] if fresh else shown)
    compressed = lambda it: any("shortened" in n for n in it.notes)
    tried = {d.id for d in itinerary.dropped} | {sl.replaces for sl in s.open_slots}
    pending = [{"slot": sl, "name": kb[sl.replaces].name, "from_state": True} for sl in s.open_slots]
    pending += [{"slot": Slot(replaces=d.id, setting="indoor" if "rain" in d.reason else None), "name": d.name,
                 "from_state": False, "rain": "rain" in d.reason} for d in itinerary.dropped
                if d.id not in s.must_have and not d.user_requested]  # a place the user asked for is reported, not swapped for another
    wanted_types = ensure_types if ensure_types is not None else (s.wanted_types if fresh else [])  # plans: at least one of each
    present = {kb[a.id].type for a in itinerary.activities}
    pending += [{"slot": Slot(replaces="", types=[t]), "name": f"a {t} place", "from_state": False, "type": t}
                for t in wanted_types if t not in present]
    for _ in range(MAX_STOPS):
        slack = _slack(itinerary)
        must_have_failed = any(n.startswith("Cannot build") for n in itinerary.notes)  # not something to paper over
        if must_have_failed or slack < MIN_GAP_MINUTES or len(itinerary.activities) >= MAX_STOPS or not (pending or fresh):
            break
        item = pending[0] if pending else None
        active = [a.id for a in itinerary.activities]
        current = s.model_copy(update={"plan_stops": active, "open_slots": []})
        ranked = _ranked(current, kb, retriever, travel, item["slot"] if item else None, tried, query, pace, None, built.notes, types_filter=False)
        accepted = None
        for candidate, _score in ranked[:MAX_TRIES]:  # the planner verifies each candidate: hours, forecast, walking
            trial = current.model_copy(deep=True)
            trial.plan_stops = active + [candidate]
            retry = _replan(trial, kb, travel, weather, now, thresholds, active)
            fits = candidate in [a.id for a in retry.activities] and len(retry.activities) == len(active) + 1
            if fits and not (compressed(retry) and not compressed(itinerary)):  # keep every stop, add one, no shorter visits
                accepted = (candidate, trial, retry)
                break
            tried.add(candidate)
        if accepted is None:
            break
        candidate, trial, retry = accepted
        if item:
            if item.get("type"):
                built.notes.append(f"You asked for a {item['type']} place, so I added {kb[candidate].name}.")
            elif item["from_state"]:
                built.notes.append(f"I replaced {item['name']} with {kb[candidate].name}.")
            else:
                built.notes.append(f"{item['name']} did not fit" + (" because rain is forecast" if item.get("rain") else "") + f", so I added {kb[candidate].name} instead.")
            pending.pop(0)
        s, itinerary = trial, retry
    for item in pending:  # a wanted kind of place that could not be fitted is said, not dropped silently
        if item.get("type") and not any(f"a {item['type']} place" in n for n in built.notes):
            built.notes.append(f"I could not fit {item['name']} into your plan.")
    unfilled = [item for item in pending if item["from_state"]]
    for item in unfilled:
        setting = f" ({item['slot'].setting})" if item["slot"].setting else ""
        built.notes.append(f"I could not find another place{setting} that fits your time and preferences to replace {item['name']}, so that gap stays open.")
    if not unfilled and fresh and _slack(itinerary) >= 60:
        built.notes.append("There is time left in your window, but I have no other places that fit and match your preferences.")
    s.open_slots = [item["slot"] for item in unfilled]
    if itinerary.feasible:  # what the user is shown is what the state holds, in the planner's order
        s.plan_stops = [a.id for a in itinerary.activities]
        s.must_have = [m for m in s.must_have if m in s.plan_stops]
        s.show(s.plan_stops)
    built.state, built.itinerary = s, itinerary
    return built


def suggest(state: SessionState, kb: dict[str, Attraction], retriever: Retriever | None, travel: TravelTimes,
            query: str | None = None, n: int = 5) -> tuple[list[str], dict[str, list[str]], list[str]]:
    """Top places for a 'what should I see?' question: same filters and ranking as a plan, no time budget, and no
    walking penalty (there is no plan yet). Places already in the plan are left out."""
    notes: list[str] = []
    ranked = _ranked(state.model_copy(update={"plan_stops": []}), kb, retriever, travel, None, set(), query, "normal", None, notes)
    ids = [i for i, _ in ranked if i not in state.plan_stops][:n]
    return ids, {i: _why(state, kb[i], None, kb) for i in ids}, notes


def explain_stops(state: SessionState, ids: list[str], kb: dict[str, Attraction], travel: TravelTimes) -> dict[str, list[str]]:
    """Why each stop of a finished plan is there, as facts for the answer writer."""
    return {pid: _why(state, kb[pid], _nearest(pid, ids[:i], travel), kb) for i, pid in enumerate(ids)}
