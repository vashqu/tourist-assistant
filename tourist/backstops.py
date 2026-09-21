"""Deterministic backstops for what the small model most often misses (DECISIONS.md D22).

The live model drops explicit ages, drops "this afternoon", and labels a constraint-only message "discover".
These are closed patterns, so code can fill them. Rules: only fill what the model left empty, never override what it
said, and report every application (TurnResult.backstops) so the evaluation can measure how often the model needed help.
"""
import re

from tourist.extraction import DaySpec, Extraction, TimeWindow
from tourist.places import resolve_place

_AGE = re.compile(r"\b(\d{1,2})[\s-]*(?:year|yr)s?[\s-]*old\b", re.I)
# (pattern, day kind, part of day); the first match wins, more specific phrases first
_WHEN = [
    (r"\btonight\b", "today", "evening"), (r"\bthis evening\b", "today", "evening"),
    (r"\bthis afternoon\b", "today", "afternoon"), (r"\bthis morning\b", "today", "morning"),
    (r"\btomorrow\b", "tomorrow", None), (r"\btoday\b", "today", None),
]
_PLAN_INTENTS = {"plan_itinerary", "modify_itinerary", "check_feasibility"}
_COST_WORD = re.compile(r"\b(costs?|prices?|priced|tickets?|admissions?|fees?|spend|pay|expenses?|budget)\b", re.I)
_TOTAL_WORD = re.compile(r"\b(total|sum|add(?:ed)? up|altogether|overall|in all)\b", re.I)
_SCOPE_WORD = re.compile(r"\b(plan|itinerary|day|trip|current|all of (?:this|it)|everything|the whole)\b", re.I)
_EXPLAIN = re.compile(r"\bwhy\b[^?.!]*\b(move[ds]?|moving|reorder\w*|order(?:ed)?|chang\w+|swap\w*|shift\w*|put|placed|last|first|second|third|dropp\w+|left out|remov\w+|schedul\w+)\b", re.I)
_STATUS = re.compile(r"\bhow (?:long|many|much time)\b[^?.!]*\b(plan|itinerary|day|stops|places|all of (?:this|it))\b"
                     r"|\bwhen (?:does|will|would)\b[^?.!]*\b(plan|itinerary|day)\b[^?.!]*\b(end|finish|start|begin)\b"
                     r"|\bwhat time (?:does|will)\b[^?.!]*\b(end|finish)\b|\bwhat(?:'s| is| was) (?:left out|included|in (?:the|my|this) plan)\b", re.I)
_CAN_I = re.compile(r"\b(?:can|could|would|will) i\b|\bis it possible\b|\bam i able\b|\bdo i have (?:enough )?time\b|\bwill (?:it|they|these|those) fit\b|\bis there (?:enough )?time\b", re.I)
_BUILD = re.compile(r"\b(?:plan|itinerary|schedule|route|build|create|make me|put together|suggest|propose)\b", re.I)
_GENERIC_PLACE = re.compile(r"\b(sites?|sights?|places?|attractions?|things?|spots?|somewhere|something|anything|restaurants?|tavernas?|cafes?|food|lunch|dinner|breakfast|coffee|eat|eating)\b", re.I)
_EATING = re.compile(r"\b(restaurants?|tavernas?|cafes?|food|lunch|dinner|breakfast|coffee|eat|eating)\b", re.I)
_CORRECTION = re.compile(r"\bi\s*mean(?:t)?\b[\s,:]*", re.I)
_META_HOSTS = {"unsupported", "discover", "ask_about_place", "modify_itinerary"}  # labels the model puts on meta-questions


def _asks_plan_cost(message: str) -> bool:
    return bool(_COST_WORD.search(message) and _SCOPE_WORD.search(message)
                and (_TOTAL_WORD.search(message) or re.search(r"\bhow much\b", message, re.I)))


def _changes_the_plan(ex: Extraction) -> bool:
    c = ex.constraints
    return bool(c.excluded_types.add or c.excluded_types.remove or c.excluded_interests.add or c.with_children is not None
                or c.children_ages.add or c.mobility or c.pace or c.max_price_tier or c.setting_preference or c.time_window
                or any(m.role in ("include", "must_have", "exclude", "replace") for m in ex.place_mentions))


def _correction_target(message: str, kb) -> str | None:
    """'i meant akti vouliagmenis' -> the words after 'i meant', if they name a known place (typos tolerated)."""
    match = _CORRECTION.search(message)
    if not match:
        return None
    tail = re.sub(r"[^\w\s'\u2019-]", " ", message[match.end():]).strip()
    return tail if tail and resolve_place(tail, kb).status in ("resolved", "ambiguous") else None


def apply_backstops(ex: Extraction, message: str, has_plan: bool, kb=None) -> tuple[Extraction, list[str]]:
    ex, applied = ex.model_copy(deep=True), []
    c = ex.constraints

    generic = [m for m in ex.place_mentions if m.role in ("include", "must_have") and m.text and _GENERIC_PLACE.search(m.text)]
    if generic:  # "important sites", "a place to eat" describe what the user wants; they are not names to look up
        ex.place_mentions = [m for m in ex.place_mentions if m not in generic]
        if any(_EATING.search(m.text) for m in generic) and "food" not in c.wanted_types.add:
            c.wanted_types.add.append("food")  # "a place to eat" = at least one food place in the plan; it is not an interest that skews every pick
        applied.append("generic place description(s) " + ", ".join(repr(m.text) for m in generic) + " treated as wishes, not place names")

    if kb is not None and set(ex.intents) <= {"chitchat", "discover", "unsupported"} and not ex.place_mentions:
        target = _correction_target(message, kb)
        if target:  # "i meant X" names a place: it is a correction of a request, not thanks or small talk
            from tourist.extraction import PlaceMention
            ex.intents = ["modify_itinerary"]
            ex.place_mentions = [PlaceMention(role="include", text=target)]
            applied.append(f"intent -> modify_itinerary ('i meant {target}' names a place)")

    if set(ex.intents) <= {"discover"} and not ex.search_query and any(m.role in ("include", "must_have") for m in ex.place_mentions):
        ex.intents = ["modify_itinerary"]  # "add the beach" asks to add a named place, not for suggestions
        applied.append("intent discover -> modify_itinerary (a named place to add)")

    ages = [int(a) for a in _AGE.findall(message) if 0 <= int(a) <= 17]
    if ages and not c.children_ages.add and not c.children_ages.remove:
        c.children_ages.add, c.with_children = ages, True
        applied.append(f"child age {', '.join(map(str, ages))} taken from the text")

    tw = c.time_window
    if tw is None or (tw.day is None and tw.part_of_day is None):
        for pattern, day, part in _WHEN:
            if re.search(pattern, message, re.I):
                tw = tw.model_copy() if tw else TimeWindow()
                tw.day, tw.part_of_day = DaySpec(kind=day), tw.part_of_day or part
                c.time_window = tw
                applied.append(f"time scope '{re.search(pattern, message, re.I).group(0).lower()}' taken from the text")
                break

    named = [m for m in ex.place_mentions if m.role in ("include", "must_have")]
    if "plan_itinerary" in ex.intents and "check_feasibility" not in ex.intents and named and _CAN_I.search(message) and not _BUILD.search(message):
        ex.intents = ["check_feasibility"]  # "can I visit X and Y?" is a question: it must not rewrite the window or the plan
        applied.append("intent plan_itinerary -> check_feasibility (a 'can I visit ...' question about named places)")
    if has_plan and set(ex.intents) & (_META_HOSTS | {"ask_plan_cost"}):
        if _asks_plan_cost(message) and "ask_plan_cost" not in ex.intents:
            ex.intents = [i for i in ex.intents if i != "unsupported"] + ["ask_plan_cost"]  # keep e.g. the place mention it came with
            applied.append("intent -> ask_plan_cost (a question about the plan's ticket total)")
        elif _EXPLAIN.search(message) and set(ex.intents) <= _META_HOSTS and not _changes_the_plan(ex):
            ex.intents = ["explain_reordering"]
            applied.append("intent -> explain_reordering (a 'why' question about the plan, not a change)")
        elif _STATUS.search(message) and set(ex.intents) <= _META_HOSTS and not _changes_the_plan(ex):
            ex.intents = ["query_status"]
            applied.append("intent -> query_status (a question about the plan's length, stops or contents)")
    if has_plan and set(ex.intents) <= {"discover"} and not ex.search_query and _changes_the_plan(ex):
        ex.intents = ["modify_itinerary"]  # the message adjusts the plan; it is not a request for suggestions
        applied.append("intent discover -> modify_itinerary (constraint-only message with a plan in place)")
    return ex, applied
