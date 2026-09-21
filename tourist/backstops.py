"""Deterministic backstops for what the small model most often misses (DECISIONS.md D22).

The live model drops explicit ages, drops "this afternoon", and labels a constraint-only message "discover".
These are closed patterns, so code can fill them. Rules: only fill what the model left empty, never override what it
said, and report every application (TurnResult.backstops) so the evaluation can measure how often the model needed help.
"""
import re

from tourist.extraction import DaySpec, Extraction, TimeWindow

_AGE = re.compile(r"\b(\d{1,2})[\s-]*(?:year|yr)s?[\s-]*old\b", re.I)
# (pattern, day kind, part of day); the first match wins, more specific phrases first
_WHEN = [
    (r"\btonight\b", "today", "evening"), (r"\bthis evening\b", "today", "evening"),
    (r"\bthis afternoon\b", "today", "afternoon"), (r"\bthis morning\b", "today", "morning"),
    (r"\btomorrow\b", "tomorrow", None), (r"\btoday\b", "today", None),
]
_PLAN_INTENTS = {"plan_itinerary", "modify_itinerary", "check_feasibility"}


def _changes_the_plan(ex: Extraction) -> bool:
    c = ex.constraints
    return bool(c.excluded_types.add or c.excluded_types.remove or c.excluded_interests.add or c.with_children is not None
                or c.children_ages.add or c.mobility or c.pace or c.max_price_tier or c.setting_preference or c.time_window
                or any(m.role in ("include", "must_have", "exclude", "replace") for m in ex.place_mentions))


def apply_backstops(ex: Extraction, message: str, has_plan: bool) -> tuple[Extraction, list[str]]:
    ex, applied = ex.model_copy(deep=True), []
    c = ex.constraints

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

    if has_plan and set(ex.intents) <= {"discover"} and not ex.search_query and _changes_the_plan(ex):
        ex.intents = ["modify_itinerary"]  # the message adjusts the plan; it is not a request for suggestions
        applied.append("intent discover -> modify_itinerary (constraint-only message with a plan in place)")
    return ex, applied
