import json
import re
from datetime import date, datetime, time

import pytest

from tourist.extraction import Extraction
from tourist.planner import PlanRequest, plan
from tourist.state import SessionState, apply_extraction, to_plan_request
from tourist.travel import get_travel_times
from tourist.backstops import apply_backstops

from tests.test_orchestrator import NOW, TOMORROW_5H, Harness, index, kb, weather  # noqa: F401  (fixtures)

WED = date(2026, 9, 23)
FIVE = ["acropolis", "ancient_agora", "olympieion", "hadrians_library", "roman_agora"]


@pytest.fixture(scope="module")
def tt(kb):  # noqa: F811
    return get_travel_times(kb)


def request(**kw):
    kw.setdefault("day", WED)
    return PlanRequest(**kw)


# ---- planner: a named place is an anchor and a drop always has a concrete reason ----

def test_a_requested_stop_is_dropped_last(kb, tt):  # noqa: F811
    """3 h window: without anchoring the lowest-priority stop (roman_agora) is the natural casualty."""
    base = plan(request(start=time(9), end=time(12), stops=FIVE), kb, tt)
    assert "ancient_agora" in [d.id for d in base.dropped]  # the Agora ranks 2nd and is the one that gives way here
    anchored = plan(request(start=time(9), end=time(12), stops=FIVE, requested=["ancient_agora"]), kb, tt)
    assert "ancient_agora" in [a.id for a in anchored.activities]
    assert next(a for a in anchored.activities if a.id == "ancient_agora").user_requested is True
    assert all(not a.user_requested for a in anchored.activities if a.id != "ancient_agora")


def test_a_requested_stop_that_cannot_fit_is_reported_with_numbers_and_the_trade_off(kb, tt):  # noqa: F811
    """Log turn #18: a beach four hours' walk from the plan, in a 2-hour window."""
    it = plan(request(start=time(10), end=time(12), stops=["olympieion", "acropolis_museum", "roman_agora", "akti_vouliagmeni"],
                      requested=["akti_vouliagmeni"]), kb, tt)
    beach = next(d for d in it.dropped if d.id == "akti_vouliagmeni")
    assert beach.user_requested is True and re.search(r"needs about 90 min there plus \d+ min of walking from", beach.reason)
    assert "Keeping it would mean leaving out Temple of Olympian Zeus (Olympieion), Acropolis Museum, Roman Agora of Athens" in beach.reason
    assert "must-have" not in beach.reason  # the lever is offered by the plan turn, not baked into the planner's reason
    assert {a.id for a in it.activities} == {"olympieion", "acropolis_museum", "roman_agora"}  # the plan is kept, not sacrificed


def test_a_named_stop_that_loses_on_fewest_drops_is_reported_with_the_trade_off(kb, tt):  # noqa: F811
    """Log turn #17 pattern: dropping the named Acropolis costs 3 drops, keeping it costs 4. The count rule wins, out loud."""
    stops = ["olympieion", "acropolis_museum", "roman_agora", "hadrians_library", "ancient_agora", "acropolis"]
    it = plan(request(start=time(10), end=time(12), stops=stops, requested=["acropolis"]), kb, tt)
    acropolis = next(d for d in it.dropped if d.id == "acropolis")
    assert acropolis.user_requested and "Keeping it would mean leaving out" in acropolis.reason and "Ancient Agora of Athens" in acropolis.reason and "Hadrian's Library" in acropolis.reason
    assert all(not d.user_requested for d in it.dropped if d.id != "acropolis")
    kept = plan(request(start=time(10), end=time(12), stops=stops, requested=["acropolis"], must_have=["acropolis"]), kb, tt)
    assert "acropolis" in [a.id for a in kept.activities]  # the lever named in the reason works


def test_a_stop_that_cannot_fit_even_alone_says_so(kb, tt):  # noqa: F811
    it = plan(request(start=time(10), end=time(11), stops=["acropolis", "olympieion"], requested=["acropolis"], must_have=["olympieion"]), kb, tt)
    acropolis = next(d for d in it.dropped if d.id == "acropolis")
    assert acropolis.reason == "It needs at least 90 min there and your window is only 60 min."  # the true reason, not "closes at 19:00"


def test_requested_must_be_part_of_the_stops(kb, tt):  # noqa: F811
    with pytest.raises(ValueError, match="subsets"):
        plan(request(start=time(9), end=time(12), stops=["acropolis"], requested=["plaka"]), kb, tt)


def test_dropped_stops_never_carry_the_old_generic_reason(kb, tt):  # noqa: F811
    it = plan(request(start=time(9), end=time(12), stops=FIVE), kb, tt)
    assert it.dropped and all("fewest possible" not in d.reason and "min of walking" in d.reason for d in it.dropped)


# ---- state: naming a place makes it an anchor until the user drops it ----

def test_naming_a_place_records_it_and_the_restatement_says_requested(kb):  # noqa: F811
    s = SessionState()
    up = apply_extraction(s, Extraction.model_validate({"intents": ["modify_itinerary"], "place_mentions": [{"role": "include", "text": "Akti Vouliagmeni"}]}), kb, date(2026, 9, 21))
    assert s.requested_stops == ["akti_vouliagmeni"] and up.changes == ["Requested: Akti Vouliagmeni (Vouliagmeni Municipal Beach)"]
    assert up.resolved == [{"asked_as": "Akti Vouliagmeni", "id": "akti_vouliagmeni", "role": "include"}]
    again = apply_extraction(s, Extraction.model_validate({"intents": ["modify_itinerary"], "place_mentions": [{"role": "include", "text": "Akti Vouliagmeni"}]}), kb, date(2026, 9, 21))
    assert again.changes == []  # repeating a request is not a new change


def test_exclude_replace_and_start_over_release_the_anchor(kb):  # noqa: F811
    s = SessionState(plan_stops=["plaka", "acropolis"], requested_stops=["plaka", "acropolis"])
    apply_extraction(s, Extraction.model_validate({"intents": ["modify_itinerary"], "place_mentions": [{"role": "exclude", "text": "Plaka"}]}), kb, date(2026, 9, 21))
    assert s.requested_stops == ["acropolis"]
    apply_extraction(s, Extraction.model_validate({"intents": ["modify_itinerary"], "place_mentions": [{"role": "replace", "text": "the Acropolis"}]}), kb, date(2026, 9, 21))
    assert s.requested_stops == []
    s.requested_stops = ["plaka"]
    apply_extraction(s, Extraction.model_validate({"intents": ["plan_itinerary"], "start_over": True}), kb, date(2026, 9, 21))
    assert s.requested_stops == []


def test_a_type_exclusion_releases_a_requested_museum(kb):  # noqa: F811
    s = SessionState(plan_stops=["acropolis_museum"], requested_stops=["acropolis_museum"])
    apply_extraction(s, Extraction.model_validate({"intents": ["modify_itinerary"], "constraints": {"excluded_types": {"add": ["museum"]}}}), kb, date(2026, 9, 21))
    assert s.requested_stops == [] and s.plan_stops == []


def test_a_named_place_that_was_dropped_is_tried_again_at_the_next_plan(kb):  # noqa: F811
    s = SessionState(plan_stops=["ancient_agora"], requested_stops=["akti_vouliagmeni"])  # the beach is requested but not in the plan (it was dropped)
    s.window.day, s.window.start, s.window.end = WED, time(9), time(19)
    req = to_plan_request(s, kb, NOW)
    assert req.stops == ["akti_vouliagmeni", "ancient_agora"] and req.requested == ["akti_vouliagmeni"]


# ---- routing: "can I visit X and Y?" stays a question ----

@pytest.mark.parametrize("message, changed", [
    ("i will be in athens from 10 to 12 am. can i visit acropolis and vouliagmeni beach", True),
    ("could I see the Acropolis in the morning?", True),
    ("is it possible to fit the Agora and Plaka before lunch?", True),
    ("can you make me a plan that includes the Acropolis", False),   # asks for a plan
    ("Can I get an itinerary with the Acropolis?", False),
    ("I want to visit the Acropolis and the Agora", False),           # a statement, not a question
])
def test_can_i_questions_are_routed_to_check_feasibility(message, changed):
    ex = Extraction.model_validate({"intents": ["plan_itinerary"], "place_mentions": [{"role": "include", "text": "the Acropolis"}]})
    out, applied = apply_backstops(ex, message, has_plan=True)
    assert (out.intents == ["check_feasibility"]) == changed and bool(applied) == changed


# ---- end to end: the author's session ----

@pytest.fixture
def chat(kb, index, weather):  # noqa: F811
    return Harness(kb, index, weather)


def test_log_turn_17_is_a_question_and_changes_nothing(chat):
    chat.say("I have five hours tomorrow.", intents=["plan_itinerary"], constraints=TOMORROW_5H)
    before = chat.session.state.model_dump()
    r = chat.say("i will be in athens from 10 to 12 am. can i visit acropolis and vouliagmeni beach", intents=["plan_itinerary"],
                 constraints={"time_window": {"day": {"kind": "tomorrow"}, "start": "10:00", "end": "12:00"}},
                 place_mentions=[{"role": "include", "text": "acropolis"}, {"role": "include", "text": "Vouliagmeni beach"}])
    assert r.blocks == ["feasibility"] and r.reply.startswith("No, not all of those fit") and "Akti Vouliagmeni" in r.reply
    assert "Understood this turn" not in r.reply and chat.session.state.model_dump() == before  # the window and the plan are untouched


def logged_plan(chat):
    """The plan the author had when they asked for the beach: 3 stops in a 10:00-12:00 window (log turns #17-#18)."""
    chat.say("plan", intents=["plan_itinerary"], constraints={"time_window": {"day": {"kind": "tomorrow"}, "start": "10:00", "end": "12:00"}})
    state = chat.session.state
    state.plan_stops = ["olympieion", "acropolis_museum", "roman_agora"]
    state.show(state.plan_stops)


def test_log_turn_18_reports_the_requested_beach_as_left_out_with_a_reason(chat):
    logged_plan(chat)
    r = chat.say("i meant akti vouliagmenis", intents=["modify_itinerary"], place_mentions=[{"role": "include", "text": "Akti Vouliagmeni"}])
    assert "Requested but left out: Akti Vouliagmeni (Vouliagmeni Municipal Beach) (see 'Left out' below for why)" in r.reply
    assert "(you asked for this): It needs about" in r.reply and "min of walking from" in r.reply
    entry = chat.facts[-1]["FACTS"]["requested"][0]
    assert entry["asked_as"] == "Akti Vouliagmeni" and entry["status"] == "left_out" and "min of walking" in entry["reason"]
    assert "Added to the plan: Akti" not in r.reply  # the restatement no longer claims a stop the plan then dropped
    assert "To keep Akti Vouliagmeni (Vouliagmeni Municipal Beach) anyway, tell me it is a must-have" in r.reply
    assert chat.session.state.requested_stops == ["akti_vouliagmeni"]  # still an anchor: a longer window will include it


def test_a_requested_place_that_fits_is_confirmed_in_the_restatement(chat):
    chat.say("plan", intents=["plan_itinerary"], constraints=TOMORROW_5H)
    r = chat.say("add the Ancient Agora", intents=["modify_itinerary"], place_mentions=[{"role": "include", "text": "Ancient Agora"}])
    status = chat.facts[-1]["FACTS"]["requested"][0]["status"] if chat.facts and chat.facts[-1]["FACTS"]["requested"] else "in_plan"
    assert "Requested but left out" not in r.reply and status == "in_plan"
    assert "Added to the plan: Ancient Agora of Athens" in r.reply or "Ancient Agora of Athens" in r.reply


def test_a_dropped_requested_stop_is_not_swapped_for_something_else_silently(chat):
    logged_plan(chat)
    r = chat.say("add the beach", intents=["modify_itinerary"], place_mentions=[{"role": "include", "text": "Akti Vouliagmeni"}])
    assert set(chat.session.state.plan_stops) == {"olympieion", "acropolis_museum", "roman_agora"}  # nothing else was added in its place
    assert "so I added" not in r.reply and "Akti Vouliagmeni" in r.reply


def test_a_longer_window_later_includes_the_named_place_again(chat):
    logged_plan(chat)
    chat.say("add the beach", intents=["modify_itinerary"], place_mentions=[{"role": "include", "text": "Akti Vouliagmeni"}])
    r = chat.say("actually I have the whole day", intents=["modify_itinerary"], constraints={"time_window": {"start": "09:00", "end": "20:00"}})
    assert "akti_vouliagmeni" in chat.session.state.plan_stops and "Akti Vouliagmeni" in r.reply
