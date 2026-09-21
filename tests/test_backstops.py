import json
from datetime import datetime
from pathlib import Path

import pytest

from tourist.backstops import apply_backstops
from tourist.extraction import Extraction
from tourist.orchestrator import UNAVAILABLE

from tests.test_orchestrator import NOW, TOMORROW_5H, Harness, index, kb, weather  # noqa: F401  (fixtures)


def ex(**data) -> Extraction:
    return Extraction.model_validate(data)


# ---- unit: each backstop fills gaps only, never overrides ----

@pytest.mark.parametrize("message, ages", [("my 10-year-old daughter", [10]), ("a 7 year old and a 12-yr-old", [7, 12]),
                                           ("she is 8 years old", [8]), ("my 45-year-old uncle", []), ("a 30 year old", [])])
def test_explicit_ages_are_taken_from_the_text(message, ages):
    out, applied = apply_backstops(ex(intents=["modify_itinerary"]), message, has_plan=True)
    assert out.constraints.children_ages.add == ages and (out.constraints.with_children is True) == bool(ages) and bool(applied) == bool(ages)


def test_an_age_the_model_already_extracted_is_not_touched():
    out, applied = apply_backstops(ex(intents=["modify_itinerary"], constraints={"children_ages": {"add": [9]}}), "my 10-year-old", has_plan=True)
    assert out.constraints.children_ages.add == [9] and applied == []


@pytest.mark.parametrize("message, day, part", [("Will it rain this afternoon?", "today", "afternoon"), ("Is it safe tonight?", "today", "evening"),
                                                ("What is open this morning?", "today", "morning"), ("Weather tomorrow?", "tomorrow", None),
                                                ("Is it hot today?", "today", None)])
def test_time_words_fill_a_missing_time_scope(message, day, part):
    out, applied = apply_backstops(ex(intents=["weather"]), message, has_plan=False)
    tw = out.constraints.time_window
    assert tw.day.kind == day and tw.part_of_day == part and applied


def test_time_words_never_override_what_the_model_extracted():
    given = ex(intents=["weather"], constraints={"time_window": {"day": {"kind": "weekday", "weekday": "fri"}}})
    out, applied = apply_backstops(given, "Will it rain tomorrow?", has_plan=False)
    assert out.constraints.time_window.day.kind == "weekday" and applied == []
    out, _ = apply_backstops(ex(intents=["weather"], constraints={"time_window": {"part_of_day": "morning"}}), "this afternoon?", has_plan=False)
    assert out.constraints.time_window.part_of_day == "morning"


def test_no_time_word_no_change():
    out, applied = apply_backstops(ex(intents=["ask_about_place"]), "Who built the Olympieion?", has_plan=False)
    assert out.constraints.time_window is None and applied == []


def test_constraint_only_discover_becomes_modify_only_when_a_plan_exists():
    child = ex(intents=["discover"], constraints={"with_children": True})
    assert apply_backstops(child, "and my daughter is coming", has_plan=True)[0].intents == ["modify_itinerary"]
    assert apply_backstops(child, "and my daughter is coming", has_plan=False)[0].intents == ["discover"]  # no plan: suggestions are fine
    search = ex(intents=["discover"], search_query="free museums", constraints={"max_price_tier": "free"})
    assert apply_backstops(search, "any free museums?", has_plan=True)[0].intents == ["discover"]  # a real search stays a search
    assert apply_backstops(ex(intents=["discover"]), "what should I see?", has_plan=True)[0].intents == ["discover"]  # nothing plan-changing
    assert apply_backstops(ex(intents=["weather"], constraints={"with_children": True}), "x", has_plan=True)[0].intents == ["weather"]


def test_the_original_extraction_is_not_mutated():
    original = ex(intents=["discover"], constraints={"with_children": True})
    apply_backstops(original, "my 10-year-old", has_plan=True)
    assert original.intents == ["discover"] and original.constraints.children_ages.add == []


# ---- regression: the exact bad outputs the live model produced ----

@pytest.fixture
def chat(kb, index, weather):  # noqa: F811
    return Harness(kb, index, weather)


def test_live_failure_child_message_labelled_discover(chat):
    """Live gpt-oss-20b returned {"intents": ["discover"], "constraints": {"with_children": true}} with no age."""
    chat.say(intents=["plan_itinerary"], constraints=TOMORROW_5H)
    before = list(chat.session.state.plan_stops)
    r = chat.say("And I will have my 10-year-old daughter with me.", intents=["discover"], constraints={"with_children": True})
    assert r.blocks == ["plan"] and "Here are some places" not in r.reply  # the plan was adapted, not replaced by suggestions
    assert chat.session.state.children_ages == [10] and chat.session.state.plan_stops == before
    assert any("child age 10" in b for b in r.backstops) and any("discover -> modify_itinerary" in b for b in r.backstops)


def test_live_failure_this_afternoon_was_dropped(chat):
    """Live model returned no time scope for 'Will it rain this afternoon?', so the plan's window was answered instead."""
    chat.say(intents=["plan_itinerary"], constraints=TOMORROW_5H)
    r = chat.say("Will it rain this afternoon?", intents=["weather"], conditions_mentioned=["rain"])
    assert "Monday 21 September, 15:15-18:00" in r.reply and "Tuesday" not in r.reply.split("Forecast")[1]
    assert chat.session.state.window.day.isoformat() == "2026-09-22"  # the plan's window is untouched


def test_a_model_api_failure_does_not_take_the_conversation_down(chat):
    chat.say(intents=["plan_itinerary"], constraints=TOMORROW_5H)
    before = chat.session.state.model_dump()
    chat.script.append(RuntimeError("connection reset by peer"))
    from tourist.orchestrator import handle_turn
    r = handle_turn(chat.session, "Who built the Olympieion?", chat.deps)
    assert r.kind == "error" and r.reply == UNAVAILABLE and chat.session.state.model_dump() == before
    assert r.error == "RuntimeError: connection reset by peer"  # the cause is kept for the debug view, never shown to the user


# ---- found by running the real models: generic phrases, named places, corrections ----

from tourist.kb import load_attractions  # noqa: E402


def test_generic_descriptions_are_wishes_not_place_names():
    """Live: 'make me a plan with some important sites and a place to eat' produced two 'unknown place' questions and no plan."""
    out, applied = apply_backstops(ex(intents=["plan_itinerary"], place_mentions=[{"role": "include", "text": "important sites"}, {"role": "include", "text": "place to eat"}]),
                                   "make me a plan with some important sites and a place to eat", has_plan=False)
    assert out.place_mentions == [] and out.constraints.wanted_types.add == ["food"] and out.constraints.interests.add == [] and applied


def test_real_place_names_are_never_treated_as_generic():
    out, _ = apply_backstops(ex(intents=["plan_itinerary"], place_mentions=[{"role": "include", "text": "the Acropolis"}, {"role": "include", "text": "Plaka"},
                                                                          {"role": "include", "text": "Central Market"}]), "plan with the Acropolis", has_plan=False)
    assert [m.text for m in out.place_mentions] == ["the Acropolis", "Plaka", "Central Market"]


def test_add_a_named_place_is_a_change_not_a_suggestion_request():
    """Live: 'add vouliagmeni beach' was labelled discover, showed a list, and the writer said the beach could not be added."""
    out, applied = apply_backstops(ex(intents=["discover"], place_mentions=[{"role": "include", "text": "Vouliagmeni beach"}]), "add vouliagmeni beach", has_plan=False)
    assert out.intents == ["modify_itinerary"] and applied
    assert apply_backstops(ex(intents=["discover"], search_query="beaches", place_mentions=[{"role": "include", "text": "x"}]), "beaches?", has_plan=False)[0].intents == ["discover"]


def test_a_correction_that_names_a_place_is_not_chitchat():
    """Live: 'i meant akti vouliagmenis' was labelled chitchat and answered 'You are welcome!'."""
    kb = load_attractions()
    out, applied = apply_backstops(ex(intents=["chitchat"]), "i meant akti vouliagmenis", has_plan=False, kb=kb)
    assert out.intents == ["modify_itinerary"] and out.place_mentions[0].text == "akti vouliagmenis" and applied
    assert apply_backstops(ex(intents=["chitchat"]), "thanks, the Acropolis was great", has_plan=False, kb=kb)[0].intents == ["chitchat"]  # no 'i meant'
    assert apply_backstops(ex(intents=["chitchat"]), "i meant to say thanks", has_plan=False, kb=kb)[0].intents == ["chitchat"]  # names no place
    assert apply_backstops(ex(intents=["chitchat"]), "i meant akti vouliagmenis", has_plan=False, kb=None)[0].intents == ["chitchat"]  # needs the knowledge base


# ---- end to end with the real model's bad outputs ----

def test_live_turn_1_plans_instead_of_asking_about_important_sites(kb, index, weather):  # noqa: F811
    chat = Harness(kb, index, weather)
    r = chat.say("I come to athens on 23 september and stay until 19:00. make me a plan with some important sites and a place to eat.",
                 intents=["plan_itinerary"], constraints={"time_window": {"day": {"kind": "date", "date": "2026-09-23"}, "start": "10:00", "end": "19:00"}},
                 place_mentions=[{"role": "include", "text": "important sites"}, {"role": "include", "text": "place to eat"}])
    assert r.kind == "blocks" and "Your plan for Wednesday 23 September" in r.reply and "do not have" not in r.reply
    assert "food" in chat.session.state.wanted_types and chat.session.state.interests == []


def test_live_turns_add_the_beach_then_i_meant_akti(kb, index, weather):  # noqa: F811
    chat = Harness(kb, index, weather)
    chat.say(intents=["plan_itinerary"], constraints={"time_window": {"day": {"kind": "tomorrow"}, "start": "10:00", "end": "12:00"}})
    first = chat.say("add vouliagmeni beach", intents=["discover"], place_mentions=[{"role": "include", "text": "Vouliagmeni beach"}])
    assert first.blocks == ["plan"] and "Here are some places" not in first.reply
    assert chat.facts[-1]["FACTS"]["requested"][0]["status"] in ("left_out", "in_plan")  # the writer is told what happened, not left to guess
    second = chat.say("i meant akti vouliagmenis", intents=["chitchat"])
    assert second.kind == "blocks" and "You are welcome" not in second.reply and chat.session.state.requested_stops == ["akti_vouliagmeni"]


def test_a_requested_place_with_no_plan_this_turn_is_pending(kb):  # noqa: F811
    from tourist.orchestrator import _requested_status
    from tourist.state import TurnUpdate
    update = TurnUpdate(resolved=[{"asked_as": "beach", "id": "akti_vouliagmeni", "role": "include"}, {"asked_as": "x", "id": "plaka", "role": "ask_about"}])
    assert _requested_status(update, None, kb) == [{"asked_as": "beach", "resolved_to": "Akti Vouliagmeni (Vouliagmeni Municipal Beach)",
                                                    "status": "pending", "reason": "no plan was built in this turn"}]


class RateLimitError(Exception):
    """Named like the SDK's exception: the orchestrator recognises a rate limit by its type name or its message."""


def test_a_rate_limit_is_named_and_says_when_to_retry(chat):
    """Live: the free tier's 200,000-token daily cap ran out and the user saw the same message as for a network failure."""
    chat.say(intents=["plan_itinerary"], constraints=TOMORROW_5H)
    before = chat.session.state.model_dump()
    chat.script.append(RateLimitError("Error code: 429 - Rate limit reached ... on tokens per day (TPD): Limit 200000. Please try again in 1m1.344s."))
    from tourist.orchestrator import handle_turn
    r = handle_turn(chat.session, "anything", chat.deps)
    assert r.kind == "error" and "usage limit" in r.reply and "about 1m1.344s" in r.reply and "trouble reaching" not in r.reply
    assert r.error.startswith("RateLimitError:") and "TPD" in r.error and chat.session.state.model_dump() == before
    chat.script.append(RuntimeError("HTTP 429 rate limit"))  # recognised by message as well
    assert "usage limit" in handle_turn(chat.session, "again", chat.deps).reply
