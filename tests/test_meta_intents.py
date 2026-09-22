from datetime import date

import pytest

from tourist.backstops import apply_backstops
from tourist.extraction import Extraction, resolve_sources
from tourist.render import render_cost_ledger, render_explanation, render_place_facts, render_status, render_suggestions
from tourist.state import SessionState

from tests.test_orchestrator import TOMORROW_5H, Harness, index, kb, weather  # noqa: F401  (fixtures)

# the 7-stop plan from the author's session (turn #4 of turns.jsonl)
LOGGED_PLAN = ["olympieion", "acropolis_museum", "acropolis", "roman_agora", "hadrians_library", "ancient_agora", "plaka"]


def ex(*intents, **kw) -> Extraction:
    return Extraction.model_validate({"intents": list(intents), **kw})


# ---- routing: the logged phrasings, all labelled `unsupported` by the real model ----

@pytest.mark.parametrize("message", ["can you tell me the total cost of this plan?", "No i mean the total day cost",
                                     "i meant if you add up the ticket costs of the current plan", "how much will all of this cost me?",
                                     "what is the total price of my itinerary?"])
def test_logged_cost_phrasings_reach_the_cost_handler(message):
    out, applied = apply_backstops(ex("unsupported"), message, has_plan=True)
    assert out.intents == ["ask_plan_cost"] and applied


def test_a_cost_question_keeps_the_place_it_came_with():
    """Log turn #4: 'yeah i like the philopapou one. can you tell me the total cost of this plan?'"""
    out, _ = apply_backstops(ex("ask_about_place", place_mentions=[{"role": "ask_about", "text": "Philopappos Hill"}]),
                             "yeah i think i like the philopapou one. can you tell me the total cost of this plan?", has_plan=True)
    assert set(out.intents) == {"ask_about_place", "ask_plan_cost"}


@pytest.mark.parametrize("message, intent", [("How much does the Acropolis Museum cost?", "ask_about_place"),
                                             ("What's the exact adult ticket price for the Acropolis Museum right now?", "ask_about_place"),
                                             ("why cant i visit akti vouliagmenis", "ask_about_place"),
                                             ("how long does the Acropolis take?", "ask_about_place")])
def test_place_questions_are_not_swallowed_by_the_meta_backstops(message, intent):
    assert apply_backstops(ex(intent), message, has_plan=True)[0].intents == [intent]


@pytest.mark.parametrize("message, host, expected", [("why did you move the plan like this?", "modify_itinerary", "explain_reordering"),
                                                     ("why is the museum last?", "discover", "explain_reordering"),
                                                     ("how long is the whole plan?", "discover", "query_status"),
                                                     ("how many stops are in my plan?", "unsupported", "query_status"),
                                                     ("what time does it end?", "unsupported", "query_status")])
def test_explain_and_status_questions(message, host, expected):
    assert apply_backstops(ex(host), message, has_plan=True)[0].intents == [expected]


def test_a_real_plan_change_is_never_turned_into_a_question():
    out, _ = apply_backstops(ex("modify_itinerary", constraints={"excluded_types": {"add": ["museum"]}}), "why not skip the museum", has_plan=True)
    assert out.intents == ["modify_itinerary"]


def test_without_a_plan_the_meta_backstops_do_nothing():
    assert apply_backstops(ex("unsupported"), "what is the total cost of my plan?", has_plan=False)[0].intents == ["unsupported"]


def test_meta_intents_need_no_planner_routing_or_weather():
    assert resolve_sources(ex("ask_plan_cost")).final == ["knowledge_base"]
    assert resolve_sources(ex("explain_reordering")).final == [] and resolve_sources(ex("query_status")).final == []


# ---- the ledger: exact arithmetic, nothing omitted silently ----

def test_the_logged_plan_is_a_partial_total_of_110_eur(kb):
    text = render_cost_ledger(LOGGED_PLAN, kb)
    assert "Known total: 110 EUR per adult, PARTIAL: 1 stop(s) have no confirmed price" in text
    for line in ("Temple of Olympian Zeus (Olympieion): 20 EUR (reduced 10 EUR)", "Acropolis of Athens: 30 EUR (reduced 15 EUR)",
                 "Roman Agora of Athens: 10 EUR (reduced 5 EUR)", "Hadrian's Library: 10 EUR"):
        assert line in text
    assert "Price not confirmed: Plaka (listed as free, but no source states a price)" in text  # named, not omitted, not counted as 0


def test_stated_free_and_unconfirmed_are_kept_apart(kb):
    text = render_cost_ledger(["philopappos_hill", "national_garden", "acropolis_museum"], kb)
    assert "Free (stated by the source): Philopappos Hill" in text and "National Garden (listed as free" in text
    assert "Known total: 20 EUR per adult, PARTIAL: 1" in text


def test_a_confirmed_free_only_plan_has_a_known_zero_total(kb):
    text = render_cost_ledger(["philopappos_hill"], kb)
    assert "Known total: 0 EUR per adult (all stops have a confirmed price)" in text
    assert "none of the stops has a confirmed price" not in text


def test_suggestions_label_an_unverified_price_instead_of_calling_it_free(kb):
    text = render_suggestions(["philopappos_hill", "lycabettus_hill"], kb)
    philopappos, lycabettus = text.splitlines()
    assert "free price" in philopappos
    assert "price unverified" in lycabettus and "free price" not in lycabettus


def test_always_open_describes_hours_without_claiming_physical_accessibility(kb):
    text = render_place_facts(kb["changing_of_the_guard"], date(2026, 9, 22), None, None)
    assert "no opening-hours restriction" in text
    assert "always accessible" not in text and "Access: unknown" in text


def test_a_plan_with_every_price_confirmed_says_so_and_multiplies_for_a_group(kb):
    text = render_cost_ledger(["acropolis", "roman_agora"], kb, adults=3)
    assert "all stops have a confirmed price" in text and "PARTIAL" not in text and "For 3 adults: 120 EUR" in text


def test_no_confirmed_price_means_no_total_not_zero(kb):
    text = render_cost_ledger(["plaka", "pangrati"], kb)
    assert "cannot give a total" in text and "Known total: 0" not in text


def test_an_empty_plan_has_nothing_to_add_up(kb):
    assert "do not have a plan yet" in render_cost_ledger([], kb)


def test_the_ledger_states_what_it_leaves_out(kb):
    assert "Not included: food, transport, and reduced-price or free-admission days" in render_cost_ledger(["acropolis"], kb)


# ---- end to end through the orchestrator ----

@pytest.fixture
def chat(kb, index, weather):  # noqa: F811
    return Harness(kb, index, weather)


def test_total_cost_question_is_answered_from_the_plan_not_refused(chat, kb):
    chat.say(intents=["plan_itinerary"], constraints=TOMORROW_5H)
    plan = list(chat.session.state.plan_stops)
    r = chat.say("No i mean the total day cost", intents=["unsupported"])  # exactly what the real model returned
    assert r.kind == "blocks" and r.blocks == ["cost"] and "I can only help with visiting Athens" not in r.reply
    expected = sum(kb[i].admission_eur for i in plan if kb[i].price_verified)
    assert f"Known total: {expected:g} EUR per adult" in r.reply and r.llm_calls == 1  # no writer call for a ledger
    assert any("ask_plan_cost" in b for b in r.backstops)


def test_cost_question_without_a_plan_says_so(chat):
    r = chat.say("what is the total cost of my plan?", intents=["unsupported"])
    assert r.kind == "canned"  # no plan: the backstop stays out of it and the refusal stands


def test_status_and_explanation_after_a_change(chat, kb):
    chat.say(intents=["plan_itinerary"], constraints=TOMORROW_5H)
    before = list(chat.session.state.plan_stops)
    chat.say(intents=["modify_itinerary"], constraints={"excluded_types": {"add": ["museum"]}})
    assert chat.session.state.previous_plan == before and chat.session.state.itinerary is not None
    why = chat.say("why did you move the plan like this?", intents=["modify_itinerary"])
    assert why.blocks == ["explanation"] and "Before:" in why.reply and "Now:" in why.reply and "I replaced Acropolis Museum" in why.reply
    assert chat.session.state.plan_stops != before  # explaining did not change the plan
    status = chat.say("how long is the whole plan?", intents=["discover"])
    assert status.blocks == ["status"] and "stops, from 09:00 to" in status.reply and "walking" in status.reply


def test_explanation_and_status_without_a_plan(kb):
    assert "do not have a plan yet" in render_status(SessionState(), kb) and "nothing to explain" in render_explanation(SessionState(), kb)
