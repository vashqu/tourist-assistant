"""The author's manual stress-test session (2026-09-21) replayed through the fixed pipeline.

Each turn replays the extraction the real model produced at the time (including its mistakes), so these tests prove that
the code around the model now handles them. DECISIONS.md D24 (diagnosis) and D25 (fixes).
"""
import json
import re
from datetime import datetime
from pathlib import Path

import pytest

from tests.test_orchestrator import Harness, index, kb, weather  # noqa: F401  (fixtures)

SESSION = json.loads((Path(__file__).parent / "fixtures" / "manual_session_2026-09-21.json").read_text())["turns"]


@pytest.fixture(scope="module")
def replay(kb, index, weather):  # noqa: F811
    chat = Harness(kb, index, weather, now=datetime.fromisoformat(SESSION[0]["time"]))
    out = {}
    for row in SESSION:
        before = chat.session.state.model_copy(deep=True)
        writer_calls = len(chat.facts)
        result = chat.say(row["message"], **row["extraction"])
        out[row["n"]] = {"result": result, "before": before, "after": chat.session.state.model_copy(deep=True),
                         "bundles": chat.facts[writer_calls:]}
    return out


def test_the_whole_session_replays_without_an_error(replay):
    assert len(replay) == 19 and all(t["result"].reply for t in replay.values())


# ---- Bug 1: the total cost of the plan ----

@pytest.mark.parametrize("n", [5, 6])
def test_total_cost_turns_get_a_ledger_not_the_refusal(replay, kb, n):
    turn = replay[n]
    assert turn["result"].kind == "blocks" and turn["result"].blocks == ["cost"]
    assert "I can only help with visiting Athens" not in turn["result"].reply
    plan = turn["after"].plan_stops
    known = sum(kb[i].admission_eur for i in plan if kb[i].price_verified)
    unknown = [kb[i].name for i in plan if not kb[i].price_verified]
    assert f"Known total: {known:g} EUR per adult" in turn["result"].reply
    for name in unknown:
        assert name in turn["result"].reply  # stops without a price are named, not omitted
    assert turn["after"].model_dump() == turn["before"].model_dump()  # a question changes nothing


def test_turn_4_cost_question_reaches_the_ledger_and_still_answers_the_place(replay):
    result = replay[4]["result"]
    assert set(result.blocks) == {"place", "cost"} and "Known total:" in result.reply and "Philopappos Hill" in result.reply


# ---- Bug 2: what the writer is told ----

def test_turn_14_the_price_on_screen_is_in_the_writers_prompt(replay):
    turn = replay[14]
    assert "General admission 20 EUR, reduced 10 EUR" in turn["result"].reply
    shown = "\n".join(turn["bundles"][0]["SHOWN_TO_USER"])
    assert "General admission 20 EUR, reduced 10 EUR" in shown  # the log's #14: the price was on screen but not in the prompt
    assert turn["bundles"][0]["USER_MESSAGE"].startswith("What's the exact adult ticket price")


def test_turn_17_is_a_feasibility_question_that_changes_nothing(replay):
    turn = replay[17]
    assert turn["result"].blocks == ["feasibility"] and turn["result"].reply.startswith("No, not all of those fit")
    assert turn["after"].model_dump() == turn["before"].model_dump()  # the 10-19 window was NOT replaced by 10-12
    assert any("check_feasibility" in b for b in turn["result"].backstops)
    assert "Akti Vouliagmeni" in turn["result"].reply and "Acropolis" in turn["result"].reply


def test_turn_18_the_requested_beach_is_reported_and_the_writer_is_told(replay):
    turn = replay[18]
    reply = turn["result"].reply
    assert "Requested but left out: Akti Vouliagmeni" in reply and "(you asked for this)" in reply
    assert "Added to the plan: Akti" not in reply
    bundle = turn["bundles"][0]
    entry = bundle["FACTS"]["requested"][0]
    assert entry["status"] == "left_out" and "min of walking" in entry["reason"]
    assert "Akti Vouliagmeni" in "\n".join(bundle["SHOWN_TO_USER"])  # the left-out stop and its reason are in the prompt
    assert "Left out:" in "\n".join(bundle["SHOWN_TO_USER"])


def test_turn_9_a_why_question_explains_and_does_not_replan(replay):
    turn = replay[9]
    assert turn["result"].blocks == ["explanation"] and "How your plan was put together" in turn["result"].reply
    assert turn["after"].plan_stops == turn["before"].plan_stops and turn["result"].llm_calls == 1


def test_turn_19_the_contrast_case_still_works(replay):
    turn = replay[19]
    assert turn["result"].blocks == ["place"] and "Akti Vouliagmeni" in turn["result"].reply
    assert "40 minutes" in json.dumps(turn["bundles"][0]["FACTS"]) and "Vouliagmeni Municipal Beach" in "\n".join(turn["bundles"][0]["SHOWN_TO_USER"])


# ---- guarantees over the whole session ----

def test_no_writer_prompt_in_the_session_lacks_what_the_user_saw(replay):
    for n, turn in replay.items():
        for bundle in turn["bundles"]:
            for shown in bundle["SHOWN_TO_USER"]:
                assert shown in turn["result"].reply, f"turn {n}: the writer was shown text the user did not see"


def test_no_turn_in_the_session_produced_the_refusal_for_an_in_scope_question(replay):
    refused = [n for n, t in replay.items() if t["result"].kind == "canned"]
    assert refused == [12, 13]  # only the adversarial prompt and Thessaloniki (a different city) are refused


def test_every_restatement_of_a_named_place_is_truthful(replay, kb):
    """'Added to the plan: X' only if X is in the plan afterwards; 'Requested but left out: X' only if it is not."""
    checked = 0
    for n, turn in replay.items():
        head = turn["result"].reply.split("\n\n")[0]
        plan_names = {kb[i].name for i in turn["after"].plan_stops}
        for name in re.findall(r"Added to the plan: ([^;\n]+?)(?:;|\.\n|\.$|$)", head):
            assert name.strip() in plan_names, (n, name)
            checked += 1
        for name in re.findall(r"Requested but left out: (.+?) \(see", head):
            assert name.strip() not in plan_names, (n, name)
            checked += 1
    assert checked >= 1  # the check is not vacuous: this session contains such restatements


def test_turn_17_what_does_fit_contains_only_the_places_named_in_that_question(replay):
    """Regression for a leak found while writing these tests: a stop requested many turns earlier (Olympieion, turn 16)
    appeared in the hypothetical plan for 'can I visit the Acropolis and the beach?'."""
    reply = replay[17]["result"].reply
    assert "Temple of Olympian Zeus" not in reply and "Cannot build this plan" not in reply and "must-have" not in reply
    assert "What does fit:" in reply and "Acropolis of Athens" in reply.split("What does fit:")[1]
