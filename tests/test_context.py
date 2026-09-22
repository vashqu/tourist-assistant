import json
import re

import pytest

from tourist.context import BlockContext, TurnContext
from tourist.writer import WRITER_SYSTEM, check_numbers, normalize_citations, validate_citations

from tests.test_orchestrator import TOMORROW_5H, Harness, index, kb, weather  # noqa: F401  (fixtures)


@pytest.fixture
def chat(kb, index, weather):  # noqa: F811
    return Harness(kb, index, weather)


# ---- one object feeds both the screen and the model ----

def test_reply_and_writer_prompt_come_from_the_same_object():
    ctx = TurnContext("Planning for: Tuesday.", [BlockContext("plan", "Your plan:\n  09:00-10:00 Acropolis", {"kind": "plan"}), BlockContext("cost", "Total: 30 EUR")],
                      footer="Sources: x", trailer="(partly unsupported)", requested=[{"asked_as": "beach", "status": "left_out"}], sources={"a_01": "A"})
    bundle = ctx.writer_bundle("hello " * 100)
    assert bundle["SHOWN_TO_USER"] == ["Planning for: Tuesday.", "Your plan:\n  09:00-10:00 Acropolis", "Total: 30 EUR", "(partly unsupported)"]
    assert len(bundle["USER_MESSAGE"]) == 300 and bundle["FACTS"]["requested"][0]["status"] == "left_out" and bundle["FACTS"]["sources"] == {"a_01": "A"}
    reply = ctx.render("Nice plan.")
    assert reply.index("Your plan:") < reply.index("Nice plan.") < reply.index("(partly unsupported)") < reply.index("Sources: x")  # trailer follows the commentary
    for line in bundle["SHOWN_TO_USER"]:
        assert line in reply  # nothing shown to the writer is missing on screen, and vice versa


def test_the_writer_receives_exactly_what_the_user_sees(chat):
    chat.say("I have five hours tomorrow.", intents=["plan_itinerary"], constraints=TOMORROW_5H)
    reply = chat.say("Tell me about the Acropolis Museum price", intents=["ask_about_place"], place_mentions=[{"role": "ask_about", "text": "Acropolis Museum"}]).reply
    bundle = chat.facts[-1]
    shown = "\n\n".join(bundle["SHOWN_TO_USER"])
    assert "General admission 20 EUR, reduced 10 EUR" in shown  # the Bug 2 fact: the price is in the writer's prompt
    for line in bundle["SHOWN_TO_USER"]:
        assert line in reply
    assert set(bundle) == {"USER_MESSAGE", "SHOWN_TO_USER", "FACTS"}


def test_plan_turn_bundle_carries_the_timetable_and_the_left_out_reasons(chat):
    chat.say("I have five hours tomorrow.", intents=["plan_itinerary"], constraints=TOMORROW_5H)
    shown = "\n".join(chat.facts[0]["SHOWN_TO_USER"])
    assert re.search(r"\d\d:\d\d-\d\d:\d\d", shown) and "Your plan for Tuesday 22 September" in shown
    assert not re.search(r"\d\d:\d\d", json.dumps(chat.facts[0]["FACTS"]))  # the structured facts themselves stay time-free


def test_the_prompt_forbids_denying_what_is_on_screen_and_equating_places():
    assert "strictly forbidden to say you do not have information that appears in either" in WRITER_SYSTEM
    assert "SHOWN_TO_USER" in WRITER_SYSTEM and "one place covers, includes or satisfies a request for a different place" in WRITER_SYSTEM
    assert "ASCII square brackets" in WRITER_SYSTEM and "left_out or not_added" in WRITER_SYSTEM


# ---- the numeric grounding check that compensates for showing the writer times and prices ----

def test_a_sentence_with_a_time_or_price_that_was_not_shown_is_removed(chat):
    chat.writer_reply = "It is a landmark [acropolis_official_01]. It opens at 07:30 and costs 99 EUR. The walk takes 45 minutes."
    r = chat.say(intents=["ask_about_place"], place_mentions=[{"role": "ask_about", "text": "the Acropolis"}])
    assert "07:30" not in r.reply and "99 EUR" not in r.reply and "45 minutes" not in r.reply and "It is a landmark" in r.reply
    assert len(r.ungrounded) == 2


def test_figures_that_were_shown_are_allowed():
    shown = "Open 08:00-19:00. Price: Full 30 EUR. walk 9 min"
    clean, removed = check_numbers("Opening at 08:00 and 30 EUR are as shown, a 9 min walk.", shown)
    assert removed == [] and "30 EUR" in clean
    assert check_numbers("It closes at 19:30.", shown)[1] == ["It closes at 19:30."]


def test_spelling_differences_do_not_cause_false_alarms():
    assert check_numbers("It costs 30.0 EUR.", "Price 30 EUR")[1] == []
    assert check_numbers("Open from 8:00.", "Open 08:00-19:00")[1] == []
    assert check_numbers("Open from 08:00.", "Open 8:00-19:00")[1] == []
    assert check_numbers("It costs 30.5 EUR.", "Price 30 EUR")[1] == ["It costs 30.5 EUR."]  # a genuinely different figure is still caught


def test_written_prices_and_durations_cannot_bypass_the_number_check():
    assert check_numbers("It costs fifty euros.", "Price 30 EUR")[1] == ["It costs fifty euros."]
    assert check_numbers("Allow forty-five minutes.", "Visit 45 min")[1] == []
    assert check_numbers("Allow forty six minutes.", "Visit 45 min")[1] == ["Allow forty six minutes."]


# ---- citation normaliser: every bracket style, validated ----

ALLOWED = {"akti_vouliagmeni_official_01", "acropolis_official_01"}


@pytest.mark.parametrize("tag", ["【{}】", "［{}］", "⟨{}⟩", "〈{}〉", "〔{}〕", "❨{}❩", "({})", "[{}]"])
def test_every_bracket_style_is_normalised_and_validated(tag):
    ok = validate_citations("Far away " + tag.format("akti_vouliagmeni_official_01") + ".", ALLOWED)
    assert ok == ("Far away [akti_vouliagmeni_official_01].", ["akti_vouliagmeni_official_01"], [])
    bad = validate_citations("Far away " + tag.format("made_up_id_99") + ".", ALLOWED)
    assert bad == ("Far away.", [], ["made_up_id_99"])  # an invented id in ANY style is removed and reported


def test_the_full_width_bug_from_the_log_is_closed():
    """Log turns #1 and #19: the writer used 【id】 and the old validator reported cited=[] and invalid=[]."""
    text = "so it requires a separate trip【akti_vouliagmeni_official_01】 and more【made_up_id_99】."
    clean, cited, invalid = validate_citations(text, ALLOWED)
    assert cited == ["akti_vouliagmeni_official_01"] and invalid == ["made_up_id_99"] and "【" not in clean


def test_multi_id_tags_prefixes_and_ordinary_brackets():
    assert normalize_citations("both 【acropolis_official_01, akti_vouliagmeni_official_01】") == "both [acropolis_official_01] [akti_vouliagmeni_official_01]"
    assert normalize_citations("【source_id: acropolis_official_01】") == "[acropolis_official_01]"
    assert normalize_citations("a 【note】 and (see above) and ⟨x y⟩") == "a 【note】 and (see above) and ⟨x y⟩"  # not citations: untouched
    assert validate_citations("half [acropolis_official_01, made_up_id_99]", ALLOWED) == ("half [acropolis_official_01]", ["acropolis_official_01"], ["made_up_id_99"])
