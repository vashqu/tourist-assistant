import json
from pathlib import Path
from types import SimpleNamespace
from typing import get_args

import pytest
from pydantic import ValidationError

from tourist import models
from tourist.extraction import (Extraction, ExtractionFailed, build_messages, compact_schema, extract, resolve_sources)


def parse(**data) -> Extraction:
    return Extraction.model_validate(data)


class FakeGroq:
    """Stands in for the Groq client: returns queued replies and records every call."""
    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []
        self.chat = self.completions = self

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=self.replies.pop(0)))])


# ---- the assignment's continuity example, as deltas ----

def test_continuity_example_is_three_small_deltas():
    t1 = parse(intents=["plan_itinerary"], constraints={"time_window": {"day": {"kind": "tomorrow"}, "duration_amount": 5, "duration_unit": "hours"}})
    t2 = parse(intents=["modify_itinerary"], constraints={"excluded_types": {"add": ["museum"]}})
    t3 = parse(intents=["modify_itinerary"], constraints={"with_children": True, "children_ages": {"add": [10]}})
    assert t1.constraints.time_window.duration_amount == 5 and t1.constraints.excluded_types.add == []
    assert t2.constraints.time_window is None and t2.constraints.excluded_types.add == ["museum"]  # nothing else restated
    assert t3.constraints.children_ages.add == [10] and t3.constraints.excluded_types.add == []


def test_ordinal_reference_and_replacement_are_scoped_to_one_edit():
    ex = parse(intents=["modify_itinerary"], place_mentions=[{"role": "replace", "ordinal": 2, "replacement": {"setting": "indoor"}}])
    assert ex.place_mentions[0].ordinal == 2 and ex.constraints.setting_preference is None


# ---- validators ----

@pytest.mark.parametrize("day", [{"kind": "weekday"}, {"kind": "date"}, {"kind": "date", "date": "22/09/2026"},
                                 {"kind": "tomorrow", "weekday": "mon"}, {"kind": "someday"}])
def test_bad_day_specs_are_rejected(day):
    with pytest.raises(ValidationError):
        parse(intents=["plan_itinerary"], constraints={"time_window": {"day": day}})


@pytest.mark.parametrize("window", [{"start": "9am"}, {"start": "14:00", "end": "13:00"}, {"duration_amount": 5},
                                    {"duration_amount": 0, "duration_unit": "hours"}, {"duration_unit": "hours"}])
def test_bad_time_windows_are_rejected(window):
    with pytest.raises(ValidationError):
        parse(intents=["plan_itinerary"], constraints={"time_window": window})


def test_children_ages_must_be_plausible():
    with pytest.raises(ValidationError):
        parse(intents=["plan_itinerary"], constraints={"children_ages": {"add": [45]}})


@pytest.mark.parametrize("mention", [{"role": "include"}, {"role": "include", "text": "x", "replacement": {"setting": "indoor"}},
                                     {"role": "ask_about", "ordinal": 0}, {"role": "visit", "text": "x"}])
def test_bad_place_mentions_are_rejected(mention):
    with pytest.raises(ValidationError):
        parse(intents=["discover"], place_mentions=[mention])


def test_misspelled_fields_fail_loudly_instead_of_losing_a_constraint():
    with pytest.raises(ValidationError, match="child_age"):
        parse(intents=["plan_itinerary"], constraints={"child_age": 10})


@pytest.mark.parametrize("intents", [[], ["book_hotel"]])
def test_intents_must_be_present_and_known(intents):
    with pytest.raises(ValidationError):
        parse(intents=intents)


def test_null_for_an_empty_container_is_accepted():
    ex = parse(intents=["ask_about_place"], place_mentions=None, conditions_mentioned=None,
               constraints={"interests": None, "excluded_types": None, "children_ages": None, "time_window": None})
    assert ex.place_mentions == [] and ex.constraints.interests.add == [] and ex.constraints.time_window is None


def test_constraint_fields_written_at_the_top_level_are_moved_inside():
    ex = parse(intents=["discover"], with_children=True, adults=None, children_ages={"add": [10]})  # the model flattened them
    assert ex.constraints.with_children is True and ex.constraints.children_ages.add == [10]
    ex = parse(intents=["discover"], constraints={"with_children": False}, with_children=True)  # an explicit nested value wins
    assert ex.constraints.with_children is False
    with pytest.raises(ValidationError):  # hoisting does not weaken validation
        parse(intents=["discover"], children_ages={"add": [45]})


def test_null_is_still_rejected_for_a_required_field():
    with pytest.raises(ValidationError):
        parse(intents=None)


def test_vocabularies_are_shared_with_the_knowledge_base():
    from tourist.extraction import Constraints
    assert set(get_args(models.PlaceType)) == set(get_args(models.Attraction.model_fields["type"].annotation))
    assert set(get_args(models.Condition)) == set(get_args(models.PracticalNote.model_fields["triggers"].annotation.__args__[0]))
    assert "viewpoint" in get_args(models.PlaceType) and Constraints.model_fields["max_price_tier"].annotation is not None


# ---- dispatch: code owns execution; the LLM's request is telemetry ----

def test_forgetting_the_weather_cannot_skip_the_weather():
    ex = parse(intents=["plan_itinerary"], data_sources=["knowledge_base"])  # the model forgot weather, routing, planner
    r = resolve_sources(ex)
    assert {"weather", "planner", "routing", "knowledge_base"} <= set(r.final)
    assert r.missing_from_llm == ["planner", "routing", "weather"]  # logged: a tool-selection error to measure


def test_extra_requested_sources_are_flagged_but_not_dispatched():
    r = resolve_sources(parse(intents=["ask_about_place"], data_sources=["knowledge_base", "weather"]))
    assert r.final == ["knowledge_base"] and r.extra_from_llm == ["weather"] and r.missing_from_llm == []


def test_pure_fact_question_does_not_need_weather_or_planner():
    assert resolve_sources(parse(intents=["ask_about_place"])).final == ["knowledge_base"]


def test_fact_question_about_a_day_needs_the_forecast():
    ex = parse(intents=["ask_about_place"], constraints={"time_window": {"day": {"kind": "today"}, "start": "17:00"}})
    assert set(resolve_sources(ex).final) == {"knowledge_base", "weather"}  # "should I visit at 17:00 today?"


def test_mentioning_weather_conditions_brings_weather_and_safety_notes():
    r = resolve_sources(parse(intents=["plan_itinerary"], conditions_mentioned=["heat"]))
    assert {"weather", "safety_notes"} <= set(r.final)


@pytest.mark.parametrize("intent", ["chitchat", "unsupported"])
def test_no_sources_for_chitchat_or_unsupported(intent):
    assert resolve_sources(parse(intents=[intent])).final == []  # an "invent an attraction" request retrieves nothing


def test_several_intents_take_the_union():
    r = resolve_sources(parse(intents=["weather", "modify_itinerary"]))
    assert set(r.required) == {"weather", "planner", "routing", "knowledge_base"}


# ---- prompt ----

def test_compact_schema_mentions_every_field_and_is_much_smaller_than_the_full_schema():
    text = compact_schema()
    assert all(f'"{name}"' in text for name in Extraction.model_fields)
    assert all(f'"{name}"' in text for name in ("time_window", "children_ages", "excluded_types", "replacement", "ordinal"))
    assert "museum" in text and "viewpoint" in text and len(text) < len(json.dumps(Extraction.model_json_schema())) * 0.6


def test_prompt_carries_the_context_and_the_schema():
    system, user = build_messages("Replace the second one.", "Current plan: 1. Agora 2. Plaka")
    assert "Current plan: 1. Agora 2. Plaka" in system["content"] and "plan_itinerary" in system["content"]
    assert system["content"].index("plan_itinerary") < system["content"].index("Current plan")  # static prefix first: cache-friendly
    assert user == {"role": "user", "content": "Replace the second one."}


# ---- the call: one retry that shows the model its own error ----

GOOD = json.dumps({"intents": ["chitchat"]})


def test_valid_reply_needs_one_call_in_json_mode():
    client = FakeGroq(GOOD)
    assert extract(client, "Thanks!").intents == ["chitchat"] and len(client.calls) == 1
    assert client.calls[0]["response_format"] == {"type": "json_object"} and client.calls[0]["temperature"] == 0


def test_invalid_reply_is_retried_with_the_validation_error():
    client = FakeGroq('{"intents": ["dance"]}', GOOD)
    assert extract(client, "Thanks!").intents == ["chitchat"] and len(client.calls) == 2
    assert "invalid" in client.calls[1]["messages"][-1]["content"] and "intents" in client.calls[1]["messages"][-1]["content"]


def test_two_invalid_replies_raise_extraction_failed():
    with pytest.raises(ExtractionFailed):
        extract(FakeGroq("not json", '{"intents": []}'), "Thanks!")


# ---- regression: real gpt-oss-20b outputs recorded by scripts/extraction_smoke.py ----

RECORDED = json.loads((Path(__file__).parent / "fixtures" / "extraction_outputs.json").read_text())


def test_every_recorded_model_output_still_validates_against_the_schema():
    """If the schema changes, this fails until the recordings are regenerated (uv run python -m scripts.extraction_smoke)."""
    assert len(RECORDED) >= 19
    for case in RECORDED:
        assert "FAILED" not in case["output"], f"{case['name']}: the model's reply did not validate"
        resolve_sources(Extraction.model_validate(case["output"]))


def test_recorded_dev_set_pass_rate():
    """The smoke set is a DEV set (prompt examples were tuned against its failures), so this is a regression
    floor, not an accuracy claim. A held-out set belongs to the evaluation phase."""
    assert sum(c["ok"] for c in RECORDED) / len(RECORDED) >= 0.85  # two full runs both scored 17/19, with different misses
