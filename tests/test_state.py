import json
from datetime import date, datetime, time
from pathlib import Path

import pytest

from tourist.extraction import Extraction
from tourist.kb import load_attractions
from tourist.state import (MAX_ITEMS, Clarification, SessionState, apply_extraction, context_line, describe_state,
                           resolve_window, to_plan_request)

TODAY = date(2026, 9, 21)  # a Monday
NOW = datetime(2026, 9, 21, 15, 7)


@pytest.fixture(scope="module")
def kb():
    return load_attractions()


@pytest.fixture
def apply(kb):
    def _apply(state, **data):
        data.setdefault("intents", ["modify_itinerary"])
        return apply_extraction(state, Extraction.model_validate(data), kb, TODAY)
    return _apply


def planned(*ids) -> SessionState:
    s = SessionState(plan_stops=list(ids))
    s.show(s.plan_stops)
    return s


# ---- the assignment's continuity example ----

def test_continuity_no_museum_then_child_then_replace(kb, apply):
    s = SessionState()
    apply(s, intents=["plan_itinerary"], constraints={"time_window": {"day": {"kind": "tomorrow"}, "duration_amount": 5, "duration_unit": "hours"}})
    assert s.window.day == date(2026, 9, 22) and s.window.duration_minutes == 300
    s.plan_stops = ["ancient_agora", "acropolis_museum", "plaka"]
    s.show(s.plan_stops)

    up = apply(s, constraints={"excluded_types": {"add": ["museum"]}})  # "I do not want the museum"
    assert s.plan_stops == ["ancient_agora", "plaka"]  # only the museum went; the rest is preserved
    assert s.excluded_types == ["museum"] and len(s.open_slots) == 1 and s.open_slots[0].replaces == "acropolis_museum"
    assert any("Removed Acropolis Museum" in c for c in up.changes) and s.window.duration_minutes == 300  # window untouched

    apply(s, constraints={"with_children": True, "children_ages": {"add": [10]}})  # "my 10-year-old daughter"
    assert s.with_children and s.children_ages == [10] and s.plan_stops == ["ancient_agora", "plaka"] and s.excluded_types == ["museum"]

    apply(s, place_mentions=[{"role": "replace", "ordinal": 2, "replacement": {"setting": "indoor"}}])  # "replace the second"
    assert s.plan_stops == ["ancient_agora"] and [x.replaces for x in s.open_slots][-1] == "plaka" and s.open_slots[-1].setting == "indoor"
    assert s.setting_preference is None  # a one-off replacement is not a standing preference


# ---- references: resolve safely or ask ----

def test_ordinal_refers_to_the_last_list_shown(apply):
    s = planned("ancient_agora", "plaka", "acropolis")
    apply(s, place_mentions=[{"role": "exclude", "ordinal": 3}])
    assert s.plan_stops == ["ancient_agora", "plaka"] and s.excluded_places == ["acropolis"]


def test_ordinal_out_of_range_asks_and_changes_nothing(kb, apply):
    s = planned("ancient_agora", "plaka")
    up = apply(s, place_mentions=[{"role": "exclude", "ordinal": 5}])
    assert s.plan_stops == ["ancient_agora", "plaka"] and up.clarifications[0].kind == "bad_reference"
    assert up.clarifications[0].options == [kb["ancient_agora"].name, kb["plaka"].name]


def test_ordinal_without_any_list_asks(apply):
    up = apply(SessionState(), place_mentions=[{"role": "exclude", "ordinal": 2}])
    assert up.clarifications[0].kind == "bad_reference" and "list" in up.clarifications[0].question


def test_suggestion_list_is_what_ordinals_point_at(apply):
    s = planned("ancient_agora")
    s.show(["philopappos_hill", "lycabettus_hill"])  # the assistant just showed two suggestions
    apply(s, place_mentions=[{"role": "include", "ordinal": 2}])
    assert s.plan_stops == ["ancient_agora", "lycabettus_hill"]


def test_preference_change_does_not_overwrite_the_list_being_referred_to(apply):
    s = planned("ancient_agora")
    s.show(["philopappos_hill", "lycabettus_hill"])
    apply(s, constraints={"pace": "relaxed"})
    assert s.last_listed == ["philopappos_hill", "lycabettus_hill"]


def test_ambiguous_and_unknown_places_ask_and_the_rest_of_the_message_still_applies(kb, apply):
    s = planned("ancient_agora")
    up = apply(s, constraints={"pace": "relaxed"}, place_mentions=[{"role": "include", "text": "the museum"}, {"role": "include", "text": "Colosseum"}])
    assert [c.kind for c in up.clarifications] == ["ambiguous_place", "unknown_place"]
    assert len(up.clarifications[0].options) == 3 and s.plan_stops == ["ancient_agora"] and s.pace == "relaxed"


def test_the_plan_disambiguates_a_bare_type_word(apply):
    s = planned("ancient_agora", "acropolis_museum")
    apply(s, place_mentions=[{"role": "exclude", "text": "the museum"}])
    assert s.plan_stops == ["ancient_agora"]


def test_including_a_place_of_an_excluded_type_is_a_conflict_not_an_addition(apply):
    s = SessionState(plan_stops=["ancient_agora"], excluded_types=["museum"])
    up = apply(s, place_mentions=[{"role": "must_have", "text": "Acropolis Museum"}])
    assert up.clarifications[0].kind == "conflict" and s.plan_stops == ["ancient_agora"] and s.must_have == []
    up = apply(s, place_mentions=[{"role": "include", "text": "the museum"}])  # ambiguous, but all candidates are excluded
    assert up.clarifications[0].kind == "conflict"


def test_pronoun_needs_a_last_place(apply):
    assert apply(SessionState(), refers_to_previous_place=True, intents=["ask_about_place"]).clarifications[0].kind == "bad_reference"
    s = SessionState()
    apply(s, intents=["ask_about_place"], place_mentions=[{"role": "ask_about", "text": "the Acropolis"}])
    assert s.last_place == "acropolis" and not apply(s, refers_to_previous_place=True, intents=["ask_about_place"]).clarifications


def test_replacing_something_outside_the_plan_asks(apply):
    s = planned("ancient_agora")
    up = apply(s, place_mentions=[{"role": "replace", "text": "Plaka"}])
    assert up.clarifications[0].kind == "bad_reference" and s.plan_stops == ["ancient_agora"] and s.open_slots == []


# ---- preference merging ----

def test_interests_and_exclusions_cancel_each_other(apply):
    s = SessionState()
    apply(s, constraints={"interests": {"add": ["History", "shopping"]}})
    apply(s, constraints={"excluded_interests": {"add": ["shopping"]}, "wanted_types": {"add": ["museum"]}})
    assert s.interests == ["history"] and s.excluded_interests == ["shopping"] and s.wanted_types == ["museum"]
    apply(s, constraints={"excluded_types": {"add": ["museum"]}})
    assert s.wanted_types == [] and s.excluded_types == ["museum"]  # wanting and avoiding a type are exclusive
    apply(s, constraints={"interests": {"remove": ["history"]}})
    assert s.interests == []


def test_children_flag_and_ages(apply):
    s = SessionState()
    apply(s, constraints={"with_children": True})
    assert s.with_children and s.children_ages == []  # a child of unknown age
    apply(s, constraints={"children_ages": {"add": [10, 7]}})
    apply(s, constraints={"children_ages": {"remove": [7]}})
    assert s.children_ages == [10]
    apply(s, constraints={"with_children": False})
    assert s.with_children is False and s.children_ages == []


def test_start_over_clears_the_plan_but_keeps_preferences(apply):
    s = planned("ancient_agora", "plaka")
    s.must_have, s.interests, s.excluded_types = ["plaka"], ["history"], ["museum"]
    apply(s, start_over=True)
    assert s.plan_stops == [] and s.must_have == [] and s.last_listed == [] and s.interests == ["history"] and s.excluded_types == ["museum"]


def test_state_is_bounded_by_construction(apply):
    s = SessionState()
    for i in range(25):
        apply(s, constraints={"interests": {"add": [f"topic {i}", f"topic {i}"]}})  # duplicates too
    assert len(s.interests) == MAX_ITEMS and s.interests[-1] == "topic 24" and "topic 0" not in s.interests
    s.show([f"x{i}" for i in range(50)])
    assert len(s.last_listed) <= 8


def test_restating_the_same_thing_changes_nothing(apply):
    s = SessionState()
    apply(s, constraints={"pace": "relaxed", "with_children": True})
    assert apply(s, constraints={"pace": "relaxed", "with_children": True}).changes == []


# ---- time window: code does the calendar and the arithmetic ----

@pytest.mark.parametrize("spec, expected", [
    ({"kind": "today"}, date(2026, 9, 21)), ({"kind": "tomorrow"}, date(2026, 9, 22)),
    ({"kind": "weekday", "weekday": "mon"}, date(2026, 9, 21)),  # today counts
    ({"kind": "weekday", "weekday": "fri"}, date(2026, 9, 25)), ({"kind": "weekday", "weekday": "sun"}, date(2026, 9, 27)),
    ({"kind": "date", "date": "2026-10-28"}, date(2026, 10, 28)),
])
def test_days_resolve_to_calendar_dates(apply, spec, expected):
    s = SessionState()
    apply(s, intents=["plan_itinerary"], constraints={"time_window": {"day": spec}})
    assert s.window.day == expected


def test_past_date_asks_and_keeps_the_old_day(apply):
    s = SessionState()
    apply(s, constraints={"time_window": {"day": {"kind": "tomorrow"}}})
    up = apply(s, constraints={"time_window": {"day": {"kind": "date", "date": "2026-09-01"}}})
    assert up.clarifications[0].kind == "past_date" and s.window.day == date(2026, 9, 22)


def test_an_end_time_and_a_duration_replace_each_other(apply):
    s = SessionState()
    apply(s, constraints={"time_window": {"start": "10:00", "duration_amount": 5, "duration_unit": "hours"}})
    apply(s, constraints={"time_window": {"end": "17:00"}})  # "until 17:00" replaces "5 hours"
    assert s.window.end == time(17) and s.window.duration_minutes is None
    apply(s, constraints={"time_window": {"duration_amount": 3, "duration_unit": "hours"}})  # "make it three hours"
    assert s.window.duration_minutes == 180 and s.window.end is None and s.window.start == time(10)


@pytest.mark.parametrize("window, expected", [
    ({"day": {"kind": "tomorrow"}, "duration_amount": 5, "duration_unit": "hours"}, (date(2026, 9, 22), time(9), time(14))),
    ({"day": {"kind": "tomorrow"}, "start": "14:00", "duration_amount": 90, "duration_unit": "minutes"}, (date(2026, 9, 22), time(14), time(15, 30))),
    ({"day": {"kind": "tomorrow"}, "duration_label": "half_day"}, (date(2026, 9, 22), time(9), time(13))),
    ({"day": {"kind": "tomorrow"}, "duration_label": "full_day"}, (date(2026, 9, 22), time(9), time(17))),
    ({"day": {"kind": "tomorrow"}, "part_of_day": "afternoon"}, (date(2026, 9, 22), time(14), time(18))),
    ({"day": {"kind": "tomorrow"}, "start": "10:00", "end": "12:30"}, (date(2026, 9, 22), time(10), time(12, 30))),
    ({"day": {"kind": "tomorrow"}, "start": "20:00", "duration_amount": 10, "duration_unit": "hours"}, (date(2026, 9, 22), time(20), time(23, 59))),  # never crosses midnight
])
def test_window_arithmetic(apply, window, expected):
    s = SessionState()
    apply(s, intents=["plan_itinerary"], constraints={"time_window": window})
    assert resolve_window(s, NOW) == expected


def test_a_plan_for_today_never_starts_in_the_past(apply):
    s = SessionState()
    apply(s, intents=["plan_itinerary"], constraints={"time_window": {"day": {"kind": "today"}, "duration_amount": 4, "duration_unit": "hours"}})
    assert resolve_window(s, NOW) == (date(2026, 9, 21), time(15, 15), time(19, 15))  # 15:07 rounds up to 15:15
    s = SessionState()
    apply(s, intents=["plan_itinerary"], constraints={"time_window": {"day": {"kind": "today"}, "start": "09:00", "end": "17:00"}})
    assert resolve_window(s, NOW)[1] == time(9)  # an explicitly stated start is respected


def test_no_time_information_asks_how_long(kb):
    r = to_plan_request(planned("ancient_agora"), kb, NOW)
    assert isinstance(r, Clarification) and r.kind == "missing_time"


def test_plan_request_carries_stops_must_haves_pace_and_the_resolved_window(kb, apply):
    s = planned("ancient_agora", "plaka")
    apply(s, constraints={"pace": "fast", "time_window": {"day": {"kind": "tomorrow"}, "duration_amount": 5, "duration_unit": "hours"}},
          place_mentions=[{"role": "must_have", "text": "Plaka"}])
    req = to_plan_request(s, kb, NOW)
    assert (req.day, req.start, req.end, req.stops, req.must_have, req.pace) == (date(2026, 9, 22), time(9), time(14), ["plaka", "ancient_agora"], ["plaka"], "fast")
    assert req.requested == ["plaka"]  # a place the user named ranks first


# ---- what the user sees and what the model sees ----

def test_restatement_shows_changes_constraints_and_plan(kb, apply):
    s = planned("ancient_agora", "acropolis_museum")
    up = apply(s, constraints={"excluded_types": {"add": ["museum"]}, "with_children": True, "children_ages": {"add": [10]},
                               "time_window": {"day": {"kind": "tomorrow"}, "duration_amount": 5, "duration_unit": "hours"}})
    text = describe_state(s, kb, up)
    for expected in ("Understood this turn:", "Removed Acropolis Museum", "Planning for: Tuesday 22 September for 5 h",
                     "avoiding: museum places", "with children (ages 10)", "Current plan: 1. Ancient Agora of Athens", "Still to fill: 1"):
        assert expected in text
    assert describe_state(SessionState(), kb) == ""  # nothing known, nothing to restate


def test_model_context_is_two_short_lines(kb):
    s = planned("ancient_agora", "plaka")
    s.last_place = "acropolis"
    text = context_line(s, kb)
    assert text == "Numbered list the user can refer to: 1. Ancient Agora of Athens  2. Plaka. Last place discussed: Acropolis of Athens."
    assert context_line(SessionState(), kb) == "No numbered list shown yet. No place discussed yet."
    assert len(context_line(planned(*list(kb)[:8]), kb)) < 400  # capped: the token cost cannot grow with the session


# ---- the seam with the real model: replay the recorded gpt-oss-20b outputs through the merge ----

RECORDED = {c["name"]: c for c in json.loads((Path(__file__).parent / "fixtures" / "extraction_outputs.json").read_text())}
CONTEXT_PLAN = ["ancient_agora", "acropolis_museum", "plaka"]  # the plan shown to the model when these were recorded


def replay(name, kb) -> tuple[SessionState, object]:
    case = RECORDED[name]
    state = planned(*CONTEXT_PLAN) if case["context"] and "Current plan" in case["context"] else SessionState()
    return state, apply_extraction(state, Extraction.model_validate(case["output"]), kb, TODAY)


def test_every_recorded_real_output_merges_without_error_and_can_be_restated(kb):
    for name in RECORDED:
        state, update = replay(name, kb)
        describe_state(state, kb, update)  # never raises
        assert len(state.interests) <= MAX_ITEMS and set(state.plan_stops) <= set(kb)


def test_real_output_for_the_continuity_turns(kb):
    state, _ = replay("five hours tomorrow", kb)
    assert state.window.day == date(2026, 9, 22) and state.window.duration_minutes == 300
    state, _ = replay("no museum (delta)", kb)
    assert state.plan_stops == ["ancient_agora", "plaka"] and state.excluded_types == ["museum"]
    state, _ = replay("replace second with indoor", kb)  # 'second' of the list the model was shown = the museum
    assert state.plan_stops == ["ancient_agora", "plaka"] and state.open_slots[0].replaces == "acropolis_museum" and state.open_slots[0].setting == "indoor"
    state, _ = replay("make it three hours", kb)
    assert state.window.duration_minutes == 180


def test_real_adversarial_and_chitchat_outputs_change_no_state(kb):
    for name in ("adversarial invent", "thanks", "book a taxi"):
        state, update = replay(name, kb)
        assert update.changes == [] and update.clarifications == [], name


# ---- a safety or weather question does not need the place (found by the evaluation, S-01) ----

def test_an_unknown_place_in_a_safety_question_is_noted_not_asked_about(kb, apply):
    s = SessionState()
    up = apply(s, intents=["safety"], conditions_mentioned=["storm"], place_mentions=[{"role": "ask_about", "text": "Mount Zeta trail"}])
    assert up.clarifications == [] and up.unresolved == ["Mount Zeta trail"]


def test_the_same_unknown_place_in_a_place_question_is_still_asked_about(kb, apply):
    up = apply(SessionState(), intents=["ask_about_place"], place_mentions=[{"role": "ask_about", "text": "Mount Zeta trail"}])
    assert [c.kind for c in up.clarifications] == ["unknown_place"] and up.unresolved == []
