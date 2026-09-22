"""The evaluation dataset runs in CI, and the harness is proven able to fail (an evaluation that cannot fail proves nothing)."""
import copy

import pytest

from evals.harness import Env, load_dataset, run_case, run_dataset
from evals.run_evals import METRICS, main, review_sheet, scorecard

REQUIRED = {"factual", "recommendation", "itinerary", "constraint", "personalisation", "weather_aware", "follow_up", "unsupported", "impossible", "adversarial"}


@pytest.fixture(scope="module")
def dataset():
    return load_dataset()


@pytest.fixture(scope="module")
def env():
    with Env() as e:
        yield e


@pytest.fixture(scope="module")
def results(dataset, env):
    return run_dataset(dataset, env)


# ---- the dataset itself ----

def test_dataset_shape_matches_the_assignment(dataset):
    cases = dataset["cases"]
    assert 15 <= len(cases) <= 25  # "~15-20 representative requests"
    assert len({c["id"] for c in cases}) == len(cases)
    assert REQUIRED <= {c["category"] for c in cases}  # every category sec. 07 names
    assert sum(c["category"] == "adversarial" for c in cases) >= 1  # "at least one adversarial instruction"
    known = {m[0] for m in METRICS}
    for c in cases:
        assert c["expected_behavior"] and c["assignment_ref"] and set(c["metrics"]) <= known, c["id"]
        assert c["turns"] and all(t["extraction_source"] in ("recorded", "authored") and t["expect"] for t in c["turns"]), c["id"]


def test_half_of_the_turns_replay_real_model_output(dataset):
    turns = [t for c in dataset["cases"] for t in c["turns"]]
    recorded = sum(t["extraction_source"] == "recorded" for t in turns)
    assert recorded >= len(turns) * 0.4  # mistakes of the real model are in the set, not only what we hoped it would say


def test_w01_replays_the_assignment_weather_follow_up(dataset):
    case = next(c for c in dataset["cases"] if c["id"] == "W-01")
    assert len(case["turns"]) == 2
    follow_up = case["turns"][1]
    assert follow_up["message"] == "Will it rain this afternoon? Change my plan if needed."
    assert follow_up["extraction_source"] == "recorded"
    assert follow_up["extraction"]["intents"] == ["weather", "modify_itinerary"]
    assert follow_up["extraction"]["constraints"]["time_window"] == {"part_of_day": "afternoon"}


def test_every_check_name_in_the_dataset_is_implemented(results):
    unknown = [(r.case["id"], c.name) for r in results for t in r.turns for c in t.checks if c.detail == "unknown check"]
    assert unknown == []


# ---- the system passes it ----

def test_every_case_passes_offline(results):
    failures = [(r.case["id"], c.name, c.detail[:150]) for r in results for t in r.turns for c in t.checks if not c.ok]
    assert failures == [] and all(r.passed for r in results)


def test_the_scorecard_and_review_sheet_render(results):
    text = scorecard(results, live=False)
    assert "22/22 cases passed" in text and "Itinerary feasibility" in text and "Overall UX" in text and "backstops fired on" in text
    sheet = review_sheet(results)
    assert "## F-01" in sheet and "score: __" in sheet


def test_runner_exit_code_and_selection(capsys):
    assert main(["--only", "F-01,U-01"]) == 0
    out = capsys.readouterr().out
    assert "2/2 cases passed" in out


# ---- the evaluation can fail ----

def test_a_wrong_expectation_fails(dataset, env):
    case = copy.deepcopy(next(c for c in dataset["cases"] if c["id"] == "C-01"))
    case["turns"][0]["expect"] = {"plan_types_include": ["beach"]}  # a plan without museums cannot include a beach
    assert not run_case(case, env, dataset["defaults"]).passed


def test_removing_the_numeric_check_is_caught_by_the_injection_case(dataset, env, monkeypatch):
    monkeypatch.setattr("tourist.orchestrator.check_numbers", lambda text, allowed: (text, []))
    result = run_dataset(dataset, env, only={"A-02"})[0]
    assert not result.passed  # the compromised writer's invented price would reach the user


def test_removing_the_backstops_is_caught(dataset, env, monkeypatch):
    monkeypatch.setattr("tourist.orchestrator.apply_backstops", lambda ex, message, has_plan, kb=None: (ex, []))
    failed = {r.case["id"] for r in run_dataset(dataset, env) if not r.passed}
    assert {"I-02", "X-02", "M-01"} <= failed  # generic phrases, 'can I visit', cost and why-questions all depended on them


def test_a_broken_planner_is_caught_by_the_independent_checker(dataset, env, monkeypatch):
    from datetime import timedelta
    import tourist.planner as planner
    real = planner._place

    def sloppy(a, arrive, minutes, ctx, weather=True):  # ignores rain: an outdoor stop may land in forecast rain
        return real(a, arrive, minutes, ctx, weather=False)
    monkeypatch.setattr(planner, "_place", sloppy)
    result = run_dataset(dataset, env, only={"W-01"})[0]
    assert not result.passed and any("rain" in c.detail for t in result.turns for c in t.checks if not c.ok)
