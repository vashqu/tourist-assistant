import json
from datetime import datetime

import pytest

from tourist.cli import format_debug, run
from tourist.extraction import Extraction
from tourist.orchestrator import Session, handle_turn

from tests.test_orchestrator import NOW, TOMORROW_5H, Harness, index, kb, weather  # noqa: F401  (fixtures)


class Io:
    """Scripted terminal: feeds lines to the CLI and records what it prints."""
    def __init__(self, *lines):
        self.lines, self.out = list(lines), []

    def read(self, prompt=""):
        if not self.lines:
            raise EOFError
        return self.lines.pop(0)

    def write(self, text=""):
        self.out.append(str(text))

    @property
    def text(self):
        return "\n".join(self.out)


@pytest.fixture
def chat(kb, index, weather):  # noqa: F811
    return Harness(kb, index, weather)


def session(chat, *lines, **kw):
    """Run the CLI over `lines`; each chat turn consumes one scripted extraction from chat.script."""
    io = Io(*lines)
    run(chat.deps, io.read, io.write, **kw)
    return io


def test_a_turn_prints_the_reply_and_eof_ends_the_session(chat):
    chat.script.append({"intents": ["plan_itinerary"], "constraints": TOMORROW_5H})
    io = session(chat, "I have five hours tomorrow.")
    assert "Athens tourist assistant" in io.text and "Your plan for Tuesday 22 September" in io.text and io.text.endswith("Bye!")


def test_quit_commands_and_blank_lines(chat):
    assert session(chat, "", "   ", "/quit", "/state").text.count("Bye!") == 1  # nothing after /quit is read
    assert "Bye!" in session(chat, "/exit").text


def test_state_command_shows_what_the_assistant_understands(chat):
    chat.script.append({"intents": ["modify_itinerary"], "constraints": {"with_children": True, "children_ages": {"add": [10]}, "excluded_types": {"add": ["museum"]}}})
    io = session(chat, "/state", "no museums, I have a 10 year old", "/state", "/state json")
    assert "Nothing yet" in io.text and "avoiding: museum places" in io.text and "with children (ages 10)" in io.text
    assert '"children_ages"' in io.text and "Model context:" in io.text


def test_reset_forgets_the_conversation(chat):
    chat.script.append({"intents": ["plan_itinerary"], "constraints": TOMORROW_5H})
    io = session(chat, "plan", "/reset", "/state")
    assert "Your plan for" in io.text  # the plan existed before the reset
    assert "Nothing yet" in io.text.split("Conversation reset.")[1]  # and is gone after it


def test_unknown_command_and_help(chat):
    io = session(chat, "/nonsense", "/help")
    assert "Unknown command /nonsense" in io.text and "/state" in io.text and "Things to try" in io.text


def test_debug_toggle_shows_the_technical_details(chat):
    chat.script += [{"intents": ["chitchat"]}, {"intents": ["chitchat"]}]
    quiet = session(chat, "thanks")
    loud = session(chat, "/debug", "thanks", "/debug")
    assert "[debug]" not in quiet.text
    assert "Debug details on." in loud.text and "[debug] extraction:" in loud.text and "model_calls=1" in loud.text and "Debug details off." in loud.text


def test_debug_flag_and_missing_sources_are_reported(chat):
    chat.script.append({"intents": ["plan_itinerary"], "constraints": TOMORROW_5H,
                        "data_sources": ["knowledge_base", "safety_notes"]})
    io = session(chat, "plan", debug=True)
    assert "missing_from_llm=['planner', 'routing', 'weather']" in io.text
    assert "extra_from_llm=['safety_notes']" in io.text


def test_an_unexpected_error_does_not_end_the_session(chat, monkeypatch):
    import tourist.cli as cli
    calls = {"n": 0}
    real = cli.handle_turn

    def flaky(sess, message, deps):
        calls["n"] += 1
        if calls["n"] == 1:
            raise ValueError("boom")
        return real(sess, message, deps)

    monkeypatch.setattr(cli, "handle_turn", flaky)
    chat.script.append({"intents": ["chitchat"]})
    io = session(chat, "first", "second")
    assert "Something went wrong on that turn (ValueError: boom)" in io.text and "You are welcome" in io.text  # the second turn worked


def test_log_records_every_turn_as_json_lines(chat, tmp_path):
    chat.script += [{"intents": ["plan_itinerary"], "constraints": TOMORROW_5H}, {"intents": ["chitchat"]}]
    log = tmp_path / "turns.jsonl"
    session(chat, "I have five hours tomorrow.", "thanks", log_path=log)
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert [r["kind"] for r in rows] == ["blocks", "canned"] and rows[0]["message"] == "I have five hours tomorrow."
    assert rows[0]["extraction"]["intents"] == ["plan_itinerary"] and "Your plan for" in rows[0]["reply"] and rows[1]["model_calls"] == 1
    assert rows[0]["time"] == NOW.isoformat(timespec="seconds")
    assert rows[0]["required_sources"] == rows[0]["final_sources"] == ["knowledge_base", "planner", "routing", "weather"]
    assert rows[0]["requested_sources"] == [] and rows[0]["missing_sources"] == rows[0]["required_sources"] and rows[0]["extra_sources"] == []


def test_log_records_an_unexpected_turn_error(chat, tmp_path, monkeypatch):
    import tourist.cli as cli

    def fail(*args):
        raise ValueError("boom")

    monkeypatch.setattr(cli, "handle_turn", fail)
    log = tmp_path / "errors.jsonl"
    session(chat, "bad turn", log_path=log)
    row = json.loads(log.read_text())
    assert row["kind"] == "error" and row["error"] == "ValueError: boom" and row["message"] == "bad turn"


def test_format_debug_lists_backstops_and_citations(chat):
    chat.script.append({"intents": ["discover"], "constraints": {"with_children": True}})
    s = Session()
    handle_turn(s, "plan", chat.deps)  # no plan yet: stays a discover
    chat.script.append({"intents": ["discover"], "constraints": {"with_children": True}})
    chat.session = s
    result = handle_turn(s, "my 10-year-old is coming", chat.deps)
    text = format_debug(result, 1.2)
    assert "backstops applied" in text and "time=1.2s" in text


def test_debug_view_and_log_show_the_underlying_error(chat, tmp_path):
    chat.script.append(RuntimeError("provider exploded"))
    log = tmp_path / "t.jsonl"
    io = session(chat, "hello", debug=True, log_path=log)
    assert "trouble reaching my language model" in io.text and "[debug] error: RuntimeError: provider exploded" in io.text
    assert json.loads(log.read_text())["error"] == "RuntimeError: provider exploded"
