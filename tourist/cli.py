"""Interactive command-line interface (DECISIONS.md D23). A thin shell: all behaviour lives in handle_turn."""
import argparse
import json
import os
import time
import traceback
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from tourist.orchestrator import Deps, Session, TurnResult, handle_turn
from tourist.state import context_line, describe_state

ROOT = Path(__file__).resolve().parent.parent
BANNER = ("Athens tourist assistant. Tell me how much time you have and what you like, or ask about a place, the weather, or "
          "whether something fits.\nType /help for commands, /quit to leave.")
HELP = """Commands:
  /state         what I currently understand (add 'json' for the raw state)
  /reset         forget this conversation and start again
  /debug         show or hide the technical details of each turn
  /help          this list
  /quit          leave
Things to try: "I have five hours tomorrow." then "I do not want the museum." then "And I will have my 10-year-old daughter with me."
               "Will it rain this afternoon?"   "Can I hike Lycabettus tonight during the storm?"   "Who built the Olympieion?"
               "Can I see the Acropolis, the National Garden and the Ancient Agora before 17:00?"   "Where is a free viewpoint?\""""


def format_debug(result: TurnResult, seconds: float) -> str:
    lines = [f"  [debug] kind={result.kind} model_calls={result.llm_calls} blocks={result.blocks} time={seconds:.1f}s"]
    if result.extraction is not None:
        lines.append(f"  [debug] extraction: {result.extraction.model_dump_json(exclude_defaults=True)}")
    if result.sources is not None:
        s = result.sources
        lines.append(f"  [debug] sources: required={s.required} requested={s.requested} final={s.final} "
                     f"missing_from_llm={s.missing_from_llm} extra_from_llm={s.extra_from_llm}")
    if result.error:
        lines.append(f"  [debug] error: {result.error}")
    if result.backstops:
        lines.append(f"  [debug] backstops applied: {result.backstops}")
    if result.cited or result.invalid_citations:
        lines.append(f"  [debug] citations: valid={result.cited} removed_as_invalid={result.invalid_citations}")
    return "\n".join(lines)


def log_turn(path: Path, message: str, result: TurnResult, seconds: float, occurred_at: datetime) -> None:
    sources = result.sources
    record = {"time": occurred_at.isoformat(timespec="seconds"), "message": message, "reply": result.reply, "kind": result.kind,
              "blocks": result.blocks, "model_calls": result.llm_calls, "seconds": round(seconds, 2), "backstops": result.backstops,
              "invalid_citations": result.invalid_citations, "error": result.error, "clarifications": [c.kind for c in result.clarifications],
              "extraction": result.extraction.model_dump(exclude_defaults=True) if result.extraction else None,
              "required_sources": sources.required if sources else None, "requested_sources": sources.requested if sources else None,
              "final_sources": sources.final if sources else None, "missing_sources": sources.missing_from_llm if sources else None,
              "extra_sources": sources.extra_from_llm if sources else None}
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def run(deps: Deps, read: Callable[[str], str] = input, write: Callable[[str], None] = print,
        debug: bool = False, log_path: Path | None = None) -> None:
    session = Session()
    write(BANNER)
    while True:
        try:
            line = read("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            write("\nBye!")
            return
        if not line:
            continue
        if line.startswith("/"):
            command, *args = line[1:].split()
            if command in ("quit", "exit", "q"):
                write("Bye!")
                return
            if command == "help":
                write(HELP)
            elif command == "reset":
                session = Session()
                write("Conversation reset.")
            elif command == "debug":
                debug = not debug
                write(f"Debug details {'on' if debug else 'off'}.")
            elif command == "state":
                if args[:1] == ["json"]:
                    write(session.state.model_dump_json(indent=2))
                else:
                    write(describe_state(session.state, deps.kb) or "Nothing yet: I have not been told anything about your trip.")
                    write("Model context: " + context_line(session.state, deps.kb))
            else:
                write(f"Unknown command /{command}. Type /help.")
            continue
        started = time.time()
        try:
            result = handle_turn(session, line, deps)
        except Exception as e:  # one bad turn must not end the session
            reply = f"Something went wrong on that turn ({type(e).__name__}: {e}). Your session is unchanged; try again or rephrase."
            write(reply)
            if debug:
                write(traceback.format_exc())
            if log_path:
                log_turn(log_path, line, TurnResult(reply, "error", error=f"{type(e).__name__}: {str(e)[:300]}"),
                         time.time() - started, deps.now())
            continue
        seconds = time.time() - started
        write("\n" + result.reply)
        if debug:
            write(format_debug(result, seconds))
        if log_path:
            log_turn(log_path, line, result, seconds, deps.now())


def build_deps(now: Callable[[], datetime]) -> Deps:
    from dotenv import load_dotenv
    from groq import Groq

    from tourist.extraction import extract
    from tourist.kb import load_attractions, load_notes
    from tourist.retrieval import build_index, retrieve
    from tourist.travel import get_travel_times
    from tourist.weather import fetch_snapshot, load_thresholds
    from tourist.writer import groq_writer

    load_dotenv(ROOT / ".env")
    if not os.getenv("GROQ_API_KEY"):
        raise SystemExit("GROQ_API_KEY is not set. Copy .env.example to .env and add your Groq key.")
    client, kb = Groq(), load_attractions()
    build_index(kb)  # rebuilt from the YAML on every start, so the index can never drift from the records
    return Deps(kb, load_notes(), get_travel_times(kb), retrieve, fetch_snapshot,
                lambda message, context: extract(client, message, context), groq_writer(client), now, load_thresholds())


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Athens tourist assistant")
    parser.add_argument("--debug", action="store_true", help="show extraction, sources, backstops, model calls and timing per turn")
    parser.add_argument("--log", type=Path, help="append every turn as a JSON line to this file (for reviewing failures)")
    parser.add_argument("--now", type=datetime.fromisoformat, help="pretend it is this local time, e.g. 2026-09-22T10:00 (the clock stays fixed)")
    args = parser.parse_args(argv)
    print("Loading (first start downloads the embedding model)...")
    deps = build_deps((lambda: args.now) if args.now else datetime.now)
    run(deps, debug=args.debug, log_path=args.log)


if __name__ == "__main__":
    main()
