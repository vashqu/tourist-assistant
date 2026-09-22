"""Live end-to-end demo: real gpt-oss-20b extraction, real gpt-oss-120b commentary, live Open-Meteo, real routing cache.
Usage: uv run python -m scripts.live_demo ["message 1" "message 2" ...]   (defaults to the assignment's continuity example)"""
import sys
import time
from datetime import datetime

from tourist.cli import build_deps
from tourist.orchestrator import Session, handle_turn

DEFAULT = ["I have five hours tomorrow.", "I do not want the museum.", "And I will have my 10-year-old daughter with me.",
           "Will it rain this afternoon?", "Who built the Olympieion?"]

if __name__ == "__main__":
    deps = build_deps(datetime.now)
    session = Session()
    for message in sys.argv[1:] or DEFAULT:
        t0 = time.time()
        result = handle_turn(session, message, deps)
        print(f"\n{'=' * 78}\nUSER: {message}\n[{result.kind}; model calls={result.llm_calls}; blocks={result.blocks}; {time.time() - t0:.1f}s"
              + (f"; missing sources={result.sources.missing_from_llm}" if result.sources and result.sources.missing_from_llm else "")
              + (f"; INVALID CITATIONS removed={result.invalid_citations}" if result.invalid_citations else "") + "]\n" + "-" * 78 + f"\n{result.reply}")
