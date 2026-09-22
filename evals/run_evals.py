"""Run the evaluation dataset.

  uv run python -m evals.run_evals                      # offline: replay recorded/authored extractions, no network, no tokens
  uv run python -m evals.run_evals --only F-02,X-02     # selected cases
  uv run python -m evals.run_evals --live               # real gpt-oss-20b + 120b on a small sample (spends Groq tokens)
  uv run python -m evals.run_evals --review sheet.md    # write the human-review sheet
"""
import argparse
import json
import os
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from evals.harness import Env, load_dataset, run_dataset

METRICS = [
    ("factual_correctness", "Factual correctness", "prices, hours and dates are rendered by code from validated records and checked for presence; wording of commentary: human", "partly"),
    ("groundedness", "Groundedness", "recognised numeric times/prices/durations must be provided; citations must be allowed ids; screen and writer bundle share one TurnContext", "yes"),
    ("retrieval_quality", "Retrieval quality", "filtered suggestions return exactly the expected places; plans contain the wanted kinds (small KB, so exact sets)", "yes"),
    ("itinerary_feasibility", "Itinerary feasibility", "every plan is re-verified independently: window, walking gaps, opening hours and last entry, no outdoor stop in forecast rain", "yes"),
    ("tool_selection", "Tool selection", "intents after backstops and the sources dispatched; in --live also the raw model intents", "yes"),
    ("citation_correctness", "Citation correctness", "ids valid; invented ids removed and reported. Whether a claim is supported by its source: human", "partly"),
    ("personalisation", "Personalisation", "constraints reach the state and the plan; the rest of a plan is preserved across changes", "yes"),
    ("hallucination_rate", "Hallucination rate", "refusals, clarifications, injected writer output removed; in --live, commentary that denies facts shown on screen", "partly"),
    ("latency", "Latency", "seconds per turn (offline = pipeline only; live = both models included)", "yes"),
    ("ux", "Overall UX", "tone, clarity, whether restatements make errors visible", "no: human-review sheet"),
]
LIVE_SAMPLE = "F-01,F-02,R-02,X-02,A-01"


def scorecard(results, live: bool) -> str:
    lines, ran = [], [r for r in results if not r.skipped]
    lines.append(f"\nEVALUATION ({'LIVE models' if live else 'offline replay'}): {sum(r.passed for r in ran)}/{len(ran)} cases passed"
                 + (f", {len(results) - len(ran)} skipped (model unavailable)" if len(ran) != len(results) else ""))
    by_cat = defaultdict(list)
    for r in ran:
        by_cat[r.case["category"]].append(r)
    lines.append("\n  category            cases  passed")
    for cat, rs in sorted(by_cat.items()):
        lines.append(f"  {cat:19} {len(rs):5}  {sum(r.passed for r in rs):6}")
    lines.append("\n  measure (assignment sec. 07)   cases  passed  automated?   how")
    seconds = [t.seconds for r in ran for t in r.turns]
    for key, label, how, auto in METRICS:
        rs = [r for r in ran if key in r.case["metrics"]]
        if key == "latency":
            cell = f"p50 {statistics.median(seconds):.2f}s  p95 {sorted(seconds)[int(len(seconds) * 0.95) - 1]:.2f}s" if seconds else "n/a"
            lines.append(f"  {label:29} {'':5}  {cell:22} {auto:11}  {how}")
        else:
            passed = f"{sum(r.passed for r in rs):6}" if rs else "   n/a"
            lines.append(f"  {label:29} {len(rs):5}  {passed}  {auto:11}  {how[:70]}")
    turns = [t for r in ran for t in r.turns]
    helped = sum(bool(t.backstops) for t in turns)
    lines.append(f"\n  backstops fired on {helped} of {len(turns)} turns (code had to correct or complete the model's extraction)")
    if live:
        wrong = [t for t in turns if t.raw_intents != t.final_intents]
        lines.append(f"  raw model intents differed from the final intents on {len(wrong)} of {len(turns)} turns")
    failures = [(r, t, c) for r in ran for t in r.turns for c in t.checks if not c.ok]
    if failures:
        lines.append("\nFAILURES")
        for r, t, c in failures:
            lines.append(f"  {r.case['id']} [{t.message[:50]!r}] {c.name}: {c.detail[:200]}")
    for r in results:
        if r.skipped:
            lines.append(f"\nSKIPPED {r.case['id']}: {next(t.skipped for t in r.turns if t.skipped)[:160]}")
    human = [r for r in ran if r.case.get("human_review")]
    lines.append(f"\n  {len(human)} cases carry human-review questions (use --review to write the sheet)")
    return "\n".join(lines)


def review_sheet(results) -> str:
    out = ["# Human review sheet", "", "Score each item 1 (poor) to 5 (excellent). Automatic checks already passed for the structure; this is about wording, tone and whether a claim is really supported.", ""]
    for r in results:
        if not r.case.get("human_review"):
            continue
        out += [f"## {r.case['id']} - {r.case['title']}", f"*Expected:* {r.case['expected_behavior']}", ""]
        for t in r.turns:
            out += [f"**User:** {t.message}", "", "```", t.reply, "```", ""]
        out += [f"- [ ] {q}   score: __" for q in r.case["human_review"]] + ["- [ ] Overall UX: clear, honest, not over-confident   score: __", ""]
    return "\n".join(out)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Athens tourist assistant evaluation")
    parser.add_argument("--only", help="comma-separated case ids")
    parser.add_argument("--live", action="store_true", help="use the real models (spends Groq tokens; free tier: ~200k tokens/day)")
    parser.add_argument("--review", type=Path, help="write the human-review sheet to this file")
    parser.add_argument("--json", type=Path, help="write the full results as JSON")
    args = parser.parse_args(argv)
    only = set(args.only.split(",")) if args.only else (set(LIVE_SAMPLE.split(",")) if args.live else None)
    client = None
    if args.live:
        from dotenv import load_dotenv
        from groq import Groq
        load_dotenv(Path(__file__).resolve().parent.parent / ".env")
        if not os.getenv("GROQ_API_KEY"):
            print("GROQ_API_KEY is not set")
            return 2
        client = Groq(max_retries=0)  # a rate limit is reported as 'skipped', not retried silently
    with Env() as env:
        results = run_dataset(load_dataset(), env, only, client)
    print(scorecard(results, args.live))
    if args.review:
        args.review.write_text(review_sheet(results))
        print(f"\nhuman-review sheet written to {args.review}")
    if args.json:
        args.json.write_text(json.dumps([{"id": r.case["id"], "passed": r.passed, "skipped": r.skipped, "turns": [
            {"message": t.message, "reply": t.reply, "seconds": round(t.seconds, 3), "raw_intents": t.raw_intents, "final_intents": t.final_intents, "backstops": t.backstops,
             "checks": [{"name": c.name, "ok": c.ok, "detail": c.detail} for c in t.checks]} for t in r.turns]} for r in results], indent=1))
    return 0 if all(r.passed or r.skipped for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
