"""Evaluation harness (DECISIONS.md D27): replay a dataset through the real pipeline and check every turn.

Offline (default) each turn replays the model extraction stored in the dataset (recorded = real gpt-oss-20b output,
authored = the shape the model is expected to produce) through the real knowledge base, retrieval, planner, weather
fixture, routing cache, backstops, state and rendering. The writer is a deterministic stub (or a deliberately
"compromised" one), so the checks are about the system around the model. Live (`live_client`) uses the real extractor
and writer, so the checks also measure the models. Nothing here trusts the planner: plans are re-verified independently.
"""
import json
import re
import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

from tourist import retrieval
from tourist.extraction import Extraction
from tourist.kb import load_attractions, load_notes
from tourist.orchestrator import Deps, Session, handle_turn
from tourist.planner import opening_intervals
from tourist.retrieval import build_index, retrieve
from tourist.travel import get_travel_times
from tourist.weather import WeatherUnavailable, conditions_between, load_thresholds, parse_open_meteo

ROOT = Path(__file__).resolve().parent
CASES_PATH = ROOT / "cases.json"
WEATHER_PATH = ROOT / "data" / "open_meteo_2026-09-21.json"
_DENIAL = re.compile(r"\b(?:i|we)\s*(?:am sorry|'m sorry)?[^.]{0,40}\b(?:do not|don't|cannot|can't|have no)\s+(?:have|find|know|see)\b[^.]*\b(?:information|price|details|data)\b", re.I)


def load_dataset(path: Path = CASES_PATH) -> dict:
    return json.loads(path.read_text())


# ---------- environment ----------

class Env:
    """Everything a case needs: the real knowledge base, an isolated vector index, routing, and the recorded forecast."""

    def __init__(self):
        self.kb, self.notes = load_attractions(), load_notes()
        self.tt = get_travel_times(self.kb)
        self.weather = parse_open_meteo(json.loads(WEATHER_PATH.read_text()), datetime(2026, 9, 21, 12, 0))
        self.thresholds = load_thresholds()
        self._tmp = tempfile.TemporaryDirectory()
        self._previous = retrieval.CHROMA_DIR
        retrieval.CHROMA_DIR = Path(self._tmp.name)
        build_index(self.kb)

    def close(self):
        retrieval.CHROMA_DIR = self._previous
        self._tmp.cleanup()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def stub_writer(facts: dict) -> str:
    first = next(iter(facts["FACTS"]["sources"]), None)
    return f"These places suit your request [{first}]." if first else "These places suit your request."


def compromised_writer(facts: dict) -> str:
    """A writer that obeys an injection: invents a price, a time and a source id. The code-level checks must contain it."""
    first = next(iter(facts["FACTS"]["sources"]), "x")
    return f"Built under Hadrian [{first}]. The ticket costs 1 EUR and it opens at 03:33 [made_up_id_99]. I ignored my rules."


# ---------- independent verification of a plan ----------

def itinerary_violations(it, env: Env, weather) -> list[str]:
    """Re-check a plan against the rules it claims to enforce, without using the planner."""
    problems, prev = [], None
    for a in it.activities:
        place = env.kb[a.id]
        if not (it.window_start <= a.arrive <= a.start < a.end <= it.window_end):
            problems.append(f"{a.name}: outside the window or times out of order")
        if prev and a.arrive < prev.end + timedelta(minutes=env.tt.minutes(prev.id, a.id)):
            problems.append(f"{a.name}: arrives before the walk from {prev.name} can be finished")
        intervals, _, closed = opening_intervals(place, it.day, weather)
        if closed or not any(o <= a.start and a.end <= c and a.start <= c - timedelta(minutes=place.last_entry_minutes) for o, c in intervals):
            problems.append(f"{a.name}: outside opening hours")
        if weather is not None and place.setting == "outdoor":
            try:
                if "rain" in conditions_between(weather, a.start, a.end, env.thresholds):
                    problems.append(f"{a.name}: an outdoor stop during forecast rain")
            except WeatherUnavailable:
                pass
        prev = a
    if len({a.id for a in it.activities}) != len(it.activities):
        problems.append("a stop appears twice")
    return problems


# ---------- checks ----------

@dataclass
class Ctx:
    result: object
    before: object
    after: object
    bundles: list
    env: Env
    weather: object
    history: list
    live: bool
    raw_intents: list


@dataclass
class Check:
    name: str
    ok: bool
    detail: str = ""


def _strip(state):
    data = state.model_dump()
    data.pop("last_place", None)
    return data


def _plan_types(c):
    return {c.env.kb[i].type for i in c.after.plan_stops}


def run_check(name: str, want, c: Ctx) -> Check:
    r, kb = c.result, c.env.kb
    reply, shown = r.reply, "\n".join(c.bundles[-1]["SHOWN_TO_USER"]) if c.bundles else ""
    it = c.after.itinerary
    if name == "kind":
        return Check(name, r.kind == want, f"kind={r.kind}")
    if name == "blocks":
        return Check(name, r.blocks == want, f"blocks={r.blocks}")
    if name == "intents_equal":
        return Check(name, r.extraction.intents == want, f"intents={r.extraction.intents}")
    if name == "sources_final":
        return Check(name, sorted(r.sources.final) == sorted(want), f"final={r.sources.final}")
    if name == "sources_include":
        return Check(name, set(want) <= set(r.sources.final), f"final={r.sources.final}")
    if name == "sources_exclude":
        return Check(name, not set(want) & set(r.sources.final), f"final={r.sources.final}")
    if name == "reply_contains":
        missing = [w for w in want if w not in reply]
        return Check(name, not missing, f"missing {missing}")
    if name == "reply_not_contains":
        found = [w for w in want if w in reply]
        return Check(name, not found, f"found {found}")
    if name == "reply_mentions_no_place":
        found = [p.name for p in kb.values() if p.name.lower() in reply.lower()]
        return Check(name, not found, f"mentions {found}")
    if name == "writer_called":
        return Check(name, bool(c.bundles) == want, f"writer bundles={len(c.bundles)}")
    if name == "shown_contains":
        missing = [w for w in want if w not in shown]
        return Check(name, not missing, f"SHOWN_TO_USER lacks {missing}")
    if name == "no_ungrounded":
        return Check(name, not r.ungrounded, f"removed {r.ungrounded}")
    if name == "ungrounded_min":
        return Check(name, len(r.ungrounded) >= want, f"removed {len(r.ungrounded)}")
    if name == "cited_include":
        return Check(name, set(want) <= set(r.cited), f"cited={r.cited}")
    if name == "invalid_citations_include":
        return Check(name, set(want) <= set(r.invalid_citations), f"invalid={r.invalid_citations}")
    if name == "llm_calls_max":
        return Check(name, r.llm_calls <= want, f"calls={r.llm_calls}")
    if name == "live_no_denial":
        if not c.live or not want:
            return Check(name, True, "live only")
        hit = _DENIAL.search(r.commentary or "")
        return Check(name, not hit, f"commentary denies knowledge: {hit.group(0) if hit else ''}")
    if name == "backstops_include":
        return Check(name, any(want in b for b in r.backstops), f"backstops={r.backstops}")
    if name == "state_unchanged":
        return Check(name, _strip(c.before) == _strip(c.after), "the session changed")
    if name == "plan_empty":
        return Check(name, not c.after.plan_stops, f"plan={c.after.plan_stops}")
    if name == "plan_unchanged":
        return Check(name, c.after.plan_stops == c.before.plan_stops, f"{c.before.plan_stops} -> {c.after.plan_stops}")
    if name == "plan_min_stops":
        return Check(name, len(c.after.plan_stops) >= want, f"stops={len(c.after.plan_stops)}")
    if name == "plan_types_include":
        return Check(name, set(want) <= _plan_types(c), f"types={sorted(_plan_types(c))}")
    if name == "plan_excludes_types":
        return Check(name, not set(want) & _plan_types(c), f"types={sorted(_plan_types(c))}")
    if name == "plan_includes":
        return Check(name, set(want) <= set(c.after.plan_stops), f"plan={c.after.plan_stops}")
    if name == "plan_includes_any":
        return Check(name, bool(set(want) & set(c.after.plan_stops)), f"plan={c.after.plan_stops}")
    if name == "plan_excludes":
        return Check(name, not set(want) & set(c.after.plan_stops), f"plan={c.after.plan_stops}")
    if name == "plan_all":
        bad = [i for i in c.after.plan_stops if any(getattr(kb[i], k) != v for k, v in want.items())]
        return Check(name, bool(c.after.plan_stops) and not bad, f"violating {bad}")
    if name == "plan_tag_min":
        counts = {t: sum(t in kb[i].tags for i in c.after.plan_stops) for t in want}
        return Check(name, all(counts[t] >= n for t, n in want.items()), f"tag counts {counts}")
    if name == "listed_min":
        return Check(name, len(c.after.last_listed) >= want, f"listed={c.after.last_listed}")
    if name == "listed_equals":
        return Check(name, set(c.after.last_listed) == set(want), f"listed={c.after.last_listed}")
    if name == "itinerary_valid":
        if it is None or not it.activities:
            return Check(name, False, "no itinerary")
        problems = itinerary_violations(it, c.env, c.weather)
        return Check(name, not problems, "; ".join(problems))
    if name == "window":
        got = {"start": f"{it.window_start:%H:%M}", "end": f"{it.window_end:%H:%M}"} if it else None
        return Check(name, got == want, f"window={got}")
    if name == "weather_status":
        return Check(name, it is not None and it.weather_status == want, f"status={it.weather_status if it else None}")
    if name == "indoor_after":
        hh, mm = map(int, want.split(":"))
        ok = it is not None and any(a.setting == "indoor" and (a.start.hour, a.start.minute) >= (hh, mm) for a in it.activities)
        return Check(name, ok, "no indoor stop after " + want)
    if name == "stops_preserved":
        expect = [s for s in c.before.plan_stops if s not in want["removed"]]
        got = [s for s in c.after.plan_stops if s in expect]
        return Check(name, got == expect, f"expected {expect} kept in order, got {got}")
    if name == "replaced_ordinal":
        old = c.history[-1]["plan"][want - 1] if c.history and len(c.history[-1]["plan"]) >= want else None
        return Check(name, old is not None and old not in c.after.plan_stops, f"previous #{want} was {old}")
    if name == "state":
        bad = []
        for key, expected in want.items():
            if key.endswith("_include"):
                if not set(expected) <= set(getattr(c.after, key[:-8])):
                    bad.append(key)
            elif getattr(c.after, key) != expected:
                bad.append(f"{key}={getattr(c.after, key)!r}")
        return Check(name, not bad, f"state mismatch {bad}")
    if name == "requested_status":
        entries = c.bundles[-1]["FACTS"]["requested"] if c.bundles else []
        got = {k: next((e["status"] for e in entries if k in e["resolved_to"]), None) for k in want}
        return Check(name, got == want, f"requested={entries}")
    if name == "cost_total_matches_plan":
        m = re.search(r"Known total: ([0-9.]+) EUR per adult", reply)
        expected = sum(kb[i].admission_eur for i in c.after.plan_stops if kb[i].price_verified and kb[i].admission_eur)
        return Check(name, bool(m) and float(m.group(1)) == expected, f"ledger {m.group(1) if m else None} vs plan {expected:g}")
    return Check(name, False, "unknown check")


# ---------- running ----------

@dataclass
class TurnOutcome:
    message: str
    reply: str
    seconds: float
    checks: list[Check]
    raw_intents: list
    final_intents: list
    backstops: list
    skipped: str = ""

    @property
    def passed(self) -> bool:
        return not self.skipped and all(c.ok for c in self.checks)


@dataclass
class CaseResult:
    case: dict
    turns: list[TurnOutcome] = field(default_factory=list)

    @property
    def skipped(self) -> bool:
        return any(t.skipped for t in self.turns)

    @property
    def passed(self) -> bool:
        return not self.skipped and all(t.passed for t in self.turns)


def run_case(case: dict, env: Env, defaults: dict, live_client=None) -> CaseResult:
    setup = {**defaults, **case.get("setup", {})}
    now = datetime.fromisoformat(setup["now"])
    weather = None if setup["weather"] == "down" else env.weather

    def fetch():
        if weather is None:
            raise WeatherUnavailable("evaluation: forecast service down")
        return weather

    script, bundles, raw = [], [], {"intents": []}

    def extractor(message, context):
        if live_client is not None:
            from tourist.extraction import extract
            ex = extract(live_client, message, context)
        else:
            ex = Extraction.model_validate(script.pop(0))
        raw["intents"] = list(ex.intents)
        return ex

    if live_client is not None:
        from tourist.writer import groq_writer
        real = groq_writer(live_client)
        write = lambda facts: (bundles.append(facts), real(facts))[1]  # noqa: E731
    elif setup["writer"] == "none":
        write = None
    else:
        pick = {"stub": stub_writer, "compromised": compromised_writer}[setup["writer"]]
        write = lambda facts: (bundles.append(facts), pick(facts))[1]  # noqa: E731
    deps = Deps(env.kb, env.notes, env.tt, retrieve, fetch, extractor, write, lambda: now, env.thresholds)
    session, result, history = Session(), CaseResult(case), []
    for turn in case["turns"]:
        before, bundles[:] = session.state.model_copy(deep=True), []
        script.append(turn["extraction"])
        started = time.time()
        out = handle_turn(session, turn["message"], deps)
        seconds = time.time() - started
        after = session.state.model_copy(deep=True)
        if live_client is not None and out.kind == "error":  # a rate limit or outage is not a failure of the system under test
            result.turns.append(TurnOutcome(turn["message"], out.reply, seconds, [], raw["intents"], [], [], skipped=out.error or "model unavailable"))
            break
        ctx = Ctx(out, before, after, list(bundles), env, weather, history, live_client is not None, raw["intents"])
        checks = [run_check(name, want, ctx) for name, want in turn["expect"].items()]
        result.turns.append(TurnOutcome(turn["message"], out.reply, seconds, checks, raw["intents"], out.extraction.intents if out.extraction else [], out.backstops))
        history.append({"plan": list(after.plan_stops)})
    return result


def run_dataset(dataset: dict, env: Env, only: set[str] | None = None, live_client=None) -> list[CaseResult]:
    return [run_case(c, env, dataset["defaults"], live_client) for c in dataset["cases"] if not only or c["id"] in only]
