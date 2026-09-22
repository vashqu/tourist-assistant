"""One conversation turn, end to end (DECISIONS.md D22). Code owns every step except the two language jobs:

  1. extract (LLM, small)   2. merge into the session state (code)   3. clarification? ask and stop (code)
  4. dispatch by intent and gather blocks: plan / feasibility / suggestions / place facts / forecast / safety (code)
  5. commentary over the validated facts (LLM, large; only when a block wants prose)
  6. assemble: restatement + rendered blocks + checked commentary + sources (code)

No plan is built from a half-understood message, chitchat and unsupported requests get canned replies without a
writer call, and if the writer fails the reply is still complete.
"""
import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, time

from tourist.backstops import apply_backstops
from tourist.context import BlockContext as Block, TurnContext
from tourist.extraction import Extraction, ExtractionFailed, ResolvedSources, resolve_sources
from tourist.kb import notes_for
from tourist.models import Attraction, PracticalNote
from tourist.planner import plan
from tourist.proposer import Retriever, build_plan, explain_stops, suggest
from tourist.render import (forecast_summary, render_cost_ledger, render_explanation, render_place_facts, render_plan,
                            render_status, render_suggestions, sources_footer)
from tourist.state import Clarification, SessionState, Window, apply_extraction, context_line, describe_state, resolve_window, to_plan_request, window_from
from tourist.travel import TravelTimes
from tourist.weather import WeatherSnapshot, WeatherThresholds, WeatherUnavailable, is_fresh
from tourist.writer import check_numbers, validate_citations

REPHRASE = "Sorry, I could not understand that. Could you say it another way?"
UNAVAILABLE = "I am having trouble reaching my language model right now, so I could not read that. Nothing has changed; please try again in a moment."
RATE_LIMITED = "I have reached my language model's usage limit for now, so I could not read that. Nothing has changed; please try again in about {wait}."
CHITCHAT = "You are welcome! Tell me how much time you have and what you enjoy, and I will build you an Athens plan."
UNSUPPORTED = ("I can only help with visiting Athens: places from my curated guide, the live weather, and realistic plans. "
               "I cannot book anything, cover other cities, or make up places. Ask me what to see, or tell me how much time you have.")
PARTLY_UNSUPPORTED = "(I cannot help with the other part of your request: I only cover Athens sightseeing, weather and plans.)"
NO_FORECAST = "I cannot reach the live forecast right now, so I cannot say what the weather will be. Please try again in a moment."
NO_COVERAGE = "I do not have a forecast that covers that time; mine covers the next few days."
TIME_PASSED = "That time has already passed today, so I cannot give a forecast for it. Ask me about later today or another day."
NO_TRAIL_DATA = "I have no information about trail or route conditions, so please check locally before you go."


@dataclass
class Deps:
    kb: dict[str, Attraction]
    notes: dict[str, PracticalNote]
    travel: TravelTimes
    retriever: Retriever | None
    fetch_weather: Callable[[], WeatherSnapshot]
    extractor: Callable[[str, str], Extraction]  # (message, context line) -> Extraction; may raise ExtractionFailed
    writer: Callable[[dict], str] | None
    now: Callable[[], datetime]
    thresholds: WeatherThresholds


@dataclass
class Session:
    state: SessionState = field(default_factory=SessionState)
    weather: WeatherSnapshot | None = None


@dataclass
class TurnResult:
    reply: str
    kind: str  # clarification | canned | error | blocks
    blocks: list[str] = field(default_factory=list)
    extraction: Extraction | None = None
    sources: ResolvedSources | None = None
    clarifications: list[Clarification] = field(default_factory=list)
    llm_calls: int = 0
    cited: list[str] = field(default_factory=list)
    invalid_citations: list[str] = field(default_factory=list)
    backstops: list[str] = field(default_factory=list)  # what code had to fill in because the model left it out
    ungrounded: list[str] = field(default_factory=list)  # commentary sentences removed for introducing a time/price/duration that was not shown
    commentary: str = ""  # what the writer said (after the citation and number checks), separate from the code-rendered text
    error: str = ""  # the underlying exception when a model call failed, for the debug view and the log (never shown to the user)


class _Turn:
    def __init__(self, session: Session, ex: Extraction, deps: Deps, sources: ResolvedSources, work: SessionState, qwindow: Window):
        self.session, self.ex, self.deps, self.sources, self.work = session, ex, deps, sources, work
        self.qwindow = qwindow  # the time window as this message stated it: the scope of a question, not of the plan
        self.shown_before = list(session.state.plan_stops)  # the plan as the user last saw it, before this turn changed anything
        self.now = deps.now()
        self.weather: WeatherSnapshot | None = None
        self.used_notes: list[PracticalNote] = []
        self.itinerary = None  # set when the plan block ran this turn
        self.unresolved: list[str] = []  # places asked about in a safety/weather question that are not in the data

    # ----- shared inputs -----
    def load_weather(self) -> None:
        s, d = self.session, self.deps
        if s.weather is None or not is_fresh(s.weather, d.thresholds, self.now):
            try:
                s.weather = d.fetch_weather()
            except WeatherUnavailable:
                s.weather = None
        self.weather = s.weather

    def window(self):
        """(day, start, end) for weather-type questions, or None if the stated time cannot be used. If the message
        stated no time at all, that day 08:00-20:00; a stated time that has passed is never swapped for another."""
        found = resolve_window(self.work.model_copy(update={"window": self.qwindow}), self.now)
        if not isinstance(found, Clarification):
            return found
        q = self.qwindow
        if q.part_of_day or q.start or q.end or q.duration_minutes:
            return None
        return q.day or self.now.date(), time(8), time(20)

    def forecast(self) -> tuple[str, set[str]] | str:
        """(text, flags), or a plain sentence saying why there is no forecast."""
        if self.weather is None:
            return NO_FORECAST
        window = self.window()
        if window is None:
            return TIME_PASSED
        try:
            return forecast_summary(self.weather, *window, self.deps.thresholds)
        except WeatherUnavailable:
            return NO_COVERAGE

    def advice(self, conditions: set[str]) -> list[str]:
        """Render each matching verified note at most once and retain the exact records for attribution."""
        seen = {note.id for note in self.used_notes}
        selected = [note for note in notes_for(conditions, self.deps.notes) if note.id not in seen]
        self.used_notes.extend(selected)
        return [note.description for note in selected]

    # ----- blocks -----
    def weather_block(self) -> Block:
        result = self.forecast()
        if isinstance(result, str):
            return Block("weather", result)
        text, flags = result
        advice = self.advice(flags | set(self.ex.conditions_mentioned))
        return Block("weather", "\n".join([text, *advice]), used_weather=True)

    def safety_block(self) -> Block:
        said = set(self.ex.conditions_mentioned)  # what the user told us
        result = self.forecast()
        forecast_flags = set() if isinstance(result, str) else result[1]
        flags = said | forecast_flags
        lines = [result if isinstance(result, str) else result[0]]
        if "storm" in flags:
            source = "a storm is forecast" if "storm" in forecast_flags else "you mention a storm"
            verdict = f"NOT ADVISED: {source}, and outdoor activity in a storm is dangerous."
            if "storm" not in forecast_flags and not isinstance(result, str):
                lines.append("The forecast I have does not show a storm for that time, so please check the latest local weather warnings.")
        elif flags & {"heat", "rain", "wind", "cold"}:
            verdict = "CAUTION: " + ", ".join(sorted(flags & {"heat", "rain", "wind", "cold"})) + " conditions call for care."
        elif isinstance(result, str):
            verdict = "I cannot check the conditions, so I cannot say it is safe."
        else:
            verdict = "The forecast shows no weather-related risk for that time."
        lines.insert(0, "Safety check: " + verdict)
        lines += self.advice(flags)
        for text in self.unresolved:
            lines.append(f'I do not have "{text}" in my data, so this is a general check of the conditions, not advice about that place.')
        if any(m.role == "ask_about" for m in self.ex.place_mentions) or "hike" in " ".join(str(m.text) for m in self.ex.place_mentions).lower():
            lines.append(NO_TRAIL_DATA)
        return Block("safety", "\n".join(lines), used_weather=not isinstance(result, str))

    def plan_block(self) -> Block | Clarification:
        d = self.deps
        before = self.shown_before
        # for a fresh plan every wanted type is ensured; on a change only the types asked for in THIS message (an earlier "where is
        # a viewpoint?" must not add a viewpoint to a plan later)
        ensure = list(self.ex.constraints.wanted_types.add) if self.work.plan_stops else None
        built = build_plan(self.work, d.kb, d.retriever, d.travel, self.weather, self.now, d.thresholds, query=self.ex.search_query,
                           ensure_types=ensure)
        if built.clarification:
            return built.clarification
        self.work = built.state
        self.itinerary = built.itinerary
        if built.itinerary is not None and built.itinerary.activities:
            self.work.itinerary = built.itinerary  # what meta-questions ("why?", "how long?", "how much?") are about
            self.work.plan_notes = list(dict.fromkeys([*built.notes, *built.itinerary.notes]))
            if before and before != self.work.plan_stops:
                self.work.previous_plan = before
        it = built.itinerary
        notes = list(dict.fromkeys([*built.notes, *(it.notes if it else [])]))
        if it is not None:  # the lever for a named place that lost out (a feasibility question has no plan to keep, so it is not in the reason)
            notes += [f"To keep {d.name} anyway, tell me it is a must-have and I will leave out other stops instead."
                      for d in it.dropped if d.user_requested and "Keeping it would mean" in d.reason]
        if it is None or not it.activities:
            return Block("plan", "\n".join(notes) or "I could not put a plan together with those preferences.")
        text = render_plan(it) + ("\nNotes:\n" + "\n".join(f"  - {n}" for n in notes) if notes else "")
        why = explain_stops(self.work, [a.id for a in it.activities], d.kb, d.travel)
        facts = {"kind": "plan", "stops": [{"name": d.kb[i].name, "why": why[i], "source_id": d.kb[i].source_id} for i in why]}
        return Block("plan", text, facts, [a.id for a in it.activities], it.weather_status != "unverified", it.travel_source != "estimate")

    def feasibility_block(self) -> Block | Clarification:
        d, ids = self.deps, list(self.work.plan_stops)  # the scratch state holds only the places named in this message
        if not ids:
            return Clarification(kind="bad_reference", question="Which places do you want me to check? Please name them.")
        request = to_plan_request(self.work, d.kb, self.now)
        if isinstance(request, Clarification):
            return request
        strict = plan(request.model_copy(update={"must_have": ids}), d.kb, d.travel, self.weather, d.thresholds)
        used_weather, used_routing = strict.weather_status != "unverified", strict.travel_source != "estimate"
        if strict.feasible and not strict.dropped:
            return Block("feasibility", "Yes, that fits:\n" + render_plan(strict), None, ids, used_weather, used_routing)
        best = plan(request.model_copy(update={"must_have": []}), d.kb, d.travel, self.weather, d.thresholds)
        text = "No, not all of those fit in that time."
        if best.activities:
            text += "\nWhat does fit:\n" + render_plan(best)  # includes what was left out, each with its own reason
        else:
            text += "\n" + "\n".join(f"{d.name}: {d.reason}" for d in best.dropped)
        return Block("feasibility", text, None, ids, used_weather, used_routing)

    def cost_block(self) -> Block:
        ids = list(self.work.plan_stops)
        return Block("cost", render_cost_ledger(ids, self.deps.kb, self.work.adults), None, ids)

    def explain_block(self) -> Block:
        return Block("explanation", render_explanation(self.work, self.deps.kb))

    def status_block(self) -> Block:
        return Block("status", render_status(self.work, self.deps.kb))

    def discover_block(self) -> Block:
        d, w = self.deps, self.work
        query = self.ex.search_query or " ".join([*w.interests, *w.wanted_types])
        ids, reasons, notes = suggest(w, d.kb, d.retriever, d.travel, query)
        if not ids:
            return Block("suggestions", "I could not find places that match that. " + " ".join(notes))
        w.show(ids)  # "the second one" now means the second suggestion
        text = "Here are some places that match:\n" + render_suggestions(ids, d.kb) + "\nTell me which you would like, for example 'add the second one'."
        facts = {"kind": "suggestions", "places": [{"name": d.kb[i].name, "summary": d.kb[i].summary, "why": reasons[i], "source_id": d.kb[i].source_id} for i in ids]}
        return Block("suggestions", text, facts, ids)

    def place_block(self) -> Block | Clarification:
        pid = self.work.last_place
        if pid is None:
            return Clarification(kind="bad_reference", question="Which place do you mean?")
        a = self.deps.kb[pid]
        text = render_place_facts(a, self.qwindow.day or self.now.date(), self.qwindow.start, self.weather)
        facts = {"kind": "place", "name": a.name, "area": a.area, "description": a.description, "source_id": a.source_id}
        return Block("place", text, facts, [pid], self.weather is not None)


def _requested_status(update, itinerary, kb) -> list[dict]:
    """For every place the user named this turn: was it planned, left out (and why), or not added?"""
    if itinerary is None:  # no plan was built this turn: the named place is recorded as requested and nothing more
        return [{"asked_as": r["asked_as"], "resolved_to": kb[r["id"]].name, "status": "pending",
                 "reason": "no plan was built in this turn"} for r in update.resolved if r["role"] in ("include", "must_have")]
    active = {a.id for a in itinerary.activities}
    left = {d.id: d for d in itinerary.dropped}
    out = []
    for r in update.resolved:
        if r["role"] not in ("include", "must_have"):
            continue
        pid = r["id"]
        status = "in_plan" if pid in active else "left_out" if pid in left else "not_added"
        reason = left[pid].reason.rstrip(".") if pid in left else "" if pid in active else "it did not satisfy the plan constraints"
        out.append({"asked_as": r["asked_as"], "resolved_to": kb[pid].name, "status": status, "reason": reason})
    return out


def _ask(update_text: str, clarifications: list[Clarification]) -> str:
    lines = [update_text] if update_text else []
    lines.append("Before I go on, I need to check:")
    for c in clarifications:
        lines.append(f"  - {c.question}" + (" Options: " + "; ".join(c.options) + "." if c.options else ""))
    return "\n".join(lines)


def handle_turn(session: Session, message: str, deps: Deps) -> TurnResult:
    try:
        ex = deps.extractor(message, context_line(session.state, deps.kb))
    except ExtractionFailed:
        return TurnResult(REPHRASE, "error", llm_calls=1)  # nothing is changed
    except Exception as e:  # rate limit, network, provider error: never let the model API take the conversation down
        limited = "ratelimit" in type(e).__name__.lower() or "rate limit" in str(e).lower()
        wait = re.search(r"try again in ([0-9hms.]+)", str(e))
        reply = RATE_LIMITED.format(wait=wait.group(1) if wait else "a few minutes") if limited else UNAVAILABLE
        return TurnResult(reply, "error", llm_calls=1, error=f"{type(e).__name__}: {str(e)[:300]}")
    ex, backstops = apply_backstops(ex, message, has_plan=bool(session.state.plan_stops), kb=deps.kb)
    sources, intents = resolve_sources(ex), set(ex.intents)
    if intents <= {"chitchat", "unsupported"}:  # extraction already ran; no writer call is needed
        return TurnResult(UNSUPPORTED if "unsupported" in intents else CHITCHAT, "canned", extraction=ex, sources=sources, llm_calls=1, backstops=backstops)

    checking_only = "check_feasibility" in intents and not intents & {"plan_itinerary", "modify_itinerary"}
    work = session.state.model_copy(deep=True)
    if checking_only:  # "can I visit X and Y before 17:00?" is a question: it must not rewrite the plan
        work.plan_stops, work.must_have, work.open_slots, work.requested_stops = [], [], [], []
    # In "Will it rain this afternoon? Change my plan if needed", the part of day scopes the forecast; it is not a
    # request to replace the saved itinerary's hours. An explicit day still moves the plan to that day, and explicit
    # start/end/duration values still edit its hours.
    tw = ex.constraints.time_window
    weather_part_scope = bool(
        session.state.plan_stops
        and "weather" in intents
        and "modify_itinerary" in intents
        and "plan_itinerary" not in intents
        and tw is not None
        and tw.part_of_day is not None
    )
    state_ex = ex
    if weather_part_scope:
        state_ex = ex.model_copy(deep=True)
        state_ex.constraints.time_window = tw.model_copy(update={"part_of_day": None})
    update = apply_extraction(work, state_ex, deps.kb, deps.now().date())
    qwindow = work.window.model_copy(deep=True)
    if weather_part_scope:
        qwindow = window_from(tw, deps.now().date())
    elif not intents & {"plan_itinerary", "modify_itinerary"} and not checking_only:
        stated = window_from(ex.constraints.time_window, deps.now().date())
        if stated != Window():  # a question's scope comes from what THIS message said, not from the plan
            qwindow = stated
        work.window = session.state.window.model_copy(deep=True)  # "will it rain tonight?" must not change the plan's window
    if update.clarifications:  # question only: no plan, no writer call, nothing guessed
        if not checking_only:
            session.state = work  # the resolvable parts of the message are kept
        return TurnResult(_ask("" if checking_only else describe_state(work, deps.kb, update), update.clarifications), "clarification", extraction=ex,
                          sources=sources, clarifications=update.clarifications, llm_calls=1, backstops=backstops)

    turn = _Turn(session, ex, deps, sources, work, qwindow)
    turn.unresolved = update.unresolved
    if "weather" in sources.final:
        turn.load_weather()
    blocks: list[Block] = []
    builders = []
    if "weather" in intents:
        builders.append(turn.weather_block)
    if "safety" in intents:
        builders.append(turn.safety_block)
    if intents & {"plan_itinerary", "modify_itinerary"}:
        builders.append(turn.plan_block)
    if checking_only:
        builders.append(turn.feasibility_block)
    if "ask_plan_cost" in intents:
        builders.append(turn.cost_block)
    if "explain_reordering" in intents:
        builders.append(turn.explain_block)
    if "query_status" in intents:
        builders.append(turn.status_block)
    if "discover" in intents:
        builders.append(turn.discover_block)
    if "ask_about_place" in intents:
        builders.append(turn.place_block)
    for build in builders:
        made = build()
        if isinstance(made, Clarification):  # e.g. a plan without a time window
            if not checking_only:
                session.state = turn.work
            return TurnResult(_ask("" if checking_only else describe_state(turn.work, deps.kb, update), [made]), "clarification", extraction=ex, sources=sources,
                              clarifications=[made], llm_calls=1, backstops=backstops)
        blocks.append(made)
    remaining_advice = turn.advice(set(ex.conditions_mentioned))
    if remaining_advice:
        blocks.append(Block("safety", "\n".join(remaining_advice)))

    requested = _requested_status(update, turn.itinerary, deps.kb)  # what happened to each place the user named
    for entry in requested:  # "Requested: X" becomes the truth once the plan has confirmed or refused it
        old = f"Requested: {entry['resolved_to']}"
        new = {"in_plan": f"Added to the plan: {entry['resolved_to']}",
               "left_out": f"Requested but left out: {entry['resolved_to']} (see 'Left out' below for why)",
               "not_added": f"Could not add: {entry['resolved_to']} (see the plan notes below)"}.get(entry["status"], old)
        update.changes = [new if c == old else c for c in update.changes]
    # a question about places ("can I see X and Y?") changes nothing, so it restates nothing: the scratch state must not leak
    restatement = "" if checking_only else describe_state(turn.work, deps.kb, update, show_plan=not any(b.kind == "plan" for b in blocks))
    places = [deps.kb[i] for i in dict.fromkeys(i for b in blocks for i in b.places)]
    footer = sources_footer(places, any(b.used_weather for b in blocks), any(b.used_routing for b in blocks),
                            [n.title + " (" + ", ".join(n.source_urls) + ")" for n in turn.used_notes])
    ctx = TurnContext(restatement, blocks, footer, PARTLY_UNSUPPORTED if "unsupported" in intents else "",
                      requested=requested, sources={p.source_id: p.name for p in places})  # ONE object: the reply and the writer prompt both come from it
    result = TurnResult("", "blocks", blocks=[b.kind for b in blocks], extraction=ex, sources=sources, llm_calls=1, backstops=backstops)
    commentary = ""
    if ctx.wants_prose() and deps.writer is not None:
        bundle = ctx.writer_bundle(message)
        try:
            text, cited, invalid = validate_citations(deps.writer(bundle), set(ctx.sources))
            text, result.ungrounded = check_numbers(text, ctx.shown_text() + " " + json.dumps(bundle["FACTS"], ensure_ascii=False))
            result.llm_calls += 1
            result.cited, result.invalid_citations = cited, invalid
            commentary = text
        except Exception:  # the reply is complete without commentary
            commentary = "(I could not add commentary just now, but the details above are complete.)"
    if not checking_only:
        session.state = turn.work
    result.commentary = commentary
    result.reply = ctx.render(commentary)
    return result
