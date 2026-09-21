# Production incident exercise

**Report:** "The assistant told me to visit a museum at 18:00, but when I arrived it had already closed."

I treat this as a question of *which layer produced the 18:00*. My architecture makes that answerable, because a time in a plan can only come from one place: the planner, using an opening-hours record, a routed walking time and a start time. The language model never chooses a time. So the investigation is a search for the first layer whose output disagrees with reality.

## 1. Preserve and triage (first 15 minutes)

- Get the report's facts: which museum, which date and local time of the conversation, what the user saw (a plan? an answer to "is it open?"), and a screenshot or the transcript.
- Classify severity. One wrong opening time on a stale record is high (it wastes a visitor's day); a systematic pattern, for example every museum in a season, is an incident.
- Check whether the same record has produced other plans today (search the turn logs for the place id).

## 2. Evidence to pull

For that session I want, per turn: the user message, the raw extraction from the small model, the backstops that fired, the merged session state, the sources dispatched, the `TurnContext` (what was on screen and what the writer was given), the planner's output, the commentary before and after the checks, the model calls with latency, and errors.

**What I have today:** `--log` writes one JSON line per turn with the extraction, intents, sources and blocks. **What I would add before production:** the writer input and its raw output (I reconstructed them by replay during D24 because they were not logged), the record version (the file's git hash) and the `last_verified` date of every place used, whether weather and routing were real or fallback, and a trace id shared across the model calls of a turn. This is a real gap and I would fix it first.

## 3. Localise the fault: one question per layer

I go in the order in which errors are cheapest to rule out.

| # | Question | How I check | If yes, the fault is in |
|---|---|---|---|
| 1 | Was the time on screen produced by the planner, or only in the commentary? | Compare the schedule block with the raw and the checked commentary. `check_numbers` removes a time that is not on screen, so a stray time in the commentary means the check failed or was bypassed. | LLM output, then the grounding check |
| 2 | Was the museum's record right? | Read the YAML for that date: `hours_periods` for the season, `closed_dates`, last entry, its `last_verified` and source. Compare with the official page today. | **Stale or wrong source data** |
| 3 | Was the right record used? | Check the place resolution in the trace: exact alias, subset, typo tolerance. A wrong match (a different museum) would give another museum's hours. | Place resolution |
| 4 | Was the date or time zone wrong? | Compare the resolved date and "now" with the user's local time; check the season switch and the closing-time boundary (18:00 as start versus end of visit). | Application logic (dates) |
| 5 | Did the planner apply the hours correctly? | Re-verify the plan with the independent checker used by the evaluation, which does not use the planner. If the checker disagrees, the planner is at fault; if it agrees, the data are. | Planner |
| 6 | Was it a special closure the data cannot know? | Museum announcements, strikes, holidays. The record says "special closures possible", but does not know about them. | Missing live source (a known limitation) |
| 7 | Did the user ask something the system answered without a check? | For "is it open at 18:00?" the answer is a code-rendered line from the record; confirm it was rendered, not written. | Orchestration and rendering |
| 8 | Did retrieval or the extraction matter? | Retrieval only proposes candidates and never supplies hours, so it can only be the cause if it selected the wrong place (see 3). The extraction can only matter through the date or place it captured. | Extraction / retrieval |

The independent checker in step 5 is what separates "the planner is wrong" from "the planner is right about a wrong record", and I built it for the evaluation for exactly this reason.

## 4. Reproduce locally

The whole system runs offline. I would rebuild the session from the log: replay the recorded extraction of each turn through the real pipeline with the recorded forecast fixture and the cached walking times, and fix the clock with `--now` to the report's time. This is the same replay mechanism the evaluation uses (its recorded model outputs are real model outputs), so I need no tokens and no network, and the result is deterministic. If it reproduces, I turn the session into a failing test first (a new evaluation case with the expected behaviour), then fix it. If it does not reproduce, the difference between the log and my replay (data version, clock, weather) is itself the finding.

## 5. Immediate mitigation

Depending on the cause, in order of speed:
1. **Data fault:** correct the record (with the new source and `last_verified`), run the load-time validation and the tests, and release. Records are validated at load, so a bad edit cannot be shipped silently.
2. **Systematic or unknown:** stop recommending the affected place by setting it aside in the knowledge base (an exclusion flag), which needs no code change.
3. **Any hours question:** until fixed, add a visible line: "Opening times can change; confirm with the official site" to every plan, and never present a time within 30 minutes of closing as certain. (The record already stores last-entry.)
4. Tell the user who reported it, and say what happened.

## 6. Preventing recurrence

- **Freshness policy.** Each record carries `last_verified`; a scheduled job fails a build or raises an alert when a record is older than a set age (for example 90 days for hours), and a link checker compares the official page's text hash with the stored one to detect a change. Static hours are the largest source of staleness in my design; I would say so plainly.
- **A live source of closures** where one exists (an official notices feed or a maps or places API), used as an override that can only *remove* an option, never add one.
- **Safety margin in the planner:** treat closing time minus a configurable buffer as the latest arrival, and show the last-entry time next to each stop.
- **The invariant test:** every plan produced in production is re-verified by the independent checker before it is shown; a failure returns a plan with the offending stop removed and logs an alert. This turns a class of bugs into a monitored one.
- **Add the case** to the evaluation set, plus a property test over every place, season boundary and start time.
- **Observability:** the additions in section 2, with an alert on the rate of "hours changed" reports and on plans whose stops are within the buffer of closing.
- **A blameless write-up** (timeline, cause, what detected it, what would have detected it earlier), added to `DECISIONS.md`.

## What I can honestly say about my own prototype

The likeliest causes in this system are, in order: (2) a stale or wrong record, (6) a special closure, and (4) a boundary or season error. Causes (1), (7) and (8), the ones people expect from an LLM system, are the least likely because the times are not produced by the model. That is the property the architecture was designed to have, and the incident process above is how I would verify it rather than assume it.
