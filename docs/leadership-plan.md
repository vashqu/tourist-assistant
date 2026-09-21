# Leadership and coaching plan

Team: two backend developers (B1, B2), one frontend/mobile developer (F), one junior AI/ML developer (J). I am the tech lead. My aim is that the team builds the system and can explain it, and that I am not the only person who can change the risky parts.

## My role

I own the contracts, not the features: the record schema, the `TurnContext` and session-state types, the planner's interface (request, verified plan, reasons) and the definition of "grounded". I write the first version of, and review every change to, the two components where a mistake is silent and expensive: the **feasibility planner** and the **grounding checks**. I delegate everything behind those contracts. I also set the review rules and the evaluation bar below.

## Workstreams and owners

| Workstream | Owner | Notes |
|---|---|---|
| Content and ingestion: schema, YAML loaders, validation, provenance, freshness checks | J with B1 as reviewer | Good first work: small, testable, teaches Pydantic |
| Routing, weather, travel-time cache and fallbacks | B1 | Interfaces defined by me |
| Deterministic planner and proposer | B2, with me as second reviewer | The core; pairs with me at the start |
| Orchestration, RAG, session state | B1 and B2 | After the contracts are frozen |
| Conversation interface, API and UI | F | Works against `handle_turn` from week 2 on a stub |
| LLM evaluation and observability | J with me | See below |
| Documentation and decision log | Everyone; I review | One entry per decision, as in `DECISIONS.md` |

## Timeline (7 weeks)

| Weeks | Focus | Milestone |
|---|---|---|
| 1-2 | Schema, content ingestion, validation; API stub; CI, test and lint setup | **M1**: schema and knowledge-base validation pass; `handle_turn` contract agreed |
| 3-4 | Weather and routing clients with cache; planner on the frozen schema | **M2**: planner passes boundary tests (opening hours, last entry, rain, impossible windows) |
| 5-6 | Extraction and validation, orchestration, RAG, session state, interface | **M3**: end-to-end turn loop through the CLI and UI on recorded model outputs |
| 7 | Evaluation on the gold and held-out sets, load and rate-limit tests, security review, docs | Release candidate; go/no-go against the exit criteria |
| 8 (buffer) | Pilot with monitoring, fixes | Limited rollout |

**Dependencies:** the schema before the planner; the routing cache before permutation search; the `TurnContext` freeze before the writer and the UI; the evaluation harness before any prompt change (so prompt changes are measured, not felt).

## Code review and testing

- Every PR needs one reviewer who is not the author; planner and grounding changes need me too.
- **Reviewers replay, not only read.** A behavioural PR includes the failing turn as a recorded test; the reviewer runs it before and after. For the model-facing parts, the PR attaches the evaluation scorecard diff.
- A coverage gate (85% for new code) is a floor, not evidence of quality. **It does not catch** extraction drift (the small model labelling the same message differently next month), hallucinated or generic commentary, stale data, or a test that asserts nothing. Those are caught by the evaluation set and by human review, and by mutation-style checks: removing a defence must make a named case fail.
- Data changes are reviewed like code: source and date required, load-time validation.

## LLM evaluation workstream

1. **Gold set**: authored cases with expected behaviour (factual, itinerary, constraint, weather, follow-up, unsupported, adversarial), each with an automated check where one exists.
2. **Recorded outputs**: real model outputs stored as fixtures, so tests replay the model's real mistakes offline and cost nothing. Refreshed monthly and after any model or prompt change, so that drift shows as diffs.
3. **Independent verification**: every plan is re-checked by code that does not use the planner.
4. **Human review**: a sampled sheet for tone, clarity and claim-level support, scored on a fixed rubric by two people.
5. **Held-out set**: real user messages, never used for fixing backstops, to give an honest accuracy figure; the gold set is contaminated by design, since I fix what it finds.
6. **Regression rule**: no prompt or model change merges without a scorecard, and a drop in any measure needs a written reason.

## Production risks and rollout

| Risk | Response |
|---|---|
| Provider rate limits (my prototype measured 8,000 tokens/min and about 200,000/day on the free tier, roughly 75 turns/day) | Paid tier or self-hosted models; a token budget per session; queueing with a clear "busy" message; cache extraction for identical messages; shorter prompts |
| Prompt injection (user text, and eventually scraped content) | Code-level containment (refusals are fixed text; the writer's output is checked and can carry no unverified figure); the extraction output is schema-validated; a red-team set in the evaluation; only reviewed content in the knowledge base |
| Stale opening hours | `last_verified` freshness alerts, official-page change detection, a live closure feed that can only remove options, and a visible "confirm on the official site" |
| Model or provider drift | Pinned model ids, weekly evaluation run, alerting on the backstop-fired rate (a rising rate means the extractor drifted) |
| Privacy | Session data minimal and expiring; no personal data in logs; a retention policy |
| Cost | Measure tokens per turn per model; small model for extraction, large one only for commentary |

**Rollout:** internal dogfooding, then a small percentage of users behind a flag, then general release, with dashboards on latency, error and rate-limit rates, backstop and grounding-removal rates, the share of turns ending in clarification or refusal, and user reports. A kill switch falls back to the code-rendered answer with no commentary.

# Coaching exercise (479 words)

**The scenario:** J asks the model to build the schedule from a list of attractions; it looks convincing, but times are impossible, museums are closed, the route zigzags, stops overlap, weather is ignored.

I would not begin by telling J the design is wrong; I would let J find out. A code review that says "do not do this" teaches a rule; a failure J reproduces teaches a reason.

**Step 1: make the failures visible.** Together we write a checker, about thirty lines of Python, that takes any schedule and reports overlaps, arrival after closing, travel time shorter than the walking time, and total distance. We run J's prompt on ten inputs and read the report. J will see that "convincing" and "correct" are different measurements, and that only the second can be checked. Then J varies the prompt, the model and the temperature and sees that the failures move but do not disappear.

**Step 2: explain why, in plain terms.** A language model predicts plausible text. A schedule that reads well is plausible. Opening hours, travel time and ordering are arithmetic and a graph problem: there is a right answer, and being nearly right is wrong. The model has no clock and no map, and it does not notice when it is wrong. I would say it this way: the model is a strong reader and writer, and a poor calculator; use it for the first, and give the second to code.

**Step 3: move one failure at a time into code, in pairs.** First overlaps and closing hours: a small function that checks a proposed schedule against opening periods, with a test for each failure we found. Then travel times from a routing service, not from the model. Then ordering: on a handful of stops we can search every ordering and keep the best feasible one. Then the weather rule. After each step, J reruns the checker and watches the failure count fall. J writes the code and I review, so that J owns it.

**Step 4: give the model its proper job.** The model now understands the request ("I have five hours, I like museums, I have a child") as structured fields and writes a short explanation of a plan the code has verified. It no longer decides anything that has a right answer.

**Step 5: J teaches it back.** I ask J to explain to me, as to a colleague, why the schedule is computed by code, and what would still go wrong (stale data, an unusual request). If J can explain the limit, J has understood the principle and not only the fix.

**Why this way.** It replaces a rule by evidence, keeps J's ownership of the result, and builds the habit I want in the whole team: before trusting a model's output, ask what could check it.
