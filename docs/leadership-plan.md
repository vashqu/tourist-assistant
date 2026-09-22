# Leadership and coaching plan

Team: two backend developers (B1, B2), one frontend/mobile developer (F), one junior AI/ML developer (J), and me as technical lead.

My goal would be to set the architecture, interfaces and quality bar, while making sure the implementation is genuinely owned by the team. I would stay closely involved in the parts where failures can look plausible while still being wrong, especially the feasibility planner and grounding checks, but I would not want those components to become dependent on me.

## My role

I would define the main contracts early: the record schema, `TurnContext`, session-state types, the planner interface, and what we mean by a grounded response.

For the planner and grounding layer, I would work closely with the developers on the first implementation and review changes until there is enough shared knowledge in the team. Everything else would have a clear owner, with me focusing on design decisions, reviews, unblockers and the evaluation standard rather than implementing every critical component myself.

## Workstreams and owners

| Workstream                                                                            | Owner                          | Notes                                                                           |
| ------------------------------------------------------------------------------------- | ------------------------------ | ------------------------------------------------------------------------------- |
| Content and ingestion: schema, YAML loaders, validation, provenance, freshness checks | J, reviewed by B1              | A good first area for the junior developer because it is bounded and testable   |
| Routing, weather, travel-time cache and fallbacks                                     | B1                             | I define the interfaces and expected failure behaviour                          |
| Deterministic planner and proposer                                                    | B2, with me as second reviewer | We pair on the first version because this is one of the highest-risk components |
| Orchestration, RAG and session state                                                  | B1 + B2                        | Starts once the core contracts are stable                                       |
| Conversation interface, API and UI                                                    | F                              | Works against a stubbed `handle_turn` interface from week 2                     |
| LLM evaluation and observability                                                      | J with me                      | Junior owns the harness; I define the evaluation criteria                       |
| Documentation and decision log                                                        | Everyone                       | Decisions are documented as they are made rather than at the end                |

## Timeline

| Weeks | Focus                                                                                  | Milestone                                                                                                |
| ----- | -------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------- |
| 1–2   | Schema, ingestion, validation, API contract, CI, tests and linting                     | **M1:** schema and knowledge-base validation pass; `handle_turn` interface agreed                        |
| 3–4   | Weather/routing clients, caching and planner                                           | **M2:** planner passes boundary cases for opening hours, last entry, weather and impossible time windows |
| 5–6   | Extraction, orchestration, RAG, session state and UI integration                       | **M3:** complete end-to-end turn through CLI and UI using recorded model outputs                         |
| 7     | Gold/held-out evaluation, load and rate-limit tests, security review and documentation | Release candidate and go/no-go decision                                                                  |
| 8     | Buffer, pilot and fixes                                                                | Limited rollout                                                                                          |

The main dependencies are deliberate: the schema before the planner, routing before route optimisation, stable `TurnContext` and API contracts before UI integration, and the evaluation harness before prompt or model changes.

## Code review and testing

Every PR needs at least one reviewer who is not the author. Planner and grounding changes initially require my review as well, but I would gradually spread that responsibility as the team becomes familiar with those areas.

For behavioural bugs, I would expect the failing example to become a regression test before the fix is merged. Reviewers should be able to replay the failure, apply the change and verify that it no longer occurs.

For model-facing changes, the PR should also include the evaluation scorecard before and after the change.

I would use an 85% coverage target for new code as a baseline, but not treat coverage as evidence that the system is correct. It will not catch issues such as extraction drift, stale data, unsupported commentary or weak tests. Those need dedicated evaluation cases, human review and tests where removing an important safeguard should cause a known case to fail.

Data changes would be reviewed like code: source, verification date and load-time validation are required.

## LLM evaluation

I would maintain several complementary forms of evaluation:

1. **Gold set:** authored examples covering factual questions, itinerary planning, constraints, weather, follow-ups, unsupported requests and adversarial cases, with automated checks wherever possible.
2. **Recorded outputs:** real model responses stored as fixtures so known failures can be replayed offline. These are refreshed after important prompt/model changes and periodically to detect drift.
3. **Independent verification:** generated plans are checked by deterministic code that is separate from the planner itself.
4. **Human review:** a sample of responses is scored using a fixed rubric for clarity, usefulness and claim-level support.
5. **Held-out set:** real user requests that are not repeatedly used while tuning the system, so we still have a useful measure of generalisation.
6. **Regression rule:** prompt or model changes do not merge without an evaluation comparison, and material regressions require an explicit explanation.

## Production risks and rollout

| Risk                 | Response                                                                                                                                    |
| -------------------- | ------------------------------------------------------------------------------------------------------------------------------------------- |
| Provider rate limits | Paid tier or self-hosted option, per-session token budgets, queueing, caching repeated extraction and shorter prompts                       |
| Prompt injection     | Schema-validated extraction, reviewed knowledge-base content, fixed refusal paths, output grounding checks and adversarial evaluation cases |
| Stale opening hours  | `last_verified` metadata, freshness alerts, change detection on official sources and live closure information where available               |
| Model/provider drift | Pinned model versions where possible, scheduled evaluation runs and monitoring of backstop/validation failure rates                         |
| Privacy              | Minimal session data, short retention, redacted logs and a clear retention policy                                                           |
| Cost                 | Track tokens and cost per turn; use smaller models for structured extraction and larger models only where they add value                    |

For rollout, I would start with internal dogfooding, then a limited pilot behind a feature flag, and only then move to wider release.

The production dashboard should cover latency, errors, rate limits, planner/grounding failures, clarification or refusal rates and user-reported issues.

If model-generated commentary fails validation, the system should still be able to fall back to the verified, code-rendered answer.

# Coaching exercise

The junior developer sends the user request and a list of attractions directly to the LLM and asks it to build the schedule. The result reads well, but some travel times are impossible, museums may be closed, stops overlap, the route moves back and forth across the city and weather is ignored.

I would start by reproducing those failures with the developer rather than simply telling them that the design is unreliable.

First, we would write a small checker that takes a schedule and flags obvious problems: overlapping activities, arrival after closing, travel times shorter than the actual route time and excessive travel distance. We would run the current prompt on several examples and compare the results. That makes the key problem visible: a schedule can look convincing and still be wrong.

I would then explain the design principle in practical terms. The LLM is useful for understanding the user's preferences and producing natural language, but it should not be the source of truth for constraints we can calculate or verify directly.

We would move those responsibilities into code incrementally. Opening hours and overlaps become deterministic checks. Travel times come from a routing service. For a small number of stops we can evaluate possible orderings; for larger plans we can use an optimisation heuristic. Weather becomes another structured input to the planner.

After each change, the junior developer reruns the same tests and can see which class of failures has disappeared. They write the implementation, while I pair with them on the first part and review the PRs. That keeps ownership with them instead of turning the exercise into me replacing their solution.

The LLM's role then becomes narrower: extract preferences such as "I have five hours", "I prefer museums" or "avoid outdoor activities if it rains", and explain a plan after it has been verified by code.

Finally, I would ask the developer to explain the architecture back to me and identify what can still fail, such as stale opening hours or unusual user requests. The goal is not just to fix this itinerary example, but to build the habit of asking which parts of an LLM output can be independently checked and should therefore be checked by code.
