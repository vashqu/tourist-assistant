# Production incident exercise

**Report:** “The assistant told me to visit a museum at 18:00, but when I arrived it had already closed.”

I would start by tracing where the 18:00 recommendation came from. In this architecture, the LLM should not be deciding visit times itself: the schedule should come from the planner using opening hours, travel time and the user's available window. So the investigation is really about finding the first point where the system's state stopped matching reality.

## 1. Triage and preserve the incident

First I would collect enough information to reproduce the exact case:

* which museum was involved;
* the date of the visit and the user's local time;
* the original user request and assistant response;
* whether 18:00 appeared in the structured itinerary or only in generated commentary;
* the session or trace ID;
* a screenshot or transcript if available.

I would also check whether the same museum record was used in other recent plans. If several users were given the same incorrect opening time, I would treat it as a broader production issue and mitigate it immediately rather than waiting for the full investigation.

## 2. Inspect the trace

For the affected turn I would want to see the full path from input to response:

* user message;
* structured extraction from the model;
* merged session state;
* resolved place and date;
* retrieved sources;
* `TurnContext`;
* opening-hours record used by the planner;
* weather and routing results;
* planner input and output;
* LLM input and raw output;
* grounding or backstop checks;
* final response shown to the user;
* model/tool errors and latency.

The important requirement is that these events share a trace ID so the user-facing answer can be followed across the whole system.

The current prototype already logs one JSON record per turn with extraction, intents, sources and response blocks. Before production, I would extend this to include the raw writer input/output, the version of every place record used, its `last_verified` timestamp, whether routing/weather came from a live source or a fallback, and enough information to replay external calls. Without that, historical incidents are much harder to reproduce exactly.

## 3. Find the first incorrect layer

I would work backward from the final response rather than assuming the LLM caused the problem.

| Layer                      | What I would check                                                                                                                            |
| -------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------- |
| Final response             | Did 18:00 appear in the verified itinerary, or did the LLM introduce it only in commentary?                                                   |
| Source data                | Did our museum record say it was open at 18:00 on that date? Check seasonal hours, closed dates, last entry, source and `last_verified`.      |
| Retrieval/place resolution | Did we resolve the correct museum, or accidentally attach the hours of another similarly named place?                                         |
| External API               | If hours came from an API, what exact response did it return? Was the response cached or stale?                                               |
| Tool selection             | Did the system actually call the opening-hours/routing tools, or answer without them?                                                         |
| Date/time handling         | Was the correct date, timezone and seasonal period used? Was 18:00 interpreted as arrival time when it should have been the end of the visit? |
| Planner logic              | Given the correct opening hours, did the planner incorrectly allow the visit?                                                                 |
| Context construction       | Were the correct hours and planner result actually passed to the final model?                                                                 |
| Prompt / LLM               | Did the model alter or invent a time that was not present in the verified plan?                                                               |
| Output validation          | If it did, why did the grounding check not reject it?                                                                                         |

The key is to identify the **first incorrect state**, not simply the component where the error became visible.

For example, if the source record says the museum closes at 17:00 but the planner schedules it at 18:00, the planner is wrong. If the record itself says 19:00 while the official source says 17:00, the planner may have behaved correctly using stale data.

I would also run the plan through the independent feasibility checker used during evaluation. That gives me a useful separation between “the planner produced an invalid schedule” and “the planner produced a valid schedule from incorrect inputs.”

## 4. Reproduce the issue

Once I have the incident data, I would replay the request using the same:

* application version;
* place-data version;
* extracted request;
* fixed application clock and timezone;
* cached routing and weather responses where available;
* prompt and model version.

Ideally this replay can run offline and deterministically.

If I can reproduce the failure, I turn the incident into a failing regression test before changing the code.

If I cannot reproduce it, I compare the historical and current inputs. A changed museum record, different API response or model/prompt version may explain why the behaviour disappeared. That difference is part of the root cause, not something to ignore.

## 5. Immediate mitigation

The mitigation depends on what I find.

If the opening-hours record is wrong, I would correct it, update its source and `last_verified` field, invalidate any relevant cache and rerun validation.

If the problem affects a specific museum but the root cause is still unclear, I would temporarily exclude that venue from generated plans.

If the planner is allowing invalid visits, I would block any itinerary that fails the independent feasibility check until the fix is released.

For opening-hours information more generally, I would use a conservative fallback: avoid recommending arrivals too close to closing and clearly tell the user when opening times should be confirmed from the official venue source.

Once the cause is understood, I would also respond to the user who reported the issue and explain what happened.

## 6. Preventing similar incidents

I would make the prevention proportional to the root cause, but several safeguards are useful regardless.

**Freshness and provenance.** Every opening-hours record should carry its source, `last_verified` timestamp and version. Records that have not been checked recently should raise an alert or be treated with lower confidence.

**Live closure information.** Where a reliable official feed or places API exists, I would use it as an override for temporary closures, holidays or other exceptions that static data may miss.

**Planner safety margin.** The planner should not treat the published closing time as the latest possible arrival. It should consider visit duration, last entry and a configurable safety buffer.

**Independent validation.** Before any plan is shown, a separate checker should verify opening hours, travel times, overlaps and timing constraints. If a stop fails validation, the system should remove or replace it rather than presenting the plan anyway.

**Regression coverage.** This exact incident becomes part of the evaluation suite, together with broader cases for seasonal hours, last-entry times, holidays and arrivals close to closing.

**Better observability.** Production traces should make it possible to answer, for any recommendation: which source supplied the hours, when they were verified, which planner decision used them, and whether the final LLM changed anything.

Finally, I would write a short blameless incident report covering the timeline, root cause, why the existing safeguards did not catch it, and what change would have detected it earlier.

The main architectural principle is that a factual recommendation such as “visit at 18:00” should always be traceable back to a specific source and a specific scheduling decision. If we cannot explain where that value came from, the system is not observable enough for production.

