# Technical design note: AI Tourist Assistant for Athens

Every choice below has an entry in [`DECISIONS.md`](../DECISIONS.md) (D-numbers in brackets) with the options I considered and what I gave up.

## 1. Goal and the design principle

A visitor describes their time, interests and constraints and gets an itinerary that is *feasible*: each stop is open on arrival, the walking is real, and the weather is respected. They can revise it over several turns. The assignment weights itinerary feasibility and LLM architecture most, and a wrong time or price is worse than a missing one, so I made one rule the centre of the design:

> **The models understand and write. Code decides and computes. Facts come from records and live APIs, never from a model's memory.**

A model is used where language is the problem (what does "no museums, I'm with a ten-year-old" mean; write two sentences about the plan). Code is used wherever there is a right answer (opening hours, walking time, ordering, price sums, dates).

## 2. Architecture

![Architecture](architecture.svg)

The editable diagram, an ownership table (what is LLM, RAG, live API, code, or "never guessed") and a walkthrough are in [`architecture.md`](architecture.md). One turn:

1. **Extraction** (`gpt-oss-20b`) turns the message into a structured *delta*: intents, constraints, the user's words for places and dates.
2. **Validation and backstops**: Pydantic checks the schema; closed-pattern code fixes what the small model reliably misses.
3. **State merge** into a typed session state; ambiguity becomes a question and the turn stops.
4. **Dispatch**: code decides and dispatches the sources the intent requires (a plan needs weather and routing); model-requested sources are telemetry and cannot trigger or suppress a tool.
5. **Capabilities**: retrieval, weather, walking times, proposer plus planner, price ledger, notes.
6. **One `TurnContext`**: code renders the exact content (schedule, prices, hours) from it.
7. **Commentary** (`gpt-oss-120b`) writes two to five sentences from a bounded bundle derived from that context; code checks its citations and figures.

**Why hybrid rather than a free agent loop (D4).** Options: (a) one agent with tools; (b) an intent router with deterministic dispatch; (c) hybrid. In (a), "this must come from a live API" depends on a small model choosing to call a tool, and the time arithmetic depends on it too. In (b) alone, free-form requests are brittle. I chose (c): the model maps language to a schema (the part it is good at) and code owns control flow. Cost: less flexibility, and code backstops for extraction errors. I wrote the loop by hand, without a framework, so every step can be explained and debugged.

## 3. LLM architecture and provider (D2, D2b)

Groq serves both models: **`gpt-oss-20b`** for extraction (a narrow structured task, latency and cost matter) and **`gpt-oss-120b`** for commentary (fluent, and its output is checked). Selection criteria were tool and structured-output support, latency, cost and context size. My first choice, a Llama model, was no longer available on the account, so I revised the ids after checking the live model list (D2b). The extraction output is JSON validated by Pydantic; a malformed reply is an error the user sees, not a silent default. The model never resolves dates or picks places: "tomorrow" and "the second one" are resolved by code against the clock and the last list shown.

**Measured constraints.** Free tier: 8,000 tokens per minute per model and 200,000 tokens per day for the 20b (not shown in headers; I found it when my runs hit it). A turn costs about 2,600 tokens for extraction, so about **75 turns a day**. Rate-limit errors are named in the reply and leave the session unchanged. For production I would move to a paid tier or self-hosted models; this is the first thing that breaks under load.

## 4. RAG (D5 to D8, D11, D12 to D15)

- **Knowledge base:** 17 places as YAML, one record per attraction: structured fields (seasonal `hours_periods`, last entry, price, accessibility, coordinates, booking) plus a prose summary, each with provenance and a verification date. Places are discrete entities and the facts that matter (hours, price) must be exact, so I keep them structured and read them by ID; prose is for retrieval and citing. Pydantic validates at load with `extra="forbid"` and cross-field rules (the seasons cover the whole year; price tier agrees with the price; a price exists exactly when it is verified).
- **Chunking:** one document per attraction (D6). The retrieval text is name, area, tags and summary only, because the embedding model truncates at 128 tokens (D11); embedding the whole record would have cut off the tail.
- **Embeddings and store:** local `paraphrase-multilingual-MiniLM-L12-v2` (free, multilingual for later) and Chroma, with hard constraints applied to validated records before vector ranking (D3, D7). At 17 places a numpy search would do; Chroma is the option that scales.
- **Retrieval use:** retrieval *proposes*; filters (indoor, free, accessible) are hard constraints applied to validated records before vector ranking; the facts shown come from the record, not from the retrieved text. Safety notes are not embedded: a condition (heat, storm) triggers a lookup.
- **Attribution:** each answer lists the sources of the records used; the commentary cites `[source_id]`, which code validates against the ids it was given (D8).

## 5. Live data and tools (D9, D16, D17)

**Weather (mandatory).** Open-Meteo returns hourly data plus sunrise and sunset; a validated snapshot is turned into conditions by code using thresholds in `config/weather.yaml`. Live weather changes a plan in code: an outdoor stop is not placed in an hour with forecast rain and is swapped for an indoor one, and heat and storm notes are attached. If the forecast is unavailable the reply says "not checked"; the system never assumes dry. Example: "I have five hours tomorrow" with rain forecast from 15:00 moves the Acropolis to the morning and the museum to the afternoon.

**Walking times.** One OpenRouteService matrix call covers every pair of places and is cached on disk (the cache is committed, so the app needs no key). If the API is unavailable, a straight-line estimate is used and flagged. Transit and taxi are out of scope (D13).

## 6. Itinerary feasibility (D18, D18 addenda, D21, D25)

The plan is a structured `Itinerary`: activities with start, end, walking time before, and reasons. It is produced and verified by deterministic code:

- **Proposer (code, D21):** hard filters, then ranks candidate stops by fit to interests and priority. It only ranks; it does not decide feasibility.
- **Planner:** an exact depth-first search over orderings (stop counts are small) checks each stop against its opening period for that date, last entry, routed walking time, the visiting time and the weather rule; sunrise and sunset sites are handled; waits are capped at 60 minutes. If the set is infeasible it finds the subset with the **fewest drops** (ties by priority), and it can compress visits.
- **User-named places** are anchors: they are dropped last, and when one is dropped the reply gives its concrete reason ("needs about 90 min there plus 256 min of walking, but only 0 min left") and the trade-off.

**Why deterministic and not an LLM.** Feasibility is arithmetic and search with one right answer; a model is a text predictor that produces plausible schedules. I saw this failure mode directly and it is the subject of the coaching exercise. Deterministic code is testable (each boundary has a test), explainable, and it can be re-verified independently, which the evaluation does. I do not let the model emit the plan at all: it emits intent, and code assembles the plan. What I gave up is the ability of a model to make lateral suggestions; a future extension could let a model propose stops that the planner then verifies.

## 7. Conversation and state (D20)

State is a typed `SessionState` (window, constraints, interests, wanted types, requested stops, current itinerary, previous plan, notes, last list shown), not a transcript. Each turn produces a delta that code merges; the model receives a compact rendering of the state, so the context does not grow with the conversation and continuity ("no museums", then "make the second stop shorter") is handled by state, not by remembering text. Stateful replies begin with a restatement produced by code, so a misunderstanding is visible and correctable; canned and clarification-only replies do not. Place references are resolved by code (exact alias, word subset, plan preference, typo tolerance). Questions about a hypothetical ("can I visit X and Y in that time?") use scratch state and do not change the plan.

## 8. Reliability and safety

| Risk | Mechanism |
|---|---|
| Invented facts | Facts printed by code from records; unknown fields are `null` and named as unknown |
| Wrong times or prices in prose | The writer sees what is on screen and may not add a time, price or duration; `check_numbers` removes sentences with recognised numeric figures that were not provided (digit forms plus common written prices/durations) |
| Bad citations | All bracket styles are normalised, unknown ids removed and reported (D25) |
| Weak extraction | Backstops for closed patterns (ages, time words, "i meant X", cost and "why" questions) and Pydantic validation; every fill is reported in `--debug` |
| Ambiguity | Ask, never guess; a clarification turn returns only the question |
| Safety | Verified notes attached by code; a forecast storm gives "NOT ADVISED" and no trail claims |
| Refusals and injection | Fixed-text refusals after intent extraction, with no writer call; the writer treats user text as data; the evaluation includes a *compromised* writer to show the checks contain it |
| API failures | Named errors; the session is untouched |

**A principle I reversed (D25).** Originally the writer saw no times or prices, so it could not misstate them. This produced replies like "I do not have the price" while the price was on screen (the renderer and the writer were fed from two views of the same turn). I made them read one `TurnContext` and enforced accuracy by code instead of by omission. That is the answer to "why does the writer see times now": trust moved from what the model is shown to what the model is *allowed to say*, which code can check.

**Not done:** a prompt-injection hardening pass (poisoned place description, injection aimed at extraction). The current defences are structural (code-owned outputs), not adversarially tested at scale.

## 9. Evaluation (D27)

22 cases over 35 turns cover factual, recommendation, itinerary, constraint, personalisation, weather, follow-up, safety, impossible, unsupported and adversarial requests. Eighteen turns replay **real recorded model outputs**, mistakes included, through the real pipeline; every plan is re-verified by independent code that does not use the planner; tests prove the evaluation can fail (removing a defence makes named cases fail). Ten measures map to the assignment: factual correctness, groundedness, retrieval quality, feasibility, tool selection, citation correctness, personalisation, hallucination rate, latency, UX; the last needs a person, and citation support and factual wording partly do. `--live` runs a sample with the real models. Limits: small and partly authored; no held-out set; no LLM judge (token cap). Results from one live run are a sample, not a score. The unit suite has 427 tests.

## 10. Production considerations

- **Scale and cost:** the free tier supports about 75 turns a day, so production needs a paid or self-hosted tier. Cost per turn is dominated by extraction tokens, so I use the small model there. Cache forecast and walking times per city; memoise extraction of identical messages.
- **State:** the session is in memory; production needs a shared, expiring store. Per-destination isolation (a repository, index and forecast point per city) is required before adding a second city.
- **Data freshness:** hours are static. I would add freshness alerts on `last_verified`, official-page change detection, and a closure feed that can only remove options. The incident write-up ([`incident-response.md`](incident-response.md)) covers the museum-closed scenario.
- **Observability:** today a JSONL per turn. I would add the writer input and output, record versions, real-versus-fallback flags and a trace id, with alerts on backstop rate (extractor drift), grounding-removal rate and clarification rate.
- **Security and privacy:** validated structured output; code-level containment; only reviewed content in the knowledge base; minimal, expiring session data. The prototype's opt-in local JSONL contains raw messages and replies; production requires redaction, access controls and retention limits.
- **Rollout:** dogfood, a small share behind a flag, then general release, with a kill switch that falls back to the code-rendered answer with no commentary. Team plan: [`leadership-plan.md`](leadership-plan.md).

## 11. Limitations and next steps

Limitations: 17 places; walking only; one forecast point; English only; static hours; prices confirmed for 11 of 17; accessibility unknown for several places (so wheelchair users see a short list by design); noisy small-model extraction backstopped by code; generic commentary that is checked for grounding, not quality; a named far place can replace a one-stop plan (a deliberate policy, D25).

Next: transit and taxi tools; live hours and ticket availability; multi-city isolation and Greek; a held-out set and an LLM judge; shared session store and tracing; the hardening pass; a real interface on `handle_turn`.
