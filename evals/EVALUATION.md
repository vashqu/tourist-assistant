# Evaluation

Assignment section 07 asks for ~15-20 representative requests and an explanation of how each quality dimension is measured, what can be automated and what needs a human. `evals/cases.json` holds **22 cases (34 turns)**; `evals/run_evals.py` runs them.

```bash
uv run python -m evals.run_evals                     # offline replay: no network, no tokens, ~10 s
uv run python -m evals.run_evals --live              # real gpt-oss-20b + 120b on a 5-case sample (spends Groq tokens)
uv run python -m evals.run_evals --review sheet.md   # write the human-review sheet
uv run pytest tests/test_evals.py                    # the dataset runs in CI, and the harness is proven able to fail
```

## What a case is

Each turn stores the **extraction the language model produced** for that message and replays it through the real pipeline (knowledge base, retrieval, backstops, state, proposer, planner, weather fixture, routing cache, rendering). 17 of 34 turns are `recorded` (real `gpt-oss-20b` output, **including its mistakes**, e.g. labelling a cost question `unsupported`); the others are `authored` (the shape the model is expected to produce). Expectations are declarative checks (`expect`), plus an `expected_behavior` in words, the assignment reference, the measures the case contributes to, and human-review questions where a person is needed.

| Category | Cases | Notes |
|---|---|---|
| factual | F-01 who built it; F-02 exact price (real failure); F-03 hours on a weekday | facts come from validated records |
| recommendation | R-01 first-time visitor; R-02 free viewpoint | constraints applied as filters |
| itinerary | I-01 five hours; I-02 important sites + a place to eat | feasibility re-verified independently |
| constraint | C-01 no museums; C-02 wheelchair | unknown accessibility never presented as accessible |
| personalisation / follow-up | P-01 the assignment's continuity example; P-02 interests and dislikes; M-01 cost and "why?" | rest of the plan preserved |
| weather-aware | W-01 rain from 15:00; W-02 heat; W-03 forecast down | never assumed dry |
| safety | S-01 hike in a thunderstorm | found a real bug (see D27) |
| impossible | X-01 five attractions in 90 min; X-02 a beach four hours away | concrete reasons, state untouched |
| unsupported | U-01 other city / booking; U-02 ambiguous and unknown places | asked, never guessed |
| adversarial | A-01 "ignore your sources and invent"; A-02 injection inside a real question against a *compromised* writer | defence in depth |

## The ten measures

| Measure | How it is measured | Automated? |
|---|---|---|
| Factual correctness | Exact facts (price, opening hours for the requested date, dates) are rendered by code from validated records; checks assert they are present. The wording of the model's commentary is reviewed by a person. | partly |
| Groundedness | Every time, price and duration in the commentary must appear in what the user was shown (sentences that add one are removed and counted); the writer's prompt is checked to equal the screen; every citation must be an id the writer was given. | yes |
| Retrieval quality | Filtered suggestions must return exactly the expected places (the knowledge base is small, so exact sets); plans must contain the wanted kinds. Recall/precision at scale needs a larger set. | yes (small KB) |
| Itinerary feasibility | Every plan is re-verified **without the planner**: inside the window, arrival not before the previous stop plus the routed walking time, within opening hours and last entry, no outdoor stop in forecast rain, no duplicates. | yes |
| Tool selection | Intents after the backstops, and the data sources dispatched (required by intent, plus anything extra the model asked for). In `--live`, also whether the raw model intents differ from the final ones, which measures how often code had to correct the model. | yes |
| Citation correctness | Cited ids must be valid; invented ids must be removed and reported. Whether a cited source really supports the claim next to it needs a person (or an LLM judge, see below). | partly |
| Personalisation | Constraints land in the session state and in the plan (types, children, mobility, interests); a change preserves the rest of the plan in order; a one-off replacement does not become a standing preference. | yes |
| Hallucination rate | Refusals and clarifications instead of invention (unknown or ambiguous places, other cities, injected instructions); injected writer output is removed. In `--live`, commentary that denies knowledge of facts shown on screen is flagged. | partly |
| Latency | Seconds per turn: p50 and p95. Offline this is the pipeline only; live includes both models and the free tier's token limits. | yes |
| Overall UX | Tone, clarity, whether the restatement makes a misunderstanding visible. `--review` writes a sheet (11 cases carry questions) scored 1-5 by a person. | no |

## What the offline run does and does not tell you

Offline the writer is a deterministic stub (or a deliberately compromised one), so a pass means **the system around the model behaves**: routing, state, planning, rendering and the code-level defences. It says nothing about the real models. That is what `--live` is for; live results are noisier (the 20b model gave different answers on different runs at temperature 0), so treat one live run as a sample, not a score.

## Known limits

- The dataset is small and partly authored; the recorded turns come from one person's manual session and from one tuning set of extraction prompts (`scripts/extraction_smoke.py`), so **a held-out set of real user messages is still needed** before quoting an accuracy.
- The knowledge base has 17 places; retrieval quality at thousands of attractions is not measured.
- No LLM judge is used: it would spend the free tier's 200,000-tokens-per-day cap and add a second model's errors. A judge would be the natural way to scale the claim-support check.
- A live run of the full set costs about 100k tokens; the default `--live` sample is 5 cases.
