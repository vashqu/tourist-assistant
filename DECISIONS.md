# DECISIONS.md

One entry per architectural decision: Decision — Options considered — Why this one — What we gave up.
Raw material for the Technical Design Note (assignment section 11).

---

## D0. Destination: Athens, English only, ~20–30 attractions

- **Options considered:** compact/walkable cities vs sprawling ones; English-only vs multilingual content.
- **Why this one:** Athens' central sights are walkable, so travel-time logic stays simple; rich public content available. English-only keeps the prototype scoped. KB of ~20–30 attractions plus neighbourhood/practical docs is enough for non-trivial retrieval yet hand-verifiable (coordinates, hours, durations).
- **What we gave up:** Athens has real heat/summer-closure issues (good for the weather scenario) but some sites are outside the walkable core. Multilingual answers deferred.

## D1. Tooling: uv, Python 3.12

- **Options considered:** uv / pip / poetry / conda (CLAUDE.md mandates uv).
- **Why this one:** project requirement; `uv.lock` gives reproducible installs. Python pinned to 3.12 via `.python-version`.
- **What we gave up:** nothing material.

## D2. LLM provider: Groq, two-tier model split (model IDs SUPERSEDED — see D2b)

- **Options considered:** Anthropic Claude, OpenAI, local open-weights (Ollama), Groq-hosted Llama.
- **Why this one:** Groq key already available; fast inference; hosted Llama models. Two tiers:
  - `llama-3.1-8b-instant` — step 1: intent + constraint extraction to JSON (cheap, fast, one narrow job).
  - `llama-3.3-70b-versatile` — final response generation from already-validated data (better prose, better instruction-following on "only use provided facts"). Called once per turn to limit rate-limit pressure.
- **What we gave up:** the 8B model is weak at multi-step tool use and time arithmetic, which is why the design keeps its job narrow and puts correctness-critical logic in code. Free-tier rate limits require retry/backoff. No mock mode (decision: develop against the real API), so deterministic components must be unit-testable without the LLM.
- **Open item:** model IDs and Groq limits should be re-verified against Groq docs before final write-up.

## D3. Embeddings: local sentence-transformers, `paraphrase-multilingual-MiniLM-L12-v2`

- **Options considered:** `all-MiniLM-L6-v2` (English, ~90 MB); multilingual MiniLM (~470 MB); hosted embeddings.
- **Why this one:** Groq does not (to our knowledge) serve embeddings; local model keeps RAG offline and free. Multilingual variant covers Greek and other languages at small cost, giving a cheap answer to "add a second language".
- **What we gave up:** larger download, slower first load, slightly lower English-only retrieval quality than a specialised English model (untested — measure in eval).

## D4. Orchestration: hybrid — LLM understanding, code control

- **Options considered:**
  - A) single agentic tool-calling loop;
  - B) explicit intent router + deterministic dispatch;
  - C) hybrid: LLM extracts structured intent/constraints → deterministic code validates and dispatches (RAG, weather, feasibility engine) → LLM writes prose from validated data only.
- **Why this one:** (A) depends on the 8B model's tool-selection quality and enforces "must be live / must not be guessed" only via prompt wording. (B) is rigid for compound requests. (C) gives each boundary an owner: LLM = language understanding + prose; RAG = trusted facts; live API = weather; code = dispatch, time arithmetic, opening hours, validation. Predictable calls per turn (one 8B, one 70B).
- **What we gave up:** more code than (A); extraction schema needs care; malformed JSON from the 8B model needs a validate-and-retry path; less "emergent" flexibility than a free agent.

## D5. Knowledge base format: hybrid structured records + prose

- **Options considered:** prose-only (scraped/Wikivoyage text); structured-only (JSON/YAML); hybrid.
- **Why this one:** the feasibility engine needs exact fields (coordinates, opening hours, typical visit duration, indoor/outdoor, `last_verified`); RAG and the answer generator need prose. Each attraction is one record with both. Structured fields are read by ID lookup, never via similarity search.
- **What we gave up:** hand-curation effort (~20–30 records to verify). Opening hours are static data with a `last_verified` date, not live — the answer must say so. Content is written/paraphrased by us; if Wikivoyage text is used, CC BY-SA attribution applies.

## D6. Chunking: one document per attraction

- **Options considered:** fixed-size overlapping chunks; per-attraction documents; hierarchical (attraction + sections).
- **Why this one:** attractions are naturally discrete entities; a retrieval hit maps 1:1 to a bookable/plannable thing, which the itinerary engine needs. Avoids splitting a fact from its subject.
- **What we gave up:** embedding model max sequence length (believed to be 128 tokens for paraphrase-multilingual-MiniLM-L12-v2 — verify) means the full prose can't be embedded. We embed a short retrieval text (name, one-line summary, tags, area) and store the full prose as the injected document. Neighbourhood/practical-info docs are separate, also one-per-doc.

## D7. Vector store: Chroma (persistent, local)

- **Options considered:** in-memory numpy; FAISS; Chroma.
- **Why this one:** zero-infra, persists to disk, stores metadata alongside vectors and supports metadata filtering (e.g. type, indoor/outdoor) — useful for weather-driven alternatives. We pass our own sentence-transformers embeddings rather than Chroma's default embedder, so the model choice (D3) stays explicit.
- **What we gave up:** another dependency vs a ~20-line numpy cosine search that would suffice at ~30 docs. Chosen for a credible "how this scales" story and metadata filtering.

## D8. Attribution: source_id in metadata, cited by the generator, validated by code

- **Options considered:** no citations; model-generated free-text source names; `source_id` in metadata injected into context blocks with explicit citation tags in the answer.
- **Why this one:** each retrieved block is labelled with its `source_id`; the 70B model is instructed to cite using tags mapping to those IDs. A deterministic post-check parses tags and rejects any ID not in this turn's retrieved set (strip/fallback).
- **What we gave up:** the post-check verifies that a cited ID *exists in context*, not that the cited chunk *supports the claim*. Claim-level support is measured in evaluation (LLM-judge / human review), not enforced at runtime.

## D2b. Model IDs revised: gpt-oss-20b (step 1) / gpt-oss-120b (step 2)

- **What happened:** smoke test with the user's Groq key returned 404 `model_not_found` for both `llama-3.1-8b-instant` and `llama-3.3-70b-versatile`. Listing the account's models (`client.models.list()`) showed neither is available; chat options were `openai/gpt-oss-20b`, `openai/gpt-oss-120b`, `qwen/qwen3.8-27b` and Groq's `compound` systems.
- **Options considered:** (1) gpt-oss-20b + gpt-oss-120b; (2) qwen3.8-27b for both; (3) mixed families.
- **Why this one:** keeps the D2 two-tier idea (small/cheap model for narrow extraction, large model for prose) within one model family. Both returned valid JSON in JSON mode (~0.5s) on a test extraction.
- **What we gave up:** these are reasoning models (hidden thinking tokens count against limits/latency — measure). Groq's `compound` systems rejected: they call tools on their own, conflicting with D4 (code owns dispatch). Lesson: verify model IDs against the live model list, not docs/memory; make model IDs config, not constants.
- **Observation to follow up:** on "I have five hours tomorrow and I don't want the museum" the 20b model labelled the intent `recommend`, not `itinerary`, with a loosely worded test prompt. Intent definitions in the real extraction prompt must be explicit and covered by eval cases.

## D9. Travel times: HeiGIT / openrouteservice API (with straight-line fallback)

- **Options considered:** (a) haversine distance × walking speed (no network, underestimates on hills/street layout); (b) routing API (HeiGIT-hosted openrouteservice, real street network, matrix endpoint gives all-pairs durations in one call); (c) precomputed pairwise matrix stored in the KB.
- **Why this one:** user's choice. Real walking durations make the "geographically impossible itinerary" answer credible and map directly to the assignment's external-tool layer (maps/routing). The matrix endpoint returns durations for a set of attractions in one request.
- **What we gave up / risks:** a network dependency and free-tier rate limits (unverified — check). Mitigations planned: cache matrix results on disk (attraction set is small and static), fall back to haversine × walking speed × detour factor if the API fails, and mark the result as an estimate to the user. Note ORS expects coordinates as [lon, lat] (easy to get backwards). Key goes in `.env` (name: `HEIGIT_API_KEY`), never committed.
- **Boundary:** travel time is a deterministic tool result consumed by the feasibility engine; the LLM never estimates it.

### D9 addendum — verified (2026-09-21)
- Matrix endpoint `POST https://api.heigit.org/openrouteservice/v2/matrix/foot-walking` works with header `Authorization: <key>`; body `{"locations": [[lon, lat], ...], "metrics": ["duration","distance"]}`. Test: Acropolis→Syntagma = 1141 s / 1585 m.
- Response header `x-ratelimit-limit: 500` (assumed daily, scope unverified) → cache aggressively (attraction set is static; one matrix call covers all pairs).
- Response metadata requires attribution: "openrouteservice.org | OpenStreetMap contributors" — must appear in README/UI.

## D5 addendum — schema additions (user-requested)
- `price_tier`: coarse enum `free | low | medium | high` for filtering/preference matching. Explicitly *not* a live price; `cost_note` stays as free text.
- `mobility_accessible` (bool): can a user with mobility constraints access it. Booleans are coarse (many sites are partly accessible), so an optional `accessibility_note` string carries nuance. Unknown → the record must say so rather than default to true (safety-relevant).
- `requires_booking` (bool) and `booking_url` (nullable): `booking_url` holds the official direct booking link only. Rule (enforced by a load-time validator): `booking_url` may be non-null only if the record is `verified: true`; otherwise it stays null and the LLM prompt/UI omits any "book now" link. `requires_booking: true` with `booking_url: null` is valid ("booking needed, official link not confirmed").
- `setting` stays a three-value enum (`indoor | outdoor | mixed`) — user decision.

## D5 addendum 2 — schema changes from real data (2026-09-21)
- `opening_hours` replaced by `hours_periods`: list of `{from: "MM-DD", to: "MM-DD", hours: {mon..sun: [[open, close]]}}`. Reason: fetched official data showed seasonal hours (Acropolis Museum has summer/winter tables; the Acropolis has ~6 periods, with three different closing times in Sept–Oct alone). A fixed weekday table would silently give wrong answers. The engine selects the period containing the plan's date; periods may wrap the year end (e.g. 11-01 → 03-31).
- `hours_type: fixed | sunrise_sunset | always_open`. For `sunrise_sunset` (National Garden), the engine takes sunrise/sunset for the plan date from the weather API (Open-Meteo daily data) instead of stored times.
- `closed_dates` (fixed MM-DD) and `closed_movable` (e.g. `orthodox_easter_sunday`, computed in code; dateutil supports Orthodox Easter).
- `mobility_accessible` is nullable: `true | false | null` (unknown). Unknown must never default to true. Acropolis is `null` until an official source is checked.
- Provenance comments per field in the YAML: [F] fetched, [G] geocoded, [E] editorial estimate, [R] recalled, [W] weak third-party. Records with any unconfirmed hours are `verified: false`.
- Coordinates come from the HeiGIT Pelias geocoder (`https://api.heigit.org/pelias/v1/search`, same key; NOT under /openrouteservice/), cross-checked against recalled values (within ~20–45 m). Geocoder returns duplicates for the museum (one ~250 m off); pick the one agreeing with the second source. Parks are centroids, not entrances — routing snaps to nearest path; a known limitation.
- Format: YAML (pyyaml), one file per attraction under `data/attractions/`.
- Open finding (booking): `etickets.tap.gr` root returns a blank IIS page; `tickets.hh.gr` is the Ministry of Culture / ODAP "Hellenic Heritage" platform but the landing page does not confirm Acropolis tickets → `booking_url: null` until the author confirms a working official deep link.

## D5 addendum 3 — price tiers, Acropolis verification (2026-09-21)
- `price_tier` definition (general adult admission): `free` = 0; `low` ≤ 10 EUR; `medium` 11–25 EUR; `high` > 25 EUR. Acropolis Museum (20) = medium; Acropolis (30) = high. Tiers are for filtering/preference matching only; the answer must never present them as a live price.
- Acropolis record verified from the official timetable page (hh.gr): six hour periods matched; closed dates extended (adds Mar 25, Dec 26); price 30/15 EUR; accessibility partial (lift on north side, attendant advisable) → `mobility_accessible: true` with note.
- Source conflict recorded: official page says last entry 20 min before closing, author and reseller pages say 30. We use 30 (conservative for feasibility: safe under either rule). Lesson for interview: conflicting sources → pick the safe direction and record the conflict; do not silently choose.
- Author-reported (not on the official page, marked [U]): heat-related midday reduction "case by case", and the booking URL `tickets.hh.gr/...` (fetch failed with redirect loop). Heat-related closures are announced ad hoc → cannot be in static data; the assistant must say hours may change in extreme heat and point to official announcements. Good candidate for the phase-4 weather scenario (high temperature ⇒ warn + shift outdoor stops to morning/evening, never claim the site is open at midday).

## D6 addendum — measured (2026-09-21)
- `paraphrase-multilingual-MiniLM-L12-v2`: `max_seq_length = 128` tokens, 384-dim vectors. Measured token counts: summaries 21–28 (fit), full descriptions 118–135 (two of three would be silently truncated). Confirms embedding `summary` only and injecting `description` into the LLM context.

## D10. Record validation: Pydantic models (`tourist/models.py`), loaded by `tourist/kb.py`

- **Options considered:** plain Python validation function; Pydantic models.
- **Why this one:** typed records used across the engine; declarative field checks; `extra="forbid"` turns YAML typos into errors; cross-field rules in one place. Rules enforced at load time: booking_url requires verified; verified requires source_url + last_verified; coordinates inside the Athens box (catches swapped lat/lon); hours_periods cover every day of a leap year exactly once (no gaps/overlaps, year-wrap handled); intervals valid and open < close; all 7 weekdays present; visit_minutes ordered; id matches file name and is unique.
- **What we gave up:** one more dependency and some Pydantic machinery to explain; validators check structure and consistency, not truth (a wrong-but-well-formed opening hour still passes; that is what `verified` and provenance comments are for).
- **Verified by:** loading the 3 real records, and 7 deliberately broken variants (swapped coords, unverified+link, season gap, season overlap, close<open, key typo, missing weekday) all rejected. TODO: turn these into pytest tests.

## D11. Retrieval text = name + area + tags + summary (`tourist/retrieval.py`)

- **Options considered:** embed summary only; embed name + area + tags + summary.
- **Why this one:** visitors search in casual terms ("somewhere shady", "for kids", "Plaka"), not in encyclopedia phrasing; tags and area were written to carry those words. Cost: 42–59 tokens per record, well under the 128-token limit.
- **What we gave up:** tags can over-weight keywords in the vector. Not yet measured: with only 3 records k=3 returns everything, so a summary-only vs enriched comparison is meaningless until the KB has ~25 records. TODO: compare both variants on the eval queries.
- **Index is rebuilt from scratch from the YAML** (`build_index`), so it can never drift from the records; `data/chroma/` is git-ignored.
- **Smoke results (3 records):** "ancient history" → museum/Acropolis; "shady rest with kids" → National Garden; "Parthenon sculptures" → museum; a Greek query ("Ποιο μουσείο έχει γλυπτά;") correctly ranked the museum first (multilingual model pays off).
- **Observed failure:** "what to do on a rainy day" ranked the outdoor National Garden first. Embeddings capture topical similarity, not the inference "rain ⇒ indoor". This is why weather-driven choices are made by code using the `setting` field and live weather (metadata filter `where={"setting": "indoor"}` already works), not by asking the vector store. Direct support for D4.
- **No confidence threshold yet:** cosine distances for weak matches were still 0.8–1.0. A "no relevant result → say I don't know" cutoff must be calibrated on the full KB and the unsupported-question eval cases, not guessed now.

## D12. KB batch 1 (ancient sites) — findings (2026-09-21)

- Added: ancient_agora, olympieion, roman_agora, hadrians_library (official hh.gr pages fetched). Hours differ per site (Agora 19:30 summer/17:00 winter; Olympieion, Roman Agora, Hadrian's Library close at 15:00 in winter, not 17:00 like the Acropolis) — do not infer one site's hours from another.
- Schema convenience: `hours: {daily: [[open, close]]}` expands to all seven weekdays (validator + test), avoiding 42 hand-typed lines per record.
- `last_entry_minutes`: hh.gr pages say 20 min before closing; we store 30 everywhere (see D5 addendum 3). Cleaner design to consider: store the official value and apply a global arrival buffer in the engine.
- Accessibility: hh.gr lists amenities ("WC", "Accessibility", "Elevator") without route details → `mobility_accessible: null` with note, not `true`.
- Booking: timed entry appears only in search snippets of tickets.hh.gr pages ([S]); Olympieion booking URL left null (not found). Needs human confirmation.
- Coordinates: geocoder used; my recalled values were 70–130 m off for three sites (confirms not trusting recall). Kerameikos geocoded 550–650 m from recall — unresolved.
- **Kerameikos not added:** official page says "Summer hours: the site is temporarily closed". Schema has no way to express a temporary closure. Decision pending (add `status` field vs omit).
- Retrieval observations with 7 records: (1) "where did Athenian democracy happen" ranked Olympieion (0.497) marginally above Ancient Agora (0.503) — wrong, distances nearly tied; (2) Greek "Πού είναι η αρχαία αγορά;" ranked Roman Agora first, Ancient Agora second; (3) "cheap things to see" scored 0.87–0.90 for everything — price is not captured by embeddings, it must be a metadata filter on `price_tier` driven by the extraction step; (4) "rainy day" still ranks the outdoor garden first (see D11). Kept as eval cases; candidates for fixes: hybrid keyword+vector scoring, reranking, larger k with code-side filtering.

## D13. Scope: transport and Kerameikos out; KB batch 2 (2026-09-21)

- **Transport (metro/bus/taxi) NOT built.** The assignment mandates only live weather (sec. 02) and asks only that the design *explain* how further tools could be integrated (sec. 04). Transport goes in the write-up as an extension (routing/transit APIs, fare tables as a structured doc type, taxi tariff components). Consequence to state honestly: the assistant computes walking times only (HeiGIT); it does not plan transit journeys.
- **Kerameikos left out:** the official page says "Summer hours: the site is temporarily closed", and the schema has no temporary-closure status. Decision (user): omit rather than add a `status` field. Replacement: Panathenaic Stadium. Trade-off: we lose a natural "venue closed / stale data" eval case; the incident exercise (sec. 10) can still be answered from design.
- **Batch 2 added:** national_archaeological_museum, panathenaic_stadium, plaka (neighbourhood, always_open), central_market (closed Sundays), lycabettus_hill (always_open; funicular hours/fares explicitly unverified). KB = 12 records.
- **Data findings worth remembering:** (1) NAM opens Tuesdays only 13:00–20:00 in every season — real within-week variation inside a period. (2) Panathenaic Stadium price is 12 EUR (1 Oct 2025); search snippets said 3 and 10 EUR — stale, so snippets alone are not a source. (3) Search snippet said the Central Market is open daily; the official guide page says closed Sundays. (4) My recalled Lycabettus coordinate was the summit funicular station, not the lower station. (5) Geocoder found nothing for the Stadium or Market by name; reverse geocoding of a recalled point (what venues are within 150 m?) was used to validate them.
- **Retrieval, 12 records:** works for "best view at sunset" (Lycabettus), "local food" (Central Market), "Olympic history" (Stadium), "museum with statues and gold" (NAM), "wander old streets and cafes" (Plaka). Still wrong: "where did Athenian democracy happen" (Olympieion 0.497 vs Ancient Agora 0.503); "rainy day" (garden, Plaka top-2; NAM not in top 3); Greek "Πού είναι η αρχαία αγορά;" now ranks the Central Market first, because in everyday Greek "αγορά" means "market" — the multilingual model is right about the word, wrong about the intent. All go to the eval set as retrieval-quality cases.

## D14. KB batch 3, schema extensions, practical notes (2026-09-21)

- **Author verification applied:** NAM `requires_booking: true`, booking URL confirmed, `mobility_accessible: true` (elevators/entrances, author-reported [U]); Stadium closed 1 May (`closed_dates: ["05-01"]`, other national holidays unspecified); Central Market indoor meat/fish halls close on major national and religious holidays (note only, no dates); Lycabettus funicular content removed entirely (author decision), summit "reachable by car" recorded as author-reported.
- **Added (KB now 17 attractions + 1 note):** national_historical_museum (closed Mondays; hours differ Jul–Aug vs Sep–Jun; last admission 15:30), philopappos_hill (free, always_open, "predominantly step-free but not fully accessible"), pangrati (neighbourhood; the guide names squares/streets but no venues, so no venue names or hours are stored — nothing to go stale or invent), changing_of_the_guard (hourly change; Sunday 11:00 ceremony), akti_vouliagmeni (beach, 5 EUR entry, hours unknown, ~40 min from centre — supports the "museum + historic centre + beach in 3 hours" impossible-request eval case).
- **Schema extensions (each forced by real content):**
  1. `hours_type: unknown` — the beach's official page states no hours; forcing `always_open` would be a guess. Rule: `hours_periods` must be empty unless `hours_type == "fixed"`.
  2. `scheduled_events` (`days`, `start`, `repeat_every_minutes`, `duration_minutes`, `note`) — the guard change is an event at fixed times, not an opening interval. Duration is None because no official source states it. The engine (phase 5) can align a plan to "Sunday 11:00" deterministically.
  3. `PracticalNote` document type in `data/notes/` (`kind: note` in the index metadata) with `source_urls` (a note may combine sources). First note: heat_safety, built from the official Athens guide (Acropolis midday advice) and WHO heatwave guidance (avoid hottest hours, hydration, heatstroke signs, higher-risk groups). Emergency number 112 is recalled general knowledge, flagged in the file. Midday-hours reduction at sites in extreme heat is author-reported, not on an official page.
- **Sources rejected:** news/blog pages about heatwave closures (not authoritative); search-snippet-only facts (Evzones schedule appeared in snippets first but was only accepted after the official Tomb of the Unknown Soldier page confirmed it; the Evzones article itself did not).
- **Coordinates:** the National Historical Museum was validated via the Kolokotronis statue in front of it (~40 m); Akti Vouliagmeni via a reverse lookup returning "A' Plaz Vouliagmenis" (~±200 m — adequate for a beach 15 km away, would not be for a walking-time-critical stop).
- **Retrieval, 18 documents:** correct for hot day/dizzy → heat note (0.28/0.59), "old parliament museum" → NHM (0.214), "quiet local cafes" → Pangrati, "watch the guards" → changing_of_the_guard, "swim in the sea" → Akti. Wrong: "free viewpoint of the Acropolis" ranks the paid Acropolis/museum above Philopappos (the word "Acropolis" dominates; free isn't captured), "where did Athenian democracy happen" unchanged, and "rainy day" now returns the heat-safety note first. Lesson: notes must be pulled in by orchestration (`where={"kind": "note"}` when a heat condition is live), not by open similarity. All are eval candidates.
- **Open design question:** accessibility is now often "partial" (Acropolis, Plaka, Central Market, Philopappos, Lycabettus); a nullable boolean cannot express it. Proposed: `accessibility: full | partial | none | unknown`. Pending user decision; records currently use `null` + note for partial.

## D15. Retrieval architecture fixes, accessibility enum, weather provider (2026-09-21)

- **Akti Vouliagmeni hours:** author supplied "open daily year-round; summer typically ~08:00–20:00 or 21:00; winter closes earlier". These are approximate ("typically", "usually") and unsourced, so they are recorded in `hours_note` as author-reported and `hours_type` stays `unknown`. Encoding them as `hours_periods` would let the engine treat a guess as a hard fact.
- **"Free viewpoint" and "rainy day" are constraint problems, not similarity problems (extends D4/D11).** Step 1 (extraction) turns the user's words into constraints (`price_tier`, `type`, `setting`); validated code turns them into a Chroma `where` filter; the vector search only ranks within the filtered set. Verified: `price_tier=free AND type=viewpoint` → Philopappos, Lycabettus (paid Acropolis excluded); `setting=indoor` → only indoor sites. Implementation notes: (1) added `type: viewpoint` (Philopappos, Lycabettus retyped from `park`) — a filter on a value that isn't in the enum returns nothing; (2) the filter is built by code from the extraction *validated against the enums*, never passed through from LLM text; (3) always embed the query ourselves (`query_embeddings`), never `query_texts`, which would silently use Chroma's default embedder (also 384-dim, so it would not even error); (4) hard filters only for constraints the user explicitly stated (price, indoor/outdoor, child, accessibility); `type` is softer, and an empty result must relax constraints and tell the user, not fail. (5) Under a filter, absolute cosine distances are high (0.4–1.0) and no longer meaningful as a confidence signal; the "no relevant result" threshold has to be calibrated on the eval set.
- **Notes removed from the vector index (author decision).** `PracticalNote` gained `triggers: [heat|rain|storm|cold|wind]`; `kb.notes_for(conditions, notes)` is a plain lookup. Orchestration attaches a note when the live weather crosses a threshold, or when extraction says the user asked about that topic. Rationale: a note is conditional guidance, not searchable knowledge; the earlier "rainy day → heat note first" failure is impossible now. Trade-off: fine for a handful of notes; at hundreds, notes need retrieval again (own collection, own filter). Test: the heat note is absent from the index even for "heatstroke" queries.
- **Accessibility: enum `full | partial | none | unknown`, required, no default (deviates from the suggested `= "partial"`).** `mobility_accessible` removed. A default of "partial" (and a default note claiming a lift) would turn *not known* into a confident claim for the 7 records where sources say nothing — the exact failure the design forbids. Migration: full (Acropolis Museum, National Garden, NAM [U]); partial (Acropolis, Stadium, Plaka [U], Central Market [U], Lycabettus [U], Philopappos); unknown (Ancient Agora, Olympieion, Roman Agora, Hadrian's Library, NHM, Pangrati, Changing of the Guard, Akti). Stadium = partial because the page names only the field and stoa. `accessibility_note` stays a required string.
- **Weather provider: Open-Meteo (author decision).** Probe (2026-09-21): no key, HTTP 200 in 0.23 s, no rate-limit headers exposed. Hourly fields available: temperature_2m, apparent_temperature, precipitation_probability, precipitation, weather_code (WMO), wind_speed_10m, uv_index; daily: sunrise, sunset, temperature_2m_max, precipitation_sum, uv_index_max; `timezone=Europe/Athens`. Real forecast for 22 Sep: 4.0 mm rain, showers (code 80) with 43–45% probability from ~13:00, matching the assignment's "rain in the afternoon" scenario. Sunset 19:23 (21 Sep) is after the Acropolis's 19:00 closing — the National Garden's sunrise_sunset hours come from here. Forecasts change daily: the evaluation and tests need recorded weather fixtures, not live calls.

## D16. Weather tool: validated snapshot + code-computed conditions (`tourist/weather.py`, `config/weather.yaml`)

- **Options considered:** (A) pass raw hourly JSON to the LLM; (B) validated `WeatherSnapshot` plus condition flags computed by code, handed to the engine and the generator. **Chosen: B.**
- **Why:** the LLM must not do arithmetic on forecast numbers or decide what "rain" means. Code owns thresholds and produces `rain | storm | heat | cold | wind`, the same names as `PracticalNote.triggers`, so `kb.notes_for()` attaches safety notes with no mapping layer. The LLM only explains results.
- **Thresholds (config/weather.yaml, uncalibrated judgment calls, to be tuned on the eval set):** hot = feels-like ≥ 35 °C; cold ≤ 5 °C; rain = probability ≥ 40% AND ≥ 0.2 mm in the hour; strong wind ≥ 40 km/h; storm = WMO codes 95/96/99; snapshots older than 60 min are stale. Boundary behaviour is deliberate and tested: on 22 Sep 13:00 (43%, 0.1 mm) is not rain, 15:00 (45%, 0.2 mm) is. Feels-like max on 21 Sep was ~33 °C, so no heat flag today at 35 °C; whether that is right for tourists on exposed marble is an open tuning question.
- **Failure behaviour (author-agreed):** `WeatherUnavailable` is raised for network errors (one retry), HTTP errors, non-JSON, missing/null fields, hours or days the forecast does not cover, and stale snapshots are detectable via `is_fresh`. Nothing is ever assumed dry. Orchestration must then say the forecast is unavailable and avoid weather-dependent claims. Null values are rejected instead of defaulting, because a missing precipitation value defaulting to 0 would silently plan a picnic in a storm.
- **API for the engine:** `dry_windows(snapshot, start, end, thresholds)` (contiguous dry stretches, clipped to the range), `conditions_between(...)`, `hour_conditions(...)`, `sunrise_sunset(snapshot, day)` (drives `hours_type: sunrise_sunset`, e.g. the National Garden).
- **Real data check (live, 2026-09-21):** for 22 Sep the dry window in 09:00–19:00 is 09:00–15:00, with rain from 15:00 and a thunderstorm flag at 18:00. This is the demo scenario: outdoor sites (Ancient Agora, Philopappos) go before ~15:00, indoor sites (Acropolis Museum, NAM — note NAM opens only 13:00–20:00 on Tuesdays) after. The itinerary engine (phase 5) will run it end to end.
- **Known limitations:** one forecast point for the whole city (Athens centre) although the Riviera beach and the hills can differ; hourly resolution; forecast, not observation; no caching (a production design would cache per city for ~15–30 min and share across users); Open-Meteo free tier terms (non-commercial) matter for production. Tests use a recorded fixture (`tests/fixtures/open_meteo_2026-09-21.json`) because live forecasts change daily.

## D17. Travel times: HeiGIT matrix + disk cache + haversine fallback (`tourist/travel.py`) — phase 5a

- **Decision (author):** one HeiGIT foot-walking matrix call for all attractions, cached in JSON; on error/rate limit/missing key fall back to haversine × 1.3 circuity ÷ 4.5 km/h and label the result an estimate.
- **Implementation:** cache keyed by a fingerprint of (id, lat, lon) for all attractions: it is refetched only when an attraction is added or moves, so the 500/day quota is irrelevant in practice. Estimates are never written to the cache. Pairs the API returns as null are estimated individually (`estimated_pairs`). `TravelTimes.source` is `heigit | heigit-cache | estimate`, so the planner and the answer can say when times are estimates. Coordinates go to the API as [lon, lat]. The API terms require the attribution "openrouteservice.org | OpenStreetMap contributors": stored in the cache file, must appear in the README and UI. The real cache (17×17) is committed so the prototype runs offline without a key; a test fails if records change without refreshing it.
- **Calibration of the fallback against the real matrix (272 pairs):** median real/estimate = 0.90 (the fallback is slightly pessimistic overall); deciles 0.81–1.16; but 7% of pairs are underestimated by more than 20%, worst around the Acropolis hill: Ancient Agora → Acropolis real 16 min vs 7 estimated (×2.37), Roman Agora → Acropolis ×1.76. A straight line does not see steep ground or lack of a direct path. So the fallback is defensible on average and unsafe on hilly short hops. Mitigation to apply in the planner: add a safety margin when any leg is an estimate, and tell the user.
- **Also observed:** the real matrix is symmetric (max |A→B − B→A| = 0 min), Plaka → Akti Vouliagmeni is 252 min on foot (impossible in a half-day walking plan; transit is out of scope, see D13), Acropolis → National Garden 21 min, NAM → Acropolis 34 min.
- **What we gave up:** walking only; no transit, no taxi, no elevation-aware fallback, no time-of-day traffic (irrelevant for walking). Production: routing/transit API behind the tool layer, cached per city.

## D18. Itinerary planner (`tourist/planner.py`) — phase 5b

- **Author decisions:** the LLM proposes an ordered list of attraction ids and code computes every time; exact search over orderings (N ≤ 8); multi-pass deterministic repair (compress → reorder → drop); travel per D17. Confirmed semantics: keep the 1.3 circuity factor and *inform the user* when a leg is an estimate (no extra safety margin); must-have stops are never dropped silently; pace = fast→`min`, normal→`typical`, relaxed→`max`; opening rules: arriving early and waiting is allowed, entry must be ≤ closing − `last_entry_minutes`, the visit must end by closing, fixed closures and Orthodox Easter apply, `sunrise_sunset` sites use the weather snapshot, `unknown` hours are allowed but flagged; walking in rain is reported, not forbidden. Defaults used because unanswered: among feasible plans, least travel + waiting, then closest to the proposed order; the plan starts at the first stop.
- **Algorithm:** depth-first search over orderings with branch-and-bound pruning (exact, not heuristic). Repair loop: (1) drop, with a specific reason, stops that can never fit even alone at minimum duration (closed that day, outside the window, outdoors with rain all window, too late); a must-have in that situation makes the plan fail loudly; (2) search at the requested pace; (3) search with every visit at its minimum; (4) drop the lowest-priority non-must-have stop and repeat. "Reorder" is not a separate stage: every search already tries all orderings.
- **Rules beyond the author's list (mine, please challenge):** waiting for opening is capped at 60 min (otherwise a 4-hour wait counts as "feasible"); only `outdoor` stops are blocked by rain (`mixed` is not); `heat_sensitive` stops are blocked in hours flagged `heat`; weather that cannot be checked (no forecast, or hours not covered) never counts as dry: the plan is still produced but says weather was not checked.
- **Weather scenario, verified on real data (Tue 22 Sep, dry until 15:00, NAM opens 13:00 on Tuesdays):** request [NAM, Ancient Agora, Philopappos] 09:00–19:00 → Ancient Agora 09:00–10:30, walk 20 min, Philopappos 10:50–12:20, walk 38 min, wait 2 min, NAM 13:00–15:00. A request for only outdoor+indoor stops in a rainy window drops the outdoor stop with the reason "rain is forecast whenever it could fit in your window". Performance: 1–4 ms typical, ~0.85 s worst case at 8 stops when every ordering is feasible.
- **Known limitation (documented as a strict xfail test):** dropping the lowest-priority stop one at a time can drop more stops than necessary. Window 09:00–12:00 with [Acropolis, Ancient Agora, Olympieion, Hadrian's Library, Roman Agora]: the greedy loop drops Roman Agora, Hadrian's Library and Olympieion and keeps 2 stops, but Olympieion is the only real culprit (far away); dropping just it keeps 4 (verified: Acropolis + Agora + Hadrian's/Roman fit compressed). Fix candidate: choose the smallest set of drops (all subsets are cheap at N ≤ 8), ties broken by priority.
- **Tests (invariants):** a seeded random-request test re-checks every returned plan independently (inside window, arrival ≥ previous end + matrix travel time, within opening hours and last-entry, outdoor stops in dry hours, every requested id either placed or dropped, none duplicated).
- **Not done:** `scheduled_events` (e.g. aligning to the Sunday 11:00 guard ceremony), lunch/breaks, a start location, walking pace changes for children/mobility, opening exceptions beyond fixed dates, live "is it open now" feeds.
