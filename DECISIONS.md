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

## D2. LLM provider: Groq, two-tier model split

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
