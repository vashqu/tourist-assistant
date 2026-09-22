# Architecture

This is how one conversation turn flows through the system. The same picture is available as an image, [`architecture.svg`](architecture.svg); the Mermaid source below renders on GitHub and is the one to edit.

![Architecture](architecture.svg)

```mermaid
flowchart TB
    user(["User<br/>CLI"]):::ui

    subgraph TURN["handle_turn(): one conversation turn"]
        direction TB
        ext["1. Extract intent and constraints<br/>gpt-oss-20b returns a JSON delta"]:::llm
        val["2. Validate + backstops<br/>Pydantic, closed-pattern fixes"]:::code
        state["3. Session state<br/>deltas merged by code<br/>place and time resolution"]:::code
        ask{{"ambiguous or<br/>unknown place?"}}:::code
        disp["4. Dispatch by intent<br/>code-derived required sources"]:::code
        ctx["5. TurnContext<br/>one source for screen + writer bundle"]:::code
    end

    subgraph CAP["capabilities (deterministic)"]
        direction TB
        rag["RAG: filter, rank,<br/>look up record by ID"]:::code
        wx["Weather flags<br/>rain / heat / storm"]:::code
        route["Walking times<br/>cached matrix, flagged fallback"]:::code
        plan["Proposer, then Planner<br/>exact search, fewest drops"]:::code
        ledger["Ledgers, notes, status<br/>cost, why, safety notes"]:::code
    end

    subgraph REPLY["reply path"]
        direction TB
        render["6. Render (code)<br/>timetable, hours, prices,<br/>forecast, notes, sources"]:::code
        writer["7. Commentary, 2-5 sentences<br/>gpt-oss-120b"]:::llm
        check["8. Check commentary<br/>citations + numbers on screen"]:::code
        canned["Canned or question-only reply<br/>no writer call"]:::code
        reply(["Reply<br/>restatement, blocks, commentary, sources"]):::ui
    end

    groq(["Groq API"]):::ext
    meteo(["Open-Meteo"]):::ext
    ors(["OpenRouteService"]):::ext
    chroma[("Chroma vector index")]:::data
    yaml[("Content repository<br/>YAML, verified")]:::data
    sess[("Session store<br/>in memory")]:::data

    user --> ext --> val --> state --> ask
    ask -- "yes: ask the question only" --> canned
    ask -- "no" --> disp
    state <-.-> sess
    ext -.-> groq
    writer -.-> groq

    disp --> rag & wx & route & plan & ledger
    rag <--> chroma
    rag --> yaml
    plan --> yaml
    wx --> meteo
    route --> ors
    route --> plan
    wx --> plan

    rag --> ctx
    plan --> ctx
    ledger --> ctx
    ctx -- "rendered as is" --> render
    ctx -- "SHOWN_TO_USER + FACTS" --> writer
    writer --> check
    render --> reply
    check --> reply
    canned --> reply

    classDef llm fill:#fde7d3,stroke:#d9711c,stroke-width:2px,color:#111
    classDef code fill:#dce9fb,stroke:#2f6fbd,stroke-width:2px,color:#111
    classDef data fill:#dff3e3,stroke:#3a8f4f,stroke-width:2px,color:#111
    classDef ext fill:#ece4f7,stroke:#7a55b8,stroke-width:2px,color:#111
    classDef ui fill:#f2f2f2,stroke:#666,stroke-width:2px,color:#111
```

**Orange** boxes are the only probabilistic components: two calls to a language model per turn at most (one to understand, one to comment), and most turns use fewer. Everything **blue** is ordinary code with tests. Evaluation (`evals/`) is not part of a turn: it replays the same pipeline offline and re-verifies every plan without using the planner.

## Who owns what

The assignment asks which part is decided by the LLM, which comes from retrieval, which must come from a live source, which must be validated by code, and which must never be guessed. This is the short version; the design note expands each row.

| Responsibility | Owner | Example |
|---|---|---|
| Understanding a message (intent, constraints, the user's own words) | **LLM** (gpt-oss-20b), then validated | "no museum" becomes `excluded_types: [museum]` |
| Writing a short explanation of a result | **LLM** (gpt-oss-120b), then checked | "these stops stay close to each other" |
| Facts about a place (history, description, price, hours) | **RAG / content repository** | who built the Olympieion; 20 EUR |
| Weather, sunrise and sunset | **Live API** (Open-Meteo) | rain from 15:00 tomorrow |
| Walking time between two places | **Live API** (OpenRouteService), cached | 34 min NAM to the Acropolis Museum |
| Whether a plan is feasible | **Code** (exact search, checked again independently) | open at that time, walk fits, outdoor stops dry |
| Dates, time windows, "the second attraction", which place a name means | **Code** | "tomorrow" becomes a calendar date |
| Which data sources a turn needs | **Code** (required by intent); model requests are telemetry only | a plan always checks the forecast |
| Every time, price and figure on screen | **Code** (rendered from records) | the timetable, the ticket ledger |
| Citation ids and numbers in the commentary | **Code** (validated) | an invented source id is removed |
| Anything unknown, ambiguous or unstated | **Never guessed**: asked, or said | unknown price: named as "not confirmed", never counted as zero |

## Component map (assignment section 08)

| Component the assignment lists | Where it is |
|---|---|
| User interface | `tourist/cli.py` (a terminal REPL) |
| Chat API | `handle_turn()` in `tourist/orchestrator.py` |
| Conversation manager | `tourist/state.py` (`SessionState`, delta merge, place and time resolution) |
| LLM / agent orchestration | `tourist/orchestrator.py`, `tourist/backstops.py` |
| Prompt management | `SYSTEM_PROMPT` in `tourist/extraction.py`; `WRITER_SYSTEM` in `tourist/writer.py` |
| Tourism RAG service | `tourist/retrieval.py`, `tourist/proposer.py` |
| Embedding service | local `sentence-transformers` model inside `tourist/retrieval.py` |
| Vector database | Chroma, persisted under `data/chroma/`, rebuilt from the YAML at start |
| Tourism content repository | `data/attractions/*.yaml`, `data/notes/*.yaml`, validated by `tourist/models.py` |
| Weather API | `tourist/weather.py` (Open-Meteo) |
| External-tool layer | `tourist/weather.py`, `tourist/travel.py` (clients with validation, caching and fallbacks) |
| User preference / session store | `SessionState`, in memory |
| Observability | `--log` JSONL, `/debug` view, `TurnResult.error` |
| Evaluation | `evals/`, `tests/` |

## One turn, step by step

Take "I do not want the museum." with a plan already on screen.

1. **Extract.** The 20b model receives a two-line context (the numbered list the user can refer to, the last place discussed) and returns a small JSON delta: `intents: [modify_itinerary]`, `excluded_types: {add: [museum]}`. It does not see the plan, resolve dates or pick places.
2. **Validate and backstop.** Pydantic rejects unknown fields. Code fills what the model most often misses (an explicit "10-year-old", "tonight", "i meant X") and reports each fill.
3. **Merge.** Code updates the session state: adds the exclusion, removes only the museum from the plan, and opens a slot. Anything it cannot resolve safely (an ambiguous or unknown place) becomes a question, and the turn stops there.
4. **Dispatch.** The intent requires the planner, routing and the forecast. Code dispatches that required set; the model's own list is retained only to measure missing and extra tool requests.
5. **Capabilities.** The proposer ranks candidates for the slot (hard filters first: exclusions, price, children, accessibility), and the planner verifies each one against opening hours, walking time and the forecast before accepting it.
6. **Render and comment.** The `TurnContext` is built once. Code renders the timetable, notes and sources from it and derives a bounded `SHOWN_TO_USER` + `FACTS` bundle for the writer, which adds two to five sentences.
7. **Check.** Citation ids are normalised and validated; a sentence containing a recognised numeric time or price that is not on screen is removed. Stateful replies start with a restatement of what was understood, so a misunderstanding is visible and correctable.
