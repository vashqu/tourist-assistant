# AI Tourist Assistant (Athens)

A prototype conversational assistant for visitors to Athens: retrieval over a curated, verified knowledge base, live weather
(Open-Meteo), real walking times (openrouteservice), and itineraries that are checked for feasibility by deterministic code.
The full write-up (architecture, design note, evaluation, leadership plan) is still to come; see `DECISIONS.md` for the decision log.

## Quick start

Requires [uv](https://docs.astral.sh/uv/). Python 3.12 is pinned in `.python-version`.

```bash
uv sync
cp .env.example .env        # then put your Groq key in GROQ_API_KEY (HEIGIT_API_KEY is optional: the walking-time matrix is committed)
uv run python main.py       # first start downloads the embedding model (~470 MB)
```

Useful flags: `--debug` (show what the pipeline did each turn), `--log turns.jsonl` (record every turn), `--now 2026-09-22T10:00` (fix the clock).
Commands inside the chat: `/state`, `/reset`, `/debug`, `/help`, `/quit`.

Run the tests (no network needed): `uv run pytest`

## Attribution
Walking times: openrouteservice.org | OpenStreetMap contributors. Weather: Open-Meteo.
