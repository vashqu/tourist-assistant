"""Load and validate the attraction records. Structured fields are read from here by id (a plain
dict lookup); the vector store is only used to decide *which* ids are relevant to a query."""
from pathlib import Path

import yaml

from tourist.models import Attraction, PracticalNote
from tourist.places import alias_conflicts

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "attractions"
NOTES_DIR = DATA_DIR.parent / "notes"


def load_attractions(directory: Path = DATA_DIR) -> dict[str, Attraction]:
    records: dict[str, Attraction] = {}
    for path in sorted(directory.glob("*.yaml")):
        attraction = Attraction.model_validate(yaml.safe_load(path.read_text()))
        if attraction.id in records:
            raise ValueError(f"duplicate id {attraction.id!r} ({path.name})")
        if attraction.id != path.stem:
            raise ValueError(f"{path.name}: id {attraction.id!r} must match the file name")
        records[attraction.id] = attraction
    if conflicts := alias_conflicts(records):
        raise ValueError(f"names or aliases claimed by more than one place: {conflicts}")
    return records


def load_notes(directory: Path = NOTES_DIR) -> dict[str, PracticalNote]:
    notes: dict[str, PracticalNote] = {}
    for path in sorted(directory.glob("*.yaml")):
        note = PracticalNote.model_validate(yaml.safe_load(path.read_text()))
        if note.id in notes or note.id != path.stem:
            raise ValueError(f"{path.name}: id {note.id!r} must be unique and match the file name")
        notes[note.id] = note
    return notes


def notes_for(conditions: set[str], notes: dict[str, PracticalNote]) -> list[PracticalNote]:
    """Deterministic lookup, no vector search: notes whose triggers match the live or asked-about
    conditions (e.g. {"heat"} when the forecast is extreme, or when the user asks about heat)."""
    return [n for n in notes.values() if conditions & set(n.triggers)]
