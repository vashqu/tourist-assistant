"""Load and validate the attraction records. Structured fields are read from here by id (a plain
dict lookup); the vector store is only used to decide *which* ids are relevant to a query."""
from pathlib import Path

import yaml

from tourist.models import Attraction

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "attractions"


def load_attractions(directory: Path = DATA_DIR) -> dict[str, Attraction]:
    records: dict[str, Attraction] = {}
    for path in sorted(directory.glob("*.yaml")):
        attraction = Attraction.model_validate(yaml.safe_load(path.read_text()))
        if attraction.id in records:
            raise ValueError(f"duplicate id {attraction.id!r} ({path.name})")
        if attraction.id != path.stem:
            raise ValueError(f"{path.name}: id {attraction.id!r} must match the file name")
        records[attraction.id] = attraction
    return records
