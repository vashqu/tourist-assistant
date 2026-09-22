import pytest

from tourist import retrieval
from tourist.kb import load_attractions, load_notes, notes_for


@pytest.fixture(scope="module")
def index(tmp_path_factory):
    """Build a throwaway index so tests never touch data/chroma."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(retrieval, "CHROMA_DIR", tmp_path_factory.mktemp("chroma"))
        retrieval.build_index(load_attractions())
        yield


def test_notes_are_not_in_the_vector_index(index):
    ids = {r["id"] for r in retrieval.retrieve("very hot day heatstroke", k=20)}
    assert "heat_safety" not in ids


def test_notes_are_attached_by_condition_not_similarity():
    notes = load_notes()
    assert [n.id for n in notes_for({"heat"}, notes)] == ["heat_safety"]
    assert notes_for({"rain"}, notes) == []
