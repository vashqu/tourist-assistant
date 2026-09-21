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


def test_metadata_filter_fixes_free_viewpoint_query(index):
    where = {"$and": [{"price_tier": "free"}, {"type": "viewpoint"}]}
    ids = {r["id"] for r in retrieval.retrieve("free viewpoint of the Acropolis", k=5, where=where)}
    assert ids == {"philopappos_hill", "lycabettus_hill"}  # not the paid Acropolis or its museum


def test_setting_filter_returns_only_indoor(index):
    kb = load_attractions()
    ids = [r["id"] for r in retrieval.retrieve("what to do on a rainy day", k=5, where={"setting": "indoor"})]
    assert ids and all(kb[i].setting == "indoor" for i in ids)


def test_filter_matching_nothing_returns_empty_list(index):
    assert retrieval.retrieve("anything", k=3, where={"$and": [{"type": "beach"}, {"price_tier": "high"}]}) == []


def test_notes_are_not_in_the_vector_index(index):
    ids = {r["id"] for r in retrieval.retrieve("very hot day heatstroke", k=20)}
    assert "heat_safety" not in ids


def test_notes_are_attached_by_condition_not_similarity():
    notes = load_notes()
    assert [n.id for n in notes_for({"heat"}, notes)] == ["heat_safety"]
    assert notes_for({"rain"}, notes) == []
