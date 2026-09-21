import pytest

from tourist.kb import load_attractions
from tourist.places import alias_conflicts, normalize, resolve_place


@pytest.fixture(scope="module")
def kb():
    return load_attractions()


@pytest.mark.parametrize("text, expected", [
    ("the Acropolis", "acropolis"), ("Acropolis", "acropolis"), ("Acropolis of Athens", "acropolis"),
    ("Acropolis Museum", "acropolis_museum"), ("Olympieion", "olympieion"), ("the Temple of Zeus", "olympieion"),
    ("Kallimarmaro", "panathenaic_stadium"), ("Old Parliament", "national_historical_museum"),
    ("HADRIAN'S LIBRARY", "hadrians_library"), ("varvakios", "central_market"), ("Lykavittos", "lycabettus_hill"),
    ("archaeological museum", "national_archaeological_museum"),  # a unique word-subset of a name also resolves
])
def test_names_aliases_and_case_resolve(kb, text, expected):
    r = resolve_place(text, kb)
    assert r.status == "resolved" and r.ids == [expected]


def test_exact_alias_beats_word_matching(kb):
    """'the Acropolis' also appears inside 'Acropolis Museum', but it means the site."""
    assert resolve_place("the Acropolis", kb).ids == ["acropolis"]


@pytest.mark.parametrize("text, candidates", [
    ("agora", {"ancient_agora", "roman_agora", "central_market"}),
    ("the museum", {"acropolis_museum", "national_archaeological_museum", "national_historical_museum"}),
])
def test_ambiguous_words_are_reported_not_guessed(kb, text, candidates):
    r = resolve_place(text, kb)
    assert r.status == "ambiguous" and set(r.ids) == candidates


def test_the_current_plan_breaks_a_tie_but_only_when_it_is_unique(kb):
    assert resolve_place("the museum", kb, prefer=["ancient_agora", "acropolis_museum"]).ids == ["acropolis_museum"]
    two = resolve_place("the museum", kb, prefer=["acropolis_museum", "national_historical_museum"])
    assert two.status == "ambiguous" and set(two.ids) == {"acropolis_museum", "national_historical_museum"}
    assert resolve_place("the museum", kb, prefer=["ancient_agora"]).status == "ambiguous"


@pytest.mark.parametrize("text", ["Colosseum", "the Eiffel Tower", "", "   ", "the of", "Ακρόπολη"])
def test_unknown_and_empty_are_unknown(kb, text):
    assert resolve_place(text, kb).status == "unknown"  # including Greek script: not supported, so we ask


def test_normalize_is_accent_and_punctuation_insensitive():
    assert normalize("Café") == "cafe" and normalize("  The   Roman-Agora!! ") == "roman agora"


@pytest.mark.parametrize("apostrophe", ["'", "\u2019", ""])  # straight, curly (phone keyboards), none
def test_apostrophe_style_does_not_change_the_match(kb, apostrophe):
    assert resolve_place(f"Hadrian{apostrophe}s Library", kb).ids == ["hadrians_library"]


def test_no_alias_belongs_to_two_places(kb):
    assert alias_conflicts(kb) == {}


def test_alias_clash_is_detected_and_rejected(kb):
    clash = dict(kb)
    clash["plaka"] = clash["plaka"].model_copy(update={"aliases": ["Olympieion"]})
    assert alias_conflicts(clash) == {"olympieion": ["olympieion", "plaka"]}


# ---- typo tolerance ----

@pytest.mark.parametrize("text, expected", [("akti vouliagmenis", "akti_vouliagmeni"), ("Akropolis", "acropolis"), ("philopapou", "philopappos_hill"),
                                            ("hadrians libary", "hadrians_library"), ("olympeion", "olympieion"), ("Panathenaik Stadium", "panathenaic_stadium"),
                                            ("acropolis musuem", "acropolis_museum")])
def test_small_typos_still_resolve(kb, text, expected):
    r = resolve_place(text, kb)
    assert r.status == "resolved" and r.ids == [expected]


@pytest.mark.parametrize("text", ["Colosseum", "Eiffel Tower", "Parthenon Nashville", "xyz"])
def test_typo_tolerance_does_not_invent_matches(kb, text):
    assert resolve_place(text, kb).status == "unknown"


def test_a_corrected_word_gets_the_same_exact_match_rule(kb):
    """'Akropolis' must mean the site (like 'the Acropolis'), not be ambiguous with the museum."""
    assert resolve_place("Akropolis", kb).ids == ["acropolis"] and resolve_place("the Acropolis", kb).ids == ["acropolis"]


def test_ambiguity_is_still_reported_after_a_correction(kb):
    assert resolve_place("agoral", kb).status in ("ambiguous", "unknown")  # never a silent pick among several places


def test_two_letter_differences_are_deliberately_not_corrected(kb):
    """'Stadion' is two edits from 'stadium': a foreign spelling, not a typo. Loosening this invites wrong matches, so we ask."""
    assert resolve_place("Panathenaic Stadion", kb).status == "unknown"


# ---- descriptive words: found by the evaluation (S-01) ----

@pytest.mark.parametrize("text, expected", [("Lycabettus trail", "lycabettus_hill"), ("the Acropolis area", "acropolis"), ("the Olympieion site", "olympieion"),
                                            ("Philopappos hiking route", "philopappos_hill")])
def test_descriptive_words_do_not_stop_a_place_from_resolving(kb, text, expected):
    """The real model wrote 'Lycabettus trail' for the storm-hike question and the assistant answered 'I do not have it in my data'."""
    r = resolve_place(text, kb)
    assert r.status == "resolved" and r.ids == [expected]


@pytest.mark.parametrize("text", ["hiking trail", "the route", "Parthenon Nashville", "Mount Zeta trail"])
def test_stripping_descriptors_never_invents_a_place(kb, text):
    assert resolve_place(text, kb).status == "unknown"  # nothing left to identify a place, or the rest is not one of ours
