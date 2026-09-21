"""Resolve the words a user used for a place ("the Acropolis", "Olympieion", "the museum") to knowledge-base ids.

Deterministic on purpose: an LLM must never pick an id. If the words match nothing or several places we say so
and ask, we never guess. See DECISIONS.md D20.
"""
import difflib
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Literal

from tourist.models import Attraction

_STOPWORDS = {"the", "of", "in", "at", "a", "an", "to", "and"}
# words that describe how a place is used or what it is, not which place it is ("the Lycabettus trail", "the Acropolis area")
_DESCRIPTORS = {"trail", "path", "route", "walk", "hike", "hiking", "area", "site", "sight", "spot", "place", "district", "surroundings", "vicinity"}


def normalize(text: str) -> str:
    """Lower-case, accent-free, punctuation-free, without a leading article."""
    folded = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    folded = folded.replace("'", "")  # straight and curly apostrophes (the latter is dropped by the fold) must agree
    return re.sub(r"^(the|a|an) ", "", re.sub(r"[^a-z0-9]+", " ", folded).strip())


def _tokens(text: str) -> set[str]:
    return {w for w in normalize(text).split() if w not in _STOPWORDS}


def _names(a: Attraction) -> list[str]:
    return [a.name, a.id.replace("_", " "), *a.aliases]


def _within_one_edit(a: str, b: str) -> bool:
    """True if b is a with one letter changed, added, removed, or two neighbouring letters swapped."""
    if a == b:
        return True
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        diffs = [i for i in range(len(a)) if a[i] != b[i]]
        return len(diffs) == 1 or (len(diffs) == 2 and diffs[1] == diffs[0] + 1 and a[diffs[0]] == b[diffs[1]] and a[diffs[1]] == b[diffs[0]])
    short, long = sorted((a, b), key=len)
    return any(long[:i] + long[i + 1:] == short for i in range(len(long)))


def _correct(word: str, vocabulary: set[str]) -> str:
    """A word from the place names very close to `word` (similar, or one edit away for words of 5+ letters), else the word itself."""
    if word in vocabulary:
        return word
    close = difflib.get_close_matches(word, vocabulary, n=1, cutoff=0.85)
    if not close and len(word) >= 5:
        close = sorted((v for v in vocabulary if _within_one_edit(word, v)), key=lambda v: -difflib.SequenceMatcher(None, word, v).ratio())[:1]
    return close[0] if close else word


@dataclass
class Resolution:
    status: Literal["resolved", "ambiguous", "unknown"]
    ids: list[str] = field(default_factory=list)  # resolved: exactly one id; ambiguous: the candidates


def alias_conflicts(kb: dict[str, Attraction]) -> dict[str, list[str]]:
    """Normalised names/aliases that point at more than one place (a data error the loader rejects)."""
    owners: dict[str, set[str]] = {}
    for a in kb.values():
        for name in _names(a):
            owners.setdefault(normalize(name), set()).add(a.id)
    return {name: sorted(ids) for name, ids in owners.items() if len(ids) > 1}


def resolve_place(text: str, kb: dict[str, Attraction], prefer: list[str] | tuple[str, ...] = ()) -> Resolution:
    """1. an exact name/alias wins ("the Acropolis" is the site, not the museum);
    2. otherwise every query word must appear in one place's name or alias;
    3. if that is ambiguous but exactly one candidate is in `prefer` (the current plan), the plan wins."""
    query, query_tokens = normalize(text), _tokens(text)
    if not query_tokens:
        return Resolution("unknown")
    exact = [a.id for a in kb.values() if query in {normalize(n) for n in _names(a)}]
    if len(exact) == 1:
        return Resolution("resolved", exact)
    candidates = exact or [a.id for a in kb.values() if any(query_tokens <= _tokens(n) for n in _names(a))]
    if not candidates:  # typo tolerance: each unknown word may be corrected to a very close word from the place names
        vocabulary = {t for a in kb.values() for n in _names(a) for t in _tokens(n)}
        ordered = [w for w in normalize(text).split() if w not in _STOPWORDS]
        fixed_words = [_correct(w, vocabulary) for w in ordered]
        if fixed_words != ordered:
            exact_fixed = [a.id for a in kb.values() if any([w for w in normalize(n).split() if w not in _STOPWORDS] == fixed_words for n in _names(a))]
            if len(exact_fixed) == 1:  # the corrected words are exactly one place's name: same rule as an exact match
                return Resolution("resolved", exact_fixed)
            fixed = set(fixed_words)
            candidates = [a.id for a in kb.values() if any(fixed <= _tokens(n) for n in _names(a))]
    if not candidates:
        stripped = [w for w in normalize(text).split() if w not in _STOPWORDS and w not in _DESCRIPTORS]
        if stripped and len(stripped) < len([w for w in normalize(text).split() if w not in _STOPWORDS]):
            return resolve_place(" ".join(stripped), kb, prefer)  # no descriptors left, so this cannot recurse again
        return Resolution("unknown")
    if len(candidates) == 1:
        return Resolution("resolved", candidates)
    in_plan = [c for c in candidates if c in prefer]
    if len(in_plan) == 1:
        return Resolution("resolved", in_plan)
    return Resolution("ambiguous", in_plan or candidates)
