"""Resolve the words a user used for a place ("the Acropolis", "Olympieion", "the museum") to knowledge-base ids.

Deterministic on purpose: an LLM must never pick an id. If the words match nothing or several places we say so
and ask, we never guess. See DECISIONS.md D20.
"""
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Literal

from tourist.models import Attraction

_STOPWORDS = {"the", "of", "in", "at", "a", "an", "to", "and"}


def normalize(text: str) -> str:
    """Lower-case, accent-free, punctuation-free, without a leading article."""
    folded = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    folded = folded.replace("'", "")  # straight and curly apostrophes (the latter is dropped by the fold) must agree
    return re.sub(r"^(the|a|an) ", "", re.sub(r"[^a-z0-9]+", " ", folded).strip())


def _tokens(text: str) -> set[str]:
    return {w for w in normalize(text).split() if w not in _STOPWORDS}


def _names(a: Attraction) -> list[str]:
    return [a.name, a.id.replace("_", " "), *a.aliases]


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
    if not candidates:
        return Resolution("unknown")
    if len(candidates) == 1:
        return Resolution("resolved", candidates)
    in_plan = [c for c in candidates if c in prefer]
    if len(in_plan) == 1:
        return Resolution("resolved", in_plan)
    return Resolution("ambiguous", in_plan or candidates)
