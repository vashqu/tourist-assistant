import copy
from datetime import date
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from tourist.kb import DATA_DIR, load_attractions
from tourist.models import Attraction

MUSEUM = DATA_DIR / "acropolis_museum.yaml"


@pytest.fixture
def raw() -> dict:
    return yaml.safe_load(Path(MUSEUM).read_text())


def test_real_records_load():
    kb = load_attractions()
    assert {"acropolis", "acropolis_museum", "national_garden"} <= set(kb)


@pytest.mark.parametrize(
    "day, expected_close",
    [
        (date(2026, 9, 21), "19:00"),  # 16-30 Sept period
        (date(2026, 9, 15), "19:30"),  # last day of the previous period
        (date(2026, 12, 1), "17:00"),  # winter period wraps the year end
        (date(2026, 3, 31), "17:00"),
        (date(2026, 4, 1), "20:00"),
    ],
)
def test_acropolis_period_lookup(day, expected_close):
    acropolis = load_attractions()["acropolis"]
    period = next(p for p in acropolis.hours_periods if p.contains(day))
    assert period.hours["mon"][0][1] == expected_close


@pytest.mark.parametrize(
    "label, mutate, message",
    [
        ("swapped lat/lon", lambda r: r.update(lat=23.72845, lon=37.96846), "coordinates outside"),
        ("unverified with booking url", lambda r: r.update(verified=False), "booking_url requires verified"),
        ("verified without source", lambda r: r.update(source_url=None), "need source_url"),
        ("season gap", lambda r: r["hours_periods"][0].update(to="10-30"), "covered by 0"),
        ("season overlap", lambda r: r["hours_periods"][0].update(to="11-05"), "covered by 2"),
        ("closes before opens", lambda r: r["hours_periods"][0]["hours"].update(mon=[["17:00", "09:00"]]), "bad interval"),
        ("missing weekday", lambda r: r["hours_periods"][1]["hours"].pop("sun"), "missing weekdays"),
        ("typo in key", lambda r: r.update(mobilty_accessible=True), "Extra inputs"),
        ("visit minutes unordered", lambda r: r["visit_minutes"].update(min=200), "min <= typical <= max"),
        ("bad date format", lambda r: r.update(closed_dates=["25-12"]), "MM-DD"),
    ],
)
def test_invalid_records_are_rejected(raw, label, mutate, message):
    broken = copy.deepcopy(raw)
    mutate(broken)
    with pytest.raises(ValidationError, match=message):
        Attraction.model_validate(broken)


def test_accessibility_must_be_stated_and_unknown_is_a_value(raw):
    raw["accessibility"] = "unknown"
    assert Attraction.model_validate(raw).accessibility == "unknown"
    raw["accessibility"] = "yes"  # only full / partial / none / unknown
    with pytest.raises(ValidationError):
        Attraction.model_validate(raw)
    del raw["accessibility"]  # omitting the field must fail: no silent default
    with pytest.raises(ValidationError):
        Attraction.model_validate(raw)


def test_daily_shorthand_expands_to_all_weekdays(raw):
    raw["hours_periods"][0]["hours"] = {"daily": [["08:00", "20:00"]]}
    period = Attraction.model_validate(raw).hours_periods[0]
    assert set(period.hours) == {"mon", "tue", "wed", "thu", "fri", "sat", "sun"}
    assert period.hours["sun"] == [("08:00", "20:00")]


def test_unknown_hours_type_needs_no_periods(raw):
    raw["hours_type"], raw["hours_periods"] = "unknown", []
    assert Attraction.model_validate(raw).hours_type == "unknown"


def test_periods_are_rejected_unless_hours_type_is_fixed(raw):
    raw["hours_type"] = "always_open"  # museum record still carries hours_periods
    with pytest.raises(ValidationError, match="must be empty"):
        Attraction.model_validate(raw)


def test_scheduled_event_validation(raw):
    raw["scheduled_events"] = [{"days": ["sun"], "start": "11:00", "note": "ceremony"}]
    assert Attraction.model_validate(raw).scheduled_events[0].start == "11:00"
    raw["scheduled_events"] = [{"days": ["sun"], "start": "25:00", "note": "bad"}]
    with pytest.raises(ValidationError, match="HH:MM"):
        Attraction.model_validate(raw)


def test_verified_note_needs_sources():
    from tourist.kb import load_notes
    from tourist.models import PracticalNote
    note = next(iter(load_notes().values())).model_dump()
    note["source_urls"] = []
    with pytest.raises(ValidationError, match="need source_urls"):
        PracticalNote.model_validate(note)


@pytest.mark.parametrize("eur, tier", [(0, "free"), (0.5, "low"), (10, "low"), (10.01, "medium"), (25, "medium"), (25.01, "high"), (30, "high")])
def test_price_tier_cutoffs(eur, tier):
    from tourist.models import tier_for_admission
    assert tier_for_admission(eur) == tier


def test_admission_must_agree_with_the_tier(raw):
    raw["admission_eur"], raw["price_tier"] = 30.0, "medium"
    with pytest.raises(ValidationError, match="contradicts admission_eur"):
        Attraction.model_validate(raw)


def test_a_stated_price_must_be_verified_and_an_unverified_one_must_be_null(raw):
    raw["price_verified"] = False
    with pytest.raises(ValidationError, match="price_verified"):
        Attraction.model_validate(raw)
    raw.update(price_verified=True, admission_eur=None, admission_concession_eur=None)
    with pytest.raises(ValidationError, match="price_verified"):
        Attraction.model_validate(raw)
    raw.update(price_verified=False)  # unstated: null and unverified is the honest state
    assert Attraction.model_validate(raw).admission_eur is None


def test_concession_needs_a_price_and_cannot_exceed_it(raw):
    raw["admission_concession_eur"] = 25.0
    with pytest.raises(ValidationError, match="cannot exceed"):
        Attraction.model_validate(raw)
    raw.update(admission_eur=None, admission_concession_eur=5.0, price_verified=False)
    with pytest.raises(ValidationError):
        Attraction.model_validate(raw)


def test_every_structured_price_appears_in_its_own_cost_note():
    """Drift guard: the numbers in the structured fields must match the verified text they were taken from."""
    import re
    for a in load_attractions().values():
        figures = {float(n) for n in re.findall(r"(\d+(?:\.\d+)?)\s*EUR", a.cost_note)}
        if a.admission_eur:
            assert a.admission_eur in figures, a.id
        if a.admission_concession_eur:
            assert a.admission_concession_eur in figures, a.id
        if a.admission_eur is None:
            assert not a.price_verified, a.id
