"""Typed schema for attraction records (data/attractions/*.yaml).

Pydantic validates every record when it is loaded, so bad data fails at startup with a clear
message instead of producing a wrong itinerary later. See DECISIONS.md D5 for the field rationale.
"""
import re
from datetime import date, timedelta
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Weekday = Literal["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
# Shared vocabularies: the extraction schema (tourist/extraction.py) reuses these so the LLM's output space and the
# knowledge base can never drift apart.
PlaceType = Literal["monument", "museum", "park", "viewpoint", "neighbourhood", "food", "beach", "other"]
PriceTier = Literal["free", "low", "medium", "high"]
Setting = Literal["indoor", "outdoor", "mixed"]
Condition = Literal["heat", "rain", "storm", "cold", "wind"]


def tier_for_admission(eur: float) -> str:
    """The price-tier cutoffs (DECISIONS.md D5): free = 0, low <= 10, medium 11-25, high > 25 (adult full admission, EUR)."""
    return "free" if eur == 0 else "low" if eur <= 10 else "medium" if eur <= 25 else "high"
WEEKDAYS = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
_HHMM = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")
_MMDD = re.compile(r"^(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])$")


def _mmdd(value: str) -> tuple[int, int]:
    if not _MMDD.match(value):
        raise ValueError(f"expected MM-DD, got {value!r}")
    return int(value[:2]), int(value[3:])


class HoursPeriod(BaseModel):
    """One season: a date range (MM-DD, may wrap the year end) plus opening intervals per weekday."""
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    from_: str = Field(alias="from")
    to: str
    hours: dict[Weekday, list[tuple[str, str]]]  # [] = closed that weekday

    @field_validator("from_", "to")
    @classmethod
    def _valid_mmdd(cls, v: str) -> str:
        _mmdd(v)
        return v

    @field_validator("hours", mode="before")
    @classmethod
    def _expand_daily(cls, hours):
        """Shorthand: {"daily": [[open, close]]} means the same intervals on all seven weekdays."""
        if isinstance(hours, dict) and set(hours) == {"daily"}:
            return {day: hours["daily"] for day in WEEKDAYS}
        return hours

    @field_validator("hours")
    @classmethod
    def _valid_hours(cls, hours: dict) -> dict:
        missing = set(WEEKDAYS) - set(hours)
        if missing:
            raise ValueError(f"missing weekdays: {sorted(missing)}")
        for day, intervals in hours.items():
            for start, end in intervals:
                if not (_HHMM.match(start) and _HHMM.match(end)) or start >= end:
                    raise ValueError(f"{day}: bad interval {start}-{end}")
        return hours

    def contains(self, d: date) -> bool:
        start, end, cur = _mmdd(self.from_), _mmdd(self.to), (d.month, d.day)
        return start <= cur <= end if start <= end else cur >= start or cur <= end  # wraps year end


class VisitMinutes(BaseModel):
    model_config = ConfigDict(extra="forbid")
    min: int = Field(gt=0)
    typical: int = Field(gt=0)
    max: int = Field(gt=0)

    @model_validator(mode="after")
    def _ordered(self):
        if not self.min <= self.typical <= self.max:
            raise ValueError("visit_minutes must satisfy min <= typical <= max")
        return self


class ScheduledEvent(BaseModel):
    """A happening at fixed times (e.g. a ceremony), separate from opening hours."""
    model_config = ConfigDict(extra="forbid")

    days: list[Weekday]
    start: str  # HH:MM
    repeat_every_minutes: int | None = Field(default=None, gt=0)  # e.g. 60 = every hour from `start`
    duration_minutes: int | None = Field(default=None, gt=0)  # None = not stated by the source
    note: str

    @field_validator("start")
    @classmethod
    def _valid_start(cls, v: str) -> str:
        if not _HHMM.match(v):
            raise ValueError(f"expected HH:MM, got {v!r}")
        return v


class Attraction(BaseModel):
    model_config = ConfigDict(extra="forbid")  # a typo in a YAML key is an error, not silently ignored

    id: str
    name: str
    aliases: list[str] = []  # other names visitors use; resolved by tourist.places
    importance: Literal[1, 2, 3]  # editorial ranking used by the proposer when there are no interests
    type: PlaceType
    area: str
    lat: float
    lon: float
    setting: Setting
    hours_type: Literal["fixed", "sunrise_sunset", "always_open", "unknown"]  # unknown = source states no hours
    hours_periods: list[HoursPeriod]
    last_entry_minutes: int = Field(ge=0)
    closed_dates: list[str]  # fixed MM-DD closures
    closed_movable: list[Literal["orthodox_easter_sunday"]]  # computed in code
    hours_note: str
    visit_minutes: VisitMinutes
    child_friendly: bool
    heat_sensitive: bool
    # No default on purpose: "unknown" must be stated explicitly and never silently become "partial" or "full".
    accessibility: Literal["full", "partial", "none", "unknown"]
    accessibility_note: str
    price_tier: PriceTier
    cost_note: str
    # Structured price (DECISIONS.md D25). A number exists only where a source states it; otherwise null + price_verified false.
    admission_eur: float | None = Field(ge=0)  # adult full/general admission; 0.0 only for explicitly free sites
    admission_concession_eur: float | None = Field(ge=0)
    price_verified: bool
    requires_booking: bool
    booking_url: str | None
    tags: list[str]
    summary: str = Field(max_length=300)  # the only text that is embedded (model truncates at 128 tokens)
    description: str  # full prose injected into the LLM context
    scheduled_events: list[ScheduledEvent] = []
    source_id: str
    source_url: str | None
    verified: bool
    last_verified: date | None

    @field_validator("closed_dates")
    @classmethod
    def _valid_closed(cls, v: list[str]) -> list[str]:
        for item in v:
            _mmdd(item)
        return v

    @model_validator(mode="after")
    def _cross_field_rules(self):
        # Sanity check: catches swapped lat/lon (Athens is ~37.98 N, 23.73 E).
        if not (37.5 < self.lat < 38.5 and 23.0 < self.lon < 24.5):
            raise ValueError(f"{self.id}: coordinates outside the Athens area (lat/lon swapped?)")
        # Rule from D5: an unverified record may not carry a booking link.
        if self.booking_url and not self.verified:
            raise ValueError(f"{self.id}: booking_url requires verified: true")
        if self.verified and not (self.source_url and self.last_verified):
            raise ValueError(f"{self.id}: verified records need source_url and last_verified")
        if self.admission_eur is not None and self.price_tier != tier_for_admission(self.admission_eur):
            raise ValueError(f"{self.id}: price_tier {self.price_tier!r} contradicts admission_eur {self.admission_eur} "
                             f"(expected {tier_for_admission(self.admission_eur)!r})")
        if self.price_verified != (self.admission_eur is not None):
            raise ValueError(f"{self.id}: price_verified must be true exactly when admission_eur is stated")
        if self.admission_concession_eur is not None and (self.admission_eur is None or self.admission_concession_eur > self.admission_eur):
            raise ValueError(f"{self.id}: admission_concession_eur needs admission_eur and cannot exceed it")
        if self.hours_type == "fixed":
            self._check_periods_cover_year()
        elif self.hours_periods:
            raise ValueError(f"{self.id}: hours_periods must be empty unless hours_type is 'fixed'")
        return self

    def _check_periods_cover_year(self) -> None:
        """Every day of the year (leap year, so 29 Feb counts) must fall in exactly one period."""
        day = date(2024, 1, 1)
        while day.year == 2024:
            n = sum(p.contains(day) for p in self.hours_periods)
            if n != 1:
                raise ValueError(f"{self.id}: {day:%m-%d} is covered by {n} hours_periods (need exactly 1)")
            day += timedelta(days=1)


class PracticalNote(BaseModel):
    """Visitor information that is not an attraction (e.g. heat safety). One document per note."""
    model_config = ConfigDict(extra="forbid")

    id: str
    title: str
    category: Literal["safety", "practical"]
    triggers: list[Condition] = Field(min_length=1)  # conditions that attach this note
    tags: list[str]
    summary: str = Field(max_length=300)
    description: str  # injected into the LLM context
    source_id: str
    source_urls: list[str]  # notes often combine several sources
    verified: bool
    last_verified: date | None

    @model_validator(mode="after")
    def _verified_needs_sources(self):
        if self.verified and not (self.source_urls and self.last_verified):
            raise ValueError(f"{self.id}: verified notes need source_urls and last_verified")
        return self
