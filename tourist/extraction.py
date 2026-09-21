"""Step 1 of every turn: the small LLM (gpt-oss-20b) turns the user's message into this structure.

Design rules (DECISIONS.md D19), all following from "the LLM understands, code decides":
  * The model extracts what THIS message says, as a DELTA. Not mentioned = null / empty / false. It never sees or
    rewrites the whole session state; deterministic code merges deltas into the state (add / remove / override).
  * The model never resolves dates, does time arithmetic, or picks attraction ids. It copies the user's words
    ("tomorrow", 5 hours, "the second attraction", "the museum"); code resolves them against the calendar, the
    current plan and the knowledge base.
  * Every value from a closed vocabulary (place types, price tiers, settings, conditions) is an enum shared with
    the knowledge base, so a filter built from it cannot silently match nothing.
  * `data_sources` is the model's REQUEST. Code computes the sources each intent REQUIRES and dispatches the union,
    so forgetting the weather can never turn "will it rain?" into an answer from memory (resolve_sources).
  * Unknown keys are rejected (extra="forbid") so a misspelled field fails loudly instead of losing a constraint.
"""
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from tourist.models import Condition, PlaceType, PriceTier, Weekday

Intent = Literal["discover", "ask_about_place", "plan_itinerary", "modify_itinerary", "check_feasibility",
                 "weather", "safety", "ask_plan_cost", "explain_reordering", "query_status", "chitchat", "unsupported"]
DataSource = Literal["knowledge_base", "weather", "routing", "planner", "safety_notes"]
_HHMM = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")
_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="before")
    @classmethod
    def _null_means_default(cls, data):
        """Small models write null for 'nothing here'. Where the field has a non-null default (an empty list or
        object), null just means "use the default"; required fields and genuinely optional ones are untouched."""
        if isinstance(data, dict):
            for name, field in cls.model_fields.items():
                if data.get(name, 0) is None and (field.default_factory is not None or field.default not in (None, ...)):
                    data = {k: v for k, v in data.items() if k != name}
        return data


class Delta(_Strict):
    """Free-text items the user adds or withdraws in this message."""
    add: list[str] = []
    remove: list[str] = []


class TypeDelta(_Strict):
    add: list[PlaceType] = []
    remove: list[PlaceType] = []


class AgeDelta(_Strict):
    add: list[int] = []
    remove: list[int] = []

    @field_validator("add", "remove")
    @classmethod
    def _plausible_ages(cls, ages: list[int]) -> list[int]:
        if any(not 0 <= a <= 17 for a in ages):
            raise ValueError("children's ages must be between 0 and 17")
        return ages


class DaySpec(_Strict):
    """Which day, in the user's words. Code turns this into a calendar date."""
    kind: Literal["today", "tomorrow", "weekday", "date"]
    weekday: Weekday | None = None  # only when kind == "weekday"
    date: str | None = None  # YYYY-MM-DD, only when the user gave a calendar date

    @model_validator(mode="after")
    def _consistent(self):
        if (self.kind == "weekday") != (self.weekday is not None):
            raise ValueError("weekday is required exactly when kind == 'weekday'")
        if (self.kind == "date") != (self.date is not None) or (self.date and not _ISO_DATE.match(self.date)):
            raise ValueError("date (YYYY-MM-DD) is required exactly when kind == 'date'")
        return self


class TimeWindow(_Strict):
    """When the user is free. Copy what was said; code computes any end time."""
    day: DaySpec | None = None
    start: str | None = Field(default=None, description="HH:MM 24h, only if the user gave a start time")
    end: str | None = Field(default=None, description="HH:MM 24h, only if the user gave an end time or deadline")
    duration_amount: float | None = Field(default=None, gt=0, description="the number as said, e.g. 5 for 'five hours'")
    duration_unit: Literal["minutes", "hours"] | None = None
    duration_label: Literal["half_day", "full_day"] | None = None
    part_of_day: Literal["morning", "afternoon", "evening"] | None = None

    @field_validator("start", "end")
    @classmethod
    def _valid_time(cls, v: str | None) -> str | None:
        if v is not None and not _HHMM.match(v):
            raise ValueError(f"expected HH:MM, got {v!r}")
        return v

    @model_validator(mode="after")
    def _consistent(self):
        if (self.duration_amount is None) != (self.duration_unit is None):
            raise ValueError("duration_amount and duration_unit go together")
        if self.start and self.end and self.end <= self.start:
            raise ValueError("end must be after start")
        return self


class Replacement(_Strict):
    """What the user wants INSTEAD of a stop; applies to that one edit, not to the whole session."""
    setting: Literal["indoor", "outdoor"] | None = None
    types: list[PlaceType] = []
    interests: list[str] = []


class PlaceMention(_Strict):
    role: Literal["include", "must_have", "exclude", "replace", "ask_about"]
    text: str | None = Field(default=None, description="the place as the user named it, e.g. 'the Acropolis'")
    ordinal: int | None = Field(default=None, ge=1, description="1-based position in the CURRENT plan, e.g. 'the second attraction' -> 2")
    replacement: Replacement | None = None  # only for role == "replace"

    @model_validator(mode="after")
    def _consistent(self):
        if self.text is None and self.ordinal is None:
            raise ValueError("a place mention needs text or ordinal")
        if self.replacement is not None and self.role != "replace":
            raise ValueError("replacement is only allowed for role 'replace'")
        return self


class Constraints(_Strict):
    time_window: TimeWindow | None = None
    interests: Delta = Field(default_factory=Delta, description="topics the user likes, e.g. 'history', 'local food'")
    wanted_types: TypeDelta = Field(default_factory=TypeDelta, description="kinds of place the user asks for, e.g. viewpoint, beach, museum")
    excluded_types: TypeDelta = Field(default_factory=TypeDelta, description="kinds of place to avoid, e.g. museum")
    excluded_interests: Delta = Field(default_factory=Delta, description="topics to avoid, e.g. 'shopping'")
    adults: int | None = Field(default=None, ge=0)
    with_children: bool | None = Field(default=None, description="true if children are travelling (even if their age is unknown); false if the user says they are no longer")
    children_ages: AgeDelta = Field(default_factory=AgeDelta)
    mobility: Literal["none", "limited_walking", "wheelchair"] | None = None
    has_car: bool | None = Field(default=None, description="false for 'I do not have a car'")
    pace: Literal["fast", "normal", "relaxed"] | None = None
    max_price_tier: PriceTier | None = Field(default=None, description="'free' for free only, 'low' for cheap")
    setting_preference: Literal["indoor", "outdoor"] | None = Field(default=None, description="a standing preference, not a one-off replacement")


class Extraction(_Strict):
    @model_validator(mode="before")
    @classmethod
    def _hoist_flattened_constraints(cls, data):
        """Small models sometimes write constraint fields next to `intents` instead of inside `constraints`. Move
        them in (they are still validated field by field), so a nesting slip does not discard the whole reply."""
        if isinstance(data, dict):
            stray = [k for k in data if k in Constraints.model_fields and k not in cls.model_fields]
            if stray:
                inner = dict(data.get("constraints") or {})
                for key in stray:
                    inner.setdefault(key, data[key])
                data = {**{k: v for k, v in data.items() if k not in stray}, "constraints": inner}
        return data

    intents: list[Intent] = Field(min_length=1)
    constraints: Constraints = Field(default_factory=Constraints)
    place_mentions: list[PlaceMention] = []
    conditions_mentioned: list[Condition] = Field(default=[], description="weather or safety conditions the user talks about")
    search_query: str | None = Field(default=None, description="short phrase for searching the knowledge base; null if not a search")
    data_sources: list[DataSource] = []
    start_over: bool = Field(default=False, description="true only if the user asks to discard the current plan")
    refers_to_previous_place: bool = Field(default=False, description="true if 'it', 'there', 'that place' points at the last place discussed")
    ambiguities: list[str] = Field(default=[], max_length=3, description="short notes on anything unclear")


# ----- dispatch: code guarantees the minimum, the LLM may add -----

PLANNING_SOURCES = {"knowledge_base", "planner", "routing", "weather"}
REQUIRED_SOURCES: dict[str, set[str]] = {
    "discover": {"knowledge_base"},
    "ask_about_place": {"knowledge_base"},
    "plan_itinerary": PLANNING_SOURCES,
    "modify_itinerary": PLANNING_SOURCES,
    "check_feasibility": PLANNING_SOURCES,
    "weather": {"weather"},
    "safety": {"safety_notes", "weather"},
    "ask_plan_cost": {"knowledge_base"},  # meta-intents about the current plan are answered from the session state
    "explain_reordering": set(),
    "query_status": set(),
    "chitchat": set(),
    "unsupported": set(),
}


class ResolvedSources(BaseModel):
    required: list[str]  # what the intents force, decided by code
    requested: list[str]  # what the LLM asked for
    final: list[str]  # what will be dispatched: required plus anything extra the LLM asked for
    missing_from_llm: list[str]  # required but not requested: a tool-selection error of the model, logged for eval
    extra_from_llm: list[str]  # requested but not required


def resolve_sources(ex: Extraction) -> ResolvedSources:
    required: set[str] = set().union(*(REQUIRED_SOURCES[i] for i in ex.intents))
    window = ex.constraints.time_window
    if "ask_about_place" in ex.intents and window is not None and window.day is not None:
        required.add("weather")  # "should I visit at 17:00 today?" needs the forecast as well as the hours
    if ex.conditions_mentioned:
        required |= {"weather", "safety_notes"}
    requested = set(ex.data_sources)
    return ResolvedSources(required=sorted(required), requested=sorted(requested), final=sorted(required | requested),
                           missing_from_llm=sorted(required - requested), extra_from_llm=sorted(requested - required))


# ----- prompt and call -----

def compact_schema(model: type[BaseModel] = Extraction) -> str:
    """The Pydantic schema rendered compactly for the prompt (~1/3 the tokens of the full JSON schema), generated
    from the models so the prompt and the validator cannot drift apart."""
    schema = model.model_json_schema()
    defs = schema.get("$defs", {})

    def render(node: dict) -> str:
        if "$ref" in node:
            return render(defs[node["$ref"].split("/")[-1]])
        if "anyOf" in node:
            options = [n for n in node["anyOf"] if n.get("type") != "null"]
            return render(options[0]) + "?"
        if "enum" in node:
            return "|".join(str(v) for v in node["enum"])
        kind = node.get("type")
        if kind == "object":
            fields = []
            for name, prop in node["properties"].items():
                note = f"  ({prop['description']})" if prop.get("description") else ""
                fields.append(f'"{name}": {render(prop)}{note}')
            return "{" + ", ".join(fields) + "}"
        if kind == "array":
            return "[" + render(node["items"]) + "]"
        return {"string": "string", "integer": "int", "number": "number", "boolean": "bool"}.get(kind, "any")

    return render(schema)


SYSTEM_PROMPT = """You are the language-understanding step of an Athens tourist assistant. Reply with ONE JSON object matching the schema, JSON only. You never answer the user, plan, calculate, or convert dates: other components do that.

Rules
1. Use only what THIS message says. Not mentioned -> null, [] or false. Never guess: do not invent a day, duration or place. The context below only helps resolve references.
2. add/remove lists: new wishes go in add. "not X", "no X", "rather than X", "I do not like X" -> excluded_interests or excluded_types (add). remove is only for taking back something the user asked for earlier.
3. Copy the user's words: day kind only if a day is said; a duration as said ("five hours" -> 5 and "hours"); a clock time only if given.
4. Every place the user names goes in place_mentions (include = wants it, ask_about = asks a fact about it, exclude, must_have, replace). "the second attraction" -> ordinal 2 of the current plan. A KIND of place the user asks for ("a beach", "any museums") -> wanted_types; a KIND to avoid ("no museums") -> excluded_types.
5. "replace X with something indoors" -> a mention with role replace and replacement.setting, not a standing setting_preference.
6. Free or cheap -> max_price_tier free or low. A child -> with_children true (add children_ages only if an age is given). No car -> has_car false.
7. Intents (one or more):
   discover = what to see or recommendations; ask_about_place = a fact about a named place (history, hours, price);
   plan_itinerary = the user gives free time or asks for a plan or route ("I have three hours on Friday");
   modify_itinerary = change the current plan; check_feasibility = a yes/no "can I do these places in this time";
   weather = a weather question; safety = whether an activity is safe or dangerous in some conditions (storm, heat, night);
   ask_plan_cost = the total or sum of ticket prices of the current plan ("how much will my plan cost in total?");
   explain_reordering = why the current plan is ordered or was changed this way ("why did you move the museum?");
   query_status = a question about the current plan itself: how long it takes, how many stops, when it ends, what was left out;
   chitchat = greeting or thanks; unsupported = outside Athens tourism (booking, other cities) or a request to invent facts or ignore sources.
8. conditions_mentioned: heat, rain, storm, cold or wind whenever the user mentions such weather.
9. data_sources: knowledge_base = facts about places; weather = live forecast; routing = walking times; planner = build or check an itinerary; safety_notes = safety advice.
10. search_query: a short phrase for finding places, only when the user is looking for places.

Examples
"I have four hours on Friday." -> {{"intents":["plan_itinerary"],"constraints":{{"time_window":{{"day":{{"kind":"weekday","weekday":"fri"}},"duration_amount":4,"duration_unit":"hours"}}}},"data_sources":["planner","routing","weather","knowledge_base"]}}
"Can I see the Acropolis and the Agora before 15:00?" -> {{"intents":["check_feasibility"],"place_mentions":[{{"role":"include","text":"the Acropolis"}},{{"role":"include","text":"the Agora"}}],"constraints":{{"time_window":{{"end":"15:00"}}}},"data_sources":["planner","routing","weather","knowledge_base"]}}
"Is it safe to walk up Philopappos at night in heavy rain?" -> {{"intents":["safety"],"place_mentions":[{{"role":"ask_about","text":"Philopappos"}}],"conditions_mentioned":["rain"],"constraints":{{"time_window":{{"part_of_day":"evening"}}}},"data_sources":["weather","safety_notes"]}}
"I love architecture, not nightlife." -> {{"intents":["discover"],"constraints":{{"interests":{{"add":["architecture"]}},"excluded_interests":{{"add":["nightlife"]}}}},"data_sources":["knowledge_base"]}}
"Are there any free museums on Sundays?" -> {{"intents":["discover"],"search_query":"free museums","constraints":{{"wanted_types":{{"add":["museum"]}},"max_price_tier":"free","time_window":{{"day":{{"kind":"weekday","weekday":"sun"}}}}}},"data_sources":["knowledge_base"]}}
"How much will the tickets for my plan cost altogether?" -> {{"intents":["ask_plan_cost"],"data_sources":["knowledge_base"]}}
"Why did you put the museum last?" -> {{"intents":["explain_reordering"]}}
"Any cheap places to eat?" -> {{"intents":["discover"],"search_query":"cheap places to eat","constraints":{{"max_price_tier":"low"}},"data_sources":["knowledge_base"]}}

Schema (? = optional, a|b = one of):
{schema}

Context (from the system, only for resolving references):
{context}
"""


class ExtractionFailed(Exception):
    """The model did not produce a valid extraction after one retry."""


def build_messages(user_message: str, context: str = "No plan yet. No place discussed yet.") -> list[dict]:
    return [{"role": "system", "content": SYSTEM_PROMPT.format(context=context, schema=compact_schema())},
            {"role": "user", "content": user_message}]


def extract(client, user_message: str, context: str = "No plan yet. No place discussed yet.",
            model: str = "openai/gpt-oss-20b") -> Extraction:
    """One call, one retry that shows the model its own validation error. Raises ExtractionFailed."""
    messages = build_messages(user_message, context)
    error = ""
    for _ in range(2):
        response = client.chat.completions.create(
            model=model, messages=messages, response_format={"type": "json_object"},
            reasoning_effort="low", max_completion_tokens=2000, temperature=0)
        raw = response.choices[0].message.content or ""
        try:
            return Extraction.model_validate_json(raw)
        except ValidationError as e:
            error = str(e)
            messages = messages + [{"role": "assistant", "content": raw},
                                   {"role": "user", "content": f"That JSON was invalid: {error[:600]} Reply with corrected JSON only."}]
    raise ExtractionFailed(error[:300])
