"""Extension contracts for later Provider and workflow implementation.

These are type contracts; no model or planning strategy is implemented here.
"""

from dataclasses import asdict, dataclass, field
from threading import Event
from typing import Any, Literal, Protocol

from .data import PlannerInput
from .tools import ToolService

Role = Literal["planner", "guide", "driver", "steward"]


@dataclass(frozen=True)
class AgentTask:
    role: Role
    request: PlannerInput
    base_version: int
    materials: dict[str, Any] = field(default_factory=dict)
    # Stage 9: earlier messages of this role's own conversation (group chat session continuity);
    # kept apart from materials so input.json records stay small.
    history: list[dict[str, Any]] = field(default_factory=list)
    # The workflow constructs materials from allowed inventory and user-visible feedback.
    # BenchmarkCase and oracle programs stay in the evaluator process.


@dataclass(frozen=True)
class AgentResult:
    role: Role
    base_version: int
    proposal: dict[str, Any]
    status: Literal["completed", "failed", "cancelled", "budget_exhausted"]
    usage: dict[str, Any] = field(default_factory=dict)


class Provider(Protocol):
    def invoke(self, task: AgentTask, tools: ToolService, *, cancel: Event) -> AgentResult:
        """Execute one bounded role invocation with the supplied inventory capability."""
        ...


# ---------------------------------------------------------------------------
# Step 3.2: the requirement card the steward writes and every other role reads
# ---------------------------------------------------------------------------

INTERCITY_MODES = ("train", "airplane")
INNERCITY_MODES = ("walk", "metro", "taxi")
PACES = ("relaxed", "normal", "intense")
LIST_FIELDS = ("must_visit", "attraction_types", "must_eat", "cuisines", "hotel_features", "other")


def _text_list(value: Any, name: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list) or any(not isinstance(item, str) or not item.strip() for item in value):
        raise ValueError(f"{name} must be a list of nonempty strings")
    return tuple(item.strip() for item in value)


def _choice(value: Any, name: str, allowed: tuple[str, ...]) -> str | None:
    if value in (None, ""):
        return None
    if value not in allowed:
        raise ValueError(f"{name} must be one of {list(allowed)} or null")
    return value


@dataclass(frozen=True)
class HardRequirements:
    """What the user explicitly asked for; a plan that misses one of these is wrong."""
    budget: float | None = None                 # total yuan for the whole trip, all people
    must_visit: tuple[str, ...] = ()            # named attractions
    attraction_types: tuple[str, ...] = ()      # kinds of attraction, e.g. 公园, 博物馆
    must_eat: tuple[str, ...] = ()              # named restaurants
    cuisines: tuple[str, ...] = ()              # dishes or cuisines, e.g. 西湖醋鱼, 杭帮菜
    hotel_features: tuple[str, ...] = ()        # e.g. 湖景房, 双床房
    intercity_transport: str | None = None      # train / airplane
    innercity_transport: str | None = None      # walk / metro / taxi
    other: tuple[str, ...] = ()                 # any other explicit must, in the user's words


@dataclass(frozen=True)
class Preferences:
    """Style wishes that make a plan better but do not make it wrong."""
    pace: str | None = None                     # relaxed / normal / intense
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class RequirementCard:
    start_city: str
    target_city: str
    days: int
    people_number: int
    hard: HardRequirements = field(default_factory=HardRequirements)
    preferences: Preferences = field(default_factory=Preferences)

    @classmethod
    def from_dict(cls, data: Any) -> "RequirementCard":
        """Validate a card coming from a model; every problem is a ValueError the model can read."""
        if not isinstance(data, dict):
            raise ValueError("requirement card must be a JSON object")
        missing = [key for key in ("start_city", "target_city", "days", "people_number", "hard", "preferences")
                   if key not in data]
        if missing:
            raise ValueError(f"requirement card is missing {missing}")
        for key in ("start_city", "target_city"):
            if not isinstance(data[key], str) or not data[key].strip():
                raise ValueError(f"{key} must be a nonempty string")
        for key in ("days", "people_number"):
            if type(data[key]) is not int or data[key] <= 0:
                raise ValueError(f"{key} must be a positive integer")
        hard, preferences = data["hard"], data["preferences"]
        if not isinstance(hard, dict) or not isinstance(preferences, dict):
            raise ValueError("hard and preferences must be JSON objects")
        budget = hard.get("budget")
        if budget is not None:
            if isinstance(budget, bool) or not isinstance(budget, (int, float)) or budget < 0:
                raise ValueError("hard.budget must be a nonnegative number or null")
            budget = float(budget)
        return cls(
            start_city=data["start_city"].strip(), target_city=data["target_city"].strip(),
            days=data["days"], people_number=data["people_number"],
            hard=HardRequirements(
                budget=budget,
                **{name: _text_list(hard.get(name), f"hard.{name}") for name in LIST_FIELDS},
                intercity_transport=_choice(hard.get("intercity_transport"), "hard.intercity_transport",
                                            INTERCITY_MODES),
                innercity_transport=_choice(hard.get("innercity_transport"), "hard.innercity_transport",
                                            INNERCITY_MODES),
            ),
            preferences=Preferences(
                pace=_choice(preferences.get("pace"), "preferences.pace", PACES),
                notes=_text_list(preferences.get("notes"), "preferences.notes"),
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        for group in ("hard", "preferences"):
            result[group] = {key: list(value) if isinstance(value, tuple) else value
                             for key, value in result[group].items()}
        return result
