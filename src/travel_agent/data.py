"""Read local benchmark records; expose only explicit fields to generation."""

from __future__ import annotations

import ast
import csv
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class PlannerInput:
    uid: str
    nature_language: str
    start_city: str
    target_city: str
    days: int
    people_number: int

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class BenchmarkCase:
    planner: PlannerInput
    constraints: tuple[str, ...] = field(repr=False)
    source: Path
    split: str


def load_case(data_root: Path, split: str, uid: str) -> BenchmarkCase:
    if split not in {"easy", "human"}:
        raise ValueError("split must be easy or human")
    path = Path(data_root) / "raw" / f"{split}.csv"
    with path.open(encoding="utf-8-sig", newline="") as stream:
        matches = [row for row in csv.DictReader(stream) if row["uid"] == uid]
    if not matches:
        raise ValueError(f"query not found: {split}/{uid}")
    if len(matches) != 1:
        raise ValueError(f"duplicate query: {split}/{uid}")
    row = matches[0]
    for key in ("uid", "nature_language", "start_city", "target_city"):
        if not row.get(key, "").strip():
            raise ValueError(f"missing query field: {key}")
    days, people = int(row["days"]), int(row["people_number"])
    if days <= 0 or people <= 0:
        raise ValueError("days and people_number must be positive integers")
    try:
        constraints = ast.literal_eval(row["hard_logic_py"])
    except (ValueError, SyntaxError) as exc:
        raise ValueError("invalid hard_logic_py literal") from exc
    if not isinstance(constraints, list) or not constraints or any(
        not isinstance(code, str) or not code.strip() for code in constraints
    ):
        raise ValueError("hard_logic_py must be a nonempty list of code strings")
    planner = PlannerInput(
        uid=row["uid"], nature_language=row["nature_language"],
        start_city=row["start_city"], target_city=row["target_city"],
        days=days, people_number=people,
    )
    return BenchmarkCase(planner, tuple(constraints), path.resolve(), split)
