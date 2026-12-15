"""Development / evaluation case lists (step 2.5).

`select_cases` reproduces how the Shanghai -> Suzhou/Hangzhou set was chosen, so the
list in experiments/cases.json can be re-derived from the raw CSVs at any time:

    python -m travel_agent.cases               # prints the matching uids as JSON
    python -m travel_agent.cases --evaluation  # step 6.7: the harder, unseen evaluation list
"""

from __future__ import annotations

import ast
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Iterable

from .config import load_config

SPLITS = ("easy", "human")


def select_cases(
    data_root: Path, *, start_city: str = "上海", target_cities: Iterable[str] = ("苏州", "杭州"),
    min_days: int = 1, max_days: int = 3,
) -> list[dict[str, Any]]:
    targets = set(target_cities)
    selected = []
    for split in SPLITS:
        path = Path(data_root) / "raw" / f"{split}.csv"
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                if (row["start_city"] == start_city and row["target_city"] in targets
                        and min_days <= int(row["days"]) <= max_days):
                    selected.append({
                        "split": split, "uid": row["uid"], "target_city": row["target_city"],
                        "days": int(row["days"]), "people_number": int(row["people_number"]),
                    })
    return selected


def _constraint_count(text: str) -> int:
    """How many hidden checks a case has (for the list only; the text itself never leaves data.py's path)."""
    try:
        value = ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return 0
    return len(value) if isinstance(value, list) else 0


def select_evaluation(
    data_root: Path, *, exclude: Iterable[str] = (), size: int = 20, human: int = 14,
    min_days: int = 2, max_days: int = 3,
) -> list[dict[str, Any]]:
    """Step 6.7: a harder evaluation list that development never saw.

    Harder than development: mostly human-written requests (`human` of `size`), 2-3 days,
    any start and target city instead of Shanghai -> Suzhou/Hangzhou only. Development
    cases (`exclude`) never appear. The order is fixed by a hash of each uid, and the
    cases are taken round-robin over target cities, so the list is reproducible from
    the raw CSVs and not hand-picked.
    """
    excluded = set(exclude)
    picked: list[dict[str, Any]] = []
    for split, wanted in (("human", human), ("easy", size - human)):
        by_city: dict[str, list[dict[str, Any]]] = {}
        path = Path(data_root) / "raw" / f"{split}.csv"
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                if row["uid"] in excluded or not min_days <= int(row["days"]) <= max_days:
                    continue
                by_city.setdefault(row["target_city"], []).append({
                    "split": split, "uid": row["uid"],
                    "purpose": f"{row['start_city']}→{row['target_city']} {row['days']} 天 {row['people_number']} 人",
                    "constraints": _constraint_count(row["hard_logic_py"]),
                })
        for rows in by_city.values():
            rows.sort(key=lambda item: hashlib.sha256(item["uid"].encode()).hexdigest())
        cities = sorted(by_city)
        taken = 0
        while taken < wanted and any(by_city.values()):
            for city in cities:
                if by_city[city] and taken < wanted:
                    picked.append(by_city[city].pop(0))
                    taken += 1
    return picked


def load_case_list(path: Path, name: str = "development") -> list[dict[str, str]]:
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    cases = document.get(name)
    if not isinstance(cases, list) or not cases:
        raise ValueError(f"{path} has no nonempty case list named {name!r}")
    for item in cases:
        if not isinstance(item, dict) or item.get("split") not in SPLITS or not item.get("uid"):
            raise ValueError(f"bad case entry in {name}: {item!r}")
    return cases


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        prog="python -m travel_agent.cases",
        description="从 easy/human CSV 重新筛出开发集（上海→苏杭 1–3 天），输出 uid 列表（JSON）")
    parser.add_argument("--evaluation", action="store_true", help="改为按规则抽出 20 条评测集（排除开发集）")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    root = Path(__file__).resolve().parents[2]
    config = load_config(root / "travel.toml")
    if args.evaluation:
        development = load_case_list(root / "experiments/cases.json", "development")
        cases = select_evaluation(config.data_root, exclude=[item["uid"] for item in development])
    else:
        cases = select_cases(config.data_root)
    print(json.dumps(cases, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
