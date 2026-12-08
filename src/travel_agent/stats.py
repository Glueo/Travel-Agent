"""Stage 9 I1: is a difference between two approaches more than chance? (Cat Café F267)

With 20 cases a pass rate moves 5 points per case, so "F 75% vs D 70%" can be one lucky
case. Two standard tools, standard library only:

  bootstrap_ci   resample the cases with replacement many times and read the 2.5% and
                 97.5% quantiles of the pass rate: the 95% confidence interval
  mcnemar        both approaches ran on the same cases, so compare them case by case:
                 only the discordant cases count (b = A passed and B failed, c = the
                 reverse). Exact two-sided binomial test of b vs c with p = 0.5.
"""

from __future__ import annotations

from math import comb
import random
from typing import Sequence


def bootstrap_ci(outcomes: Sequence[bool], *, samples: int = 2000, level: float = 0.95,
                 seed: int = 7) -> tuple[float, float] | None:
    values = [1.0 if item else 0.0 for item in outcomes]
    if not values:
        return None
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(samples))
    low = means[int((1 - level) / 2 * samples)]
    high = means[min(samples - 1, int((1 + level) / 2 * samples))]
    return round(low, 3), round(high, 3)


def mcnemar(first: Sequence[bool], second: Sequence[bool]) -> dict[str, float | int]:
    if len(first) != len(second):
        raise ValueError("McNemar needs the same cases for both approaches")
    b = sum(1 for x, y in zip(first, second) if x and not y)
    c = sum(1 for x, y in zip(first, second) if y and not x)
    n = b + c
    if n == 0:
        return {"b": 0, "c": 0, "p_value": 1.0}
    tail = sum(comb(n, k) for k in range(0, min(b, c) + 1)) / 2 ** n
    return {"b": b, "c": c, "p_value": round(min(1.0, 2 * tail), 4)}
