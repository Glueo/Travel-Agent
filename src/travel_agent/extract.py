"""Pull a JSON object out of free model text (step 1.6).

Models wrap JSON in ```json fences, add a sentence before or after it, or emit it bare.
Order of attempts: fenced blocks (last first), the whole text, then every `{` scanned
with the standard decoder; the largest object found wins.
"""

from __future__ import annotations

import json
import re
from typing import Any

_FENCE = re.compile(r"```(?:json|JSON)?\s*\n(.*?)```", re.DOTALL)


class ExtractionError(ValueError):
    """No usable JSON object in the model's answer."""


def extract_json_object(text: str | None) -> dict[str, Any]:
    if not isinstance(text, str) or not text.strip():
        raise ExtractionError("answer is empty")
    for block in reversed(_FENCE.findall(text)):
        found = _loads_object(block)
        if found is not None:
            return found
    found = _loads_object(text)
    if found is not None:
        return found
    decoder = json.JSONDecoder()
    best: dict[str, Any] | None = None
    best_span = 0
    for match in re.finditer(r"\{", text):
        try:
            value, end = decoder.raw_decode(text, match.start())
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and end - match.start() > best_span:
            best, best_span = value, end - match.start()
    if best is None:
        raise ExtractionError("no JSON object found in answer")
    return best


def extract_plan(text: str | None) -> dict[str, Any]:
    """A travel plan object: must at least carry an `itinerary` list."""
    plan = extract_json_object(text)
    if not isinstance(plan.get("itinerary"), list):
        raise ExtractionError("JSON object has no itinerary list")
    return plan


def _loads_object(candidate: str) -> dict[str, Any] | None:
    try:
        value = json.loads(candidate.strip())
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None
