"""Prompt texts shipped inside the package (step 1.7).

Prompts live as Markdown files next to this module so they can be read and edited
without touching Python code; `load_prompt("planner")` returns `planner.md`.
"""

from __future__ import annotations

from importlib.resources import files


def load_prompt(name: str) -> str:
    resource = files(__name__).joinpath(f"{name}.md")
    if not resource.is_file():
        raise FileNotFoundError(f"no prompt named {name!r}")
    return resource.read_text(encoding="utf-8").strip()
