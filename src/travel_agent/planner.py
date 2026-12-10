"""The single planner of stage 1: its prompt, its user message and its provider.

The model only ever sees `PlannerInput` (the user's words plus the basic fields);
the benchmark's hidden constraints stay with the evaluator.
"""

from __future__ import annotations

import json
from functools import partial
from typing import Any, Callable

from . import llm
from .contracts import AgentTask
from .extract import extract_plan
from .prompts import load_prompt
from .provider import ChatProvider, LoopLimits

DEFAULT_MODEL = "auto/deepseek-v4.1-flash"
# A full plan JSON (every activity with its transports) easily exceeds llm.chat's 2048 default.
PLANNER_MAX_TOKENS = 8192


def render_planner_task(task: AgentTask) -> str:
    request = task.request
    lines = [
        f"用户原话：{request.nature_language}",
        f"出发城市：{request.start_city}",
        f"目的城市：{request.target_city}",
        f"天数：{request.days}",
        f"人数：{request.people_number}",
    ]
    materials = dict(task.materials)
    repair = materials.pop("repair", None)
    if materials:
        lines.append("工作材料：" + json.dumps(materials, ensure_ascii=False))
    lines.append("")
    if repair is None:
        lines.append("请按系统说明的工作顺序调用工具，最后只输出一个 json 代码块。")
    else:
        lines += render_repair(repair)
    return "\n".join(lines)


def render_repair(repair: dict[str, Any]) -> list[str]:
    """Step 2.3: a fresh conversation that sees only the previous plan and its visible problems."""
    version = repair["version"]
    return [
        f"这是一次修复任务。你之前给出的行程（第 {version} 版）经程序核查，发现以下问题：",
        repair["feedback"],
        "",
        f"第 {version} 版行程：",
        "```json",
        json.dumps(repair["plan"], ensure_ascii=False, indent=1),
        "```",
        "",
        "请保留没有问题的部分，针对上面的问题用工具重新查证后修改；改动会影响前后衔接时（时间、地点、交通段、金额），"
        "相关的项也要一起调整。完成后按系统说明的格式输出完整的新行程，只输出一个 json 代码块。",
    ]


# The single planner's budget when it is compared with the three roles: as many model rounds and tool calls
# as steward (4) + guide (12) + collab driver (16) together, so the baseline is not starved (it ran out at
# 12 rounds on a 3-day, 4-person task while the three roles together had 32).
TEAM_TOTAL_LIMITS = LoopLimits(max_model_calls=32, max_tool_calls=100)


def make_planner(
    model: str = DEFAULT_MODEL,
    *,
    chat: Callable[..., dict[str, Any]] | None = None,
    limits: LoopLimits = LoopLimits(),
    **options: Any,
) -> ChatProvider:
    if chat is None:
        chat = partial(llm.chat, max_tokens=PLANNER_MAX_TOKENS)
    return ChatProvider(
        model,
        system_prompt=load_prompt("planner"),
        chat=chat,
        render_task=render_planner_task,
        parse_output=extract_plan,
        limits=limits,
        **options,  # stage 7: context=, stream=
    )
