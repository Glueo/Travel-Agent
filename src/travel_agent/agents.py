"""The three team roles of stage 3: steward, guide and driver (steps 3.2-3.5),
plus, in stage 6.2, the guide and the steward answering one question from the driver.

Each role is the same bounded tool loop (ChatProvider) with its own prompt, its own
tools and its own output parser. What a role sees is decided here, in code:
  steward  the user's words and the basic fields; no tools
  guide    the requirement card (+ its own previous candidates and issues when repairing)
  driver   the card and the guide's candidate list, never the guide's conversation
"""

from __future__ import annotations

import json
from functools import partial
from typing import Any, Callable

from . import llm
from .contracts import AgentTask, RequirementCard
from .extract import ExtractionError, extract_json_object, extract_plan
from .prompts import load_prompt
from .provider import ChatProvider, LoopLimits

ROLE_MAX_TOKENS = {"steward": 4096, "guide": 8192, "driver": 16384, "planner": 8192}  # driver: room for reasoning
CANDIDATE_GROUPS = ("attractions", "restaurants", "hotels")


class NoTools:
    """Inventory for a role that may not query anything (the steward)."""

    role = "steward"

    def catalog(self) -> dict[str, Any]:
        return {"status": "ok", "tools": []}

    def call(self, name: str, arguments: dict, **_: Any) -> dict[str, Any]:
        return {"status": "forbidden", "error": f"steward cannot call {name}"}


def _basics(task: AgentTask) -> list[str]:
    request = task.request
    return [
        f"出发城市：{request.start_city}",
        f"目的城市：{request.target_city}",
        f"天数：{request.days}",
        f"人数：{request.people_number}",
    ]


def _json_block(value: Any) -> list[str]:
    return ["```json", json.dumps(value, ensure_ascii=False, indent=1), "```"]


# -- steward (3.3) -------------------------------------------------------------

def render_steward_task(task: AgentTask) -> str:
    return "\n".join([f"用户原话：{task.request.nature_language}", *_basics(task), "",
                      "请按系统说明整理需求卡，只输出一个 json 代码块。"])


def parse_card(text: str | None) -> dict[str, Any]:
    return RequirementCard.from_dict(extract_json_object(text)).to_dict()


def enforce_basics(card: RequirementCard, task_or_request: Any) -> tuple[RequirementCard, list[str]]:
    """The four basic fields come from the dataset, not from the model; report any disagreement."""
    request = getattr(task_or_request, "request", task_or_request)
    fixed, notes = card.to_dict(), []
    for key in ("start_city", "target_city", "days", "people_number"):
        expected = getattr(request, key)
        if fixed[key] != expected:
            notes.append(f"{key}: steward wrote {fixed[key]!r}, kept {expected!r}")
            fixed[key] = expected
    return RequirementCard.from_dict(fixed), notes


# -- guide (3.4) ---------------------------------------------------------------

def render_guide_task(task: AgentTask) -> str:
    materials = task.materials
    lines = [*_basics(task), "", "需求卡：", *_json_block(materials["card"]), ""]
    repair = materials.get("repair")
    if repair is None:
        lines.append("请按系统说明查询并给出候选清单，只输出一个 json 代码块。")
    else:
        lines += ["这是一次修复任务。司机按你上一版候选排出的行程，经核查发现以下与候选有关的问题：",
                  repair["feedback"], "", "你上一版的候选清单：", *_json_block(repair["candidates"]), "",
                  "请保留没有问题的候选，针对上面的问题重新查询、替换或补充，"
                  "然后输出完整的新候选清单，只输出一个 json 代码块。"]
    return "\n".join(lines)


def parse_candidates(text: str | None) -> dict[str, Any]:
    data = extract_json_object(text)
    result: dict[str, Any] = {"notes": data.get("notes") if isinstance(data.get("notes"), str) else ""}
    for group in CANDIDATE_GROUPS:
        items = data.get(group, [])
        if not isinstance(items, list):
            raise ExtractionError(f"{group} must be a list")
        for item in items:
            if not isinstance(item, dict) or not isinstance(item.get("name"), str) or not item["name"].strip():
                raise ExtractionError(f"every item in {group} needs a name")
            if not isinstance(item.get("query_id"), str) or not item["query_id"]:
                raise ExtractionError(f"{group} item {item.get('name')!r} has no query_id; copy it from the tool result")
            if not isinstance(item.get("info", {}), dict):
                raise ExtractionError(f"{group} item {item['name']!r}: info must be an object")
        result[group] = items
    if not result["attractions"] or not result["restaurants"]:
        raise ExtractionError("candidates need at least one attraction and one restaurant")
    return result


def ground_candidates(candidates: dict[str, Any], messages: list[dict[str, Any]]) -> tuple[dict[str, Any], list[str]]:
    """Keep only candidates whose name appears in the tool result carrying their query_id.

    This is what "every candidate has a source" means in code: the guide cannot
    invent a place, because the place must be visible in the cited query's output.
    """
    results = [message.get("content") or "" for message in messages if message.get("role") == "tool"]
    kept: dict[str, Any] = {"notes": candidates.get("notes", "")}
    dropped: list[str] = []
    for group in CANDIDATE_GROUPS:
        kept[group] = []
        for item in candidates.get(group, []):
            cited = [content for content in results if f'"query_id": "{item["query_id"]}"' in content]
            if any(json.dumps(item["name"], ensure_ascii=False) in content for content in cited):
                kept[group].append(item)
            else:
                reason = "unknown query_id" if not cited else "name not in that query's result"
                dropped.append(f"{group}: {item['name']} ({reason})")
    return kept, dropped


# -- driver (3.5) --------------------------------------------------------------

def driver_prompt() -> str:
    """Driver's own role and order of work, plus the planner's rules and output format verbatim."""
    planner = load_prompt("planner")
    return load_prompt("driver") + "\n\n" + planner[planner.index("# 规则"):]


def render_driver_task(task: AgentTask) -> str:
    materials = task.materials
    lines = [*_basics(task), "", "需求卡：", *_json_block(materials["card"]), "",
             "导游的候选清单：", *_json_block(materials["candidates"]), ""]
    collaboration = materials.get("collaboration")
    if collaboration:
        lines += [render_collaboration(collaboration), ""]
    if materials.get("lessons"):  # stage 7.7: approved lessons from a frozen file
        lines += [materials["lessons"], ""]
    repair = materials.get("repair")
    if repair is None:
        lines.append("请按系统说明查询交通、排出完整行程，最后只输出一个 json 代码块。")
    else:
        lines += [f"这是一次修复任务。你之前排的行程（第 {repair['version']} 版）经核查发现以下问题：",
                  repair["feedback"], "", f"第 {repair['version']} 版行程：", *_json_block(repair["plan"]), "",
                  "请保留没有问题的部分，针对上面的问题用工具重新查证后修改；改动会影响前后衔接时，相关的项也要一起调整。"
                  "如果候选清单有更新，以上面这份候选清单为准。完成后输出完整的新行程，只输出一个 json 代码块。"]
    return "\n".join(lines)


def render_collaboration(collaboration: dict[str, Any]) -> str:
    """Stage 6: the driver's extra tools, only in collab mode so A/B/C prompts stay unchanged."""
    lines = [f"协作工具（本次最多自查 {collaboration['max_checks']} 次"
             + (f"、提问 {collaboration['max_asks']} 次" if collaboration.get("max_asks") else "") + "）：",
             "- 交出最终行程前，先把完整行程交给 check_plan 自查；它会列出格式、常识检查、需求卡和候选规则下的问题。"
             "有问题就改，改完可以再查；没有问题再输出。"]
    if collaboration.get("ask_team"):
        lines.append("- 同一个问题既要导游补候选、又要管家确认用户意思时，用 ask_team 同时问两人（并行回答，更快）。")
    if collaboration.get("max_asks"):
        lines.append("- 候选里缺你需要的地点（例如某个时段营业的餐厅、离某处近的景点），用 ask 请导游（guide）查询补充，"
                     "他补充的候选会自动并入候选清单；不确定用户需求的意思时，用 ask 问管家（steward）。一次只问一件事。")
    return "\n".join(lines)


# -- answering a teammate's question (6.2) ----------------------------------------

def _candidate_names_line(candidates: dict[str, Any]) -> list[str]:
    lines = []
    for group, title in (("attractions", "景点"), ("restaurants", "餐厅"), ("hotels", "住宿")):
        names = [item.get("name") for item in candidates.get(group, []) if isinstance(item, dict)]
        lines.append(f"{title}：" + ("、".join(names) if names else "（无）"))
    return lines


def render_guide_question(task: AgentTask) -> str:
    materials = task.materials
    return "\n".join([
        *_basics(task), "", "需求卡：", *_json_block(materials["card"]), "",
        "当前候选清单里已有：", *_candidate_names_line(materials.get("candidates", {})), "",
        f"司机在排行程时问你：{materials['question']}", "",
        "请按需用工具查询后回答。只输出一个 json 代码块："
        '{"answer": "<一两句话的回答>", "attractions": [...], "restaurants": [...], "hotels": [...]}。'
        "需要新增的候选写进对应列表，格式和你给候选清单时完全相同（必须带 query_id，info 照抄工具结果）；"
        "已经在候选清单里的不要重复写；不需要新增就给空列表。",
    ])


def parse_guide_answer(text: str | None) -> dict[str, Any]:
    data = extract_json_object(text)
    answer = data.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        raise ExtractionError("answer must be a nonempty string")
    result: dict[str, Any] = {"answer": answer.strip()}
    for group in CANDIDATE_GROUPS:
        items = data.get(group, [])
        if not isinstance(items, list):
            raise ExtractionError(f"{group} must be a list")
        for item in items:
            if not isinstance(item, dict) or not isinstance(item.get("name"), str) or not item["name"].strip():
                raise ExtractionError(f"every item in {group} needs a name")
            if not isinstance(item.get("query_id"), str) or not item["query_id"]:
                raise ExtractionError(f"{group} item {item.get('name')!r} has no query_id; copy it from the tool result")
        result[group] = items
    return result


def render_steward_question(task: AgentTask) -> str:
    materials = task.materials
    return "\n".join([
        f"用户原话：{task.request.nature_language}", *_basics(task), "",
        "你整理的需求卡：", *_json_block(materials["card"]), "",
        f"司机在排行程时问你：{materials['question']}", "",
        "只能依据用户原话和需求卡回答；原话里没有提到的，就说用户没有说明，由司机按常理安排，不要编造要求。"
        '只输出一个 json 代码块：{"answer": "<一两句话的回答>"}',
    ])


def parse_steward_answer(text: str | None) -> dict[str, Any]:
    answer = extract_json_object(text).get("answer")
    if not isinstance(answer, str) or not answer.strip():
        raise ExtractionError("answer must be a nonempty string")
    return {"answer": answer.strip()}


# -- factories -----------------------------------------------------------------

def _chat_for(role: str, chat: Callable[..., dict[str, Any]] | None) -> Callable[..., dict[str, Any]]:
    return chat if chat is not None else partial(llm.chat, max_tokens=ROLE_MAX_TOKENS[role])


def chat_for(role: str, *, stream: bool = False, fallbacks: list[str] | None = None) -> Callable[..., dict[str, Any]]:
    """Stage 7.3 / 7.8: the gateway call for a role, optionally streaming and with backup models."""
    from .resilience import FallbackChat
    base = partial(llm.chat_stream if stream else llm.chat, max_tokens=ROLE_MAX_TOKENS[role])
    return FallbackChat(fallbacks, chat=base) if fallbacks else base


def make_steward(model: str, *, chat: Callable[..., dict[str, Any]] | None = None,
                 limits: LoopLimits = LoopLimits(max_model_calls=4, max_tool_calls=0), **options: Any) -> ChatProvider:
    return ChatProvider(model, system_prompt=load_prompt("steward"), chat=_chat_for("steward", chat),
                        render_task=render_steward_task, parse_output=parse_card, limits=limits, **options)


def make_guide(model: str, *, chat: Callable[..., dict[str, Any]] | None = None,
               limits: LoopLimits = LoopLimits(), **options: Any) -> ChatProvider:
    return ChatProvider(model, system_prompt=load_prompt("guide"), chat=_chat_for("guide", chat),
                        render_task=render_guide_task, parse_output=parse_candidates, limits=limits, **options)


def make_driver(model: str, *, chat: Callable[..., dict[str, Any]] | None = None,
                limits: LoopLimits = LoopLimits(), skills: bool = False, **options: Any) -> ChatProvider:
    """skills=True (stage 7.5): rules as an index + load_skill instead of all rules in the prompt."""
    if skills:
        from .skills import driver_prompt_with_skills
        prompt = driver_prompt_with_skills()
    else:
        prompt = driver_prompt()
    return ChatProvider(model, system_prompt=prompt, chat=_chat_for("driver", chat),
                        render_task=render_driver_task, parse_output=extract_plan, limits=limits, **options)


def make_guide_answerer(model: str, *, chat: Callable[..., dict[str, Any]] | None = None,
                        limits: LoopLimits = LoopLimits(max_model_calls=6, max_tool_calls=12),
                        **options: Any) -> ChatProvider:
    """The guide answering one question from the driver (6.2): same prompt and tools, shorter budget."""
    return ChatProvider(model, system_prompt=load_prompt("guide"), chat=_chat_for("guide", chat),
                        render_task=render_guide_question, parse_output=parse_guide_answer, limits=limits, **options)


def make_steward_answerer(model: str, *, chat: Callable[..., dict[str, Any]] | None = None,
                          limits: LoopLimits = LoopLimits(max_model_calls=2, max_tool_calls=0),
                          **options: Any) -> ChatProvider:
    """The steward answering one question from the driver (6.2): no tools, only the user's words and the card."""
    return ChatProvider(model, system_prompt=load_prompt("steward"), chat=_chat_for("steward", chat),
                        render_task=render_steward_question, parse_output=parse_steward_answer, limits=limits,
                        **options)


COLLAB_DRIVER_LIMITS = LoopLimits(max_model_calls=16, max_tool_calls=50)


def team_roles(config: Any, *, collaborate: bool = False, big_driver_budget: bool | None = None,
               features: Any = None) -> dict[str, Any]:
    """Keyword arguments for team.run_team, models from travel.toml (CLI and chat UI share this).

    In collab mode (6.1-6.2) the driver gets 4 more model rounds and 10 more tool calls,
    because check_plan and ask spend rounds of its own loop. `big_driver_budget=True`
    gives a plain team driver the same budget (the workflow-basic-budget ablation).
    """
    big = collaborate if big_driver_budget is None else big_driver_budget
    if features is None or not features.enabled():  # stages 3-6 exactly as before
        roles: dict[str, Any] = {
            "steward": make_steward(config.model_for("steward")),
            "guide": make_guide(config.model_for("guide")),
            "driver": make_driver(config.model_for("driver"), **({"limits": COLLAB_DRIVER_LIMITS} if big else {})),
        }
        if collaborate:
            roles.update(collaborate=True, guide_answerer=make_guide_answerer(config.model_for("guide")),
                         steward_answerer=make_steward_answerer(config.model_for("steward")))
        return roles
    return _team_roles_stage7(config, collaborate, big, features)


def _team_roles_stage7(config: Any, collaborate: bool, big: bool, features: Any) -> dict[str, Any]:
    """Stage 7: the same roles, each built with the switches that apply to it."""
    from .context import ContextPolicy
    from .crossreview import make_cross_reviewer

    def options(role: str, *, tools_loop: bool = True) -> dict[str, Any]:
        result: dict[str, Any] = {"chat": chat_for(role, stream=features.stream,
                                                   fallbacks=config.fallbacks_for(role) if features.fallback else None),
                                  "stream": features.stream}
        if tools_loop and features.context != "none":
            result["context"] = ContextPolicy(features.context, budget_tokens=features.context_budget)
        return result

    driver_limits = {"limits": COLLAB_DRIVER_LIMITS} if big else {}
    roles: dict[str, Any] = {
        "steward": make_steward(config.model_for("steward"), **options("steward", tools_loop=False)),
        "guide": make_guide(config.model_for("guide"), **options("guide")),
        "driver": make_driver(config.model_for("driver"), skills=features.skills, **driver_limits,
                              **options("driver")),
        "features": features.to_dict(),
    }
    if collaborate:
        roles.update(collaborate=True,
                     guide_answerer=make_guide_answerer(config.model_for("guide"), **options("guide")),
                     steward_answerer=make_steward_answerer(config.model_for("steward"),
                                                            **options("steward", tools_loop=False)),
                     parallel_ask=features.parallel_ask, ask_timeout=features.ask_timeout)
    if features.drafts > 1:
        roles["drafts"] = [make_driver(model, skills=features.skills, **driver_limits, **options("driver"))
                           for model in config.drafts_models(features.drafts)]
    if features.cross_review:
        roles["cross_reviewer"] = make_cross_reviewer(
            config.model_for("steward"), chat=chat_for("steward", stream=features.stream,
                                                        fallbacks=config.fallbacks_for("steward")
                                                        if features.fallback else None))
    roles["skills"] = features.skills
    if features.lessons:
        from . import lessons
        roles["lessons_text"] = lessons.appendix(lessons.load(features.lessons))
    return roles
