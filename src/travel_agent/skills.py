"""Stage 7.5: Skills with progressive disclosure (Cat Café lesson 00 step 3, lessons 03 and 10).

Cat Café does not paste every rule into every prompt. Each skill is a SKILL.md whose
frontmatter carries a one-line description and trigger words; the cat first sees only
that index, and loads the full text when the task needs it ("渐进式披露：别一次给太多").
The description works as a routing signal (lesson 09, Layer 0), not as marketing.

Here the skills are the five rule sections of prompts/planner.md (structure, time,
places and transport, money, hotel). They are cut out of that one file at run time,
so there is a single source of truth: editing planner.md edits the skills.

In skills mode the driver's prompt keeps its role, its bottom lines, the always-needed
"整体结构" and the output format, plus an index of the other skills; it reads a skill
with the `load_skill` tool. Off by default, so the single agent and Workflow keep their prompts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .prompts import load_prompt

SKILL_TOOL = {
    "name": "load_skill",
    "description": "读取一条规则技能的全文。排行程、自查或修改涉及某类规则前先读对应技能；同一技能读一次即可。",
    "inputSchema": {"type": "object", "properties": {
        "name": {"type": "string", "description": "技能名，见系统说明里的技能目录"},
    }, "required": ["name"]},
    "paging": False,
}

# heading in planner.md -> (skill name, description used as the routing signal, triggers)
CATALOG = {
    "整体结构": ("structure", "行程骨架：首尾城际交通、天数编号、活动按时间排序", ("结构", "天数", "顺序")),
    "时间": ("time", "时间格式、营业时间、三餐时段、交通衔接与返程时间", ("时间", "营业", "早餐", "午餐", "晚餐")),
    "地点与交通": ("transport", "goto 结果怎么照抄、起终点怎么定、酒店早餐、不能重复", ("goto", "交通", "地铁", "打车")),
    "金额": ("money", "price/cost/tickets/rooms 的算法和预算总和", ("价格", "费用", "预算", "门票", "房间")),
    "住宿": ("hotel", "每晚住宿放在哪、入住时间怎么写", ("酒店", "住宿", "入住")),
}
ALWAYS_LOADED = ("structure",)


@dataclass(frozen=True)
class Skill:
    name: str
    title: str
    description: str
    triggers: tuple[str, ...]
    body: str


def load_skills() -> dict[str, Skill]:
    planner = load_prompt("planner")
    rules = planner[planner.index("# 规则"):planner.index("# 输出格式")]
    skills: dict[str, Skill] = {}
    for block in rules.split("\n## ")[1:]:
        title, _, body = block.partition("\n")
        title = title.strip()
        if title not in CATALOG:
            raise ValueError(f"planner.md has a rule section {title!r} that is not in skills.CATALOG")
        name, description, triggers = CATALOG[title]
        skills[name] = Skill(name, title, description, triggers, f"## {title}\n{body.strip()}")
    missing = sorted({entry[0] for entry in CATALOG.values()} - set(skills))
    if missing:
        raise ValueError(f"planner.md lost the rule sections for skills {missing}")
    return skills


def driver_prompt_with_skills() -> str:
    """Role + bottom lines + always-loaded skills + the skill index + output format."""
    skills = load_skills()
    planner = load_prompt("planner")
    always = "\n\n".join(skills[name].body for name in ALWAYS_LOADED)
    index = [f"- {skill.name}：{skill.description}（{'、'.join(skill.triggers)}）"
             for skill in skills.values() if skill.name not in ALWAYS_LOADED]
    return "\n\n".join([
        load_prompt("driver"),
        "# 规则\n\n" + always,
        "# 规则技能目录（按需加载）\n\n其余规则拆成了下面几条技能，只给了一句话简介。"
        "排行程、自查或修改涉及哪一类，就先用 load_skill 读那一条的全文再动手；不要凭印象猜规则。\n\n" + "\n".join(index),
        planner[planner.index("# 输出格式"):],
    ])


class SkillDesk:
    """Wraps a tool service and adds `load_skill` (same catalog/call interface)."""

    def __init__(self, base: Any, skills: dict[str, Skill] | None = None):
        self.base = base
        self.role = getattr(base, "role", "driver")
        self.skills = skills or load_skills()
        self.loaded: list[str] = []

    def catalog(self) -> dict[str, Any]:
        result = self.base.catalog()
        if result.get("status") != "ok":
            return result
        return {**result, "tools": [*result["tools"], SKILL_TOOL]}

    def call(self, name: str, arguments: dict, **paging: Any) -> dict[str, Any]:
        if name != "load_skill":
            return self.base.call(name, arguments, **paging)
        wanted = arguments.get("name")
        skill = self.skills.get(wanted) or next(
            (item for item in self.skills.values() if item.title == wanted), None)
        if skill is None:
            return {"status": "not_found", "error": f"没有技能 {wanted!r}；可用：{', '.join(self.skills)}"}
        self.loaded.append(skill.name)
        return {"status": "ok", "skill": skill.name, "text": skill.body}
