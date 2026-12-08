"""Stage 8: find the @-mentions in a role's reply (Cat Café a2a-mentions.ts, simplified).

The first kind of @ in the group chat: a role ends its reply with a line such as

    @导游 第 2 天晚上缺一家 17:00 后营业的餐厅，请补两家

and the scheduler turns that line into a work item for the guide. Rules copied from
Cat Café, because each one fixed a real misfire there:

  - code blocks are removed first: a plan's JSON or a quoted example must not route
  - only a mention at the START of a line counts (after optional spaces or "- ");
    "上次 @导游 说过……" in the middle of a sentence is talk about someone, not a call
  - one line may call several roles: "@导游 @管家 请两位都看一下"
  - a role mentioning itself is ignored; unknown names are ignored
  - the text after the mentions on that line is kept as the reason for the call
"""

from __future__ import annotations

import re
from dataclasses import dataclass

ROLES = ("steward", "guide", "driver")
ALIASES: dict[str, str] = {
    "管家": "steward", "steward": "steward",
    "导游": "guide", "guide": "guide",
    "司机": "driver", "driver": "driver",
}
EVERYONE = ("所有人", "全体", "all", "everyone")
ROLE_NAMES = {"steward": "管家", "guide": "导游", "driver": "司机"}

_FENCE = re.compile(r"```.*?(?:```|\Z)", re.S)
_INLINE_CODE = re.compile(r"`[^`\n]*`")
_LEAD = re.compile(r"^\s*(?:(?:[-*+>]|\d+[.)、])\s*)?")
_MENTION = re.compile(r"@\s*([A-Za-z]+|[一-鿿]{2,3})")


@dataclass(frozen=True)
class Mention:
    target: str          # steward / guide / driver
    reason: str          # the rest of the line, e.g. "请补两家餐厅"
    line: int            # 1-based line number in the reply (after code blocks were blanked)


def strip_code(text: str) -> str:
    """Blank out fenced and inline code, keeping line numbers stable."""
    def blank(match: re.Match[str]) -> str:
        return "\n" * match.group(0).count("\n")
    return _INLINE_CODE.sub("", _FENCE.sub(blank, text or ""))


def _resolve(name: str) -> list[str] | None:
    key = name.strip().lower()
    if key in ALIASES:
        return [ALIASES[key]]
    if key in EVERYONE:
        return list(ROLES)
    # "@导游请" : a Chinese name glued to the next word; try the 2-character prefix
    if len(name) == 3 and name[:2] in ALIASES:
        return [ALIASES[name[:2]]]
    if len(name) == 3 and name[:2] in EVERYONE:
        return list(ROLES)
    return None


def parse_mentions(text: str | None, *, author: str | None = None) -> list[Mention]:
    """Every role called at the start of a line, in order, each once (first line wins)."""
    found: dict[str, Mention] = {}
    for number, raw in enumerate(strip_code(text or "").splitlines(), 1):
        line = _LEAD.sub("", raw, count=1)
        position, targets = 0, []
        while True:  # consecutive mentions at the start of the line: "@导游 @管家 ……"
            match = _MENTION.match(line, position)
            if match is None:
                break
            resolved = _resolve(match.group(1))
            if resolved is None:
                break
            targets += resolved
            position = match.end()
            while position < len(line) and line[position] in " ,，、和及":
                position += 1
        reason = line[position:].strip(" ：:，,")
        for target in targets:
            if target != author and target not in found:
                found[target] = Mention(target, reason, number)
    return list(found.values())


# -- Cat Café #417 / #1062: an @ in the middle of a line that reads like a hand-off --------
# "这个交给 @导游 处理" does not route (only line starts do), but the writer clearly meant to
# call someone. Cat Café detects an action word right before or after the @ and posts a hint
# ("put the @ at the start of its own line"); it never routes on it.
_BEFORE_HANDOFF = re.compile(r"(?:交接给?|转给|交给|(?<![邀申敬])请|帮|麻烦|让)\s*$")
_AFTER_HANDOFF = re.compile(r"^\s*(?:(?:确认|处理|来处理|来看|核对|补充?|查一?下|改一?下)(?![过了完好掉])"
                            r"|看一?下|帮忙|请(?![教示假求问]))")
_ANY_MENTION = re.compile(r"@\s*([A-Za-z]+|[一-鿿]{2,3})")


def inline_handoffs(text: str | None, *, author: str | None = None,
                    routed: set[str] | frozenset[str] = frozenset()) -> list[str]:
    """Roles called mid-line with a hand-off word, not routed at a line start: candidates for a hint."""
    found: list[str] = []
    for raw in strip_code(text or "").splitlines():
        if raw.lstrip().startswith(">"):  # a quote is someone else's words
            continue
        line = _LEAD.sub("", raw, count=1)
        for match in _ANY_MENTION.finditer(line):
            if match.start() == 0:
                continue  # a line-start mention is parse_mentions' business
            name = match.group(1)
            resolved = _resolve(name)
            if not resolved or len(resolved) != 1:
                continue
            target = resolved[0]
            if target == author or target in routed or target in found:
                continue
            # for a 3-character match like "导游请", the glued character belongs to the text after
            consumed = 2 if len(name) == 3 and name.lower() not in ALIASES else len(name)
            after = line[match.start(1) + consumed:]
            before = line[:match.start()]
            if _BEFORE_HANDOFF.search(before) or _AFTER_HANDOFF.match(after):
                found.append(target)
    return found
