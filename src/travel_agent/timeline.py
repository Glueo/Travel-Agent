"""Step 5.2: turn a run into group-chat items, live or from a finished run directory.

One translator, two feeders:
  live    server.py installs a live.observe() callback; every event, message and
          artifact file is fed in the moment it exists.
  replay  `replay(run_dir)` re-feeds a finished (or half-finished) run in the same
          order, from events.jsonl plus the files written next to each event.

Output is a list of operations the page applies in order:
  {"op": "add", "item": {...}}                      a new chat item
  {"op": "update", "seq": n, "fields": {...}}       e.g. a tool call got its result
  {"op": "typing", "role": r, "text": "..."}         stage 7.3: live preview of streamed text

Item fields: seq, kind, role, text, mentions (roles @-ed), detail (expandable
sections: label + type json/text/markdown + body), status, stage, time.
Nothing here decides anything about the plan; it only describes what happened.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
import re
from typing import Any

from .feedback import CHECK_TITLES

ROLE_NAMES = {"user": "你", "steward": "管家", "guide": "导游", "driver": "司机", "planner": "规划师",
              "checker": "核查", "system": "系统"}
STATUS_TEXT = {"passed": "通过", "exhausted": "修复次数用完仍未通过", "invalid": "可见检查全过但未通过隐藏约束",
               "failed": "没有产出可用行程", "cancelled": "已取消", "error": "运行出错", "running": "运行中"}
MAX_TOOL_TEXT = 20000
MAX_SAY_CHARS = 400


def _json(text: str) -> Any:
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        return None


def _version(name: str) -> int | None:
    match = re.search(r"v(\d+)\.json$", name)
    return int(match.group(1)) if match else None


def _names(items: list[dict[str, Any]], limit: int = 6) -> str:
    names = [str(item.get("name")) for item in items if isinstance(item, dict)]
    shown = "、".join(names[:limit])
    return shown + (f" 等 {len(names)} 个" if len(names) > limit else "")


def _role_of_stage(stage: str) -> str:
    for role in ("steward", "guide", "driver", "planner"):
        if stage.endswith(role):
            return role
    return "planner"  # single mode: planner / repair_1


def summarize_report(report: dict[str, Any]) -> tuple[bool, str]:
    """One line about a validation report, in Chinese."""
    if report.get("status") != "ok":
        return False, f"核查程序没能跑完：{report.get('status')} {report.get('error') or ''}".strip()
    parts = []
    preflight, schema = report.get("preflight", {}), report.get("schema", {})
    parts.append("格式 ✓" if preflight.get("passed") and schema.get("passed") else "格式 ✗")
    checks = report.get("commonsense", [])
    failed = [CHECK_TITLES.get(check.get("name"), check.get("name")) for check in checks if not check.get("passed")]
    parts.append(f"常识八项 {len(checks) - len(failed)}/{len(checks)}" + (f"（未过：{'、'.join(failed)}）" if failed else ""))
    hard = report.get("hard_constraints", {})
    if hard.get("status") == "evaluated":
        results = hard.get("results", [])
        parts.append(f"隐藏约束 {sum(bool(r) for r in results)}/{hard.get('count', len(results))}")
    elif hard.get("reason") == "no benchmark constraints supplied" or report.get("free_request"):
        parts.append("隐藏约束：无（自由输入的需求）")
    else:
        parts.append("隐藏约束：未评估")
    passed = bool(report.get("passed"))
    return passed, ("✅ 通过：" if passed else "❌ 未通过：") + "，".join(parts)


STAGE9_EVENTS = {
    "freshness_held": lambda d: f"（新鲜度闸门）{ROLE_NAMES.get(d.get('role'), d.get('role'))}的 {d.get('tool')} "
                                f"被拦下：开始发言后群里多了 {d.get('unseen')} 条新消息",
    "hold_woken": lambda d: f"（等待结束）叫醒{ROLE_NAMES.get(d.get('role'), d.get('role'))}：{d.get('next_step')}",
    "session_sealed": lambda d: f"（会话封存）{ROLE_NAMES.get(d.get('role'), d.get('role'))}的对话过长已封存，"
                                f"下次从第 {d.get('generation')} 段开始",
    "watchdog_stop": lambda d: f"（看门狗）{ROLE_NAMES.get(d.get('role'), d.get('role'))}这次发言超过 "
                               f"{d.get('seconds')} 秒，已停下，稍后重试",
    "injected": lambda d: f"（中途插入）把新消息 {d.get('seqs')} 告诉了正在工作的"
                          f"{ROLE_NAMES.get(d.get('role'), d.get('role'))}",
    "role_stopped": lambda d: f"（停止）用户停下了{ROLE_NAMES.get(d.get('role'), d.get('role'))}当前的发言",
}


class Timeline:
    def __init__(self) -> None:
        self.seq = 0
        self.stage: str | None = None
        self.role: str | None = None
        self.mode: str | None = None
        self.tool_items: dict[str, int] = {}
        self.loop_seen: dict[str, int] = {}  # messages seen in the current loop, per stage
        self.report_text: str | None = None
        self.itinerary: str | None = None
        self._pending_system: str | None = None
        self._outer: list[tuple[str | None, str | None]] = []  # stages that called a nested one (6.2 ask)
        self.preview = ""  # stage 7.3: text streamed so far in the current reply

    # -- helpers ---------------------------------------------------------------
    def _add(self, out: list, kind: str, role: str, text: str, *, mentions=(), detail=(), status=None,
             time=None, tag=None) -> int:
        self.seq += 1
        item = {"seq": self.seq, "kind": kind, "role": role, "name": ROLE_NAMES.get(role, role), "text": text,
                "mentions": list(mentions), "detail": [d for d in detail if d is not None],
                "status": status, "stage": self.stage, "time": time}
        if tag:  # group-chat message type (ask, plan, vote, budget, refused…) for the page to badge
            item["tag"] = tag
        out.append({"op": "add", "item": item})
        return self.seq

    @staticmethod
    def _section(label: str, body: Any, kind: str = "json") -> dict[str, Any]:
        return {"label": label, "type": kind, "body": body}

    # -- entry point -----------------------------------------------------------
    def feed(self, kind: str, data: dict[str, Any]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        handler = getattr(self, f"_on_{kind}", None)
        if handler is not None:
            handler(data, out)
        return out

    def _on_run_created(self, data, out):
        self.mode = data.get("mode")

    def _on_event(self, data, out):
        event, payload, time = data.get("event", ""), data.get("data") or {}, data.get("time")
        if event == "chat_message":  # stage 8: the group chat's own posts (replies show up as messages)
            self._on_chat_message(payload, out, time)
        elif event.startswith("mailbox_"):
            pass  # queue bookkeeping: in events.jsonl for replaying, too noisy for the chat view
        elif event in STAGE9_EVENTS:  # stage 9: what the room did behind the scenes, as small notes
            if event.startswith("hold_"):  # waiting and waking are bookkeeping: a quiet line
                self._add(out, "stage_end", payload.get("role") or "system", STAGE9_EVENTS[event](payload), time=time)
            else:
                self._add(out, "system", "system", STAGE9_EVENTS[event](payload), status="warning", time=time)
        elif event.endswith("_started") and event != "validation_started":
            if event.startswith("ask_") and self.stage:  # a question asked from inside the driver's loop
                self._outer.append((self.stage, self.role))
            self.stage = event[: -len("_started")]
            self.role = payload.get("role") or _role_of_stage(self.stage)
            self.loop_seen[self.stage] = 0
            if event == "turn_started":  # stage 8: turns of different roles run side by side
                self.loop_seen[self.role] = 0
            repair = self.stage.startswith("repair")
            base = payload.get("base_version")
            text = (f"开始修复（基于第 {base} 版）" if repair and base else "开始工作")
            if payload.get("model"):
                text += f" · 模型 {payload['model']}"
            self._add(out, "stage", self.role, text, time=time)
        elif event.endswith("_completed") and event != "validation_completed":
            stage = event[: -len("_completed")]
            role = payload.get("role") or (_role_of_stage(stage) if self.stage != stage else self.role)
            tokens = payload.get("total_tokens")
            text = (f"本轮结束：{payload.get('status')} · 模型 {payload.get('model_calls', 0)} 次 · "
                    f"工具 {payload.get('tool_calls', 0)} 次" + (f" · {tokens} token" if tokens else ""))
            self._add(out, "stage_end", role, text, status=payload.get("status"), time=time)
            if stage.startswith("ask_") and self._outer:
                self.stage, self.role = self._outer.pop()
        elif event == "ask":
            target = payload.get("to")
            self._add(out, "say", "driver", f"@{ROLE_NAMES.get(target, target)} {payload.get('question')}",
                      mentions=[target], time=time)
        elif event == "ask_answered":
            added = payload.get("added") or 0
            text = f"@司机 {payload.get('answer')}" + (f"（补充了 {added} 个候选，已并入候选清单）" if added else "")
            self._add(out, "say", payload.get("role") or "guide", text, mentions=["driver"], time=time)
        elif event == "self_check":
            passed, problems = payload.get("passed"), payload.get("problems", 0)
            text = (f"司机第 {payload.get('number')} 次自查：" + ("没有发现可见问题" if passed else f"发现 {problems} 个问题"))
            self._add(out, "system", "checker", text, status="ok" if passed else "warning", time=time)
        elif event == "ask_team":  # stage 7.1: one question to several roles at once
            targets = payload.get("targets") or []
            names = " ".join(f"@{ROLE_NAMES.get(target, target)}" for target in targets)
            self._add(out, "system", "system", f"司机同时问 {names}（并行，限时回答）：{payload.get('question')}",
                      mentions=targets, time=time)
        elif event == "ask_team_finished":
            status, missing = payload.get("status"), payload.get("missing") or []
            text = (f"这次群问已结束：{status} · 回答了 {len(payload.get('answered') or [])} 位"
                    + (f" · 超时未答：{'、'.join(ROLE_NAMES.get(role, role) for role in missing)}" if missing else ""))
            self._add(out, "system", "system", text, status="ok" if status == "done" else "warning", time=time)
        elif event == "ask_late":
            role = payload.get("role")
            self._add(out, "system", "system", f"{ROLE_NAMES.get(role, role)}的回答来晚了，只记录、不采用",
                      status="warning", time=time)
        elif event == "draft_finished":  # stage 7.2: drafts announced in the order they land
            self._add(out, "system", "system", f"第 {payload.get('draft')} 份草稿完成（{payload.get('status')}，"
                      f"{payload.get('seconds')} 秒）", time=time)
        elif event == "drafts_ballot":
            problems = payload.get("problems") or {}
            listed = "，".join(f"草稿 {key}：{value if value is not None else '无效'} 个问题" for key, value in problems.items())
            self._add(out, "system", "checker", f"按可见检查择优，选中草稿 {payload.get('winner')}（{listed}）",
                      status="ok" if payload.get("winner") else "error", time=time)
        elif event == "cross_review":  # stage 7.6
            verdict = "通过" if payload.get("verdict") == "approve" else "要求修改"
            text = f"交叉审查第 {payload.get('version')} 版：{verdict} · 采纳 {payload.get('kept', 0)} 条"
            if payload.get("dropped"):
                text += f" · 丢弃 {payload['dropped']} 条（没有引用用户原话）"
            self._add(out, "system", "steward", text, status="ok" if not payload.get("kept") else "warning", time=time)
        elif event == "validation_started":
            self.stage = f"check_v{payload.get('version')}"
        elif event == "proposal_rejected":
            self._add(out, "system", "system", f"拒绝过期提案：{payload.get('reason')}", status="error", time=time)
        elif event == "error":
            self._add(out, "system", "system", f"运行出错：{payload.get('type')}: {payload.get('message')}",
                      status="error", time=time)

    CHAT_AUTHORS = {"user": "user", "judge": "checker", "system": "system"}

    def _on_chat_message(self, payload, out, time):
        kind, author = payload.get("kind"), payload.get("author", "system")
        if kind in ("say", "error"):  # the reply itself already appeared as the role's message
            return
        role = self.CHAT_AUTHORS.get(author, author)
        if kind == "hold":  # waiting is bookkeeping, not conversation: a quiet line, not a chat bubble
            self._add(out, "stage_end", role, payload.get("text") or "", time=time)
            return
        status = {"judge": "ok" if "判定通过" in (payload.get("text") or "") else "warning",
                  "refused": "warning", "nudge": "warning",
                  # stage 9: routing hints, the pre-judge gate and review, a held ball
                  "hint": "warning", "gate": "warning",
                  "review": "ok" if "通过" in (payload.get("text") or "") else "warning"}.get(kind)
        mentions = payload.get("targets") or []
        self._add(out, "say" if role in ("steward", "guide", "driver", "user") else "system", role,
                  payload.get("text") or "", mentions=mentions, status=status, time=time, tag=kind)

    def _on_context(self, data, out):  # stage 7.4: the context window was folded or restarted
        before, after = data.get("before") or {}, data.get("after") or {}
        action = data.get("action", "")
        what = {"compress": "压缩了旧的工具结果", "handoff": "换成新一段会话（只带交接包）",
                "compress+handoff": "压缩后仍然太满，换成新一段会话"}.get(action, action)
        text = (f"上下文用了 {round((before.get('fill') or 0) * 100)}%，{what}"
                f" → {round((after.get('fill') or 0) * 100)}%（第 {after.get('session', 1)} 段）")
        self._add(out, "system", data.get("role") or self.role or "system", text, status="warning")

    def _on_delta(self, data, out):  # stage 7.3: streamed text, shown as a live preview only
        role = data.get("role") or self.role or "planner"
        text = data.get("text")
        self.preview = "" if text is None else (getattr(self, "preview", "") + text)
        out.append({"op": "typing", "role": role, "text": self.preview[-120:]})

    def _on_message(self, data, out):
        role, message = data.get("role") or self.role or "planner", data.get("message") or {}
        self.preview = ""
        stage = role if self.mode == "chat" else (self.stage or role)
        index = self.loop_seen.get(stage, 0)
        self.loop_seen[stage] = index + 1
        kind = message.get("role")
        if kind == "system":
            self._pending_system = message.get("content")
            return
        if kind == "user" and index <= 1:
            detail = [self._section("任务（程序发给模型的第一条消息）", message.get("content"), "text")]
            if self._pending_system:
                detail.append(self._section("系统提示词", self._pending_system, "text"))
                self._pending_system = None
            self._add(out, "task", role, "收到任务", detail=detail)
            return
        if kind == "user":
            self._add(out, "system", "system", f"{ROLE_NAMES.get(role, role)}的最终回答格式不对，程序要求重答",
                      detail=[self._section("程序的提醒", message.get("content"), "text")], status="warning")
            return
        if kind == "assistant":
            text = (message.get("content") or "").strip()
            reasoning = (message.get("reasoning_content") or "").strip()
            calls = message.get("tool_calls") or []
            if text or reasoning:
                detail = [self._section("思考过程", reasoning, "text")] if reasoning else []
                if len(text) > MAX_SAY_CHARS:
                    detail.insert(0, self._section("完整发言", text, "text"))
                    text = text[:MAX_SAY_CHARS].rstrip() + " …（较长，完整内容可展开）"
                self._add(out, "say" if text else "think", role, text or "（思考中…）", detail=detail)
            for call in calls:
                function = call.get("function") or {}
                arguments = function.get("arguments")
                parsed = _json(arguments) if isinstance(arguments, str) else arguments
                self.tool_items[call.get("id")] = self._add(
                    out, "tool", role, function.get("name") or "?", status="pending",
                    detail=[self._section("参数", parsed if parsed is not None else arguments)])
            return
        if kind == "tool":
            content = message.get("content") or ""
            parsed = _json(content)
            status = parsed.get("status") if isinstance(parsed, dict) else None
            body = parsed if parsed is not None else content[:MAX_TOOL_TEXT]
            seq = self.tool_items.pop(message.get("tool_call_id"), None)
            section = self._section("结果", body, "json" if parsed is not None else "text")
            if seq is None:
                self._add(out, "tool", role, "工具结果", status=status or "ok", detail=[section])
            else:
                out.append({"op": "update", "seq": seq, "fields": {"status": status or "ok"}, "append": [section]})

    def _on_loop_finished(self, data, out):
        role, status = data.get("role") or self.role, data.get("status")
        if status != "completed":
            self._add(out, "say", role, f"我没能完成这一步（{status}）：{data.get('error') or '没有可用输出'}",
                      status="error", detail=[self._section("最后的回答", data.get("text"), "text")]
                      if data.get("text") else [])

    def _on_file(self, data, out):
        name, text = data.get("name", ""), data.get("text", "")
        value = _json(text) if name.endswith(".json") else None
        if name == "planner/input.json" and isinstance(value, dict):
            basics = (f"{value.get('start_city')} → {value.get('target_city')} · {value.get('days')} 天 · "
                      f"{value.get('people_number')} 人")
            self._add(out, "user", "user", value.get("nature_language") or "", mentions=["steward"]
                      if self.mode in ("team", "collab") else ["planner"],
                      detail=[self._section(f"基本信息（{basics}）", value)])
        elif name == "card.json" and isinstance(value, dict):
            card = value.get("card", {})
            hard = card.get("hard", {})
            bits = [f"{card.get('start_city')}→{card.get('target_city')}，{card.get('days')} 天 {card.get('people_number')} 人"]
            if hard.get("budget"):
                bits.append(f"预算 {hard['budget']:g} 元")
            for key, label in (("must_visit", "必去"), ("attraction_types", "景点类型"), ("must_eat", "必吃"),
                               ("cuisines", "菜系"), ("hotel_features", "住宿要求"), ("other", "其他")):
                if hard.get(key):
                    bits.append(f"{label}：{'、'.join(hard[key])}")
            for key, label in (("intercity_transport", "城际"), ("innercity_transport", "市内")):
                if hard.get(key):
                    bits.append(f"{label}交通：{hard[key]}")
            text_ = "需求卡整理好了：" + "；".join(bits) + "。@导游 请按这张卡找候选。"
            if value.get("corrected"):
                text_ += "（程序按数据集修正了：" + "；".join(value["corrected"]) + "）"
            self._add(out, "say", "steward", text_, mentions=["guide"], detail=[self._section("需求卡", value)])
        elif name.startswith("candidates/") and isinstance(value, dict):
            cands = value.get("candidates", {})
            number = _version(name)
            lines = [f"候选清单{'（第 %d 版）' % number if number and number > 1 else ''}：",
                     f"景点 {_names(cands.get('attractions', []))}；",
                     f"餐厅 {_names(cands.get('restaurants', []))}；",
                     f"住宿 {_names(cands.get('hotels', [])) or '无'}。"]
            if value.get("dropped"):
                lines.append(f"程序删掉了 {len(value['dropped'])} 个查不到出处的候选。")
            lines.append("@司机 请按这些排行程。")
            detail = [self._section("候选清单", cands)]
            if cands.get("notes"):
                detail.insert(0, self._section("导游的备注", cands["notes"], "text"))
            if value.get("dropped"):
                detail.append(self._section("被删掉的候选", value["dropped"]))
            self._add(out, "say", "guide", "".join(lines[:4]) + " " + " ".join(lines[4:]), mentions=["driver"],
                      detail=detail)
        elif name.startswith("plans/") and isinstance(value, dict):
            number = _version(name)
            role = self.role if self.role in ("driver", "planner") else ("driver" if self.mode in ("team", "collab") else "planner")
            days = value.get("itinerary") if isinstance(value.get("itinerary"), list) else []
            count = sum(len(day.get("activities", [])) for day in days if isinstance(day, dict))
            self._add(out, "say", role, f"第 {number} 版行程排好了：{len(days)} 天，共 {count} 个活动。@核查 请检查。",
                      mentions=["checker"], detail=[self._section(f"行程 v{number:03d}", value)])
        elif name.startswith("reports/") and isinstance(value, dict):
            passed, line = summarize_report(value)
            self._add(out, "check", "checker", f"第 {_version(name)} 版 {line}", status="passed" if passed else "failed",
                      detail=[self._section("完整核查报告", value)])
        elif name.startswith("issues/") and isinstance(value, list) and value:
            owners = []
            for issue in value:
                if issue.get("owner") not in owners:
                    owners.append(issue.get("owner"))
            ats = " ".join(f"@{ROLE_NAMES.get(owner, owner)}" for owner in owners)
            listed = "；".join(f"[{ROLE_NAMES.get(i.get('owner'), i.get('owner'))}] {i.get('text')}" for i in value[:3])
            more = f" 等 {len(value)} 个" if len(value) > 3 else ""
            self._add(out, "say", "checker", f"发现 {len(value)} 个问题{more}：{listed} {ats} 请修复。",
                      mentions=owners, detail=[self._section("问题清单", value)])
        elif name.startswith("feedback/") and isinstance(value, dict):
            problems = value.get("problems", [])
            self._add(out, "say", "checker", f"发现 {len(problems)} 个问题，@规划师 请修复。", mentions=["planner"],
                      detail=[self._section(f"问题清单（{value.get('label')}）", problems)])
        elif name == "itinerary.md":
            self.itinerary = text
        elif name == "report.md":
            self.report_text = text

    def _on_finished(self, data, out):
        manifest = data.get("manifest") or {}
        status, summary = manifest.get("status"), manifest.get("summary") or {}
        bits = [f"状态：{STATUS_TEXT.get(status, status)}"]
        if summary.get("repairs_used") is not None:
            bits.append(f"修复 {summary['repairs_used']} 次")
        bits.append(f"模型 {summary.get('model_calls', 0)} 次 · 工具 {summary.get('tool_calls', 0)} 次")
        if summary.get("total_tokens"):
            bits.append(f"{summary['total_tokens']} token")
        if summary.get("elapsed_seconds") is not None:
            bits.append(f"{summary['elapsed_seconds']:.0f} 秒")
        if summary.get("error"):
            bits.append(f"原因：{summary['error']}")
        detail = []
        if self.itinerary:
            detail.append(self._section("中文行程表", self.itinerary, "markdown"))
        if self.report_text:
            detail.append(self._section("运行报告 report.md", self.report_text, "markdown"))
        detail.append(self._section("manifest.json", manifest))
        self.stage = None
        self._add(out, "final", "system", " · ".join(bits), status=status, detail=detail,
                  time=manifest.get("finished_at"))


# -- replay ------------------------------------------------------------------------

def _read(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return None


def replay(run_dir: Path) -> list[dict[str, Any]]:
    """Feed a run directory through Timeline in the order the live run would have."""
    run_dir = Path(run_dir)
    timeline, ops = Timeline(), []
    manifest = _json(_read(run_dir / "manifest.json") or "") or {}

    def file(name: str) -> None:
        text = _read(run_dir / name)
        if text is not None:
            ops.extend(timeline.feed("file", {"name": name, "text": text}))

    def event(record: dict[str, Any]) -> None:
        ops.extend(timeline.feed("event", record))

    ops.extend(timeline.feed("run_created", {"mode": manifest.get("mode")}))
    file("planner/input.json")
    events = [_json(line) for line in (_read(run_dir / "events.jsonl") or "").splitlines() if line.strip()]
    candidate_number = 0
    for record in events:
        if not isinstance(record, dict):
            continue
        name, data = record.get("event", ""), record.get("data") or {}
        if name == "validation_started":
            file(f"plans/v{data.get('version', 0):03d}.json")
            event(record)
        elif name == "validation_completed":
            version = data.get("version", 0)
            file(f"reports/v{version:03d}.json")
            file(f"issues/v{version:03d}.json")
            event(record)
            file(f"feedback/v{version:03d}.json")
        elif name.endswith("_started"):
            event(record)
            stage = name[: -len("_started")]
            role = data.get("role") or _role_of_stage(stage)
            if name == "turn_started":  # stage 8: turns/NNN-role/
                stage = f"turns/{data.get('turn', 0):03d}-{role}"
            for message in _json(_read(run_dir / stage / "messages.json") or "") or []:
                ops.extend(timeline.feed("message", {"role": role, "message": message}))
            result = _json(_read(run_dir / stage / "result.json") or "")
            if isinstance(result, dict):
                ops.extend(timeline.feed("loop_finished", {"role": role, "status": result.get("status"),
                                                           "text": result.get("text"), "error": result.get("error")}))
        elif name.endswith("_completed"):
            event(record)
            stage = name[: -len("_completed")]
            if stage == "steward":
                file("card.json")
            elif _role_of_stage(stage) == "guide" and not stage.startswith("ask_"):
                candidate_number += 1
                file(f"candidates/v{candidate_number:03d}.json")
        elif name == "candidates_dropped":
            continue  # already part of the candidates file
        else:
            event(record)
    file("itinerary.md")
    file("report.md")
    if manifest.get("status") not in (None, "running"):
        ops.extend(timeline.feed("finished", {"manifest": manifest}))
    return ops


STALE_SECONDS = 30 * 60  # no new event for this long: the run is not really running any more


def list_runs(runs_dir: Path, limit: int = 200) -> list[dict[str, Any]]:
    """Newest first: what the sidebar shows for each run directory."""
    rows = []
    for path in sorted(Path(runs_dir).glob("*/manifest.json"), reverse=True)[:limit]:
        manifest = _json(_read(path) or "") or {}
        request = _json(_read(path.parent / "planner/input.json") or "") or {}
        summary = manifest.get("summary") or {}
        status = manifest.get("status")
        if status == "running":  # a run whose process died stays "running" on disk; call it interrupted
            events = path.parent / "events.jsonl"
            last = (events if events.exists() else path).stat().st_mtime
            if time.time() - last > STALE_SECONDS:
                status = "interrupted"
        rows.append({"run_id": path.parent.name, "mode": manifest.get("mode"), "status": status,
                     "started_at": manifest.get("started_at"), "uid": request.get("uid") or summary.get("uid"),
                     "request": request.get("nature_language"), "target_city": request.get("target_city"),
                     "days": request.get("days"), "plan_passed": summary.get("plan_passed")})
    return rows
