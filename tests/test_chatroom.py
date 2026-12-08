"""Stage 8: the peer group chat (mentions, mailbox, callbacks, run_chat) with scripted roles."""

import json
import random
import threading
import time
from pathlib import Path

import pytest

from travel_agent.callbacks import AskBook, CallbackHub, ChatDesk, Invocation
from travel_agent.chatroom import ChatSettings, chat_prompt, render_chat_task, run_chat
from travel_agent.config import Config
from travel_agent.contracts import AgentResult, AgentTask
from travel_agent.mailbox import MailLimits, Mailbox
from travel_agent.mentions import inline_handoffs, parse_mentions

from test_team import CARD, CASE, REQUEST, failing, ok_report, plan


# -- mentions ------------------------------------------------------------------------

def targets(text, author=None):
    return [(item.target, item.reason) for item in parse_mentions(text, author=author)]


def test_only_line_start_mentions_count_and_code_is_ignored():
    text = "我查好了。上次 @导游 说过西湖要早去\n```\n@司机 这是代码块里的例子\n```\n`@管家` 行内代码\n@司机 请排第 1 天"
    assert targets(text) == [("driver", "请排第 1 天")]


def test_one_line_may_call_several_roles_and_aliases_work():
    assert targets("- @导游 @steward 请两位都看一下") == [("guide", "请两位都看一下"), ("steward", "请两位都看一下")]
    assert targets("@导游请补两家餐厅") == [("guide", "补两家餐厅")] or targets("@导游请补两家餐厅")[0][0] == "guide"
    assert {target for target, _ in targets("@所有人 第 2 版好了")} == {"steward", "guide", "driver"}


def test_self_mentions_and_unknown_names_are_ignored():
    assert targets("@司机 我自己来\n@老板 你好", author="driver") == []


# -- mailbox -------------------------------------------------------------------------

def test_duplicate_pushes_are_refused_and_mentions_merge():
    box = Mailbox()
    first = box.enqueue("guide", "driver", "mention", "补餐厅", dedupe=("a2a", "guide", "inv-1"))
    again = box.enqueue("guide", "driver", "mention", "补餐厅", dedupe=("a2a", "guide", "inv-1"))
    merged = box.enqueue("guide", "steward", "mention", "顺便看下酒店", dedupe=("a2a", "guide", "inv-2"))
    assert first.added and not again.added and again.reason == "duplicate"
    assert merged.added and merged.merged and merged.envelope == first.envelope
    batch = box.take("guide")
    assert len(batch) == 1 and batch[0].merged == ["steward：顺便看下酒店"] and box.turns["guide"] == 1


def test_queue_cap_role_limit_and_hop_limit():
    box = Mailbox(MailLimits(max_hops=3, max_turns_per_role=1, max_pending=2))
    assert box.enqueue("guide", "system", "vote", "a", dedupe=1).added
    assert box.enqueue("guide", "system", "nudge", "b", dedupe=2).added
    assert box.enqueue("guide", "system", "judge", "c", dedupe=3).reason == "full"
    box.take("guide")
    assert box.enqueue("guide", "system", "vote", "d", dedupe=4).reason == "role_limit"
    for number in range(3):
        assert box.enqueue("driver" if number % 2 else "steward", "guide", "ask", "q", dedupe=(10, number)).added
    assert box.enqueue("steward", "driver", "ask", "q", dedupe=20).reason == "depth_limit"


def test_pingpong_warns_at_two_and_blocks_at_four_unless_real_work_happens():
    box = Mailbox()
    results = [box.enqueue("guide" if n % 2 == 0 else "driver", "driver" if n % 2 == 0 else "guide",
                           "mention", "你看", dedupe=n) for n in range(4)]
    assert [r.warn_pingpong for r in results[:3]] == [False, True, True]
    assert results[3].reason == "pingpong_terminated" and box.pingpong_blocks == 1
    box.note_work("guide")
    assert box.enqueue("guide", "driver", "mention", "新进展", dedupe=99).added


def test_ready_order_is_fixed_and_busy_roles_wait():
    box = Mailbox()
    for role in ("driver", "steward", "guide"):
        box.enqueue(role, "user", "opening", "开始")
    assert box.ready() == ["steward", "guide", "driver"]
    assert box.ready({"guide"}) == ["steward", "driver"]
    assert len(box.close()) == 3 and box.enqueue("guide", "user", "opening", "x").reason == "closed"


# -- callbacks -----------------------------------------------------------------------

class NullRoom:
    def __getattr__(self, name):
        return lambda *args, **kwargs: {"status": "ok", "called": name}


def test_revoked_credentials_are_refused_and_roles_keep_their_own_tools():
    hub = CallbackHub(NullRoom())
    turn = hub.issue("guide")
    assert hub.call(turn.id, turn.token, "propose_plan", {"plan": {"itinerary": []}})["called"] == "tool_propose"
    assert hub.call(turn.id, "wrong", "vote", {"version": 1, "decision": "agree"})["status"] == "forbidden"
    assert hub.call(turn.id, turn.token, "write_card", {"card": {}})["status"] == "forbidden"  # steward only
    hub.revoke(turn)
    assert "stale_invocation" in hub.call(turn.id, turn.token, "vote", {"version": 1, "decision": "agree"})["error"]
    assert hub.refused == 2


def test_ask_rules_chain_depth_loops_idempotency_and_limit():
    book = AskBook(timeout=10, max_per_role=2)
    driver = Invocation("i1", "t", "driver")
    assert book.check(driver, ["driver"]) == "不能问自己"
    first, new = book.open(driver, ["guide"], "晚上营业的餐厅？")
    again, new_again = book.open(driver, ["guide"], "晚上 营业的餐厅")
    assert new and not new_again and again.id == first.id
    guide_answering = Invocation("i2", "t", "guide", chain=("driver",))
    assert "不要反问" in book.check(guide_answering, ["driver"])
    assert book.check(guide_answering, ["steward"]) is None
    steward_answering = Invocation("i3", "t", "steward", chain=("driver", "guide"))
    assert "不能再往下问" in book.check(steward_answering, ["guide"])
    book.open(driver, ["steward"], "另一个问题")
    assert "用完" in book.check(driver, ["guide"])


def test_ask_state_machine_and_late_answers():
    now = [0.0]
    book = AskBook(timeout=5, clock=lambda: now[0])
    request, _ = book.open(Invocation("i1", "t", "driver"), ["guide", "steward"], "q")
    assert book.record(request.id, "guide", {"text": "a"}) and request.state.status == "partial"
    assert book.due() == []
    now[0] = 6
    assert [item.id for item in book.due()] == [request.id] and request.state.status == "timeout"
    assert not book.record(request.id, "steward", {"text": "late"}) and "steward" in request.state.late
    assert book.due() == []


# -- run_chat with scripted roles -------------------------------------------------------

class Inventory:
    """Fake guide/driver inventory: every query returns the West Lake rows."""

    def __init__(self, role):
        self.role = role

    def catalog(self):
        return {"status": "ok", "tools": [{"name": f"{self.role}_query", "inputSchema": {"type": "object"}}]}

    def call(self, name, arguments, **paging):
        return {"status": "ok", "query_id": "q1", "data": [{"name": "西湖风景名胜区"}, {"name": "楼外楼"}]}


ACTIVE = {"lock": threading.Lock(), "now": {}, "overlap": []}


class ReadsAndRetries:
    """What a model does with a held call: read the previews, then call again."""

    def __init__(self, tools):
        self.tools = tools
        self.held = []

    def __getattr__(self, name):
        return getattr(self.tools, name)

    def call(self, name, arguments, **paging):
        result = self.tools.call(name, arguments, **paging)
        for _ in range(5):  # others may keep talking; each held answer is read before trying again
            if result.get("status") != "held":
                break
            self.held.append(result)
            result = self.tools.call(name, arguments, **paging)
        return result


class ChatRole:
    """One scripted function per turn: (task, tools) -> reply text (None = this turn fails)."""

    def __init__(self, role, *turns, default=None, delay=0.0, retry_held=True):
        self.retry_held = retry_held
        self.model = f"fake-{role}"
        self.role = role
        self.turns = list(turns)
        self.default = default
        self.delay = delay
        self.tasks = []
        self.results = []

    def invoke(self, task, tools, *, cancel):
        with ACTIVE["lock"]:
            key = (id(self), self.role)
            if ACTIVE["now"].get(key):
                ACTIVE["overlap"].append(self.role)
            ACTIVE["now"][key] = True
        try:
            self.tasks.append(task)
            if self.delay:
                cancel.wait(self.delay)
            index = len(self.tasks) - 1
            script = self.turns[index] if index < len(self.turns) else self.default
            desk = ReadsAndRetries(tools) if self.retry_held else tools
            text = script(task, desk, self) if callable(script) else script
            usage = {"model_calls": 1, "tool_calls": 0, "prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10}
            proposal = {"text": text, "output": {"text": text} if text else None, "error": None if text else "x",
                        "trace": [], "messages": []}
            return AgentResult(role=task.role, base_version=task.base_version, proposal=proposal,
                               status="completed" if text else "failed", usage=usage)
        finally:
            with ACTIVE["lock"]:
                ACTIVE["now"][key] = False


def call(tools, role, name, arguments):
    result = tools.call(name, arguments)
    role.results.append((name, result))
    return result


def latest_version(task):
    return (task.materials.get("latest_plan") or {}).get("version")


class Checks:
    def __init__(self, *reports):
        self.reports, self.calls = list(reports), []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        if not kwargs["constraints"]:  # a self check
            return ok_report()
        return self.reports[min(len([c for c in self.calls if c["constraints"]]), len(self.reports)) - 1]


def go(tmp_path, steward, guide, driver, checks, **settings):
    config = Config(tmp_path, tmp_path / "data", tmp_path / "runs", 5.0, "easy", "u1")
    options = {"poll_seconds": 0.01, **settings}
    outcome = run_chat(config, CASE, steward=steward, guide=guide, driver=driver,
                       guide_tools=Inventory("guide"), driver_tools=Inventory("driver"), validate=checks,
                       check_environment=lambda _: {"ready": True}, settings=ChatSettings(**options))
    return outcome, Path(outcome["run_dir"])


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def thread(path):
    return read(path / "chat/thread.json")


def events(path):
    return [json.loads(line) for line in (path / "events.jsonl").read_text(encoding="utf-8").splitlines()]


def steward_opening(task, tools, me):
    call(tools, me, "write_card", {"card": CARD})
    return "需求卡写好了：一定要去西湖。"


def guide_opening(task, tools, me):
    tools.call("guide_query", {})
    call(tools, me, "share_candidates", {
        "attractions": [{"name": "西湖风景名胜区", "query_id": "q1", "info": {}}],
        "restaurants": [{"name": "楼外楼", "query_id": "q1", "info": {}},
                        {"name": "编造的餐厅", "query_id": "q1", "info": {}}]})
    return "候选放进清单了。\n@司机 可以排了"


def agree(task, tools, me):
    version = latest_version(task)
    if version is None:
        return "等司机的提案。"
    call(tools, me, "vote", {"version": version, "decision": "agree", "reason": "可以"})
    return f"第 {version} 版我同意。"


def propose(lunch="楼外楼", tag="v1"):
    def turn(task, tools, me):
        call(tools, me, "check_plan", {"plan": plan(lunch=lunch, tag=tag)})
        call(tools, me, "propose_plan", {"plan": plan(lunch=lunch, tag=tag), "summary": tag})
        return f"提交了 {tag}。"
    return turn


def test_three_roles_discuss_agree_and_only_then_the_judge_runs(tmp_path):
    steward = ChatRole("steward", steward_opening, default=agree, delay=0.03)
    guide = ChatRole("guide", guide_opening, default=agree, delay=0.03)
    driver = ChatRole("driver", "等导游的候选。", propose(), default="好的。", delay=0.03)
    checks = Checks(ok_report())
    outcome, path = go(tmp_path, steward, guide, driver, checks)
    assert outcome["status"] == "passed" and outcome["plan_passed"] and outcome["consensus"]
    judged = [c for c in checks.calls if c["constraints"]]
    assert len(judged) == 1 and judged[0]["plan"]["tag"] == "v1"
    kinds = [m["kind"] for m in thread(path)]
    assert kinds[0] == "request" and "plan" in kinds and kinds.count("vote") == 2
    assert kinds.index("plan") < kinds.index("judge")
    candidates = read(path / "candidates/v001.json")
    assert candidates["dropped"] == ["restaurants: 编造的餐厅 (name not in that query's result)"]
    # the opening went to all three at once, and the guide's @ reached the driver
    opening = [e["data"] for e in events(path) if e["event"] == "turn_started"][:3]
    assert sorted(item["role"] for item in opening) == ["driver", "guide", "steward"]
    assert any("导游 @ 你" in line for line in driver.tasks[1].materials["inbox"])
    summary = read(path / "manifest.json")["summary"]
    assert summary["mode"] == "chat" and summary["proposals"] == 1 and summary["parallel"]["max_roles_at_once"] >= 2
    for name in ("chat/thread.json", "plans/v001.json", "reports/v001.json", "proposals/v001.json", "report.md",
                 "turns/001-steward/input.json", "self_checks/001.json", "itinerary.md"):
        assert (path / name).is_file(), name


def test_an_objection_goes_back_to_the_author_and_a_failed_judgement_reopens_the_discussion(tmp_path):
    def guide_objects_first(task, tools, me):
        version = latest_version(task)
        if version == 1:
            call(tools, me, "vote", {"version": 1, "decision": "object", "reason": "午饭换成知味观更近"})
            return "我反对第 1 版。"
        return agree(task, tools, me)

    def driver_turn(task, tools, me):
        inbox = " ".join(task.materials["inbox"])
        versions = len(me.results and [r for n, r in me.results if n == "propose_plan"])
        if "反对第 1 版" in inbox:
            return propose(tag="v2")(task, tools, me)
        if "判定没通过" in inbox:
            return propose(tag="v3")(task, tools, me)
        if versions == 0 and task.materials["candidates"]["restaurants"]:
            return propose(tag="v1")(task, tools, me)
        return "收到。"

    steward = ChatRole("steward", steward_opening, default=agree)
    guide = ChatRole("guide", guide_opening, default=guide_objects_first)
    driver = ChatRole("driver", "等候选。", default=driver_turn)
    v2 = ok_report(False, failing("Is_restaurants_correct", "Unavailable Restruants"))
    checks = Checks(v2, ok_report())
    outcome, path = go(tmp_path, steward, guide, driver, checks)
    assert outcome["status"] == "passed" and outcome["first_passed"] is False and outcome["repairs_used"] == 1
    judged = [c["plan"]["tag"] for c in checks.calls if c["constraints"]]
    assert judged == ["v2", "v3"]  # v1 was never judged: the guide objected
    texts = [m["text"] for m in thread(path) if m["author"] == "judge"]
    assert "请大家商量怎么改" in texts[0] and "判定通过" in texts[-1]


def test_ask_returns_at_once_and_the_summary_comes_back_as_a_new_message(tmp_path):
    seen = {}

    def driver_turn(task, tools, me):
        inbox = " ".join(task.materials["inbox"])
        if "结果汇总" in inbox:
            seen["summary"] = inbox
            return propose()(task, tools, me)
        if not seen:
            started = time.monotonic()
            seen["reply"] = call(tools, me, "ask", {"to": ["guide", "steward"], "question": "西湖要玩多久？"})
            seen["waited"] = time.monotonic() - started
            return "问了导游和管家，先等汇总。"
        return "收到。"

    steward = ChatRole("steward", steward_opening, default=lambda task, tools, me: agree(task, tools, me)
                       if latest_version(task) else "用户没说时长，按常理半天。")
    guide = ChatRole("guide", guide_opening, default=lambda task, tools, me: agree(task, tools, me)
                     if latest_version(task) else "西湖建议 3 小时。", delay=0.05)
    driver = ChatRole("driver", default=driver_turn)
    outcome, path = go(tmp_path, steward, guide, driver, Checks(ok_report()))
    assert seen["reply"]["status"] == "ok" and seen["reply"]["request_id"] == "ask-001" and seen["waited"] < 0.05
    assert "西湖建议 3 小时" in seen["summary"] and "按常理半天" in seen["summary"]
    record = read(path / "asks/ask-001.json")
    assert record["status"] == "done" and set(record["answered"]) == {"guide", "steward"}
    assert outcome["status"] == "passed" and outcome["asks"] == 1


def test_an_unanswered_ask_is_summarised_at_the_deadline_and_the_late_answer_is_only_recorded(tmp_path):
    seen = {}

    def driver_turn(task, tools, me):
        inbox = " ".join(task.materials["inbox"])
        if "结果汇总" in inbox:
            seen["summary"] = inbox
            return propose()(task, tools, me)
        if "ask" not in seen:
            seen["ask"] = call(tools, me, "ask", {"to": ["guide"], "question": "晚上营业的餐厅？"})
        return "等导游。"

    slow = {"n": 0}

    def guide_turn(task, tools, me):
        if any("问你" in line for line in task.materials["inbox"]):
            slow["n"] += 1
            return "（很久之后）知味观晚上营业。"
        return agree(task, tools, me)

    steward = ChatRole("steward", steward_opening, default=agree)
    guide = ChatRole("guide", guide_opening, default=guide_turn)
    guide.delay = 0  # opening fast; the answering turn is slowed below
    original = guide.invoke

    def slow_invoke(task, tools, *, cancel):
        if any("问你" in line for line in task.materials["inbox"]):
            time.sleep(0.4)  # ignores the stop signal on purpose: it really answers late
        return original(task, tools, cancel=cancel)

    guide.invoke = slow_invoke
    driver = ChatRole("driver", default=driver_turn)
    outcome, path = go(tmp_path, steward, guide, driver, Checks(ok_report()), ask_timeout=0.1)
    assert "没回答：导游" in seen["summary"]
    assert read(path / "asks/ask-001.json")["status"] == "timeout"
    deadline = time.monotonic() + 2
    while not list(path.glob("asks/ask-001-late-guide.json")) and time.monotonic() < deadline:
        time.sleep(0.02)
    assert list(path.glob("asks/ask-001-late-guide.json")) and outcome["status"] == "passed"


def test_asking_back_along_the_chain_is_refused(tmp_path):
    seen = {}

    def guide_turn(task, tools, me):
        if any("问你" in line for line in task.materials["inbox"]):
            seen["back"] = tools.call("ask", {"to": ["driver"], "question": "你要几点的？"})
            seen["on"] = tools.call("ask", {"to": ["steward"], "question": "用户几点吃晚饭？"})
            return "晚上 17 点后营业的有知味观。"
        return agree(task, tools, me)

    def steward_turn(task, tools, me):
        if any("问你" in line for line in task.materials["inbox"]):
            seen["deep"] = tools.call("ask", {"to": ["guide"], "question": "再问一下？"})
            return "用户没说。"
        return agree(task, tools, me)

    def driver_turn(task, tools, me):
        inbox = " ".join(task.materials["inbox"])
        if "结果汇总" in inbox:
            return propose()(task, tools, me)
        if "asked" not in seen:
            seen["asked"] = tools.call("ask", {"to": ["guide"], "question": "晚上营业的餐厅？"})
        return "等导游。"

    steward = ChatRole("steward", steward_opening, default=steward_turn)
    guide = ChatRole("guide", guide_opening, default=guide_turn)
    driver = ChatRole("driver", default=driver_turn)
    outcome, path = go(tmp_path, steward, guide, driver, Checks(ok_report()))
    assert "不要反问" in seen["back"]["error"]
    assert seen["on"]["status"] == "ok"
    assert "不能再往下问" in seen["deep"]["error"]
    assert outcome["status"] == "passed"


def test_two_roles_ping_ponging_without_progress_are_stopped(tmp_path):
    steward = ChatRole("steward", "我没什么要补充的。", default="好的。")
    guide = ChatRole("guide", "@司机 你先说", default="@司机 你先说吧")
    driver = ChatRole("driver", "@导游 你先说", default="@导游 还是你先说")
    outcome, path = go(tmp_path, steward, guide, driver, Checks(ok_report()))
    assert outcome["pingpong_blocks"] >= 1
    refused = [m for m in thread(path) if m["kind"] == "refused"]
    assert refused and refused[0]["reason"] == "pingpong_terminated"
    assert outcome["status"] == "failed" and read(path / "manifest.json")["summary"]["stop_reason"] == "quiet"


def test_a_quiet_room_is_nudged_and_without_agreement_nothing_counts_as_passed(tmp_path):
    steward = ChatRole("steward", steward_opening, default="嗯。")
    guide = ChatRole("guide", guide_opening, default="我觉得还行，但我不表态。")
    driver = ChatRole("driver", "等候选。", propose(), default="好的。")
    checks = Checks(ok_report())
    outcome, path = go(tmp_path, steward, guide, driver, checks, max_nudges=1)
    summary = read(path / "manifest.json")["summary"]
    assert summary["nudges"] == 1 and summary["stop_reason"] == "quiet" and not summary["consensus"]
    assert outcome["status"] == "exhausted" and outcome["plan_passed"] is False
    assert summary["no_consensus_plan_passed"] is True  # recorded, never counted


def test_a_tool_call_after_the_turn_ended_is_refused(tmp_path):
    leaked = {}

    def steward_turn(task, tools, me):
        leaked["tools"] = tools
        return steward_opening(task, tools, me)

    steward = ChatRole("steward", steward_turn, default=agree)
    guide = ChatRole("guide", guide_opening, default=agree)
    driver = ChatRole("driver", "等候选。", propose(), default="好的。")
    outcome, path = go(tmp_path, steward, guide, driver, Checks(ok_report()))
    late = leaked["tools"].call("vote", {"version": 1, "decision": "object", "reason": "冒名"})
    assert late["status"] == "forbidden" and "stale_invocation" in late["error"]


def test_cancel_stops_the_room(tmp_path):
    cancel = threading.Event()

    def slow(task, tools, me):
        cancel.set()
        return "我在想。"

    steward = ChatRole("steward", slow, default="好的。")
    guide = ChatRole("guide", "好的。", default="好的。")
    driver = ChatRole("driver", "好的。", default="好的。")
    config = Config(tmp_path, tmp_path / "data", tmp_path / "runs", 5.0, "easy", "u1")
    outcome = run_chat(config, CASE, steward=steward, guide=guide, driver=driver, guide_tools=Inventory("guide"),
                       driver_tools=Inventory("driver"), validate=Checks(ok_report()),
                       check_environment=lambda _: {"ready": True}, cancel=cancel,
                       settings=ChatSettings(poll_seconds=0.01))
    assert outcome["status"] == "cancelled"


def test_one_worker_gives_the_same_order_every_time(tmp_path):
    def run_once(folder):
        steward = ChatRole("steward", steward_opening, default=agree)
        guide = ChatRole("guide", guide_opening, default=agree)
        driver = ChatRole("driver", "等候选。", propose(), default="好的。")
        outcome, path = go(folder, steward, guide, driver, Checks(ok_report()), workers=1)
        return [(m["author"], m["kind"]) for m in thread(path)], outcome

    first, outcome = run_once(tmp_path / "a")
    second, _ = run_once(tmp_path / "b")
    assert first == second and outcome["max_roles_at_once"] == 1 and outcome["status"] == "passed"


def test_render_and_prompts_tell_each_role_its_job():
    task = AgentTask(role="guide", request=REQUEST, base_version=0, materials={
        "card": CARD, "candidates": {}, "thread": [{"seq": 1, "who": "用户", "text": "去杭州"}],
        "inbox": ["司机 @ 你：补餐厅"], "turns_left": 7, "asks_left": 4})
    text = render_chat_task(task)
    assert "你是导游" in text and "司机 @ 你：补餐厅" in text and "行首写 @" in text
    assert "share_candidates" in chat_prompt("guide") and "# 规则" in chat_prompt("driver")
    assert "write_card" in chat_prompt("steward")


@pytest.mark.parametrize("seed", range(int(__import__("os").environ.get("CHAT_STRESS_SEEDS", "8"))))
def test_stress_random_mentions_and_asks_never_deadlock_or_double_book_a_role(tmp_path, seed):
    """Three roles @ and ask each other at random, in parallel; the room must end, in order."""
    rng = random.Random(seed)
    lock = threading.Lock()
    names = {"steward": "管家", "guide": "导游", "driver": "司机"}

    def chaotic(role):
        def turn(task, tools, me):
            with lock:
                others = [r for r in names if r != role]
                pick = rng.sample(others, rng.randint(1, 2))
                action = rng.random()
                pause = rng.random() * 0.01
            time.sleep(pause)
            if action < 0.4:
                tools.call("ask", {"to": pick, "question": f"{role} 的问题 {rng.random():.3f}"})
            if action > 0.9 and task.materials.get("latest_plan"):
                tools.call("vote", {"version": latest_version(task), "decision": "agree", "reason": "行"})
            if action > 0.97:
                tools.call("propose_plan", {"plan": plan(), "summary": "试试"})
            return "\n".join(f"@{names[target]} 请看一下" for target in pick)
        return turn

    ACTIVE["overlap"].clear()
    roles = [ChatRole(role, default=chaotic(role)) for role in names]
    started = time.monotonic()
    outcome, path = go(tmp_path, *roles, Checks(ok_report(False, failing("x", "y")), ok_report()),
                       ask_timeout=0.2)
    assert time.monotonic() - started < 20
    assert ACTIVE["overlap"] == []  # the same role never ran twice at once
    seqs = [m["seq"] for m in thread(path)]
    assert seqs == list(range(1, len(seqs) + 1))
    summary = read(path / "manifest.json")["summary"]
    assert summary["parallel"]["max_roles_at_once"] <= 3
    assert summary["mailbox"]["hops"] <= 15 and all(n <= 8 for n in summary["mailbox"]["turns"].values())
    assert outcome["status"] in {"passed", "exhausted", "failed"}


# -- Cat Café alignment, 12/8: inline @ hint, freshness gate, ping-pong details, retry ----

def test_numbered_list_mentions_route_and_mid_line_handoffs_are_only_hinted():
    assert targets("1. @导游 请补餐厅") == [("guide", "请补餐厅")]
    assert inline_handoffs("这个问题交给 @导游 处理一下", author="driver") == ["guide"]
    assert inline_handoffs("麻烦@管家确认一下预算") == ["steward"]
    assert inline_handoffs("我同意 @司机请改一下第二天") == ["driver"]
    assert inline_handoffs("上次 @导游 说过有家店") == []                      # talk about, not a call
    assert inline_handoffs("@导游 请补餐厅") == []                              # line start: routed already
    assert inline_handoffs("交给 @导游 处理", routed={"guide"}) == []
    assert inline_handoffs("> 交给 @导游 处理") == []                           # a quote
    assert inline_handoffs("我来 请 @司机 看一下", author="driver") == []      # self


def test_pingpong_counts_one_to_one_pushes_only_and_real_discussion_restarts_the_streak():
    box = Mailbox(MailLimits(pingpong_warn=2, pingpong_block=3))
    push = lambda to, sender, n, **kw: box.enqueue(to, sender, "mention", "x", dedupe=n, **kw)
    assert push("guide", "driver", 1).pair_count == 1
    box.take("guide")
    assert push("driver", "guide", 2, solo=False).added      # a call to two roles leaves the streak alone
    box.take("driver")
    assert push("driver", "guide", 3).warn_pingpong          # 2nd one-to-one push of the pair
    box.take("driver")
    assert push("guide", "driver", 4, substantive=True).pair_count == 1   # a long message: back to 1
    box.take("guide")
    assert push("driver", "guide", 5).pair_count == 2
    box.take("driver")
    blocked = push("guide", "driver", 6)
    assert not blocked.added and blocked.reason == "pingpong_terminated"


def test_a_failed_turns_work_is_put_back_once():
    box = Mailbox()
    box.enqueue("guide", "system", "opening", "开场", dedupe=1)
    batch = box.take("guide")
    assert box.requeue("guide", batch) == [] and box.stats()["requeued"] == 1
    again = box.take("guide")
    assert [item.attempts for item in again] == [1]
    assert box.requeue("guide", again) == again and box.pending() == 0     # second failure: given up


def test_a_call_made_after_others_spoke_is_held_once_with_previews(tmp_path):
    seen = {}

    def driver_asks_late(task, tools, me):
        seen["first"] = tools.call("ask", {"to": ["guide"], "question": "晚上营业的餐厅？"})
        seen["second"] = tools.call("ask", {"to": ["guide"], "question": "晚上营业的餐厅？"})
        return "问了导游。"

    steward = ChatRole("steward", steward_opening, default=agree)
    guide = ChatRole("guide", guide_opening, default="知味观晚上营业。")
    driver = ChatRole("driver", driver_asks_late, propose(), default="好的。", delay=0.1, retry_held=False)
    outcome, path = go(tmp_path, steward, guide, driver, Checks(ok_report()))
    first = seen["first"]
    assert first["status"] == "held" and first["reason"] == "newer_messages_available"
    assert first["unseen"] >= 2 and {item["who"] for item in first["previews"]} >= {"管家", "导游"}
    assert seen["second"]["status"] == "ok"                  # the previews count as read
    assert outcome["held_calls"] >= 1
    assert any(event["event"] == "freshness_held" for event in events(path))


def test_a_mid_line_handoff_gets_a_hint_and_the_writer_is_told(tmp_path):
    def guide_mid_line(task, tools, me):
        guide_opening(task, tools, me)
        return "候选放进清单了，麻烦 @司机 排一下。"

    steward = ChatRole("steward", steward_opening, default=agree)
    guide = ChatRole("guide", guide_mid_line, default=agree)
    driver = ChatRole("driver", "等候选。", propose(), default="好的。")
    outcome, path = go(tmp_path, steward, guide, driver, Checks(ok_report()), workers=1)
    hints = [item for item in thread(path) if item["kind"] == "hint"]
    assert hints and "@司机" in hints[0]["text"] and hints[0]["targets"] == ["driver"]
    assert "句子中间" in (guide.tasks[1].materials["warning"] or "")
    assert outcome["status"] == "passed"


def test_a_failed_turn_is_retried_once_and_the_run_still_agrees(tmp_path):
    steward = ChatRole("steward", steward_opening, default=agree)
    guide = ChatRole("guide", guide_opening, default=agree)
    driver = ChatRole("driver", None, propose(), default="好的。")    # the first driver turn breaks
    outcome, path = go(tmp_path, steward, guide, driver, Checks(ok_report()), workers=1)
    assert outcome["requeued"] >= 1 and outcome["status"] == "passed"
    errors = [item for item in thread(path) if item["kind"] == "error"]
    assert errors and "重试" in errors[0]["text"]
    retried = [event for event in events(path) if event["event"] == "mailbox_requeued"]
    assert retried and retried[0]["data"]["role"] == "driver"
