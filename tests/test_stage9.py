"""Stage 9: the Cat Café alignment of the group chat (chatkit, memory, telemetry, stats, callbacks)."""

import json
import random
import threading
import time
from pathlib import Path

import pytest

from travel_agent.callbacks import CallbackHub, CallbackServer, forward
from travel_agent.chatkit import (HOLD_TRANSITIONS, SESSION_TRANSITIONS, HoldBook, InvalidTransition, SessionBook,
                                  false_finish, text_tool_calls)
from travel_agent.chatroom import make_chat_role
from travel_agent.live import observe
from travel_agent.memory import Cues, EvidenceStore, Notebook, RecallLog, recall_report
from travel_agent.mcp_server import ChatBridgeTools, McpServer
from travel_agent.parallel import DONE, TERMINAL, TRANSITIONS, InvalidTransition as AskTransition, MultiAsk
from travel_agent.stats import bootstrap_ci, mcnemar
from travel_agent.telemetry import friction

from travel_agent.chatroom import ChatSettings, run_chat
from travel_agent.config import Config
from test_chatroom import (ChatRole, Checks, Inventory, NullRoom, agree, call, events, go, guide_opening, latest_version,
                           propose, steward_opening, thread)
from test_team import CASE, ok_report, plan


# -- a real tool loop with a scripted model --------------------------------------------------

class Script:
    """A fake chat-completions function: one reply per model call, recording what it was sent."""

    def __init__(self, *replies, default="好的。"):
        self.replies = list(replies)
        self.default = default
        self.calls = []

    def __call__(self, model, messages, tools=None, **_):
        self.calls.append(json.loads(json.dumps(messages, ensure_ascii=False)))
        reply = self.replies.pop(0) if self.replies else self.default
        if callable(reply):
            reply = reply(messages)
        if isinstance(reply, dict):  # tool calls
            message = {"role": "assistant", "content": None, "tool_calls": [
                {"id": f"c{len(self.calls)}-{index}", "type": "function",
                 "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)}}
                for index, (name, arguments) in enumerate(reply.items())]}
        else:
            message = {"role": "assistant", "content": reply}
        return {"choices": [{"message": message, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}}


def users(messages):
    return [message["content"] for message in messages if message["role"] == "user"]


def test_a_role_keeps_its_session_and_later_turns_only_see_what_changed(tmp_path):
    model = Script("等导游的候选。", "收到，我来排。\n@导游 谢谢", default="好的。")
    driver = make_chat_role("driver", "fake-driver", chat=model)
    steward = ChatRole("steward", steward_opening, default="好的。")
    guide = ChatRole("guide", guide_opening, default="好的。")
    outcome, path = go(tmp_path, steward, guide, driver, Checks(ok_report()), max_nudges=0)
    first, second = model.calls[0], model.calls[1]
    assert first[0]["role"] == "system" and "L0 核心规则" in first[0]["content"]
    assert "群成员（职责与限制）" in users(first)[-1] and "模型 fake-driver" in users(first)[-1]
    # the second turn carries the first one and only lists what is new
    assert second[0] == first[0]                            # L0 rules stay first, unchanged
    assert {"role": "assistant", "content": "等导游的候选。"} in second
    hot = users(second)[-1]
    assert hot.startswith("（接着上次）") and "群成员" not in hot and "导游 @ 你" in hot
    if "全组候选清单：（还是空的）" in users(first)[-1]:  # changed since last time, so shown again
        assert "候选清单（司机只能从这里选" in hot
    else:
        assert "候选清单：没有变化" in hot
    prompt = (path / "turns").glob("*-driver/prompt.md")
    assert any("（接着上次）" in item.read_text(encoding="utf-8") for item in prompt)
    assert outcome["session_seals"] == 0


def test_a_session_past_its_size_is_sealed_and_the_next_turn_starts_cold_with_the_note(tmp_path):
    def write_note(messages):
        return {"write_handoff": {"done": "看了需求", "state": "等候选", "next_step": "排第 1 天",
                                  "open_questions": "", "pitfalls": "别用清单外的餐厅"}}
    model = Script(write_note, "等导游的候选。" + "很长的说明" * 50, "收到。")
    driver = make_chat_role("driver", "fake-driver", chat=model)
    steward = ChatRole("steward", steward_opening, default="好的。")
    guide = ChatRole("guide", guide_opening, default="好的。")
    outcome, path = go(tmp_path, steward, guide, driver, Checks(ok_report()), max_nudges=0, session_chars=300)
    assert outcome["session_seals"] >= 1
    assert any(e["event"] == "session_sealed" for e in events(path))
    cold_again = users(model.calls[2])[-1]
    assert len(model.calls[2]) == 2                         # system + a fresh briefing, no carried history
    assert "第 2 段会话" in cold_again and "排第 1 天" in cold_again and "别用清单外的餐厅" in cold_again


def test_fresh_session_mode_is_the_stage_8_behaviour(tmp_path):
    model = Script("等导游的候选。", "收到。")
    driver = make_chat_role("driver", "fake-driver", chat=model)
    go(tmp_path, ChatRole("steward", steward_opening, default="好的。"), ChatRole("guide", guide_opening,
       default="好的。"), driver, Checks(ok_report()), max_nudges=0, session="fresh")
    assert len(model.calls[1]) == 2 and not users(model.calls[1])[-1].startswith("（接着上次）")


# -- A1 hold_ball, A2 false finish, E4 text tool calls ------------------------------------------

def test_hold_ball_wakes_the_holder_when_the_plan_arrives(tmp_path):
    def steward_holds(task, tools, me):
        call(tools, me, "write_card", {"card": {"start_city": "上海", "target_city": "杭州", "days": 1,
                                                 "people_number": 2, "hard": {"must_visit": ["西湖"]}}})
        result = call(tools, me, "hold_ball", {"reason": "等司机出第一版", "next_step": "对照需求卡审一遍",
                                                "wait_for": "plan"})
        assert result["status"] == "ok" and result["hold_id"] == "hold-001"
        return "需求卡写好了，等司机的提案再审。"

    def steward_wakes(task, tools, me):
        inbox = " ".join(task.materials["inbox"])
        if "对照需求卡审一遍" in inbox:
            me.woken = True
        return agree(task, tools, me)

    steward = ChatRole("steward", steward_holds, default=steward_wakes)
    guide = ChatRole("guide", guide_opening, default=agree)
    driver = ChatRole("driver", "等候选。", propose(), default="好的。", delay=0.05)
    outcome, path = go(tmp_path, steward, guide, driver, Checks(ok_report()))
    assert outcome["status"] == "passed" and getattr(steward, "woken", False)
    kinds = [m["kind"] for m in thread(path)]
    assert "hold" in kinds
    assert any(e["event"] == "hold_woken" and e["data"]["status"] == "woken" for e in events(path))
    assert outcome["holds_used"] == 1


def test_hold_book_limits_replaces_and_expires():
    now = [0.0]
    book = HoldBook(max_per_role=2, max_wait=30, clock=lambda: now[0])
    first, _, _ = book.place("guide", "等表态", "改", "votes", 1, {})
    second, _, replaced = book.place("guide", "等提案", "审", "plan", None, {})
    assert replaced is first and first.status == "replaced"
    assert "用完" in book.place("guide", "再等", "做", "plan", None, {})[1]
    assert "seconds" in book.place("driver", "x", "y", "seconds", 500, {})[1]
    assert book.due(lambda hold: False) == []
    now[0] = 31
    (expired,) = book.due(lambda hold: False)
    assert expired is second and expired.status == "expired"


def test_false_finish_and_written_tool_calls_get_a_routing_hint(tmp_path):
    steward = ChatRole("steward", lambda t, tools, me: "需求卡交给导游去查吧。", default="好的。")
    guide = ChatRole("guide", lambda t, tools, me: 'propose_plan({"plan": 1})', default="好的。")
    driver = ChatRole("driver", "收到。", default="好的。")
    outcome, path = go(tmp_path, steward, guide, driver, Checks(ok_report()), max_nudges=0)
    hints = [m for m in thread(path) if m["kind"] == "hint"]
    assert any("没有叫到任何人" in m["text"] for m in hints) and any("propose_plan" in m["text"] for m in hints)
    assert "没有 @ 任何人" in (steward.tasks[1].materials.get("warning") or "") if len(steward.tasks) > 1 else True
    assert outcome["hints"] >= 2


def test_false_finish_rules():
    assert false_finish("请导游补两家餐厅", routed=False, mentioned=False, answering_only=False) == "pass"
    assert false_finish("改好了", routed=False, mentioned=False, answering_only=False) == "done"
    assert false_finish("请导游补两家餐厅", routed=True, mentioned=False, answering_only=False) is None
    assert false_finish("请导游补两家餐厅", routed=False, mentioned=False, answering_only=True) is None
    assert text_tool_calls('我来 vote({"version": 1})') == ["vote"]
    assert text_tool_calls('{"name": "ask", "arguments": {}}') == ["ask"]
    assert text_tool_calls("我投了同意") == []


# -- A4 handoff, A5 interjection, A6 private ask, B5 read / search ---------------------------------

def test_handoff_tool_routes_once_even_with_a_line_start_mention(tmp_path):
    def guide_hands_off(task, tools, me):
        tools.call("guide_query", {})
        call(tools, me, "share_candidates", {"attractions": [{"name": "西湖风景名胜区", "query_id": "q1"}],
                                             "restaurants": [{"name": "楼外楼", "query_id": "q1"}]})
        call(tools, me, "handoff", {"to": "driver", "message": "候选齐了，请排"})
        return "候选好了。\n@司机 请排"

    guide = ChatRole("guide", guide_hands_off, default=agree)
    steward = ChatRole("steward", steward_opening, default=agree)
    driver = ChatRole("driver", "等候选。", propose(), default="好的。")
    outcome, path = go(tmp_path, steward, guide, driver, Checks(ok_report()))
    assert outcome["status"] == "passed"
    assert any(e["event"] == "mention_deduped" for e in events(path))
    assert any("请排" in line for line in driver.tasks[1].materials["inbox"])
    usage = read_manifest(path)["tool_usage"]["guide"]
    assert usage["handoff"] == 1 and usage["guide_query"] == 1


def test_the_user_can_interject_mid_run_and_it_jumps_the_queue(tmp_path):
    rooms = []
    seen = threading.Event()

    def watch(kind, data):
        if kind == "chat_room":
            rooms.append(data["room"])

    def steward_turn(task, tools, me):
        if any("用户插话" in line for line in task.materials["inbox"]):
            seen.set()
            return "收到，预算改成 2000，我更新需求卡。"
        return steward_opening(task, tools, me)

    steward = ChatRole("steward", steward_turn, default=steward_turn, delay=0.05)
    guide = ChatRole("guide", guide_opening, default="好的。", delay=0.05)
    driver = ChatRole("driver", "等。", default="好的。", delay=0.05)

    def interject_soon():
        for _ in range(200):
            if rooms:
                rooms[0].interject("预算改成 2000 元", ["steward"])
                return
            time.sleep(0.01)

    helper = threading.Thread(target=interject_soon)
    with observe(watch):
        helper.start()
        outcome, path = go(tmp_path, steward, guide, driver, Checks(ok_report()), max_nudges=0)
    helper.join()
    assert seen.is_set() and outcome["interjections"] == 1
    assert any(m["kind"] == "interject" and m["author"] == "user" for m in thread(path))


def test_a_private_ask_is_hidden_from_the_third_role(tmp_path):
    def driver_asks(task, tools, me):
        call(tools, me, "ask", {"to": ["guide"], "question": "楼外楼晚上开吗？", "private": True})
        return "问了导游。"

    steward = ChatRole("steward", steward_opening, default="好的。")
    guide = ChatRole("guide", "好的。", default="开到 21 点。")
    driver = ChatRole("driver", driver_asks, default="好的。")
    outcome, path = go(tmp_path, steward, guide, driver, Checks(ok_report()), max_nudges=0)
    private = [m for m in thread(path) if m.get("visible_to")]
    assert {m["kind"] for m in private} == {"ask", "ask_summary"}
    for task in steward.tasks:
        assert all("楼外楼晚上开吗" not in item["text"] for item in task.materials["thread"])


def test_read_messages_and_search_thread(tmp_path):
    found = {}

    def driver_reads(task, tools, me):
        found["search"] = call(tools, me, "search_thread", {"query": "西湖"})
        found["read"] = call(tools, me, "read_messages", {"seqs": [1]})
        return "看过了。"

    outcome, _ = go(tmp_path, ChatRole("steward", steward_opening, default="好的。"),
                    ChatRole("guide", "好的。", default="好的。"), ChatRole("driver", driver_reads, default="好的。"),
                    Checks(ok_report()), max_nudges=0)
    assert found["search"]["status"] == "ok" and found["search"]["matches"][0]["seq"] >= 1
    assert found["read"]["messages"][0]["who"] == "用户" and "西湖" in found["read"]["messages"][0]["text"]


# -- D1 review, D2 strict objections, D3 gate ------------------------------------------------------

def test_the_gate_stops_an_agreed_plan_that_was_never_self_checked(tmp_path):
    def driver_turn(task, tools, me):
        proposals = [r for n, r in me.results if n == "propose_plan"]
        if not task.materials["candidates"] or not (task.materials["candidates"] or {}).get("restaurants"):
            return "等候选。"
        if not proposals:
            call(tools, me, "propose_plan", {"plan": plan(tag="v1"), "summary": "v1 没自查"})
            return "提交了 v1。"
        if "交付门禁" in " ".join(task.materials["inbox"]) and len(proposals) == 1:
            return propose(tag="v2")(task, tools, me)
        return "好的。"

    steward = ChatRole("steward", steward_opening, default=agree)
    guide = ChatRole("guide", guide_opening, default=agree)
    driver = ChatRole("driver", default=driver_turn)
    checks = Checks(ok_report())
    outcome, path = go(tmp_path, steward, guide, driver, checks, gate=True)
    assert outcome["status"] == "passed" and outcome["gate_blocks"] == 1
    judged = [c["plan"]["tag"] for c in checks.calls if c["constraints"]]
    assert judged == ["v2"]


def test_review_with_fresh_eyes_can_block_and_must_quote_the_user(tmp_path):
    def steward_turn(task, tools, me):
        inbox = " ".join(task.materials["inbox"])
        if "review_verdict" in inbox:
            version = latest_version(task)
            assert task.materials["cold"] and not task.history  # fresh context
            refused = call(tools, me, "review_verdict", {"version": version, "verdict": "block", "quote": "没说过的话"})
            assert refused["status"] == "invalid_input"
            verdict = "block" if version == 1 else "pass"
            call(tools, me, "review_verdict", {"version": version, "verdict": verdict, "quote": "想去西湖",
                                               "reason": "第 1 版没去西湖" if version == 1 else "可以"})
            return "审完了。"
        if not task.materials.get("card"):
            return steward_opening(task, tools, me)
        return agree(task, tools, me)

    def driver_turn(task, tools, me):
        proposals = [r for n, r in me.results if n == "propose_plan"]
        if not (task.materials.get("candidates") or {}).get("restaurants") and not proposals:
            return "等候选。"
        if not proposals:
            return propose(tag="v1")(task, tools, me)
        if "审查拦下" in " ".join(task.materials["inbox"]) and len(proposals) == 1:
            return propose(tag="v2")(task, tools, me)
        return "好的。"

    steward = ChatRole("steward", default=steward_turn)
    guide = ChatRole("guide", guide_opening, default=agree)
    driver = ChatRole("driver", default=driver_turn)
    checks = Checks(ok_report())
    outcome, path = go(tmp_path, steward, guide, driver, checks, review=True, session="fresh")
    assert outcome["status"] == "passed" and outcome["review_blocks"] == 1
    assert [c["plan"]["tag"] for c in checks.calls if c["constraints"]] == ["v2"]
    assert read_manifest(path)["review"] == {"1": "block", "2": "pass"}


def read_manifest(path):
    return json.loads((path / "manifest.json").read_text(encoding="utf-8"))["summary"]


def test_strict_objections_need_a_basis_and_a_real_quote(tmp_path):
    results = {}

    def guide_turn(task, tools, me):
        version = latest_version(task)
        if version is None:
            return guide_opening(task, tools, me)
        results["bare"] = tools.call("vote", {"version": version, "decision": "object", "reason": "不好"})
        results["fake"] = tools.call("vote", {"version": version, "decision": "object", "reason": "不好",
                                              "basis": "user", "quote": "要去外滩"})
        results["real"] = tools.call("vote", {"version": version, "decision": "object", "reason": "没去西湖",
                                              "basis": "user", "quote": "想去西湖"})
        return "我反对。"

    steward = ChatRole("steward", steward_opening, default=agree)
    driver = ChatRole("driver", "等候选。", propose(), default="好的。")
    go(tmp_path, steward, ChatRole("guide", guide_opening, default=guide_turn), driver, Checks(ok_report()),
       strict_objections=True, max_nudges=0)
    assert results["bare"]["status"] == "invalid_input" and "basis" in results["bare"]["error"]
    assert results["fake"]["status"] == "invalid_input"
    assert results["real"]["status"] == "ok"


# -- H1 watchdog, H2 snapshot and resume, G1 trace -----------------------------------------------

def test_the_watchdog_stops_a_stuck_turn_and_retries_it_once(tmp_path):
    class Stuck(ChatRole):
        def invoke(self, task, tools, *, cancel):
            if len(self.tasks) == 0:
                self.tasks.append(task)
                cancel.wait(5)  # stuck until stopped
                from travel_agent.contracts import AgentResult
                return AgentResult(role=task.role, base_version=0, proposal={"error": "stopped", "messages": []},
                                   status="cancelled", usage={})
            return super().invoke(task, tools, cancel=cancel)

    steward = Stuck("steward", default="好的。")
    outcome, path = go(tmp_path, steward, ChatRole("guide", "好的。", default="好的。"),
                       ChatRole("driver", "好的。", default="好的。"), Checks(ok_report()), max_nudges=0,
                       turn_timeout=0.1)
    assert outcome["watchdog_stops"] == 1 and outcome["requeued"] >= 1
    assert len(steward.tasks) == 2


def test_state_snapshot_and_resume(tmp_path):
    steward = ChatRole("steward", steward_opening, default="好的。")
    guide = ChatRole("guide", guide_opening, default="好的。")
    driver = ChatRole("driver", "等候选。", default="好的。")
    first, path = go(tmp_path, steward, guide, driver, Checks(ok_report()), max_nudges=0)
    state = json.loads((path / "chat" / "state.json").read_text(encoding="utf-8"))
    assert state["uid"] == "u1" and state["card"] and state["candidates"]["attractions"]
    again = ChatRole("driver", propose(tag="r1"), default="好的。")
    config = Config(tmp_path, tmp_path / "data", tmp_path / "runs", 5.0, "easy", "u1")
    outcome = run_chat(config, CASE, steward=ChatRole("steward", agree, default=agree),
                       guide=ChatRole("guide", agree, default=agree), driver=again,
                       guide_tools=Inventory("guide"), driver_tools=Inventory("driver"), validate=Checks(ok_report()),
                       check_environment=lambda _: {"ready": True}, settings=ChatSettings(poll_seconds=0.01),
                       resume=path)
    resumed = Path(outcome["run_dir"])
    assert outcome["status"] == "passed"
    messages = thread(resumed)
    assert messages[0]["kind"] == "request" and any(m["kind"] == "resume" for m in messages)
    assert (resumed / "chat" / "resumed_from.json").is_file()


def test_trace_spans_cover_the_run_turns_and_judge(tmp_path):
    outcome, path = go(tmp_path, ChatRole("steward", steward_opening, default=agree),
                       ChatRole("guide", guide_opening, default=agree),
                       ChatRole("driver", "等候选。", propose(), default="好的。"), Checks(ok_report()))
    spans = [json.loads(line) for line in (path / "chat" / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
    names = {span["name"] for span in spans}
    assert {"chat.run", "chat.turn", "chat.judge"} <= names
    run = next(span for span in spans if span["name"] == "chat.run")
    assert all(span["trace_id"] == run["trace_id"] for span in spans)
    assert all(span["parent_span_id"] == run["span_id"] for span in spans if span["name"] != "chat.run")
    assert isinstance(outcome["friction"], float)


# -- E1/E2 callbacks over HTTP and MCP ---------------------------------------------------------

def test_callbacks_over_http_check_credentials_and_feed_the_mcp_bridge():
    hub = CallbackHub(NullRoom())
    server = CallbackServer(hub).start()
    try:
        turn = hub.issue("driver")
        result = forward(server.url, turn.id, turn.token, "vote", {"version": 1, "decision": "agree"})
        assert result == {"status": "ok", "called": "tool_vote"}
        assert forward(server.url, turn.id, "bad", "vote", {"version": 1, "decision": "agree"})["status"] == "forbidden"
        bridge = ChatBridgeTools(None, server.url, turn.id, turn.token)
        mcp = McpServer(bridge)
        names = {tool["name"] for tool in mcp.list_tools()}
        assert {"ask", "propose_plan", "vote", "hold_ball", "handoff"} <= names and "write_card" not in names
        reply = mcp.call_tool({"name": "hold_ball", "arguments": {"reason": "r", "next_step": "n", "wait_for": "plan"}})
        assert "call_tool" in reply["content"][0]["text"] or reply["isError"] is False
        hub.revoke(turn)
        assert forward(server.url, turn.id, turn.token, "vote", {"version": 1, "decision": "agree"})["status"] == "forbidden"
    finally:
        server.stop()


# -- C1-C5 memory -----------------------------------------------------------------------------

def fake_run(root, name, uid, split, texts):
    run = root / name
    (run / "chat").mkdir(parents=True)
    (run / "manifest.json").write_text(json.dumps({"summary": {"uid": uid, "split": split}}), encoding="utf-8")
    (run / "chat" / "thread.json").write_text(json.dumps(
        [{"seq": i + 1, "kind": "say", "author": "driver", "text": text} for i, text in enumerate(texts)],
        ensure_ascii=False), encoding="utf-8")


def test_evidence_store_indexes_only_other_development_runs(tmp_path):
    fake_run(tmp_path, "r1", "dev1", "easy", ["第 2 天晚上的餐厅 20 点就关门了，换成知味观"])
    fake_run(tmp_path, "r2", "eval1", "evaluation", ["评测集里的餐厅答案"])
    fake_run(tmp_path, "r3", "u1", "easy", ["本样本自己的餐厅记录"])
    store = EvidenceStore()
    assert store.index_runs(tmp_path, exclude_uids={"u1"}) == 1
    hits = store.search("晚上餐厅关门")
    assert hits and hits[0]["anchor"] == "r1#1"
    assert store.stats()["skipped"] == {"evaluation_split": 1, "same_case": 1}


def test_notebook_cues_and_recall(tmp_path):
    book = Notebook(tmp_path / "notebooks")
    assert book.add("driver", "晚餐要查营业到 18 点以后", uid="a", run="r1")
    assert not book.add("driver", "评测样本", uid="b", run="r2", split="evaluation")
    assert book.add("driver", "本样本", uid="u1", run="r3")
    assert [item["text"] for item in book.recent("driver", exclude_uid="u1")] == ["晚餐要查营业到 18 点以后"]

    store = {"frozen": True, "sources": ["dev1"], "lessons": [
        {"id": "LL-001", "status": "approved", "family": "餐厅", "pattern": "餐厅营业时间",
         "slots": {"坑": "晚餐餐厅已经关门", "防护": "check_plan"}},
        {"id": "LL-002", "status": "draft", "family": "住宿", "pattern": "x", "slots": {"坑": "y"}}]}
    from travel_agent.lessons import content_hash
    store["frozen_hash"] = content_hash(store)
    cues = Cues(store)
    assert [cue["id"] for cue in cues.pick("第 2 天晚餐的餐厅关门了")] == ["LL-001"]
    assert cues.read("LL-001")["slots"]["坑"] and cues.read("LL-002") is None
    outcome = cues.outcome(["时间安排：午饭太晚"])
    assert outcome["shown"] == {"LL-001": 1} and outcome["drilled"] == {"LL-001": 1}
    log = RecallLog(tmp_path / "recall.json")
    log.record("run-1", outcome)
    data = log.record("run-1", outcome)  # the same run twice counts once
    assert data["lessons"]["LL-001"]["runs"] == 1
    assert recall_report(data)[0]["id"] == "LL-001"


def test_reflection_and_notebook_in_a_run(tmp_path):
    reflection = "坑：第 1 版没自查。根因：急着提交。触发条件：候选刚到。修复：先 check_plan。防护：提交前自查。"

    class Reflects(ChatRole):
        def invoke(self, task, tools, *, cancel):
            if task.materials.get("reflect"):
                from travel_agent.contracts import AgentResult
                return AgentResult(role=task.role, base_version=0,
                                   proposal={"text": reflection, "output": {"text": reflection}, "messages": []},
                                   status="completed", usage={"model_calls": 1})
            return super().invoke(task, tools, cancel=cancel)

    outcome, path = go(tmp_path, Reflects("steward", steward_opening, default=agree),
                       Reflects("guide", guide_opening, default=agree),
                       Reflects("driver", "等候选。", propose(), default="好的。"), Checks(ok_report()),
                       reflect=True, notebook=True)
    assert outcome["status"] == "passed"
    saved = json.loads((path / "reflections" / "driver.json").read_text(encoding="utf-8"))
    assert saved["status"] == "draft" and saved["text"] == reflection
    assert (tmp_path / "runs" / "notebooks" / "driver.jsonl").is_file()


# -- H3 state tables (property tests) -----------------------------------------------------------

def _walks_table(history, table):
    return all(after in table[before] for before, after in zip(history, history[1:]))


@pytest.mark.parametrize("seed", range(25))
def test_multi_ask_never_leaves_its_transition_table(seed):
    rng = random.Random(seed)
    ask = MultiAsk(("guide", "steward"), "q")
    for _ in range(12):
        action = rng.choice(["start", "record_guide", "record_steward", "record_driver", "expire", "fail"])
        try:
            if action == "start":
                ask.start()
            elif action.startswith("record"):
                ask.record(action.split("_")[1], {"text": "a"})
            elif action == "expire":
                ask.expire()
            else:
                ask.fail()
        except AskTransition:
            pass
        assert _walks_table(ask.history, TRANSITIONS)
        if ask.status == DONE:
            assert set(ask.answers) == {"guide", "steward"}
        if ask.status in TERMINAL:
            assert ask.history[-1] == ask.status


@pytest.mark.parametrize("seed", range(25))
def test_holds_and_sessions_never_leave_their_tables(seed):
    rng = random.Random(seed)
    now = [0.0]
    book = HoldBook(max_per_role=3, max_wait=10, clock=lambda: now[0])
    sessions = SessionBook(max_chars=400)
    for _ in range(20):
        role = rng.choice(["steward", "guide", "driver"])
        action = rng.choice(["place", "tick", "met", "cancel", "turn", "big_turn"])
        if action == "place":
            book.place(role, "r", "n", rng.choice(["plan", "votes", "candidates", "seconds"]), rng.choice([5, 1]), {})
        elif action == "tick":
            now[0] += rng.choice([1, 6, 11])
            book.due(lambda hold: False)
        elif action == "met":
            book.due(lambda hold: True)
        elif action == "cancel":
            book.cancel_all()
        else:
            history, cold = sessions.prepare(role)
            size = 10 if action == "turn" else 200
            messages = [{"role": "system", "content": "s"}, *history, {"role": "user", "content": "u" * size},
                        {"role": "assistant", "content": "a" * size}]
            sessions.absorb(role, messages, len(history))
            assert sessions.get(role).status in SESSION_TRANSITIONS
    for hold in book.holds:
        assert _walks_table(hold.history, HOLD_TRANSITIONS)
        assert sum(1 for other in book.holds if other.role == hold.role and other.status == "holding") <= 1
    assert all(count <= 3 for count in book.used.values())


def test_invalid_transitions_raise():
    book = HoldBook()
    hold, _, _ = book.place("guide", "r", "n", "plan", None, {})
    hold.move("woken")
    with pytest.raises(InvalidTransition):
        hold.move("expired")


# -- I1 statistics, G2 friction ---------------------------------------------------------------

def test_bootstrap_ci_and_mcnemar():
    low, high = bootstrap_ci([True] * 15 + [False] * 5)
    assert low < 0.75 < high and 0.5 <= low and high <= 0.95
    assert mcnemar([True] * 10, [True] * 10) == {"b": 0, "c": 0, "p_value": 1.0}
    test = mcnemar([True] * 8 + [False] * 12, [False] * 8 + [False] * 12)
    assert test["b"] == 8 and test["c"] == 0 and test["p_value"] == pytest.approx(0.0078, abs=1e-4)
    with pytest.raises(ValueError):
        mcnemar([True], [True, False])


def test_friction_weights_pingpong_double():
    assert friction({"held_calls": 1, "pingpong_blocks": 1, "hints": 2}) == 5.0
