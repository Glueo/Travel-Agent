"""Stage 7 inside run_team: parallel ask, parallel drafts, cross review, feature switches."""

import json
import threading
import time

import pytest

from travel_agent.features import Features

from test_collab import GUIDE_ANSWER, CollabDriver, Validate
from test_team import CANDIDATES, CARD, Role, failing, go, ok_report, plan, read

FEATURES = {"parallel_ask": True}


class SlowRole(Role):
    """Answers after `delay` seconds, unless the run tells it to stop first."""

    def __init__(self, role, *outputs, delay):
        super().__init__(role, *outputs)
        self.delay = delay
        self.stopped = threading.Event()

    def invoke(self, task, tools, *, cancel):
        if cancel.wait(self.delay):
            self.stopped.set()
        return super().invoke(task, tools, cancel=cancel)


def events(path):
    return [json.loads(line) for line in (path / "events.jsonl").read_text(encoding="utf-8").splitlines()]


def test_ask_team_asks_both_roles_at_once_and_merges_the_guide(tmp_path):
    guide_answerer = SlowRole("guide", GUIDE_ANSWER, delay=0.05)
    steward_answerer = SlowRole("steward", {"answer": "用户想晚上吃"}, delay=0.05)
    driver = CollabDriver(plan(lunch="知味观"), script=[[
        ("ask_team", {"roles": ["guide", "steward"], "question": "晚上营业的餐厅？"})]])
    outcome, path = go(tmp_path, Role("steward", CARD), Role("guide", CANDIDATES), driver, Validate(ok_report()),
                       collaborate=True, guide_answerer=guide_answerer, steward_answerer=steward_answerer,
                       parallel_ask=True, features=FEATURES)
    assert driver.results, outcome
    reply = driver.results[0]
    assert reply["status"] == "ok" and set(reply["answers"]) == {"guide", "steward"}
    assert [item["name"] for item in reply["answers"]["guide"]["added"]["restaurants"]] == ["知味观"]
    record = read(path / "asks/team-001.json")
    assert record["status"] == "done" and record["history"][-1] == "done"
    manifest = read(path / "manifest.json")["summary"]
    assert manifest["ask_teams"] == 1 and manifest["parallel"]["max_roles_at_once"] == 3  # driver waits while both answer
    assert outcome["status"] == "passed" and outcome["asks"] == 2


def test_ask_team_deadline_keeps_the_fast_answer_and_never_merges_the_late_one(tmp_path):
    slow_guide = SlowRole("guide", GUIDE_ANSWER, delay=2)
    steward_answerer = Role("steward", {"answer": "没说明"})
    driver = CollabDriver(plan(), script=[[
        ("ask_team", {"roles": ["guide", "steward"], "question": "晚上营业的餐厅？"})]])
    outcome, path = go(tmp_path, Role("steward", CARD), Role("guide", CANDIDATES), driver, Validate(ok_report()),
                       collaborate=True, guide_answerer=slow_guide, steward_answerer=steward_answerer,
                       parallel_ask=True, ask_timeout=0.1, features=FEATURES)
    assert driver.results, outcome
    reply = driver.results[0]
    assert reply["status"] == "timeout" and reply["missing"] == ["guide"] and list(reply["answers"]) == ["steward"]
    assert slow_guide.stopped.wait(2)  # the run told the slow guide to stop
    deadline = time.monotonic() + 3
    while not list(path.glob("asks/*-late.json")) and time.monotonic() < deadline:
        time.sleep(0.02)
    assert list(path.glob("asks/*-late.json"))
    names = [item["name"] for item in read(path / "candidates/v001.json")["candidates"]["restaurants"]]
    assert "知味观" not in names and outcome["status"] == "passed"
    kinds = [item["event"] for item in events(path)]
    assert "ask_team_finished" in kinds


def test_parallel_drafts_pick_the_draft_with_fewer_visible_problems(tmp_path):
    bad = Role("driver", plan(tag="bad"))
    good = Role("driver", plan(tag="good"))
    bad.model, good.model = "fake-a", "fake-b"

    class ByTag(Validate):
        def __call__(self, **kwargs):
            self.calls.append(kwargs)
            if kwargs["plan"]["tag"] == "bad":
                return ok_report(False, failing("Is_time_correct", "Inappropriate Meal Times"))
            return ok_report()

    validate = ByTag()
    outcome, path = go(tmp_path, Role("steward", CARD), Role("guide", CANDIDATES), Role("driver"), validate,
                       drafts=[bad, good], features={"drafts": 2})
    ballot = read(path / "drafts/ballot.json")
    assert ballot["winner"] == 2 and {entry["draft"] for entry in ballot["ballot"]} == {1, 2}
    assert read(path / "plans/v001.json")["tag"] == "good" and outcome["status"] == "passed"
    # the ballot never ran the hidden constraints; only the real check did
    assert [call["constraints"] for call in validate.calls] == [[], [], ["result = True"]]
    stages = {item["stage"] for item in read(path / "manifest.json")["summary"]["invocations"]}
    assert {"draft_1_driver", "draft_2_driver"} <= stages


def test_cross_review_finding_quoting_the_user_triggers_a_repair(tmp_path):
    review = {"verdict": "request_changes", "findings": [
        {"stance": "must_fix", "owner": "driver", "evidence": "想去西湖", "problem": "行程里西湖时间太短"},
        {"stance": "must_fix", "owner": "driver", "evidence": "要住五星酒店", "problem": "没订五星"}]}
    reviewer = Role("steward", review, {"verdict": "approve", "findings": []})
    driver = Role("driver", plan(), plan(tag="v2"))
    outcome, path = go(tmp_path, Role("steward", CARD), Role("guide", CANDIDATES), driver,
                       Validate(ok_report(False), ok_report()), cross_reviewer=reviewer,
                       features={"cross_review": True})
    first = read(path / "reviews/v001.json")
    assert len(first["kept"]) == 1 and first["dropped"]  # the made-up quote is dropped
    assert first["kept"][0]["source"] == "review"
    assert outcome["status"] == "passed" and outcome["repairs_used"] == 1
    assert "交叉审查" in driver.tasks[1][0].materials["repair"]["feedback"]
    assert outcome["cross_reviews"] == 2 and outcome["review_findings"] == 1


def test_without_features_the_summary_is_unchanged(tmp_path):
    outcome, path = go(tmp_path, Role("steward", CARD), Role("guide", CANDIDATES), Role("driver", plan()),
                       Validate(ok_report()))
    summary = read(path / "manifest.json")["summary"]
    assert "features" not in summary and "parallel" not in summary and "cross_reviews" not in outcome


def test_feature_switches_parse_and_validate():
    import argparse

    parser = argparse.ArgumentParser()
    from travel_agent.features import add_arguments
    add_arguments(parser)
    features = Features.from_args(parser.parse_args(["--parallel-ask", "--drafts", "3", "--context", "handoff"]))
    assert features.parallel_ask and features.drafts == 3 and features.context == "handoff" and features.enabled()
    assert not Features().enabled()
    assert Features.from_dict(features.to_dict()) == features
    with pytest.raises((ValueError, SystemExit)):
        Features(drafts=5)


def test_timeline_shows_stage7_events_and_replays_them(tmp_path):
    from travel_agent.timeline import Timeline, replay

    timeline = Timeline()
    ops = []
    for name, data in (("ask_team", {"targets": ["guide", "steward"], "question": "晚上吃什么"}),
                       ("ask_team_finished", {"status": "timeout", "answered": ["steward"], "missing": ["guide"]}),
                       ("ask_late", {"role": "guide"}),
                       ("draft_finished", {"draft": 2, "status": "completed", "seconds": 1.2}),
                       ("drafts_ballot", {"winner": 2, "problems": {"1": 1, "2": 0}}),
                       ("cross_review", {"version": 1, "verdict": "request_changes", "kept": 1, "dropped": 1})):
        ops += timeline.feed("event", {"event": name, "data": data})
    ops += timeline.feed("context", {"role": "driver", "action": "handoff", "before": {"fill": 0.93},
                                     "after": {"fill": 0.1, "session": 2}})
    texts = [op["item"]["text"] for op in ops]
    assert "@导游" in texts[0] or "导游" in texts[0]
    assert "超时未答" in texts[1] and "不采用" in texts[2] and "选中草稿 2" in texts[4]
    assert "丢弃 1 条" in texts[5] and "第 2 段" in texts[6]
    typing = timeline.feed("delta", {"role": "driver", "text": "西"}) + timeline.feed("delta", {"role": "driver", "text": "湖"})
    assert typing[-1] == {"op": "typing", "role": "driver", "text": "西湖"}
    assert timeline.feed("delta", {"text": None})[0]["text"] == ""

    # a real parallel-draft run replays with its ballot in the chat
    bad, good = Role("driver", plan(tag="bad")), Role("driver", plan(tag="good"))
    _, path = go(tmp_path, Role("steward", CARD), Role("guide", CANDIDATES), Role("driver"),
                 Validate(ok_report(), ok_report(), ok_report()), drafts=[bad, good], features={"drafts": 2})
    replayed = [op["item"]["text"] for op in replay(path) if op["op"] == "add"]
    assert any("选中草稿 1" in text for text in replayed)
