"""Steps 2.5/2.6: case selection and batch summary, without models."""

import json
from pathlib import Path

import pytest

from travel_agent.batch import run_batch, summarise
from travel_agent.cases import load_case_list, select_cases
from tests_helpers import fake_config

ROOT = Path(__file__).resolve().parents[1]
def test_select_keeps_shanghai_to_suzhou_or_hangzhou_for_one_to_three_days(tmp_path):
    rows = select_cases(fake_config(tmp_path).data_root)
    assert [(row["split"], row["uid"]) for row in rows] == [("easy", "a1"), ("human", "h1")]


def test_development_list_has_the_seven_suzhou_hangzhou_cases():
    cases = load_case_list(ROOT / "experiments/cases.json", "development")
    assert len(cases) == 7 and len({case["uid"] for case in cases}) == 7
    assert sum(case["split"] == "human" for case in cases) == 2


def test_empty_list_is_rejected(tmp_path):
    path = tmp_path / "cases.json"
    path.write_text(json.dumps({"development": []}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_case_list(path)


def test_batch_counts_every_case_in_the_denominator(tmp_path):
    config = fake_config(tmp_path)
    outcomes = {
        "a1": {"status": "passed", "plan_passed": True, "first_passed": False, "final_visible_passed": True,
               "repairs_used": 1, "model_calls": 10, "tool_calls": 20, "total_tokens": 1000,
               "elapsed_seconds": 60.0, "run_dir": str(tmp_path / "runs/r1")},
        "h1": {"status": "failed", "plan_passed": False, "first_passed": None, "final_visible_passed": False,
               "repairs_used": 0, "model_calls": 12, "tool_calls": 40, "total_tokens": None,
               "elapsed_seconds": 30.0, "run_dir": str(tmp_path / "runs/r2")},
    }
    cases = [{"split": "easy", "uid": "a1"}, {"split": "human", "uid": "h1"}, {"split": "easy", "uid": "missing"}]
    seen = []

    def run_one(config, case):
        seen.append(case.planner.uid)
        assert not hasattr(case.planner, "constraints")
        return outcomes[case.planner.uid]

    result = run_batch(config, cases, run_one, label="test")
    assert seen == ["a1", "h1"]
    assert result["cases"] == 3 and result["passed"] == 1 and result["pass_rate"] == pytest.approx(0.333)
    assert result["first_passed"] == 0 and result["repaired_to_pass"] == 1
    assert result["statuses"] == {"passed": 1, "failed": 1, "error": 1}
    assert result["mean_model_calls"] == 11.0 and result["mean_total_tokens"] == 1000.0
    folder = Path(result["batch_dir"])
    table = (folder / "summary.md").read_text(encoding="utf-8")
    assert "1/3 = 33.3%" in table and "easy/missing" in table and "query not found" in table
    assert len(json.loads((folder / "summary.json").read_text(encoding="utf-8"))["rows"]) == 3


def test_summary_with_no_cases_does_not_divide_by_zero():
    assert summarise([], total=0)["pass_rate"] == 0.0


# -- 6.5 parallel cases, 6.6 resume ---------------------------------------------------

def outcome_for(uid, status="passed"):
    return {"status": status, "plan_passed": status == "passed", "first_passed": status == "passed",
            "final_visible_passed": True, "model_calls": 1, "tool_calls": 1, "total_tokens": 10,
            "elapsed_seconds": 1.0, "run_dir": f"runs/{uid}"}


def test_parallel_batch_keeps_case_order_and_same_summary(tmp_path):
    import threading
    config = fake_config(tmp_path)
    cases = [{"split": "easy", "uid": "a1"}, {"split": "easy", "uid": "a2"}, {"split": "human", "uid": "h1"}]
    both_running = threading.Barrier(2, timeout=5)

    def run_one(config, case):
        if case.planner.uid in ("a1", "a2"):
            both_running.wait()  # proves two cases really run at the same time
        return outcome_for(case.planner.uid, "exhausted" if case.planner.uid == "a2" else "passed")

    parallel = run_batch(config, cases, run_one, folder=tmp_path / "p", workers=2)
    serial = run_batch(config, cases, lambda c, case: outcome_for(
        case.planner.uid, "exhausted" if case.planner.uid == "a2" else "passed"), folder=tmp_path / "s")
    rows = json.loads((tmp_path / "p/summary.json").read_text(encoding="utf-8"))["rows"]
    assert [row["uid"] for row in rows] == ["a1", "a2", "h1"]
    for key in ("passed", "pass_rate", "statuses", "mean_model_calls"):
        assert parallel[key] == serial[key]
    assert parallel["workers"] == 2


def test_resume_reruns_only_unfinished_and_errored_cases(tmp_path):
    config = fake_config(tmp_path)
    cases = [{"split": "easy", "uid": "a1"}, {"split": "easy", "uid": "a2"}, {"split": "human", "uid": "h1"}]
    calls = []

    def interrupted(config, case):
        calls.append(case.planner.uid)
        if case.planner.uid == "a2":
            raise RuntimeError("gateway down")  # -> error, will be rerun
        if case.planner.uid == "h1":
            raise KeyboardInterrupt
        return outcome_for(case.planner.uid)

    first = run_batch(config, cases, interrupted, label="L", folder=tmp_path / "b")
    assert first["finished"] == 3 and first["statuses"] == {"passed": 1, "error": 1, "cancelled": 1}
    calls.clear()

    def healthy(config, case):
        calls.append(case.planner.uid)
        return outcome_for(case.planner.uid)

    second = run_batch(config, cases, healthy, resume=tmp_path / "b")
    assert calls == ["a2", "h1"] and second["passed"] == 3 and second["label"] == "L" and second["resumed"]
    rows = json.loads((tmp_path / "b/summary.json").read_text(encoding="utf-8"))["rows"]
    assert [row["uid"] for row in rows] == ["a1", "a2", "h1"]


def test_resume_refuses_a_different_case_list(tmp_path):
    config = fake_config(tmp_path)
    run_batch(config, [{"split": "easy", "uid": "a1"}], lambda c, case: outcome_for("a1"), folder=tmp_path / "b")
    with pytest.raises(ValueError, match="different case list"):
        run_batch(config, [{"split": "human", "uid": "h1"}], lambda c, case: outcome_for("h1"),
                  resume=tmp_path / "b")
    with pytest.raises(ValueError, match="not a resumable"):
        run_batch(config, [], lambda c, case: {}, resume=tmp_path)


def test_cli_batch_parallel_options():
    from travel_agent.cli import parser
    args = parser().parse_args(["batch", "--workers", "3", "--resume", "runs/batch-x"])
    assert args.workers == 3 and args.gateway_limit is None and str(args.resume) == "runs/batch-x"
    assert parser().parse_args(["compare", "--workers", "2", "--gateway-limit", "3"]).gateway_limit == 3


def test_evaluation_list_is_unseen_reproducible_and_mostly_human(tmp_path):
    from travel_agent.cases import select_evaluation
    from tests_helpers import write_csv
    write_csv(tmp_path / "raw/easy.csv", [("e1", "北京", "南京", 2), ("e2", "上海", "杭州", 2),
                                          ("e3", "成都", "重庆", 5), ("e4", "上海", "广州", 3)])
    write_csv(tmp_path / "raw/human.csv", [("h1", "南京", "北京", 3), ("h2", "上海", "苏州", 2),
                                           ("h3", "武汉", "北京", 2), ("h4", "重庆", "成都", 1)])
    picked = select_evaluation(tmp_path, exclude=["e2"], size=4, human=3)
    assert [item["split"] for item in picked] == ["human", "human", "human", "easy"]
    uids = [item["uid"] for item in picked]
    assert "e2" not in uids and "e3" not in uids and "h4" not in uids  # excluded, 5 days, 1 day
    assert {"h1", "h2", "h3"} == set(uids[:3]) and picked == select_evaluation(tmp_path, exclude=["e2"], size=4,
                                                                             human=3)
    assert picked[0]["constraints"] == 1 and "→" in picked[0]["purpose"]


def test_committed_evaluation_list_never_overlaps_development():
    evaluation = load_case_list(ROOT / "experiments/cases.json", "evaluation")
    development = load_case_list(ROOT / "experiments/cases.json", "development")
    assert len(evaluation) == 20 and sum(item["split"] == "human" for item in evaluation) == 14
    assert not {item["uid"] for item in evaluation} & {item["uid"] for item in development}
