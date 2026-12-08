"""Stage 7.1-7.2 building blocks: the multi-question state machine, role slots, fan-out."""

import threading
import time

import pytest

from travel_agent.parallel import (DONE, FAILED, PARTIAL, RUNNING, TIMEOUT, InvalidTransition, MultiAsk, RoleSlots,
                                   as_completed, can_move, fan_out)


def test_transitions_follow_cat_cafe_table():
    assert can_move("pending", RUNNING) and can_move(RUNNING, PARTIAL) and can_move(PARTIAL, DONE)
    assert can_move(PARTIAL, TIMEOUT) and can_move(RUNNING, FAILED)
    assert not can_move(DONE, RUNNING) and not can_move(PARTIAL, FAILED) and not can_move("pending", DONE)


def test_answers_move_running_to_partial_to_done_and_ignore_strangers_and_repeats():
    ask = MultiAsk(("guide", "steward", "guide"), "晚上营业的餐厅？")
    assert ask.targets == ("guide", "steward")  # deduped
    assert ask.record("guide", {"answer": "early"}) is False and ask.late == {"guide": {"answer": "early"}}
    ask.late.clear()
    ask.start()
    assert ask.record("boss", {"answer": "x"}) is False
    assert ask.record("guide", {"answer": "知味观"}) is True and ask.status == PARTIAL
    assert ask.record("guide", {"answer": "again"}) is False and ask.answers["guide"] == {"answer": "知味观"}
    assert ask.record("steward", {"answer": "没说明"}) is True and ask.status == DONE
    assert ask.history == ["pending", RUNNING, PARTIAL, DONE] and ask.missing == []


def test_timeout_keeps_partial_answers_and_late_reply_is_never_counted():
    ask = MultiAsk(("guide", "steward"), "q")
    ask.start()
    ask.record("steward", {"answer": "a"})
    ask.expire()
    assert ask.status == TIMEOUT and ask.missing == ["guide"]
    assert ask.record("guide", {"answer": "too late"}) is False
    assert ask.late == {"guide": {"answer": "too late"}} and "guide" not in ask.answers
    ask.expire()  # idempotent on a terminal state
    with pytest.raises(InvalidTransition):
        ask.start()


def test_target_count_is_bounded():
    with pytest.raises(ValueError):
        MultiAsk((), "q")
    with pytest.raises(ValueError):
        MultiAsk(("a", "b", "c", "d"), "q")


def test_same_role_waits_different_roles_run_together():
    slots = RoleSlots()
    barrier = threading.Barrier(2, timeout=2)
    together = []

    def meet():  # only returns if two threads are inside at the same time
        together.append(barrier.wait())

    threads = [threading.Thread(target=slots.run, args=("r1", role, meet)) for role in ("guide", "steward")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(3)
    assert len(together) == 2 and slots.max_parallel == 2

    inside, peak = [0], [0]
    lock = threading.Lock()

    def work():
        with lock:
            inside[0] += 1
            peak[0] = max(peak[0], inside[0])
        time.sleep(0.05)
        with lock:
            inside[0] -= 1

    threads = [threading.Thread(target=slots.run, args=("r1", "guide", work)) for _ in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(3)
    assert peak[0] == 1 and slots.waits >= 1  # the same role never ran twice at once
    assert slots.run("r2", "guide", lambda: 42) == 42  # another run has its own slot


def test_results_arrive_in_finishing_order_and_one_failure_does_not_stop_the_rest():
    def sleeper(seconds, value):
        def work():
            time.sleep(seconds)
            return value
        return work

    def boom():
        raise RuntimeError("model down")

    got = list(as_completed({"slow": sleeper(0.15, "s"), "fast": sleeper(0.01, "f"), "bad": boom}))
    assert [item.key for item in got][-1] == "slow"
    assert {item.key: item.value for item in got if item.error is None} == {"slow": "s", "fast": "f"}
    assert isinstance(next(item for item in got if item.key == "bad").error, RuntimeError)


def test_deadline_returns_what_finished_and_hands_the_rest_to_on_late():
    late, arrived = [], threading.Event()

    def slow():
        time.sleep(0.2)
        return "late answer"

    results = fan_out({"fast": lambda: "ok", "slow": slow}, timeout=0.05,
                      on_late=lambda finished: (late.append(finished), arrived.set()))
    assert set(results) == {"fast"} and results["fast"].value == "ok"
    assert arrived.wait(2) and late[0].key == "slow" and late[0].value == "late answer"


def test_observers_follow_work_into_worker_threads():
    from travel_agent import live
    seen = []
    with live.observe(lambda kind, data: seen.append(kind)):
        fan_out({"a": lambda: live.emit("from_thread")})
    assert seen == ["from_thread"]
