import json

import pytest

from travel_agent.contracts import AgentTask
from travel_agent.data import PlannerInput
from travel_agent.extract import ExtractionError, extract_json_object, extract_plan
from travel_agent.provider import ChatProvider

PLAN = {"people_number": 1, "start_city": "上海", "target_city": "杭州",
        "itinerary": [{"day": 1, "activities": []}]}
PLAN_TEXT = json.dumps(PLAN, ensure_ascii=False, indent=2)


def test_fenced_json_block():
    assert extract_plan(f"行程如下：\n```json\n{PLAN_TEXT}\n```\n祝旅途愉快") == PLAN


def test_bare_json():
    assert extract_plan(PLAN_TEXT) == PLAN


def test_json_between_sentences_without_fence():
    assert extract_plan(f"好的，这是行程 {PLAN_TEXT} 如需调整请告诉我。") == PLAN


def test_last_valid_fenced_block_wins():
    draft = json.dumps({**PLAN, "target_city": "苏州"}, ensure_ascii=False)
    text = f"草稿：\n```json\n{draft}\n```\n修改后：\n```json\n{PLAN_TEXT}\n```"
    assert extract_plan(text)["target_city"] == "杭州"


def test_fence_without_language_tag():
    assert extract_plan(f"```\n{PLAN_TEXT}\n```") == PLAN


def test_largest_object_is_chosen_over_small_fragments():
    text = f'注意 {{"tip": 1}} 然后 {PLAN_TEXT}'
    assert extract_plan(text) == PLAN


@pytest.mark.parametrize("bad", ["", None, "没有 JSON", '```json\n{"itinerary": [\n```', "[1, 2, 3]"])
def test_unusable_answers_raise(bad):
    with pytest.raises(ExtractionError):
        extract_json_object(bad)


def test_plan_needs_itinerary_list():
    with pytest.raises(ExtractionError, match="itinerary"):
        extract_plan('{"people_number": 1}')


# --- integration with the tool loop ----------------------------------------------------

REQUEST = PlannerInput(uid="u", nature_language="上海去杭州一天", start_city="上海", target_city="杭州",
                       days=1, people_number=1)
TASK = AgentTask(role="planner", request=REQUEST, base_version=0)


class Tools:
    def catalog(self):
        return {"status": "ok", "tools": []}

    def call(self, *args, **kwargs):  # pragma: no cover - not used
        raise AssertionError


def answer(text):
    return {"choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}]}


class Script:
    def __init__(self, *texts):
        self.texts = list(texts)
        self.seen = []

    def __call__(self, model, messages, tools):
        self.seen.append([dict(m) for m in messages])
        return answer(self.texts.pop(0))


def run(*texts):
    script = Script(*texts)
    provider = ChatProvider("m", system_prompt="s", chat=script, parse_output=extract_plan)
    return provider.invoke(TASK, Tools()), script


def test_loop_returns_parsed_plan():
    result, _ = run(f"```json\n{PLAN_TEXT}\n```")
    assert result.status == "completed" and result.proposal["output"] == PLAN


def test_loop_asks_again_when_answer_has_no_json():
    result, script = run("我觉得可以去西湖", f"```json\n{PLAN_TEXT}\n```")
    assert result.status == "completed" and result.proposal["output"] == PLAN
    assert "无法使用" in script.seen[1][-1]["content"]


def test_loop_gives_up_after_same_format_error_three_times():
    result, _ = run("没有 JSON", "没有 JSON", "没有 JSON", "不会用到")
    assert result.status == "failed" and "unusable final answer" in result.proposal["error"]
