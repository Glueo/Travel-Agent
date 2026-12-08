"""Step 4.4: the Chinese itinerary table, with a total that matches the budget arithmetic."""

from travel_agent.itinerary import render_itinerary
from travel_agent.review import plan_total_cost

PLAN = {"people_number": 2, "start_city": "上海", "target_city": "杭州", "itinerary": [
    {"day": 1, "activities": [
        {"type": "train", "TrainID": "G7311", "start": "上海虹桥站", "end": "杭州东站", "start_time": "08:00",
         "end_time": "09:00", "price": 73, "tickets": 2, "cost": 146, "transports": []},
        {"type": "attraction", "position": "西湖风景名胜区", "start_time": "09:40", "end_time": "12:00",
         "price": 0, "tickets": 2, "cost": 0, "transports": [
             {"start": "杭州东站", "end": "西湖风景名胜区", "mode": "taxi", "start_time": "09:05",
              "end_time": "09:35", "price": 40, "cars": 1, "cost": 40}]},
        {"type": "lunch", "position": "楼外楼", "start_time": "12:10", "end_time": "13:10", "price": 150,
         "cost": 300, "transports": [
             {"mode": "walk", "start_time": "12:00", "cost": 0}]},
    ]}]}

EXPECTED = """# 行程：上海 → 杭州（2 人，1 天）

## 第 1 天

| 时间 | 类型 | 地点 / 车次 | 前往方式 | 活动费用（元） |
|---|---|---|---|---|
| 08:00–09:00 | 火车 | G7311 上海虹桥站 → 杭州东站 | — | 146 |
| 09:40–12:00 | 景点 | 西湖风景名胜区 | 09:05 出发，打车，40 元 | 0 |
| 12:10–13:10 | 午餐 | 楼外楼 | 12:00 出发，步行，0 元 | 300 |

**费用合计：486 元**（其中市内交通 40 元）
"""


def test_itinerary_snapshot():
    assert render_itinerary(PLAN) == EXPECTED


def test_total_matches_budget_arithmetic():
    assert plan_total_cost(PLAN) == 486


def test_broken_plan_still_renders():
    assert "费用合计：0 元" in render_itinerary({"itinerary": "wrong"})
