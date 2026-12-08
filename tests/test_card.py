"""Step 3.2: the requirement card."""

import pytest

from travel_agent.contracts import RequirementCard

VALID = {
    "start_city": "上海", "target_city": "杭州", "days": 3, "people_number": 2,
    "hard": {"budget": 4000, "must_visit": ["西湖"], "attraction_types": ["博物馆"], "must_eat": [],
             "cuisines": ["西湖醋鱼"], "hotel_features": ["湖景房"], "intercity_transport": "train",
             "innercity_transport": None, "other": []},
    "preferences": {"pace": "relaxed", "notes": ["不要特种兵"]},
}


def test_valid_card_round_trips_and_keeps_hard_apart_from_preferences():
    card = RequirementCard.from_dict(VALID)
    assert card.hard.budget == 4000.0 and card.hard.must_visit == ("西湖",)
    assert card.hard.intercity_transport == "train" and card.preferences.pace == "relaxed"
    data = card.to_dict()
    assert data["hard"]["cuisines"] == ["西湖醋鱼"] and data["preferences"]["notes"] == ["不要特种兵"]
    assert RequirementCard.from_dict(data) == card


def test_missing_optional_lists_default_to_empty():
    card = RequirementCard.from_dict({**VALID, "hard": {"budget": None}, "preferences": {}})
    assert card.hard.must_visit == () and card.hard.budget is None and card.preferences.pace is None


@pytest.mark.parametrize("key", ["start_city", "days", "hard", "preferences"])
def test_missing_field_is_rejected(key):
    data = {k: v for k, v in VALID.items() if k != key}
    with pytest.raises(ValueError, match=key):
        RequirementCard.from_dict(data)


@pytest.mark.parametrize("hard, message", [
    ({"budget": -1}, "budget"),
    ({"budget": True}, "budget"),
    ({"must_visit": "西湖"}, "must_visit"),
    ({"intercity_transport": "bus"}, "intercity_transport"),
])
def test_bad_hard_requirements_are_rejected(hard, message):
    with pytest.raises(ValueError, match=message):
        RequirementCard.from_dict({**VALID, "hard": hard})


def test_bad_people_number_is_rejected():
    with pytest.raises(ValueError, match="people_number"):
        RequirementCard.from_dict({**VALID, "people_number": 0})
