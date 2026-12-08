"""Project-level completeness checks, reported separately from official scores."""


def preflight_plan(plan: object, query: dict) -> dict:
    errors = []
    if not isinstance(plan, dict):
        return {"passed": False, "errors": ["plan must be an object"]}
    for key in ("start_city", "target_city", "people_number"):
        if key in query and plan.get(key) != query[key]:
            errors.append(f"{key} does not match the request")
    people = plan.get("people_number")
    if type(people) is not int or people <= 0:
        errors.append("people_number must be a positive integer")
    itinerary = plan.get("itinerary")
    if not isinstance(itinerary, list) or not itinerary:
        errors.append("itinerary must be a nonempty list")
    else:
        if "days" in query and len(itinerary) != query["days"]:
            errors.append("itinerary length does not match days")
        for number, day in enumerate(itinerary, 1):
            if not isinstance(day, dict):
                errors.append(f"day {number} must be an object")
                continue
            if type(day.get("day")) is not int or day["day"] != number:
                errors.append(f"day {number} must have its sequential day number")
            activities = day.get("activities")
            if not isinstance(activities, list) or not activities:
                errors.append(f"day {number} activities must be a nonempty list")
    return {"passed": not errors, "errors": errors}
