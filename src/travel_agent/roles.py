"""Fixed business responsibilities and allowed inventory tools."""

GUIDE_TOOLS = frozenset({
    "attractions_keys", "attractions_select", "attractions_id_is_open",
    "attractions_nearby", "attractions_types", "restaurants_keys", "restaurants_select",
    "restaurants_id_is_open", "restaurants_nearby", "restaurants_with_recommended_food",
    "restaurants_cuisine", "accommodations_keys", "accommodations_select",
    "accommodations_nearby", "poi_lat_lon_search",
})
DRIVER_TOOLS = frozenset({
    "intercity_transport_select", "goto", "poi_lat_lon_search",
    "attractions_id_is_open", "restaurants_id_is_open",
})
ROLE_TOOLS = {
    "guide": GUIDE_TOOLS,
    "driver": DRIVER_TOOLS,
    "steward": GUIDE_TOOLS | DRIVER_TOOLS,
    "planner": GUIDE_TOOLS | DRIVER_TOOLS,
}
