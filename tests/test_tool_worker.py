"""Fixes from the 12/2 comparison run: tool filters and *_keys results (no dataset needed)."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "travel_agent"))
from _tool_worker import apply_filters, json_safe  # noqa: E402  (the worker runs as a plain script)

HOTELS = pd.DataFrame({"name": ["甲", "乙", "丙"], "price": [500, 900, None], "numbed": [1, 2, 2]})
TRAINS = pd.DataFrame({"TrainID": ["G1", "G2"], "Cost": [300.0, 200.0]})


def names(frame):
    return list(frame["name"])


def test_numeric_strings_are_compared_as_numbers():
    assert names(apply_filters(HOTELS, [{"field": "price", "op": "le", "value": "800"}], None)) == ["甲"]
    assert names(apply_filters(HOTELS, [{"field": "numbed", "op": "ge", "value": "2"}], "price")) == ["乙", "丙"]


def test_non_numeric_value_on_a_numeric_column_is_explained():
    with pytest.raises(ValueError, match="'price' is numeric"):
        apply_filters(HOTELS, [{"field": "price", "op": "le", "value": "便宜"}], None)


def test_unknown_fields_name_the_available_columns():
    with pytest.raises(ValueError, match=r"sort_by 'price'.*'Cost'"):
        apply_filters(TRAINS, [], "price")
    with pytest.raises(ValueError, match=r"filter field 'price'.*'TrainID'"):
        apply_filters(TRAINS, [{"field": "price", "op": "le", "value": 250}], None)
    assert list(apply_filters(TRAINS, [], "Cost")["TrainID"]) == ["G2", "G1"]


def test_contains_and_bad_ops():
    assert names(apply_filters(HOTELS, [{"field": "name", "op": "contains", "value": "乙"}], None)) == ["乙"]
    with pytest.raises(ValueError, match="unsupported filter op"):
        apply_filters(HOTELS, [{"field": "name", "op": "like", "value": "乙"}], None)


def test_json_safe_handles_type_objects_from_keys_tools():
    keys = [("price", np.int64), ("name", str), ("numbed", np.dtype("int64")), ("score", np.float64(1.5))]
    assert json.loads(json.dumps(json_safe(keys))) == [["price", "int64"], ["name", "str"], ["numbed", "int64"],
                                                       ["score", 1.5]]
