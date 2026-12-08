import importlib.util
import json

import pytest


def test_artifacts_are_unique_and_cannot_overwrite_or_escape(tmp_path):
    assert importlib.util.find_spec("travel_agent.artifacts") is not None, "artifact store missing"
    from travel_agent.artifacts import RunArtifacts
    first = RunArtifacts(tmp_path, mode="fixture")
    second = RunArtifacts(tmp_path, mode="fixture")
    assert first.path != second.path
    first.write_json("planner/input.json", {"hello": "你好"})
    first.event("validation_started", {"version": 1})
    first.finish("invalid", {"reason": "expected negative fixture"})
    assert json.loads((first.path / "manifest.json").read_text())["mode"] == "fixture"
    assert json.loads((first.path / "manifest.json").read_text())["status"] == "invalid"
    assert json.loads((first.path / "events.jsonl").read_text().splitlines()[0])["event"] == "validation_started"
    with pytest.raises(FileExistsError):
        first.write_json("planner/input.json", {})
    with pytest.raises(ValueError):
        first.write_json("../escape.json", {})
    with pytest.raises(ValueError):
        first.write_json("manifest.json", {})
    with pytest.raises(ValueError):
        first.write_json("./events.jsonl", {})
