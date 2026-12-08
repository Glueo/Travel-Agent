import importlib.util
from pathlib import Path

import pytest


@pytest.mark.integration
def test_doctor_reports_real_dependencies_and_snapshot_hashes():
    assert importlib.util.find_spec("travel_agent.diagnostics") is not None, "doctor missing"
    from travel_agent.config import load_config
    from travel_agent.diagnostics import doctor
    config = load_config(Path(__file__).resolve().parents[1] / "travel.toml")
    result = doctor(config)
    assert result["ready"] is True
    assert result["data_counts"] == {"easy": 300, "human": 154}
    assert len(result["source_fingerprint"]["raw_files"]) == 3
    assert result["source_fingerprint"]["upstream_tree_sha256"]
    assert result["source_fingerprint"]["sandbox_tree_sha256"]
    assert result["model_integration"] == "not_connected"


def test_missing_data_produces_actionable_diagnostic(tmp_path):
    from travel_agent.config import load_config
    from travel_agent.diagnostics import doctor
    path = tmp_path / "travel.toml"
    path.write_text('[paths]\ndata_root="missing"\n')
    result = doctor(load_config(path))
    assert result["ready"] is False
    assert any("data" in item["name"] for item in result["checks"] if not item["passed"])
