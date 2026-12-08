import importlib.util
from pathlib import Path

import pytest


def test_paths_are_relative_to_config_not_current_directory(tmp_path, monkeypatch):
    assert importlib.util.find_spec("travel_agent.config") is not None, "config loader missing"
    from travel_agent.config import load_config
    project = tmp_path / "project"
    project.mkdir()
    path = project / "travel.toml"
    path.write_text('[paths]\ndata_root="../shared"\nruns_dir="runs"\n[runtime]\ntimeout_seconds=5\n')
    monkeypatch.chdir(tmp_path)
    config = load_config(path)
    assert config.data_root == tmp_path / "shared"
    assert config.runs_dir == project / "runs"
    assert config.timeout_seconds == 5
    assert not config.runs_dir.exists()


@pytest.mark.parametrize("text", [
    '[paths]\nruns_dir="../outside"',
    '[paths]\nruns_dir="."',
    '[runtime]\ntimeout_seconds=0',
    '[runtime]\ntimeout_seconds=nan',
])
def test_bad_configuration_is_rejected(tmp_path, text):
    assert importlib.util.find_spec("travel_agent.config") is not None
    from travel_agent.config import load_config
    path = tmp_path / "travel.toml"
    path.write_text(text)
    with pytest.raises(ValueError):
        load_config(path)


# Step 3.1: one model per role


def test_project_config_gives_each_role_its_model():
    from travel_agent.config import load_config
    config = load_config(Path(__file__).resolve().parents[1] / "travel.toml")
    assert config.model_for("steward") == "auto/deepseek-v4.1-flash"
    assert config.model_for("guide") == "auto/kimi-k3"
    assert config.model_for("driver") == "auto/glm-5.3"
    assert config.model_for("planner") == "auto/deepseek-v4.1-flash"


def test_missing_role_model_is_a_clear_error(tmp_path):
    from travel_agent.config import load_config
    path = tmp_path / "travel.toml"
    path.write_text('[models]\nsteward = "m1"\nguide = "m2"\n', encoding="utf-8")
    config = load_config(path)
    with pytest.raises(ValueError, match="driver"):
        config.model_for("driver")


@pytest.mark.parametrize("text", ['[models]\nchef = "m"', '[models]\nguide = ""', 'models = "m"'])
def test_bad_models_table_is_rejected(tmp_path, text):
    from travel_agent.config import load_config
    path = tmp_path / "travel.toml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(path)
