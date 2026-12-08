"""Explicit project paths. Importing this module creates no files."""

from dataclasses import dataclass, field
import math
from pathlib import Path
import tomllib


MODEL_ROLES = ("planner", "steward", "guide", "driver")


@dataclass(frozen=True)
class Config:
    project_root: Path
    data_root: Path
    runs_dir: Path
    timeout_seconds: float
    split: str
    uid: str
    models: dict[str, str] = field(default_factory=dict)  # role -> model, from [models]
    fallbacks: dict[str, tuple[str, ...]] = field(default_factory=dict)  # stage 7.8: role -> backup models
    draft_models: tuple[str, ...] = ()  # stage 7.2: models for parallel drafts, from [drafts] models

    def model_for(self, role: str) -> str:
        """Step 3.1: the model a role uses; a missing entry is a configuration error, never a guess."""
        if role not in MODEL_ROLES:
            raise ValueError(f"unknown role for [models]: {role}")
        model = self.models.get(role)
        if not model:
            raise ValueError(f"travel.toml [models] has no model for role {role!r}; add {role} = \"<model>\"")
        return model

    def fallbacks_for(self, role: str) -> list[str]:
        return list(self.fallbacks.get(role, ()))

    def drafts_models(self, count: int) -> list[str]:
        """Stage 7.2: [drafts] models if given, else the driver, guide and steward models (different families)."""
        pool = list(self.draft_models) or list(dict.fromkeys(
            self.model_for(role) for role in ("driver", "guide", "steward")))
        return [pool[index % len(pool)] for index in range(count)]

    @property
    def upstream_root(self) -> Path:
        return self.data_root / "upstream/ChinaTravel/ChinaTravel-main"

    @property
    def database_root(self) -> Path:
        return self.data_root / "sandbox/database"


def load_config(path: Path | str = "travel.toml") -> Config:
    path = Path(path).expanduser().resolve()
    with path.open("rb") as stream:
        document = tomllib.load(stream)
    root = path.parent
    paths = document.get("paths", {})
    data_root = (root / paths.get("data_root", "../data")).resolve()
    runs_dir = (root / paths.get("runs_dir", "runs")).resolve()
    if runs_dir == root or not runs_dir.is_relative_to(root):
        raise ValueError("runs_dir must be a child directory inside this project")
    if runs_dir.is_relative_to(data_root) or data_root.is_relative_to(runs_dir):
        raise ValueError("runs_dir must be separate from source data")
    timeout = document.get("runtime", {}).get("timeout_seconds", 30)
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout_seconds must be positive and finite")
    experiment = document.get("experiment", {})
    split = experiment.get("split", "easy")
    if split not in {"easy", "human"}:
        raise ValueError("split must be easy or human")
    models = document.get("models", {})
    if not isinstance(models, dict):
        raise ValueError("[models] must be a table of role = \"model\"")
    unknown = sorted(set(models) - set(MODEL_ROLES))
    if unknown:
        raise ValueError(f"[models] has unknown roles {unknown}; allowed: {list(MODEL_ROLES)}")
    for role, model in models.items():
        if not isinstance(model, str) or not model.strip():
            raise ValueError(f"[models] {role} must be a nonempty model name")
    fallbacks = document.get("fallbacks", {})
    if not isinstance(fallbacks, dict) or any(
            role not in MODEL_ROLES or not isinstance(value, list) or not all(isinstance(item, str) and item
                                                                            for item in value)
            for role, value in fallbacks.items()):
        raise ValueError("[fallbacks] must map roles to lists of model names, e.g. driver = [\"auto/kimi-k3\"]")
    drafts = document.get("drafts", {}).get("models", [])
    if not isinstance(drafts, list) or not all(isinstance(item, str) and item for item in drafts):
        raise ValueError("[drafts] models must be a list of model names")
    return Config(
        root, data_root, runs_dir, float(timeout), split,
        experiment.get("uid", "e20241028160248698752"), dict(models),
        {role: tuple(value) for role, value in fallbacks.items()}, tuple(drafts),
    )
