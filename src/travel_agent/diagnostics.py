"""Offline environment checks and content-addressed experiment provenance."""

import csv
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import shutil
import sys

from .config import Config

RAW_HASHES = {
    "easy.csv": "cb0b7940defa8a9b260bac12bee3fb3254678883b40371c3ca8f33c5f37153e3",
    "human.csv": "2f0d61e37665a345bd428732ace6e1ce9d6de2af8d292047bcf5cc1c4f9cfc78",
    "ChinaTravel_sandbox_zh.zip": "42d95ff7b8f96574d0ee972ca77599258e4854a219617868caeb462b79c715bd",
}
DEPENDENCIES = {
    "numpy": "1.26.4", "pandas": "2.2.3", "jsonschema": "4.23.0",
    "func-timeout": "4.3.5", "json-repair": "0.30.0", "tqdm": "4.66.6", "geopy": "2.4.1",
}


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tree_hash(root: Path) -> str:
    rows = []
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if any(part in {".git", "__pycache__", ".pytest_cache", "database"} for part in relative.parts):
            continue
        if path.is_file() and not path.is_symlink() and path.name != ".DS_Store":
            rows.append((relative.as_posix(), file_hash(path)))
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def doctor(config: Config) -> dict:
    checks = []
    checks.append({"name": "python", "passed": sys.version_info[:2] == (3, 12), "detail": sys.version.split()[0]})
    packages = {}
    for package, expected in DEPENDENCIES.items():
        try:
            installed = version(package)
        except PackageNotFoundError:
            installed = None
        packages[package] = installed
        checks.append({"name": f"dependency:{package}", "passed": installed == expected, "detail": f"expected {expected}; found {installed}"})
    hashes, counts = {}, {}
    for name, expected in RAW_HASHES.items():
        path = config.data_root / "raw" / name
        actual = file_hash(path) if path.is_file() else None
        hashes[name] = actual
        checks.append({"name": f"data:{name}", "passed": actual == expected, "detail": str(path)})
        if path.is_file() and path.suffix == ".csv":
            with path.open(encoding="utf-8-sig", newline="") as stream:
                counts[path.stem] = sum(1 for _ in csv.DictReader(stream))
    for relative in ("chinatravel/evaluation/output_schema.json", "chinatravel/symbol_verification/commonsense_constraint.py", "agent_env/tools.py"):
        path = config.upstream_root / relative
        checks.append({"name": f"upstream:{relative}", "passed": path.is_file(), "detail": str(path)})
    link = config.upstream_root / "chinatravel/environment/database"
    checks.append({"name": "database_link", "passed": config.database_root.is_dir() and link.resolve() == config.database_root.resolve() and link.is_dir(), "detail": str(link.resolve())})
    return {
        "ready": all(check["passed"] for check in checks), "checks": checks,
        "python_executable": sys.executable, "packages": packages, "data_counts": counts,
        "source_fingerprint": {
            "raw_files": hashes,
            "upstream_tree_sha256": tree_hash(config.upstream_root) if config.upstream_root.is_dir() else None,
            "sandbox_tree_sha256": tree_hash(config.database_root) if config.database_root.is_dir() else None,
        },
        "cli_paths": {name: shutil.which(name) for name in ("claude", "codex")},
        "model_integration": "not_connected",
    }
