"""Shared path / config helpers for redesign package."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
REDESIGN_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REDESIGN_ROOT / "config" / "default.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    cfg_path = Path(path) if path else DEFAULT_CONFIG
    with open(cfg_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    # Resolve relative paths against repo root
    paths = cfg.get("paths", {})
    for key, val in list(paths.items()):
        p = Path(val)
        if not p.is_absolute():
            paths[key] = str((REPO_ROOT / p).resolve())
    cfg["paths"] = paths
    cfg["_repo_root"] = str(REPO_ROOT)
    return cfg


def ensure_dirs(cfg: dict[str, Any]) -> None:
    for key in (
        "canonical_jsonl",
        "canonical_parquet",
        "splits",
        "exclusions",
        "feature_cache",
        "models",
        "preprocessors",
        "metrics",
        "results",
        "runtime_log",
    ):
        p = Path(cfg["paths"][key])
        (p if p.suffix == "" else p.parent).mkdir(parents=True, exist_ok=True)


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path: str | Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
