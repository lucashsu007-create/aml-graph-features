"""Config loading and cache keys.

Every stage writes its output under data/interim/ with a file name that carries a short
hash of the config sections it depends on. A config change therefore never reuses a
stale intermediate file.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path | None = None) -> dict:
    with open(path or ROOT / "config.yaml") as f:
        return yaml.safe_load(f)


def cfg_path(cfg: dict, key: str) -> Path:
    p = ROOT / cfg["paths"][key]
    p.mkdir(parents=True, exist_ok=True)
    return p


def cache_key(cfg: dict, *sections: str) -> str:
    payload = {s: cfg.get(s) for s in sorted(sections)}
    payload["seed"] = cfg.get("seed")
    blob = json.dumps(payload, sort_keys=True, default=str).encode()
    return hashlib.sha1(blob).hexdigest()[:10]


def stage_path(cfg: dict, stage: str, *sections: str, suffix: str = "parquet") -> Path:
    return cfg_path(cfg, "interim") / f"{stage}-{cache_key(cfg, *sections)}.{suffix}"
