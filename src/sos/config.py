"""Paths to the data, read from config.local.toml at the repository root.

Drafted with the help of Claude Code.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Config:
    crsp_daily: Path
    ff_daily: Path
    cache: Path
    sources: dict


def load_config(path: Path | None = None) -> Config:
    path = path or ROOT / "config.local.toml"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Copy config.example.toml to config.local.toml and edit the paths."
        )
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    p = raw["paths"]

    def resolve(x: str) -> Path:
        q = Path(x)
        return q if q.is_absolute() else ROOT / q

    cfg = Config(
        crsp_daily=resolve(p["crsp_daily"]),
        ff_daily=resolve(p["ff_daily"]),
        cache=resolve(p["cache"]),
        sources=raw.get("sources", {}),
    )
    cfg.cache.mkdir(parents=True, exist_ok=True)
    return cfg
