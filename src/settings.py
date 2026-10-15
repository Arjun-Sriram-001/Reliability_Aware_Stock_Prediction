"""Load YAML configuration and apply explicit RAPRED_* environment overrides."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[1]


def load_config(name: str, config_dir: str | Path | None = None) -> dict[str, Any]:
    """Load ``<name>.yaml`` and override top-level keys from RAPRED_* vars.

    For example ``cost_per_trade`` can be overridden using
    ``RAPRED_COST_PER_TRADE=0.002``. Invalid YAML or overrides fail loudly.
    """
    if Path(name).name != name or name.endswith((".yaml", ".yml")):
        raise ValueError("name must be a simple config stem, without a path or suffix")
    directory = Path(config_dir) if config_dir is not None else ROOT / "config"
    path = directory / f"{name}.yaml"
    if not path.exists():
        path = directory / f"{name}.yml"
    if not path.exists():
        raise FileNotFoundError(f"Configuration not found: {directory}/{name}.yaml")
    loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(loaded, dict):
        raise ValueError(f"Configuration root must be a mapping: {path}")
    for key, current in list(loaded.items()):
        env_key = f"RAPRED_{key.upper()}"
        if env_key not in os.environ:
            continue
        raw = os.environ[env_key]
        if isinstance(current, bool):
            loaded[key] = raw.strip().lower() in {"1", "true", "yes", "on"}
        elif isinstance(current, int) and not isinstance(current, bool):
            loaded[key] = int(raw)
        elif isinstance(current, float):
            loaded[key] = float(raw)
        elif isinstance(current, list):
            loaded[key] = [item.strip() for item in raw.split(",") if item.strip()]
        else:
            loaded[key] = raw
    return loaded
