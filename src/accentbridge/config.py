from __future__ import annotations

import json
import os
from pathlib import Path


def home_dir() -> Path:
    return Path(os.environ.get("ACCENTBRIDGE_HOME", Path.home() / ".accentbridge"))


def config_path() -> Path:
    return home_dir() / "config.json"


def load_config() -> dict:
    try:
        return json.loads(config_path().read_text())
    except (OSError, ValueError):
        return {}


def save_config(cfg: dict) -> None:
    try:
        p = config_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(cfg, indent=2))
    except OSError:
        pass  # config is a convenience, never fatal
