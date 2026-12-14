from __future__ import annotations

from pathlib import Path
from typing import Optional

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_config(path: Optional[str | Path] = None) -> dict:
    path = Path(path) if path is not None else PROJECT_ROOT / "config.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    cfg["_config_base"] = str(path.resolve().parent)
    return _resolve_paths(cfg, path.resolve().parent)


def _resolve_paths(cfg: dict, base: Path) -> dict:
    paths = cfg.setdefault("paths", {})
    for key, val in list(paths.items()):
        if val is None or str(val).strip() == "":
            continue
        p = Path(str(val)).expanduser()
        if not p.is_absolute():
            p = (base / p).resolve()
        paths[key] = str(p)
    return cfg


def path_of(cfg: dict, key: str) -> Path:
    return Path(cfg["paths"][key])
