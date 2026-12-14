"""Configuration loading.

Order of precedence (later wins):
1. ``configs/default.yaml`` (shipped)
2. ``configs/local.yaml`` (optional, git-ignored)
3. ``APEX_CONFIG`` env var pointing to another YAML file
4. ``APEX_<SECTION>__<KEY>`` environment variables, e.g. ``APEX_DATA__MODE=demo``,
   ``APEX_LLM__MODEL=llama3.2:3b``, ``APEX_APP__PORT=8060``.
"""

from __future__ import annotations

import copy
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONFIG_DIR = PROJECT_ROOT / "configs"


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _coerce(value: str) -> Any:
    """Parse an environment string with YAML semantics (numbers, booleans, lists)."""
    try:
        return yaml.safe_load(value)
    except yaml.YAMLError:
        return value


def _env_overrides(prefix: str = "APEX_") -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    for name, raw in os.environ.items():
        if not name.startswith(prefix) or "__" not in name:
            continue
        path = name[len(prefix):].lower().split("__")
        node = overrides
        for part in path[:-1]:
            node = node.setdefault(part, {})
        node[path[-1]] = _coerce(raw)
    return overrides


class Settings:
    """Thin, read-mostly wrapper around the merged configuration dictionary."""

    def __init__(self, data: dict[str, Any], project_root: Path = PROJECT_ROOT) -> None:
        self._data = data
        self.project_root = project_root

    # ------------------------------------------------------------------ access
    def get(self, dotted: str, default: Any = None) -> Any:
        node: Any = self._data
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def section(self, name: str) -> dict[str, Any]:
        return copy.deepcopy(self._data.get(name, {}))

    def as_dict(self) -> dict[str, Any]:
        return copy.deepcopy(self._data)

    def with_overrides(self, overrides: dict[str, Any]) -> Settings:
        return Settings(_deep_merge(self._data, overrides), self.project_root)

    # --------------------------------------------------------------- shortcuts
    @property
    def data_root(self) -> Path:
        root = Path(self.get("data.root", "data"))
        return root if root.is_absolute() else self.project_root / root

    @property
    def data_mode(self) -> str:
        return str(self.get("data.mode", "auto")).lower()

    @property
    def seed(self) -> int:
        return int(self.get("models.random_seed", 42))


def load_settings(config_dir: Path = CONFIG_DIR) -> Settings:
    data: dict[str, Any] = {}
    for name in ("default.yaml", "local.yaml"):
        path = config_dir / name
        if path.exists():
            with path.open("r", encoding="utf-8") as fh:
                data = _deep_merge(data, yaml.safe_load(fh) or {})
    extra = os.environ.get("APEX_CONFIG")
    if extra and Path(extra).exists():
        with Path(extra).open("r", encoding="utf-8") as fh:
            data = _deep_merge(data, yaml.safe_load(fh) or {})
    data = _deep_merge(data, _env_overrides())
    return Settings(data)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return load_settings()


def reset_settings() -> None:
    """Clear the cached settings (used by tests and the Settings page)."""
    get_settings.cache_clear()
