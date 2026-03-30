from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_config(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


def resolve_path(base: str | Path, value: str) -> Path:
    value_path = Path(value)
    if value_path.is_absolute():
        return value_path
    return Path(base).resolve().parent / value_path


def resolve_cli_output_path(value: str | Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return Path.cwd() / path
