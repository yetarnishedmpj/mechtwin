"""Common helper utilities."""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from typing import Any


def to_dict(value: Any) -> dict[str, Any]:
    """Convert a dataclass-like object into a plain dictionary."""

    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, dict):
        return value
    raise TypeError(f"Unsupported value type for to_dict: {type(value)!r}")
