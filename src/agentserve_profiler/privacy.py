"""Privacy controls for captured trace payloads."""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class RedactionConfig:
    """Controls how much prompt detail is written to trace files."""

    hash_only: bool = False
    max_preview_chars: int = 240
    redact_patterns: tuple[str, ...] = field(default_factory=tuple)

    @classmethod
    def from_values(
        cls,
        *,
        hash_only: bool = False,
        max_preview_chars: int = 240,
        redact_patterns: list[str] | tuple[str, ...] | None = None,
    ) -> "RedactionConfig":
        return cls(
            hash_only=hash_only,
            max_preview_chars=max(0, int(max_preview_chars)),
            redact_patterns=tuple(redact_patterns or ()),
        )


def sanitize_blocks(
    blocks: list[dict[str, Any]],
    config: RedactionConfig,
) -> list[dict[str, Any]]:
    sanitized: list[dict[str, Any]] = []
    for block in blocks:
        item = dict(block)
        preview = str(item.get("preview") or "")
        if config.hash_only:
            item["preview"] = ""
            item["redacted"] = True
            item["redaction_mode"] = "hash_only"
        else:
            item["preview"] = redact_text(preview, config)
            item["redacted"] = item["preview"] != preview
            item["redaction_mode"] = "preview"
        sanitized.append(item)
    return sanitized


def sanitize_payload(payload: dict[str, Any], config: RedactionConfig) -> dict[str, Any]:
    """Redact string leaves in user-provided SDK payloads."""

    return _sanitize_value(payload, config)


def redact_text(text: str, config: RedactionConfig) -> str:
    if config.hash_only:
        return ""
    result = text
    for pattern in config.redact_patterns:
        try:
            result = re.sub(pattern, "[REDACTED]", result)
        except re.error:
            continue
    if config.max_preview_chars >= 0:
        result = result[: config.max_preview_chars]
    return result


def _sanitize_value(value: Any, config: RedactionConfig) -> Any:
    if isinstance(value, str):
        return redact_text(value, config)
    if isinstance(value, dict):
        return {str(key): _sanitize_value(child, config) for key, child in value.items()}
    if isinstance(value, list):
        return [_sanitize_value(item, config) for item in value]
    if isinstance(value, tuple):
        return [_sanitize_value(item, config) for item in value]
    return copy.deepcopy(value)

