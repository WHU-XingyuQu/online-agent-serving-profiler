"""Prompt and OpenAI-compatible payload extraction helpers."""

from __future__ import annotations

import json
from hashlib import sha256
from typing import Any, Iterable


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest(text: str) -> str:
    return sha256(text.encode("utf-8", errors="replace")).hexdigest()


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def extract_openai_prompt_blocks(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract stable logical prompt blocks from OpenAI-style request JSON."""

    blocks: list[dict[str, Any]] = []

    def add(kind: str, text: str, **extra: Any) -> None:
        if not text:
            return
        blocks.append(
            {
                "block_index": len(blocks),
                "kind": kind,
                "sha256": digest(text),
                "chars": len(text),
                "token_estimate": estimate_tokens(text),
                "preview": text[:240],
                **extra,
            }
        )

    for idx, tool in enumerate(payload.get("tools") or []):
        if isinstance(tool, dict):
            add(
                "tool_schema",
                canonical_json(tool),
                role="tool_schema",
                name=_tool_name(tool, fallback=str(idx)),
            )

    for msg_index, message in enumerate(_iter_messages(payload)):
        role = str(message.get("role") or "")
        common = {"role": role, "message_index": msg_index}
        content = message.get("content")
        if role == "system":
            for content_index, text in enumerate(_content_text_parts(content)):
                add("system_prompt", text, content_index=content_index, **common)
        elif role == "tool":
            add(
                "tool_result",
                "\n".join(_content_text_parts(content)),
                content_index=0,
                tool_use_id=str(message.get("tool_call_id") or ""),
                name=str(message.get("name") or ""),
                **common,
            )
        else:
            for content_index, text in enumerate(_content_text_parts(content)):
                add("message_text", text, content_index=content_index, **common)

        for call_index, call in enumerate(message.get("tool_calls") or []):
            if isinstance(call, dict):
                function = call.get("function") if isinstance(call.get("function"), dict) else {}
                add(
                    "assistant_tool_use",
                    canonical_json(call),
                    content_index=call_index,
                    tool_use_id=str(call.get("id") or ""),
                    name=str(function.get("name") or call.get("name") or ""),
                    **common,
                )

    return blocks


def _iter_messages(payload: dict[str, Any]) -> Iterable[dict[str, Any]]:
    for message in payload.get("messages") or []:
        if isinstance(message, dict):
            yield message
    for item in payload.get("input") or []:
        if isinstance(item, dict):
            yield item


def _content_text_parts(content: Any) -> list[str]:
    if content is None:
        return []
    if isinstance(content, str):
        return [content]
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                text = item.get("text") or item.get("input_text") or item.get("output_text")
                if isinstance(text, str):
                    parts.append(text)
                elif item.get("type") in {"image_url", "input_image"}:
                    parts.append(canonical_json(item))
        return parts
    if isinstance(content, dict):
        text = content.get("text") or content.get("input_text") or content.get("output_text")
        if isinstance(text, str):
            return [text]
        return [canonical_json(content)]
    return [str(content)]


def _tool_name(tool: dict[str, Any], *, fallback: str) -> str:
    if isinstance(tool.get("function"), dict):
        return str(tool["function"].get("name") or fallback)
    return str(tool.get("name") or fallback)


def usage_from_openai_response(payload: dict[str, Any]) -> dict[str, Any]:
    usage = payload.get("usage")
    if not isinstance(usage, dict):
        return {}
    prompt_tokens = int(float(usage.get("prompt_tokens") or usage.get("input_tokens") or 0))
    completion_tokens = int(
        float(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
    )
    cached_tokens = 0
    details = usage.get("prompt_tokens_details") or usage.get("input_tokens_details")
    if isinstance(details, dict):
        cached_tokens = int(float(details.get("cached_tokens") or 0))
    elif usage.get("cached_tokens") is not None:
        cached_tokens = int(float(usage.get("cached_tokens") or 0))
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": int(float(usage.get("total_tokens") or prompt_tokens + completion_tokens)),
        "cached_tokens": cached_tokens,
        "cache_hit_rate": cached_tokens / prompt_tokens if prompt_tokens > 0 else None,
    }

