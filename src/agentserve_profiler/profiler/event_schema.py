"""Unified event schema for scheduling and KV-cache workload profiling."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any


EVENT_TYPES = {
    "task_arrive",
    "task_admit",
    "llm_prefill_start",
    "llm_prefill_end",
    "decode_start",
    "decode_token",
    "decode_end",
    "tool_call_start",
    "tool_call_end",
    "task_resume",
    "kv_cache_hit",
    "kv_cache_miss",
    "kv_cache_insert",
    "kv_cache_evict",
    "kv_cache_offload",
    "kv_cache_reload",
    "task_finish",
    "runtime_sample",
}

STAGES = {
    "queued",
    "prefill",
    "decode",
    "tool_call",
    "tool_wait",
    "resume",
    "finished",
    "kv_reload",
}

SEGMENT_TYPES = {
    "cached_input",
    "new_input",
    "system_prompt",
    "tool_schema",
    "user_instruction",
    "conversation_history",
    "retrieved_context",
    "tool_observation",
    "agent_scratchpad",
    "unknown",
}


@dataclass(slots=True)
class ProfilerEvent:
    """One normalized profiler event.

    The top-level fields intentionally mirror the user-facing schema in the
    profiler README. Backend-specific details remain in ``metadata`` so current
    benchmark runners can emit best-effort records without growing new public
    APIs for every engine.
    """

    ts: float = field(default_factory=time.time)
    event_type: str = ""
    task_id: str = ""
    request_id: str | None = None
    agent_id: str | None = None
    turn_id: int | None = None
    stage: str | None = None
    tool_name: str | None = None
    token_len: int | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    kv_tokens: int | None = None
    kv_bytes: int | None = None
    cache_hit_tokens: int | None = None
    cache_miss_tokens: int | None = None
    cache_hit_ratio: float | None = None
    gpu_mem_allocated: int | None = None
    gpu_mem_reserved: int | None = None
    gpu_util: float | None = None
    batch_size: int | None = None
    queue_len: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    run_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ts": self.ts,
            "event_type": self.event_type,
            "task_id": self.task_id,
            "request_id": self.request_id,
            "agent_id": self.agent_id,
            "turn_id": self.turn_id,
            "stage": self.stage,
            "tool_name": self.tool_name,
            "token_len": self.token_len,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "kv_tokens": self.kv_tokens,
            "kv_bytes": self.kv_bytes,
            "cache_hit_tokens": self.cache_hit_tokens,
            "cache_miss_tokens": self.cache_miss_tokens,
            "cache_hit_ratio": self.cache_hit_ratio,
            "gpu_mem_allocated": self.gpu_mem_allocated,
            "gpu_mem_reserved": self.gpu_mem_reserved,
            "gpu_util": self.gpu_util,
            "batch_size": self.batch_size,
            "queue_len": self.queue_len,
            "metadata": self.metadata,
            "run_id": self.run_id,
        }

    @classmethod
    def from_dict(cls, row: dict[str, Any]) -> "ProfilerEvent":
        metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
        return cls(
            ts=_float(row.get("ts"), row.get("timestamp"), default=time.time()),
            event_type=str(row.get("event_type") or row.get("type") or ""),
            task_id=str(row.get("task_id") or row.get("agent_id") or row.get("pid") or "unknown"),
            request_id=_optional_str(row.get("request_id")),
            agent_id=_optional_str(row.get("agent_id")),
            turn_id=_optional_int(row.get("turn_id")),
            stage=_optional_str(row.get("stage")),
            tool_name=_optional_str(row.get("tool_name")),
            token_len=_optional_int(row.get("token_len")),
            input_tokens=_optional_int(row.get("input_tokens")),
            output_tokens=_optional_int(row.get("output_tokens")),
            kv_tokens=_optional_int(row.get("kv_tokens")),
            kv_bytes=_optional_int(row.get("kv_bytes")),
            cache_hit_tokens=_optional_int(row.get("cache_hit_tokens")),
            cache_miss_tokens=_optional_int(row.get("cache_miss_tokens")),
            cache_hit_ratio=_optional_float(row.get("cache_hit_ratio")),
            gpu_mem_allocated=_optional_int(row.get("gpu_mem_allocated")),
            gpu_mem_reserved=_optional_int(row.get("gpu_mem_reserved")),
            gpu_util=_optional_float(row.get("gpu_util")),
            batch_size=_optional_int(row.get("batch_size")),
            queue_len=_optional_int(row.get("queue_len")),
            metadata=dict(metadata),
            run_id=_optional_str(row.get("run_id") or metadata.get("run_id")),
        )


def event_stage(event_type: str) -> str | None:
    if event_type in {"task_arrive", "task_admit"}:
        return "queued"
    if event_type.startswith("llm_prefill"):
        return "prefill"
    if event_type.startswith("decode"):
        return "decode"
    if event_type.startswith("tool_call"):
        return "tool_wait"
    if event_type == "task_resume":
        return "resume"
    if event_type == "task_finish":
        return "finished"
    if event_type == "kv_cache_reload":
        return "kv_reload"
    return None


def canonical_segment_type(value: Any) -> str:
    raw = str(value or "unknown").strip().lower()
    aliases = {
        "message_text": "conversation_history",
        "user": "user_instruction",
        "assistant": "conversation_history",
        "assistant_tool_use": "agent_scratchpad",
        "tool_result": "tool_observation",
        "tool_use": "agent_scratchpad",
        "context": "retrieved_context",
        "retrieval": "retrieved_context",
        "retrieved_docs": "retrieved_context",
        "scratchpad": "agent_scratchpad",
        "history": "conversation_history",
        "system": "system_prompt",
        "tools": "tool_schema",
        "cached": "cached_input",
        "cache_hit": "cached_input",
        "cached_input_tokens": "cached_input",
        "new": "new_input",
        "cache_miss": "new_input",
        "new_input_tokens": "new_input",
    }
    raw = aliases.get(raw, raw)
    return raw if raw in SEGMENT_TYPES else "unknown"


def _optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value)
    return text if text else None


def _optional_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _optional_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _float(*values: Any, default: float = 0.0) -> float:
    for value in values:
        if value is None or value == "":
            continue
        try:
            return float(value)
        except (TypeError, ValueError):
            continue
    return default
