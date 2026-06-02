"""Heuristic task categorization for agent-serving workload patterns."""

from __future__ import annotations

from typing import Any

from agentserve_profiler.profiler.event_recorder import DEFAULT_CLASSIFICATION


def classify_task(row: dict[str, Any], config: dict[str, Any] | None = None) -> str:
    cfg = dict(DEFAULT_CLASSIFICATION)
    cfg.update(config or {})

    e2e = _float(row.get("e2e_latency"))
    tool_time = _float(row.get("total_tool_time"))
    llm_time = _float(row.get("total_llm_time"))
    prefill = _float(row.get("total_prefill_time"))
    decode = _float(row.get("total_decode_time"))
    queue_wait = _float(row.get("queue_wait_time"))
    tool_calls = int(_float(row.get("num_tool_calls")))
    num_turns = int(_float(row.get("num_turns")))
    growth = _float(row.get("context_growth_ratio"), default=1.0)
    avg_tool_ms = (tool_time * 1000.0 / tool_calls) if tool_calls else 0.0
    max_tool_ms = _float(row.get("max_tool_latency_ms"))

    if tool_calls >= int(cfg["min_tool_calls_for_loop"]) and avg_tool_ms <= float(
        cfg["short_tool_latency_ms"]
    ):
        if num_turns >= 2:
            return "short_tool_loop"
    if e2e > 0 and tool_time / e2e >= float(cfg["tool_time_ratio_threshold"]):
        if max_tool_ms >= float(cfg["long_tool_threshold_ms"]) or avg_tool_ms >= float(
            cfg["long_tool_threshold_ms"]
        ):
            return "long_tool_execution"
    if growth >= float(cfg["context_growth_ratio_threshold"]):
        return "context_growing"
    if row.get("shared_context") or row.get("num_agents_sharing_prefix", 0):
        return "multi_agent_or_shared_context"
    if e2e > 0 and (llm_time / e2e >= 0.45 or prefill + decode >= tool_time + queue_wait):
        return "llm_dominant"
    return "unknown"


def dominant_bottleneck(row: dict[str, Any]) -> str:
    buckets = {
        "prefill": _float(row.get("total_prefill_time")),
        "decode": _float(row.get("total_decode_time")),
        "tool_waiting": _float(row.get("total_tool_time")),
        "kv_reload": _float(row.get("total_kv_reload_time")),
        "llm": _float(row.get("total_llm_time")),
    }
    if buckets["prefill"] or buckets["decode"]:
        buckets.pop("llm", None)
    label, value = max(buckets.items(), key=lambda item: item[1])
    return label if value > 0 else "unknown"


def _float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value if value is not None else default)
    except (TypeError, ValueError):
        return default
