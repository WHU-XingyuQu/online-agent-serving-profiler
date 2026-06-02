"""Trace aggregation used by rules, diff, and reports."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from agentserve_profiler.io import load_trace, percentile
from agentserve_profiler.schema import TraceEvent


def summarize_trace(path_or_run_dir: str | Path) -> dict[str, Any]:
    events = load_trace(path_or_run_dir)
    spans = build_spans(events)
    llm_spans = [span for span in spans if span["category"] == "llm"]
    tool_spans = [span for span in spans if span["category"] == "tool"]
    block_events = [event for event in events if event.name == "prompt.block"]
    runtime_events = [event for event in events if event.name == "runtime.sample"]
    scheduler_events = [event for event in events if event.category == "scheduler"]
    kv_events = [event for event in events if event.category == "kv"]

    prompt_tokens = 0.0
    cached_tokens = 0.0
    prompt_estimates: list[float] = []
    admission_waits: list[float] = []
    server_waits: list[float] = []
    status_counts: Counter[str] = Counter()
    for span in llm_spans:
        payload = span.get("end_payload") or span.get("start_payload") or {}
        usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
        prompt_tokens += _float(usage.get("prompt_tokens"))
        cached_tokens += _float(usage.get("cached_tokens"))
        prompt_estimates.append(
            _first_float(payload.get("prompt_token_estimate"), payload.get("prompt_tokens"), 0)
        )
        status_counts[str(payload.get("status") or payload.get("status_code") or "ok")] += 1
        admission = payload.get("admission") if isinstance(payload.get("admission"), dict) else {}
        if admission:
            admission_waits.append(_float(admission.get("wait_s")))
        metrics_delta = payload.get("metrics_delta") if isinstance(payload.get("metrics_delta"), dict) else {}
        if metrics_delta.get("server_wait_avg_s") is not None:
            server_waits.append(_float(metrics_delta.get("server_wait_avg_s")))

    block_kind_counts = Counter(str(event.payload.get("kind") or "") for event in block_events)
    tool_result_tokens = sum(
        _float(event.payload.get("token_estimate"))
        for event in block_events
        if event.payload.get("kind") == "tool_result"
    )
    tool_result_chars = sum(
        _float(event.payload.get("chars"))
        for event in block_events
        if event.payload.get("kind") == "tool_result"
    )
    tool_names = Counter(
        str((span.get("end_payload") or span.get("start_payload") or {}).get("tool_name") or "")
        for span in tool_spans
    )

    runtime_values = [event.payload.get("runtime") for event in runtime_events]
    running_reqs = [
        _float(((runtime or {}).get("values") or {}).get("sglang:num_running_reqs"))
        for runtime in runtime_values
        if isinstance(runtime, dict)
    ]
    queue_reqs = [
        _float(((runtime or {}).get("values") or {}).get("sglang:num_queue_reqs"))
        for runtime in runtime_values
        if isinstance(runtime, dict)
    ]
    token_usage = [
        _float(((runtime or {}).get("values") or {}).get("sglang:token_usage"))
        for runtime in runtime_values
        if isinstance(runtime, dict)
    ]

    llm_durations = [_float(span.get("duration_ms")) for span in llm_spans]
    tool_durations = [_float(span.get("duration_ms")) for span in tool_spans]
    started = min((event.timestamp for event in events), default=0.0)
    ended = max((event.timestamp for event in events), default=0.0)
    return {
        "event_count": len(events),
        "span_count": len(spans),
        "elapsed_s": max(0.0, ended - started) if started and ended else 0.0,
        "request_count": len(llm_spans),
        "status_counts": dict(status_counts),
        "error_count": sum(1 for span in llm_spans if span.get("severity") == "error"),
        "agent_count": len({event.agent_id for event in events if event.agent_id}),
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "cache_hit_rate": cached_tokens / prompt_tokens if prompt_tokens > 0 else None,
        "prompt_token_estimate_sum": sum(prompt_estimates),
        "max_prompt_token_estimate": max(prompt_estimates or [0.0]),
        "llm_latency_ms": _num_summary(llm_durations),
        "tool_latency_ms": _num_summary(tool_durations),
        "admission_wait_s": _num_summary(admission_waits),
        "server_wait_s": _num_summary(server_waits),
        "prompt_blocks": {
            "count": len(block_events),
            "kind_counts": dict(block_kind_counts),
            "tool_result_tokens": tool_result_tokens,
            "tool_result_chars": tool_result_chars,
        },
        "tool": {
            "span_count": len(tool_spans),
            "tool_counts": dict(tool_names),
        },
        "runtime": {
            "sample_count": len(runtime_events),
            "running_reqs": _num_summary(running_reqs),
            "queue_reqs": _num_summary(queue_reqs),
            "token_usage": _num_summary(token_usage),
        },
        "scheduler_event_count": len(scheduler_events),
        "kv_event_count": len(kv_events),
        "kv_event_counts": dict(Counter(event.name for event in kv_events)),
    }


def build_spans(events: list[TraceEvent]) -> list[dict[str, Any]]:
    starts: dict[str, TraceEvent] = {}
    spans: list[dict[str, Any]] = []
    for event in sorted(events, key=lambda item: (item.timestamp, item.phase)):
        if event.phase == "start" and event.span_id:
            starts[event.span_id] = event
            continue
        if event.phase == "end" and event.span_id:
            start = starts.pop(event.span_id, None)
            start_payload = start.payload if start else {}
            spans.append(
                {
                    "name": event.name,
                    "category": event.category,
                    "span_id": event.span_id,
                    "trace_id": event.trace_id or (start.trace_id if start else ""),
                    "agent_id": event.agent_id or (start.agent_id if start else ""),
                    "request_id": event.request_id or (start.request_id if start else ""),
                    "parent_span_id": start.parent_span_id if start else event.parent_span_id,
                    "severity": event.severity,
                    "started_at": start.timestamp if start else event.timestamp,
                    "ended_at": event.timestamp,
                    "duration_ms": max(
                        0.0,
                        (event.timestamp - (start.timestamp if start else event.timestamp)) * 1000.0,
                    ),
                    "start_payload": start_payload,
                    "end_payload": event.payload,
                }
            )
    return spans


def _num_summary(values: list[float]) -> dict[str, float | None]:
    clean = [float(value) for value in values if value is not None]
    if not clean:
        return {"count": 0, "avg": None, "p50": None, "p95": None, "max": None}
    return {
        "count": len(clean),
        "avg": sum(clean) / len(clean),
        "p50": percentile(clean, 50),
        "p95": percentile(clean, 95),
        "max": max(clean),
    }


def _float(value: Any) -> float:
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _first_float(*values: Any) -> float:
    for value in values:
        try:
            return float(value)
        except (TypeError, ValueError):
            continue
    return 0.0


def group_spans_by_agent(path_or_run_dir: str | Path) -> dict[str, list[dict[str, Any]]]:
    spans = build_spans(load_trace(path_or_run_dir))
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for span in spans:
        grouped[str(span.get("agent_id") or "global")].append(span)
    for items in grouped.values():
        items.sort(key=lambda item: float(item.get("started_at") or 0.0))
    return dict(grouped)
