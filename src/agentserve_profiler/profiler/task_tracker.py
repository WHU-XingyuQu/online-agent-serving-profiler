"""Task, tool, and stage aggregation for agent-serving profiler events."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any

from agentserve_profiler.io import percentile
from agentserve_profiler.profiler.event_schema import ProfilerEvent
from agentserve_profiler.profiler.workload_classifier import classify_task, dominant_bottleneck


TASK_SUMMARY_FIELDS = [
    "run_id",
    "task_id",
    "agent_id",
    "domain",
    "category",
    "arrival_time",
    "admit_time",
    "finish_time",
    "e2e_latency",
    "queue_wait_time",
    "total_llm_time",
    "total_prefill_time",
    "total_decode_time",
    "prefill_time_ratio",
    "decode_time_ratio",
    "total_tool_time",
    "num_turns",
    "num_tool_calls",
    "num_unique_tools",
    "input_tokens_total",
    "output_tokens_total",
    "context_tokens_initial",
    "context_tokens_final",
    "context_growth_ratio",
    "kv_hit_tokens",
    "kv_miss_tokens",
    "kv_hit_ratio",
    "kv_peak_bytes",
    "num_evictions",
    "num_offloads",
    "num_reloads",
    "dominant_bottleneck",
    "ttft_mean",
    "ttft_p95",
    "tpot_mean",
    "max_tool_latency_ms",
    "shared_context",
    "total_kv_reload_time",
]

TOOL_SUMMARY_FIELDS = [
    "run_id",
    "tool_name",
    "call_count",
    "mean_latency",
    "p50_latency",
    "p95_latency",
    "p99_latency",
    "total_blocking_time",
    "returned_context_tokens_total",
    "mean_returned_context_tokens",
    "p95_returned_context_tokens",
    "error_count",
    "failure_rate",
    "task_count",
]


@dataclass(slots=True)
class TaskAggregation:
    task_summary: list[dict[str, Any]]
    tool_summary: list[dict[str, Any]]
    timeline_spans: list[dict[str, Any]]
    request_summary: list[dict[str, Any]]
    run_metadata: dict[str, Any]
    missing_fields: list[str] = field(default_factory=list)


def aggregate_tasks(
    events: list[ProfilerEvent],
    *,
    classification_config: dict[str, Any] | None = None,
) -> TaskAggregation:
    events = sorted(events, key=lambda event: (event.ts, event.task_id, event.event_type))
    by_task: dict[str, list[ProfilerEvent]] = defaultdict(list)
    for event in events:
        by_task[event.task_id or "unknown"].append(event)

    timeline_spans: list[dict[str, Any]] = []
    request_rows: list[dict[str, Any]] = []
    task_rows: list[dict[str, Any]] = []
    tool_latencies: dict[str, list[float]] = defaultdict(list)
    tool_returned_tokens: dict[str, list[float]] = defaultdict(list)
    tool_errors: Counter[str] = Counter()
    tool_tasks: dict[str, set[str]] = defaultdict(set)
    missing: set[str] = set()

    for task_id, task_events in by_task.items():
        if not _has_task_lifecycle(task_events):
            continue
        row, spans, request_summary = _aggregate_one_task(task_id, task_events)
        timeline_spans.extend(spans)
        request_rows.extend(request_summary)
        for span in spans:
            if span["stage"] == "tool_wait":
                tool_name = span.get("tool_name") or "unknown"
                tool_latencies[tool_name].append(float(span["duration"]))
                returned_tokens = _float(span.get("metadata", {}).get("returned_context_tokens"))
                tool_returned_tokens[tool_name].append(returned_tokens)
                tool_tasks[tool_name].add(task_id)
                if span.get("metadata", {}).get("is_error"):
                    tool_errors[tool_name] += 1
        for field_name in ("ttft_mean", "tpot_mean", "context_tokens_initial", "context_tokens_final"):
            if row.get(field_name) in (None, ""):
                missing.add(field_name)
        row["dominant_bottleneck"] = dominant_bottleneck(row)
        row["category"] = classify_task(row, classification_config)
        task_rows.append(row)

    tool_rows = []
    for tool_name, values in sorted(tool_latencies.items()):
        tool_rows.append(
            {
                "run_id": _run_id(events),
                "tool_name": tool_name,
                "call_count": len(values),
                "mean_latency": sum(values) / len(values) if values else 0.0,
                "p50_latency": percentile(values, 50),
                "p95_latency": percentile(values, 95),
                "p99_latency": percentile(values, 99),
                "total_blocking_time": sum(values),
                "returned_context_tokens_total": sum(tool_returned_tokens.get(tool_name, [])),
                "mean_returned_context_tokens": (
                    sum(tool_returned_tokens.get(tool_name, [])) / len(tool_returned_tokens.get(tool_name, []))
                    if tool_returned_tokens.get(tool_name)
                    else 0.0
                ),
                "p95_returned_context_tokens": percentile(tool_returned_tokens.get(tool_name, []), 95),
                "error_count": tool_errors.get(tool_name, 0),
                "failure_rate": tool_errors.get(tool_name, 0) / len(values) if values else 0.0,
                "task_count": len(tool_tasks.get(tool_name, set())),
            }
        )

    run_metadata = _run_metadata(events, task_rows)
    return TaskAggregation(
        task_summary=sorted(task_rows, key=lambda row: (row.get("arrival_time") or 0, row["task_id"])),
        tool_summary=tool_rows,
        timeline_spans=sorted(timeline_spans, key=lambda span: (span["start_time"], span["task_id"])),
        request_summary=sorted(request_rows, key=lambda row: (row["start_time"], row["task_id"])),
        run_metadata=run_metadata,
        missing_fields=sorted(missing),
    )


def _has_task_lifecycle(events: list[ProfilerEvent]) -> bool:
    task_event_types = {
        "task_arrive",
        "task_admit",
        "llm_prefill_start",
        "llm_prefill_end",
        "decode_start",
        "decode_end",
        "tool_call_start",
        "tool_call_end",
        "task_finish",
    }
    return any(event.event_type in task_event_types for event in events)


def _aggregate_one_task(
    task_id: str,
    events: list[ProfilerEvent],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    events = sorted(events, key=lambda event: (event.ts, event.event_type))
    run_id = _run_id(events)
    agent_id = next((event.agent_id for event in events if event.agent_id), task_id)
    domain = next(
        (
            str(event.metadata.get("domain"))
            for event in events
            if isinstance(event.metadata, dict) and event.metadata.get("domain")
        ),
        None,
    )
    arrival = min((event.ts for event in events if event.event_type == "task_arrive"), default=min_ts(events))
    admit = min(
        (event.ts for event in events if event.event_type in {"task_admit", "llm_prefill_start"}),
        default=None,
    )
    finish = max((event.ts for event in events if event.event_type == "task_finish"), default=max_ts(events))
    spans: list[dict[str, Any]] = []
    request_rows: list[dict[str, Any]] = []
    open_stage: dict[str, ProfilerEvent] = {}
    tool_stack: list[ProfilerEvent] = []
    request_prefill_start: dict[str, float] = {}
    first_decode_token: dict[str, float] = {}
    decode_start: dict[str, float] = {}
    request_output_tokens: dict[str, int] = {}

    queue_open: ProfilerEvent | None = None
    for event in events:
        rid = event.request_id or ""
        if event.event_type == "task_arrive":
            queue_open = event
        elif event.event_type == "task_resume":
            queue_open = event
            _open(open_stage, "resume", event)
        elif event.event_type == "task_admit":
            if queue_open is not None:
                spans.append(_span(queue_open, event, "queued"))
                queue_open = None
            _close(open_stage, "resume", event, spans)
        elif event.event_type == "llm_prefill_start":
            if queue_open is not None:
                spans.append(_span(queue_open, event, "queued"))
                queue_open = None
            _open(open_stage, "prefill", event)
            request_prefill_start[rid] = event.ts
        elif event.event_type == "llm_prefill_end":
            _close(open_stage, "prefill", event, spans)
        elif event.event_type == "decode_start":
            _close(open_stage, "prefill", event, spans)
            _open(open_stage, "decode", event)
            decode_start[rid] = event.ts
        elif event.event_type == "decode_token":
            first_decode_token.setdefault(rid, event.ts)
        elif event.event_type == "decode_end":
            _close(open_stage, "decode", event, spans)
            if event.output_tokens is not None:
                request_output_tokens[rid] = event.output_tokens
            request_rows.append(
                {
                    "run_id": run_id,
                    "task_id": task_id,
                    "request_id": rid,
                    "turn_id": event.turn_id,
                    "start_time": request_prefill_start.get(rid, event.ts),
                    "end_time": event.ts,
                    "input_tokens": event.input_tokens,
                    "output_tokens": event.output_tokens,
                    "role": event.metadata.get("role") if isinstance(event.metadata, dict) else None,
                    "domain": event.metadata.get("domain") if isinstance(event.metadata, dict) else domain,
                    "output_kind": event.metadata.get("output_kind") if isinstance(event.metadata, dict) else None,
                    "cache_hit_tokens": event.cache_hit_tokens,
                    "cache_miss_tokens": event.cache_miss_tokens,
                    "cache_hit_ratio": event.cache_hit_ratio,
                    "ttft": _ttft(request_prefill_start.get(rid), first_decode_token.get(rid), decode_start.get(rid)),
                    "tpot": _tpot(decode_start.get(rid), event.ts, event.output_tokens),
                }
            )
        elif event.event_type == "tool_call_start":
            tool_stack.append(event)
        elif event.event_type == "tool_call_end":
            start = tool_stack.pop() if tool_stack else event
            spans.append(_span(start, event, "tool_wait"))
        elif event.event_type == "task_finish":
            if queue_open is not None:
                spans.append(_span(queue_open, event, "queued"))
                queue_open = None
            for stage in list(open_stage):
                _close(open_stage, stage, event, spans)
    if queue_open is not None:
        synthetic_end = events[-1]
        spans.append(_span(queue_open, synthetic_end, "queued"))
    for stage in list(open_stage):
        _close(open_stage, stage, events[-1], spans)

    duration_by_stage = defaultdict(float)
    for span in spans:
        duration_by_stage[span["stage"]] += float(span["duration"])

    input_tokens_total = sum(_int(event.input_tokens) for event in events if event.event_type == "decode_end")
    output_tokens_total = sum(_int(event.output_tokens) for event in events if event.event_type == "decode_end")
    context_values = [
        _int(event.input_tokens)
        for event in events
        if event.event_type in {"llm_prefill_start", "llm_prefill_end", "decode_end"} and event.input_tokens
    ]
    context_initial = context_values[0] if context_values else None
    context_final = max(context_values) if context_values else None
    growth = (context_final / context_initial) if context_initial and context_final else None
    kv_events = [event for event in events if event.event_type in {"kv_cache_hit", "kv_cache_miss"}]
    kv_source = kv_events or [
        event for event in events if event.event_type in {"llm_prefill_end", "decode_end"}
    ]
    kv_hit = sum(_int(event.cache_hit_tokens) for event in kv_source)
    kv_miss = sum(_int(event.cache_miss_tokens) for event in kv_source)
    kv_peak = max(
        [
            _int(event.kv_bytes)
            for event in events
        ]
        + [
            _int(event.metadata.get("total_kv_bytes"))
            for event in events
            if isinstance(event.metadata, dict)
        ],
        default=0,
    )
    tool_names = {event.tool_name for event in events if event.event_type == "tool_call_start" and event.tool_name}
    tool_latencies_ms = [span["duration"] * 1000.0 for span in spans if span["stage"] == "tool_wait"]
    ttfts = [row["ttft"] for row in request_rows if row.get("ttft") is not None]
    tpots = [row["tpot"] for row in request_rows if row.get("tpot") is not None]
    shared_context = any(
        bool(event.metadata.get("shared_context") or event.metadata.get("shared_prefix"))
        for event in events
    )
    total_prefill = duration_by_stage["prefill"]
    total_decode = duration_by_stage["decode"]
    total_llm = total_prefill + total_decode
    if not total_llm:
        total_llm = sum(
            span["duration"] for span in spans if span["stage"] in {"prefill", "decode", "llm"}
        )
    row: dict[str, Any] = {
        "run_id": run_id,
        "task_id": task_id,
        "agent_id": agent_id,
        "domain": domain,
        "category": "unknown",
        "arrival_time": arrival,
        "admit_time": admit,
        "finish_time": finish,
        "e2e_latency": max(0.0, finish - arrival) if finish and arrival else None,
        "queue_wait_time": duration_by_stage["queued"],
        "total_llm_time": total_llm,
        "total_prefill_time": total_prefill,
        "total_decode_time": total_decode,
        "prefill_time_ratio": total_prefill / total_llm if total_llm else None,
        "decode_time_ratio": total_decode / total_llm if total_llm else None,
        "total_tool_time": duration_by_stage["tool_wait"],
        "num_turns": len({event.turn_id for event in events if event.turn_id is not None})
        or len({event.request_id for event in events if event.request_id}),
        "num_tool_calls": sum(1 for event in events if event.event_type == "tool_call_start"),
        "num_unique_tools": len(tool_names),
        "input_tokens_total": input_tokens_total,
        "output_tokens_total": output_tokens_total,
        "context_tokens_initial": context_initial,
        "context_tokens_final": context_final,
        "context_growth_ratio": growth,
        "kv_hit_tokens": kv_hit,
        "kv_miss_tokens": kv_miss,
        "kv_hit_ratio": kv_hit / (kv_hit + kv_miss) if kv_hit + kv_miss > 0 else None,
        "kv_peak_bytes": kv_peak,
        "num_evictions": sum(1 for event in events if event.event_type == "kv_cache_evict"),
        "num_offloads": sum(1 for event in events if event.event_type == "kv_cache_offload"),
        "num_reloads": sum(1 for event in events if event.event_type == "kv_cache_reload"),
        "dominant_bottleneck": "unknown",
        "ttft_mean": sum(ttfts) / len(ttfts) if ttfts else None,
        "ttft_p95": percentile(ttfts, 95) if ttfts else None,
        "tpot_mean": sum(tpots) / len(tpots) if tpots else None,
        "max_tool_latency_ms": max(tool_latencies_ms) if tool_latencies_ms else 0.0,
        "shared_context": shared_context,
        "total_kv_reload_time": duration_by_stage["kv_reload"]
        + sum(_int(event.metadata.get("duration_ms")) / 1000.0 for event in events if event.event_type == "kv_cache_reload"),
    }
    return row, spans, request_rows


def _open(open_stage: dict[str, ProfilerEvent], stage: str, event: ProfilerEvent) -> None:
    open_stage[stage] = event


def _close(
    open_stage: dict[str, ProfilerEvent],
    stage: str,
    event: ProfilerEvent,
    spans: list[dict[str, Any]],
) -> None:
    start = open_stage.pop(stage, None)
    if start is not None and event.ts >= start.ts:
        spans.append(_span(start, event, stage))


def _span(start: ProfilerEvent, end: ProfilerEvent, stage: str) -> dict[str, Any]:
    metadata = {**start.metadata, **end.metadata}
    return {
        "run_id": start.run_id or end.run_id,
        "task_id": start.task_id or end.task_id,
        "agent_id": start.agent_id or end.agent_id,
        "request_id": start.request_id or end.request_id,
        "turn_id": start.turn_id if start.turn_id is not None else end.turn_id,
        "stage": stage,
        "start_time": start.ts,
        "end_time": end.ts,
        "duration": max(0.0, end.ts - start.ts),
        "input_tokens": start.input_tokens if start.input_tokens is not None else end.input_tokens,
        "output_tokens": end.output_tokens if end.output_tokens is not None else start.output_tokens,
        "kv_hit_ratio": end.cache_hit_ratio if end.cache_hit_ratio is not None else start.cache_hit_ratio,
        "tool_name": start.tool_name or end.tool_name,
        "gpu_mem": end.gpu_mem_allocated or start.gpu_mem_allocated,
        "batch_size": end.batch_size or start.batch_size,
        "metadata": metadata,
    }


def _run_metadata(events: list[ProfilerEvent], task_rows: list[dict[str, Any]]) -> dict[str, Any]:
    start = min_ts(events)
    end = max_ts(events)
    models = Counter(
        str(event.metadata.get("model"))
        for event in events
        if event.metadata.get("model")
    )
    backends = Counter(
        str(event.metadata.get("backend"))
        for event in events
        if event.metadata.get("backend")
    )
    datasets = Counter(
        str(event.metadata.get("dataset"))
        for event in events
        if event.metadata.get("dataset")
    )
    return {
        "run_id": _run_id(events),
        "model": models.most_common(1)[0][0] if models else "unknown",
        "backend": backends.most_common(1)[0][0] if backends else "unknown",
        "dataset": datasets.most_common(1)[0][0] if datasets else "unknown",
        "num_tasks": len(task_rows),
        "start_time": start,
        "end_time": end,
        "elapsed_s": max(0.0, end - start),
    }


def _run_id(events: list[ProfilerEvent]) -> str:
    return next((event.run_id for event in events if event.run_id), "") or "unknown"


def min_ts(events: list[ProfilerEvent]) -> float:
    return min((event.ts for event in events), default=0.0)


def max_ts(events: list[ProfilerEvent]) -> float:
    return max((event.ts for event in events), default=0.0)


def _ttft(prefill_start: float | None, first_token: float | None, decode: float | None) -> float | None:
    marker = first_token if first_token is not None else decode
    if prefill_start is None or marker is None:
        return None
    return max(0.0, marker - prefill_start)


def _tpot(decode_start_ts: float | None, decode_end_ts: float, output_tokens: int | None) -> float | None:
    if decode_start_ts is None or not output_tokens:
        return None
    tokens = max(1, int(output_tokens))
    return max(0.0, decode_end_ts - decode_start_ts) / tokens


def _int(value: Any) -> int:
    try:
        return int(float(value or 0))
    except (TypeError, ValueError):
        return 0


def _float(value: Any) -> float:
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0
