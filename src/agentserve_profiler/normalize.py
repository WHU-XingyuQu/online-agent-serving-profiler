"""Normalize legacy profiler artifacts into the unified trace schema."""

from __future__ import annotations

from collections import defaultdict, deque
from pathlib import Path
from typing import Any

from agentserve_profiler.io import TRACE_FILENAME, read_jsonl, write_jsonl
from agentserve_profiler.schema import TraceEvent, new_span_id


def normalize_run(
    run_dir: str | Path,
    *,
    output: str | Path | None = None,
    force: bool = False,
) -> Path:
    """Convert an existing profiler run directory to ``trace.jsonl``."""

    run_dir = Path(run_dir).resolve()
    output_path = Path(output).resolve() if output else run_dir / TRACE_FILENAME
    if output_path.exists() and not force:
        return output_path

    events: list[TraceEvent] = []
    run_id = run_dir.name
    requests = read_jsonl(run_dir / "requests.jsonl")
    blocks = read_jsonl(run_dir / "blocks.jsonl")
    tool_events = read_jsonl(run_dir / "tool_events.jsonl")

    for row in requests:
        row_run_id = str(row.get("run_id") or run_id)
        span_id = f"llm-{row.get('request_id') or new_span_id('req')}"
        trace_id = str(row.get("task_dir") or row.get("request_id") or span_id)
        request_id = str(row.get("request_id") or "")
        agent_id = str(row.get("task_dir") or "")
        started_at = _float(row.get("started_at"))
        ended_at = _float(row.get("ended_at")) or started_at
        common = {
            "run_id": row_run_id,
            "trace_id": trace_id,
            "span_id": span_id,
            "agent_id": agent_id,
            "request_id": request_id,
        }
        events.append(
            TraceEvent(
                name="llm.request",
                category="llm",
                phase="start",
                timestamp=started_at,
                payload={
                    "baseline": row.get("baseline"),
                    "model": row.get("model"),
                    "request_index": row.get("request_index"),
                    "message_count": row.get("message_count"),
                    "tool_count": row.get("tool_count"),
                    "prompt_path": row.get("prompt_path"),
                    "prompt_chars": row.get("wire_chars"),
                    "prompt_token_estimate": row.get("wire_token_estimate"),
                    "admission": row.get("agentvm_admission"),
                },
                **common,
            )
        )
        delta = row.get("metrics_delta") if isinstance(row.get("metrics_delta"), dict) else {}
        cache_profile = row.get("cache_profile") if isinstance(row.get("cache_profile"), dict) else {}
        prompt_tokens = _first_number(
            delta.get("prompt_tokens_delta"),
            cache_profile.get("prompt_tokens_delta"),
            row.get("wire_token_estimate"),
        )
        cached_tokens = _first_number(
            delta.get("cached_tokens_delta"),
            cache_profile.get("cached_tokens_delta"),
            0,
        )
        events.append(
            TraceEvent(
                name="llm.request",
                category="llm",
                phase="end",
                timestamp=ended_at,
                severity="error" if str(row.get("status")) == "error" else "info",
                payload={
                    "status": row.get("status"),
                    "error": row.get("error"),
                    "duration_ms": row.get("duration_ms"),
                    "baseline": row.get("baseline"),
                    "request_index": row.get("request_index"),
                    "prompt_chars": row.get("wire_chars"),
                    "prompt_token_estimate": row.get("wire_token_estimate"),
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "cached_tokens": cached_tokens,
                        "cache_hit_rate": (
                            cached_tokens / prompt_tokens if prompt_tokens and prompt_tokens > 0 else None
                        ),
                    },
                    "metrics_delta": delta,
                    "cache_policy": row.get("cache_policy"),
                    "admission": row.get("agentvm_admission"),
                },
                **common,
            )
        )

    request_index: dict[str, dict[str, Any]] = {str(row.get("request_id") or ""): row for row in requests}
    for block in blocks:
        request_id = str(block.get("request_id") or "")
        request = request_index.get(request_id, {})
        timestamp = _float(request.get("started_at"))
        run_id_for_event = str(block.get("run_id") or request.get("run_id") or run_id)
        span_id = f"block-{request_id}-{block.get('block_index')}"
        parent = f"llm-{request_id}" if request_id else ""
        events.append(
            TraceEvent(
                name="prompt.block",
                category="prompt",
                phase="instant",
                timestamp=timestamp,
                run_id=run_id_for_event,
                trace_id=str(block.get("task_dir") or request.get("task_dir") or ""),
                span_id=span_id,
                parent_span_id=parent,
                agent_id=str(block.get("task_dir") or request.get("task_dir") or ""),
                request_id=request_id,
                payload=dict(block),
            )
        )

    starts: dict[tuple[str, str, str], deque[str]] = defaultdict(deque)
    for row in sorted(tool_events, key=lambda item: _float(item.get("timestamp"))):
        task_dir = str(row.get("task_dir") or "")
        baseline = str(row.get("baseline") or "")
        tool_name = str(row.get("tool_name") or "")
        key = (task_dir, baseline, tool_name)
        if row.get("event") == "start":
            span_id = new_span_id("tool")
            starts[key].append(span_id)
            phase = "start"
        elif row.get("event") == "done":
            span_id = starts[key].popleft() if starts[key] else new_span_id("tool")
            phase = "end"
        else:
            span_id = new_span_id("tool")
            phase = "instant"
        payload = row.get("payload") if isinstance(row.get("payload"), dict) else {}
        events.append(
            TraceEvent(
                name=f"tool.{row.get('event') or 'event'}",
                category="tool",
                phase=phase,  # type: ignore[arg-type]
                timestamp=_float(row.get("timestamp")),
                run_id=str(row.get("run_id") or run_id),
                trace_id=task_dir,
                span_id=span_id,
                agent_id=task_dir,
                severity="error" if payload.get("is_error") else "info",
                payload={"tool_name": tool_name, "baseline": baseline, **payload},
            )
        )

    events.extend(_normalize_agentvm_events(run_dir, run_id=run_id))
    events.extend(_normalize_runtime_samples(run_dir, run_id=run_id))
    events.sort(key=lambda event: (event.timestamp, event.name, event.event_id))
    write_jsonl(output_path, (event.to_dict() for event in events))
    return output_path


def _normalize_agentvm_events(run_dir: Path, *, run_id: str) -> list[TraceEvent]:
    rows = read_jsonl(run_dir / "agentvm_online_events.jsonl")
    events: list[TraceEvent] = []
    for row in rows:
        payload = row.get("payload") if isinstance(row.get("payload"), dict) else {}
        event = str(row.get("event") or "")
        category = "kv" if event.startswith("kv_") else "scheduler"
        pid = str(payload.get("pid") or "")
        events.append(
            TraceEvent(
                name=f"{category}.{event}",
                category=category,  # type: ignore[arg-type]
                phase="instant",
                timestamp=_float(row.get("timestamp")),
                run_id=run_id,
                trace_id=pid,
                span_id=new_span_id(category),
                agent_id=pid,
                request_id=str(payload.get("request_id") or ""),
                payload=payload,
            )
        )
    return events


def _normalize_runtime_samples(run_dir: Path, *, run_id: str) -> list[TraceEvent]:
    candidates = [
        run_dir / "agentvm_online_runtime_samples.jsonl",
        run_dir / "task_concurrency_runtime_samples.jsonl",
        run_dir / "offline_replay_runtime_samples.jsonl",
        run_dir / "agentvm_gpu_cache_runtime_samples.jsonl",
    ]
    events: list[TraceEvent] = []
    for path in candidates:
        for row in read_jsonl(path):
            events.append(
                TraceEvent(
                    name="runtime.sample",
                    category="runtime",
                    phase="counter",
                    timestamp=_float(row.get("timestamp")),
                    run_id=str(row.get("run_id") or run_id),
                    trace_id=str(row.get("policy") or row.get("baseline") or ""),
                    span_id=new_span_id("runtime"),
                    payload=row,
                )
            )
    return events


def _float(value: Any) -> float:
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _first_number(*values: Any) -> float:
    for value in values:
        try:
            return float(value)
        except (TypeError, ValueError):
            continue
    return 0.0

