"""Event recording, configuration, and best-effort trace normalization."""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from agentserve_profiler.io import append_jsonl, read_jsonl, write_jsonl
from agentserve_profiler.profiler.event_schema import (
    ProfilerEvent,
    canonical_segment_type,
    event_stage,
)


DEFAULT_CLASSIFICATION = {
    "long_tool_threshold_ms": 1000,
    "tool_time_ratio_threshold": 0.4,
    "context_growth_ratio_threshold": 2.0,
    "short_tool_latency_ms": 200,
    "min_tool_calls_for_loop": 3,
}

DEFAULT_SEGMENT_MARKERS = {
    "system_prompt": ["<system>", "[SYSTEM]"],
    "tool_schema": ["<tools>", "[TOOLS]"],
    "retrieved_context": ["<retrieved_docs>", "[CONTEXT]"],
    "tool_observation": ["<observation>", "[OBS]"],
}


@dataclass(slots=True)
class ProfilerConfig:
    """Runtime knobs for the characterization profiler."""

    enabled: bool = True
    output_dir: str = "outputs/profiler"
    record_raw_events: bool = True
    record_gpu_metrics: bool = True
    record_kv_events: bool = True
    generate_figures: bool = True
    generate_report: bool = True
    timeline_backend: str = "html"
    run_id: str | None = None
    model: str | None = None
    backend: str | None = None
    dataset: str | None = None
    kv_bytes_per_token: int = 512
    classification: dict[str, Any] = field(default_factory=lambda: dict(DEFAULT_CLASSIFICATION))
    segments: dict[str, list[str]] = field(default_factory=lambda: dict(DEFAULT_SEGMENT_MARKERS))

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> "ProfilerConfig":
        data = dict(payload or {})
        nested = data.get("profiler") if isinstance(data.get("profiler"), dict) else None
        if nested is not None:
            data = dict(nested)
        classification = dict(DEFAULT_CLASSIFICATION)
        classification.update(data.pop("classification", {}) or {})
        segments = dict(DEFAULT_SEGMENT_MARKERS)
        segments.update(data.pop("segments", {}) or {})
        config = cls(**{key: value for key, value in data.items() if key in cls.__dataclass_fields__})
        config.classification = classification
        config.segments = segments
        return config

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ProfilerConfig":
        import yaml

        payload = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        return cls.from_dict(payload)


class ProfilerEventRecorder:
    """Thread-safe writer for ``raw_events.jsonl``.

    This recorder is intentionally standalone. Existing benchmark code can keep
    writing legacy artifacts and gradually add calls to ``record`` where richer
    stage/KV data are available.
    """

    def __init__(
        self,
        run_dir: str | Path,
        *,
        run_id: str | None = None,
        config: ProfilerConfig | None = None,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.config = config or ProfilerConfig()
        self.run_id = run_id or self.config.run_id or self.run_dir.name
        self.path = self.run_dir / "raw_events.jsonl"
        self._lock = threading.Lock()

    def record(
        self,
        event_type: str,
        *,
        task_id: str,
        ts: float | None = None,
        request_id: str | None = None,
        agent_id: str | None = None,
        turn_id: int | None = None,
        stage: str | None = None,
        tool_name: str | None = None,
        token_len: int | None = None,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
        kv_tokens: int | None = None,
        kv_bytes: int | None = None,
        cache_hit_tokens: int | None = None,
        cache_miss_tokens: int | None = None,
        cache_hit_ratio: float | None = None,
        gpu_mem_allocated: int | None = None,
        gpu_mem_reserved: int | None = None,
        gpu_util: float | None = None,
        batch_size: int | None = None,
        queue_len: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ProfilerEvent:
        event = ProfilerEvent(
            ts=ts if ts is not None else __import__("time").time(),
            event_type=event_type,
            task_id=task_id,
            request_id=request_id,
            agent_id=agent_id,
            turn_id=turn_id,
            stage=stage or event_stage(event_type),
            tool_name=tool_name,
            token_len=token_len,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            kv_tokens=kv_tokens,
            kv_bytes=kv_bytes,
            cache_hit_tokens=cache_hit_tokens,
            cache_miss_tokens=cache_miss_tokens,
            cache_hit_ratio=cache_hit_ratio,
            gpu_mem_allocated=gpu_mem_allocated,
            gpu_mem_reserved=gpu_mem_reserved,
            gpu_util=gpu_util,
            batch_size=batch_size,
            queue_len=queue_len,
            metadata=metadata or {},
            run_id=self.run_id,
        )
        if self.config.record_raw_events:
            with self._lock:
                append_jsonl(self.path, event.to_dict())
        return event


def load_profiler_events(path_or_run_dir: str | Path, config: ProfilerConfig | None = None) -> list[ProfilerEvent]:
    """Load unified events, current ``trace.jsonl``, or legacy benchmark artifacts."""

    path = Path(path_or_run_dir)
    config = config or ProfilerConfig()
    if path.is_dir():
        raw_path = path / "raw_events.jsonl"
        trace_path = path / "trace.jsonl"
        if raw_path.exists():
            return _load_raw_events(raw_path)
        if trace_path.exists():
            return convert_trace_rows(read_jsonl(trace_path), config=config)
        if (path / "requests.jsonl").exists():
            return convert_legacy_run_dir(path, config=config)
        raise FileNotFoundError(f"{path} has no raw_events.jsonl, trace.jsonl, or requests.jsonl")

    rows = read_jsonl(path)
    if not rows:
        return []
    if any("event_type" in row for row in rows):
        return [ProfilerEvent.from_dict(row) for row in rows]
    if any("name" in row for row in rows):
        return convert_trace_rows(rows, config=config)
    return [ProfilerEvent.from_dict(row) for row in rows]


def write_raw_events(path: str | Path, events: Iterable[ProfilerEvent]) -> None:
    write_jsonl(Path(path), (event.to_dict() for event in events))


def convert_trace_rows(
    rows: list[dict[str, Any]],
    *,
    config: ProfilerConfig | None = None,
) -> list[ProfilerEvent]:
    """Convert the existing ``agentserve_profiler.TraceEvent`` JSONL format."""

    config = config or ProfilerConfig()
    events: list[ProfilerEvent] = []
    starts: dict[str, dict[str, Any]] = {}
    emitted_admit: set[str] = set()
    prompt_blocks: dict[str, list[dict[str, Any]]] = {}
    for row in sorted(rows, key=lambda item: float(item.get("timestamp") or 0.0)):
        name = str(row.get("name") or "")
        category = str(row.get("category") or "")
        phase = str(row.get("phase") or "instant")
        payload = row.get("payload") if isinstance(row.get("payload"), dict) else {}
        ts = _float(row.get("timestamp"))
        run_id = str(row.get("run_id") or config.run_id or "")
        task_id = str(row.get("agent_id") or row.get("trace_id") or row.get("request_id") or "unknown")
        request_id = _optional_str(row.get("request_id"))
        span_id = str(row.get("span_id") or "")
        if name == "prompt.block":
            prompt_blocks.setdefault(request_id or task_id, []).append(payload)
            continue
        if phase == "start" and span_id:
            starts[span_id] = row
            if category == "agent":
                events.append(
                    _event("task_arrive", ts, task_id, run_id, request_id=request_id, metadata=payload)
                )
            elif category == "llm":
                if task_id not in emitted_admit:
                    events.append(_event("task_admit", ts, task_id, run_id, request_id=request_id))
                    emitted_admit.add(task_id)
                events.append(
                    _event(
                        "llm_prefill_start",
                        ts,
                        task_id,
                        run_id,
                        request_id=request_id,
                        input_tokens=_first_int(payload.get("prompt_token_estimate"), payload.get("prompt_tokens")),
                        metadata={"source_name": name, **payload},
                    )
                )
            elif category == "tool":
                events.append(
                    _event(
                        "tool_call_start",
                        ts,
                        task_id,
                        run_id,
                        request_id=request_id,
                        tool_name=str(payload.get("tool_name") or name),
                        metadata={"source_name": name, **payload},
                    )
                )
            continue
        if phase == "end" and span_id:
            start = starts.pop(span_id, {})
            start_payload = start.get("payload") if isinstance(start.get("payload"), dict) else {}
            start_ts = _float(start.get("timestamp"), ts)
            task_id = str(row.get("agent_id") or start.get("agent_id") or task_id)
            request_id = _optional_str(row.get("request_id") or start.get("request_id"))
            if category == "agent":
                events.append(
                    _event("task_finish", ts, task_id, run_id, request_id=request_id, metadata=payload)
                )
            elif category == "llm":
                usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
                input_tokens = _first_int(
                    usage.get("prompt_tokens"),
                    payload.get("prompt_tokens"),
                    payload.get("prompt_token_estimate"),
                    start_payload.get("prompt_token_estimate"),
                )
                output_tokens = _first_int(
                    usage.get("completion_tokens"),
                    payload.get("output_tokens"),
                    payload.get("completion_tokens"),
                )
                cached = _first_int(usage.get("cached_tokens"), payload.get("cached_tokens"))
                miss = max(0, (input_tokens or 0) - (cached or 0)) if input_tokens is not None else None
                split = _llm_split_ts(start_ts, ts, payload)
                events.append(
                    _event(
                        "llm_prefill_end",
                        split,
                        task_id,
                        run_id,
                        request_id=request_id,
                        input_tokens=input_tokens,
                        cache_hit_tokens=cached,
                        cache_miss_tokens=miss,
                        cache_hit_ratio=(cached / input_tokens) if input_tokens and cached is not None else None,
                        metadata={"estimated_stage_split": True, **payload},
                    )
                )
                events.append(
                    _event(
                        "decode_start",
                        split,
                        task_id,
                        run_id,
                        request_id=request_id,
                        output_tokens=output_tokens,
                        metadata={"estimated_stage_split": True},
                    )
                )
                events.append(
                    _event(
                        "decode_end",
                        ts,
                        task_id,
                        run_id,
                        request_id=request_id,
                        input_tokens=input_tokens,
                        output_tokens=output_tokens,
                        metadata=payload,
                    )
                )
                _append_cache_events(
                    events,
                    ts,
                    task_id,
                    run_id,
                    request_id,
                    input_tokens=input_tokens,
                    cached_tokens=cached,
                    segments=_segments_for_request(prompt_blocks, request_id, task_id),
                    config=config,
                    metadata={"source": "trace.llm.request"},
                )
            elif category == "tool":
                events.append(
                    _event(
                        "tool_call_end",
                        ts,
                        task_id,
                        run_id,
                        request_id=request_id,
                        tool_name=str(payload.get("tool_name") or start_payload.get("tool_name") or name),
                        metadata={"duration_ms": max(0.0, (ts - start_ts) * 1000.0), **payload},
                    )
                )
                events.append(_event("task_resume", ts, task_id, run_id, request_id=request_id))
            continue
        if category == "scheduler" or name.startswith("scheduler."):
            wait_s = _first_float(payload.get("wait_s"), payload.get("wait"))
            events.append(
                _event(
                    "task_admit",
                    ts,
                    task_id,
                    run_id,
                    request_id=request_id,
                    queue_len=_first_int(payload.get("queue_depth"), payload.get("queue_len")),
                    metadata={"queue_wait_s": wait_s, "source_name": name, **payload},
                )
            )
            emitted_admit.add(task_id)
        elif category == "kv" or name.startswith("kv."):
            events.append(_convert_kv_trace_event(row, config=config))
        elif name == "runtime.sample":
            runtime = payload.get("runtime") if isinstance(payload.get("runtime"), dict) else {}
            values = runtime.get("values") if isinstance(runtime.get("values"), dict) else {}
            events.append(
                _event(
                    "runtime_sample",
                    ts,
                    task_id,
                    run_id,
                    request_id=request_id,
                    gpu_util=_first_float(values.get("sglang:utilization"), values.get("vllm:gpu_utilization")),
                    batch_size=_first_int(
                        values.get("sglang:num_running_reqs"),
                        values.get("vllm:num_requests_running"),
                    ),
                    queue_len=_first_int(values.get("sglang:num_queue_reqs"), values.get("vllm:num_requests_waiting")),
                    metadata=payload,
                )
            )
    return sorted(events, key=lambda event: (event.ts, event.task_id, event.event_type))


def convert_legacy_run_dir(run_dir: Path, *, config: ProfilerConfig | None = None) -> list[ProfilerEvent]:
    """Convert benchmark ``requests/blocks/tool_events`` into unified events."""

    config = config or ProfilerConfig()
    requests = sorted(read_jsonl(run_dir / "requests.jsonl"), key=lambda row: float(row.get("started_at") or 0.0))
    blocks_by_request: dict[str, list[dict[str, Any]]] = {}
    for block in read_jsonl(run_dir / "blocks.jsonl"):
        blocks_by_request.setdefault(str(block.get("request_id") or ""), []).append(block)
    tool_events = sorted(read_jsonl(run_dir / "tool_events.jsonl"), key=lambda row: float(row.get("timestamp") or 0.0))
    agentvm_events = sorted(
        read_jsonl(run_dir / "agentvm_online_events.jsonl"),
        key=lambda row: float(row.get("timestamp") or 0.0),
    )
    runtime_samples = sorted(
        read_jsonl(run_dir / "agentvm_online_runtime_samples.jsonl")
        + read_jsonl(run_dir / "task_concurrency_runtime_samples.jsonl"),
        key=lambda row: float(row.get("timestamp") or row.get("time") or 0.0),
    )

    events: list[ProfilerEvent] = []
    first_task_event: set[str] = set()
    seen_block_hashes: set[str] = set()
    run_id = config.run_id or (requests[0].get("run_id") if requests else run_dir.name)
    for row in requests:
        task_id = str(row.get("task_dir") or row.get("agent_id") or row.get("request_id") or "unknown")
        request_id = str(row.get("request_id") or "")
        turn_id = _first_int(row.get("request_index"))
        started = _float(row.get("started_at"))
        ended = _float(row.get("ended_at"), started)
        admission = row.get("agentvm_admission") if isinstance(row.get("agentvm_admission"), dict) else {}
        wait_s = _first_float(admission.get("wait_s"), (row.get("cache_profile") or {}).get("server_wait_avg_s"))
        arrival = max(0.0, started - wait_s) if wait_s else started
        if task_id not in first_task_event:
            events.append(
                _event(
                    "task_arrive",
                    arrival,
                    task_id,
                    str(run_id),
                    request_id=request_id,
                    turn_id=turn_id,
                    metadata={"baseline": row.get("baseline"), "model": row.get("model")},
                )
            )
            first_task_event.add(task_id)
        else:
            events.append(
                _event(
                    "task_resume",
                    arrival,
                    task_id,
                    str(run_id),
                    request_id=request_id,
                    turn_id=turn_id,
                    metadata={"baseline": row.get("baseline")},
                )
            )
        events.append(
            _event(
                "task_admit",
                started,
                task_id,
                str(run_id),
                request_id=request_id,
                turn_id=turn_id,
                queue_len=_first_int(admission.get("waiting"), admission.get("queue_len")),
                metadata={"queue_wait_s": wait_s, "admission": admission},
            )
        )
        input_tokens = _first_int(
            (row.get("cache_profile") or {}).get("prompt_tokens_delta"),
            row.get("wire_token_estimate"),
        )
        cached = _first_int((row.get("cache_profile") or {}).get("cached_tokens_delta"))
        miss = max(0, (input_tokens or 0) - (cached or 0)) if input_tokens is not None else None
        split = _llm_split_ts(started, ended, row)
        events.append(
            _event(
                "llm_prefill_start",
                started,
                task_id,
                str(run_id),
                request_id=request_id,
                turn_id=turn_id,
                input_tokens=input_tokens,
                metadata={"model": row.get("model"), "prompt_path": row.get("prompt_path")},
            )
        )
        events.append(
            _event(
                "llm_prefill_end",
                split,
                task_id,
                str(run_id),
                request_id=request_id,
                turn_id=turn_id,
                input_tokens=input_tokens,
                cache_hit_tokens=cached,
                cache_miss_tokens=miss,
                cache_hit_ratio=(cached / input_tokens) if input_tokens and cached is not None else None,
                metadata={"estimated_stage_split": True},
            )
        )
        events.append(
            _event(
                "decode_start",
                split,
                task_id,
                str(run_id),
                request_id=request_id,
                turn_id=turn_id,
                metadata={"estimated_stage_split": True},
            )
        )
        events.append(
            _event(
                "decode_end",
                ended,
                task_id,
                str(run_id),
                request_id=request_id,
                turn_id=turn_id,
                input_tokens=input_tokens,
                output_tokens=_first_int(row.get("output_tokens")),
                metadata={"status": row.get("status"), "duration_ms": row.get("duration_ms")},
            )
        )
        segments = _segments_from_blocks(blocks_by_request.get(request_id, []), seen_hashes=seen_block_hashes)
        _append_cache_events(
            events,
            split,
            task_id,
            str(run_id),
            request_id,
            input_tokens=input_tokens,
            cached_tokens=cached,
            segments=segments,
            config=config,
            metadata={"source": "legacy.requests"},
        )
    events.extend(_convert_legacy_tools(tool_events, str(run_id)))
    events.extend(_convert_agentvm_events(agentvm_events, str(run_id), config=config))
    events.extend(_convert_runtime_samples(runtime_samples, str(run_id), config=config))
    for task_id, finish_ts in _finish_times_by_task(requests).items():
        events.append(_event("task_finish", finish_ts, task_id, str(run_id)))
    return sorted(events, key=lambda event: (event.ts, event.task_id, event.event_type))


def _load_raw_events(path: Path) -> list[ProfilerEvent]:
    return sorted(
        (ProfilerEvent.from_dict(row) for row in read_jsonl(path)),
        key=lambda event: (event.ts, event.task_id, event.event_type),
    )


def _event(
    event_type: str,
    ts: float,
    task_id: str,
    run_id: str,
    *,
    request_id: str | None = None,
    agent_id: str | None = None,
    turn_id: int | None = None,
    tool_name: str | None = None,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    kv_tokens: int | None = None,
    kv_bytes: int | None = None,
    cache_hit_tokens: int | None = None,
    cache_miss_tokens: int | None = None,
    cache_hit_ratio: float | None = None,
    gpu_util: float | None = None,
    batch_size: int | None = None,
    queue_len: int | None = None,
    metadata: dict[str, Any] | None = None,
) -> ProfilerEvent:
    return ProfilerEvent(
        ts=ts,
        event_type=event_type,
        task_id=task_id,
        request_id=request_id,
        agent_id=agent_id or task_id,
        turn_id=turn_id,
        stage=event_stage(event_type),
        tool_name=tool_name,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        kv_tokens=kv_tokens,
        kv_bytes=kv_bytes,
        cache_hit_tokens=cache_hit_tokens,
        cache_miss_tokens=cache_miss_tokens,
        cache_hit_ratio=cache_hit_ratio,
        gpu_util=gpu_util,
        batch_size=batch_size,
        queue_len=queue_len,
        metadata=metadata or {},
        run_id=run_id,
    )


def _append_cache_events(
    events: list[ProfilerEvent],
    ts: float,
    task_id: str,
    run_id: str,
    request_id: str | None,
    *,
    input_tokens: int | None,
    cached_tokens: int | None,
    segments: list[dict[str, Any]],
    config: ProfilerConfig,
    metadata: dict[str, Any],
) -> None:
    if not config.record_kv_events:
        return
    hit_total = int(cached_tokens or 0)
    miss_total = max(0, int(input_tokens or 0) - hit_total)
    if segments:
        total_segment_tokens = sum(max(0, _first_int(seg.get("tokens")) or 0) for seg in segments)
        remaining_hit = hit_total
        for segment in segments:
            tokens = max(0, _first_int(segment.get("tokens")) or 0)
            if not tokens:
                continue
            logical_hit = bool(segment.get("seen_before"))
            hit_tokens = min(tokens, remaining_hit) if logical_hit else 0
            remaining_hit = max(0, remaining_hit - hit_tokens)
            miss_tokens = max(0, tokens - hit_tokens)
            segment_metadata = {**metadata, **segment, "total_segment_tokens": total_segment_tokens}
            event_type = "kv_cache_hit" if hit_tokens > 0 else "kv_cache_miss"
            events.append(
                _event(
                    event_type,
                    ts,
                    task_id,
                    run_id,
                    request_id=request_id,
                    kv_tokens=tokens,
                    kv_bytes=tokens * config.kv_bytes_per_token,
                    cache_hit_tokens=hit_tokens,
                    cache_miss_tokens=miss_tokens,
                    cache_hit_ratio=(hit_tokens / tokens) if tokens else None,
                    metadata=segment_metadata,
                )
            )
        return
    if hit_total:
        events.append(
            _event(
                "kv_cache_hit",
                ts,
                task_id,
                run_id,
                request_id=request_id,
                kv_tokens=hit_total,
                kv_bytes=hit_total * config.kv_bytes_per_token,
                cache_hit_tokens=hit_total,
                cache_miss_tokens=0,
                cache_hit_ratio=(hit_total / input_tokens) if input_tokens else None,
                metadata={**metadata, "segment_type": "unknown"},
            )
        )
    if miss_total:
        events.append(
            _event(
                "kv_cache_miss",
                ts,
                task_id,
                run_id,
                request_id=request_id,
                kv_tokens=miss_total,
                kv_bytes=miss_total * config.kv_bytes_per_token,
                cache_hit_tokens=0,
                cache_miss_tokens=miss_total,
                cache_hit_ratio=0.0,
                metadata={**metadata, "segment_type": "unknown"},
            )
        )


def _segments_for_request(
    prompt_blocks: dict[str, list[dict[str, Any]]],
    request_id: str | None,
    task_id: str,
) -> list[dict[str, Any]]:
    blocks = prompt_blocks.get(request_id or "") or prompt_blocks.get(task_id) or []
    return [
        {
            "segment_type": _segment_from_block(block),
            "tokens": _first_int(block.get("token_estimate"), block.get("tokens")) or 0,
            "block_id": block.get("sha256") or block.get("block_id"),
            "preview": block.get("preview"),
        }
        for block in blocks
    ]


def _segments_from_blocks(
    blocks: list[dict[str, Any]],
    *,
    seen_hashes: set[str],
) -> list[dict[str, Any]]:
    segments: list[dict[str, Any]] = []
    for block in blocks:
        sha = str(block.get("sha256") or "")
        seen = bool(sha and sha in seen_hashes)
        if sha:
            seen_hashes.add(sha)
        segments.append(
            {
                "segment_type": _segment_from_block(block),
                "tokens": _first_int(block.get("token_estimate")) or 0,
                "block_id": sha or f"{block.get('request_id')}:{block.get('block_index')}",
                "seen_before": seen,
                "preview": block.get("preview"),
                "kind": block.get("kind"),
            }
        )
    return segments


def _segment_from_block(block: dict[str, Any]) -> str:
    kind = str(block.get("kind") or "")
    role = str(block.get("role") or "")
    if kind == "message_text" and role == "user" and int(block.get("message_index") or 0) == 0:
        return "user_instruction"
    return canonical_segment_type(kind)


def _convert_legacy_tools(rows: list[dict[str, Any]], run_id: str) -> list[ProfilerEvent]:
    events: list[ProfilerEvent] = []
    for row in rows:
        task_id = str(row.get("task_dir") or "unknown")
        event = str(row.get("event") or "")
        event_type = "tool_call_start" if event in {"start", "started"} else "tool_call_end"
        payload = row.get("payload") if isinstance(row.get("payload"), dict) else {}
        metadata = {"legacy_event": event, **payload}
        if event_type == "tool_call_end":
            returned_context_tokens = _legacy_tool_return_tokens(payload)
            metadata.setdefault("returned_context_tokens", returned_context_tokens)
            metadata.setdefault("returned_context_chars", _first_int(payload.get("output_chars")))
        events.append(
            _event(
                event_type,
                _float(row.get("timestamp")),
                task_id,
                run_id,
                tool_name=str(row.get("tool_name") or payload.get("tool_name") or ""),
                metadata=metadata,
            )
        )
        if event_type == "tool_call_end":
            events.append(_event("task_resume", _float(row.get("timestamp")), task_id, run_id))
    return events


def _legacy_tool_return_tokens(payload: dict[str, Any]) -> int:
    explicit = _first_int(
        payload.get("returned_context_tokens"),
        payload.get("output_tokens"),
        payload.get("token_count"),
    )
    if explicit is not None:
        return explicit
    output_chars = _first_int(payload.get("output_chars"))
    if output_chars is not None:
        return max(1, int(output_chars / 4))
    preview = payload.get("output_preview")
    if isinstance(preview, str) and preview:
        return max(1, int(len(preview) / 4))
    return 0


def _convert_agentvm_events(
    rows: list[dict[str, Any]],
    run_id: str,
    *,
    config: ProfilerConfig,
) -> list[ProfilerEvent]:
    events: list[ProfilerEvent] = []
    for row in rows:
        payload = row.get("payload") if isinstance(row.get("payload"), dict) else {}
        task_id = str(payload.get("pid") or payload.get("task_id") or "unknown")
        request_id = _optional_str(payload.get("request_id"))
        ts = _float(row.get("timestamp"))
        event_name = str(row.get("event") or "")
        queue = payload.get("queue") if isinstance(payload.get("queue"), dict) else {}
        tier = queue.get("kv_tier_tokens") if isinstance(queue.get("kv_tier_tokens"), dict) else {}
        if event_name in {"admit_llm", "queue_admission"}:
            events.append(
                _event(
                    "task_admit" if event_name == "admit_llm" else "task_arrive",
                    ts,
                    task_id,
                    run_id,
                    request_id=request_id,
                    turn_id=_first_int(payload.get("request_index")),
                    kv_tokens=_first_int(payload.get("estimated_tokens")),
                    queue_len=_first_int(payload.get("waiting"), queue.get("waiting_requests")),
                    metadata={"agentvm_event": event_name, **payload},
                )
            )
        if event_name in {"standby_reclaim", "demote_kv", "offload_kv"} or payload.get("to_kv_state") in {
            "cpu_exact",
            "cpu_compressed",
            "gpu_compressed",
            "recompute_only",
        }:
            events.append(
                _event(
                    "kv_cache_offload",
                    ts,
                    task_id,
                    run_id,
                    request_id=request_id,
                    kv_tokens=_first_int(payload.get("resident_tokens"), payload.get("estimated_tokens")),
                    metadata={"agentvm_event": event_name, **payload},
                )
            )
        if event_name in {"restore_kv", "prefetch_kv"} or payload.get("reason") in {"restore", "prefetch"}:
            events.append(
                _event(
                    "kv_cache_reload",
                    ts,
                    task_id,
                    run_id,
                    request_id=request_id,
                    kv_tokens=_first_int(payload.get("resident_tokens"), payload.get("estimated_tokens")),
                    metadata={"agentvm_event": event_name, **payload},
                )
            )
        if tier:
            active = _first_int(tier.get("gpu_exact_tokens"), 0) or 0
            idle = _first_int(tier.get("gpu_standby_tokens"), 0) or 0
            offloaded = (
                (_first_int(tier.get("cpu_exact_tokens"), 0) or 0)
                + (_first_int(tier.get("cpu_compressed_tokens"), 0) or 0)
                + (_first_int(tier.get("gpu_compressed_tokens"), 0) or 0)
            )
            events.append(
                _event(
                    "runtime_sample",
                    ts,
                    task_id,
                    run_id,
                    request_id=request_id,
                    kv_tokens=active + idle + offloaded,
                    kv_bytes=(active + idle + offloaded) * config.kv_bytes_per_token,
                    queue_len=_first_int(queue.get("waiting_requests")),
                    metadata={
                        "active_kv_bytes": active * config.kv_bytes_per_token,
                        "idle_kv_bytes": idle * config.kv_bytes_per_token,
                        "offloaded_kv_bytes": offloaded * config.kv_bytes_per_token,
                        "gpu_memory_pressure": queue.get("kv_token_pressure"),
                        "agentvm_event": event_name,
                    },
                )
            )
    return events


def _convert_runtime_samples(
    rows: list[dict[str, Any]],
    run_id: str,
    *,
    config: ProfilerConfig,
) -> list[ProfilerEvent]:
    events: list[ProfilerEvent] = []
    for row in rows:
        runtime = row.get("runtime") if isinstance(row.get("runtime"), dict) else {}
        values = runtime.get("values") if isinstance(runtime.get("values"), dict) else {}
        ts = _float(row.get("timestamp"), row.get("time"), runtime.get("timestamp"))
        used_tokens = _first_int(
            values.get("sglang:num_used_tokens"),
            values.get("vllm:num_used_tokens"),
            values.get("vllm:gpu_cache_usage_perc"),
        )
        max_tokens = _first_int(values.get("sglang:max_total_num_tokens"))
        token_usage = _first_float(
            values.get("sglang:token_usage"),
            values.get("vllm:gpu_cache_usage_perc"),
        )
        total_bytes = used_tokens * config.kv_bytes_per_token if used_tokens is not None else None
        if total_bytes is None and token_usage and max_tokens:
            total_bytes = int(token_usage * max_tokens * config.kv_bytes_per_token)
        metadata = {
            "source": "agentvm_online_runtime_samples",
            "total_kv_bytes": total_bytes,
            "active_kv_bytes": total_bytes,
            "idle_kv_bytes": None,
            "offloaded_kv_bytes": None,
            "gpu_memory_pressure": token_usage,
            "num_live_blocks": None,
            "num_evicted_blocks": _first_int(values.get("sglang:evicted_tokens_total")),
            "num_reload_blocks": None,
            "runtime": runtime,
            "client_active_tasks": row.get("client_active_tasks"),
            "policy": row.get("policy"),
        }
        events.append(
            _event(
                "runtime_sample",
                ts,
                str(row.get("task_dir") or "runtime"),
                run_id,
                kv_tokens=used_tokens,
                kv_bytes=total_bytes,
                gpu_util=_first_float(values.get("sglang:utilization")),
                batch_size=_first_int(
                    values.get("sglang:num_running_reqs"),
                    values.get("vllm:num_requests_running"),
                ),
                queue_len=_first_int(
                    values.get("sglang:num_queue_reqs"),
                    values.get("vllm:num_requests_waiting"),
                ),
                metadata=metadata,
            )
        )
    return events


def _convert_kv_trace_event(row: dict[str, Any], *, config: ProfilerConfig) -> ProfilerEvent:
    payload = row.get("payload") if isinstance(row.get("payload"), dict) else {}
    name = str(row.get("name") or "")
    action = name.split(".", 1)[1] if "." in name else name
    mapping = {
        "hit": "kv_cache_hit",
        "miss": "kv_cache_miss",
        "insert": "kv_cache_insert",
        "evict": "kv_cache_evict",
        "eviction": "kv_cache_evict",
        "offload": "kv_cache_offload",
        "standby": "kv_cache_insert",
        "reload": "kv_cache_reload",
        "restore": "kv_cache_reload",
    }
    event_type = mapping.get(action, f"kv_cache_{action}" if action else "kv_cache_insert")
    tokens = _first_int(payload.get("tokens"), payload.get("kv_tokens"))
    return _event(
        event_type,
        _float(row.get("timestamp")),
        str(row.get("agent_id") or row.get("request_id") or "unknown"),
        str(row.get("run_id") or config.run_id or ""),
        request_id=_optional_str(row.get("request_id")),
        kv_tokens=tokens,
        kv_bytes=_first_int(payload.get("kv_bytes")) or (tokens * config.kv_bytes_per_token if tokens else None),
        cache_hit_tokens=_first_int(payload.get("cache_hit_tokens")),
        cache_miss_tokens=_first_int(payload.get("cache_miss_tokens")),
        metadata={"source_name": name, **payload},
    )


def _finish_times_by_task(requests: list[dict[str, Any]]) -> dict[str, float]:
    result: dict[str, float] = {}
    for row in requests:
        task_id = str(row.get("task_dir") or row.get("agent_id") or row.get("request_id") or "unknown")
        result[task_id] = max(result.get(task_id, 0.0), _float(row.get("ended_at")))
    return result


def _llm_split_ts(start: float, end: float, payload: dict[str, Any]) -> float:
    duration = max(0.0, end - start)
    ttft_s = _first_float(payload.get("ttft_s"), payload.get("time_to_first_token_s"))
    if ttft_s > 0:
        return min(end, start + ttft_s)
    return start + duration * 0.35


def _optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value)
    return text if text else None


def _float(*values: Any) -> float:
    for value in values:
        try:
            return float(value)
        except (TypeError, ValueError):
            continue
    return 0.0


def _first_int(*values: Any) -> int | None:
    for value in values:
        if value is None or value == "":
            continue
        try:
            return int(float(value))
        except (TypeError, ValueError):
            continue
    return None


def _first_float(*values: Any) -> float:
    for value in values:
        if value is None or value == "":
            continue
        try:
            return float(value)
        except (TypeError, ValueError):
            continue
    return 0.0


def read_json_file(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))
