"""Best-effort SGLang serving log parser for KV/cache telemetry."""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Iterable

from agentserve_profiler.profiler.event_schema import ProfilerEvent


_TS_RE = re.compile(r"^\[(?P<ts>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\]\s+(?P<body>.*)$")
_MAX_TOTAL_RE = re.compile(r"max_total_num_tokens=(?P<tokens>\d+)")
_AVAILABLE_GPU_MEM_RE = re.compile(r"available_gpu_mem=(?P<amount>[0-9.]+)\s*(?P<unit>[KMGT]?B)")
_PREFILL_RE = re.compile(
    r"Prefill batch, #new-seq: (?P<new_seq>\d+), #new-token: (?P<new_token>\d+), "
    r"#cached-token: (?P<cached_token>\d+), token usage: (?P<token_usage>[0-9.]+), "
    r"#running-req: (?P<running_req>\d+), #queue-req: (?P<queue_req>\d+), "
    r"input throughput \(token/s\): (?P<input_throughput>[0-9.]+), cuda graph: (?P<cuda_graph>\w+)"
)
_DECODE_RE = re.compile(
    r"Decode batch, #running-req: (?P<running_req>\d+), #token: (?P<token>\d+), "
    r"token usage: (?P<token_usage>[0-9.]+), cuda graph: (?P<cuda_graph>\w+), "
    r"gen throughput \(token/s\): (?P<gen_throughput>[0-9.]+), #queue-req: (?P<queue_req>\d+)"
)


def parse_sglang_log_events(
    paths: Iterable[str | Path],
    *,
    run_id: str,
    kv_bytes_per_token: int = 512,
    start_ts: float | None = None,
    end_ts: float | None = None,
) -> list[ProfilerEvent]:
    """Parse SGLang text logs into coarse backend-observed KV events.

    SGLang's standard info logs expose batch-level ``#cached-token``,
    ``#new-token`` and ``token usage``. They are not request-level KV block
    traces, but they are enough to recover empirical cache-hit-rate and memory
    pressure timelines for profiler runs whose benchmark result files only
    contain LLM usage totals.
    """

    events: list[ProfilerEvent] = []
    capacity_tokens: int | None = None
    capacity_bytes: int | None = None
    for path_like in paths:
        path = Path(path_like)
        if not path.exists():
            continue
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for line_number, line in enumerate(lines, start=1):
            capacity_match = _MAX_TOTAL_RE.search(line)
            if capacity_match:
                capacity_tokens = _int(capacity_match.group("tokens"))
            memory_match = _AVAILABLE_GPU_MEM_RE.search(line)
            if memory_match:
                capacity_bytes = _memory_bytes(memory_match.group("amount"), memory_match.group("unit"))

            match = _TS_RE.match(line)
            if not match:
                continue
            ts = _parse_ts(match.group("ts"))
            if start_ts is not None and ts < start_ts:
                continue
            if end_ts is not None and ts > end_ts:
                continue
            body = match.group("body")
            prefill = _PREFILL_RE.search(body)
            if prefill:
                events.extend(
                    _prefill_events(
                        prefill,
                        ts=ts,
                        run_id=run_id,
                        path=path,
                        line_number=line_number,
                        capacity_tokens=capacity_tokens,
                        capacity_bytes=capacity_bytes,
                        kv_bytes_per_token=kv_bytes_per_token,
                    )
                )
                continue
            decode = _DECODE_RE.search(body)
            if decode:
                events.append(
                    _decode_runtime_sample(
                        decode,
                        ts=ts,
                        run_id=run_id,
                        path=path,
                        line_number=line_number,
                        capacity_tokens=capacity_tokens,
                        capacity_bytes=capacity_bytes,
                        kv_bytes_per_token=kv_bytes_per_token,
                    )
                )
    return sorted(events, key=lambda event: (event.ts, event.request_id or ""))


def _prefill_events(
    match: re.Match[str],
    *,
    ts: float,
    run_id: str,
    path: Path,
    line_number: int,
    capacity_tokens: int | None,
    capacity_bytes: int | None,
    kv_bytes_per_token: int,
) -> list[ProfilerEvent]:
    new_seq = _int(match.group("new_seq"))
    new_tokens = _int(match.group("new_token"))
    cached_tokens = _int(match.group("cached_token"))
    token_usage = _float(match.group("token_usage"))
    running_req = _int(match.group("running_req"))
    queue_req = _int(match.group("queue_req"))
    request_id = f"sglang:{path.stem}:prefill:{line_number}"
    observed_tokens = cached_tokens + new_tokens
    total_tokens = _capacity_tokens(token_usage, capacity_tokens, observed_tokens)
    token_bytes = _token_bytes(capacity_tokens, capacity_bytes, kv_bytes_per_token)
    total_bytes = _capacity_bytes(token_usage, capacity_bytes, total_tokens, token_bytes)
    common_metadata = {
        "source": "sglang_log",
        "telemetry_scope": "backend_batch",
        "batch_kind": "prefill",
        "log_path": str(path),
        "line_number": line_number,
        "new_seq": new_seq,
        "new_tokens": new_tokens,
        "cached_tokens": cached_tokens,
        "token_usage": token_usage,
        "input_throughput_tokens_per_s": _float(match.group("input_throughput")),
        "cuda_graph": match.group("cuda_graph").lower() == "true",
        "max_total_num_tokens": capacity_tokens,
        "kv_capacity_bytes": capacity_bytes,
        "bytes_per_token_estimate": token_bytes,
        "total_kv_bytes": total_bytes,
        "active_kv_bytes": total_bytes,
        "idle_kv_bytes": 0,
        "offloaded_kv_bytes": 0,
        "gpu_memory_pressure": token_usage,
        "num_live_blocks": running_req,
    }
    events = [
        ProfilerEvent(
            ts=ts,
            event_type="runtime_sample",
            task_id="sglang:backend",
            request_id=request_id,
            agent_id="sglang",
            kv_tokens=total_tokens,
            kv_bytes=total_bytes,
            batch_size=new_seq,
            queue_len=queue_req,
            metadata=common_metadata,
            run_id=run_id,
        )
    ]
    total_input = cached_tokens + new_tokens
    if cached_tokens:
        events.append(
            ProfilerEvent(
                ts=ts,
                event_type="kv_cache_hit",
                task_id="sglang:backend",
                request_id=request_id,
                agent_id="sglang",
                kv_tokens=cached_tokens,
                kv_bytes=int(cached_tokens * token_bytes),
                cache_hit_tokens=cached_tokens,
                cache_miss_tokens=0,
                cache_hit_ratio=cached_tokens / total_input if total_input else None,
                batch_size=new_seq,
                queue_len=queue_req,
                metadata={**common_metadata, "segment_type": "cached_input", "block_id": "sglang:cached_input"},
                run_id=run_id,
            )
        )
    if new_tokens:
        events.append(
            ProfilerEvent(
                ts=ts,
                event_type="kv_cache_miss",
                task_id="sglang:backend",
                request_id=request_id,
                agent_id="sglang",
                kv_tokens=new_tokens,
                kv_bytes=int(new_tokens * token_bytes),
                cache_hit_tokens=0,
                cache_miss_tokens=new_tokens,
                cache_hit_ratio=0.0,
                batch_size=new_seq,
                queue_len=queue_req,
                metadata={**common_metadata, "segment_type": "new_input", "block_id": "sglang:new_input"},
                run_id=run_id,
            )
        )
    return events


def _decode_runtime_sample(
    match: re.Match[str],
    *,
    ts: float,
    run_id: str,
    path: Path,
    line_number: int,
    capacity_tokens: int | None,
    capacity_bytes: int | None,
    kv_bytes_per_token: int,
) -> ProfilerEvent:
    running_req = _int(match.group("running_req"))
    token_count = _int(match.group("token"))
    token_usage = _float(match.group("token_usage"))
    queue_req = _int(match.group("queue_req"))
    total_tokens = _capacity_tokens(token_usage, capacity_tokens, token_count)
    token_bytes = _token_bytes(capacity_tokens, capacity_bytes, kv_bytes_per_token)
    total_bytes = _capacity_bytes(token_usage, capacity_bytes, total_tokens, token_bytes)
    return ProfilerEvent(
        ts=ts,
        event_type="runtime_sample",
        task_id="sglang:backend",
        request_id=f"sglang:{path.stem}:decode:{line_number}",
        agent_id="sglang",
        kv_tokens=total_tokens,
        kv_bytes=total_bytes,
        batch_size=running_req,
        queue_len=queue_req,
        metadata={
            "source": "sglang_log",
            "telemetry_scope": "backend_batch",
            "batch_kind": "decode",
            "log_path": str(path),
            "line_number": line_number,
            "running_req": running_req,
            "decode_batch_tokens": token_count,
            "token_usage": token_usage,
            "generation_throughput_tokens_per_s": _float(match.group("gen_throughput")),
            "cuda_graph": match.group("cuda_graph").lower() == "true",
            "max_total_num_tokens": capacity_tokens,
            "kv_capacity_bytes": capacity_bytes,
            "bytes_per_token_estimate": token_bytes,
            "total_kv_bytes": total_bytes,
            "active_kv_bytes": total_bytes,
            "idle_kv_bytes": 0,
            "offloaded_kv_bytes": 0,
            "gpu_memory_pressure": token_usage,
            "num_live_blocks": running_req,
        },
        run_id=run_id,
    )


def _capacity_tokens(token_usage: float | None, capacity_tokens: int | None, fallback: int) -> int | None:
    if token_usage is not None and capacity_tokens:
        return max(fallback, int(token_usage * capacity_tokens))
    return fallback or None


def _capacity_bytes(
    token_usage: float | None,
    capacity_bytes: int | None,
    total_tokens: int | None,
    token_bytes: float,
) -> int | None:
    if token_usage is not None and capacity_bytes:
        return int(token_usage * capacity_bytes)
    if total_tokens is not None:
        return int(total_tokens * token_bytes)
    return None


def _token_bytes(capacity_tokens: int | None, capacity_bytes: int | None, fallback: int) -> float:
    if capacity_tokens and capacity_bytes:
        return capacity_bytes / capacity_tokens
    return float(fallback)


def _memory_bytes(amount: object, unit: str) -> int | None:
    value = _float(amount)
    if value is None:
        return None
    multipliers = {
        "KB": 1024,
        "MB": 1024**2,
        "GB": 1024**3,
        "TB": 1024**4,
        "B": 1,
    }
    return int(value * multipliers.get(unit.upper(), 1))


def _parse_ts(value: str) -> float:
    # SGLang's plain text logs use local wall-clock time without an explicit
    # offset. Match Python's handling of tau2's naive ISO timestamps so log
    # telemetry can be filtered against benchmark result windows.
    return datetime.strptime(value, "%Y-%m-%d %H:%M:%S").timestamp()


def _int(value: object) -> int:
    try:
        return int(float(value or 0))
    except (TypeError, ValueError):
        return 0


def _float(value: object) -> float | None:
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None
