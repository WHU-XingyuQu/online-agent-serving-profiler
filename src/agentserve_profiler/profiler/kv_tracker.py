"""KV-cache characterization beyond aggregate hit rate."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from agentserve_profiler.io import percentile
from agentserve_profiler.profiler.event_schema import ProfilerEvent, canonical_segment_type


KV_SUMMARY_FIELDS = [
    "run_id",
    "block_id",
    "segment_type",
    "task_id",
    "first_insert_time",
    "last_access_time",
    "reuse_count",
    "reuse_interval_mean",
    "reuse_interval_p50",
    "reuse_interval_p90",
    "reuse_interval_p99",
    "idle_residency_time",
    "evicted_before_reuse",
    "hit_tokens",
    "miss_tokens",
    "inserted_tokens",
    "kv_bytes",
    "eviction_count",
    "offload_count",
    "reload_count",
]


@dataclass(slots=True)
class KVAggregation:
    kv_summary: list[dict[str, Any]]
    hit_rate_series: list[dict[str, Any]]
    pressure_series: list[dict[str, Any]]
    reuse_intervals: list[float]
    reuse_count_distribution: dict[str, int]
    segment_composition: dict[str, dict[str, float]]
    evicted_before_reuse_ratio: float | None
    idle_residency_times: list[float] = field(default_factory=list)


def aggregate_kv(
    events: list[ProfilerEvent],
    *,
    segment_markers: dict[str, list[str]] | None = None,
) -> KVAggregation:
    events = sorted(events, key=lambda event: (event.ts, event.task_id, event.event_type))
    blocks: dict[str, dict[str, Any]] = {}
    hit_rate_series: list[dict[str, Any]] = []
    pressure_series: list[dict[str, Any]] = []
    cumulative_hit = 0
    cumulative_miss = 0
    cumulative_gpu_hit = 0
    cumulative_cpu_hit = 0
    cumulative_storage_hit = 0
    cumulative_transfer_bytes = 0
    cumulative_transfer_ms = 0.0
    previous_backend_tier_hits: dict[str, float] | None = None
    previous_backend_transfer_ms: float | None = None
    segment_hit: Counter[str] = Counter()
    segment_miss: Counter[str] = Counter()
    evicted_blocks: set[str] = set()
    later_reused_after_evict: set[str] = set()

    for event in events:
        if event.event_type == "runtime_sample":
            backend_hit_sample = _backend_runtime_hit_sample(
                event,
                previous_backend_tier_hits=previous_backend_tier_hits,
                previous_backend_transfer_ms=previous_backend_transfer_ms,
            )
            previous_backend_tier_hits = backend_hit_sample["absolute_tier_hits"]
            previous_backend_transfer_ms = backend_hit_sample["absolute_transfer_ms"]
            row = backend_hit_sample.get("row")
            if row is not None:
                hit_rate_series.append(row)
        if event.event_type.startswith("kv_cache"):
            for access in _iter_kv_accesses(event, segment_markers=segment_markers):
                block_id = access["block_id"]
                segment_type = access["segment_type"]
                block = blocks.setdefault(
                    block_id,
                    {
                        "run_id": event.run_id or "",
                        "block_id": block_id,
                        "segment_type": segment_type,
                        "task_id": event.task_id,
                        "first_insert_time": None,
                        "last_access_time": None,
                        "reuse_intervals": [],
                        "reuse_count": 0,
                        "idle_residency_start": None,
                        "idle_residency_time": 0.0,
                        "evicted_before_reuse": False,
                        "hit_tokens": 0,
                        "miss_tokens": 0,
                        "inserted_tokens": 0,
                        "kv_bytes": 0,
                        "eviction_count": 0,
                        "offload_count": 0,
                        "reload_count": 0,
                    },
                )
                _apply_access(block, event, access, evicted_blocks, later_reused_after_evict)
                hit_tokens = int(access.get("hit_tokens") or 0)
                miss_tokens = int(access.get("miss_tokens") or 0)
                cumulative_hit += hit_tokens
                cumulative_miss += miss_tokens
                segment_hit[segment_type] += hit_tokens
                segment_miss[segment_type] += miss_tokens
            if event.event_type in {"kv_cache_hit", "kv_cache_miss"}:
                event_hit = _int(event.cache_hit_tokens)
                event_miss = _int(event.cache_miss_tokens)
                tier = event.metadata or {}
                event_gpu_hit = _int(tier.get("gpu_hit_tokens"), tier.get("gpu_cache_hit_tokens"))
                event_cpu_hit = _int(
                    tier.get("cpu_hit_tokens"),
                    tier.get("host_hit_tokens"),
                    tier.get("cpu_cache_hit_tokens"),
                    tier.get("host_cache_hit_tokens"),
                )
                event_storage_hit = _int(tier.get("storage_hit_tokens"), tier.get("disk_hit_tokens"))
                event_transfer_bytes = _int(
                    tier.get("cpu_gpu_transfer_bytes"),
                    tier.get("transfer_bytes"),
                    tier.get("reload_bytes"),
                )
                event_transfer_ms = _float(
                    tier.get("cpu_gpu_transfer_ms"),
                    tier.get("transfer_ms"),
                    tier.get("reload_ms"),
                    tier.get("transfer_latency_ms"),
                )
                cumulative_gpu_hit += event_gpu_hit
                cumulative_cpu_hit += event_cpu_hit
                cumulative_storage_hit += event_storage_hit
                cumulative_transfer_bytes += event_transfer_bytes
                cumulative_transfer_ms += event_transfer_ms
                hit_rate_series.append(
                    {
                        "ts": event.ts,
                        "overall_hit_ratio": _ratio(cumulative_hit, cumulative_hit + cumulative_miss),
                        "instant_hit_ratio": _ratio(event_hit, event_hit + event_miss),
                        "event_hit_tokens": event_hit,
                        "event_miss_tokens": event_miss,
                        "gpu_hit_tokens": event_gpu_hit,
                        "cpu_hit_tokens": event_cpu_hit,
                        "storage_hit_tokens": event_storage_hit,
                        "gpu_hit_ratio": _ratio(event_gpu_hit, event_gpu_hit + event_cpu_hit + event_storage_hit),
                        "cpu_hit_ratio": _ratio(event_cpu_hit, event_gpu_hit + event_cpu_hit + event_storage_hit),
                        "storage_hit_ratio": _ratio(
                            event_storage_hit,
                            event_gpu_hit + event_cpu_hit + event_storage_hit,
                        ),
                        "cumulative_gpu_hit_ratio": _ratio(
                            cumulative_gpu_hit,
                            cumulative_gpu_hit + cumulative_cpu_hit + cumulative_storage_hit,
                        ),
                        "cumulative_cpu_hit_ratio": _ratio(
                            cumulative_cpu_hit,
                            cumulative_gpu_hit + cumulative_cpu_hit + cumulative_storage_hit,
                        ),
                        "cumulative_storage_hit_ratio": _ratio(
                            cumulative_storage_hit,
                            cumulative_gpu_hit + cumulative_cpu_hit + cumulative_storage_hit,
                        ),
                        "cpu_gpu_transfer_bytes": event_transfer_bytes,
                        "cpu_gpu_transfer_ms": event_transfer_ms,
                        "cumulative_cpu_gpu_transfer_bytes": cumulative_transfer_bytes,
                        "cumulative_cpu_gpu_transfer_ms": cumulative_transfer_ms,
                        **{
                            f"{segment}_hit_ratio": _ratio(
                                segment_hit.get(segment, 0),
                                segment_hit.get(segment, 0) + segment_miss.get(segment, 0),
                            )
                            for segment in sorted(set(segment_hit) | set(segment_miss))
                        },
                    }
                )
        sample = _pressure_sample(event, blocks)
        if sample is not None:
            pressure_series.append(sample)

    rows: list[dict[str, Any]] = []
    reuse_intervals: list[float] = []
    idle_times: list[float] = []
    for block in blocks.values():
        intervals = [float(value) for value in block.pop("reuse_intervals")]
        reuse_intervals.extend(intervals)
        idle_times.append(float(block.get("idle_residency_time") or 0.0))
        rows.append(
            {
                **block,
                "reuse_interval_mean": sum(intervals) / len(intervals) if intervals else None,
                "reuse_interval_p50": percentile(intervals, 50) if intervals else None,
                "reuse_interval_p90": percentile(intervals, 90) if intervals else None,
                "reuse_interval_p99": percentile(intervals, 99) if intervals else None,
            }
        )
    evicted_before_reuse_count = sum(1 for row in rows if row.get("evicted_before_reuse"))
    evicted_count = sum(1 for row in rows if row.get("eviction_count"))
    return KVAggregation(
        kv_summary=sorted(rows, key=lambda row: (row.get("segment_type") or "", row.get("block_id") or "")),
        hit_rate_series=hit_rate_series,
        pressure_series=pressure_series,
        reuse_intervals=sorted(reuse_intervals),
        reuse_count_distribution=dict(Counter(str(row.get("reuse_count") or 0) for row in rows)),
        segment_composition={
            segment: {
                "hit_tokens": float(segment_hit.get(segment, 0)),
                "miss_tokens": float(segment_miss.get(segment, 0)),
                "hit_ratio": _ratio(
                    segment_hit.get(segment, 0),
                    segment_hit.get(segment, 0) + segment_miss.get(segment, 0),
                ),
            }
            for segment in sorted(set(segment_hit) | set(segment_miss))
        },
        evicted_before_reuse_ratio=(
            evicted_before_reuse_count / evicted_count if evicted_count else None
        ),
        idle_residency_times=idle_times,
    )


def _backend_runtime_hit_sample(
    event: ProfilerEvent,
    *,
    previous_backend_tier_hits: dict[str, float] | None,
    previous_backend_transfer_ms: float | None,
) -> dict[str, Any]:
    metadata = event.metadata or {}
    runtime = metadata.get("runtime") if isinstance(metadata.get("runtime"), dict) else {}
    values = runtime.get("values") if isinstance(runtime.get("values"), dict) else {}
    absolute = {
        "gpu": _metric_value(values, "sglang:cached_tokens_total", cache_source="device"),
        "cpu": _metric_value(values, "sglang:cached_tokens_total", cache_source="host"),
        "storage": _metric_value(values, "sglang:cached_tokens_total", cache_source="storage"),
    }
    transfer_ms = _metric_value(values, "sglang:load_back_duration_seconds_sum")
    if transfer_ms is not None:
        transfer_ms *= 1000.0
    else:
        transfer_ms = _metric_value(values, "sglang:kv_transfer_latency_ms")
    previous_backend_tier_hits = previous_backend_tier_hits or {}
    deltas = {
        tier: max(0.0, value - previous_backend_tier_hits.get(tier, value))
        for tier, value in absolute.items()
        if value is not None
    }
    transfer_delta_ms = 0.0
    if transfer_ms is not None:
        transfer_delta_ms = max(0.0, transfer_ms - (previous_backend_transfer_ms if previous_backend_transfer_ms is not None else transfer_ms))
    total = sum(deltas.values())
    row = None
    if total > 0:
        row = {
            "ts": event.ts,
            "tier_source": "backend_runtime",
            "event_hit_tokens": total,
            "event_miss_tokens": 0,
            "gpu_hit_tokens": deltas.get("gpu", 0.0),
            "cpu_hit_tokens": deltas.get("cpu", 0.0),
            "storage_hit_tokens": deltas.get("storage", 0.0),
            "gpu_hit_ratio": _ratio(deltas.get("gpu", 0.0), total),
            "cpu_hit_ratio": _ratio(deltas.get("cpu", 0.0), total),
            "storage_hit_ratio": _ratio(deltas.get("storage", 0.0), total),
            "cpu_gpu_transfer_bytes": 0,
            "cpu_gpu_transfer_ms": transfer_delta_ms,
        }
    return {
        "row": row,
        "absolute_tier_hits": {tier: value for tier, value in absolute.items() if value is not None},
        "absolute_transfer_ms": transfer_ms,
    }


def _metric_value(values: dict[str, Any], metric_name: str, *, cache_source: str | None = None) -> float | None:
    if cache_source is None:
        return _maybe_float(values.get(metric_name))
    prefix = f"{metric_name}{{"
    for key, value in values.items():
        if key.startswith(prefix) and f"cache_source={cache_source}" in key:
            return _maybe_float(value)
    return None


def _iter_kv_accesses(
    event: ProfilerEvent,
    *,
    segment_markers: dict[str, list[str]] | None = None,
) -> list[dict[str, Any]]:
    metadata = event.metadata or {}
    raw_segments = metadata.get("segments") if isinstance(metadata.get("segments"), list) else None
    if raw_segments:
        accesses = []
        for index, segment in enumerate(raw_segments):
            if not isinstance(segment, dict):
                continue
            tokens = _int(segment.get("tokens"), segment.get("kv_tokens"), event.kv_tokens)
            hit_tokens = _int(segment.get("cache_hit_tokens"), segment.get("hit_tokens"))
            miss_tokens = _int(segment.get("cache_miss_tokens"), segment.get("miss_tokens"))
            if event.event_type == "kv_cache_hit" and not hit_tokens and tokens:
                hit_tokens = tokens
            if event.event_type == "kv_cache_miss" and not miss_tokens and tokens:
                miss_tokens = tokens
            accesses.append(
                {
                    "block_id": str(
                        segment.get("block_id")
                        or segment.get("sha256")
                        or f"{event.request_id or event.task_id}:{index}"
                    ),
                    "segment_type": canonical_segment_type(
                        segment.get("segment_type") or segment.get("kind")
                    ),
                    "tokens": tokens,
                    "bytes": _int(segment.get("kv_bytes"), default=tokens * 512),
                    "hit_tokens": hit_tokens,
                    "miss_tokens": miss_tokens,
                }
            )
        return accesses

    prompt_text = metadata.get("prompt_text") or metadata.get("prompt") or metadata.get("text")
    if isinstance(prompt_text, str) and segment_markers:
        accesses = _prompt_marker_accesses(event, prompt_text, segment_markers)
        if accesses:
            return accesses

    segment_type = canonical_segment_type(
        metadata.get("segment_type")
        or metadata.get("prefix_segment")
        or metadata.get("kind")
        or metadata.get("segment")
    )
    tokens = _int(event.kv_tokens, event.token_len)
    hit_tokens = _int(event.cache_hit_tokens)
    miss_tokens = _int(event.cache_miss_tokens)
    if event.event_type == "kv_cache_hit" and not hit_tokens and tokens:
        hit_tokens = tokens
    if event.event_type == "kv_cache_miss" and not miss_tokens and tokens:
        miss_tokens = tokens
    return [
        {
            "block_id": str(metadata.get("block_id") or metadata.get("sha256") or f"{event.task_id}:{segment_type}"),
            "segment_type": segment_type,
            "tokens": tokens,
            "bytes": _int(event.kv_bytes, default=tokens * 512),
            "hit_tokens": hit_tokens,
            "miss_tokens": miss_tokens,
        }
    ]


def _prompt_marker_accesses(
    event: ProfilerEvent,
    prompt_text: str,
    markers: dict[str, list[str]],
) -> list[dict[str, Any]]:
    positions: list[tuple[int, str]] = []
    for segment, needles in markers.items():
        for marker in needles:
            index = prompt_text.find(marker)
            if index >= 0:
                positions.append((index, canonical_segment_type(segment)))
                break
    if not positions:
        return []
    positions.sort(key=lambda item: item[0])
    total_tokens = _int(event.kv_tokens, event.input_tokens, event.token_len, default=0)
    total_chars = max(1, len(prompt_text))
    accesses: list[dict[str, Any]] = []
    for index, (start, segment_type) in enumerate(positions):
        end = positions[index + 1][0] if index + 1 < len(positions) else len(prompt_text)
        chars = max(1, end - start)
        tokens = max(1, int(total_tokens * chars / total_chars)) if total_tokens else 0
        hit_tokens = tokens if event.event_type == "kv_cache_hit" else 0
        miss_tokens = tokens if event.event_type == "kv_cache_miss" else 0
        accesses.append(
            {
                "block_id": f"{event.request_id or event.task_id}:{segment_type}:{index}",
                "segment_type": segment_type,
                "tokens": tokens,
                "bytes": _int(event.kv_bytes, default=tokens * 512),
                "hit_tokens": hit_tokens,
                "miss_tokens": miss_tokens,
            }
        )
    return accesses


def _apply_access(
    block: dict[str, Any],
    event: ProfilerEvent,
    access: dict[str, Any],
    evicted_blocks: set[str],
    later_reused_after_evict: set[str],
) -> None:
    block_id = access["block_id"]
    block["last_access_time"] = event.ts
    block["kv_bytes"] = max(int(block.get("kv_bytes") or 0), int(access.get("bytes") or 0))
    if event.event_type == "kv_cache_insert":
        if block.get("first_insert_time") is None:
            block["first_insert_time"] = event.ts
        block["inserted_tokens"] = int(block.get("inserted_tokens") or 0) + int(access.get("tokens") or 0)
        block["idle_residency_start"] = event.ts
    elif event.event_type == "kv_cache_hit":
        last = block.get("last_hit_time") or block.get("first_insert_time")
        if last is not None:
            interval = max(0.0, event.ts - float(last))
            block["reuse_intervals"].append(interval)
        if block_id in evicted_blocks:
            block["evicted_before_reuse"] = True
            later_reused_after_evict.add(block_id)
        block["reuse_count"] = int(block.get("reuse_count") or 0) + 1
        block["hit_tokens"] = int(block.get("hit_tokens") or 0) + int(access.get("hit_tokens") or 0)
        block["last_hit_time"] = event.ts
        if block.get("idle_residency_start") is not None:
            block["idle_residency_time"] = float(block.get("idle_residency_time") or 0.0) + max(
                0.0, event.ts - float(block["idle_residency_start"])
            )
            block["idle_residency_start"] = event.ts
    elif event.event_type == "kv_cache_miss":
        block["miss_tokens"] = int(block.get("miss_tokens") or 0) + int(access.get("miss_tokens") or 0)
    elif event.event_type == "kv_cache_evict":
        block["eviction_count"] = int(block.get("eviction_count") or 0) + 1
        evicted_blocks.add(block_id)
        if not block.get("reuse_count"):
            block["evicted_before_reuse"] = True
    elif event.event_type == "kv_cache_offload":
        block["offload_count"] = int(block.get("offload_count") or 0) + 1
        if block.get("idle_residency_start") is not None:
            block["idle_residency_time"] = float(block.get("idle_residency_time") or 0.0) + max(
                0.0, event.ts - float(block["idle_residency_start"])
            )
            block["idle_residency_start"] = None
    elif event.event_type == "kv_cache_reload":
        block["reload_count"] = int(block.get("reload_count") or 0) + 1
        block["idle_residency_start"] = event.ts


def _pressure_sample(event: ProfilerEvent, blocks: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    metadata = event.metadata or {}
    if any(
        key in metadata
        for key in (
            "total_kv_bytes",
            "active_kv_bytes",
            "idle_kv_bytes",
            "offloaded_kv_bytes",
            "gpu_memory_pressure",
            "gpu_util",
            "gpu_mem_allocated",
            "gpu_mem_reserved",
        )
    ) or any(
        value is not None
        for value in (
            event.gpu_util,
            event.gpu_mem_allocated,
            event.gpu_mem_reserved,
        )
    ):
        total = _int(metadata.get("total_kv_bytes"), event.kv_bytes)
        active = _int(metadata.get("active_kv_bytes"))
        idle = _int(metadata.get("idle_kv_bytes"))
        offloaded = _int(metadata.get("offloaded_kv_bytes"))
        return {
            "ts": event.ts,
            "total_kv_bytes": total or active + idle + offloaded,
            "active_kv_bytes": active,
            "idle_kv_bytes": idle,
            "offloaded_kv_bytes": offloaded,
            "num_live_blocks": _int(metadata.get("num_live_blocks"), default=len(blocks)),
            "num_evicted_blocks": _int(metadata.get("num_evicted_blocks")),
            "num_reload_blocks": _int(metadata.get("num_reload_blocks")),
            "gpu_memory_pressure": metadata.get("gpu_memory_pressure"),
            "gpu_util": _maybe_float(event.gpu_util, metadata.get("gpu_util"), metadata.get("utilization")),
            "gpu_mem_allocated": _int(event.gpu_mem_allocated, metadata.get("gpu_mem_allocated")),
            "gpu_mem_reserved": _int(event.gpu_mem_reserved, metadata.get("gpu_mem_reserved")),
            "event_type": event.event_type,
            "task_id": event.task_id,
            "batch_size": event.batch_size,
            "queue_len": event.queue_len,
            "cpu_gpu_transfer_bytes": _int(
                metadata.get("cpu_gpu_transfer_bytes"),
                metadata.get("transfer_bytes"),
                metadata.get("reload_bytes"),
            ),
            "cpu_gpu_transfer_ms": _float(
                metadata.get("cpu_gpu_transfer_ms"),
                metadata.get("transfer_ms"),
                metadata.get("reload_ms"),
                metadata.get("transfer_latency_ms"),
            ),
        }
    if event.event_type in {"kv_cache_insert", "kv_cache_evict", "kv_cache_offload", "kv_cache_reload"}:
        active = sum(
            int(block.get("kv_bytes") or 0)
            for block in blocks.values()
            if not block.get("offload_count") and not block.get("eviction_count")
        )
        offloaded = sum(
            int(block.get("kv_bytes") or 0)
            for block in blocks.values()
            if block.get("offload_count")
        )
        return {
            "ts": event.ts,
            "total_kv_bytes": active + offloaded,
            "active_kv_bytes": active,
            "idle_kv_bytes": 0,
            "offloaded_kv_bytes": offloaded,
            "num_live_blocks": len(blocks),
            "num_evicted_blocks": sum(1 for block in blocks.values() if block.get("eviction_count")),
            "num_reload_blocks": sum(1 for block in blocks.values() if block.get("reload_count")),
            "gpu_memory_pressure": None,
            "gpu_util": _maybe_float(event.gpu_util, event.metadata.get("gpu_util")),
            "gpu_mem_allocated": _int(event.gpu_mem_allocated, event.metadata.get("gpu_mem_allocated")),
            "gpu_mem_reserved": _int(event.gpu_mem_reserved, event.metadata.get("gpu_mem_reserved")),
            "event_type": event.event_type,
            "task_id": event.task_id,
            "batch_size": event.batch_size,
            "queue_len": event.queue_len,
            "cpu_gpu_transfer_bytes": _int(event.metadata.get("cpu_gpu_transfer_bytes")),
            "cpu_gpu_transfer_ms": _float(event.metadata.get("cpu_gpu_transfer_ms")),
        }
    return None


def _ratio(numerator: float, denominator: float) -> float | None:
    return float(numerator) / float(denominator) if denominator else None


def _float(*values: Any, default: float = 0.0) -> float:
    for value in values:
        if value is None or value == "":
            continue
        try:
            return float(value)
        except (TypeError, ValueError):
            continue
    return default


def _maybe_float(*values: Any) -> float | None:
    for value in values:
        if value is None or value == "":
            continue
        try:
            return float(value)
        except (TypeError, ValueError):
            continue
    return None


def _int(*values: Any, default: int = 0) -> int:
    for value in values:
        if value is None or value == "":
            continue
        try:
            return int(float(value))
        except (TypeError, ValueError):
            continue
    return default
