"""Rule-based insight generation for scheduling and KV-cache research."""

from __future__ import annotations

from collections import Counter
from typing import Any

from agentserve_profiler.io import percentile


def generate_insights(
    *,
    task_summary: list[dict[str, Any]],
    kv_summary: list[dict[str, Any]],
    tool_summary: list[dict[str, Any]],
    kv_analysis: Any,
    run_metadata: dict[str, Any],
) -> list[dict[str, Any]]:
    insights: list[dict[str, Any]] = []
    total_tasks = len(task_summary)
    if not total_tasks:
        return [
            {
                "id": "no_tasks",
                "severity": "warning",
                "message": "No completed tasks were available for workload characterization.",
                "implication": "Check event hooks for task_arrive/task_finish coverage.",
            }
        ]

    total_e2e = sum(_float(row.get("e2e_latency")) for row in task_summary)
    total_tool = sum(_float(row.get("total_tool_time")) for row in task_summary)
    idle_peak = max((_float(row.get("idle_kv_bytes")) for row in kv_analysis.pressure_series), default=0.0)
    active_peak = max((_float(row.get("active_kv_bytes")) for row in kv_analysis.pressure_series), default=0.0)
    long_tool_tasks = [
        row
        for row in task_summary
        if _float(row.get("e2e_latency"))
        and _float(row.get("total_tool_time")) / _float(row.get("e2e_latency")) > 0.4
    ]
    if ((total_e2e and total_tool / total_e2e > 0.4) or long_tool_tasks) and idle_peak > 0:
        insights.append(
            _insight(
                "tool_wait_idle_kv",
                "high",
                "Tool execution dominates wall-clock time while KV remains resident and idle.",
                f"{len(long_tool_tasks)} tasks spend over 40% of E2E time in tool wait; peak idle KV is {_bytes(idle_peak)}.",
                "Consider offloading or compressing blocked-task KV during long tool waits, then predictive reload near tool completion.",
            )
        )

    intervals = list(kv_analysis.reuse_intervals or [])
    p50 = percentile(intervals, 50) if intervals else None
    p95 = percentile(intervals, 95) if intervals else None
    if p50 and p95 and p95 > 4 * p50:
        insights.append(
            _insight(
                "heavy_tail_reuse_interval",
                "medium",
                "KV reuse intervals are heavy-tailed.",
                f"P95 reuse interval is {p95:.3g}s versus median {p50:.3g}s.",
                "Naive LRU may be unstable; eviction should consider segment type, predicted return time, and task lifecycle.",
            )
        )

    composition = kv_analysis.segment_composition or {}
    total_hit = sum(_float(item.get("hit_tokens")) for item in composition.values())
    total_miss = sum(_float(item.get("miss_tokens")) for item in composition.values())
    if total_hit + total_miss > 0:
        overall_hit_ratio = total_hit / (total_hit + total_miss)
        if overall_hit_ratio > 0.8:
            insights.append(
                _insight(
                    "high_backend_cache_hit_ratio",
                    "info",
                    "Backend batch telemetry shows high KV/cache reuse.",
                    f"Observed SGLang batch hit ratio is {overall_hit_ratio:.1%}.",
                    "A scheduler can exploit warm-prefix affinity, but should still watch tail misses during context growth and resume phases.",
                )
            )
    tool_schema_hit = _float((composition.get("tool_schema") or {}).get("hit_tokens"))
    system_hit = _float((composition.get("system_prompt") or {}).get("hit_tokens"))
    cached_input_hit = _float((composition.get("cached_input") or {}).get("hit_tokens"))
    stable_hit = tool_schema_hit + system_hit
    if total_hit and cached_input_hit / total_hit > 0.5:
        insights.append(
            _insight(
                "cached_input_reuse_dominates",
                "medium",
                "Cached conversation/context input dominates backend KV hits.",
                f"Cached input accounts for {cached_input_hit / total_hit:.1%} of hit tokens.",
                "Retain warm continuations and group resumed requests by shared prefix before admitting cold, long-prefill work.",
            )
        )
    elif total_hit and tool_schema_hit / total_hit > 0.5:
        insights.append(
            _insight(
                "tool_schema_reuse_dominates",
                "medium",
                "Tool schema contributes most cache hits.",
                f"Tool schema accounts for {tool_schema_hit / total_hit:.1%} of hit tokens.",
                "Protect tool-schema prefixes or batch requests with compatible tool sets before protecting volatile history.",
            )
        )
    elif total_hit and system_hit / total_hit > 0.4:
        insights.append(
            _insight(
                "system_prompt_reuse_dominates",
                "medium",
                "System prompt reuse is a major cache-hit source.",
                f"System prompt accounts for {system_hit / total_hit:.1%} of hit tokens.",
                "Segment-level protection for stable prefixes can preserve most reuse under cache pressure.",
            )
        )
    elif total_hit and stable_hit / total_hit > 0.5:
        insights.append(
            _insight(
                "stable_prefix_reuse_dominates",
                "medium",
                "Stable system/tool prefixes dominate KV reuse.",
                f"System prompt plus tool schema account for {stable_hit / total_hit:.1%} of hit tokens.",
                "Protect stable prefixes and batch compatible agents by tool/schema set to preserve reusable KV.",
            )
        )

    resume_waits = [
        _float(span.get("duration"))
        for span in run_metadata.get("timeline_spans", [])
        if span.get("stage") == "queued" and (span.get("metadata") or {}).get("source") == "resume"
    ]
    if resume_waits and percentile(resume_waits, 95) and percentile(resume_waits, 95) > 0.5:
        insights.append(
            _insight(
                "tool_return_waits",
                "medium",
                "Tool-returned tasks wait before continuation.",
                f"Resume queue P95 is {percentile(resume_waits, 95):.3g}s.",
                "A scheduler can prioritize warm continuations to exploit KV residency before it ages out.",
            )
        )

    growing = [
        row
        for row in task_summary
        if _float(row.get("context_growth_ratio"), default=1.0) >= 2.0
    ]
    if growing:
        avg_prefill_growing = _avg(_float(row.get("total_prefill_time")) for row in growing)
        others = [row for row in task_summary if row not in growing]
        avg_prefill_other = _avg(_float(row.get("total_prefill_time")) for row in others) if others else 0.0
        multiplier = avg_prefill_growing / avg_prefill_other if avg_prefill_other else None
        insights.append(
            _insight(
                "context_growth_pressure",
                "medium",
                "Context-growing tasks create increasing prefill and KV pressure.",
                f"{len(growing)} tasks grow context by at least 2x"
                + (f"; their prefill is {multiplier:.2g}x other tasks." if multiplier else "."),
                "Consider context-aware admission, summarization/compression, or lower KV quotas for fast-growing histories.",
            )
        )

    returned_context_tools = [
        row
        for row in tool_summary
        if _float(row.get("returned_context_tokens_total")) > 0
    ]
    if returned_context_tools:
        top_tool = max(returned_context_tools, key=lambda row: _float(row.get("returned_context_tokens_total")))
        total_returned = sum(_float(row.get("returned_context_tokens_total")) for row in returned_context_tools)
        if total_returned > 0:
            insights.append(
                _insight(
                    "tool_returned_context_pressure",
                    "medium",
                    "Tool calls inject substantial returned context into later LLM turns.",
                    f"{top_tool.get('tool_name') or 'unknown'} contributes {_float(top_tool.get('returned_context_tokens_total')) / total_returned:.1%} of returned tool context.",
                    "Tool-aware scheduling should treat high-return-context tools as context-growth accelerators and prefill-pressure predictors.",
                )
            )

    miss_after_tool = [
        row
        for row in task_summary
        if _float(row.get("num_tool_calls")) > 0 and _float(row.get("kv_miss_tokens")) > _float(row.get("kv_hit_tokens"))
    ]
    if miss_after_tool:
        insights.append(
            _insight(
                "misses_after_tool_tasks",
                "medium",
                "Cache misses concentrate in tasks that use tools.",
                f"{len(miss_after_tool)} tool-using tasks have more miss tokens than hit tokens.",
                "Predictive reload before tool completion and segment-aware retention may help resume stages.",
            )
        )

    categories = Counter(str(row.get("category") or "unknown") for row in task_summary)
    top_category, top_count = categories.most_common(1)[0]
    insights.append(
        _insight(
            "dominant_workload_category",
            "info",
            f"The dominant workload category is {top_category}.",
            f"{top_count}/{total_tasks} tasks fall into this category.",
            "Use category-specific scheduling policies instead of one global priority rule.",
        )
    )

    if active_peak and idle_peak and idle_peak / max(active_peak + idle_peak, 1.0) > 0.3:
        insights.append(
            _insight(
                "high_idle_residency_fraction",
                "medium",
                "A large fraction of KV memory is idle at pressure peaks.",
                f"Peak idle KV is {_bytes(idle_peak)} and active KV is {_bytes(active_peak)}.",
                "Cache pressure policy should distinguish active decode KV from blocked-task resident KV.",
            )
        )

    evicted_ratio = kv_analysis.evicted_before_reuse_ratio
    if evicted_ratio and evicted_ratio > 0.2:
        insights.append(
            _insight(
                "evicted_before_reuse",
                "medium",
                "Some KV blocks are evicted before reuse.",
                f"Estimated evicted-before-reuse ratio is {evicted_ratio:.1%}.",
                "Eviction should incorporate reuse probability, prefix segment value, and tool-return ETA.",
            )
        )

    return insights[:10]


def _insight(
    insight_id: str,
    severity: str,
    message: str,
    evidence: str,
    implication: str,
) -> dict[str, Any]:
    return {
        "id": insight_id,
        "severity": severity,
        "message": message,
        "evidence": evidence,
        "implication": implication,
    }


def _float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value if value is not None else default)
    except (TypeError, ValueError):
        return default


def _avg(values: Any) -> float:
    clean = [float(value) for value in values if value is not None]
    return sum(clean) / len(clean) if clean else 0.0


def _bytes(value: float) -> str:
    units = ["B", "KiB", "MiB", "GiB", "TiB"]
    amount = float(value)
    for unit in units:
        if abs(amount) < 1024 or unit == units[-1]:
            return f"{amount:.3g} {unit}"
        amount /= 1024
    return f"{amount:.3g} B"
