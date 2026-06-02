"""Markdown report generator for agent-serving workload characterization."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from agentserve_profiler.io import percentile


def write_report(
    *,
    output_dir: str | Path,
    run_metadata: dict[str, Any],
    task_summary: list[dict[str, Any]],
    tool_summary: list[dict[str, Any]],
    kv_analysis: Any,
    insights: list[dict[str, Any]],
    figure_paths: dict[str, Path],
    missing_fields: list[str],
) -> Path:
    output_path = Path(output_dir) / "report.md"
    output_path.write_text(
        render_report(
            run_metadata=run_metadata,
            task_summary=task_summary,
            tool_summary=tool_summary,
            kv_analysis=kv_analysis,
            insights=insights,
            figure_paths=figure_paths,
            missing_fields=missing_fields,
        ),
        encoding="utf-8",
    )
    return output_path


def render_report(
    *,
    run_metadata: dict[str, Any],
    task_summary: list[dict[str, Any]],
    tool_summary: list[dict[str, Any]],
    kv_analysis: Any,
    insights: list[dict[str, Any]],
    figure_paths: dict[str, Path],
    missing_fields: list[str],
) -> str:
    overall = _overall_metrics(run_metadata, task_summary, kv_analysis)
    categories = Counter(str(row.get("category") or "unknown") for row in task_summary)
    bottlenecks = Counter(str(row.get("dominant_bottleneck") or "unknown") for row in task_summary)
    top_tools = sorted(tool_summary, key=lambda row: _float(row.get("total_blocking_time")), reverse=True)[:8]
    lines = [
        "# Agent Serving Profiling Report",
        "",
        "## 1. Run Metadata",
        f"- run_id: `{run_metadata.get('run_id') or 'unknown'}`",
        f"- model: `{run_metadata.get('model') or 'unknown'}`",
        f"- backend: `{run_metadata.get('backend') or 'unknown'}`",
        f"- dataset: `{run_metadata.get('dataset') or 'unknown'}`",
        f"- num_tasks: `{_fmt(run_metadata.get('num_tasks'))}`",
        f"- start_time: `{_fmt(run_metadata.get('start_time'))}`",
        f"- end_time: `{_fmt(run_metadata.get('end_time'))}`",
        "",
        "## 2. Overall Metrics And Timeline",
        f"- throughput: `{_fmt(overall.get('throughput'))}` tasks/s",
        f"- mean / p50 / p95 / p99 E2E latency: `{_fmt(overall.get('e2e_mean'))}` / `{_fmt(overall.get('e2e_p50'))}` / `{_fmt(overall.get('e2e_p95'))}` / `{_fmt(overall.get('e2e_p99'))}` s",
        f"- mean / p95 TTFT: `{_fmt(overall.get('ttft_mean'))}` / `{_fmt(overall.get('ttft_p95'))}` s",
        f"- mean / p95 TPOT: `{_fmt(overall.get('tpot_mean'))}` / `{_fmt(overall.get('tpot_p95'))}` s/token",
        f"- overall KV hit ratio: `{_pct(overall.get('kv_hit_ratio'))}`",
        f"- peak KV memory: `{_bytes(overall.get('peak_kv_memory'))}`",
        f"- number of evictions / offloads / reloads: `{_fmt(overall.get('evictions'))}` / `{_fmt(overall.get('offloads'))}` / `{_fmt(overall.get('reloads'))}`",
        "",
    ]
    _append_figure(lines, figure_paths, "Agent stage timeline", "timeline")
    lines.extend(
        [
            "## 3. LLM Serving Metrics",
            "### 3.1 KV-cache Runtime",
            _kv_summary(kv_analysis),
            "",
        ]
    )
    _append_figure(lines, figure_paths, "Real-time KV-cache hit rate", "llm_kv_hit_rate")
    _append_figure(lines, figure_paths, "CPU/GPU cache hit ratio and transfer overhead", "llm_cpu_gpu_cache")
    lines.extend(
        [
            "### 3.2 Prefill, Decode, Batching, And GPU",
            _prefill_decode_table(task_summary),
            "",
        ]
    )
    _append_figure(lines, figure_paths, "Prefill/decode time ratio", "llm_prefill_decode_ratio")
    _append_figure(lines, figure_paths, "Serving batch size over time", "llm_batch_size")
    _append_figure(lines, figure_paths, "GPU utilization over time", "llm_gpu_util")
    lines.extend(
        [
            "### 3.3 Admission Wait And Output Composition",
            "Admission wait is shown as a scheduling symptom and is intentionally not used as a dominant bottleneck category.",
            "",
        ]
    )
    _append_figure(lines, figure_paths, "Admission wait over time", "llm_admission_wait")
    _append_figure(lines, figure_paths, "Output token ratio", "llm_output_token_ratio")
    lines.extend(
        [
            "## 4. Harness Workload Metrics",
            "### 4.1 Task Categories And Bottlenecks",
            _counter_table(categories, "category"),
            "",
            _counter_table(bottlenecks, "bottleneck"),
            "",
            "### 4.2 Tool/LLM Time And Tool Cost",
            _tool_table(top_tools),
            "",
        ]
    )
    _append_figure(lines, figure_paths, "Tools/LLM time ratio", "harness_tools_llm_ratio")
    _append_figure(lines, figure_paths, "Top-k expensive tools", "harness_topk_expensive_tools")
    lines.extend(
        [
            "### 4.3 Returned Context, Turns, And Context Growth",
            _returned_context_table(top_tools),
            "",
            _context_summary(task_summary),
            "",
            _context_cache_table(run_metadata, task_summary),
            "",
        ]
    )
    _append_figure(lines, figure_paths, "Returned context length of tools", "harness_returned_context")
    _append_figure(lines, figure_paths, "Turns per task", "harness_turns_per_task")
    if missing_fields:
        lines.extend(
            [
                "## 5. Telemetry Completeness",
                "The current backend did not expose all profiler fields. These values were left as `None`, `unknown`, or estimated when explicitly noted in metadata.",
                "",
                ", ".join(f"`{field}`" for field in missing_fields),
                "",
            ]
        )
    lines.extend(
        [
            "## 6. Conclusions",
            "### 6.1 Key Observations",
            "",
        ]
    )
    if insights:
        for index, insight in enumerate(insights, start=1):
            lines.append(
                f"- Observation {index}: {insight.get('message')} {insight.get('evidence', '')}"
            )
    else:
        lines.append("- No rule-based insights were generated for this run.")
    lines.extend(
        [
            "",
            "### 6.2 Scheduling Implications",
            "",
            "- Admission scheduling: prioritize the category and bottleneck pairs with the largest tail latency, not only FIFO arrival order.",
            "- Resume priority: tool-returned tasks with resident KV are strong candidates for warm-continuation priority.",
            "- Batch grouping: group requests by shared system prompt, tool schema, and similar context length when it does not starve older work.",
            "- Tool-aware scheduling: long tool waits can release decode slots while triggering KV offload or compression for blocked tasks.",
            "- Prefill/decode separation: context-growing tasks should be admitted with explicit prefill budget awareness.",
            "- KV-aware batching: segment-level hit composition can guide whether schema/system prefixes deserve batch affinity.",
            "",
            "### 6.3 KV-cache Policy Implications",
            "",
            "- Eviction: prefer evicting low-reuse, volatile, or already-offloaded segments before stable system/tool-schema prefixes.",
            "- Offloading: blocked long-tool tasks are candidates for offload when idle KV bytes dominate active KV bytes.",
            "- Prefetching/reloading: if tool-return resumes show high misses, prefetch near expected tool completion can reduce TTFT.",
            "- Segment-level cache protection: protect stable prefixes when their hit-token share is high.",
            "- Agent/task-level cache quota: context-growing workloads may need dynamic quotas to avoid crowding out short warm loops.",
            "",
        ]
    )
    return "\n".join(lines).rstrip() + "\n"


def _append_figure(lines: list[str], figure_paths: dict[str, Path], title: str, key: str) -> None:
    path = figure_paths.get(key)
    if not path:
        return
    rel = Path("figures") / path.name
    if path.suffix == ".html":
        lines.append(f"- [{title}]({rel.as_posix()})")
    else:
        lines.append(f"![{title}]({rel.as_posix()})")
    lines.append("")


def _overall_metrics(
    run_metadata: dict[str, Any],
    rows: list[dict[str, Any]],
    kv_analysis: Any,
) -> dict[str, Any]:
    e2e = [_float(row.get("e2e_latency")) for row in rows if row.get("e2e_latency") is not None]
    ttft = [_float(row.get("ttft_mean")) for row in rows if row.get("ttft_mean") is not None]
    tpot = [_float(row.get("tpot_mean")) for row in rows if row.get("tpot_mean") is not None]
    hit = sum(_float(row.get("kv_hit_tokens")) for row in rows)
    miss = sum(_float(row.get("kv_miss_tokens")) for row in rows)
    if hit + miss <= 0:
        for segment in (kv_analysis.segment_composition or {}).values():
            hit += _float(segment.get("hit_tokens"))
            miss += _float(segment.get("miss_tokens"))
    elapsed = _float(run_metadata.get("elapsed_s"))
    peak_kv = max(
        [max((_float(row.get("total_kv_bytes")) for row in kv_analysis.pressure_series), default=0.0)]
        + [_float(row.get("kv_peak_bytes")) for row in rows]
    )
    return {
        "throughput": len(rows) / elapsed if elapsed else None,
        "e2e_mean": sum(e2e) / len(e2e) if e2e else None,
        "e2e_p50": percentile(e2e, 50) if e2e else None,
        "e2e_p95": percentile(e2e, 95) if e2e else None,
        "e2e_p99": percentile(e2e, 99) if e2e else None,
        "ttft_mean": sum(ttft) / len(ttft) if ttft else None,
        "ttft_p95": percentile(ttft, 95) if ttft else None,
        "tpot_mean": sum(tpot) / len(tpot) if tpot else None,
        "tpot_p95": percentile(tpot, 95) if tpot else None,
        "kv_hit_ratio": hit / (hit + miss) if hit + miss > 0 else None,
        "peak_kv_memory": peak_kv,
        "evictions": sum(_float(row.get("num_evictions")) for row in rows),
        "offloads": sum(_float(row.get("num_offloads")) for row in rows),
        "reloads": sum(_float(row.get("num_reloads")) for row in rows),
    }


def _counter_table(counter: Counter[str], label: str) -> str:
    if not counter:
        return f"| {label} | count |\n|---|---:|\n| unknown | 0 |"
    lines = [f"| {label} | count | share |", "|---|---:|---:|"]
    total = sum(counter.values()) or 1
    for key, value in counter.most_common():
        lines.append(f"| {_md(key)} | {value} | {value / total:.1%} |")
    return "\n".join(lines)


def _tool_table(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "No tool calls were recorded."
    lines = [
        "| tool | calls | mean latency | p95 latency | returned ctx mean | returned ctx total | fail rate |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {_md(row.get('tool_name'))} | {_fmt(row.get('call_count'))} | {_fmt(row.get('mean_latency'))} s | {_fmt(row.get('p95_latency'))} s | {_fmt(row.get('mean_returned_context_tokens'))} tok | {_fmt(row.get('returned_context_tokens_total'))} tok | {_pct(row.get('failure_rate'))} |"
        )
    return "\n".join(lines)


def _context_summary(rows: list[dict[str, Any]]) -> str:
    growth = [
        _float(row.get("context_growth_ratio"))
        for row in rows
        if row.get("context_growth_ratio") is not None
    ]
    if not growth:
        return "Context token growth was not available from this backend."
    return (
        f"Mean context growth ratio is `{_fmt(sum(growth) / len(growth))}`; "
        f"P95 is `{_fmt(percentile(growth, 95))}`. "
        f"`{sum(1 for value in growth if value >= 2.0)}` tasks grew by at least 2x."
    )


def _kv_summary(kv_analysis: Any) -> str:
    intervals = kv_analysis.reuse_intervals or []
    composition = kv_analysis.segment_composition or {}
    lines = []
    if intervals:
        lines.append(
            f"Reuse interval median/P95: `{_fmt(percentile(intervals, 50))}` / `{_fmt(percentile(intervals, 95))}` s."
        )
    else:
        lines.append("Reuse intervals were not available.")
    if composition:
        lines.append("")
        lines.append(
            "Backend cache telemetry is batch-level when sourced from SGLang logs; `cached_input` and `new_input` are observed cached/new prefill tokens rather than per-request KV blocks."
        )
        lines.append("")
        lines.append("| segment | hit tokens | miss tokens | hit ratio |")
        lines.append("|---|---:|---:|---:|")
        for segment, row in sorted(composition.items()):
            lines.append(
                f"| {_md(segment)} | {_fmt(row.get('hit_tokens'))} | {_fmt(row.get('miss_tokens'))} | {_pct(row.get('hit_ratio'))} |"
            )
    return "\n".join(lines)


def _context_cache_table(run_metadata: dict[str, Any], task_rows: list[dict[str, Any]]) -> str:
    spans = run_metadata.get("timeline_spans") if isinstance(run_metadata.get("timeline_spans"), list) else []
    # Keep the Markdown report compact and paper-like: summarize high-level
    # context growth pressure while the Harness figures show returned context
    # and turn-count distributions.
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in task_rows:
        groups.setdefault(str(row.get("domain") or row.get("category") or "unknown"), []).append(row)
    if not groups:
        return "Context/cache decomposition was not available."
    lines = [
        "| group | tasks | mean final ctx | p95 growth | tool turns |",
        "|---|---:|---:|---:|---:|",
    ]
    tool_turns_by_group = Counter()
    task_group = {str(row.get("task_id")): str(row.get("domain") or row.get("category") or "unknown") for row in task_rows}
    for span in spans:
        if span.get("stage") == "tool_wait":
            tool_turns_by_group[task_group.get(str(span.get("task_id")), "unknown")] += 1
    for group, rows in sorted(groups.items()):
        finals = [_float(row.get("context_tokens_final")) for row in rows if row.get("context_tokens_final") is not None]
        growth = [_float(row.get("context_growth_ratio")) for row in rows if row.get("context_growth_ratio") is not None]
        lines.append(
            f"| {_md(group)} | {len(rows)} | {_fmt(sum(finals) / len(finals) if finals else None)} | {_fmt(percentile(growth, 95) if growth else None)} | {_fmt(tool_turns_by_group.get(group, 0))} |"
        )
    return "\n".join(lines)


def _prefill_decode_table(rows: list[dict[str, Any]]) -> str:
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(str(row.get("domain") or row.get("category") or "unknown"), []).append(row)
    if not groups:
        return "Prefill/decode timing was not available."
    lines = [
        "Prefill/decode splits are marked as estimated when backend traces expose only total generation latency.",
        "",
        "| group | prefill share | decode share | mean TTFT | mean TPOT |",
        "|---|---:|---:|---:|---:|",
    ]
    for group, group_rows in sorted(groups.items()):
        prefill = sum(_float(row.get("total_prefill_time")) for row in group_rows)
        decode = sum(_float(row.get("total_decode_time")) for row in group_rows)
        denom = prefill + decode
        ttft = [_float(row.get("ttft_mean")) for row in group_rows if row.get("ttft_mean") is not None]
        tpot = [_float(row.get("tpot_mean")) for row in group_rows if row.get("tpot_mean") is not None]
        lines.append(
            f"| {_md(group)} | {_pct(prefill / denom if denom else None)} | {_pct(decode / denom if denom else None)} | {_fmt(sum(ttft) / len(ttft) if ttft else None)} s | {_fmt(sum(tpot) / len(tpot) if tpot else None)} s/token |"
        )
    return "\n".join(lines)


def _returned_context_table(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "Returned tool context was not available."
    top = sorted(
        rows,
        key=lambda row: (_float(row.get("returned_context_tokens_total")), _float(row.get("total_blocking_time"))),
        reverse=True,
    )[:8]
    lines = [
        "| tool | calls | mean returned ctx | p95 returned ctx | total returned ctx | total blocking |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in top:
        lines.append(
            f"| {_md(row.get('tool_name'))} | {_fmt(row.get('call_count'))} | {_fmt(row.get('mean_returned_context_tokens'))} tok | {_fmt(row.get('p95_returned_context_tokens'))} tok | {_fmt(row.get('returned_context_tokens_total'))} tok | {_fmt(row.get('total_blocking_time'))} s |"
        )
    return "\n".join(lines)


def _md(value: Any) -> str:
    return str(value or "unknown").replace("|", "\\|").replace("\n", " ")


def _float(value: Any) -> float:
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _fmt(value: Any) -> str:
    if value is None:
        return "N/A"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if abs(number) >= 1000:
        return f"{number:,.0f}"
    if number == 0:
        return "0"
    return f"{number:.4g}"


def _pct(value: Any) -> str:
    if value is None:
        return "N/A"
    try:
        return f"{float(value):.1%}"
    except (TypeError, ValueError):
        return "N/A"


def _bytes(value: Any) -> str:
    amount = _float(value)
    units = ["B", "KiB", "MiB", "GiB", "TiB"]
    for unit in units:
        if abs(amount) < 1024 or unit == units[-1]:
            return f"{amount:.3g} {unit}"
        amount /= 1024
    return "0 B"
