"""Visualization generation for workload characterization artifacts."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from agentserve_profiler.io import percentile


FIGURE_FILENAMES = {
    "timeline": "00_agent_stage_timeline.html",
    "llm_kv_hit_rate": "01_llm_realtime_kv_cache_hit_rate.png",
    "llm_cpu_gpu_cache": "02_llm_cpu_gpu_cache_hit_rate_and_transfer.png",
    "llm_prefill_decode_ratio": "03_llm_prefill_decode_time_ratio.png",
    "llm_batch_size": "04_llm_batch_size_timeline.png",
    "llm_gpu_util": "05_llm_gpu_utilization_timeline.png",
    "llm_admission_wait": "06_llm_admission_wait_timeline.png",
    "llm_output_token_ratio": "07_llm_output_token_ratio.png",
    "harness_tools_llm_ratio": "08_harness_tools_llm_time_ratio.png",
    "harness_returned_context": "09_harness_returned_context_length_distribution.png",
    "harness_turns_per_task": "10_harness_turns_per_task.png",
    "harness_topk_expensive_tools": "11_harness_topk_expensive_tools.png",
}

LEGACY_FIGURE_FILENAMES = {
    "01_e2e_latency_breakdown.png",
    "02_agent_stage_timeline.html",
    "03_kv_cache_hit_rate_over_time.png",
    "04_kv_reuse_interval_cdf.png",
    "05_kv_memory_pressure_timeline.png",
    "06_tool_blocking_distribution.png",
    "07_context_growth_curve.png",
    "08_request_category_heatmap.png",
    "09_context_cache_breakdown.png",
    "10_prefill_decode_time_breakdown.png",
    "11_tool_call_mix.png",
    "12_returned_context_by_tool.png",
    "05_llm_admission_wait_timeline.png",
    "06_llm_output_token_ratio.png",
    "07_harness_tools_llm_time_ratio.png",
    "08_harness_returned_context_length_distribution.png",
    "09_harness_turns_per_task.png",
    "10_harness_topk_expensive_tools.png",
}


def generate_visualizations(
    *,
    output_dir: str | Path,
    task_summary: list[dict[str, Any]],
    tool_summary: list[dict[str, Any]],
    request_summary: list[dict[str, Any]],
    timeline_spans: list[dict[str, Any]],
    kv_analysis: Any,
) -> dict[str, Path]:
    figures_dir = Path(output_dir) / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        key: figures_dir / filename
        for key, filename in FIGURE_FILENAMES.items()
    }
    _remove_legacy_figures(figures_dir, set(paths.values()))
    _write_timeline_html(paths["timeline"], timeline_spans)
    _safe_plot(_plot_realtime_kv_hit_rate, paths["llm_kv_hit_rate"], kv_analysis.hit_rate_series)
    _safe_plot(_plot_cpu_gpu_cache_hit_rate, paths["llm_cpu_gpu_cache"], kv_analysis.hit_rate_series)
    _safe_plot(_plot_prefill_decode_ratio, paths["llm_prefill_decode_ratio"], task_summary)
    _safe_plot(_plot_batch_size_timeline, paths["llm_batch_size"], kv_analysis.pressure_series)
    _safe_plot(_plot_gpu_utilization_timeline, paths["llm_gpu_util"], kv_analysis.pressure_series)
    _safe_plot(_plot_admission_wait_timeline, paths["llm_admission_wait"], task_summary)
    _safe_plot(_plot_output_token_ratio, paths["llm_output_token_ratio"], request_summary)
    _safe_plot(_plot_tools_llm_time_ratio, paths["harness_tools_llm_ratio"], task_summary)
    _safe_plot(_plot_returned_context_distribution, paths["harness_returned_context"], timeline_spans)
    _safe_plot(_plot_turns_per_task, paths["harness_turns_per_task"], task_summary)
    _safe_plot(_plot_topk_expensive_tools, paths["harness_topk_expensive_tools"], tool_summary)
    return paths


def _remove_legacy_figures(figures_dir: Path, active_paths: set[Path]) -> None:
    active_names = {path.name for path in active_paths}
    for filename in LEGACY_FIGURE_FILENAMES:
        if filename in active_names:
            continue
        path = figures_dir / filename
        if path.exists():
            path.unlink()


def _safe_plot(func: Any, path: Path, *args: Any) -> None:
    try:
        func(path, *args)
    except ModuleNotFoundError as exc:
        if exc.name != "matplotlib":
            raise
        _placeholder_png(path)


def _mpl():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _placeholder_png(path: Path) -> None:
    """Write a tiny valid PNG when optional plotting deps are unavailable."""

    import binascii
    import struct
    import zlib

    width, height = 640, 240
    rows = []
    for y in range(height):
        row = bytearray()
        for x in range(width):
            if 40 < x < width - 40 and 90 < y < 150:
                row.extend((210, 220, 232))
            else:
                row.extend((248, 250, 252))
        rows.append(b"\x00" + bytes(row))
    raw = b"".join(rows)

    def chunk(kind: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + kind
            + data
            + struct.pack(">I", binascii.crc32(kind + data) & 0xFFFFFFFF)
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, level=6))
        + chunk(b"IEND", b"")
    )


def _plot_realtime_kv_hit_rate(path: Path, series: list[dict[str, Any]]) -> None:
    plt = _mpl()
    if not series:
        _empty_plot(path, "No KV hit/miss telemetry")
        return
    binned = _bin_hit_miss_series(series)
    if not binned:
        _empty_plot(path, "No token-level KV hit/miss telemetry")
        return
    xs = [row["x"] for row in binned]
    hit_ratio = [row["hit_ratio"] for row in binned]
    cumulative_x = [_float(row.get("ts")) - _float(series[0].get("ts")) for row in series if row.get("overall_hit_ratio") is not None]
    cumulative_y = [_float(row.get("overall_hit_ratio")) for row in series if row.get("overall_hit_ratio") is not None]
    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.plot(xs, hit_ratio, color="#2563eb", linewidth=1.6, label="stage/window hit rate")
    if cumulative_x:
        ax.plot(cumulative_x, cumulative_y, color="#64748b", linewidth=1.2, alpha=0.65, label="cumulative hit rate")
    ax.fill_between(xs, hit_ratio, alpha=0.12, color="#2563eb")
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("seconds from run start")
    ax.set_ylabel("KV-cache hit rate")
    ax.set_title("LLM: real-time KV-cache hit rate")
    ax.grid(alpha=0.22)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def _plot_cpu_gpu_cache_hit_rate(path: Path, series: list[dict[str, Any]]) -> None:
    plt = _mpl()
    backend_series = [row for row in series if row.get("tier_source") == "backend_runtime"]
    binned = _bin_tier_hit_series(backend_series or series)
    if not binned:
        _empty_plot(path, "No GPU/CPU tier-level cache-hit telemetry")
        return
    xs = [row["x"] for row in binned]
    gpu = [row["gpu_ratio"] for row in binned]
    cpu = [row["cpu_ratio"] for row in binned]
    storage = [row["storage_ratio"] for row in binned]
    transfer_ms = [row["transfer_ms"] for row in binned]
    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.stackplot(xs, gpu, cpu, storage, labels=["GPU hit", "CPU/host hit", "storage hit"], colors=["#22c55e", "#f59e0b", "#ef4444"], alpha=0.78)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("seconds from run start")
    ax.set_ylabel("hit-tier ratio")
    ax.set_title("LLM: GPU/CPU cache hit ratio and transfer overhead")
    ax.grid(alpha=0.2)
    transfer_ax = ax.twinx()
    if any(value > 0 for value in transfer_ms):
        transfer_ax.plot(xs, transfer_ms, color="#334155", linewidth=1.4, label="CPU-GPU transfer ms")
        transfer_ax.set_ylabel("transfer overhead (ms/window)")
    else:
        transfer_ax.set_yticks([])
        transfer_ax.set_ylabel("transfer overhead unavailable")
    lines, labels = ax.get_legend_handles_labels()
    lines_b, labels_b = transfer_ax.get_legend_handles_labels()
    ax.legend(lines + lines_b, labels + labels_b, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def _plot_batch_size_timeline(path: Path, series: list[dict[str, Any]]) -> None:
    plt = _mpl()
    rows = [row for row in series if row.get("batch_size") is not None or row.get("queue_len") is not None]
    if not rows:
        _empty_plot(path, "No serving batch-size samples")
        return
    start = _float(rows[0].get("ts"))
    xs = [_float(row.get("ts")) - start for row in rows]
    batch = [_float(row.get("batch_size")) for row in rows]
    queue = [_float(row.get("queue_len")) for row in rows]
    fig, ax = plt.subplots(figsize=(11, 4.9))
    if any(value > 0 for value in batch):
        ax.step(xs, batch, where="post", color="#2563eb", linewidth=1.3, label="batch size")
    if any(value > 0 for value in queue):
        ax.step(xs, queue, where="post", color="#f97316", linewidth=1.1, alpha=0.85, label="queue len")
    ax.set_xlabel("seconds from run start")
    ax.set_ylabel("requests")
    ax.set_title("LLM: serving batch size over time")
    ax.grid(alpha=0.22)
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def _plot_gpu_utilization_timeline(path: Path, series: list[dict[str, Any]]) -> None:
    plt = _mpl()
    rows = sorted(
        [row for row in series if row.get("gpu_util") is not None],
        key=lambda row: _float(row.get("ts")),
    )
    source_label = "GPU util"
    ylabel = "GPU utilization (%)"
    title = "LLM: GPU utilization over time"
    if not rows:
        rows = sorted(
            [
                row
                for row in series
                if row.get("gpu_memory_pressure") is not None
                or row.get("batch_size") is not None
                or row.get("queue_len") is not None
            ],
            key=lambda row: _float(row.get("ts")),
        )
        source_label = "token usage proxy"
        ylabel = "activity proxy (%)"
        title = "LLM: GPU activity proxy over time"
    if not rows:
        _empty_plot(path, "GPU activity telemetry unavailable")
        return
    start = _float(rows[0].get("ts"))
    xs = [_float(row.get("ts")) - start for row in rows]
    if rows and rows[0].get("gpu_util") is not None:
        util = [_gpu_util_percent(row.get("gpu_util")) for row in rows]
        proxy_values = [
            _gpu_util_percent(row.get("gpu_memory_pressure"))
            for row in rows
            if row.get("gpu_memory_pressure") is not None
        ]
        if util and max(util) <= 0.0 and proxy_values and max(proxy_values) > 0.0:
            util = [
                _gpu_util_percent(row.get("gpu_memory_pressure"))
                if row.get("gpu_memory_pressure") is not None
                else 0.0
                for row in rows
            ]
            source_label = "token usage proxy"
            ylabel = "activity proxy (%)"
            title = "LLM: GPU activity proxy over time"
    else:
        util = [
            _gpu_util_percent(row.get("gpu_memory_pressure"))
            if row.get("gpu_memory_pressure") is not None
            else max(0.0, min(100.0, 100.0 * (_float(row.get("batch_size")) + _float(row.get("queue_len"))) / 16.0))
            for row in rows
        ]
    rolling = _rolling_percentile(util, window=20, pct=50)
    fig, ax = plt.subplots(figsize=(11, 4.9))
    ax.plot(xs, util, color="#16a34a", linewidth=1.1, alpha=0.72, label=source_label)
    if len(xs) >= 5:
        ax.plot(xs, rolling, color="#14532d", linewidth=1.6, label="rolling median")
    ax.fill_between(xs, util, alpha=0.14, color="#22c55e")
    upper = max(100.0, max(util) * 1.08 if util else 100.0)
    ax.set_ylim(0, upper)
    ax.set_xlabel("seconds from run start")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.22)
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def _plot_admission_wait_timeline(path: Path, rows: list[dict[str, Any]]) -> None:
    plt = _mpl()
    waits = [
        {
            "arrival": _float(row.get("arrival_time")),
            "wait": _float(row.get("queue_wait_time")),
            "task_id": str(row.get("task_id") or ""),
        }
        for row in rows
        if row.get("arrival_time") is not None
    ]
    waits = sorted(waits, key=lambda row: row["arrival"])
    if not waits:
        _empty_plot(path, "No admission-wait samples")
        return
    start = waits[0]["arrival"]
    xs = [row["arrival"] - start for row in waits]
    ys = [row["wait"] for row in waits]
    rolling = _rolling_percentile(ys, window=20, pct=95)
    fig, ax = plt.subplots(figsize=(11, 4.9))
    ax.scatter(xs, ys, s=18, color="#2563eb", alpha=0.62, label="task wait")
    if len(xs) >= 5:
        ax.plot(xs, rolling, color="#dc2626", linewidth=1.5, label="rolling P95")
    ax.set_xlabel("seconds from run start")
    ax.set_ylabel("admission wait (s)")
    ax.set_title("LLM: admission wait over time")
    ax.grid(alpha=0.22)
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def _plot_output_token_ratio(path: Path, rows: list[dict[str, Any]]) -> None:
    plt = _mpl()
    grouped: dict[str, Counter[str]] = defaultdict(Counter)
    for row in rows:
        tokens = _float(row.get("output_tokens"))
        if tokens <= 0:
            continue
        group = str(row.get("domain") or "all")
        kind = str(row.get("output_kind") or "message")
        kind = "tool_call" if kind == "tool_call" else "message"
        grouped[group][kind] += tokens
    if not grouped:
        _empty_plot(path, "No output-token kind data")
        return
    labels = sorted(grouped)
    message = []
    tool_call = []
    for label in labels:
        total = grouped[label]["message"] + grouped[label]["tool_call"]
        message.append(grouped[label]["message"] / total if total else 0.0)
        tool_call.append(grouped[label]["tool_call"] / total if total else 0.0)
    x = list(range(len(labels)))
    fig, ax = plt.subplots(figsize=(max(7.5, 1.15 * len(labels) + 2.6), 4.8))
    ax.bar(x, message, color="#60a5fa", label="message")
    ax.bar(x, tool_call, bottom=message, color="#f97316", label="tool call")
    for idx, value in enumerate(tool_call):
        ax.text(idx, message[idx] + value / 2, f"{value:.1%}", ha="center", va="center", fontsize=8)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("output token share")
    ax.set_title("LLM: output token ratio")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=18, ha="right")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def _plot_tools_llm_time_ratio(path: Path, rows: list[dict[str, Any]]) -> None:
    plt = _mpl()
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[_row_group(row)].append(row)
    if not grouped:
        _empty_plot(path, "No task timing data")
        return
    labels = sorted(grouped)
    llm_share = []
    tool_share = []
    other_share = []
    for label in labels:
        llm = sum(_float(row.get("total_llm_time")) for row in grouped[label])
        tool = sum(_float(row.get("total_tool_time")) for row in grouped[label])
        e2e = sum(_float(row.get("e2e_latency")) for row in grouped[label])
        other = max(0.0, e2e - llm - tool)
        denom = llm + tool + other
        llm_share.append(llm / denom if denom else 0.0)
        tool_share.append(tool / denom if denom else 0.0)
        other_share.append(other / denom if denom else 0.0)
    x = list(range(len(labels)))
    fig, ax = plt.subplots(figsize=(max(7.5, 1.15 * len(labels) + 2.6), 4.8))
    ax.bar(x, llm_share, color="#2563eb", label="LLM")
    ax.bar(x, tool_share, bottom=llm_share, color="#f97316", label="tools/external")
    bottom = [a + b for a, b in zip(llm_share, tool_share)]
    ax.bar(x, other_share, bottom=bottom, color="#94a3b8", label="other")
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("E2E time share")
    ax.set_title("Harness: tools/LLM time ratio")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=18, ha="right")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def _plot_returned_context_distribution(path: Path, spans: list[dict[str, Any]]) -> None:
    plt = _mpl()
    grouped: dict[str, list[float]] = defaultdict(list)
    for span in spans:
        if span.get("stage") != "tool_wait":
            continue
        tokens = _float((span.get("metadata") or {}).get("returned_context_tokens"))
        if tokens > 0:
            grouped[str(span.get("tool_name") or "unknown")].append(tokens)
    if not grouped:
        _empty_plot(path, "No tool returned-context lengths")
        return
    top = sorted(grouped, key=lambda name: sum(grouped[name]), reverse=True)[:10]
    fig, ax = plt.subplots(figsize=(10.8, max(4.8, 0.5 * len(top) + 1.8)))
    positions = list(range(1, len(top) + 1))
    data = [grouped[name] for name in top]
    ax.boxplot(data, vert=False, positions=positions, widths=0.62, showfliers=False, patch_artist=True, boxprops={"facecolor": "#bfdbfe", "edgecolor": "#2563eb"}, medianprops={"color": "#1e3a8a"})
    for pos, values in zip(positions, data):
        p95 = percentile(values, 95) or 0.0
        p99 = percentile(values, 99) or 0.0
        ax.scatter([p95], [pos], color="#f97316", s=28, label="P95" if pos == positions[0] else "")
        ax.scatter([p99], [pos], color="#dc2626", s=28, label="P99" if pos == positions[0] else "")
    ax.set_yticks(positions)
    ax.set_yticklabels([name[-44:] for name in top])
    ax.invert_yaxis()
    ax.set_xlabel("returned context length (tokens)")
    ax.set_title("Harness: returned context length of tools")
    ax.grid(axis="x", alpha=0.22)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def _plot_turns_per_task(path: Path, rows: list[dict[str, Any]]) -> None:
    plt = _mpl()
    values = [_float(row.get("num_turns")) for row in rows if row.get("num_turns") is not None]
    if not values:
        _empty_plot(path, "No turn-count data")
        return
    bins = range(0, int(max(values)) + 3)
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    ax.hist(values, bins=bins, color="#60a5fa", edgecolor="#1e3a8a", alpha=0.86)
    ax.axvline(percentile(values, 50) or 0.0, color="#f97316", linewidth=1.5, label="P50")
    ax.axvline(percentile(values, 95) or 0.0, color="#dc2626", linewidth=1.5, label="P95")
    ax.set_xlabel("turns per task")
    ax.set_ylabel("task count")
    ax.set_title("Harness: turns per task")
    ax.grid(axis="y", alpha=0.22)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def _plot_topk_expensive_tools(path: Path, rows: list[dict[str, Any]], top_k: int = 3) -> None:
    plt = _mpl()
    if not rows:
        _empty_plot(path, "No tool summary")
        return
    by_time = sorted(rows, key=lambda row: _float(row.get("total_blocking_time")), reverse=True)[:top_k]
    by_context = sorted(rows, key=lambda row: _float(row.get("returned_context_tokens_total")), reverse=True)[:top_k]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    _horizontal_bar(
        axes[0],
        [str(row.get("tool_name") or "unknown") for row in by_time],
        [_float(row.get("total_blocking_time")) for row in by_time],
        "total call time (s)",
        "#2563eb",
    )
    _horizontal_bar(
        axes[1],
        [str(row.get("tool_name") or "unknown") for row in by_context],
        [_float(row.get("returned_context_tokens_total")) / 1000.0 for row in by_context],
        "returned context (K tokens)",
        "#f97316",
    )
    axes[0].set_title(f"Top-{top_k} by tool time")
    axes[1].set_title(f"Top-{top_k} by returned context")
    fig.suptitle("Harness: Top-k expensive tools", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def _plot_latency_breakdown(path: Path, rows: list[dict[str, Any]]) -> None:
    plt = _mpl()
    if not rows:
        _empty_plot(path, "No task summaries")
        return
    categories = sorted({str(row.get("category") or "unknown") for row in rows})
    components = [
        ("queue_wait_time", "queue_wait"),
        ("total_prefill_time", "prefill"),
        ("total_decode_time", "decode"),
        ("total_tool_time", "tool_wait"),
        ("total_kv_reload_time", "kv_reload"),
    ]
    fig, ax = plt.subplots(figsize=(11, 5.8))
    bottom = [0.0 for _ in categories]
    colors = ["#4c78a8", "#72b7b2", "#54a24b", "#f58518", "#b279a2"]
    for (field, label), color in zip(components, colors):
        values = [_avg(_float(row.get(field)) for row in rows if row.get("category") == cat) for cat in categories]
        ax.bar(categories, values, bottom=bottom, label=label, color=color)
        bottom = [b + v for b, v in zip(bottom, values)]
    p95 = [
        percentile([_float(row.get("e2e_latency")) for row in rows if row.get("category") == cat], 95)
        or 0.0
        for cat in categories
    ]
    ax.plot(categories, p95, marker="o", color="#222222", linewidth=1.6, label="P95 e2e")
    ax.set_ylabel("seconds")
    ax.set_title("E2E latency breakdown by workload category")
    ax.tick_params(axis="x", rotation=24)
    ax.legend(loc="upper left", ncols=3, fontsize=8)
    ax.grid(axis="y", alpha=0.22)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _write_timeline_html(path: Path, spans: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    start = min((_float(span.get("start_time")) for span in spans), default=0.0)
    end = max((_float(span.get("end_time")) for span in spans), default=start + 1.0)
    payload = {
        "start": start,
        "end": end,
        "spans": spans,
    }
    path.write_text(_timeline_template(payload), encoding="utf-8")


def _plot_kv_hit_rate(path: Path, series: list[dict[str, Any]]) -> None:
    plt = _mpl()
    if not series:
        _empty_plot(path, "No KV hit/miss events")
        return
    start = _float(series[0].get("ts"))
    keys = [
        "overall_hit_ratio",
        "system_prompt_hit_ratio",
        "tool_schema_hit_ratio",
        "conversation_history_hit_ratio",
        "retrieved_context_hit_ratio",
    ]
    fig, ax = plt.subplots(figsize=(11, 5.2))
    for key in keys:
        xs = [_float(row.get("ts")) - start for row in series if row.get(key) is not None]
        ys = [_float(row.get(key)) for row in series if row.get(key) is not None]
        if xs:
            ax.plot(xs, ys, marker=".", linewidth=1.5, label=key.replace("_hit_ratio", ""))
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("seconds from run start")
    ax.set_ylabel("hit ratio")
    ax.set_title("KV cache hit rate over time")
    ax.grid(alpha=0.24)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _plot_reuse_cdf(path: Path, intervals: list[float]) -> None:
    plt = _mpl()
    if not intervals:
        _empty_plot(path, "No cache reuse intervals")
        return
    values = sorted(float(value) for value in intervals if value is not None)
    y = [(index + 1) / len(values) for index in range(len(values))]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(values, y, color="#4c78a8", linewidth=2)
    positive = [value for value in values if value > 0]
    if positive and max(values) / max(min(positive), 1e-6) > 100:
        ax.set_xscale("log")
    ax.set_xlabel("reuse interval (seconds)")
    ax.set_ylabel("CDF")
    ax.set_title("KV reuse interval CDF")
    ax.grid(alpha=0.24, which="both")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _plot_memory_pressure(path: Path, series: list[dict[str, Any]]) -> None:
    plt = _mpl()
    if not series:
        _empty_plot(path, "No KV memory pressure samples")
        return
    start = _float(series[0].get("ts"))
    xs = [_float(row.get("ts")) - start for row in series]
    active = [_float(row.get("active_kv_bytes")) / (1024**2) for row in series]
    idle = [_float(row.get("idle_kv_bytes")) / (1024**2) for row in series]
    offloaded = [_float(row.get("offloaded_kv_bytes")) / (1024**2) for row in series]
    fig, ax = plt.subplots(figsize=(11, 5.3))
    ax.stackplot(xs, active, idle, offloaded, labels=["active", "idle", "offloaded"], colors=["#4c78a8", "#f58518", "#8cd17d"], alpha=0.82)
    for row in series:
        event_type = str(row.get("event_type") or "")
        if event_type in {"kv_cache_evict", "kv_cache_offload", "kv_cache_reload"}:
            ax.axvline(_float(row.get("ts")) - start, color="#333333", linewidth=0.8, alpha=0.25)
    ax.set_xlabel("seconds from run start")
    ax.set_ylabel("KV memory (MiB)")
    ax.set_title("KV memory pressure timeline")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.18)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _plot_tool_blocking(path: Path, rows: list[dict[str, Any]]) -> None:
    plt = _mpl()
    if not rows:
        _empty_plot(path, "No tool calls")
        return
    top = sorted(rows, key=lambda row: _float(row.get("total_blocking_time")), reverse=True)[:12]
    labels = [str(row.get("tool_name") or "unknown")[-42:] for row in top]
    means = [_float(row.get("mean_latency")) for row in top]
    p95 = [_float(row.get("p95_latency")) for row in top]
    fig, ax = plt.subplots(figsize=(10.5, max(4.5, 0.42 * len(top) + 1.5)))
    y = list(range(len(top)))
    ax.barh(y, p95, color="#f58518", alpha=0.68, label="p95")
    ax.barh(y, means, color="#4c78a8", alpha=0.88, label="mean")
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("seconds")
    ax.set_title("Tool blocking distribution")
    ax.legend(fontsize=8)
    ax.grid(axis="x", alpha=0.22)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _plot_context_growth(
    path: Path,
    task_rows: list[dict[str, Any]],
    request_rows: list[dict[str, Any]],
) -> None:
    plt = _mpl()
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    if request_rows:
        by_category = _task_category_map(task_rows)
        grouped: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
        for row in request_rows:
            turn = int(_float(row.get("turn_id"), default=1) or 1)
            tokens = _float(row.get("input_tokens"))
            if tokens:
                grouped[by_category.get(str(row.get("task_id")), "unknown")][turn].append(tokens)
        for category, by_turn in sorted(grouped.items()):
            xs = sorted(by_turn)
            ys = [_avg(by_turn[x]) for x in xs]
            ax.plot(xs, ys, marker="o", label=category)
    elif task_rows:
        for row in task_rows:
            start = _float(row.get("context_tokens_initial"))
            end = _float(row.get("context_tokens_final"))
            if start or end:
                ax.plot([1, max(2, int(_float(row.get("num_turns"), default=2)))], [start, end], alpha=0.35)
    else:
        plt.close(fig)
        _empty_plot(path, "No context token data")
        return
    ax.set_xlabel("turn")
    ax.set_ylabel("context tokens")
    ax.set_title("Context growth curve")
    ax.grid(alpha=0.24)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _plot_category_heatmap(path: Path, rows: list[dict[str, Any]]) -> None:
    plt = _mpl()
    if not rows:
        _empty_plot(path, "No task categories")
        return
    categories = sorted({str(row.get("category") or "unknown") for row in rows})
    bottlenecks = sorted({str(row.get("dominant_bottleneck") or "unknown") for row in rows})
    counts = Counter((str(row.get("category") or "unknown"), str(row.get("dominant_bottleneck") or "unknown")) for row in rows)
    matrix = [[counts.get((category, bottleneck), 0) for category in categories] for bottleneck in bottlenecks]
    fig, ax = plt.subplots(figsize=(max(7, 1.25 * len(categories)), max(4.5, 0.62 * len(bottlenecks) + 1.6)))
    image = ax.imshow(matrix, cmap="YlGnBu")
    ax.set_xticks(range(len(categories)))
    ax.set_xticklabels(categories, rotation=25, ha="right")
    ax.set_yticks(range(len(bottlenecks)))
    ax.set_yticklabels(bottlenecks)
    for y, row in enumerate(matrix):
        for x, value in enumerate(row):
            ax.text(x, y, str(value), ha="center", va="center", color="#111111", fontsize=9)
    ax.set_title("Request category by bottleneck")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _plot_context_cache_breakdown(
    path: Path,
    task_rows: list[dict[str, Any]],
    request_rows: list[dict[str, Any]],
) -> None:
    plt = _mpl()
    rows = _context_decomposition_rows(task_rows, request_rows)
    if not rows:
        _empty_plot(path, "No request token data")
        return
    labels = [row["group"] for row in rows]
    cached = [row["cached_input"] / 1000.0 for row in rows]
    new_input = [row["new_input"] / 1000.0 for row in rows]
    output = [row["output"] / 1000.0 for row in rows]
    hit_ratio = [row["cache_hit_ratio"] for row in rows]
    fig, ax = plt.subplots(figsize=(max(8.5, 1.2 * len(rows) + 3), 5.3))
    x = list(range(len(rows)))
    ax.bar(x, cached, color="#8da0cb", label="cached input")
    ax.bar(x, new_input, bottom=cached, color="#fc8d62", label="new input")
    bottom = [a + b for a, b in zip(cached, new_input)]
    ax.bar(x, output, bottom=bottom, color="#66c2a5", label="output")
    ax.set_ylabel("average tokens per LLM turn (K)")
    ax.set_title("Per-turn context/cache decomposition")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.grid(axis="y", alpha=0.22)
    ax.legend(loc="upper left", ncols=3, fontsize=8)
    ratio_ax = ax.twinx()
    ratio_ax.plot(x, hit_ratio, color="#2a6f55", marker="o", linewidth=1.6, label="theoretical hit ratio")
    ratio_ax.set_ylim(0, 1.05)
    ratio_ax.set_ylabel("cache hit ratio")
    for idx, ratio in enumerate(hit_ratio):
        ratio_ax.text(idx, min(1.0, ratio + 0.035), f"{ratio:.0%}", ha="center", fontsize=8, color="#2a6f55")
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def _plot_prefill_decode_ratio(path: Path, rows: list[dict[str, Any]]) -> None:
    plt = _mpl()
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if _float(row.get("total_llm_time")) > 0:
            grouped[_row_group(row)].append(row)
    if not grouped:
        _empty_plot(path, "No prefill/decode timing data")
        return
    labels = sorted(grouped)
    prefill = []
    decode = []
    for label in labels:
        total_prefill = sum(_float(row.get("total_prefill_time")) for row in grouped[label])
        total_decode = sum(_float(row.get("total_decode_time")) for row in grouped[label])
        denom = total_prefill + total_decode
        prefill.append(total_prefill / denom if denom else 0.0)
        decode.append(total_decode / denom if denom else 0.0)
    fig, ax = plt.subplots(figsize=(max(7.5, 1.05 * len(labels) + 2.5), 4.7))
    x = list(range(len(labels)))
    ax.bar(x, prefill, color="#e78ac3", label="prefill")
    ax.bar(x, decode, bottom=prefill, color="#a6d854", label="decode")
    for idx, value in enumerate(decode):
        ax.text(idx, prefill[idx] + value / 2, f"{value:.0%}", ha="center", va="center", fontsize=8)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("LLM time breakdown")
    ax.set_title("Prefill/decode execution time ratio")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def _plot_tool_call_mix(
    path: Path,
    task_rows: list[dict[str, Any]],
    spans: list[dict[str, Any]],
) -> None:
    plt = _mpl()
    task_group = {str(row.get("task_id")): _row_group(row) for row in task_rows}
    grouped_counts: dict[str, Counter[str]] = defaultdict(Counter)
    total_by_tool = Counter()
    for span in spans:
        if span.get("stage") != "tool_wait":
            continue
        tool = str(span.get("tool_name") or "unknown")
        group = task_group.get(str(span.get("task_id")), "unknown")
        grouped_counts[group][tool] += 1
        total_by_tool[tool] += 1
    if not grouped_counts:
        _empty_plot(path, "No tool call spans")
        return
    top_tools = [name for name, _ in total_by_tool.most_common(9)]
    labels = sorted(grouped_counts)
    x = list(range(len(labels)))
    bottoms = [0.0 for _ in labels]
    colors = [
        "#fb9a99",
        "#b3cde3",
        "#ccebc5",
        "#decbe4",
        "#fed9a6",
        "#ffffcc",
        "#e5d8bd",
        "#fddaec",
        "#f2f2f2",
        "#bdbdbd",
    ]
    fig, ax = plt.subplots(figsize=(max(8.5, 1.05 * len(labels) + 3), 5.3))
    for idx, tool in enumerate(top_tools + ["Other"]):
        values = []
        for label in labels:
            total = sum(grouped_counts[label].values()) or 1
            if tool == "Other":
                count = sum(count for name, count in grouped_counts[label].items() if name not in top_tools)
            else:
                count = grouped_counts[label].get(tool, 0)
            values.append(count / total)
        ax.bar(x, values, bottom=bottoms, color=colors[idx % len(colors)], label=tool)
        bottoms = [a + b for a, b in zip(bottoms, values)]
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("tool-call breakdown")
    ax.set_title("Tool-call mix by workload group")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.legend(fontsize=7, ncols=min(5, len(top_tools) + 1), loc="upper center", bbox_to_anchor=(0.5, 1.18))
    ax.grid(axis="y", alpha=0.18)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def _plot_returned_context_by_tool(path: Path, rows: list[dict[str, Any]]) -> None:
    plt = _mpl()
    if not rows:
        _empty_plot(path, "No tool calls")
        return
    top = sorted(
        rows,
        key=lambda row: (_float(row.get("returned_context_tokens_total")), _float(row.get("total_blocking_time"))),
        reverse=True,
    )[:12]
    labels = [str(row.get("tool_name") or "unknown")[-42:] for row in top]
    returned = [_float(row.get("returned_context_tokens_total")) / 1000.0 for row in top]
    latency = [_float(row.get("mean_latency")) for row in top]
    fig, ax = plt.subplots(figsize=(10.8, max(4.8, 0.44 * len(top) + 1.8)))
    y = list(range(len(top)))
    ax.barh(y, returned, color="#80b1d3", label="returned context")
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("returned context tokens (K)")
    ax.set_title("Returned context and latency by tool")
    ax.grid(axis="x", alpha=0.22)
    latency_ax = ax.twiny()
    latency_ax.plot(latency, y, color="#d95f02", marker="o", linewidth=0, label="mean latency")
    latency_ax.set_xlabel("mean latency (s)")
    lines, labels_a = ax.get_legend_handles_labels()
    lines_b, labels_b = latency_ax.get_legend_handles_labels()
    ax.legend(lines + lines_b, labels_a + labels_b, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def _empty_plot(path: Path, message: str) -> None:
    plt = _mpl()
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.text(0.5, 0.5, message, ha="center", va="center", fontsize=14)
    ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _timeline_template(payload: dict[str, Any]) -> str:
    data = _json_for_script(payload)
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Agent Stage Timeline</title>
  <style>
    :root {{
      --bg: #f6f8fb;
      --panel: #ffffff;
      --ink: #202938;
      --muted: #667085;
      --line: #d9dee8;
      --queued: #8a8f98;
      --prefill: #4c78a8;
      --decode: #54a24b;
      --tool: #f58518;
      --resume: #b279a2;
      --kv: #e45756;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      background: var(--bg);
      color: var(--ink);
      font: 13px/1.45 system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }}
    header {{ padding: 16px 22px; background: var(--panel); border-bottom: 1px solid var(--line); }}
    h1 {{ margin: 0 0 4px; font-size: 22px; }}
    main {{ padding: 16px; max-width: 1600px; margin: 0 auto; }}
    .toolbar {{ display: grid; grid-template-columns: 1fr 180px; gap: 10px; margin-bottom: 12px; }}
    input, select {{ border: 1px solid var(--line); border-radius: 6px; padding: 7px 9px; font: inherit; background: #fff; }}
    .timeline {{ overflow-x: auto; border: 1px solid var(--line); background: #fff; border-radius: 8px; }}
    .axis {{ position: sticky; top: 0; z-index: 2; height: 32px; border-bottom: 1px solid var(--line); background: #fff; min-width: 1280px; }}
    .tick {{ position: absolute; top: 8px; color: var(--muted); font-size: 11px; }}
    .lane {{ display: grid; grid-template-columns: 220px 1fr; min-width: 1280px; border-bottom: 1px solid #edf0f5; min-height: 44px; }}
    .label {{ padding: 11px 10px; color: var(--muted); overflow: hidden; white-space: nowrap; text-overflow: ellipsis; border-right: 1px solid var(--line); }}
    .track {{ position: relative; min-height: 44px; }}
    .bar {{ position: absolute; top: 10px; height: 22px; min-width: 3px; border-radius: 4px; color: #fff; font-size: 11px; padding: 3px 6px; overflow: hidden; white-space: nowrap; text-overflow: ellipsis; cursor: pointer; }}
    .queued {{ background: var(--queued); }}
    .prefill {{ background: var(--prefill); }}
    .decode {{ background: var(--decode); }}
    .tool_wait {{ background: var(--tool); }}
    .resume {{ background: var(--resume); }}
    .kv_reload {{ background: var(--kv); }}
    .detail {{ margin-top: 12px; background: var(--panel); border: 1px solid var(--line); border-radius: 8px; padding: 12px; }}
    pre {{ max-height: 360px; overflow: auto; background: #101828; color: #f2f4f7; padding: 10px; border-radius: 6px; }}
    .muted {{ color: var(--muted); }}
  </style>
</head>
<body>
  <header>
    <h1>Agent Stage Timeline</h1>
    <div id="meta" class="muted"></div>
  </header>
  <main>
    <div class="toolbar">
      <input id="filter" placeholder="Filter task, request, stage, tool">
      <select id="stage"><option value="all">All stages</option></select>
    </div>
    <div id="timeline" class="timeline"></div>
    <div class="detail"><strong>Details</strong><div id="detail" class="muted">Hover or click a stage.</div></div>
  </main>
  <script>window.__TIMELINE__ = {data};</script>
  <script>
    const payload = window.__TIMELINE__;
    const spans = payload.spans || [];
    const start = Number(payload.start || 0);
    const end = Number(payload.end || start + 1);
    const duration = Math.max(0.001, end - start);
    const width = 1200;
    const esc = value => String(value ?? "").replace(/[&<>"']/g, c => ({{"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}}[c]));
    const fmt = value => Number(value || 0).toLocaleString(undefined, {{maximumFractionDigits: 3}});
    const stages = [...new Set(spans.map(s => s.stage || "unknown"))].sort();
    const stageSelect = document.getElementById("stage");
    stageSelect.innerHTML += stages.map(s => `<option value="${{esc(s)}}">${{esc(s)}}</option>`).join("");
    document.getElementById("meta").textContent = `${{spans.length}} stage spans · ${{fmt(duration)}} seconds`;
    document.getElementById("filter").addEventListener("input", render);
    stageSelect.addEventListener("change", render);
    render();
    function render() {{
      const needle = document.getElementById("filter").value.toLowerCase();
      const stageFilter = stageSelect.value;
      const filtered = spans.filter(span => {{
        if (stageFilter !== "all" && span.stage !== stageFilter) return false;
        return !needle || JSON.stringify(span).toLowerCase().includes(needle);
      }});
      const byTask = new Map();
      for (const span of filtered) {{
        const task = span.task_id || span.agent_id || "unknown";
        if (!byTask.has(task)) byTask.set(task, []);
        byTask.get(task).push(span);
      }}
      const ticks = [0, .25, .5, .75, 1].map(p => `<span class="tick" style="left:${{220 + p * width}}px">${{fmt(p * duration)}}s</span>`).join("");
      const lanes = [...byTask.entries()].sort((a,b) => a[0].localeCompare(b[0])).map(([task, row]) => {{
        const bars = row.map(span => {{
          const left = (Number(span.start_time) - start) / duration * width;
          const w = Math.max(3, (Number(span.end_time) - Number(span.start_time)) / duration * width);
          const label = span.stage === "tool_wait" ? (span.tool_name || span.stage) : span.stage;
          const hover = `${{span.task_id}} | ${{span.stage}} | ${{fmt(span.duration)}}s | req=${{span.request_id || ""}} | in=${{span.input_tokens ?? ""}} | out=${{span.output_tokens ?? ""}} | hit=${{span.kv_hit_ratio ?? ""}} | tool=${{span.tool_name || ""}} | batch=${{span.batch_size || ""}}`;
          return `<div class="bar ${{esc(span.stage)}}" style="left:${{left}}px;width:${{w}}px" title="${{esc(hover)}}" onclick='detail(${{JSON.stringify(JSON.stringify(span))}})'>${{esc(label)}}</div>`;
        }}).join("");
        return `<div class="lane"><div class="label" title="${{esc(task)}}">${{esc(task)}}</div><div class="track" style="width:${{width}}px">${{bars}}</div></div>`;
      }}).join("");
      document.getElementById("timeline").innerHTML = `<div class="axis" style="width:${{width + 220}}px">${{ticks}}</div>` + (lanes || `<div class="muted" style="padding:14px">No spans match.</div>`);
    }}
    window.detail = function(raw) {{
      const span = JSON.parse(raw);
      document.getElementById("detail").innerHTML = `<pre>${{esc(JSON.stringify(span, null, 2))}}</pre>`;
    }}
  </script>
</body>
</html>"""


def _json_for_script(value: Any) -> str:
    return (
        json.dumps(value, ensure_ascii=False)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )


def _task_category_map(rows: list[dict[str, Any]]) -> dict[str, str]:
    return {str(row.get("task_id")): str(row.get("category") or "unknown") for row in rows}


def _context_decomposition_rows(
    task_rows: list[dict[str, Any]],
    request_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    if not request_rows:
        return []
    task_group = {str(row.get("task_id")): _row_group(row) for row in task_rows}
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in request_rows:
        by_task[str(row.get("task_id"))].append(row)
    grouped: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for task_id, rows in by_task.items():
        previous_context = 0.0
        group = task_group.get(task_id, "unknown")
        for row in sorted(rows, key=lambda item: _float(item.get("start_time"))):
            input_tokens = _float(row.get("input_tokens"))
            output_tokens = _float(row.get("output_tokens"))
            if input_tokens <= 0 and output_tokens <= 0:
                continue
            cached = min(previous_context, input_tokens)
            new_input = max(0.0, input_tokens - cached)
            grouped[group]["cached_input"] += cached
            grouped[group]["new_input"] += new_input
            grouped[group]["output"] += output_tokens
            grouped[group]["turns"] += 1
            previous_context = max(previous_context, input_tokens) + output_tokens
    rows: list[dict[str, Any]] = []
    for group, values in sorted(grouped.items()):
        turns = values.get("turns") or 1.0
        cached = values.get("cached_input", 0.0) / turns
        new_input = values.get("new_input", 0.0) / turns
        output = values.get("output", 0.0) / turns
        rows.append(
            {
                "group": group,
                "cached_input": cached,
                "new_input": new_input,
                "output": output,
                "cache_hit_ratio": cached / (cached + new_input) if cached + new_input else 0.0,
            }
        )
    return rows


def _bin_hit_miss_series(series: list[dict[str, Any]], max_bins: int = 160) -> list[dict[str, float]]:
    rows = [row for row in series if row.get("ts") is not None]
    if not rows:
        return []
    start = min(_float(row.get("ts")) for row in rows)
    end = max(_float(row.get("ts")) for row in rows)
    width = max(1e-6, (end - start) / max_bins) if end > start else 1.0
    bins: dict[int, dict[str, float]] = defaultdict(lambda: {"hit": 0.0, "miss": 0.0, "ratio_sum": 0.0, "count": 0.0})
    for row in rows:
        index = min(max_bins - 1, int((_float(row.get("ts")) - start) / width)) if width else 0
        hit = _float(row.get("event_hit_tokens"))
        miss = _float(row.get("event_miss_tokens"))
        if hit + miss > 0:
            bins[index]["hit"] += hit
            bins[index]["miss"] += miss
            continue
        ratio = row.get("instant_hit_ratio")
        if ratio is None:
            ratio = row.get("overall_hit_ratio")
        if ratio is not None:
            bins[index]["ratio_sum"] += _float(ratio)
            bins[index]["count"] += 1
    result: list[dict[str, float]] = []
    for index in sorted(bins):
        row = bins[index]
        denom = row["hit"] + row["miss"]
        if denom > 0:
            ratio = row["hit"] / denom
        elif row["count"] > 0:
            ratio = row["ratio_sum"] / row["count"]
        else:
            continue
        result.append({"x": (index + 0.5) * width, "hit_ratio": ratio})
    return result


def _bin_tier_hit_series(series: list[dict[str, Any]], max_bins: int = 160) -> list[dict[str, float]]:
    rows = [row for row in series if row.get("ts") is not None]
    if not rows:
        return []
    start = min(_float(row.get("ts")) for row in rows)
    end = max(_float(row.get("ts")) for row in rows)
    width = max(1e-6, (end - start) / max_bins) if end > start else 1.0
    bins: dict[int, dict[str, float]] = defaultdict(lambda: {"gpu": 0.0, "cpu": 0.0, "storage": 0.0, "transfer_ms": 0.0})
    for row in rows:
        index = min(max_bins - 1, int((_float(row.get("ts")) - start) / width)) if width else 0
        bins[index]["gpu"] += _float(row.get("gpu_hit_tokens"))
        bins[index]["cpu"] += _float(row.get("cpu_hit_tokens"))
        bins[index]["storage"] += _float(row.get("storage_hit_tokens"))
        bins[index]["transfer_ms"] += _float(row.get("cpu_gpu_transfer_ms"))
    result: list[dict[str, float]] = []
    for index in sorted(bins):
        row = bins[index]
        total = row["gpu"] + row["cpu"] + row["storage"]
        if total <= 0:
            continue
        result.append(
            {
                "x": (index + 0.5) * width,
                "gpu_ratio": row["gpu"] / total,
                "cpu_ratio": row["cpu"] / total,
                "storage_ratio": row["storage"] / total,
                "transfer_ms": row["transfer_ms"],
            }
        )
    return result


def _rolling_percentile(values: list[float], *, window: int, pct: float) -> list[float]:
    result: list[float] = []
    for index in range(len(values)):
        start = max(0, index - window + 1)
        result.append(float(percentile(values[start : index + 1], pct) or 0.0))
    return result


def _horizontal_bar(ax: Any, labels: list[str], values: list[float], xlabel: str, color: str) -> None:
    if not labels:
        ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center", va="center")
        ax.set_axis_off()
        return
    y = list(range(len(labels)))
    clipped = [label[-34:] for label in labels]
    ax.barh(y, values, color=color, alpha=0.84)
    ax.set_yticks(y)
    ax.set_yticklabels(clipped)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", alpha=0.22)
    for pos, value in zip(y, values):
        ax.text(value, pos, f" {value:.3g}", va="center", fontsize=8)


def _gpu_util_percent(value: Any) -> float:
    util = _float(value)
    return util * 100.0 if 0.0 <= util <= 1.0 else util


def _row_group(row: dict[str, Any]) -> str:
    return str(row.get("domain") or row.get("category") or "unknown")


def _avg(values: Any) -> float:
    clean = [float(value) for value in values if value is not None]
    return sum(clean) / len(clean) if clean else 0.0


def _float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value if value is not None else default)
    except (TypeError, ValueError):
        return default
