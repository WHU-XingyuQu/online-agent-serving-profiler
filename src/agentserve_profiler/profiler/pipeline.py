"""End-to-end workload characterization pipeline."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agentserve_profiler.io import write_json, write_jsonl
from agentserve_profiler.profiler.event_recorder import (
    ProfilerConfig,
    load_profiler_events,
    write_raw_events,
)
from agentserve_profiler.profiler.insight_generator import generate_insights
from agentserve_profiler.profiler.kv_tracker import KV_SUMMARY_FIELDS, aggregate_kv
from agentserve_profiler.profiler.report_generator import write_report
from agentserve_profiler.profiler.task_tracker import (
    TASK_SUMMARY_FIELDS,
    TOOL_SUMMARY_FIELDS,
    aggregate_tasks,
)
from agentserve_profiler.profiler.visualizer import generate_visualizations


@dataclass(slots=True)
class ProfilerAnalysisResult:
    run_dir: Path
    raw_events: Path
    task_summary: Path
    kv_summary: Path
    tool_summary: Path
    timeline_trace: Path
    insights: Path
    report: Path | None
    figures: dict[str, Path]


def run_profiler_analysis(
    *,
    source: str | Path,
    output_dir: str | Path,
    run_id: str | None = None,
    config: ProfilerConfig | None = None,
) -> ProfilerAnalysisResult:
    """Generate summaries, visualizations, insights, and Markdown report."""

    config = config or ProfilerConfig()
    events = load_profiler_events(source, config=config)
    resolved_run_id = run_id or config.run_id or _infer_run_id(events, source)
    run_dir = Path(output_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    for event in events:
        if not event.run_id or event.run_id == "unknown":
            event.run_id = resolved_run_id
        if not event.agent_id:
            event.agent_id = event.task_id
    raw_path = run_dir / "raw_events.jsonl"
    if config.record_raw_events:
        write_raw_events(raw_path, events)
    else:
        write_jsonl(raw_path, [])

    task_agg = aggregate_tasks(events, classification_config=config.classification)
    kv_agg = aggregate_kv(events, segment_markers=config.segments)
    missing_fields = sorted(set(task_agg.missing_fields) | set(_missing_event_fields(events)))
    task_agg.run_metadata["run_id"] = resolved_run_id
    if config.model:
        task_agg.run_metadata["model"] = config.model
    if config.backend:
        task_agg.run_metadata["backend"] = config.backend
    if config.dataset:
        task_agg.run_metadata["dataset"] = config.dataset
    task_agg.run_metadata["timeline_spans"] = task_agg.timeline_spans

    task_summary_path = run_dir / "task_summary.csv"
    kv_summary_path = run_dir / "kv_summary.csv"
    tool_summary_path = run_dir / "tool_summary.csv"
    _write_csv(task_summary_path, task_agg.task_summary, TASK_SUMMARY_FIELDS)
    _write_csv(kv_summary_path, kv_agg.kv_summary, KV_SUMMARY_FIELDS)
    _write_csv(tool_summary_path, task_agg.tool_summary, TOOL_SUMMARY_FIELDS)

    timeline_trace_path = run_dir / "timeline_trace.json"
    write_json(
        timeline_trace_path,
        {
            "run_metadata": _strip_large_metadata(task_agg.run_metadata),
            "stage_spans": task_agg.timeline_spans,
            "request_summary": task_agg.request_summary,
            "kv_hit_rate_series": kv_agg.hit_rate_series,
            "kv_pressure_series": kv_agg.pressure_series,
            "kv_segment_composition": kv_agg.segment_composition,
            "reuse_intervals": kv_agg.reuse_intervals,
            "reuse_count_distribution": kv_agg.reuse_count_distribution,
            "evicted_before_reuse_ratio": kv_agg.evicted_before_reuse_ratio,
            "missing_fields": missing_fields,
        },
    )

    figure_paths: dict[str, Path] = {}
    if config.generate_figures:
        figure_paths = generate_visualizations(
            output_dir=run_dir,
            task_summary=task_agg.task_summary,
            tool_summary=task_agg.tool_summary,
            request_summary=task_agg.request_summary,
            timeline_spans=task_agg.timeline_spans,
            kv_analysis=kv_agg,
        )

    insights = generate_insights(
        task_summary=task_agg.task_summary,
        kv_summary=kv_agg.kv_summary,
        tool_summary=task_agg.tool_summary,
        kv_analysis=kv_agg,
        run_metadata=task_agg.run_metadata,
    )
    insights_path = run_dir / "insights.json"
    write_json(insights_path, {"insights": insights})

    report_path = None
    if config.generate_report:
        report_path = write_report(
            output_dir=run_dir,
            run_metadata=task_agg.run_metadata,
            task_summary=task_agg.task_summary,
            tool_summary=task_agg.tool_summary,
            kv_analysis=kv_agg,
            insights=insights,
            figure_paths=figure_paths,
            missing_fields=missing_fields,
        )

    return ProfilerAnalysisResult(
        run_dir=run_dir,
        raw_events=raw_path,
        task_summary=task_summary_path,
        kv_summary=kv_summary_path,
        tool_summary=tool_summary_path,
        timeline_trace=timeline_trace_path,
        insights=insights_path,
        report=report_path,
        figures=figure_paths,
    )


def _write_csv(path: Path, rows: list[dict[str, Any]], preferred_fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(preferred_fields)
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: _csv_value(row.get(field)) for field in fields})


def _csv_value(value: Any) -> Any:
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, default=str)
    return value


def _infer_run_id(events: list[Any], source: str | Path) -> str:
    for event in events:
        if getattr(event, "run_id", None):
            return str(event.run_id)
    path = Path(source)
    if path.is_dir():
        return path.name
    return path.stem


def _strip_large_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in metadata.items() if key != "timeline_spans"}


def _missing_event_fields(events: list[Any]) -> list[str]:
    checks = {
        "gpu_util": lambda event: getattr(event, "gpu_util", None),
        "gpu_mem_allocated": lambda event: getattr(event, "gpu_mem_allocated", None),
        "gpu_mem_reserved": lambda event: getattr(event, "gpu_mem_reserved", None),
        "batch_size": lambda event: getattr(event, "batch_size", None),
    }
    missing = []
    for field, getter in checks.items():
        if not any(getter(event) is not None for event in events):
            missing.append(field)
    return missing
