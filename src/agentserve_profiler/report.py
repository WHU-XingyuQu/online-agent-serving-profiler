"""Markdown report renderer for agent serving traces."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agentserve_profiler.diagnosis import diagnose_bottleneck, render_diagnosis_markdown
from agentserve_profiler.io import TRACE_FILENAME, load_trace
from agentserve_profiler.rules import analyze_rules
from agentserve_profiler.summary import build_spans, summarize_trace


def build_markdown_report(
    run_dir: str | Path,
    *,
    output: str | Path | None = None,
    top_n: int = 10,
) -> Path:
    """Write a human-readable Markdown report for a profiler run."""

    run_path = Path(run_dir).resolve()
    output_path = Path(output).resolve() if output else run_path / "analysis" / "report.md"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    events = load_trace(run_path)
    payload = {
        "run_dir": str(run_path),
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "summary": summarize_trace(run_path),
        "findings": analyze_rules(run_path).get("findings") or [],
        "diagnosis": diagnose_bottleneck(run_path),
        "spans": build_spans(events),
        "top_n": top_n,
    }
    output_path.write_text(render_markdown_report(payload), encoding="utf-8")
    return output_path


def render_markdown_report(report: dict[str, Any]) -> str:
    summary = report.get("summary") or {}
    findings = report.get("findings") or []
    diagnosis = report.get("diagnosis") or {}
    spans = sorted(
        report.get("spans") or [],
        key=lambda span: float(span.get("duration_ms") or 0.0),
        reverse=True,
    )
    top_n = int(report.get("top_n") or 10)

    lines = [
        "# Agent Serving Profiler Report",
        "",
        f"- Run: `{report.get('run_dir')}`",
        f"- Generated at: `{report.get('generated_at')}`",
        f"- Events: `{fmt(summary.get('event_count'))}`",
        f"- LLM requests: `{fmt(summary.get('request_count'))}`",
        f"- Agents: `{fmt(summary.get('agent_count'))}`",
        f"- Findings: `{len(findings)}`",
        f"- Bottleneck: `{diagnosis.get('id') or 'unknown'}`",
        "",
        "## Executive Summary",
        "",
        "| metric | value |",
        "|---|---:|",
        f"| Elapsed | {fmt(summary.get('elapsed_s'))} s |",
        f"| Cache hit rate | {fmt_pct(summary.get('cache_hit_rate'))} |",
        f"| Prompt tokens | {fmt(summary.get('prompt_tokens') or summary.get('prompt_token_estimate_sum'))} |",
        f"| Cached tokens | {fmt(summary.get('cached_tokens'))} |",
        f"| Errors | {fmt(summary.get('error_count'))} |",
        f"| Bottleneck | {_md(diagnosis.get('id') or 'unknown')} |",
        "",
        "## Bottleneck Diagnosis",
        "",
        render_diagnosis_markdown(diagnosis).rstrip(),
        "",
        "## Latency",
        "",
        "| metric | count | avg | p50 | p95 | max |",
        "|---|---:|---:|---:|---:|---:|",
        latency_row("LLM latency", summary.get("llm_latency_ms"), "ms"),
        latency_row("Tool latency", summary.get("tool_latency_ms"), "ms"),
        latency_row("Admission wait", summary.get("admission_wait_s"), "s"),
        latency_row("Server wait", summary.get("server_wait_s"), "s"),
        "",
        "## Prompt And Cache",
        "",
        "| metric | value |",
        "|---|---:|",
        f"| Prompt blocks | {fmt((summary.get('prompt_blocks') or {}).get('count'))} |",
        f"| Max prompt token estimate | {fmt(summary.get('max_prompt_token_estimate'))} |",
        f"| Tool-result tokens | {fmt((summary.get('prompt_blocks') or {}).get('tool_result_tokens'))} |",
        f"| Tool-result chars | {fmt((summary.get('prompt_blocks') or {}).get('tool_result_chars'))} |",
        "",
        "### Prompt Block Kinds",
        "",
        dict_table((summary.get("prompt_blocks") or {}).get("kind_counts") or {}, "kind", "count"),
        "",
        "## Tools Runtime And KV",
        "",
        "| metric | value |",
        "|---|---:|",
        f"| Tool spans | {fmt((summary.get('tool') or {}).get('span_count'))} |",
        f"| Scheduler events | {fmt(summary.get('scheduler_event_count'))} |",
        f"| KV events | {fmt(summary.get('kv_event_count'))} |",
        f"| Runtime samples | {fmt((summary.get('runtime') or {}).get('sample_count'))} |",
        f"| Running requests avg | {fmt(((summary.get('runtime') or {}).get('running_reqs') or {}).get('avg'))} |",
        f"| Queue requests avg | {fmt(((summary.get('runtime') or {}).get('queue_reqs') or {}).get('avg'))} |",
        "",
        "### Tool Counts",
        "",
        dict_table((summary.get("tool") or {}).get("tool_counts") or {}, "tool", "count"),
        "",
        "### KV Event Counts",
        "",
        dict_table(summary.get("kv_event_counts") or {}, "event", "count"),
        "",
        "## Diagnostics",
        "",
    ]

    if not findings:
        lines.append("No issues detected by the current rule set.")
        lines.append("")
    else:
        for item in findings:
            lines.extend(
                [
                    f"### {item.get('id')} [{item.get('severity')}]",
                    "",
                    f"- Metric: `{fmt(item.get('metric'))}`",
                    f"- Finding: {_md(item.get('message'))}",
                    f"- Recommendation: {_md(item.get('recommendation'))}",
                    "",
                ]
            )

    lines.extend(
        [
            "## Top Spans",
            "",
            "| rank | name | category | agent | request | duration |",
            "|---:|---|---|---|---|---:|",
        ]
    )
    if not spans:
        lines.append("|  | No spans recorded |  |  |  |  |")
    for rank, span in enumerate(spans[:top_n], start=1):
        lines.append(
            "| {rank} | {name} | {category} | {agent} | {request} | {duration} ms |".format(
                rank=rank,
                name=_md(span.get("name")),
                category=_md(span.get("category")),
                agent=_md(span.get("agent_id") or "global"),
                request=_md(span.get("request_id") or ""),
                duration=fmt(span.get("duration_ms")),
            )
        )

    lines.extend(
        [
            "",
            "## Artifacts",
            "",
            f"- Trace: `{TRACE_FILENAME}`",
            "- Summary JSON: `analysis/summary.json`",
            "- Diagnostics JSON: `analysis/rules.json`",
            "- Bottleneck JSON: `analysis/diagnosis.json`",
            "- Diagnostics Markdown: `analysis/rules.md`",
            "- Timeline HTML: `analysis/timeline.html`",
        ]
    )
    return "\n".join(lines).rstrip() + "\n"


def latency_row(label: str, payload: Any, unit: str) -> str:
    data = payload if isinstance(payload, dict) else {}
    return "| {label} | {count} | {avg} {unit} | {p50} {unit} | {p95} {unit} | {max} {unit} |".format(
        label=_md(label),
        count=fmt(data.get("count")),
        avg=fmt(data.get("avg")),
        p50=fmt(data.get("p50")),
        p95=fmt(data.get("p95")),
        max=fmt(data.get("max")),
        unit=unit,
    )


def dict_table(payload: dict[str, Any], key_label: str, value_label: str) -> str:
    if not payload:
        return f"| {key_label} | {value_label} |\n|---|---:|\n| none | 0 |"
    lines = [f"| {key_label} | {value_label} |", "|---|---:|"]
    for key, value in sorted(payload.items(), key=lambda item: str(item[0])):
        lines.append(f"| {_md(key or 'unknown')} | {fmt(value)} |")
    return "\n".join(lines)


def fmt(value: Any) -> str:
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


def fmt_pct(value: Any) -> str:
    if value is None:
        return "N/A"
    try:
        return f"{float(value):.1%}"
    except (TypeError, ValueError):
        return "N/A"


def _md(value: Any) -> str:
    text = str(value or "")
    return text.replace("|", "\\|").replace("\n", " ")
