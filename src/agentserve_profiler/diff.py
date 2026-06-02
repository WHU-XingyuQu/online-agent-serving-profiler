"""Run-to-run diff reports."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from agentserve_profiler.io import write_json
from agentserve_profiler.rules import analyze_rules
from agentserve_profiler.summary import summarize_trace


DIFF_METRICS = [
    ("request_count", "count"),
    ("elapsed_s", "seconds"),
    ("prompt_tokens", "tokens"),
    ("cached_tokens", "tokens"),
    ("cache_hit_rate", "ratio"),
    ("llm_latency_ms.p95", "ms"),
    ("tool_latency_ms.p95", "ms"),
    ("admission_wait_s.p95", "seconds"),
    ("runtime.running_reqs.avg", "requests"),
    ("runtime.queue_reqs.avg", "requests"),
    ("error_count", "count"),
]


def diff_runs(base_run: str | Path, candidate_run: str | Path) -> dict[str, Any]:
    base = summarize_trace(base_run)
    candidate = summarize_trace(candidate_run)
    base_rules = analyze_rules(base_run)
    candidate_rules = analyze_rules(candidate_run)
    rows = []
    for path, unit in DIFF_METRICS:
        base_value = get_path(base, path)
        candidate_value = get_path(candidate, path)
        rows.append(
            {
                "metric": path,
                "unit": unit,
                "base": base_value,
                "candidate": candidate_value,
                "delta": _delta(candidate_value, base_value),
                "relative_delta": _relative_delta(candidate_value, base_value),
            }
        )
    return {
        "base_run": str(base_run),
        "candidate_run": str(candidate_run),
        "metrics": rows,
        "base_findings": base_rules.get("findings") or [],
        "candidate_findings": candidate_rules.get("findings") or [],
        "finding_delta": len(candidate_rules.get("findings") or []) - len(base_rules.get("findings") or []),
    }


def write_diff_report(
    base_run: str | Path,
    candidate_run: str | Path,
    *,
    output: str | Path,
) -> dict[str, Any]:
    report = diff_runs(base_run, candidate_run)
    output_path = Path(output)
    if output_path.suffix.lower() == ".json":
        write_json(output_path, report)
        markdown_path = output_path.with_suffix(".md")
    else:
        markdown_path = output_path
        write_json(output_path.with_suffix(".json"), report)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text(render_diff_markdown(report), encoding="utf-8")
    return report


def render_diff_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Agent Serving Run Diff",
        "",
        f"- Base: `{report['base_run']}`",
        f"- Candidate: `{report['candidate_run']}`",
        f"- Finding delta: `{report['finding_delta']}`",
        "",
        "| metric | base | candidate | delta | relative |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in report.get("metrics") or []:
        lines.append(
            "| {metric} | {base} | {candidate} | {delta} | {relative} |".format(
                metric=row["metric"],
                base=fmt(row.get("base")),
                candidate=fmt(row.get("candidate")),
                delta=fmt(row.get("delta")),
                relative=fmt_pct(row.get("relative_delta")),
            )
        )
    lines.extend(["", "## Candidate Findings", ""])
    findings = report.get("candidate_findings") or []
    if not findings:
        lines.append("No candidate findings.")
    for item in findings:
        lines.append(f"- `{item['id']}` [{item['severity']}]: {item['message']}")
    return "\n".join(lines).rstrip() + "\n"


def get_path(payload: dict[str, Any], path: str) -> Any:
    current: Any = payload
    for part in path.split("."):
        if not isinstance(current, dict):
            return None
        current = current.get(part)
    return current


def _delta(candidate: Any, base: Any) -> float | None:
    if candidate is None or base is None:
        return None
    try:
        return float(candidate) - float(base)
    except (TypeError, ValueError):
        return None


def _relative_delta(candidate: Any, base: Any) -> float | None:
    if candidate is None or base is None:
        return None
    try:
        base_float = float(base)
        if base_float == 0:
            return None
        return (float(candidate) - base_float) / abs(base_float)
    except (TypeError, ValueError):
        return None


def fmt(value: Any) -> str:
    if value is None:
        return "N/A"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if abs(number) >= 1000:
        return f"{number:,.0f}"
    return f"{number:.4g}"


def fmt_pct(value: Any) -> str:
    if value is None:
        return "N/A"
    try:
        return f"{float(value):+.2%}"
    except (TypeError, ValueError):
        return "N/A"

