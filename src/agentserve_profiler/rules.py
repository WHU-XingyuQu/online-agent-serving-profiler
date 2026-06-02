"""Automatic diagnostics for agent-serving traces."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from agentserve_profiler.io import write_json
from agentserve_profiler.summary import summarize_trace


DEFAULT_THRESHOLDS = {
    "low_cache_hit_rate": 0.35,
    "large_tool_result_tokens": 32_000,
    "max_prompt_tokens": 96_000,
    "llm_p95_latency_ms": 60_000,
    "tool_p95_latency_ms": 10_000,
    "admission_p95_wait_s": 30.0,
    "runtime_batch_floor": 2.0,
}


def analyze_rules(path_or_run_dir: str | Path) -> dict[str, Any]:
    summary = summarize_trace(path_or_run_dir)
    findings: list[dict[str, Any]] = []
    cache_hit = summary.get("cache_hit_rate")
    if (
        cache_hit is not None
        and summary.get("request_count", 0) >= 2
        and cache_hit < DEFAULT_THRESHOLDS["low_cache_hit_rate"]
    ):
        findings.append(
            issue(
                "low_cache_hit",
                "warning",
                "Actual cached tokens are low relative to prompt tokens.",
                metric=cache_hit,
                recommendation=(
                    "Inspect prefix breaks and large tool-result blocks; consider stable "
                    "prefix locking or artifact-style tool outputs."
                ),
            )
        )

    prompt_blocks = summary.get("prompt_blocks") or {}
    tool_result_tokens = float(prompt_blocks.get("tool_result_tokens") or 0.0)
    if tool_result_tokens >= DEFAULT_THRESHOLDS["large_tool_result_tokens"]:
        findings.append(
            issue(
                "tool_result_pollution",
                "warning",
                "Tool results occupy a large fraction of recorded prompt blocks.",
                metric=tool_result_tokens,
                recommendation=(
                    "Summarize large tool results, store full artifacts out of context, "
                    "and pass stable artifact ids back to the model."
                ),
            )
        )

    max_prompt = float(summary.get("max_prompt_token_estimate") or 0.0)
    if max_prompt >= DEFAULT_THRESHOLDS["max_prompt_tokens"]:
        findings.append(
            issue(
                "context_bloat",
                "warning",
                "At least one request has a very large prompt token estimate.",
                metric=max_prompt,
                recommendation="Add context compaction or trim low-value tool/history blocks.",
            )
        )

    llm_p95 = _metric(summary, "llm_latency_ms", "p95")
    if llm_p95 is not None and llm_p95 >= DEFAULT_THRESHOLDS["llm_p95_latency_ms"]:
        findings.append(
            issue(
                "llm_latency_tail",
                "warning",
                "LLM p95 latency is high.",
                metric=llm_p95,
                recommendation="Check queue wait, batch underfill, and prompt growth around slow requests.",
            )
        )

    tool_p95 = _metric(summary, "tool_latency_ms", "p95")
    if tool_p95 is not None and tool_p95 >= DEFAULT_THRESHOLDS["tool_p95_latency_ms"]:
        findings.append(
            issue(
                "tool_latency_tail",
                "warning",
                "Tool p95 latency is high.",
                metric=tool_p95,
                recommendation="Set KV retention TTLs around long tool calls and cache slow external results.",
            )
        )

    wait_p95 = _metric(summary, "admission_wait_s", "p95")
    if wait_p95 is not None and wait_p95 >= DEFAULT_THRESHOLDS["admission_p95_wait_s"]:
        findings.append(
            issue(
                "scheduler_starvation",
                "warning",
                "Admission wait has a high tail.",
                metric=wait_p95,
                recommendation="Review resident limits, fairness window, and cold backfill policy.",
            )
        )

    running_avg = ((summary.get("runtime") or {}).get("running_reqs") or {}).get("avg")
    request_count = int(summary.get("request_count") or 0)
    if running_avg is not None and request_count >= 4 and running_avg < DEFAULT_THRESHOLDS["runtime_batch_floor"]:
        findings.append(
            issue(
                "batch_underfill",
                "warning",
                "SGLang running request samples suggest low batch occupancy.",
                metric=running_avg,
                recommendation="Allow bounded backfill or reduce over-strict resident admission limits.",
            )
        )

    error_count = int(summary.get("error_count") or 0)
    if error_count:
        findings.append(
            issue(
                "request_errors",
                "error",
                "Some LLM requests ended with errors.",
                metric=error_count,
                recommendation="Open the request spans and backend errors before comparing performance.",
            )
        )

    return {
        "summary": summary,
        "finding_count": len(findings),
        "findings": findings,
    }


def write_rules_report(path_or_run_dir: str | Path, *, output_dir: str | Path | None = None) -> dict[str, Any]:
    run_dir = Path(path_or_run_dir)
    report = analyze_rules(run_dir)
    out_dir = Path(output_dir) if output_dir else run_dir / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "rules.json", report)
    (out_dir / "rules.md").write_text(render_rules_markdown(report), encoding="utf-8")
    return report


def render_rules_markdown(report: dict[str, Any]) -> str:
    lines = ["# Agent Serving Diagnostics", ""]
    findings = report.get("findings") or []
    if not findings:
        lines.append("No issues detected by the current rule set.")
    for item in findings:
        lines.extend(
            [
                f"## {item['id']} [{item['severity']}]",
                "",
                f"- Metric: `{item.get('metric')}`",
                f"- Finding: {item['message']}",
                f"- Recommendation: {item['recommendation']}",
                "",
            ]
        )
    return "\n".join(lines).rstrip() + "\n"


def issue(
    issue_id: str,
    severity: str,
    message: str,
    *,
    metric: Any,
    recommendation: str,
) -> dict[str, Any]:
    return {
        "id": issue_id,
        "severity": severity,
        "message": message,
        "metric": metric,
        "recommendation": recommendation,
    }


def _metric(summary: dict[str, Any], section: str, key: str) -> float | None:
    value = (summary.get(section) or {}).get(key)
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None

