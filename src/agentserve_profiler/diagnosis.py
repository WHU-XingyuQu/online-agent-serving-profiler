"""Bottleneck diagnosis for agent serving traces."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from agentserve_profiler.io import write_json
from agentserve_profiler.rules import analyze_rules
from agentserve_profiler.summary import summarize_trace


def diagnose_bottleneck(path_or_run_dir: str | Path) -> dict[str, Any]:
    """Return a single best-effort bottleneck diagnosis with evidence."""

    summary = summarize_trace(path_or_run_dir)
    findings = analyze_rules(path_or_run_dir).get("findings") or []
    llm_p95 = _metric(summary, "llm_latency_ms", "p95") or 0.0
    tool_p95 = _metric(summary, "tool_latency_ms", "p95") or 0.0
    admission_p95 = _metric(summary, "admission_wait_s", "p95") or 0.0
    queue_avg = _runtime_metric(summary, "queue_reqs", "avg") or 0.0
    running_avg = _runtime_metric(summary, "running_reqs", "avg")
    token_usage_avg = _runtime_metric(summary, "token_usage", "avg")
    cache_hit = summary.get("cache_hit_rate")
    error_count = int(summary.get("error_count") or 0)
    tool_result_tokens = float(((summary.get("prompt_blocks") or {}).get("tool_result_tokens")) or 0.0)
    request_count = int(summary.get("request_count") or 0)

    if error_count:
        return _diagnosis(
            "request_errors",
            "error",
            "Request failures are invalidating this performance run.",
            [
                f"error_count={error_count}",
                f"request_count={request_count}",
            ],
            "Open failing spans and backend errors before comparing latency or cache behavior.",
            findings=findings,
        )

    if admission_p95 >= 1.0 or queue_avg >= 1.0:
        return _diagnosis(
            "scheduler_queueing",
            "warning",
            "Requests are spending visible time waiting for admission or backend capacity.",
            [
                f"admission_wait_p95_s={_fmt(admission_p95)}",
                f"runtime_queue_avg={_fmt(queue_avg)}",
                f"runtime_running_avg={_fmt(running_avg)}",
            ],
            "Increase decode/backfill capacity, relax over-strict admission limits, or add queue-aware backpressure.",
            findings=findings,
        )

    if tool_p95 >= max(500.0, llm_p95 * 1.5):
        return _diagnosis(
            "tool_blocking",
            "warning",
            "Tool calls dominate the critical path.",
            [
                f"tool_latency_p95_ms={_fmt(tool_p95)}",
                f"llm_latency_p95_ms={_fmt(llm_p95)}",
                f"tool_spans={(summary.get('tool') or {}).get('span_count')}",
            ],
            "Cache slow tool results, summarize large outputs, and keep active-turn KV resident while tools run.",
            findings=findings,
        )

    if isinstance(cache_hit, int | float) and request_count >= 2 and float(cache_hit) < 0.45:
        return _diagnosis(
            "prefix_cache_breaks",
            "warning",
            "Prefix cache reuse is lower than expected for a multi-request agent run.",
            [
                f"cache_hit_rate={_fmt_pct(cache_hit)}",
                f"prompt_tokens={_fmt(summary.get('prompt_tokens'))}",
                f"cached_tokens={_fmt(summary.get('cached_tokens'))}",
            ],
            "Stabilize system/developer prompts, avoid inserting changing tool output before reusable prefix blocks, and inspect prompt block diffs.",
            findings=findings,
        )

    if tool_result_tokens >= 8_000:
        return _diagnosis(
            "context_bloat",
            "warning",
            "Tool result blocks are making prompts expensive and cache-fragile.",
            [
                f"tool_result_tokens={_fmt(tool_result_tokens)}",
                f"max_prompt_token_estimate={_fmt(summary.get('max_prompt_token_estimate'))}",
            ],
            "Store large artifacts outside the prompt and pass compact summaries or stable artifact ids back to the model.",
            findings=findings,
        )

    if llm_p95 >= 1_000.0:
        return _diagnosis(
            "llm_tail_latency",
            "warning",
            "LLM requests are the dominant latency source.",
            [
                f"llm_latency_p95_ms={_fmt(llm_p95)}",
                f"runtime_token_usage_avg={_fmt(token_usage_avg)}",
                f"runtime_running_avg={_fmt(running_avg)}",
            ],
            "Check TTFT, prefill/decode throughput, prompt growth, and serving backend batch occupancy.",
            findings=findings,
        )

    return _diagnosis(
        "healthy",
        "info",
        "No dominant bottleneck is visible in this run.",
        [
            f"request_count={request_count}",
            f"cache_hit_rate={_fmt_pct(cache_hit)}",
            f"llm_latency_p95_ms={_fmt(llm_p95)}",
            f"tool_latency_p95_ms={_fmt(tool_p95)}",
        ],
        "Keep this run as a baseline and compare future changes with `asprof diff`.",
        findings=findings,
    )


def write_diagnosis_report(
    path_or_run_dir: str | Path,
    *,
    output: str | Path | None = None,
) -> dict[str, Any]:
    report = diagnose_bottleneck(path_or_run_dir)
    run_dir = Path(path_or_run_dir)
    output_path = Path(output) if output else run_dir / "analysis" / "diagnosis.json"
    write_json(output_path, report)
    return report


def render_diagnosis_markdown(diagnosis: dict[str, Any]) -> str:
    lines = [
        f"### {diagnosis.get('id')} [{diagnosis.get('severity')}]",
        "",
        str(diagnosis.get("summary") or ""),
        "",
        "| evidence | value |",
        "|---|---|",
    ]
    for item in diagnosis.get("evidence") or []:
        if "=" in str(item):
            key, value = str(item).split("=", 1)
        else:
            key, value = "evidence", str(item)
        lines.append(f"| {_md(key)} | `{_md(value)}` |")
    lines.extend(
        [
            "",
            f"Recommendation: {_md(diagnosis.get('recommendation'))}",
            "",
        ]
    )
    return "\n".join(lines).rstrip() + "\n"


def _diagnosis(
    diagnosis_id: str,
    severity: str,
    summary: str,
    evidence: list[str],
    recommendation: str,
    *,
    findings: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "id": diagnosis_id,
        "severity": severity,
        "summary": summary,
        "evidence": evidence,
        "recommendation": recommendation,
        "related_findings": [item.get("id") for item in findings],
    }


def _metric(summary: dict[str, Any], section: str, key: str) -> float | None:
    value = (summary.get(section) or {}).get(key)
    return _float_or_none(value)


def _runtime_metric(summary: dict[str, Any], section: str, key: str) -> float | None:
    value = (((summary.get("runtime") or {}).get(section) or {}).get(key))
    return _float_or_none(value)


def _float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _fmt(value: Any) -> str:
    number = _float_or_none(value)
    if number is None:
        return "N/A"
    if abs(number) >= 1000:
        return f"{number:,.0f}"
    return f"{number:.4g}"


def _fmt_pct(value: Any) -> str:
    number = _float_or_none(value)
    if number is None:
        return "N/A"
    return f"{number:.1%}"


def _md(value: Any) -> str:
    return str(value or "").replace("|", "\\|").replace("\n", " ")
