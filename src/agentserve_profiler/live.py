"""Terminal live view for active profiler runs."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from agentserve_profiler.diagnosis import diagnose_bottleneck
from agentserve_profiler.io import load_trace
from agentserve_profiler.summary import summarize_trace


def render_live_snapshot(run_dir: str | Path) -> str:
    summary = summarize_trace(run_dir)
    diagnosis = diagnose_bottleneck(run_dir)
    events = load_trace(run_dir)
    last_event = max((event.timestamp for event in events), default=0.0)
    lines = [
        "AgentServe Profiler Live",
        f"run: {Path(run_dir)}",
        f"events={_fmt(summary.get('event_count'))} spans={_fmt(summary.get('span_count'))} "
        f"requests={_fmt(summary.get('request_count'))} errors={_fmt(summary.get('error_count'))}",
        f"cache_hit={_fmt_pct(summary.get('cache_hit_rate'))} "
        f"llm_p95_ms={_nested(summary, 'llm_latency_ms', 'p95')} "
        f"tool_p95_ms={_nested(summary, 'tool_latency_ms', 'p95')}",
        f"runtime_samples={_fmt((summary.get('runtime') or {}).get('sample_count'))} "
        f"queue_avg={_nested(summary.get('runtime') or {}, 'queue_reqs', 'avg')} "
        f"running_avg={_nested(summary.get('runtime') or {}, 'running_reqs', 'avg')}",
        f"bottleneck={diagnosis.get('id')} severity={diagnosis.get('severity')}",
        f"recommendation={diagnosis.get('recommendation')}",
        f"last_event_age_s={_fmt(max(0.0, time.time() - last_event)) if last_event else 'N/A'}",
    ]
    return "\n".join(lines)


def run_live(
    run_dir: str | Path,
    *,
    interval_s: float = 2.0,
    iterations: int = 0,
    clear: bool = True,
) -> None:
    count = 0
    while True:
        if clear:
            print("\033[2J\033[H", end="")
        print(render_live_snapshot(run_dir), flush=True)
        count += 1
        if iterations and count >= iterations:
            return
        time.sleep(max(0.1, interval_s))


def _nested(payload: dict[str, Any], section: str, key: str) -> str:
    value = (payload.get(section) or {}).get(key)
    return _fmt(value)


def _fmt(value: Any) -> str:
    if value is None:
        return "N/A"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if abs(number) >= 1000:
        return f"{number:,.0f}"
    return f"{number:.4g}"


def _fmt_pct(value: Any) -> str:
    if value is None:
        return "N/A"
    try:
        return f"{float(value):.1%}"
    except (TypeError, ValueError):
        return "N/A"
