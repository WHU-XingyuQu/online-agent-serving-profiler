"""Deterministic demo trace generation."""

from __future__ import annotations

import random
import time
from pathlib import Path
from typing import Any

from agentserve_profiler.io import write_jsonl
from agentserve_profiler.schema import TraceEvent, new_span_id, new_trace_id


def build_demo_run(
    *,
    output_dir: str | Path,
    run_id: str,
    tasks: int = 8,
    scenario: str = "tool_tail",
) -> Path:
    """Generate a synthetic but realistic agent-serving run."""

    run_dir = Path(output_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    events = generate_demo_events(run_id=run_id, tasks=max(1, tasks), scenario=scenario)
    write_jsonl(run_dir / "trace.jsonl", (event.to_dict() for event in events))
    return run_dir


def generate_demo_events(*, run_id: str, tasks: int, scenario: str) -> list[TraceEvent]:
    rng = random.Random(7)
    base = time.time()
    cursor = base
    events: list[TraceEvent] = []
    for index in range(1, tasks + 1):
        agent_id = f"task-{index:03d}"
        trace_id = new_trace_id("demo")
        agent_span = new_span_id("agent")
        prompt_tokens = 850 + (index % 9) * 37
        cache_ratio = 0.62 + ((index % 5) * 0.035)
        if scenario == "cache_break":
            cache_ratio = 0.18 + ((index % 3) * 0.02)
        cached_tokens = int(prompt_tokens * cache_ratio)
        tool_ms = _tool_duration_ms(index, scenario, rng)
        llm_plan_ms = 130 + (index % 8) * 11
        llm_final_ms = 180 + (index % 6) * 17
        request_plan = f"{agent_id}-plan"
        request_final = f"{agent_id}-final"

        events.append(
            _event(
                "agent.turn",
                "agent",
                "start",
                cursor,
                run_id,
                trace_id,
                agent_span,
                agent_id=agent_id,
                payload={"task": "demo cache-aware serving task", "scenario": scenario},
            )
        )
        events.extend(
            [
                _event(
                    "prompt.block",
                    "prompt",
                    "instant",
                    cursor + 0.001,
                    run_id,
                    trace_id,
                    new_span_id("block"),
                    parent_span_id=agent_span,
                    agent_id=agent_id,
                    request_id=request_plan,
                    payload={
                        "kind": "system_prompt",
                        "chars": 96,
                        "token_estimate": 24,
                        "preview": "You are a cache-aware agent serving performance assistant.",
                    },
                ),
                _event(
                    "prompt.block",
                    "prompt",
                    "instant",
                    cursor + 0.002,
                    run_id,
                    trace_id,
                    new_span_id("block"),
                    parent_span_id=agent_span,
                    agent_id=agent_id,
                    request_id=request_plan,
                    payload={
                        "kind": "message_text",
                        "chars": 180,
                        "token_estimate": 45,
                        "preview": f"Inspect task {index} and summarize the bottleneck.",
                    },
                ),
            ]
        )
        plan_span = new_span_id("llm")
        events.append(
            _event(
                "llm.request",
                "llm",
                "start",
                cursor + 0.010,
                run_id,
                trace_id,
                plan_span,
                parent_span_id=agent_span,
                agent_id=agent_id,
                request_id=request_plan,
                payload={"model": "demo-small", "prompt_token_estimate": prompt_tokens},
            )
        )
        events.append(
            _event(
                "llm.request",
                "llm",
                "end",
                cursor + 0.010 + llm_plan_ms / 1000.0,
                run_id,
                trace_id,
                plan_span,
                parent_span_id=agent_span,
                agent_id=agent_id,
                request_id=request_plan,
                payload={
                    "status": 200,
                    "model": "demo-small",
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "cached_tokens": cached_tokens,
                        "completion_tokens": 48,
                        "total_tokens": prompt_tokens + 48,
                    },
                    "prompt_token_estimate": prompt_tokens,
                },
            )
        )
        tool_span = new_span_id("tool")
        tool_start = cursor + 0.016 + llm_plan_ms / 1000.0
        events.append(
            _event(
                "tool.search_docs",
                "tool",
                "start",
                tool_start,
                run_id,
                trace_id,
                tool_span,
                parent_span_id=agent_span,
                agent_id=agent_id,
                payload={"tool_name": "search_docs", "query": "prefix cache serving bottleneck"},
            )
        )
        events.append(
            _event(
                "tool.search_docs",
                "tool",
                "end",
                tool_start + tool_ms / 1000.0,
                run_id,
                trace_id,
                tool_span,
                parent_span_id=agent_span,
                agent_id=agent_id,
                payload={"tool_name": "search_docs", "status": "ok", "output_chars": 1200 + index * 3},
            )
        )
        events.append(
            _event(
                "prompt.block",
                "prompt",
                "instant",
                tool_start + tool_ms / 1000.0 + 0.001,
                run_id,
                trace_id,
                new_span_id("block"),
                parent_span_id=agent_span,
                agent_id=agent_id,
                request_id=request_final,
                payload={
                    "kind": "tool_result",
                    "chars": 1200 + index * 3,
                    "token_estimate": 300 + index,
                    "preview": "Search summary with compact external evidence.",
                },
            )
        )
        if index % 4 == 0:
            events.append(
                _event(
                    "kv.standby",
                    "kv",
                    "instant",
                    tool_start + tool_ms / 1000.0 + 0.002,
                    run_id,
                    trace_id,
                    new_span_id("kv"),
                    agent_id=agent_id,
                    payload={"tokens": 4096 + index * 32, "state": "gpu_standby"},
                )
            )
        final_span = new_span_id("llm")
        final_start = tool_start + tool_ms / 1000.0 + 0.010
        final_prompt_tokens = prompt_tokens + 300 + index
        final_cached_tokens = int(final_prompt_tokens * cache_ratio)
        events.append(
            _event(
                "scheduler.admit_llm",
                "scheduler",
                "instant",
                final_start - 0.004,
                run_id,
                trace_id,
                new_span_id("scheduler"),
                agent_id=agent_id,
                request_id=request_final,
                payload={"wait_s": 0.02 if scenario != "queue_pressure" else 1.4, "queue_depth": 0},
            )
        )
        events.append(
            _event(
                "llm.request",
                "llm",
                "start",
                final_start,
                run_id,
                trace_id,
                final_span,
                parent_span_id=agent_span,
                agent_id=agent_id,
                request_id=request_final,
                payload={"model": "demo-small", "prompt_token_estimate": final_prompt_tokens},
            )
        )
        events.append(
            _event(
                "llm.request",
                "llm",
                "end",
                final_start + llm_final_ms / 1000.0,
                run_id,
                trace_id,
                final_span,
                parent_span_id=agent_span,
                agent_id=agent_id,
                request_id=request_final,
                payload={
                    "status": 200,
                    "model": "demo-small",
                    "usage": {
                        "prompt_tokens": final_prompt_tokens,
                        "cached_tokens": final_cached_tokens,
                        "completion_tokens": 96,
                        "total_tokens": final_prompt_tokens + 96,
                    },
                    "prompt_token_estimate": final_prompt_tokens,
                },
            )
        )
        if index % 3 == 0:
            events.append(
                _event(
                    "runtime.sample",
                    "runtime",
                    "counter",
                    final_start + llm_final_ms / 1000.0,
                    run_id,
                    trace_id,
                    new_span_id("runtime"),
                    payload={
                        "runtime": {
                            "values": {
                                "sglang:num_running_reqs": 4 + (index % 5),
                                "sglang:num_queue_reqs": 2 if scenario == "queue_pressure" else 0,
                                "sglang:token_usage": 0.68 + ((index % 4) * 0.04),
                            }
                        }
                    },
                )
            )
        end = final_start + llm_final_ms / 1000.0 + 0.004
        events.append(
            _event(
                "agent.turn",
                "agent",
                "end",
                end,
                run_id,
                trace_id,
                agent_span,
                agent_id=agent_id,
                payload={"status": "ok", "answer_chars": 260 + index},
            )
        )
        cursor = end + 0.020
    events.sort(key=lambda event: (event.timestamp, event.name, event.event_id))
    return events


def _tool_duration_ms(index: int, scenario: str, rng: random.Random) -> float:
    if scenario == "healthy":
        return 90 + (index % 7) * 9
    if scenario == "queue_pressure":
        return 110 + (index % 6) * 13
    if scenario == "cache_break":
        return 120 + (index % 5) * 21
    if index % 11 == 0:
        return 12_500 + rng.randint(0, 1400)
    return 180 + (index % 9) * 35


def _event(
    name: str,
    category: Any,
    phase: Any,
    timestamp: float,
    run_id: str,
    trace_id: str,
    span_id: str,
    *,
    parent_span_id: str = "",
    agent_id: str = "",
    request_id: str = "",
    payload: dict[str, Any] | None = None,
) -> TraceEvent:
    return TraceEvent(
        name=name,
        category=category,
        phase=phase,
        timestamp=timestamp,
        run_id=run_id,
        trace_id=trace_id,
        span_id=span_id,
        parent_span_id=parent_span_id,
        agent_id=agent_id,
        request_id=request_id,
        payload=payload or {},
    )
