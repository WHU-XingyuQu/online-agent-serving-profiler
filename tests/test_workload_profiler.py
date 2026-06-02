from __future__ import annotations

import csv
from pathlib import Path

from agentserve_profiler.profiler import ProfilerConfig, run_profiler_analysis
from agentserve_profiler.profiler.sglang_log_parser import parse_sglang_log_events


def test_workload_profiler_demo_generates_research_artifacts(tmp_path: Path) -> None:
    result = run_profiler_analysis(
        source=Path("examples/sample_agent_trace.jsonl"),
        output_dir=tmp_path / "demo",
        run_id="demo",
        config=ProfilerConfig(),
    )

    assert result.raw_events.exists()
    assert result.task_summary.exists()
    assert result.tool_summary.exists()
    assert result.kv_summary.exists()
    assert result.timeline_trace.exists()
    assert result.report and result.report.exists()
    assert all(path.exists() for path in result.figures.values())

    rows = list(csv.DictReader(result.task_summary.open(encoding="utf-8")))
    categories = {row["category"] for row in rows}
    assert {"short_tool_loop", "long_tool_execution", "context_growing"} <= categories
    assert "Tool execution dominates" in result.report.read_text(encoding="utf-8")


def test_sglang_log_parser_emits_batch_kv_events(tmp_path: Path) -> None:
    log = tmp_path / "sglang.log"
    log.write_text(
        "\n".join(
            [
                "[2026-06-01 10:00:00] max_total_num_tokens=1000, chunked_prefill_size=2048",
                "[2026-06-01 10:00:01] Prefill batch, #new-seq: 2, #new-token: 100, #cached-token: 300, token usage: 0.40, #running-req: 1, #queue-req: 3, input throughput (token/s): 123.00, cuda graph: False",
                "[2026-06-01 10:00:02] Decode batch, #running-req: 2, #token: 420, token usage: 0.42, cuda graph: True, gen throughput (token/s): 55.00, #queue-req: 1",
            ]
        ),
        encoding="utf-8",
    )

    events = parse_sglang_log_events([log], run_id="demo", kv_bytes_per_token=10)
    event_types = [event.event_type for event in events]

    assert event_types.count("kv_cache_hit") == 1
    assert event_types.count("kv_cache_miss") == 1
    assert event_types.count("runtime_sample") == 2
    hit = next(event for event in events if event.event_type == "kv_cache_hit")
    assert hit.cache_hit_tokens == 300
    assert hit.metadata["segment_type"] == "cached_input"
