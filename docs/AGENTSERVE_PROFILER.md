# AgentServe Profiler

AgentServe Profiler is the extracted agent-serving observability layer from the
existing benchmark profiler. It is designed to be useful outside Toolathlon and
OpenHarness: point an OpenAI-compatible client at the proxy, collect a unified
trace, render a timeline, run diagnostics, and compare runs.

## What It Adds

- OpenAI-compatible reverse proxy: captures chat/completions and responses
  traffic without changing agent code beyond `base_url`; streaming SSE responses
  are forwarded as they arrive.
- Prometheus serving metrics ingestion: samples vLLM, SGLang, or TGI runtime
  metrics into the same `trace.jsonl` so queueing, batch occupancy, and KV/cache
  pressure can be correlated with agent spans.
- Python SDK: lets frameworks record real agent/tool/KV spans that HTTP traffic
  alone cannot see.
- Unified trace schema: writes `trace.jsonl` with LLM, prompt, tool, KV,
  scheduler, runtime, and failure events.
- Markdown report: renders `analysis/report.md` with KPI summaries, latency
  tables, prompt/cache details, runtime/KV counts, bottleneck diagnosis,
  diagnostics, and top spans.
- Timeline UI: optionally renders `analysis/timeline.html` with per-agent lanes,
  LLM/tool spans, KV/scheduler markers, filters, clickable span details, top
  spans, and diagnostics.
- OTLP export: writes OTLP JSON and can POST spans to an OpenTelemetry collector.
- Live terminal view: shows an updating run snapshot while a proxy or benchmark
  is still writing trace events.
- Automatic rules: writes `analysis/rules.json` and `analysis/rules.md` for
  low cache hit, tool-result pollution, context bloat, long tails, scheduler
  starvation, batch underfill, and request errors.
- Diff report: compares two runs across cache, latency, wait, runtime, and
  findings.
- Privacy controls: `--hash-only`, `--max-preview-chars`, and repeatable
  `--redact REGEX` keep sensitive prompt text out of traces.

## Quickstart

Start a tracing proxy:

```bash
agentserve-profiler proxy \
  --listen 127.0.0.1:9000 \
  --target http://127.0.0.1:8000/v1 \
  --output-dir benchmarks/profiles/runs \
  --metrics-url http://127.0.0.1:8000/metrics \
  --hash-only
```

Then configure the agent or OpenAI-compatible client to use:

```text
base_url=http://127.0.0.1:9000/v1
```

For local experimentation where prompt previews are useful:

```bash
agentserve-profiler proxy \
  --listen 127.0.0.1:9000 \
  --target http://127.0.0.1:8000/v1 \
  --max-preview-chars 160 \
  --redact 'sk-[A-Za-z0-9_-]+'
```

Analyze a new proxy run or an existing legacy profiler run:

```bash
agentserve-profiler analyze benchmarks/profiles/runs/<run-id>
```

This writes:

```text
analysis/report.md
analysis/summary.json
analysis/rules.md
analysis/rules.json
analysis/timeline.html
```

Render only the Markdown report:

```bash
agentserve-profiler report benchmarks/profiles/runs/<run-id>
```

Show the bottleneck diagnosis:

```bash
agentserve-profiler diagnose benchmarks/profiles/runs/<run-id>
```

Watch an active run from the terminal:

```bash
agentserve-profiler live benchmarks/profiles/runs/<run-id>
```

Sample serving metrics without proxying:

```bash
agentserve-profiler sample-metrics \
  benchmarks/profiles/runs/<run-id> \
  --metrics-url http://127.0.0.1:8000/metrics \
  --samples 5
```

Export to an OpenTelemetry collector:

```bash
agentserve-profiler export-otlp \
  benchmarks/profiles/runs/<run-id> \
  --endpoint http://127.0.0.1:4318
```

Render only the timeline:

```bash
agentserve-profiler ui benchmarks/profiles/runs/<run-id>
```

Run only diagnostics:

```bash
agentserve-profiler rules benchmarks/profiles/runs/<run-id>
```

Compare two runs:

```bash
agentserve-profiler diff \
  benchmarks/profiles/runs/base-run \
  benchmarks/profiles/runs/candidate-run \
  --output benchmarks/profiles/runs/agentserve_diff.md
```

Normalize old profiler artifacts into the new schema:

```bash
agentserve-profiler normalize benchmarks/profiles/runs/<legacy-run>
```

Open the timeline:

```bash
python -m webbrowser benchmarks/profiles/runs/<run-id>/analysis/timeline.html
```

Try the included sample trace:

```bash
agentserve-profiler analyze examples/agentserve/sample_trace
```

Generate a deterministic 64-task demo run:

```bash
agentserve-profiler demo --tasks 64 --run-id demo-64
```

## Python SDK

HTTP proxy traces can see LLM traffic, but they cannot see framework-internal
tool timing, retriever timing, queue decisions, or KV moves. Use the SDK around
those operations:

```python
from agentserve_profiler import AgentServeProfiler

profiler = AgentServeProfiler(
    "agentserve-runs/sdk-demo",
    run_id="sdk-demo",
    redact_patterns=[r"sk-[A-Za-z0-9_-]+"],
)

with profiler.span(
    "tool.search",
    category="tool",
    agent_id="agent-17",
    payload={"query": "prefix cache"},
):
    run_search()

profiler.record_kv("offload", agent_id="agent-17", tokens=8192, state="cpu_exact")
```

Async code can use `async with profiler.async_span(...)`.

## Trace Schema

Each `trace.jsonl` row is one event:

```json
{
  "schema_version": "agentserve.trace.v1",
  "timestamp": 1770000000.0,
  "name": "llm.request",
  "category": "llm",
  "phase": "start",
  "run_id": "proxy-20260529-120000",
  "trace_id": "trace-...",
  "span_id": "llm-...",
  "agent_id": "default",
  "request_id": "req-...",
  "severity": "info",
  "payload": {}
}
```

Matching `start` and `end` events with the same `span_id` form a timeline span.
Instant events, such as `prompt.block`, `scheduler.admit_llm`, and `kv_drop`,
appear as markers.

## Notes

- The proxy streams SSE chunks live and records final usage if the backend sends
  OpenAI-style usage chunks.
- Prompt content can be stored as hash-only block metadata. For production,
  prefer `--hash-only` or strict `--redact` rules.
- Legacy `benchmarks/profiler` artifacts remain supported through
  `agentserve-profiler normalize`.
- The current proxy is dependency-light and based on Python's standard HTTP
  server; a future ASGI mode should add richer deployment hooks and backpressure
  behavior.
