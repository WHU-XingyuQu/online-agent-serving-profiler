"""Prometheus serving metrics ingestion for online profiler runs."""

from __future__ import annotations

import re
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx

from agentserve_profiler.io import TraceWriter
from agentserve_profiler.schema import TraceEvent, new_span_id, new_trace_id


METRIC_NAME_RE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{([^}]*)\})?\s+([-+0-9.eE]+)")
LABEL_RE = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:[^"\\]|\\.)*)"')

RUNTIME_ALIASES = {
    "vllm:num_requests_running": "sglang:num_running_reqs",
    "vllm:num_requests_waiting": "sglang:num_queue_reqs",
    "vllm:gpu_cache_usage_perc": "sglang:token_usage",
    "tgi_queue_size": "sglang:num_queue_reqs",
    "tgi_batch_current_size": "sglang:num_running_reqs",
}


def infer_metrics_url(base_url: str) -> str:
    """Infer a Prometheus /metrics endpoint from an OpenAI-compatible base URL."""

    split = urlsplit(base_url)
    path = split.path.rstrip("/")
    if path.endswith("/v1"):
        path = path[:-3] or "/"
    path = path.rstrip("/") + "/metrics"
    return urlunsplit((split.scheme or "http", split.netloc, path, "", ""))


def parse_prometheus_text(text: str) -> dict[str, Any]:
    """Parse common Prometheus text exposition into simple numeric maps."""

    values: dict[str, float] = {}
    labeled_values: dict[str, float] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = METRIC_NAME_RE.match(line)
        if not match:
            continue
        name, raw_labels, raw_value = match.groups()
        try:
            value = float(raw_value)
        except ValueError:
            continue
        if raw_labels:
            labels = parse_labels(raw_labels)
            labeled_values[f"{name}{{{format_labels(labels)}}}"] = value
            values[name] = values.get(name, 0.0) + value
        else:
            values[name] = value
        alias = RUNTIME_ALIASES.get(name)
        if alias:
            values[alias] = values.get(alias, 0.0) + value

    values.update(_derived_values(values))
    return {
        "values": values,
        "labeled_values": labeled_values,
    }


def parse_labels(raw_labels: str) -> dict[str, str]:
    return {key: value.replace(r"\"", '"') for key, value in LABEL_RE.findall(raw_labels)}


def format_labels(labels: dict[str, str]) -> str:
    return ",".join(f'{key}="{value}"' for key, value in sorted(labels.items()))


def scrape_metrics(metrics_url: str, *, timeout_s: float = 5.0) -> dict[str, Any]:
    with httpx.Client(timeout=timeout_s, trust_env=False) as client:
        response = client.get(metrics_url)
        response.raise_for_status()
    parsed = parse_prometheus_text(response.text)
    return {
        "timestamp": time.time(),
        "source": metrics_url,
        "runtime": parsed,
    }


def sample_metrics(
    *,
    metrics_url: str,
    run_dir: str | Path,
    run_id: str | None = None,
    samples: int = 1,
    interval_s: float = 1.0,
    timeout_s: float = 5.0,
) -> Path:
    """Collect runtime samples into trace.jsonl."""

    run_path = Path(run_dir)
    writer = TraceWriter(run_path)
    resolved_run_id = run_id or run_path.name
    trace_id = new_trace_id("metrics")
    for index in range(max(1, int(samples))):
        payload = scrape_metrics(metrics_url, timeout_s=timeout_s)
        writer.write(
            TraceEvent(
                name="runtime.sample",
                category="runtime",
                phase="counter",
                timestamp=float(payload["timestamp"]),
                run_id=resolved_run_id,
                trace_id=trace_id,
                span_id=new_span_id("runtime"),
                payload=payload,
            )
        )
        if index < samples - 1:
            time.sleep(max(0.0, interval_s))
    return writer.path


class MetricsSampler:
    """Background Prometheus sampler used by long-running proxy sessions."""

    def __init__(
        self,
        *,
        metrics_url: str,
        run_dir: str | Path,
        run_id: str,
        interval_s: float = 5.0,
        timeout_s: float = 5.0,
    ) -> None:
        self.metrics_url = metrics_url
        self.run_dir = Path(run_dir)
        self.run_id = run_id
        self.interval_s = max(0.1, interval_s)
        self.timeout_s = max(0.1, timeout_s)
        self.writer = TraceWriter(self.run_dir)
        self.trace_id = new_trace_id("metrics")
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=self.timeout_s + 1.0)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                payload = scrape_metrics(self.metrics_url, timeout_s=self.timeout_s)
                self.writer.write(
                    TraceEvent(
                        name="runtime.sample",
                        category="runtime",
                        phase="counter",
                        timestamp=float(payload["timestamp"]),
                        run_id=self.run_id,
                        trace_id=self.trace_id,
                        span_id=new_span_id("runtime"),
                        payload=payload,
                    )
                )
            except Exception as exc:  # noqa: BLE001 - metrics sampling should not kill proxying.
                self.writer.write(
                    TraceEvent(
                        name="runtime.sample_error",
                        category="failure",
                        phase="instant",
                        run_id=self.run_id,
                        trace_id=self.trace_id,
                        span_id=new_span_id("failure"),
                        severity="warning",
                        payload={
                            "source": self.metrics_url,
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                        },
                    )
                )
            self._stop.wait(self.interval_s)


def _derived_values(values: dict[str, float]) -> dict[str, float]:
    derived: dict[str, float] = {}
    used_tokens = values.get("sglang:num_used_tokens")
    max_tokens = values.get("sglang:max_total_num_tokens")
    if used_tokens is not None and max_tokens:
        derived["sglang:token_usage"] = used_tokens / max_tokens
    return derived
