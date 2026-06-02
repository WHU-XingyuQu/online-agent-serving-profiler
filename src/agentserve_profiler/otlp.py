"""OpenTelemetry OTLP JSON export for agent serving traces."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import httpx

from agentserve_profiler.io import load_trace, write_json
from agentserve_profiler.summary import build_spans


def export_otlp(
    run_dir: str | Path,
    *,
    output: str | Path | None = None,
    endpoint: str | None = None,
    timeout_s: float = 10.0,
) -> dict[str, Any]:
    payload = trace_to_otlp(run_dir)
    run_path = Path(run_dir)
    output_path = Path(output) if output else run_path / "analysis" / "otlp.json"
    write_json(output_path, payload)
    response_status = None
    if endpoint:
        response_status = post_otlp_json(endpoint, payload, timeout_s=timeout_s)
    return {
        "output": str(output_path),
        "endpoint": endpoint,
        "response_status": response_status,
        "span_count": _span_count(payload),
    }


def trace_to_otlp(path_or_run_dir: str | Path) -> dict[str, Any]:
    events = load_trace(path_or_run_dir)
    spans = build_spans(events)
    run_id = Path(path_or_run_dir).name
    if events:
        run_id = events[0].run_id or run_id
    otel_spans = [span_to_otlp(span, run_id=run_id) for span in spans]
    return {
        "resourceSpans": [
            {
                "resource": {
                    "attributes": [
                        attr("service.name", "agentserve-profiler"),
                        attr("agentserve.run_id", run_id),
                    ]
                },
                "scopeSpans": [
                    {
                        "scope": {"name": "agentserve_profiler", "version": "0.1.0"},
                        "spans": otel_spans,
                    }
                ],
            }
        ]
    }


def span_to_otlp(span: dict[str, Any], *, run_id: str) -> dict[str, Any]:
    start_payload = span.get("start_payload") if isinstance(span.get("start_payload"), dict) else {}
    end_payload = span.get("end_payload") if isinstance(span.get("end_payload"), dict) else {}
    payload = {**start_payload, **end_payload}
    usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
    attributes = [
        attr("agentserve.run_id", run_id),
        attr("agentserve.category", span.get("category")),
        attr("agentserve.agent_id", span.get("agent_id")),
        attr("agentserve.request_id", span.get("request_id")),
        attr("agentserve.duration_ms", span.get("duration_ms")),
    ]
    category = str(span.get("category") or "")
    if category == "llm":
        attributes.extend(
            [
                attr("gen_ai.operation.name", "chat"),
                attr("gen_ai.request.model", payload.get("model")),
                attr("gen_ai.usage.input_tokens", usage.get("prompt_tokens")),
                attr("gen_ai.usage.output_tokens", usage.get("completion_tokens")),
                attr("gen_ai.usage.cached_input_tokens", usage.get("cached_tokens")),
                attr("http.response.status_code", payload.get("status_code") or payload.get("status")),
            ]
        )
    elif category == "tool":
        attributes.extend(
            [
                attr("gen_ai.tool.name", payload.get("tool_name") or span.get("name")),
                attr("agentserve.tool.output_chars", payload.get("output_chars")),
            ]
        )
    return {
        "traceId": _trace_id(str(span.get("trace_id") or run_id)),
        "spanId": _span_id(str(span.get("span_id") or span.get("name"))),
        "parentSpanId": _span_id(str(span.get("parent_span_id") or ""))
        if span.get("parent_span_id")
        else "",
        "name": str(span.get("name") or "span"),
        "kind": "SPAN_KIND_INTERNAL",
        "startTimeUnixNano": _unix_nano(span.get("started_at")),
        "endTimeUnixNano": _unix_nano(span.get("ended_at")),
        "attributes": [item for item in attributes if item is not None],
        "status": {
            "code": "STATUS_CODE_ERROR" if span.get("severity") == "error" else "STATUS_CODE_OK"
        },
    }


def post_otlp_json(endpoint: str, payload: dict[str, Any], *, timeout_s: float = 10.0) -> int:
    url = endpoint.rstrip("/")
    if not url.endswith("/v1/traces"):
        url = f"{url}/v1/traces"
    with httpx.Client(timeout=timeout_s, trust_env=False) as client:
        response = client.post(url, json=payload, headers={"content-type": "application/json"})
        response.raise_for_status()
    return response.status_code


def attr(key: str, value: Any) -> dict[str, Any] | None:
    if value is None or value == "":
        return None
    return {"key": key, "value": _any_value(value)}


def _any_value(value: Any) -> dict[str, Any]:
    if isinstance(value, bool):
        return {"boolValue": value}
    if isinstance(value, int) and not isinstance(value, bool):
        return {"intValue": str(value)}
    if isinstance(value, float):
        return {"doubleValue": value}
    return {"stringValue": str(value)}


def _trace_id(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:32]


def _span_id(value: str) -> str:
    if not value:
        return ""
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]


def _unix_nano(value: Any) -> str:
    try:
        return str(int(float(value) * 1_000_000_000))
    except (TypeError, ValueError):
        return "0"


def _span_count(payload: dict[str, Any]) -> int:
    total = 0
    for resource in payload.get("resourceSpans") or []:
        for scope in resource.get("scopeSpans") or []:
            total += len(scope.get("spans") or [])
    return total
