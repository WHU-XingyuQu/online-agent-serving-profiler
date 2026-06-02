"""OpenAI-compatible reverse proxy with trace capture."""

from __future__ import annotations

import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

from agentserve_profiler.extract import (
    canonical_json,
    estimate_tokens,
    extract_openai_prompt_blocks,
    usage_from_openai_response,
)
from agentserve_profiler.io import TraceWriter
from agentserve_profiler.metrics import MetricsSampler
from agentserve_profiler.privacy import RedactionConfig, sanitize_blocks
from agentserve_profiler.schema import TraceEvent, new_span_id, new_trace_id


HOP_BY_HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
    "host",
    "content-length",
}


class ProxyConfig:
    def __init__(
        self,
        *,
        target_base_url: str,
        run_dir: Path,
        run_id: str,
        timeout_s: float = 600.0,
        hash_only: bool = False,
        max_preview_chars: int = 240,
        redact_patterns: list[str] | tuple[str, ...] | None = None,
    ) -> None:
        self.target_base_url = target_base_url.rstrip("/")
        self.run_dir = run_dir
        self.run_id = run_id
        self.timeout_s = max(1.0, timeout_s)
        self.privacy = RedactionConfig.from_values(
            hash_only=hash_only,
            max_preview_chars=max_preview_chars,
            redact_patterns=redact_patterns,
        )
        self.writer = TraceWriter(run_dir)


def run_proxy(
    *,
    listen: str,
    target_base_url: str,
    run_dir: str | Path,
    run_id: str,
    timeout_s: float = 600.0,
    hash_only: bool = False,
    max_preview_chars: int = 240,
    redact_patterns: list[str] | tuple[str, ...] | None = None,
    metrics_url: str | None = None,
    metrics_interval_s: float = 5.0,
) -> None:
    host, port = parse_listen(listen)
    config = ProxyConfig(
        target_base_url=target_base_url,
        run_dir=Path(run_dir),
        run_id=run_id,
        timeout_s=timeout_s,
        hash_only=hash_only,
        max_preview_chars=max_preview_chars,
        redact_patterns=redact_patterns,
    )
    sampler = None
    if metrics_url:
        sampler = MetricsSampler(
            metrics_url=metrics_url,
            run_dir=config.run_dir,
            run_id=config.run_id,
            interval_s=metrics_interval_s,
            timeout_s=min(10.0, timeout_s),
        )
    handler = make_proxy_handler(config)
    server = ThreadingHTTPServer((host, port), handler)
    print(
        f"[agentserve-profiler] proxy listening on http://{host}:{port} -> {target_base_url}",
        flush=True,
    )
    print(f"[agentserve-profiler] run_dir={config.run_dir}", flush=True)
    if sampler:
        sampler.start()
        print(f"[agentserve-profiler] metrics={metrics_url}", flush=True)
    try:
        server.serve_forever()
    finally:
        if sampler:
            sampler.stop()
        server.server_close()


def parse_listen(listen: str) -> tuple[str, int]:
    if ":" not in listen:
        return "127.0.0.1", int(listen)
    host, raw_port = listen.rsplit(":", 1)
    return host or "127.0.0.1", int(raw_port)


def make_proxy_handler(config: ProxyConfig):
    class OpenAIProfilingProxyHandler(BaseHTTPRequestHandler):
        server_version = "AgentServeProfilerProxy/0.1"

        def do_GET(self) -> None:  # noqa: N802
            self._handle()

        def do_POST(self) -> None:  # noqa: N802
            self._handle()

        def do_PUT(self) -> None:  # noqa: N802
            self._handle()

        def do_DELETE(self) -> None:  # noqa: N802
            self._handle()

        def log_message(self, fmt: str, *args: Any) -> None:
            print(f"[agentserve-profiler] {self.address_string()} {fmt % args}", flush=True)

        def _handle(self) -> None:
            started = time.time()
            request_id = self.headers.get("x-request-id") or new_span_id("req")
            trace_id = self.headers.get("x-agent-trace-id") or new_trace_id()
            span_id = new_span_id("llm")
            body = self._read_body()
            request_payload = self._json_body(body)
            agent_id = self.headers.get("x-agent-id") or _agent_id_from_payload(request_payload)
            is_llm_request = _is_llm_path(self.path)
            prompt_tokens_estimate = 0
            prompt_chars = 0

            if is_llm_request:
                request_text = canonical_json(request_payload) if request_payload else body.decode(
                    "utf-8", errors="replace"
                )
                prompt_tokens_estimate = estimate_tokens(request_text)
                prompt_chars = len(request_text)
                config.writer.write(
                    TraceEvent(
                        name="llm.request",
                        category="llm",
                        phase="start",
                        timestamp=started,
                        run_id=config.run_id,
                        trace_id=trace_id,
                        span_id=span_id,
                        agent_id=agent_id,
                        request_id=request_id,
                        payload={
                            "method": self.command,
                            "path": self.path,
                            "model": request_payload.get("model") if request_payload else None,
                            "prompt_chars": prompt_chars,
                            "prompt_token_estimate": prompt_tokens_estimate,
                            "stream": bool(request_payload.get("stream")) if request_payload else False,
                        },
                    )
                )
                blocks = sanitize_blocks(extract_openai_prompt_blocks(request_payload), config.privacy)
                config.writer.write_many(
                    TraceEvent(
                        name="prompt.block",
                        category="prompt",
                        phase="instant",
                        timestamp=started,
                        run_id=config.run_id,
                        trace_id=trace_id,
                        span_id=new_span_id("block"),
                        parent_span_id=span_id,
                        agent_id=agent_id,
                        request_id=request_id,
                        payload=block,
                    )
                    for block in blocks
                )

            try:
                status, headers, content, usage, stream_info = self._forward_to_client(
                    body,
                    request_payload=request_payload,
                    started_at=started,
                )
                duration_ms = (time.time() - started) * 1000.0
                if is_llm_request:
                    config.writer.write(
                        TraceEvent(
                            name="llm.request",
                            category="llm",
                            phase="end",
                            timestamp=time.time(),
                            run_id=config.run_id,
                            trace_id=trace_id,
                            span_id=span_id,
                            agent_id=agent_id,
                            request_id=request_id,
                            severity="error" if status >= 500 else "info",
                            payload={
                                "status_code": status,
                                "duration_ms": round(duration_ms, 3),
                                "usage": usage,
                                "prompt_chars": prompt_chars,
                                "prompt_token_estimate": prompt_tokens_estimate,
                                **stream_info,
                            },
                        )
                    )
            except Exception as exc:  # noqa: BLE001 - proxy should report every backend failure.
                config.writer.write(
                    TraceEvent(
                        name="http.proxy.error",
                        category="failure",
                        phase="instant",
                        timestamp=time.time(),
                        run_id=config.run_id,
                        trace_id=trace_id,
                        span_id=span_id,
                        agent_id=agent_id,
                        request_id=request_id,
                        severity="error",
                        payload={"type": type(exc).__name__, "message": str(exc), "path": self.path},
                    )
                )
                payload = json.dumps({"error": str(exc)}).encode("utf-8")
                self._send_response(502, {"content-type": "application/json"}, payload)

        def _read_body(self) -> bytes:
            length = int(self.headers.get("content-length") or 0)
            return self.rfile.read(length) if length > 0 else b""

        def _json_body(self, body: bytes) -> dict[str, Any]:
            if not body:
                return {}
            try:
                payload = json.loads(body.decode("utf-8"))
            except json.JSONDecodeError:
                return {}
            return payload if isinstance(payload, dict) else {}

        def _forward_to_client(
            self,
            body: bytes,
            *,
            request_payload: dict[str, Any],
            started_at: float,
        ) -> tuple[int, dict[str, str], bytes, dict[str, Any], dict[str, Any]]:
            url = _join_target_url(config.target_base_url, self.path)
            headers = {
                key: value
                for key, value in self.headers.items()
                if key.lower() not in HOP_BY_HOP_HEADERS
            }
            with httpx.Client(timeout=config.timeout_s, trust_env=False) as client:
                with client.stream(
                    self.command,
                    url,
                    content=body,
                    headers=headers,
                ) as response:
                    response_headers = {
                        key.lower(): value
                        for key, value in response.headers.items()
                        if key.lower() not in HOP_BY_HOP_HEADERS
                    }
                    stream_requested = bool(request_payload.get("stream"))
                    event_stream = "text/event-stream" in response_headers.get("content-type", "")
                    if stream_requested or event_stream:
                        return self._send_streaming_response(
                            response,
                            response_headers,
                            started_at=started_at,
                        )

                    content = response.read()
                    self._send_response(response.status_code, response_headers, content)
                    return (
                        response.status_code,
                        response_headers,
                        content,
                        usage_from_openai_response(_json_response(response_headers, content)),
                        {"stream": False, "response_bytes": len(content)},
                    )

        def _send_streaming_response(
            self,
            response: httpx.Response,
            headers: dict[str, str],
            *,
            started_at: float,
        ) -> tuple[int, dict[str, str], bytes, dict[str, Any], dict[str, Any]]:
            self._send_stream_headers(response.status_code, headers)
            first_byte_at: float | None = None
            response_bytes = 0
            usage: dict[str, Any] = {}
            text_buffer = ""
            for chunk in response.iter_bytes():
                if not chunk:
                    continue
                if first_byte_at is None:
                    first_byte_at = time.time()
                response_bytes += len(chunk)
                text_buffer += chunk.decode("utf-8", errors="replace")
                text_buffer, chunk_usage = _consume_stream_usage_lines(text_buffer)
                if chunk_usage:
                    usage = chunk_usage
                try:
                    self.wfile.write(chunk)
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    return (
                        response.status_code,
                        headers,
                        b"",
                        usage,
                        {
                            "stream": True,
                            "response_bytes": response_bytes,
                            "client_disconnected": True,
                            "first_byte_ms": (
                                round((first_byte_at - started_at) * 1000.0, 3)
                                if first_byte_at is not None
                                else None
                            ),
                        },
                    )
            _remaining, final_usage = _consume_stream_usage_lines(text_buffer + "\n")
            if final_usage:
                usage = final_usage
            return (
                response.status_code,
                headers,
                b"",
                usage,
                {
                    "stream": True,
                    "response_bytes": response_bytes,
                    "first_byte_ms": (
                        round((first_byte_at - started_at) * 1000.0, 3)
                        if first_byte_at is not None
                        else None
                    ),
                },
            )

        def _send_response(self, status: int, headers: dict[str, str], content: bytes) -> None:
            self.send_response(status)
            for key, value in headers.items():
                if key.lower() not in HOP_BY_HOP_HEADERS:
                    self.send_header(key, value)
            self.send_header("content-length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def _send_stream_headers(self, status: int, headers: dict[str, str]) -> None:
            self.send_response(status)
            for key, value in headers.items():
                if key.lower() not in HOP_BY_HOP_HEADERS:
                    self.send_header(key, value)
            self.send_header("connection", "close")
            self.end_headers()

    return OpenAIProfilingProxyHandler


def _is_llm_path(path: str) -> bool:
    split = urlsplit(path)
    return split.path.endswith("/chat/completions") or split.path.endswith("/responses")


def _join_target_url(target_base_url: str, request_path: str) -> str:
    target = target_base_url.rstrip("/")
    split = urlsplit(request_path)
    path = split.path
    if path in {"/metrics", "/flush_cache", "/health", "/model_info"}:
        root = target[:-3] if target.endswith("/v1") else target
        query = f"?{split.query}" if split.query else ""
        return f"{root}{path}{query}"
    if target.endswith("/v1") and path.startswith("/v1/"):
        path = path[3:]
    query = f"?{split.query}" if split.query else ""
    return f"{target}{path}{query}"


def _agent_id_from_payload(payload: dict[str, Any]) -> str:
    user = payload.get("user")
    if isinstance(user, str) and user:
        return user
    metadata = payload.get("metadata")
    if isinstance(metadata, dict):
        for key in ("agent_id", "task_id", "session_id"):
            value = metadata.get(key)
            if isinstance(value, str) and value:
                return value
    return "default"


def _json_response(headers: dict[str, str], content: bytes) -> dict[str, Any]:
    content_type = headers.get("content-type") or headers.get("Content-Type") or ""
    if "json" not in content_type.lower():
        return {}
    try:
        payload = json.loads(content.decode("utf-8", errors="replace"))
    except json.JSONDecodeError:
        return {}
    return payload if isinstance(payload, dict) else {}


def _usage_from_stream_bytes(content: bytes) -> dict[str, Any]:
    usage: dict[str, Any] = {}
    text = content.decode("utf-8", errors="replace")
    for line in text.splitlines():
        line_usage = _usage_from_stream_line(line)
        if line_usage:
            usage = line_usage
    return usage


def _consume_stream_usage_lines(buffer: str) -> tuple[str, dict[str, Any]]:
    lines = buffer.splitlines(keepends=True)
    if lines and not lines[-1].endswith(("\n", "\r")):
        remainder = lines.pop()
    else:
        remainder = ""
    usage: dict[str, Any] = {}
    for line in lines:
        line_usage = _usage_from_stream_line(line)
        if line_usage:
            usage = line_usage
    return remainder, usage


def _usage_from_stream_line(line: str) -> dict[str, Any]:
    line = line.strip()
    if not line.startswith("data:"):
        return {}
    data = line[5:].strip()
    if not data or data == "[DONE]":
        return {}
    try:
        payload = json.loads(data)
    except json.JSONDecodeError:
        return {}
    if isinstance(payload, dict) and isinstance(payload.get("usage"), dict):
        return usage_from_openai_response(payload)
    return {}
