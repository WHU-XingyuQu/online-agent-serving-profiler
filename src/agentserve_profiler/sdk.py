"""Small Python SDK for framework-level agent/tool instrumentation."""

from __future__ import annotations

import contextlib
import time
from pathlib import Path
from types import TracebackType
from typing import Any, Iterator

from agentserve_profiler.io import TraceWriter
from agentserve_profiler.privacy import RedactionConfig, sanitize_payload
from agentserve_profiler.schema import EventCategory, TraceEvent, new_span_id, new_trace_id


class AgentServeProfiler:
    """Write agent-serving spans and events to ``trace.jsonl``.

    The SDK is intentionally lightweight so it can be embedded in LangGraph,
    AutoGen, CrewAI, custom tool runners, or benchmark harnesses without pulling
    in a web framework.
    """

    def __init__(
        self,
        run_dir: str | Path,
        *,
        run_id: str | None = None,
        trace_id: str | None = None,
        hash_only: bool = False,
        max_preview_chars: int = 240,
        redact_patterns: list[str] | tuple[str, ...] | None = None,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.run_id = run_id or self.run_dir.name
        self.trace_id = trace_id or new_trace_id()
        self.privacy = RedactionConfig.from_values(
            hash_only=hash_only,
            max_preview_chars=max_preview_chars,
            redact_patterns=redact_patterns,
        )
        self.writer = TraceWriter(self.run_dir)

    @contextlib.contextmanager
    def span(
        self,
        name: str,
        *,
        category: EventCategory = "tool",
        agent_id: str = "",
        request_id: str = "",
        trace_id: str | None = None,
        parent_span_id: str = "",
        payload: dict[str, Any] | None = None,
    ) -> Iterator[str]:
        span_id = new_span_id(category)
        actual_trace_id = trace_id or self.trace_id
        started = time.time()
        self.writer.write(
            TraceEvent(
                name=name,
                category=category,
                phase="start",
                timestamp=started,
                run_id=self.run_id,
                trace_id=actual_trace_id,
                span_id=span_id,
                parent_span_id=parent_span_id,
                agent_id=agent_id,
                request_id=request_id,
                payload=sanitize_payload(payload or {}, self.privacy),
            )
        )
        try:
            yield span_id
        except BaseException as exc:
            self.writer.write(
                TraceEvent(
                    name=name,
                    category=category,
                    phase="end",
                    timestamp=time.time(),
                    run_id=self.run_id,
                    trace_id=actual_trace_id,
                    span_id=span_id,
                    parent_span_id=parent_span_id,
                    agent_id=agent_id,
                    request_id=request_id,
                    severity="error",
                    payload={
                        "duration_ms": round((time.time() - started) * 1000.0, 3),
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    },
                )
            )
            raise
        else:
            self.writer.write(
                TraceEvent(
                    name=name,
                    category=category,
                    phase="end",
                    timestamp=time.time(),
                    run_id=self.run_id,
                    trace_id=actual_trace_id,
                    span_id=span_id,
                    parent_span_id=parent_span_id,
                    agent_id=agent_id,
                    request_id=request_id,
                    payload={"duration_ms": round((time.time() - started) * 1000.0, 3)},
                )
            )

    def async_span(
        self,
        name: str,
        *,
        category: EventCategory = "tool",
        agent_id: str = "",
        request_id: str = "",
        trace_id: str | None = None,
        parent_span_id: str = "",
        payload: dict[str, Any] | None = None,
    ) -> "AsyncSpan":
        return AsyncSpan(
            profiler=self,
            name=name,
            category=category,
            agent_id=agent_id,
            request_id=request_id,
            trace_id=trace_id or self.trace_id,
            parent_span_id=parent_span_id,
            payload=payload or {},
        )

    def event(
        self,
        name: str,
        *,
        category: EventCategory = "analysis",
        agent_id: str = "",
        request_id: str = "",
        trace_id: str | None = None,
        payload: dict[str, Any] | None = None,
        severity: str = "info",
    ) -> None:
        self.writer.write(
            TraceEvent(
                name=name,
                category=category,
                phase="instant",
                run_id=self.run_id,
                trace_id=trace_id or self.trace_id,
                span_id=new_span_id(category),
                agent_id=agent_id,
                request_id=request_id,
                severity=severity,  # type: ignore[arg-type]
                payload=sanitize_payload(payload or {}, self.privacy),
            )
        )

    def counter(
        self,
        name: str,
        *,
        category: EventCategory = "runtime",
        payload: dict[str, Any],
        agent_id: str = "",
        trace_id: str | None = None,
    ) -> None:
        self.writer.write(
            TraceEvent(
                name=name,
                category=category,
                phase="counter",
                run_id=self.run_id,
                trace_id=trace_id or self.trace_id,
                span_id=new_span_id(category),
                agent_id=agent_id,
                payload=sanitize_payload(payload, self.privacy),
            )
        )

    def record_kv(
        self,
        action: str,
        *,
        agent_id: str,
        tokens: int,
        state: str = "",
        request_id: str = "",
        payload: dict[str, Any] | None = None,
    ) -> None:
        self.event(
            f"kv.{action}",
            category="kv",
            agent_id=agent_id,
            request_id=request_id,
            payload={"tokens": tokens, "state": state, **(payload or {})},
        )

    def profiler_event(
        self,
        event_type: str,
        *,
        task_id: str,
        **fields: Any,
    ) -> None:
        """Record a scheduling/KV workload event to ``raw_events.jsonl``.

        This is a compatibility hook for benchmark frameworks that already use
        ``AgentServeProfiler`` but want the richer characterization pipeline
        without replacing the existing ``trace.jsonl`` instrumentation.
        """

        from agentserve_profiler.profiler.event_recorder import ProfilerEventRecorder

        recorder = getattr(self, "_profiler_event_recorder", None)
        if recorder is None:
            recorder = ProfilerEventRecorder(self.run_dir, run_id=self.run_id)
            self._profiler_event_recorder = recorder
        recorder.record(event_type, task_id=task_id, **fields)


class AsyncSpan:
    def __init__(
        self,
        *,
        profiler: AgentServeProfiler,
        name: str,
        category: EventCategory,
        agent_id: str,
        request_id: str,
        trace_id: str,
        parent_span_id: str,
        payload: dict[str, Any],
    ) -> None:
        self.profiler = profiler
        self.name = name
        self.category = category
        self.agent_id = agent_id
        self.request_id = request_id
        self.trace_id = trace_id
        self.parent_span_id = parent_span_id
        self.payload = payload
        self.span_id = new_span_id(category)
        self.started = 0.0

    async def __aenter__(self) -> str:
        self.started = time.time()
        self.profiler.writer.write(
            TraceEvent(
                name=self.name,
                category=self.category,
                phase="start",
                timestamp=self.started,
                run_id=self.profiler.run_id,
                trace_id=self.trace_id,
                span_id=self.span_id,
                parent_span_id=self.parent_span_id,
                agent_id=self.agent_id,
                request_id=self.request_id,
                payload=sanitize_payload(self.payload, self.profiler.privacy),
            )
        )
        return self.span_id

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        _traceback: TracebackType | None,
    ) -> bool:
        payload: dict[str, Any] = {"duration_ms": round((time.time() - self.started) * 1000.0, 3)}
        severity = "info"
        if exc is not None:
            payload.update({"error_type": exc_type.__name__ if exc_type else "", "error": str(exc)})
            severity = "error"
        self.profiler.writer.write(
            TraceEvent(
                name=self.name,
                category=self.category,
                phase="end",
                timestamp=time.time(),
                run_id=self.profiler.run_id,
                trace_id=self.trace_id,
                span_id=self.span_id,
                parent_span_id=self.parent_span_id,
                agent_id=self.agent_id,
                request_id=self.request_id,
                severity=severity,  # type: ignore[arg-type]
                payload=payload,
            )
        )
        return False
