"""Unified trace event schema for agent serving profiles."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Literal


SCHEMA_VERSION = "agentserve.trace.v1"

EventPhase = Literal["instant", "start", "end", "counter"]
EventCategory = Literal[
    "agent",
    "http",
    "llm",
    "tool",
    "prompt",
    "kv",
    "scheduler",
    "runtime",
    "failure",
    "analysis",
]
Severity = Literal["info", "warning", "error"]


@dataclass(slots=True)
class TraceEvent:
    """One normalized profiling event.

    The schema is intentionally close to OpenTelemetry and Chrome/Perfetto
    concepts while keeping JSONL rows readable. A span is represented by
    matching ``start`` and ``end`` events with the same ``span_id``.
    """

    name: str
    category: EventCategory
    phase: EventPhase = "instant"
    timestamp: float = field(default_factory=time.time)
    event_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    run_id: str = ""
    trace_id: str = ""
    span_id: str = ""
    parent_span_id: str = ""
    agent_id: str = ""
    request_id: str = ""
    severity: Severity = "info"
    payload: dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "event_id": self.event_id,
            "timestamp": self.timestamp,
            "name": self.name,
            "category": self.category,
            "phase": self.phase,
            "run_id": self.run_id,
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent_span_id": self.parent_span_id,
            "agent_id": self.agent_id,
            "request_id": self.request_id,
            "severity": self.severity,
            "payload": self.payload,
        }

    @classmethod
    def from_dict(cls, row: dict[str, Any]) -> "TraceEvent":
        return cls(
            name=str(row.get("name") or ""),
            category=str(row.get("category") or "analysis"),  # type: ignore[arg-type]
            phase=str(row.get("phase") or "instant"),  # type: ignore[arg-type]
            timestamp=float(row.get("timestamp") or time.time()),
            event_id=str(row.get("event_id") or uuid.uuid4().hex),
            run_id=str(row.get("run_id") or ""),
            trace_id=str(row.get("trace_id") or ""),
            span_id=str(row.get("span_id") or ""),
            parent_span_id=str(row.get("parent_span_id") or ""),
            agent_id=str(row.get("agent_id") or ""),
            request_id=str(row.get("request_id") or ""),
            severity=str(row.get("severity") or "info"),  # type: ignore[arg-type]
            payload=dict(row.get("payload") or {}),
            schema_version=str(row.get("schema_version") or SCHEMA_VERSION),
        )


def new_span_id(prefix: str = "span") -> str:
    return f"{prefix}-{uuid.uuid4().hex[:16]}"


def new_trace_id(prefix: str = "trace") -> str:
    return f"{prefix}-{uuid.uuid4().hex[:24]}"

