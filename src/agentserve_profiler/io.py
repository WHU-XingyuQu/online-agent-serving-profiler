"""Trace file IO helpers."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Iterable

from agentserve_profiler.schema import TraceEvent


TRACE_FILENAME = "trace.jsonl"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def load_trace(path_or_run_dir: str | Path) -> list[TraceEvent]:
    path = Path(path_or_run_dir)
    if path.is_dir():
        path = path / TRACE_FILENAME
    return [TraceEvent.from_dict(row) for row in read_jsonl(path)]


class TraceWriter:
    """Thread-safe JSONL writer used by the proxy."""

    def __init__(self, run_dir: str | Path, *, filename: str = TRACE_FILENAME) -> None:
        self.run_dir = Path(run_dir)
        self.path = self.run_dir / filename
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def write(self, event: TraceEvent) -> None:
        with self._lock:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(event.to_dict(), ensure_ascii=False, default=str) + "\n")

    def write_many(self, events: Iterable[TraceEvent]) -> None:
        with self._lock:
            with self.path.open("a", encoding="utf-8") as handle:
                for event in events:
                    handle.write(json.dumps(event.to_dict(), ensure_ascii=False, default=str) + "\n")


def percentile(values: Iterable[float], pct: float) -> float | None:
    clean = sorted(float(value) for value in values if value is not None)
    if not clean:
        return None
    if len(clean) == 1:
        return clean[0]
    rank = (len(clean) - 1) * (pct / 100.0)
    lower = int(rank)
    upper = min(lower + 1, len(clean) - 1)
    weight = rank - lower
    return clean[lower] * (1.0 - weight) + clean[upper] * weight

