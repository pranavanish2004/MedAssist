"""Runtime metrics for the RAG evaluation dashboard.

Every value shown in the dashboard comes from this recorder: real latencies measured with
``time.perf_counter``, real retrieval scores, real citation metadata. Nothing is simulated.
"""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

logger = logging.getLogger(__name__)

MAX_RECORDS = 200


@dataclass
class QueryMetric:
    """One answered (or refused) query."""

    timestamp: str
    task: str
    question: str
    retrieval_ms: float
    generation_ms: float
    passages: int
    supporting_passages: int
    best_similarity: float
    grounded: bool
    mode: str
    model: str
    sources: list[str] = field(default_factory=list)

    @property
    def total_ms(self) -> float:
        return self.retrieval_ms + self.generation_ms


def _percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(fraction * (len(ordered) - 1))))
    return ordered[index]


class MetricsRecorder:
    """Thread-safe, JSON-persisted metrics store."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()

    # ------------------------------------------------------------- persistence
    def _read(self) -> dict[str, Any]:
        if not self.path.exists():
            return {"queries": [], "total_queries": 0, "grounded_queries": 0}
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("unexpected metrics payload")
            payload.setdefault("queries", [])
            payload.setdefault("total_queries", len(payload["queries"]))
            payload.setdefault("grounded_queries", 0)
            return payload
        except (json.JSONDecodeError, OSError, ValueError) as exc:
            logger.warning("Could not read metrics file (%s); starting fresh.", exc)
            return {"queries": [], "total_queries": 0, "grounded_queries": 0}

    def _write(self, payload: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    # ------------------------------------------------------------------ record
    def record(self, metric: QueryMetric) -> None:
        with self._lock:
            payload = self._read()
            queries: list[dict[str, Any]] = payload["queries"]
            queries.append(asdict(metric))
            payload["queries"] = queries[-MAX_RECORDS:]
            payload["total_queries"] = int(payload.get("total_queries", 0)) + 1
            if metric.grounded:
                payload["grounded_queries"] = int(payload.get("grounded_queries", 0)) + 1
            try:
                self._write(payload)
            except OSError as exc:
                logger.warning("Could not persist metrics: %s", exc)

    def records(self, limit: int | None = None) -> list[dict[str, Any]]:
        with self._lock:
            queries = list(self._read()["queries"])
        queries.reverse()  # newest first
        return queries[:limit] if limit else queries

    def clear(self) -> None:
        with self._lock:
            self._write({"queries": [], "total_queries": 0, "grounded_queries": 0})

    # ---------------------------------------------------------------- snapshot
    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            payload = self._read()
        queries: list[dict[str, Any]] = payload["queries"]
        total_queries = int(payload.get("total_queries", len(queries)))
        grounded_total = int(payload.get("grounded_queries", 0))

        retrieval = [float(q.get("retrieval_ms", 0.0)) for q in queries]
        generation = [float(q.get("generation_ms", 0.0)) for q in queries if q.get("generation_ms")]
        similarities = [float(q.get("best_similarity", 0.0)) for q in queries]
        tasks: dict[str, int] = {}
        for query in queries:
            tasks[str(query.get("task", "qa"))] = tasks.get(str(query.get("task", "qa")), 0) + 1

        insufficient = sum(1 for query in queries if not query.get("grounded"))
        return {
            "total_queries": total_queries,
            "recorded_queries": len(queries),
            "grounded_queries": grounded_total,
            "insufficient_answers": insufficient,
            "grounding_rate": (grounded_total / total_queries) if total_queries else 0.0,
            "avg_retrieval_ms": sum(retrieval) / len(retrieval) if retrieval else 0.0,
            "p95_retrieval_ms": _percentile(retrieval, 0.95),
            "avg_generation_ms": sum(generation) / len(generation) if generation else 0.0,
            "p95_generation_ms": _percentile(generation, 0.95),
            "avg_best_similarity": sum(similarities) / len(similarities) if similarities else 0.0,
            "tasks": tasks,
            "recent": list(reversed(queries[-20:])),
        }


def aggregate_sources(records: Iterable[dict[str, Any]], limit: int = 10) -> list[dict[str, Any]]:
    """Count cited documents/pages across recent queries (for the dashboard)."""
    counts: dict[str, int] = {}
    for record in records:
        for source in record.get("sources", []) or []:
            counts[str(source)] = counts.get(str(source), 0) + 1
    ordered = sorted(counts.items(), key=lambda item: item[1], reverse=True)[:limit]
    return [{"source": source, "count": count} for source, count in ordered]


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
