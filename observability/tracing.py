"""Tracing and metrics with no required dependencies.

One trace per request, made of nested spans (query processing, retrieval, re-ranking, generation, guardrails,
LLM calls). The current span lives in a ContextVar, so spans opened anywhere in the same request nest
automatically, in sync or async code:

    from codesense.observability import get_tracer
    with get_tracer().span("retrieval.hybrid", query=q) as span:
        hits = search(q)
        span.set_attribute("n_hits", len(hits))

Finished spans go to an in-memory store (for GET /api/observability/traces/{id}, which the Streamlit trace view
reads), to traces/traces-YYYYMMDD.jsonl, and optionally to OpenTelemetry (CODESENSE_OTEL_ENABLED=true).
Metrics are kept in-process and rendered in Prometheus text format at GET /api/metrics.
"""

from __future__ import annotations

import functools
import inspect
import json
import logging
import math
import os
import threading
import time
import traceback
import uuid
from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

log = logging.getLogger("codesense.tracing")
_CURRENT: ContextVar[Optional["Span"]] = ContextVar("codesense_span", default=None)
MAX_CHARS = int(os.environ.get("CODESENSE_TRACE_MAX_CHARS", "4000"))
TRACE_CONTENT = os.environ.get("CODESENSE_TRACE_CONTENT", "true").lower() in {"1", "true", "yes"}


def _clean(value: Any, depth: int = 0) -> Any:
    """JSON-safe and bounded."""
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return value if len(value) <= MAX_CHARS else value[:MAX_CHARS] + f"...[+{len(value) - MAX_CHARS} chars]"
    if depth >= 4:
        return _clean(str(value), depth)
    if isinstance(value, dict):
        return {str(k): _clean(v, depth + 1) for k, v in list(value.items())[:100]}
    if isinstance(value, (list, tuple, set)):
        items = list(value)
        return [_clean(v, depth + 1) for v in items[:100]] + ([f"...[+{len(items) - 100}]"] if len(items) > 100 else [])
    if hasattr(value, "model_dump"):
        return _clean(value.model_dump(mode="json"), depth + 1)
    return _clean(str(value), depth)


@dataclass
class Span:
    name: str
    trace_id: str
    span_id: str
    parent_id: Optional[str] = None
    kind: str = "internal"
    start_time: float = field(default_factory=time.time)
    end_time: Optional[float] = None
    duration_ms: Optional[float] = None
    attributes: Dict[str, Any] = field(default_factory=dict)
    events: List[Dict[str, Any]] = field(default_factory=list)
    status: str = "ok"
    error: Optional[str] = None
    _t0: float = field(default_factory=time.perf_counter, repr=False)

    def set_attribute(self, key: str, value: Any) -> None:
        self.attributes[key] = _clean(value)

    def set_attributes(self, **attrs: Any) -> None:
        for k, v in attrs.items():
            self.set_attribute(k, v)

    def add_event(self, name: str, **attrs: Any) -> None:
        self.events.append({"name": name, "time": time.time(), "attributes": _clean(attrs)})

    def record_exception(self, exc: BaseException) -> None:
        self.status, self.error = "error", f"{type(exc).__name__}: {exc}"
        stack = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))[-2000:]
        self.add_event("exception", type=type(exc).__name__, message=str(exc), stack=stack)

    def end(self) -> None:
        if self.end_time is None:
            self.end_time = time.time()
            self.duration_ms = round((time.perf_counter() - self._t0) * 1000.0, 2)

    def to_dict(self) -> Dict[str, Any]:
        return {"trace_id": self.trace_id, "span_id": self.span_id, "parent_id": self.parent_id, "name": self.name,
                "kind": self.kind, "start_time": self.start_time,
                "start_iso": datetime.fromtimestamp(self.start_time, tz=timezone.utc).isoformat(),
                "end_time": self.end_time, "duration_ms": self.duration_ms, "status": self.status, "error": self.error,
                "attributes": self.attributes, "events": self.events}


class MemoryExporter:
    """Most recent traces in memory, for the traces endpoint and the UI."""

    def __init__(self, max_traces: int = 300) -> None:
        self.max_traces = max_traces
        self._traces: "OrderedDict[str, List[dict]]" = OrderedDict()
        self._lock = threading.Lock()

    def on_start(self, span: Span) -> None:
        pass

    def on_end(self, span: Span) -> None:
        with self._lock:
            self._traces.setdefault(span.trace_id, []).append(span.to_dict())
            self._traces.move_to_end(span.trace_id)
            while len(self._traces) > self.max_traces:
                self._traces.popitem(last=False)

    def get_trace(self, trace_id: str) -> Optional[List[dict]]:
        with self._lock:
            spans = self._traces.get(trace_id)
            return sorted(spans, key=lambda s: s["start_time"]) if spans else None

    def list_traces(self, limit: int = 20) -> List[dict]:
        with self._lock:
            items = list(self._traces.items())[-limit:]
        return [summarize_trace(tid, spans) for tid, spans in reversed(items)]


class JsonlExporter:
    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)
        self._lock = threading.Lock()

    def on_start(self, span: Span) -> None:
        pass

    def on_end(self, span: Span) -> None:
        day = datetime.now(timezone.utc).strftime("%Y%m%d")
        try:
            with self._lock:
                self.directory.mkdir(parents=True, exist_ok=True)
                with open(self.directory / f"traces-{day}.jsonl", "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(span.to_dict(), ensure_ascii=False, default=str) + "\n")
        except OSError as exc:  # a full disk must never break a request
            log.warning("trace export failed: %s", exc)


class OTelBridge:
    """Mirror spans to OpenTelemetry (Jaeger, Phoenix, Langfuse, Tempo). Needs opentelemetry-sdk."""

    def __init__(self, span_exporter: Any = None) -> None:
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter, SimpleSpanProcessor

        provider = TracerProvider(resource=Resource.create({"service.name": "codesense"}))
        if span_exporter is not None:
            provider.add_span_processor(SimpleSpanProcessor(span_exporter))
        elif os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT"):
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

            provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
        else:
            provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))
        self._tracer = provider.get_tracer("codesense")
        self._live: Dict[str, Any] = {}

    def on_start(self, span: Span) -> None:
        from opentelemetry import trace as ot

        parent = self._live.get(span.parent_id) if span.parent_id else None
        ctx = ot.set_span_in_context(parent) if parent is not None else None
        self._live[span.span_id] = self._tracer.start_span(span.name, context=ctx, start_time=int(span.start_time * 1e9))

    def on_end(self, span: Span) -> None:
        from opentelemetry.trace import Status, StatusCode

        otel = self._live.pop(span.span_id, None)
        if otel is None:
            return
        otel.set_attribute("codesense.trace_id", span.trace_id)
        for k, v in span.attributes.items():
            otel.set_attribute(k, v if isinstance(v, (str, bool, int, float)) else json.dumps(v, default=str)[:MAX_CHARS])
        if span.status == "error":
            otel.set_status(Status(StatusCode.ERROR, span.error or ""))
        otel.end(end_time=int((span.end_time or time.time()) * 1e9))


class Tracer:
    def __init__(self, exporters: Optional[List[Any]] = None, memory: Optional[MemoryExporter] = None) -> None:
        self.memory = memory or MemoryExporter()
        self.exporters = [self.memory] + list(exporters or [])

    @contextmanager
    def span(self, name: str, kind: str = "internal", new_trace: bool = False, **attributes: Any) -> Iterator[Span]:
        parent = None if new_trace else _CURRENT.get()
        span = Span(name=name, trace_id=parent.trace_id if parent else uuid.uuid4().hex,
                    span_id=uuid.uuid4().hex[:16], parent_id=parent.span_id if parent else None, kind=kind)
        span.set_attributes(**attributes)
        self._notify("on_start", span)
        token = _CURRENT.set(span)
        try:
            yield span
        except BaseException as exc:
            span.record_exception(exc)
            raise
        finally:
            try:
                _CURRENT.reset(token)
            except ValueError:
                _CURRENT.set(parent)
            span.end()
            self._notify("on_end", span)

    def trace(self, name: str, **attributes: Any):
        return self.span(name, kind="server", new_trace=True, **attributes)

    def traced(self, name: Optional[str] = None) -> Callable:
        def deco(fn: Callable) -> Callable:
            span_name = name or f"{fn.__module__}.{fn.__qualname__}"
            if inspect.iscoroutinefunction(fn):
                @functools.wraps(fn)
                async def awrap(*a: Any, **kw: Any) -> Any:
                    with self.span(span_name):
                        return await fn(*a, **kw)
                return awrap

            @functools.wraps(fn)
            def wrap(*a: Any, **kw: Any) -> Any:
                with self.span(span_name):
                    return fn(*a, **kw)
            return wrap
        return deco

    def _notify(self, hook: str, span: Span) -> None:
        for exporter in self.exporters:
            try:
                getattr(exporter, hook)(span)
            except Exception as exc:  # an exporter must never break the request
                log.warning("exporter %s failed: %s", type(exporter).__name__, exc)


def current_span() -> Optional[Span]:
    return _CURRENT.get()


def current_trace_id() -> Optional[str]:
    span = _CURRENT.get()
    return span.trace_id if span else None


def summarize_trace(trace_id: str, spans: List[dict]) -> dict:
    root = min([s for s in spans if not s.get("parent_id")] or spans, key=lambda s: s["start_time"])
    llm = [s for s in spans if s["name"].startswith("llm.")]
    return {"trace_id": trace_id, "name": root["name"], "start_iso": root.get("start_iso"),
            "duration_ms": root.get("duration_ms"), "status": "error" if any(s["status"] == "error" for s in spans) else "ok",
            "span_count": len(spans), "llm_calls": len(llm),
            "prompt_tokens": int(sum(s["attributes"].get("llm.prompt_tokens") or 0 for s in llm)),
            "completion_tokens": int(sum(s["attributes"].get("llm.completion_tokens") or 0 for s in llm))}


def format_trace_tree(spans: List[dict]) -> str:
    ids = {s["span_id"] for s in spans}
    children: Dict[Optional[str], List[dict]] = {}
    for s in sorted(spans, key=lambda s: s["start_time"]):
        children.setdefault(s.get("parent_id") if s.get("parent_id") in ids else None, []).append(s)
    lines: List[str] = []

    def walk(parent: Optional[str], depth: int) -> None:
        for s in children.get(parent, []):
            a = s["attributes"]
            extra = f" model={a['llm.model']} tokens={a.get('llm.prompt_tokens')}+{a.get('llm.completion_tokens')}" if "llm.model" in a else ""
            err = f" ERROR {s.get('error')}" if s["status"] == "error" else ""
            lines.append(f"{'  ' * depth}- {s['name']}  {s.get('duration_ms')} ms{extra}{err}")
            walk(s["span_id"], depth + 1)

    walk(None, 0)
    return "\n".join(lines)


_TRACER: Optional[Tracer] = None


def get_tracer() -> Tracer:
    global _TRACER
    if _TRACER is None:
        exporters: List[Any] = []
        trace_dir = os.environ.get("CODESENSE_TRACE_DIR", "traces")
        if trace_dir:
            exporters.append(JsonlExporter(trace_dir))
        if os.environ.get("CODESENSE_OTEL_ENABLED", "").lower() in {"1", "true", "yes"}:
            try:
                exporters.append(OTelBridge())
            except ImportError:
                log.warning("CODESENSE_OTEL_ENABLED but opentelemetry-sdk is not installed")
        _TRACER = Tracer(exporters)
    return _TRACER


def set_tracer(tracer: Tracer) -> None:
    global _TRACER
    _TRACER = tracer


# --------------------------------------------------------------------------------------------- metrics

class Counter:
    kind = "counter"

    def __init__(self, name: str, help_text: str, labels: Sequence[str] = ()) -> None:
        self.name, self.help, self.labels = name, help_text, tuple(labels)
        self.values: Dict[Tuple[str, ...], float] = {}
        self._lock = threading.Lock()

    def inc(self, amount: float = 1.0, **labels: Any) -> None:
        key = tuple(str(labels.get(n, "")) for n in self.labels)
        with self._lock:
            self.values[key] = self.values.get(key, 0.0) + amount

    def render(self) -> List[str]:
        return [f"{self.name}{_labels(self.labels, k)} {v:g}" for k, v in sorted(self.values.items())]

    def snapshot(self) -> List[dict]:
        return [{"labels": dict(zip(self.labels, k)), "value": v} for k, v in sorted(self.values.items())]


class Histogram:
    kind = "histogram"

    def __init__(self, name: str, help_text: str, labels: Sequence[str] = (),
                 buckets: Sequence[float] = (0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 32, 64, 128)) -> None:
        self.name, self.help, self.labels, self.buckets = name, help_text, tuple(labels), tuple(buckets)
        self.samples: Dict[Tuple[str, ...], List[float]] = {}
        self._lock = threading.Lock()

    def observe(self, value: float, **labels: Any) -> None:
        key = tuple(str(labels.get(n, "")) for n in self.labels)
        with self._lock:
            s = self.samples.setdefault(key, [])
            s.append(value)
            if len(s) > 5000:
                del s[:1000]

    def render(self) -> List[str]:
        out = []
        for key, s in sorted(self.samples.items()):
            for b in self.buckets:
                out.append(f"{self.name}_bucket{_labels(self.labels + ('le',), key + (f'{b:g}',))} {sum(1 for x in s if x <= b)}")
            out.append(f"{self.name}_bucket{_labels(self.labels + ('le',), key + ('+Inf',))} {len(s)}")
            out += [f"{self.name}_sum{_labels(self.labels, key)} {sum(s):g}", f"{self.name}_count{_labels(self.labels, key)} {len(s)}"]
        return out

    def snapshot(self) -> List[dict]:
        out = []
        for key, s in sorted(self.samples.items()):
            v = sorted(s)
            out.append({"labels": dict(zip(self.labels, key)), "count": len(v), "mean": sum(v) / len(v),
                        "p50": _pct(v, 50), "p95": _pct(v, 95)})
        return out


def _labels(names: Sequence[str], values: Sequence[str]) -> str:
    if not names:
        return ""
    esc = [str(v).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n") for v in values]
    return "{" + ",".join(f'{n}="{v}"' for n, v in zip(names, esc)) + "}"


def _pct(sorted_values: List[float], p: float) -> Optional[float]:
    if not sorted_values:
        return None
    k = (len(sorted_values) - 1) * p / 100
    lo, hi = math.floor(k), math.ceil(k)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (k - lo)


class Registry:
    def __init__(self) -> None:
        self.metrics: Dict[str, Any] = {}

    def add(self, metric: Any) -> Any:
        return self.metrics.setdefault(metric.name, metric)

    def render_prometheus(self) -> str:
        lines = []
        for m in self.metrics.values():
            lines += [f"# HELP {m.name} {m.help}", f"# TYPE {m.name} {m.kind}"] + m.render()
        return "\n".join(lines) + "\n"

    def snapshot(self) -> Dict[str, List[dict]]:
        return {n: m.snapshot() for n, m in self.metrics.items()}


REGISTRY = Registry()
LLM_REQUESTS = REGISTRY.add(Counter("codesense_llm_requests_total", "LLM calls", ["model", "role", "status"]))
LLM_TOKENS = REGISTRY.add(Counter("codesense_llm_tokens_total", "LLM tokens", ["model", "role", "type"]))
LLM_LATENCY = REGISTRY.add(Histogram("codesense_llm_latency_seconds", "LLM call latency", ["model", "role"]))
STAGE_LATENCY = REGISTRY.add(Histogram("codesense_stage_seconds", "Pipeline stage latency", ["stage"]))
ANSWERS = REGISTRY.add(Counter("codesense_answers_total", "Answers by task and outcome", ["task", "outcome"]))
CITATIONS = REGISTRY.add(Counter("codesense_citations_total", "Citations by validity", ["valid"]))
CONFLICTS = REGISTRY.add(Counter("codesense_conflicts_total", "Conflicts reported", ["kind"]))
GUARDRAIL_FINDINGS = REGISTRY.add(Counter("codesense_guardrail_findings_total", "Guardrail findings", ["stage", "rule", "severity"]))
HTTP_REQUESTS = REGISTRY.add(Counter("codesense_http_requests_total", "HTTP requests", ["method", "route", "status"]))
HTTP_LATENCY = REGISTRY.add(Histogram("codesense_http_request_seconds", "HTTP latency", ["method", "route"]))
