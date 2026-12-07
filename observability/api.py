"""FastAPI integration: one trace per request, trace and metrics endpoints.

    from codesense.observability import install_observability
    install_observability(app, dependencies=[Depends(get_current_user)])

Adds an X-Trace-Id response header and:
  GET /api/observability/traces              recent traces (duration, LLM calls, tokens)
  GET /api/observability/traces/{trace_id}   all spans of one trace plus a text tree (for the Streamlit trace view)
  GET /api/observability/summary             metrics as JSON (p50 / p95 latency per stage, tokens, guardrails, conflicts)
  GET /api/metrics                           Prometheus text format
"""

from __future__ import annotations

import time
from typing import Any, Iterable, Optional

from .tracing import HTTP_LATENCY, HTTP_REQUESTS, REGISTRY, format_trace_tree, get_tracer

SKIP = ("/api/metrics", "/api/observability", "/docs", "/openapi.json", "/redoc")


def _route(scope: dict) -> str:
    path = getattr(scope.get("route"), "path", None)
    if path:
        return path
    return "unmatched" if scope.get("endpoint") is None else scope.get("path", "")


class TracingMiddleware:
    """Pure ASGI middleware, so the request span's ContextVar flows into the endpoint."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        if scope.get("type") != "http" or scope.get("path", "").startswith(SKIP):
            await self.app(scope, receive, send)
            return
        method, status, t0 = scope.get("method", "GET"), {"code": 500}, time.perf_counter()
        with get_tracer().span(f"{method} {scope.get('path')}", kind="server", new_trace=True) as span:
            async def send_wrapper(message: dict) -> None:
                if message.get("type") == "http.response.start":
                    status["code"] = int(message.get("status", 500))
                    message = {**message, "headers": list(message.get("headers") or []) + [(b"x-trace-id", span.trace_id.encode())]}
                await send(message)

            try:
                await self.app(scope, receive, send_wrapper)
            finally:
                route = _route(scope)
                span.name = f"{method} {route}"
                span.set_attributes(**{"http.route": route, "http.status_code": status["code"]})
                if status["code"] >= 500:
                    span.status = "error"
                HTTP_REQUESTS.inc(method=method, route=route, status=status["code"])
                HTTP_LATENCY.observe(time.perf_counter() - t0, method=method, route=route)


def install(app: Any, dependencies: Optional[Iterable[Any]] = None) -> None:
    from fastapi import APIRouter, HTTPException, Query
    from fastapi.responses import PlainTextResponse

    router = APIRouter(tags=["observability"], dependencies=list(dependencies or []))

    @router.get("/observability/traces")
    def traces(limit: int = Query(20, ge=1, le=200)) -> list:
        return get_tracer().memory.list_traces(limit)

    @router.get("/observability/traces/{trace_id}")
    def trace(trace_id: str) -> dict:
        spans = get_tracer().memory.get_trace(trace_id)
        if not spans:
            raise HTTPException(404, "trace not found (only recent traces are kept in memory; see traces/*.jsonl)")
        return {"trace_id": trace_id, "tree": format_trace_tree(spans), "spans": spans}

    @router.get("/observability/summary")
    def summary() -> dict:
        return REGISTRY.snapshot()

    @router.get("/metrics", response_class=PlainTextResponse)
    def metrics() -> str:
        return REGISTRY.render_prometheus()

    app.add_middleware(TracingMiddleware)
    app.include_router(router, prefix="/api")
