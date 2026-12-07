"""Tracing, metrics and the FastAPI hooks for CodeSense (owner: Jyoti)."""

from .tracing import (
    REGISTRY,
    Span,
    Tracer,
    current_span,
    current_trace_id,
    format_trace_tree,
    get_tracer,
    set_tracer,
)


def install_observability(app, dependencies=None):
    """Mount tracing middleware and the observability routes on a FastAPI app (lazy: FastAPI stays optional)."""
    from .api import install

    return install(app, dependencies)


__all__ = ["REGISTRY", "Span", "Tracer", "current_span", "current_trace_id", "format_trace_tree", "get_tracer",
           "install_observability", "set_tracer"]
