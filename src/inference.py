"""Request-local CPU inference reuse and instrumentation."""

from collections import Counter
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import wraps


@dataclass
class InferenceRun:
    counts: Counter = field(default_factory=Counter)
    exact: dict = field(default_factory=dict)


active_run: ContextVar[InferenceRun | None] = ContextVar("inference_run", default=None)


def record(name: str, count: int = 1) -> None:
    run = active_run.get()
    if run is not None:
        run.counts[name] += count


def reuse(name, key, compute):
    run = active_run.get()
    if run is None:
        return compute()
    cache_key = (name, key)
    if cache_key in run.exact:
        record(f"{name}_reused")
        return run.exact[cache_key]
    value = compute()
    run.exact[cache_key] = value
    return value


def count_load(name):
    def decorate(function):
        @wraps(function)
        def load(*args, **kwargs):
            record(name)
            return function(*args, **kwargs)
        return load
    return decorate
