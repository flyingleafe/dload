"""Ambient I/O policy: read budgets, offline mode and byte accounting.

    with read_budget("64MB") as budget:
        ...
    budget.stats.remote_bytes, budget.stats.remote_requests

Remotes report here rather than taking policy arguments, so a limit set
around any piece of code covers every read it causes. Policies nest: a read
counts against every enclosing budget, and the tightest one wins.

The policy lives in a `ContextVar`, which threads do not inherit. Code that
hands work to a pool wraps the callable in `propagate`. Policies never cross
into other processes: a forked worker gets an independent copy of the
counters and a spawned one starts with no policy.
"""

from __future__ import annotations

import functools
import os
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field

from .config import format_size, parse_size
from .errors import RemoteError


class OfflineError(RemoteError):
    """A remote operation was attempted inside `offline()`."""


class ReadBudgetExceeded(RemoteError):
    """A read would take an enclosing `read_budget` past its limit."""


@dataclass
class IOStats:
    """`remote_bytes` counts object payload, not HTTP headers or listings.
    `remote_requests` counts attempts, so a retried request counts twice."""

    remote_bytes: int = 0
    remote_requests: int = 0
    local_bytes: int = 0


@dataclass(eq=False)
class ReadBudget:
    max_bytes: int | None
    stats: IOStats = field(default_factory=IOStats)


_budgets: ContextVar[tuple[ReadBudget, ...]] = ContextVar("dload_budgets", default=())
_offline: ContextVar[bool] = ContextVar("dload_offline", default=False)

# One lock for all budgets: a charge must be all-or-nothing across nested ones.
_lock = threading.Lock()


def _reset_lock() -> None:
    global _lock
    _lock = threading.Lock()


if hasattr(os, "register_at_fork"):
    # Another thread may hold the lock at the moment of the fork.
    os.register_at_fork(after_in_child=_reset_lock)


@contextmanager
def read_budget(max_bytes: int | str) -> Iterator[ReadBudget]:
    """Limit remote bytes read in the block to `max_bytes` (an int or a size
    like "64MB"; "unlimited" only measures). Local reads are counted but not
    limited. A read that would not fit raises ReadBudgetExceeded before its
    payload is transferred."""
    limit = parse_size(max_bytes) if isinstance(max_bytes, str) else max_bytes
    if limit is not None and limit < 0:
        raise ValueError(f"max_bytes must be non-negative, got {limit}")
    budget = ReadBudget(limit)
    token = _budgets.set((*_budgets.get(), budget))
    try:
        yield budget
    finally:
        _budgets.reset(token)


@contextmanager
def offline() -> Iterator[None]:
    """Make every remote operation in the block raise OfflineError."""
    token = _offline.set(True)
    try:
        yield
    finally:
        _offline.reset(token)


def is_offline() -> bool:
    return _offline.get()


def require_online() -> None:
    if _offline.get():
        raise OfflineError("remote access attempted in offline mode")


def charge(n: int, *, remote: bool = True) -> None:
    """Record `n` bytes read. Remote reads charge *before* transferring, so
    concurrent readers cannot jointly overshoot a budget; on
    ReadBudgetExceeded nothing is recorded."""
    if n < 0:
        raise ValueError(f"cannot charge {n} bytes")
    if remote:
        require_online()
    budgets = _budgets.get()
    if not budgets:
        return
    with _lock:
        if not remote:
            for b in budgets:
                b.stats.local_bytes += n
            return
        for b in budgets:
            if b.max_bytes is not None and b.stats.remote_bytes + n > b.max_bytes:
                raise ReadBudgetExceeded(
                    f"reading {format_size(n)} would exceed the read budget: "
                    f"{format_size(b.stats.remote_bytes)} of "
                    f"{format_size(b.max_bytes)} already used"
                )
        for b in budgets:
            b.stats.remote_bytes += n


def refund(n: int) -> None:
    """Return remote bytes that were charged but never transferred."""
    budgets = _budgets.get()
    if not n or not budgets:
        return
    with _lock:
        for b in budgets:
            b.stats.remote_bytes -= n


def charge_request() -> None:
    """Record one remote request; raises OfflineError when offline."""
    require_online()
    budgets = _budgets.get()
    if not budgets:
        return
    with _lock:
        for b in budgets:
            b.stats.remote_requests += 1


def propagate[**P, T](fn: Callable[P, T]) -> Callable[P, T]:
    """Bind the caller's current policy to `fn`, for running it in another
    thread: `pool.submit(propagate(fn), ...)`. The result may run in many
    threads at once."""
    budgets, is_off = _budgets.get(), _offline.get()
    if not budgets and not is_off:
        return fn

    @functools.wraps(fn)
    def bound(*args: P.args, **kwargs: P.kwargs) -> T:
        budgets_token = _budgets.set(budgets)
        offline_token = _offline.set(is_off)
        try:
            return fn(*args, **kwargs)
        finally:
            _offline.reset(offline_token)
            _budgets.reset(budgets_token)

    return bound
