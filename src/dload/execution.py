"""Execution: running one worker's share of one epoch.

An `Execution` says which epoch to run and where in the job this process
sits. The job is divided into `world_size * lanes` *lanes*, each a serial
stream with its own share of every source and its own random draws; a worker
runs one lane, or several in turn. A lane depends only on the seeds, the
epoch and the number of lanes, never on timing or on the process it runs in.

A `Run` is a cursor over such a stream that can be saved and restored.
"""

from __future__ import annotations

import logging
import random
from collections.abc import Callable, Generator, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing
from dataclasses import asdict, dataclass, replace
from functools import cached_property
from typing import Any

from .errors import DloadError, InfeasiblePipelineError
from .fingerprint import stream_identity
from .io_policy import propagate
from .nodes import Node, derive_rng
from .planning import Graph, bind, feasibility, require_items

logger = logging.getLogger("dload")

_MAX_POOL_WORKERS = 32
_STATE_VERSION = 1


@dataclass(frozen=True)
class Execution:
    """One worker process of one rank in one epoch.

    `lanes` is the number of logical lanes per rank, by default one per
    worker. Fix it to make the data independent of the number of workers: any
    `num_workers` that divides `lanes` runs the same lanes, and a DataLoader
    that takes items from its workers in turn also delivers them in the same
    order until the first lane runs dry (throughout, if `steps` is set).
    Every lane holds its own prefetch window.

    `steps` is the exact number of items per rank and epoch, dealt evenly to
    the lanes. A lane with more items is cut off, one with fewer starts over.
    """

    epoch: int = 0
    rank: int = 0
    world_size: int = 1
    num_workers: int = 1
    worker: int = 0
    lanes: int | None = None
    steps: int | None = None

    def __post_init__(self) -> None:
        if not 0 <= self.rank < self.world_size:
            raise ValueError(f"rank {self.rank} outside world_size {self.world_size}")
        if not 0 <= self.worker < self.num_workers:
            raise ValueError(
                f"worker {self.worker} outside num_workers {self.num_workers}"
            )
        if self.lanes is not None and (self.lanes < 1 or self.lanes % self.num_workers):
            raise ValueError(
                f"lanes ({self.lanes}) must be a multiple of num_workers "
                f"({self.num_workers})"
            )
        if self.steps is not None and self.steps < 0:
            raise ValueError("steps must be >= 0")

    @property
    def num_lanes(self) -> int:
        """Lanes in the whole job."""
        return self.world_size * (self.lanes or self.num_workers)

    # Lanes are numbered across ranks first: when shards do not divide
    # evenly, the surplus is spread over ranks instead of going to rank 0.

    @property
    def rank_lanes(self) -> range:
        """The lanes of this rank."""
        return range(self.rank, self.num_lanes, self.world_size)

    @property
    def worker_lanes(self) -> range:
        """The lanes of this worker."""
        return self.rank_lanes[self.worker :: self.num_workers]

    def quota(self, lane: int) -> int:
        """Items `lane` contributes to `steps`."""
        assert self.steps is not None
        share, extra = divmod(self.steps, self.lanes or self.num_workers)
        return share + (lane // self.world_size < extra)


class _Ctx:
    """What nodes see of the lane they run in."""

    def __init__(self, graph: Graph, epoch: int, lane: int, num_lanes: int) -> None:
        self.directives = graph.directives(epoch)
        self.epoch = epoch
        self.lane = lane
        self.num_lanes = num_lanes
        self._ids = graph.ids
        slots = sum(source.prefetch for source in self.directives)
        self._pool = ThreadPoolExecutor(
            max_workers=min(max(8, slots), _MAX_POOL_WORKERS),
            thread_name_prefix="dload-prefetch",
        )

    def submit[T](self, fn: Callable[..., T], *args: Any) -> Future[T]:
        """Run `fn` in the background, under the caller's I/O policy."""
        return self._pool.submit(propagate(fn), *args)

    def rng_for(self, node: Node) -> random.Random:
        return derive_rng(node.rng_seed, self.epoch, self.lane, self._ids[node])

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)


def _run_lane(
    graph: Graph, execution: Execution, lane: int
) -> Generator[Any, None, None]:
    ctx = _Ctx(graph, execution.epoch, lane, execution.num_lanes)
    try:
        yield from graph.root.iterate(ctx)
    finally:
        ctx.close()


def _run_quota(
    graph: Graph, execution: Execution, lane: int
) -> Generator[Any, None, None]:
    """Exactly `execution.quota(lane)` items, starting over as needed."""
    left = execution.quota(lane)
    while left:
        before = left
        with closing(_run_lane(graph, execution, lane)) as items:
            for item in items:
                yield item
                left -= 1
                if not left:
                    return
        if left == before:
            raise DloadError(
                f"lane {lane} of {execution.num_lanes} produced no items and cannot "
                f"fill its share of steps={execution.steps}"
            )


def _take_turns(
    streams: list[Generator[Any, None, None]],
) -> Generator[Any, None, None]:
    try:
        active = streams
        while active:
            alive = []
            for stream in active:
                try:
                    item = next(stream)
                except StopIteration:
                    continue
                alive.append(stream)
                yield item
            active = alive
    finally:
        for stream in streams:
            stream.close()


def start(node: Node, execution: Execution) -> Generator[Any, None, None]:
    """Check feasibility now, before any data moves; stream when iterated."""
    graph = bind(node)
    report, footprints = feasibility(graph, execution)
    if not report.ok:
        raise InfeasiblePipelineError(
            "pipeline cannot run on this machine:\n" + report.message
        )
    logger.debug("pipeline plan (%s):\n%s", execution, report.message)
    run = _run_lane
    if execution.steps is not None:
        require_items(graph, execution, [units for units, _ in footprints])
        run = _run_quota
    streams = [run(graph, execution, lane) for lane in execution.worker_lanes]
    return streams[0] if len(streams) == 1 else _take_turns(streams)


class Run(Iterator[Any]):
    """A restartable cursor over one worker's stream (`Pipeline.run()`).

    `state_dict()` is a small JSON-able dict: the execution, the number of
    items taken, and an identity of the pipeline. Restoring *replays*: the
    epoch restarts and the items already taken are recomputed and dropped, on
    the first `next()`. That gives exactly the remaining items, at the cost
    of reading and transforming everything before them again.

    Limits:
    - Replay is exact only if the pipeline is deterministic. Transforms and
      `from_iterable` sources that use global random state, the clock or a
      one-shot iterator are not, and this cannot be detected.
    - Lambdas, local functions and opaque arguments are identified by name or
      type only, so a changed one may go unnoticed.
    - The topology must match: a state belongs to one worker of one rank.
      Save one per worker; a job cannot resume with another number of workers.
    - The position counts items taken from *this* cursor. Items a DataLoader
      prefetched but has not delivered count as taken.
    """

    def __init__(self, node: Node, execution: Execution) -> None:
        self._node = node
        self._stream = start(node, execution)
        self.execution = execution
        self.position = 0
        self._replay = 0

    def __next__(self) -> Any:
        while self._replay:
            try:
                next(self._stream)
            except StopIteration:
                raise DloadError(
                    f"cannot resume at item {self.position}: the replayed stream is "
                    "shorter, so the pipeline is not deterministic"
                ) from None
            self._replay -= 1
        item = next(self._stream)
        self.position += 1
        return item

    def close(self) -> None:
        """Stop, and release cached shards."""
        self._stream.close()

    @cached_property
    def _identity(self) -> str:
        return stream_identity(self._node)

    def state_dict(self) -> dict[str, Any]:
        return {
            "version": _STATE_VERSION,
            "pipeline": self._identity,
            "execution": asdict(self.execution),
            "position": self.position,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Move to a saved position, in the epoch it was saved in. Raises
        ValueError if it was saved by another pipeline or topology."""
        if state["version"] != _STATE_VERSION:
            raise ValueError(f"unsupported cursor state version {state['version']!r}")
        position = state["position"]
        if type(position) is not int or position < 0:
            raise ValueError(f"invalid cursor position {position!r}")
        execution = Execution(**state["execution"])
        if execution != replace(self.execution, epoch=execution.epoch):
            raise ValueError(
                f"cursor state is for {execution}, which cannot resume as "
                f"{self.execution}"
            )
        if state["pipeline"] != self._identity:
            raise ValueError(
                "cursor state was saved by a different pipeline (source versions, "
                "operators, parameters or seeds differ; an unseeded pipeline is "
                "different each time it is built)"
            )
        stream = start(self._node, execution)
        self._stream.close()
        self._stream = stream
        self.execution = execution
        self.position = self._replay = position


__all__ = ["Execution", "Run"]
