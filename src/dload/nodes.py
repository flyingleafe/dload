"""The pipeline node DAG.

Node classes come in three layers: (0) planner-aware nodes that cannot be
stream combinators — `SourceNode` (shard-backed, worker-sharded) and
`ShuffleNode` (shard visit order + feasibility), plus `RepeatNode`
(re-opens its child per cycle) and `MixNode` (reactive re-weighting when a
stream dries up); (1) the fundamental core — `TransformNode` (the n-ary
`fn(*iters) -> iterator` substrate) and `IterableSourceNode`
(non-shard leaf), plus `RandomNode` (randomness as a stream); (2) the
combinators built over them in `pipeline.py` (`map`, `filter`, `batch`,
`take`, `concat`, `window`, `choice`, `maybe`, `star_map`, `zip`).

Nodes receive everything they need at iteration time through a `_Ctx`
(directives, executor pool, epoch, worker identity) — see `pipeline.py`.
"""

from __future__ import annotations

import itertools
import random
from collections import OrderedDict, deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from .pack import PackReader, Sample

if TYPE_CHECKING:
    from concurrent.futures import Future

    from .cache import PinnedShard
    from .manifest import ShardInfo
    from .pipeline import _Ctx
    from .repo import Dataset

_MAX_OPEN_READERS = 64


class Node:
    children: tuple["Node", ...] = ()
    seed: int | None = None  # set by stochastic nodes; read by _Ctx.rng_for

    def iterate(self, ctx: "_Ctx") -> Iterator[Any]:
        raise NotImplementedError


@dataclass(frozen=True)
class _Directive:
    """Planner's instruction to one source for one iteration."""

    order: str  # "sequential" | "shuffled" | "global"
    rng: random.Random | None  # shard/sample order rng (same across workers)


class SourceNode(Node):
    def __init__(self, dataset: "Dataset", prefetch: int = 3) -> None:
        self.dataset = dataset
        self.prefetch = max(2, prefetch)

    def iterate(self, ctx: "_Ctx") -> Iterator[Sample]:
        d = ctx.directives[self]
        shards = list(self.dataset.manifest.shards)
        if d.order == "global":
            # Workers split the *sample* permutation, not the shard list —
            # slicing shards first would degrade the promised whole-dataset
            # permutation into per-worker permutations of disjoint subsets.
            yield from self._iterate_global(ctx, shards, d)
        else:
            if d.order == "shuffled":
                assert d.rng is not None
                d.rng.shuffle(shards)
            yield from self._iterate_windowed(
                ctx, shards[ctx.worker :: ctx.num_workers], d
            )

    def _iterate_windowed(
        self, ctx: "_Ctx", shards: list["ShardInfo"], d: _Directive
    ) -> Iterator[Sample]:
        repo = self.dataset.repo
        pending: deque[Future[PinnedShard]] = deque()
        idx = 0
        try:
            while idx < len(shards) or pending:
                while idx < len(shards) and len(pending) < self.prefetch:
                    pending.append(ctx.pool.submit(repo.open_shard, shards[idx]))
                    idx += 1
                pinned = pending.popleft().result()
                try:
                    with PackReader(pinned.path) as reader:
                        order: Sequence[int] = range(len(reader))
                        if d.order == "shuffled":
                            assert d.rng is not None
                            order = d.rng.sample(range(len(reader)), len(reader))
                        for i in order:
                            yield reader.read(i)
                finally:
                    pinned.release()
        finally:
            for f in pending:
                if not f.cancel():
                    try:
                        f.result().release()
                    except Exception:
                        pass

    def _iterate_global(
        self, ctx: "_Ctx", shards: list["ShardInfo"], d: _Directive
    ) -> Iterator[Sample]:
        """True uniform permutation across the (locally materialized) dataset."""
        repo = self.dataset.repo
        assert d.rng is not None
        prefetches = [
            ctx.pool.submit(lambda s=s: repo.open_shard(s).release())
            for s in shards[ctx.worker :: ctx.num_workers]
        ]
        # The permutation is built over the whole dataset with the shared
        # (seed, epoch)-derived rng, so every worker computes the same one;
        # each then serves its stripe of it.
        order = [(si, j) for si, s in enumerate(shards) for j in range(s.num_samples)]
        d.rng.shuffle(order)
        order = order[ctx.worker :: ctx.num_workers]
        readers: OrderedDict[int, tuple[PackReader, PinnedShard]] = OrderedDict()
        try:
            for si, j in order:
                entry = readers.get(si)
                if entry is None:
                    pinned = repo.open_shard(shards[si])
                    entry = (PackReader(pinned.path), pinned)
                    readers[si] = entry
                    if len(readers) > _MAX_OPEN_READERS:
                        old_reader, old_pin = readers.popitem(last=False)[1]
                        old_reader.close()
                        old_pin.release()
                else:
                    readers.move_to_end(si)
                yield entry[0].read(j)
        finally:
            for reader, pinned in readers.values():
                reader.close()
                pinned.release()
            for f in prefetches:
                f.cancel()


class IterableSourceNode(Node):
    """Non-shard leaf: lifts any iterable (or iterable factory) into the DAG.

    Invisible to the planner — no shards, zero feasibility cost. By default
    the stream is REPLICATED in every DataLoader worker (each worker starts
    it from scratch), which is right for generative/control/random side
    streams and wrong for a primary dataset; `shard=True` gives each worker
    an interleaved `islice` of one logical stream instead.
    """

    def __init__(
        self, source: Callable[[], Iterable[Any]] | Iterable[Any], shard: bool
    ) -> None:
        self.source = source
        self.shard = shard

    def iterate(self, ctx: "_Ctx") -> Iterator[Any]:
        src = self.source() if callable(self.source) else self.source
        it = iter(src)
        if self.shard and ctx.num_workers > 1:
            yield from itertools.islice(it, ctx.worker, None, ctx.num_workers)
        else:
            yield from it


class RandomNode(Node):
    """Endless uniform floats in [0, 1) — randomness as a stream.

    Draws come from `ctx.rng_for(self)`, i.e. deterministic per
    (seed, epoch, worker, node position) — the same derivation `mix` and
    the shuffle buffer use. Per-worker divergence is intentional: this node
    never participates in shard-order derivation, which is the only flow
    that must stay worker-free.
    """

    def __init__(self, seed: int | None) -> None:
        self.seed = seed

    def iterate(self, ctx: "_Ctx") -> Iterator[float]:
        rng = ctx.rng_for(self)
        while True:
            yield rng.random()


class TransformNode(Node):
    """The universal n-ary combinator substrate: `fn(*child_iters) -> iterator`.

    Every derived operator (`map`, `filter`, `batch`, `scan`, `zip_with`,
    `select`, ...) is a thin wrapper over this node. Child generators are
    created eagerly (free — a generator does no work until first pulled)
    and closed here in one place, so `.close()` propagates through any
    combinator chain. `fn` must be picklable for DataLoader workers:
    module-level functions or `functools.partial` over them.
    """

    def __init__(
        self, children: Sequence[Node], fn: Callable[..., Iterator[Any]]
    ) -> None:
        self.children = tuple(children)
        self.fn = fn

    def iterate(self, ctx: "_Ctx") -> Iterator[Any]:
        iters = [c.iterate(ctx) for c in self.children]
        try:
            yield from self.fn(*iters)
        finally:
            for it in iters:
                it.close()  # type: ignore[attr-defined]


class ShuffleNode(Node):
    def __init__(
        self, child: Node, buffer_size: int, seed: int | None, full: bool
    ) -> None:
        self.children = (child,)
        self.buffer_size = buffer_size
        self.seed = seed
        self.full = full
        # Shard order must agree across DataLoader worker processes even
        # without a user seed, or slicing shards[worker::n] duplicates and
        # drops shards. Drawn once here, shipped to workers via pickling.
        self.auto_seed = random.getrandbits(63)

    @property
    def order_seed(self) -> int:
        return self.auto_seed if self.seed is None else self.seed

    def iterate(self, ctx: "_Ctx") -> Iterator[Any]:
        upstream = self.children[0].iterate(ctx)
        if self.full or self.buffer_size <= 1:
            yield from upstream
            return
        rng = ctx.rng_for(self)
        buf: list[Any] = []
        for item in upstream:
            if len(buf) < self.buffer_size:
                buf.append(item)
                continue
            i = rng.randrange(len(buf))
            buf[i], item = item, buf[i]
            yield item
        rng.shuffle(buf)
        yield from buf


class RepeatNode(Node):
    def __init__(self, child: Node, times: int | None) -> None:
        self.children = (child,)
        self.times = times

    def iterate(self, ctx: "_Ctx") -> Iterator[Any]:
        count = 0
        while self.times is None or count < self.times:
            yield from self.children[0].iterate(ctx)
            count += 1


class MixNode(Node):
    """Sample-level stochastic mixing of several streams."""

    def __init__(
        self,
        children: Sequence[Node],
        weights: Sequence[float] | None,
        seed: int | None,
        until: str,
    ) -> None:
        if until not in ("any", "all"):
            raise ValueError("until must be 'any' or 'all'")
        self.children = tuple(children)
        self.weights = (
            list(weights) if weights is not None else [1.0] * len(self.children)
        )
        if len(self.weights) != len(self.children):
            raise ValueError("weights must match the number of pipelines")
        self.seed = seed
        self.until = until

    def iterate(self, ctx: "_Ctx") -> Iterator[Any]:
        rng = ctx.rng_for(self)
        streams = [c.iterate(ctx) for c in self.children]
        alive = list(range(len(streams)))
        try:
            while alive:
                (k,) = rng.choices(alive, weights=[self.weights[i] for i in alive])
                try:
                    yield next(streams[k])
                except StopIteration:
                    if self.until == "any":
                        return
                    alive.remove(k)
        finally:
            for s in streams:
                s.close()  # type: ignore[attr-defined]
