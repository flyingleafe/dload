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
(directives, executor pool, epoch, lane identity) — see `execution.py`.
"""

from __future__ import annotations

import hashlib
import itertools
import math
import random
import threading
from array import array
from bisect import bisect_right
from collections import OrderedDict, deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import closing
from typing import TYPE_CHECKING, Any

from .pack import PackReader, Sample

if TYPE_CHECKING:
    from concurrent.futures import Future

    from .cache import PinnedShard
    from .dataset import Dataset
    from .execution import _Ctx
    from .manifest import ShardInfo

_MAX_OPEN_READERS = 64
_GLOBAL_DOWNLOADS = 8  # background downloads in flight for a global shuffle
_END = object()

ORDERS = ("sequential", "shuffled", "global")

Unit = tuple["ShardInfo", Sequence[int] | None]
"""A shard and the positions to read from it (None = all): what a source
schedules, prefetches and hands to lanes as a whole."""


def stable_seed(*parts: object) -> int:
    """64-bit seed hashed from the `repr` of `parts`."""
    return int.from_bytes(hashlib.sha256(repr(parts).encode()).digest()[:8], "big")


def derive_rng(seed: int | None, *salt: object) -> random.Random:
    """Deterministic child RNG from (seed, *salt); fresh entropy if seed is None."""
    if seed is None:
        return random.Random()
    return random.Random(stable_seed(seed, *salt))


class Node:
    children: tuple["Node", ...] = ()
    seed: int | None = None  # set by stochastic nodes; read by _Ctx.rng_for
    # Stands in for a missing seed. Drawn once at construction and pickled to
    # workers, so all of them agree and an epoch can be replayed.
    auto_seed: int | None = None

    @property
    def rng_seed(self) -> int | None:
        return self.auto_seed if self.seed is None else self.seed

    def iterate(self, ctx: "_Ctx") -> Iterator[Any]:
        raise NotImplementedError


class _Directive:
    """Planner's instruction to one occurrence of a source in one lane."""

    def __init__(self, order: str, seed: int | None = None, *salt: object) -> None:
        self.order = order
        self._key = (seed, *salt)
        self._rng = None if order == "sequential" else derive_rng(seed, *salt)
        self.cycle = 0

    def next_cycle(self, num_lanes: int) -> random.Random | None:
        """The order rng for the next pass over the source (`repeat` makes
        several). One lane just keeps drawing from the same rng. With more,
        each lane has drawn a different amount for its own shards by the end
        of a pass, so later passes restart from a common seed; otherwise the
        lanes would disagree on the shard order and drop or duplicate shards."""
        cycle, self.cycle = self.cycle, self.cycle + 1
        if cycle and num_lanes > 1 and self.order == "shuffled":
            return derive_rng(*self._key, "cycle", cycle)
        return self._rng


class _OpenShards:
    """LRU of open pack readers, each with the pin that keeps its file."""

    def __init__(self) -> None:
        self._open: OrderedDict[str, tuple[PackReader, PinnedShard]] = OrderedDict()

    def get(self, digest: str) -> PackReader | None:
        entry = self._open.get(digest)
        if entry is None:
            return None
        self._open.move_to_end(digest)
        return entry[0]

    def add(self, pinned: "PinnedShard") -> PackReader:
        try:
            reader = PackReader(pinned.path)
        except BaseException:
            pinned.release()
            raise
        self._open[pinned.digest] = (reader, pinned)
        return reader

    def trim(self, keep: int) -> None:
        while len(self._open) > keep:
            _, (reader, pinned) = self._open.popitem(last=False)
            reader.close()
            pinned.release()


class SourceNode(Node):
    """Shard-backed leaf, split across lanes.

    `order` is "sequential" (which a `.shuffle()` above may override, see
    `planning.bind`), "shuffled" (shard order and order within each shard) or
    "global" (one uniform permutation; the data must fit the cache). An
    explicit order depends only on the seed, the epoch and the data, not on
    the operators around the source.
    """

    order = "sequential"  # for pickles that predate the attribute
    fill_empty_lanes = False

    def __init__(
        self,
        dataset: "Dataset",
        prefetch: int = 3,
        order: str = "sequential",
        seed: int | None = None,
        fill_empty_lanes: bool = False,
    ) -> None:
        if order not in ORDERS:
            raise ValueError(f"order must be one of {ORDERS}, got {order!r}")
        if order == "sequential" and seed is not None:
            raise ValueError("seed has no effect with order='sequential'")
        self.dataset = dataset
        self.prefetch = max(2, prefetch)
        self.order = order
        self.seed = seed
        self.fill_empty_lanes = fill_empty_lanes
        if order != "sequential" and seed is None:
            self.auto_seed = random.getrandbits(63)

    def units(self, order: str, lanes: int = 1, *, offset: int = 0) -> list[Unit]:
        """Split undersharded pools before the common shuffle, never after striping."""
        units = self._units(order)
        if not self.fill_empty_lanes or order == "global" or len(units) >= lanes:
            return units
        # Keep each piece on one shard. Prefer splitting the largest piece;
        # only oversample when even a single row per lane is impossible.
        parts = [
            (s, range(s.num_samples) if pos is None else pos)
            for s, pos in units
            if s.num_samples
        ]
        if not parts:
            return []
        while len(parts) < lanes:
            i = max(range(len(parts)), key=lambda j: len(parts[j][1]))
            shard, rows = parts[i]
            if len(rows) == 1:
                n = len(parts)
                # Deal consecutive rows from a circular pool. Shuffling after
                # padding alone would always duplicate the same prefix.
                return [parts[(offset + j) % n] for j in range(lanes)]
            mid = len(rows) // 2
            parts[i : i + 1] = [(shard, rows[:mid]), (shard, rows[mid:])]
        return list(parts)

    def _units(self, order: str) -> list[Unit]:
        groups = list(self.dataset._groups())
        if order == "sequential" or self.dataset is self.dataset._base:
            return groups
        # The selection order is about to be destroyed anyway, so visit each
        # shard once even if the selection returns to it.
        merged: dict[str, tuple[ShardInfo, list[Sequence[int]]]] = {}
        for shard, positions in groups:
            if positions is None:
                positions = range(shard.num_samples)
            merged.setdefault(shard.digest, (shard, []))[1].append(positions)
        if len(merged) == len(groups):
            return groups
        return [
            (shard, tuple(itertools.chain.from_iterable(parts)))
            for shard, parts in merged.values()
        ]

    def revisits(self, units: list[Unit]) -> bool:
        """Whether a selection returns to a shard it has already left."""
        return self.dataset is not self.dataset._base and len(
            {shard.digest for shard, _ in units}
        ) < len(units)

    def iterate(self, ctx: "_Ctx") -> Iterator[Sample]:
        d = ctx.directives[self]
        offset = ctx.epoch + d.cycle * ctx.num_lanes
        rng = d.next_cycle(ctx.num_lanes)
        units = self.units(d.order, ctx.num_lanes, offset=offset)
        if d.order == "global":
            # Lanes split the *sample* permutation, not the shard list —
            # slicing shards first would degrade the promised whole-dataset
            # permutation into per-lane permutations of disjoint subsets.
            assert rng is not None
            yield from self._iterate_global(ctx, units, rng)
        else:
            if rng is not None:
                rng.shuffle(units)
            yield from self._iterate_windowed(
                ctx, units[ctx.lane :: ctx.num_lanes], rng
            )

    def _iterate_windowed(
        self, ctx: "_Ctx", units: list[Unit], rng: random.Random | None
    ) -> Iterator[Sample]:
        repo = self.dataset.repo
        fields = self.dataset._projection
        keep = self.prefetch if self.revisits(units) else 0
        readers = _OpenShards()
        pending: deque[Future[PinnedShard]] = deque()
        idx = 0
        try:
            while idx < len(units) or pending:
                while idx < len(units) and len(pending) < self.prefetch:
                    pending.append(ctx.submit(repo.open_shard, units[idx][0]))
                    idx += 1
                positions = units[idx - len(pending)][1]
                pinned = pending.popleft().result()
                reader = readers.get(pinned.digest)
                if reader is None:
                    reader = readers.add(pinned)
                else:
                    pinned.release()
                if positions is None:
                    positions = range(len(reader))
                if rng is not None:
                    positions = rng.sample(positions, len(positions))
                for i in positions:
                    yield reader.read(i, fields)
                readers.trim(keep)
        finally:
            readers.trim(0)
            for f in pending:
                if not f.cancel():
                    try:
                        f.result().release()
                    except Exception:
                        pass

    def _iterate_global(
        self, ctx: "_Ctx", units: list[Unit], rng: random.Random
    ) -> Iterator[Sample]:
        """True uniform permutation across the (locally materialized) data."""
        repo = self.dataset.repo
        fields = self.dataset._projection

        # Lanes warm the cache together, each downloading its own stripe. A
        # finished download queues the next one, which bounds what is in
        # flight and leaves the pool available to other sources.
        stripe = iter(units[ctx.lane :: ctx.num_lanes])
        stripe_lock = threading.Lock()
        stopped = threading.Event()

        def warm() -> None:
            with stripe_lock:
                unit = next(stripe, None)
            if unit is None or stopped.is_set():
                return
            repo.open_shard(unit[0]).release()
            if not stopped.is_set():
                try:
                    ctx.submit(warm)
                except RuntimeError:
                    pass  # The pool shut down in between.

        # Every lane draws the same permutation of the whole selection from
        # the shared rng and serves its own stripe. Flat machine integers:
        # this is the one structure that grows with the dataset.
        ends = list(
            itertools.accumulate(
                shard.num_samples if positions is None else len(positions)
                for shard, positions in units
            )
        )
        total = ends[-1] if ends else 0
        order = array("I" if total < 1 << 32 else "Q", range(total))
        rng.shuffle(order)
        if ctx.num_lanes > 1:
            order = order[ctx.lane :: ctx.num_lanes]

        readers = _OpenShards()
        try:
            for _ in range(_GLOBAL_DOWNLOADS):
                ctx.submit(warm)
            for flat in order:
                u = bisect_right(ends, flat)
                shard, positions = units[u]
                i = flat - (ends[u - 1] if u else 0)
                reader = readers.get(shard.digest)
                if reader is None:
                    readers.trim(_MAX_OPEN_READERS - 1)
                    reader = readers.add(repo.open_shard(shard))
                yield reader.read(i if positions is None else positions[i], fields)
        finally:
            stopped.set()
            readers.trim(0)


def _buffered[T](items: Iterator[T], size: int, rng: random.Random) -> Iterator[T]:
    buf = list(itertools.islice(items, size))
    for item in items:
        i = rng.randrange(size)
        buf[i], item = item, buf[i]
        yield item
    rng.shuffle(buf)
    yield from buf


class SampleSourceNode(SourceNode):
    """One logical sequence, striped before any payload I/O.

    Each pass is an independent standalone samples().shuffle() epoch. Its
    preorder ids are 0 (buffer) and 1 (source), regardless of the surrounding
    graph. Only offsets and shard ordinals enter the shuffle buffer.
    """

    def __init__(
        self,
        population: "Dataset",
        selected: "Dataset",
        prefetch: int,
        start_epoch: int | None,
        buffer_size: int | None = None,
        seed: int | None = None,
    ) -> None:
        order = "sequential" if buffer_size is None else "shuffled"
        super().__init__(selected, prefetch, order, seed)
        self.population = population
        self.start_epoch = start_epoch
        self.buffer_size = buffer_size
        self.keep = (
            None if len(selected) == len(population) else frozenset(selected._positions)
        )

    def positions(self, epoch: int) -> Iterator[tuple[int, int]]:
        groups = self.population._group_positions()
        if self.buffer_size is None:
            for shard, rows in groups:
                for pos in rows:
                    yield shard, pos
            return
        rng = derive_rng(self.rng_seed, epoch, 1)
        # A view can visit a shard more than once. Like SourceNode._units,
        # gather all its runs before permuting the shards.
        runs: dict[int, list[Sequence[int]]] = {}
        for shard, rows in groups:
            runs.setdefault(shard, []).append(rows)
        order = list(runs)
        rng.shuffle(order)

        def shuffled() -> Iterator[tuple[int, int]]:
            for shard in order:
                parts = runs[shard]
                rows = (
                    parts[0]
                    if len(parts) == 1
                    else tuple(itertools.chain.from_iterable(parts))
                )
                for pos in rng.sample(rows, len(rows)):
                    yield shard, pos

        if self.buffer_size <= 1:
            yield from shuffled()
        else:
            yield from _buffered(
                shuffled(), self.buffer_size, derive_rng(self.rng_seed, epoch, 0, 0)
            )

    def can_reach(self, lane: int, lanes: int) -> bool:
        """Can this lane reach a kept position across repeated passes?"""
        if not len(self.dataset):
            return False
        if self.buffer_size is not None or self.keep is None:
            return True
        n = len(self.population)
        step = math.gcd(n, lanes)
        return any(
            self.population._positions[i] in self.keep
            for i in range(lane % step, n, step)
        )

    def _stripe(
        self, ctx: "_Ctx", times: int | None
    ) -> Iterator[tuple["ShardInfo", int]]:
        if not self.can_reach(ctx.lane, ctx.num_lanes):
            return
        base = self.population._base
        epoch = ctx.epoch if self.start_epoch is None else self.start_epoch
        n = len(self.population)
        lane, lanes = ctx.lane, ctx.num_lanes
        passes = itertools.count() if times is None else range(times)
        for cycle in passes:
            if lane < n:
                refs = self.positions(epoch + cycle)
                for shard, pos in itertools.islice(refs, lane, None, lanes):
                    if self.keep is None or pos in self.keep:
                        start = base._ends[shard - 1] if shard else 0
                        yield base.shards[shard], pos - start
            lane = (lane - n) % lanes

    def iterate(self, ctx: "_Ctx") -> Iterator[Sample]:
        yield from self.passes(ctx, 1)

    def passes(self, ctx: "_Ctx", times: int | None) -> Iterator[Sample]:
        readers = _OpenShards()
        pending: dict[str, Future[PinnedShard]] = {}
        try:
            for batch in itertools.batched(self._stripe(ctx, times), self.prefetch):
                for shard, _ in batch:
                    digest = shard.digest
                    if digest not in pending and readers.get(digest) is None:
                        pending[digest] = ctx.submit(
                            self.dataset.repo.open_shard, shard
                        )
                for shard, pos in batch:
                    reader = readers.get(shard.digest)
                    if reader is None:
                        reader = readers.add(pending.pop(shard.digest).result())
                    yield reader.read(pos, self.dataset._projection)
                readers.trim(self.prefetch)
        finally:
            readers.trim(0)
            for future in pending.values():
                if not future.cancel():
                    try:
                        future.result().release()
                    except Exception:
                        pass


class IterableSourceNode(Node):
    """Non-shard leaf: lifts any iterable (or iterable factory) into the DAG.

    No shards, zero feasibility cost. By default the stream is REPLICATED in
    every lane, i.e. in every DataLoader worker of every rank (each starts it
    from scratch), which is right for generative/control/random side streams
    and wrong for a primary dataset; `shard=True` gives each lane an
    interleaved `islice` of one logical stream instead.
    """

    def __init__(
        self, source: Callable[[], Iterable[Any]] | Iterable[Any], shard: bool
    ) -> None:
        self.source = source
        self.shard = shard

    def iterate(self, ctx: "_Ctx") -> Iterator[Any]:
        src = self.source() if callable(self.source) else self.source
        it = iter(src)
        if self.shard and ctx.num_lanes > 1:
            yield from itertools.islice(it, ctx.lane, None, ctx.num_lanes)
        else:
            yield from it


class RandomNode(Node):
    """Endless uniform floats in [0, 1) — randomness as a stream.

    Draws come from `ctx.rng_for(self)`, i.e. deterministic per
    (seed, epoch, lane, node position) — the same derivation `mix` and
    the shuffle buffer use. Per-lane divergence is intentional: this node
    never participates in shard-order derivation, which is the only flow
    that must stay lane-free.
    """

    def __init__(self, seed: int | None) -> None:
        self.seed = seed
        if seed is None:
            self.auto_seed = random.getrandbits(63)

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
        self.auto_seed = random.getrandbits(63)

    def iterate(self, ctx: "_Ctx") -> Iterator[Any]:
        with closing(self.children[0].iterate(ctx)) as upstream:  # type: ignore[type-var]
            if self.full or self.buffer_size <= 1:
                yield from upstream
                return
            yield from _buffered(upstream, self.buffer_size, ctx.rng_for(self))


class RepeatNode(Node):
    """Re-opens its child per cycle. An endless repeat ends at the first
    cycle that yields nothing; it would otherwise spin forever."""

    def __init__(self, child: Node, times: int | None) -> None:
        self.children = (child,)
        self.times = times

    def iterate(self, ctx: "_Ctx") -> Iterator[Any]:
        child = self.children[0]
        if isinstance(child, SampleSourceNode):
            yield from child.passes(ctx, self.times)
            return
        count = 0
        while self.times is None or count < self.times:
            with closing(self.children[0].iterate(ctx)) as cycle:  # type: ignore[type-var]
                first = next(cycle, _END)
                if first is not _END:
                    yield first
                    yield from cycle
                elif self.times is None:
                    return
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
        if seed is None:
            self.auto_seed = random.getrandbits(63)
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
