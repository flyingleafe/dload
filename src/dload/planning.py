"""Planning: who orders each source, what must fit on disk, what to expect.

`bind` resolves a DAG into the form that is executed. `feasibility` is the
cheap check made before every iteration. `make_plan` is the full report
behind `Pipeline.plan`: it also looks into the cache, counts items and
collects risks. None of them reads from the remote.

Where a `.shuffle()` puts its randomness: besides its own buffer, a shuffle
shuffles the shards of every "sequential" source below it, provided every
operator in between only permutes its output when its input is permuted
(`Traits.reorderable`). Windows, batches, prefixes and pairings are made of
*neighbouring* items; reordering a source below them would change what the
items are, so there the shuffle is confined to its buffer.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Any, NamedTuple

from .config import format_size
from .errors import InfeasiblePipelineError
from .io_policy import is_offline
from .nodes import (
    IterableSourceNode,
    MixNode,
    Node,
    RandomNode,
    RepeatNode,
    SampleSourceNode,
    ShuffleNode,
    SourceNode,
    TransformNode,
    Unit,
    _Directive,
)

if TYPE_CHECKING:
    from .cache import ShardCache
    from .execution import Execution


class Cardinality(NamedTuple):
    """Bounds on an item count; `math.inf` as `max` means unknown or endless."""

    min: float
    max: float

    @property
    def exact(self) -> bool:
        return self.min == self.max

    def __str__(self) -> str:
        if self.exact:
            return "endless" if self.min == math.inf else str(self.min)
        if self.max == math.inf:
            return f"at least {self.min}" if self.min else "unknown"
        return f"{self.min} to {self.max}"


UNKNOWN = Cardinality(0, math.inf)


def total(counts: Sequence[Cardinality]) -> Cardinality:
    return Cardinality(sum(c.min for c in counts), sum(c.max for c in counts))


@dataclass(frozen=True)
class Traits:
    """What the planner may assume about a combinator body."""

    count: Callable[..., Cardinality]
    """Output count. Takes the arguments of the body, streams as counts."""
    reorderable: bool
    """Permuting the input permutes the output and changes nothing else."""


def traits(count: Callable[..., Cardinality], *, reorderable: bool = False) -> Any:
    """Declare the `Traits` of a combinator body, next to its definition."""

    def declare(fn: Callable[..., Any]) -> Callable[..., Any]:
        fn.__dload_traits__ = Traits(count, reorderable)  # type: ignore[attr-defined]
        return fn

    return declare


def _traits_of(node: TransformNode) -> tuple[Traits | None, tuple[Any, ...]]:
    fn, args = node.fn, ()
    if isinstance(fn, partial):
        fn, args = fn.func, fn.args
    return getattr(fn, "__dload_traits__", None), args


def _reorderable(node: Node) -> bool:
    if isinstance(node, TransformNode):
        found, _ = _traits_of(node)
        return found is not None and found.reorderable
    if isinstance(node, MixNode):
        return node.until == "all"  # "any" keeps a prefix of each stream
    return isinstance(node, RepeatNode)


def confined_to_buffer(shuffle: ShuffleNode) -> bool:
    """Whether some source below `shuffle` stays in storage order because an
    order-sensitive operator separates the two."""

    def blocked(node: Node, reached: bool) -> bool:
        if isinstance(node, SourceNode):
            return not reached and node.order == "sequential"
        if isinstance(node, ShuffleNode):
            return False
        reached = reached and _reorderable(node)
        return any(blocked(child, reached) for child in node.children)

    return blocked(shuffle.children[0], True)


# --------------------------------------------------------------------------
# binding


class Source(NamedTuple):
    """One occurrence of a source, with the shuffle that orders it, if any."""

    node: SourceNode
    shuffle: ShuffleNode | None

    @property
    def order(self) -> str:
        if self.shuffle is None:
            return self.node.order
        return "global" if self.shuffle.full else "shuffled"

    @property
    def seeded(self) -> bool:
        orderer = self.shuffle or self.node
        return self.order == "sequential" or orderer.seed is not None


@dataclass
class Graph:
    """An executable DAG: a tree in which every occurrence of a node that is
    used several times is its own object. Each then has its own position in
    its source, while they share the node id and so the random stream: one
    pipeline used twice is the same stream twice."""

    root: Node
    ids: dict[Node, int]
    sources: list[Source]

    def directives(self, epoch: int) -> dict[SourceNode, _Directive]:
        result = {}
        for source in self.sources:
            node, shuffle = source
            if shuffle is not None:
                seed, salt = shuffle.rng_seed, (epoch, self.ids[node])
            else:
                # No node id: an explicit order is the source's own.
                seed, salt = node.rng_seed, (epoch, "source", node.dataset.version)
            result[node] = _Directive(source.order, seed, *salt)
        return result


def bind(root: Node) -> Graph:
    """Resolve source orders and node ids. Ids number distinct nodes in
    preorder; they salt every rng, so changing them changes every seeded
    stream and invalidates derived datasets."""
    original: dict[Node, int] = {}
    ids: dict[Node, int] = {}
    sources: list[Source] = []

    def visit(node: Node, shuffle: ShuffleNode | None) -> Node:
        reused = node in original
        node_id = original.setdefault(node, len(original))
        if isinstance(node, ShuffleNode):
            if node.full and not isinstance(node.children[0], SourceNode):
                raise InfeasiblePipelineError(
                    "shuffle(full=True) must be applied directly to Dataset.samples() — "
                    "it re-orders raw storage access and cannot sit above other operators"
                )
            below = node
        else:
            below = shuffle if _reorderable(node) else None
        children = tuple(visit(child, below) for child in node.children)
        if reused or any(a is not b for a, b in zip(children, node.children)):
            node = copy.copy(node)
            node.children = children
        ids[node] = node_id
        if isinstance(node, SourceNode):
            if isinstance(node, SampleSourceNode):
                shuffle = None  # Only an adjacent shuffle orders references.
            if shuffle is not None and not shuffle.full and node.order != "sequential":
                shuffle = None  # The source has an order of its own.
            sources.append(Source(node, shuffle))
        return node

    return Graph(visit(root, None), ids, sources)


# --------------------------------------------------------------------------
# feasibility


def _available(cache: "ShardCache") -> int | None:
    """Budget left for shards: materialized directories are never evicted."""
    if cache.budget is None:
        return None
    return max(0, cache.budget - cache.materialized_bytes())


@dataclass
class PlanReport:
    """Result of the feasibility check (`Pipeline.check()`)."""

    ok: bool
    lines: list[str] = field(default_factory=list)

    @property
    def message(self) -> str:
        return "\n".join(self.lines)


def _shard_sizes(units: Sequence[Unit]) -> dict[str, int]:
    return {shard.digest: shard.size for shard, _ in units}


def _resident(
    source: Source, units: list[Unit], execution: "Execution"
) -> tuple[int, str]:
    """Bytes of `source` that one rank must hold on disk at once, and why."""
    sizes = _shard_sizes(units)
    everything = sum(sizes.values())
    if source.order == "global":
        return everything, "full local materialization (global shuffle)"
    window = source.node.prefetch
    if isinstance(source.node, SampleSourceNode):
        slots = 2 * window * len(execution.rank_lanes)
        return min(everything, slots * max(sizes.values(), default=0)), (
            f"sample stripes, up to {slots} open or pending shards"
        )
    how = f"window of {window} shards"
    if source.node.revisits(units):
        window *= 2
        how += f" and {source.node.prefetch} kept open"
    lanes = execution.rank_lanes
    if len(lanes) > 1:
        how += f" in each of {len(lanes)} lanes"
    slots = sum(
        min(window, len(range(lane, len(units), execution.num_lanes))) for lane in lanes
    )
    return min(everything, slots * max(sizes.values(), default=0)), how


def feasibility(
    graph: Graph, execution: "Execution"
) -> tuple[PlanReport, list[tuple[list[Unit], int]]]:
    """The report, plus the units and resident bytes of each source."""
    footprints: list[tuple[list[Unit], int]] = []
    by_cache: dict[int, tuple[ShardCache, list[str], int]] = {}
    unseeded = []
    for source in graph.sources:
        ds = source.node.dataset
        units = source.node.units(
            source.order, execution.num_lanes, offset=execution.epoch
        )
        need, how = _resident(source, units, execution)
        footprints.append((units, need))
        cache, lines, needed = by_cache.setdefault(
            id(ds.repo.cache), (ds.repo.cache, [], 0)
        )
        label = f"{ds.name}@{ds.version[:12]}"
        lines.append(f"  {label}: {format_size(need)} ({how})")
        by_cache[id(cache)] = (cache, lines, needed + need)
        if not source.seeded:
            unseeded.append(label)

    report = PlanReport(ok=True)
    for cache, lines, needed in by_cache.values():
        available = _available(cache)
        header = (
            f"cache {cache.root}: requires {format_size(needed)} resident, "
            f"budget {format_size(cache.budget)}"
        )
        if available != cache.budget:
            header += (
                f", {format_size(available)} of it free of materialized directories"
            )
        report.lines.append(header)
        report.lines.extend(lines)
        if available is not None and needed > available:
            report.ok = False
            report.lines.append(
                "  → infeasible: raise the cache budget (DLOAD_CACHE_BUDGET), lower "
                "prefetch windows or the number of workers, or use a windowed "
                "shuffle instead of full=True"
            )
    if unseeded and execution.world_size > 1:
        # Ranks build their pipelines independently, so each would draw its
        # own seed and they would disagree on who reads which shard.
        report.ok = False
        report.lines.append(
            f"  → infeasible: {', '.join(unseeded)} is shuffled without a seed, so "
            f"{execution.world_size} ranks cannot agree on one order; pass seed=..."
        )
    return report, footprints


# --------------------------------------------------------------------------
# counting


class _SourceCounts:
    """Items per lane for one source in one epoch."""

    def __init__(
        self, order: str, units: list[Unit], directive: _Directive, num_lanes: int
    ) -> None:
        self._order = order
        self._num_lanes = num_lanes
        rng = directive.next_cycle(num_lanes)
        if order == "shuffled":
            assert rng is not None
            units = units.copy()
            rng.shuffle(units)
        self.units = units
        self._samples = [
            shard.num_samples if positions is None else len(positions)
            for shard, positions in units
        ]
        self.total = sum(self._samples)
        self._ascending = sorted(self._samples)

    stripes: list[int] | None = None

    def lane(self, lane: int, repeated: bool) -> Cardinality:
        n = self._num_lanes
        if self.stripes is not None:
            count = self.stripes[lane]
            return Cardinality(count, count)
        if self._order == "global":
            samples = len(range(lane, self.total, n))
        elif self._order == "shuffled" and repeated and n > 1:
            # Later cycles deal the lane other shards, but equally many.
            k = len(range(lane, len(self.units), n))
            rest = len(self.units) - k
            return Cardinality(sum(self._ascending[:k]), sum(self._ascending[rest:]))
        else:
            samples = sum(self._samples[lane::n])
        return Cardinality(samples, samples)


def _count(
    node: Node,
    lane: int,
    num_lanes: int,
    sources: dict[SourceNode, _SourceCounts],
    repeated: bool = False,
) -> Cardinality:
    """Items `node` yields in `lane`."""
    if isinstance(node, SourceNode):
        return sources[node].lane(lane, repeated)
    if isinstance(node, IterableSourceNode):
        if callable(node.source) or not hasattr(node.source, "__len__"):
            return UNKNOWN
        n = len(node.source)  # type: ignore[arg-type]
        if node.shard:
            n = len(range(lane, n, num_lanes))
        return Cardinality(n, n)
    if isinstance(node, RandomNode):
        return Cardinality(math.inf, math.inf)

    if isinstance(node, RepeatNode):
        child = node.children[0]
        if isinstance(child, SampleSourceNode):
            size = len(child.population)
            if node.times is not None and node.times <= 0:
                return Cardinality(0, 0)
            if node.times == 1:
                return sources[child].lane(lane, False)
            if not child.can_reach(lane, num_lanes):
                return Cardinality(0, 0)
            if child.keep is not None and node.times is not None:
                return Cardinality(0, node.times * len(child.dataset))
            n = (
                math.inf
                if node.times is None
                else len(range(lane, size * node.times, num_lanes))
            )
            return Cardinality(n, n)
        repeated = repeated or node.times != 1
    counts = [_count(c, lane, num_lanes, sources, repeated) for c in node.children]
    if isinstance(node, ShuffleNode):
        return counts[0]
    if isinstance(node, RepeatNode):
        times = math.inf if node.times is None else max(0, node.times)
        lo, hi = counts[0]
        return Cardinality(
            lo * times if lo and times else 0, hi * times if hi and times else 0
        )
    if isinstance(node, MixNode):
        if node.until == "all":
            return total(counts)
        return Cardinality(min(c.min for c in counts), total(counts).max)
    if isinstance(node, TransformNode):
        found, args = _traits_of(node)
        if found is not None:
            return found.count(*args, *counts)
    return UNKNOWN


class LaneCounts:
    """Item counts of every lane of an execution, before `steps` applies."""

    def __init__(
        self, graph: Graph, execution: "Execution", units: Sequence[list[Unit]]
    ) -> None:
        directives = graph.directives(execution.epoch)
        self.sources = {
            source.node: _SourceCounts(
                source.order, u, directives[source.node], execution.num_lanes
            )
            for source, u in zip(graph.sources, units, strict=True)
        }
        for node, counts in self.sources.items():
            if isinstance(node, SampleSourceNode):
                n = execution.num_lanes
                if node.keep is None:
                    counts.stripes = [len(range(i, counts.total, n)) for i in range(n)]
                else:
                    epoch = (
                        execution.epoch
                        if node.start_epoch is None
                        else node.start_epoch
                    )
                    counts.stripes = [0] * n
                    for j, (_, pos) in enumerate(node.positions(epoch)):
                        if pos in node.keep:
                            counts.stripes[j % n] += 1
        self.lanes = [
            _count(graph.root, lane, execution.num_lanes, self.sources)
            for lane in range(execution.num_lanes)
        ]


# --------------------------------------------------------------------------
# the full report


@dataclass(frozen=True)
class SourcePlan:
    """What one rank reads from one source in one pass over it."""

    dataset: str
    version: str
    order: str
    samples: int
    shards: int
    total_bytes: int
    resident_bytes: int
    cached_bytes: int
    transfer_bytes: int


@dataclass
class ExecutionPlan(PlanReport):
    """What one rank will do in one epoch (`Pipeline.plan()`).

    Byte counts cover all workers of the rank and one complete pass; they are
    upper bounds when the pipeline stops early (`take`, `steps`). A cache
    smaller than the data makes every epoch transfer it again. `cardinality`
    is for the worker of `execution`, `rank_cardinality` for its whole rank.
    """

    execution: "Execution" = field(kw_only=True)
    sources: tuple[SourcePlan, ...] = field(kw_only=True)
    resident_bytes: int = field(kw_only=True)
    cached_bytes: int = field(kw_only=True)
    transfer_bytes: int = field(kw_only=True)
    cardinality: Cardinality = field(kw_only=True)
    rank_cardinality: Cardinality = field(kw_only=True)
    risks: tuple[str, ...] = field(kw_only=True)


def make_plan(graph: Graph, execution: "Execution") -> ExecutionPlan:
    report, footprints = feasibility(graph, execution)
    counts = LaneCounts(graph, execution, [units for units, _ in footprints])

    plans: list[SourcePlan] = []
    # Sources may share shards, which are stored and downloaded only once.
    seen: dict[tuple[int, str], tuple[int, bool]] = {}
    for source, (_, resident) in zip(graph.sources, footprints, strict=True):
        ds = source.node.dataset
        cache = ds.repo.cache
        ordered = counts.sources[source.node]
        striped = isinstance(source.node, SampleSourceNode)
        if striped or source.order == "global":
            units = ordered.units
        else:
            units = [
                u
                for lane in execution.rank_lanes
                for u in ordered.units[lane :: execution.num_lanes]
            ]
        sizes = _shard_sizes(units)
        for digest, size in sizes.items():
            if (id(cache), digest) not in seen:
                seen[id(cache), digest] = (size, cache.contains(digest))
        cached = sum(sizes[d] for d in sizes if seen[id(cache), d][1])
        plans.append(
            SourcePlan(
                dataset=ds.name,
                version=ds.version,
                order=f"sample/{source.order}" if striped else source.order,
                samples=int(
                    sum(ordered.lane(x, False).min for x in execution.rank_lanes)
                ),
                shards=len(sizes),
                total_bytes=sum(sizes.values()),
                resident_bytes=resident,
                cached_bytes=cached,
                transfer_bytes=sum(sizes.values()) - cached,
            )
        )

    yields = counts.lanes
    if execution.steps is not None:
        yields = [
            Cardinality(quota, quota)
            for quota in map(execution.quota, range(execution.num_lanes))
        ]
    plan = ExecutionPlan(
        ok=report.ok,
        lines=report.lines,
        execution=execution,
        sources=tuple(plans),
        resident_bytes=sum(resident for _, resident in footprints),
        cached_bytes=sum(size for size, cached in seen.values() if cached),
        transfer_bytes=sum(size for size, cached in seen.values() if not cached),
        cardinality=total([yields[lane] for lane in execution.worker_lanes]),
        rank_cardinality=total([yields[lane] for lane in execution.rank_lanes]),
        risks=tuple(_risks(graph, execution, counts, seen)),
    )
    if plans:
        plan.lines.append(
            f"one pass on rank {execution.rank}/{execution.world_size}: "
            f"{format_size(plan.cached_bytes)} cached, "
            f"{format_size(plan.transfer_bytes)} to transfer"
        )
    plan.lines.append(
        f"items: {plan.cardinality} from worker {execution.worker}/"
        f"{execution.num_workers}, {plan.rank_cardinality} from the rank"
    )
    plan.lines.extend(f"risk: {risk}" for risk in plan.risks)
    return plan


def _risks(
    graph: Graph,
    execution: "Execution",
    counts: LaneCounts,
    shards: dict[tuple[int, str], tuple[int, bool]],
) -> list[str]:
    risks = []
    n = execution.num_lanes

    for source in graph.sources:
        name = source.node.dataset.name
        units = counts.sources[source.node].units
        if isinstance(source.node, SampleSourceNode):
            if n > 1:
                risks.append(
                    f"{name}: sample stripes may read the same shards in several lanes"
                )
            continue
        is_global = source.order == "global"
        pieces = counts.sources[source.node].total if is_global else len(units)
        if (
            not is_global
            and source.node.fill_empty_lanes
            and 0 < len(source.node.dataset) < n
        ):
            risks.append(f"{name}: filling {n} lanes repeats samples from this pool")
        if pieces < n:
            what = "samples" if is_global else "shards"
            risks.append(
                f"{name}: {pieces} {what} for {n} lanes, so {n - pieces} lanes read "
                "nothing from it"
            )
        if source.order == "sequential" and source.node.revisits(units):
            risks.append(
                f"{name}: the selection jumps between shards ({len(units)} visits to "
                f"{len(_shard_sizes(units))}); order='shuffled' visits each once"
            )

    if any(isinstance(x, ShuffleNode) and confined_to_buffer(x) for x in graph.ids):
        risks.append(
            "a shuffle sits above an order-sensitive operator (take, batch, window, "
            "zip, ...) and only mixes its own buffer; shuffle the source as well"
        )
    if n > 1 and not graph.sources:
        if not any(isinstance(x, IterableSourceNode) and x.shard for x in graph.ids):
            risks.append(f"no source is split across lanes: {n} lanes repeat the data")

    caches = {
        id(s.node.dataset.repo.cache): s.node.dataset.repo.cache for s in graph.sources
    }
    for cache_id, cache in caches.items():
        used = sum(
            size for (owner, _), (size, _) in shards.items() if owner == cache_id
        )
        available = _available(cache)
        if available is not None and used > available:
            risks.append(
                f"{format_size(used)} per pass does not fit the "
                f"{format_size(available)} cache: every epoch downloads again"
            )
    if caches and execution.world_size > 1:
        risks.append(
            "the resident size is per rank: ranks that share a cache directory need "
            "it once each"
        )
    if is_offline() and not all(cached for _, cached in shards.values()):
        risks.append("offline, but not all shards are cached")

    if execution.steps is None:
        if execution.world_size > 1:
            ranks = [
                total(counts.lanes[rank :: execution.world_size])
                for rank in range(execution.world_size)
            ]
            if not all(r.exact and r == ranks[0] for r in ranks):
                spread = Cardinality(
                    min(r.min for r in ranks), max(r.max for r in ranks)
                )
                risks.append(
                    f"ranks may yield different numbers of items ({spread}), which "
                    "stalls synchronous training; set steps"
                )
    else:
        quotas = [execution.quota(lane) for lane in range(n)]
        pairs = list(zip(counts.lanes, quotas, strict=True))
        short = sum(count.max < quota for count, quota in pairs)
        cut = sum(count.min > quota for count, quota in pairs)
        if short:
            risks.append(f"steps exceeds the data in {short} lanes, which repeat items")
        if cut:
            risks.append(f"steps leaves items unread in {cut} lanes")
    return risks


def require_items(
    graph: Graph, execution: "Execution", units: Sequence[list[Unit]]
) -> None:
    """With `steps`, a lane without data cannot meet its quota. Look at all
    lanes, so that every rank fails at once instead of leaving the others
    waiting for the one that did."""
    lanes = LaneCounts(graph, execution, units).lanes
    empty = [x for x, c in enumerate(lanes) if c.max == 0 and execution.quota(x)]
    if empty:
        raise InfeasiblePipelineError(
            f"steps={execution.steps} cannot be met: {len(empty)} of {len(lanes)} "
            "lanes receive no data; use fewer workers or lanes, smaller shards, or "
            "a global order"
        )


__all__ = ["Cardinality", "ExecutionPlan", "PlanReport", "SourcePlan"]
