"""Lazy streaming pipelines over datasets.

A `Pipeline` wraps an immutable DAG of nodes (see `nodes.py`). Operators
return new pipelines; nothing touches storage until iteration.
`iter(pipeline)`:

1. plans shard visit orders for every dataset source (shuffled per epoch
   when a `shuffle` sits above the source),
2. checks feasibility: the required resident set (prefetch windows, or the
   whole dataset for `shuffle(full=True)`) must fit the cache budget —
   violations raise `InfeasiblePipelineError` *before* any data moves,
3. executes with a background prefetcher: shards are downloaded ahead of
   the consumer, pinned while in the window, and released to LRU eviction
   once consumed — the sliding-window behavior on small disks, and plain
   warm-cache reads once everything fits locally.

Randomness model: `shuffle(buffer_size=N, seed=s)` shuffles the shard visit
order of every source below it (per epoch), shuffles sample order inside
each shard, and applies a size-N streaming shuffle buffer at its own
position. `shuffle(full=True)` yields a true uniform permutation of the
whole dataset and therefore requires it to fit the cache budget; it must be
applied directly to `Dataset.samples()`.

Determinism: with a seed set, sample order is a pure function of
(seed, epoch, worker); epoch advances on every re-iteration (or is set
explicitly via the torch adapter's `set_epoch`). Without a seed, each
shuffle draws a random seed once at construction time, so orders differ
between pipelines but remain consistent across the DataLoader worker
processes that share one pipeline.

The derived-stream identity (`Pipeline.fingerprint`) lives in
`fingerprint.py`; the node classes live in `nodes.py`.
"""

from __future__ import annotations

import hashlib
import logging
import random
from collections.abc import Callable, Generator, Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Any

from .config import format_size
from .errors import InfeasiblePipelineError
from .fingerprint import fingerprint_structure
from .nodes import (
    IterableSourceNode,
    MixNode,
    Node,
    RandomNode,
    RepeatNode,
    ShuffleNode,
    SourceNode,
    TransformNode,
    _Directive,
)

if TYPE_CHECKING:
    from .cache import ShardCache

logger = logging.getLogger("dload")

_MAX_POOL_WORKERS = 32


def seeded(*parts: object) -> int:
    """Deterministic 64-bit seed hashed from `parts` (anything with a stable
    `repr`). The canonical per-key randomness idiom: derive every stochastic
    decision from the sample key plus a purpose salt, so it reproduces per
    item with no shared state and no dependence on iteration order:

        random.Random(dload.seeded(key, "crop")).randrange(n)
        np.random.default_rng(dload.seeded(key, "snr")).uniform(0, 20)
    """
    material = repr(parts).encode()
    return int.from_bytes(hashlib.sha256(material).digest()[:8], "big")


def seeded_rng(*parts: object) -> random.Random:
    """A `random.Random` seeded with `seeded(*parts)`."""
    return random.Random(seeded(*parts))


def _derive_rng(seed: int | None, *salt: object) -> random.Random:
    """Deterministic child RNG from (seed, *salt); fresh entropy if seed is None."""
    if seed is None:
        return random.Random()
    return random.Random(seeded(seed, *salt))


# --------------------------------------------------------------------------
# combinator bodies (module-level so pipelines pickle to spawn workers)


def _run_map(fn: Callable[[Any], Any], it: Iterator[Any]) -> Iterator[Any]:
    for item in it:
        yield fn(item)


def _run_star_map(fn: Callable[..., Any], it: Iterator[Any]) -> Iterator[Any]:
    for item in it:
        yield fn(*item)


def _run_filter(pred: Callable[[Any], bool], it: Iterator[Any]) -> Iterator[Any]:
    for item in it:
        if pred(item):
            yield item


def _run_scan(
    fn: Callable[[Any, Any], Any], init: Any, it: Iterator[Any]
) -> Iterator[Any]:
    state = init
    for item in it:
        state = fn(state, item)
        yield state


def _run_flat_map(
    fn: Callable[[Any], Iterable[Any]], it: Iterator[Any]
) -> Iterator[Any]:
    for item in it:
        yield from fn(item)


def _run_batch(
    size: int,
    collate: Callable[[list[Any]], Any] | None,
    drop_last: bool,
    it: Iterator[Any],
) -> Iterator[Any]:
    batch: list[Any] = []
    for item in it:
        batch.append(item)
        if len(batch) == size:
            yield collate(batch) if collate is not None else batch
            batch = []
    if batch and not drop_last:
        yield collate(batch) if collate is not None else batch


def _run_window(
    size: int, stride: int, drop_last: bool, it: Iterator[Any]
) -> Iterator[list[Any]]:
    buf: list[Any] = []
    skip = 0
    emitted = False
    for item in it:
        if skip:
            skip -= 1
            continue
        buf.append(item)
        if len(buf) == size:
            yield list(buf)
            emitted = True
            if stride >= size:
                buf = []
                skip = stride - size
            else:
                del buf[:stride]
    # A trailing partial window only makes sense when it holds items no full
    # window has emitted: non-overlapping strides, or a stream shorter than
    # one window.
    if not drop_last and buf and (stride >= size or not emitted):
        yield buf


def _run_take(n: int, it: Iterator[Any]) -> Iterator[Any]:
    for _, item in zip(range(n), it):
        yield item


def _run_concat(*its: Iterator[Any]) -> Iterator[Any]:
    for it in its:
        yield from it


def _run_zip_with(fn: Callable[..., Any], *its: Iterator[Any]) -> Iterator[Any]:
    yield from map(fn, *its)  # builtin map stops at the shortest stream


def _run_select(idx_it: Iterator[Any], *stream_its: Iterator[Any]) -> Iterator[Any]:
    n = len(stream_its)
    for i in idx_it:
        if not 0 <= i < n:
            raise ValueError(f"select: index {i} out of range for {n} streams")
        try:
            yield next(stream_its[i])
        except StopIteration:
            return


def _tuple_of(*xs: Any) -> tuple[Any, ...]:
    return xs


def _choice_index(n: int, p: Any, r: float) -> int:
    """Map a uniform draw `r` to a stream index under probability spec `p`
    (scalar = probability of stream 0, valid for 2 streams; else weights)."""
    weights = [p, 1.0 - p] if isinstance(p, (int, float)) else list(p)
    if len(weights) != n:
        raise ValueError(f"choice: got {len(weights)} weights for {n} streams")
    total = float(sum(weights))
    if total <= 0:
        raise ValueError("choice: weights must sum to > 0")
    x = r * total
    for i, w in enumerate(weights):
        x -= w
        if x < 0:
            return i
    return n - 1


def _maybe_apply(
    fn: Callable[[Any], Any],
    p: float | Callable[[Any], float],
    item: Any,
    r: float,
) -> Any:
    pt = p(item) if callable(p) else p
    return fn(item) if r < pt else item


def _maybe_apply_stream(
    fn: Callable[[Any], Any], item: Any, r: float, pt: float
) -> Any:
    return fn(item) if r < pt else item


# --------------------------------------------------------------------------
# planning & execution


class _Ctx:
    def __init__(
        self,
        directives: dict[SourceNode, _Directive],
        node_ids: dict[Node, int],
        pool: ThreadPoolExecutor,
        epoch: int,
        worker: int,
        num_workers: int,
    ) -> None:
        self.directives = directives
        self._node_ids = node_ids
        self.pool = pool
        self.epoch = epoch
        self.worker = worker
        self.num_workers = num_workers

    def rng_for(self, node: Node) -> random.Random:
        return _derive_rng(node.seed, self.epoch, self.worker, self._node_ids[node])

    def close(self) -> None:
        self.pool.shutdown(wait=False, cancel_futures=True)


@dataclass
class PlanReport:
    """Result of the feasibility check (`Pipeline.check()`)."""

    ok: bool
    lines: list[str] = field(default_factory=list)

    @property
    def message(self) -> str:
        return "\n".join(self.lines)


def _walk(
    node: Node,
    node_ids: dict[Node, int],
    shuffle_above: ShuffleNode | None,
    sources: list[tuple[SourceNode, ShuffleNode | None]],
) -> None:
    node_ids.setdefault(node, len(node_ids))
    if isinstance(node, SourceNode):
        sources.append((node, shuffle_above))
        return
    if isinstance(node, ShuffleNode):
        if node.full and not isinstance(node.children[0], SourceNode):
            raise InfeasiblePipelineError(
                "shuffle(full=True) must be applied directly to Dataset.samples() — "
                "it re-orders raw storage access and cannot sit above other operators"
            )
        shuffle_above = node
    for child in node.children:
        _walk(child, node_ids, shuffle_above, sources)


class Pipeline:
    """A lazy, re-iterable stream. Each `iter()` is a fresh epoch."""

    def __init__(self, node: Node) -> None:
        self._node = node
        self._epochs = 0

    # -- operators (each returns a new Pipeline) -----------------------------

    def _transform(self, fn: Callable[..., Iterator[Any]]) -> "Pipeline":
        """The unary combinator substrate: run `fn` over this pipeline's
        stream as a `TransformNode`. Every single-child operator below is
        `partial(_run_*, args...)` handed to this."""
        return Pipeline(TransformNode((self._node,), fn))

    def map(self, fn: Callable[[Any], Any]) -> "Pipeline":
        """Apply `fn` to every item."""
        return self._transform(partial(_run_map, fn))

    def star_map(self, fn: Callable[..., Any]) -> "Pipeline":
        """Apply `fn(*item)` to every item — sugar for tuple streams
        (e.g. after `dload.zip`)."""
        return self._transform(partial(_run_star_map, fn))

    def filter(self, pred: Callable[[Any], bool]) -> "Pipeline":
        """Keep items where `pred` is true."""
        return self._transform(partial(_run_filter, pred))

    def scan(self, fn: Callable[[Any, Any], Any], init: Any) -> "Pipeline":
        """Stateful map: fold `state = fn(state, item)` over the stream,
        yielding each new state. For stateful 1:N expansion (windowing,
        packing), have `fn` return `(carry, emitted)` and follow with
        `.flat_map(lambda s: s[1])`."""
        return self._transform(partial(_run_scan, fn, init))

    def flat_map(self, fn: Callable[[Any], Iterable[Any]]) -> "Pipeline":
        """Expand each item into zero or more items (`fn` returns an
        iterable)."""
        return self._transform(partial(_run_flat_map, fn))

    def through(self, fn: Callable[[Iterator[Any]], Iterator[Any]]) -> "Pipeline":
        """Escape hatch: pass the whole stream through `fn(iterator) ->
        iterator`, staying inside the DAG (so `.shuffle()/.batch()/...`
        remain available downstream)."""
        return self._transform(fn)

    def zip_with(self, fn: Callable[..., Any], *others: "Pipeline") -> "Pipeline":
        """Method form of `dload.zip_with(fn, self, *others)`."""
        return zip_with(fn, self, *others)

    def maybe(
        self,
        fn: Callable[[Any], Any],
        p: "float | Callable[[Any], float] | Pipeline",
        *,
        seed: int | None = None,
    ) -> "Pipeline":
        """Apply `fn` to a `p`-fraction of items, pass the rest through.
        `p` may be a float, a `fn(item) -> float`, or a Pipeline of floats
        (probability as a stream). Single-pass over the upstream — never
        implemented via `choice`, which would open the upstream twice."""
        r = random_stream(seed)
        if isinstance(p, Pipeline):
            return zip_with(partial(_maybe_apply_stream, fn), self, r, p)
        return zip_with(partial(_maybe_apply, fn, p), self, r)

    def window(
        self, size: int, stride: int | None = None, *, drop_last: bool = False
    ) -> "Pipeline":
        """Group items into (possibly overlapping) list windows of `size`,
        advancing by `stride` (default: `size`, i.e. non-overlapping). A
        trailing partial window is yielded only when its items appeared in
        no full window (`stride >= size`, or a stream shorter than `size`);
        `drop_last=True` suppresses it."""
        if size < 1:
            raise ValueError("window: size must be >= 1")
        stride = size if stride is None else stride
        if stride < 1:
            raise ValueError("window: stride must be >= 1")
        return self._transform(partial(_run_window, size, stride, drop_last))

    def shuffle(
        self, buffer_size: int = 4096, *, seed: int | None = None, full: bool = False
    ) -> "Pipeline":
        """Randomize order: shard-order shuffle at the sources below plus a
        streaming buffer of `buffer_size` samples here. `full=True` asks for
        a true uniform permutation instead, which requires the dataset to
        fit in the local cache budget (checked at iteration start)."""
        return Pipeline(ShuffleNode(self._node, buffer_size, seed, full))

    def batch(
        self,
        size: int,
        *,
        collate: Callable[[list], Any] | None = None,
        drop_last: bool = False,
    ) -> "Pipeline":
        """Group items into lists of `size` (or `collate(list)` if given)."""
        return self._transform(partial(_run_batch, size, collate, drop_last))

    def take(self, n: int) -> "Pipeline":
        """Stop after `n` items."""
        return self._transform(partial(_run_take, n))

    def repeat(self, times: int | None = None) -> "Pipeline":
        """Loop the upstream `times` times (forever when None)."""
        return Pipeline(RepeatNode(self._node, times))

    # -- planning -------------------------------------------------------------

    def _walk_graph(
        self,
    ) -> tuple[dict[Node, int], list[tuple[SourceNode, ShuffleNode | None]]]:
        """One DAG walk: node ids (for rng derivation) and every source
        with the shuffle directly above it (for shard-order planning)."""
        node_ids: dict[Node, int] = {}
        sources: list[tuple[SourceNode, ShuffleNode | None]] = []
        _walk(self._node, node_ids, None, sources)
        return node_ids, sources

    def _plan(
        self, epoch: int
    ) -> tuple[dict[SourceNode, _Directive], dict[Node, int], PlanReport]:
        node_ids, found = self._walk_graph()

        directives: dict[SourceNode, _Directive] = {}
        for source, shuf in found:
            if shuf is None:
                directives[source] = _Directive("sequential", None)
            else:
                rng = _derive_rng(shuf.order_seed, epoch, node_ids[source])
                order = "global" if shuf.full else "shuffled"
                directives[source] = _Directive(order, rng)

        by_cache: dict[int, tuple[ShardCache, list[str], int]] = {}
        for source, _ in found:
            cache = source.dataset.repo.cache
            m = source.dataset.manifest
            d = directives[source]
            if d.order == "global":
                need = m.total_bytes
                how = "full local materialization (shuffle(full=True))"
            else:
                need = source.prefetch * max((s.size for s in m.shards), default=0)
                how = f"window of {source.prefetch} shards"
            _, lines, total = by_cache.setdefault(id(cache), (cache, [], 0))
            lines.append(f"  {m.name}@{m.version[:12]}: {format_size(need)} ({how})")
            by_cache[id(cache)] = (cache, lines, total + need)

        report = PlanReport(ok=True)
        for cache, lines, total in by_cache.values():
            budget = cache.budget
            header = f"cache {cache.root}: requires {format_size(total)} resident, budget {format_size(budget)}"
            report.lines.append(header)
            report.lines.extend(lines)
            if budget is not None and total > budget:
                report.ok = False
                report.lines.append(
                    "  → infeasible: raise the cache budget (DLOAD_CACHE_BUDGET), lower "
                    "prefetch windows, or use a windowed shuffle instead of full=True"
                )
        return directives, node_ids, report

    def check(self) -> PlanReport:
        """Dry-run the feasibility check without touching storage."""
        return self._plan(epoch=self._epochs)[2]

    # -- derivation identity --------------------------------------------------

    def source_versions(self) -> dict[str, str]:
        """The committed datasets this pipeline reads, as `{name: version}` —
        the upstream dependency set that (together with the transform DAG)
        determines a derived dataset's identity."""
        _, found = self._walk_graph()
        return {s.dataset.name: s.dataset.version for s, _ in found}

    def fingerprint(self, *, tag: object = None) -> str:
        """A stable sha256 identity for the *finite, deterministic* stream this
        pipeline produces — a pure function of its source dataset versions, DAG
        structure, transform functions (by module + qualname), and every
        explicit parameter (seeds included). Two pipelines with the same
        fingerprint yield byte-identical samples in the same order, so the
        result can be materialized once and shared (see `Repository.derive`).

        `tag` is mixed in verbatim (must be JSON-serializable): use it to force
        a fresh identity when you change a transform's *implementation* without
        renaming it — the fingerprint tracks functions by name, not by source.

        Raises `ValueError` if the pipeline is not reproducible: an unseeded
        `shuffle`/`mix`/`random_stream`/`choice`/`.maybe`, an endless
        `.repeat()`, or a non-module-level (lambda/local) transform. Those have
        no stable identity and must not be memoized as if they did.
        """
        return fingerprint_structure(self._node, tag)

    # -- execution -------------------------------------------------------------

    def __iter__(self) -> Generator[Any, None, None]:
        return self._iterate(worker=0, num_workers=1)

    def _iterate(
        self, worker: int, num_workers: int, epoch: int | None = None
    ) -> Generator[Any, None, None]:
        if epoch is None:
            epoch = self._epochs
        self._epochs = epoch + 1
        directives, node_ids, report = self._plan(epoch)
        if not report.ok:
            raise InfeasiblePipelineError(
                "pipeline cannot run on this machine:\n" + report.message
            )
        logger.debug(
            "pipeline plan (epoch %d, worker %d/%d):\n%s",
            epoch,
            worker,
            num_workers,
            report.message,
        )

        window_slots = sum(s.prefetch for s in directives) or 1
        pool = ThreadPoolExecutor(
            max_workers=min(max(8, window_slots), _MAX_POOL_WORKERS),
            thread_name_prefix="dload-prefetch",
        )
        ctx = _Ctx(directives, node_ids, pool, epoch, worker, num_workers)

        def run() -> Generator[Any, None, None]:
            try:
                yield from self._node.iterate(ctx)
            finally:
                ctx.close()

        return run()


def mix(
    pipelines: Sequence[Pipeline],
    weights: Sequence[float] | None = None,
    *,
    seed: int | None = None,
    until: str = "any",
) -> Pipeline:
    """Stochastically interleave pipelines with the given weights. Stops when
    the first stream runs dry (`until="any"`) or continues with the rest
    (`until="all"`)."""
    return Pipeline(MixNode([p._node for p in pipelines], weights, seed, until))


def concat(pipelines: Sequence[Pipeline]) -> Pipeline:
    """Chain pipelines end to end."""
    return Pipeline(TransformNode([p._node for p in pipelines], _run_concat))


def from_iterable(
    source: Callable[[], Iterable[Any]] | Iterable[Any], *, shard: bool = False
) -> Pipeline:
    """Lift any iterable into a Pipeline — a generative model's output, a
    parameter schedule, an in-memory list. Pass a factory (called fresh each
    epoch) or a re-iterable container; a raw one-shot generator survives only
    one epoch.

    Contributes nothing to the feasibility check, and is REPLICATED in every
    DataLoader worker by default — right for side/control streams, wrong for
    a primary dataset (`shard=True` slices one logical stream across
    workers instead)."""
    return Pipeline(IterableSourceNode(source, shard))


def random_stream(seed: int | None = None) -> Pipeline:
    """An endless Pipeline of uniform floats in [0, 1). Seeded: a pure
    function of (seed, epoch, worker, position in the DAG). The primitive
    that lets stochastic combinators (`choice`, `.maybe`) be built by
    composition — randomness is just another stream."""
    return Pipeline(RandomNode(seed))


def zip_with(fn: Callable[..., Any], *pipelines: Pipeline) -> Pipeline:
    """Pair streams positionally and yield `fn(a, b, ...)`; stops at the
    shortest. This pairs (unlike `mix`, which interleaves); pairing happens
    within each DataLoader worker, so zip a worker-sharded stream only
    against stateless/generative side streams, or keep aligned pairs inside
    one sample."""
    if not pipelines:
        raise ValueError("zip_with: needs at least one pipeline")
    return Pipeline(
        TransformNode([p._node for p in pipelines], partial(_run_zip_with, fn))
    )


def zip_streams(*pipelines: Pipeline) -> Pipeline:
    """Pair streams positionally into tuples (exported as `dload.zip`)."""
    return zip_with(_tuple_of, *pipelines)


def select(index: Pipeline, *pipelines: Pipeline) -> Pipeline:
    """Demultiplex by a control stream: pull `i` from `index`, yield the
    next item of `pipelines[i]` — only the selected stream advances. Stops
    when `index` or the selected stream is exhausted. The fundamental
    combinator beneath `choice`; for reactive re-weighting over streams
    that run dry, use `mix(until="all")`."""
    if not pipelines:
        raise ValueError("select: needs at least one pipeline")
    return Pipeline(
        TransformNode([index._node, *(p._node for p in pipelines)], _run_select)
    )


def choice(
    pipelines: Sequence[Pipeline],
    p: float | Sequence[float] | Pipeline = 0.5,
    *,
    seed: int | None = None,
) -> Pipeline:
    """Per item, pick ONE stream at random and yield its next item (the
    others don't advance). `p` is the probability of `pipelines[0]` (two
    streams), a weight per stream, or a Pipeline of either — probabilities
    that vary over the course of iteration. Built on
    `select(zip_with(...), random_stream(seed), ...)`; stops when any
    selected stream runs dry (combine with `.repeat()` for endless
    branches)."""
    n = len(pipelines)
    if n < 2:
        raise ValueError("choice: needs at least two pipelines")
    r = random_stream(seed)
    if isinstance(p, Pipeline):
        index = zip_with(partial(_choice_index, n), p, r)
    else:
        _choice_index(n, p, 0.0)  # validate the static spec now, not mid-epoch
        index = r.map(partial(_choice_index, n, p))
    return select(index, *pipelines)
