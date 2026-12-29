"""Lazy streaming pipelines over datasets.

A `Pipeline` wraps an immutable DAG of nodes (see `nodes.py`). Operators
return new pipelines; nothing touches storage until iteration.
`iter(pipeline)`:

1. plans shard visit orders for every dataset source (shuffled per epoch
   when a `shuffle` orders the source),
2. checks feasibility: the required resident set (prefetch windows, or the
   whole dataset for a global shuffle) must fit the cache budget —
   violations raise `InfeasiblePipelineError` *before* any data moves,
3. executes with a background prefetcher: shards are downloaded ahead of
   the consumer, pinned while in the window, and released to LRU eviction
   once consumed — the sliding-window behavior on small disks, and plain
   warm-cache reads once everything fits locally.

Randomness model: a source has an order (`samples(order=..., seed=...)`) and
`shuffle` has a buffer. `shuffle(buffer_size=N, seed=s)` applies a size-N
streaming shuffle buffer at its own position and, for convenience, also
shuffles the shard visit order (per epoch) and the sample order inside each
shard of the sources below it that have no order of their own. It does so
only through operators that treat items independently (`map`, `filter`,
`flat_map`, `concat`, `repeat`, ...), not through those built on neighbouring
items (`take`, `batch`, `window`, `zip`, ...). `shuffle(full=True)` yields a
true uniform permutation of the whole dataset and therefore requires it to
fit the cache budget; it must be applied directly to `Dataset.samples()`.

Determinism: with seeds set, the stream is a pure function of the seeds, the
epoch and the lane (see `execution.py`). `iter_epoch`, `run` and `plan` take
the epoch explicitly; plain `iter(pipeline)` uses a counter that advances on
every re-iteration. Without a seed, each stochastic node draws a random seed
once at construction time, so orders differ between pipelines but remain
consistent across the DataLoader worker processes that share one pipeline.

The derived-stream identity (`Pipeline.fingerprint`) lives in
`fingerprint.py`, the node classes in `nodes.py`, the planner in
`planning.py` and epochs, workers and cursors in `execution.py`.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Generator, Iterable, Iterator, Sequence
from functools import partial
from typing import Any

from .execution import Execution, Run, start
from .fingerprint import fingerprint_structure
from .nodes import (
    IterableSourceNode,
    MixNode,
    Node,
    RandomNode,
    RepeatNode,
    SampleSourceNode,
    ShuffleNode,
    SourceNode,  # noqa: F401 — early pickles look all node classes up here
    TransformNode,
    stable_seed,
)
from .planning import (
    UNKNOWN,
    Cardinality,
    ExecutionPlan,
    PlanReport,
    bind,
    feasibility,
    make_plan,
    total,
    traits,
)


def seeded(*parts: object) -> int:
    """Deterministic 64-bit seed hashed from `parts` (anything with a stable
    `repr`). The canonical per-key randomness idiom: derive every stochastic
    decision from the sample key plus a purpose salt, so it reproduces per
    item with no shared state and no dependence on iteration order:

        random.Random(dload.seeded(key, "crop")).randrange(n)
        np.random.default_rng(dload.seeded(key, "snr")).uniform(0, 20)
    """
    return stable_seed(*parts)


def seeded_rng(*parts: object) -> random.Random:
    """A `random.Random` seeded with `seeded(*parts)`."""
    return random.Random(seeded(*parts))


# --------------------------------------------------------------------------
# combinator bodies (module-level so pipelines pickle to spawn workers),
# preceded by the output counts the planner derives from their input counts


def _count_same(_fn: Any, c: Cardinality) -> Cardinality:
    return c


def _count_filter(_pred: Any, c: Cardinality) -> Cardinality:
    return Cardinality(0, c.max)


def _count_flat_map(_fn: Any, c: Cardinality) -> Cardinality:
    return UNKNOWN if c.max else c


def _count_scan(_fn: Any, _init: Any, c: Cardinality) -> Cardinality:
    return c


def _groups_of(size: int, n: float, *, partial_last: bool) -> float:
    if n == math.inf:
        return n
    return -(-n // size) if partial_last else n // size


def _count_batch(
    size: int, _collate: Any, drop_last: bool, c: Cardinality
) -> Cardinality:
    return Cardinality(*(_groups_of(size, n, partial_last=not drop_last) for n in c))


def _count_window(
    size: int, stride: int, drop_last: bool, c: Cardinality
) -> Cardinality:
    def windows(n: float) -> float:
        if not drop_last and stride >= size:
            return _groups_of(stride, n, partial_last=True)
        if n < size:
            return int(n > 0 and not drop_last)
        return _groups_of(stride, n - size, partial_last=False) + 1

    return Cardinality(*(windows(n) for n in c))


def _count_take(limit: int, c: Cardinality) -> Cardinality:
    limit = max(0, limit)
    return Cardinality(min(limit, c.min), min(limit, c.max))


def _count_concat(*counts: Cardinality) -> Cardinality:
    return total(counts)


def _count_zip(_fn: Any, *counts: Cardinality) -> Cardinality:
    return Cardinality(min(c.min for c in counts), min(c.max for c in counts))


def _count_select(index: Cardinality, *streams: Cardinality) -> Cardinality:
    return Cardinality(
        min(index.min, *(c.min for c in streams)), min(index.max, total(streams).max)
    )


@traits(_count_same, reorderable=True)
def _run_map(fn: Callable[[Any], Any], it: Iterator[Any]) -> Iterator[Any]:
    for item in it:
        yield fn(item)


@traits(_count_same, reorderable=True)
def _run_star_map(fn: Callable[..., Any], it: Iterator[Any]) -> Iterator[Any]:
    for item in it:
        yield fn(*item)


@traits(_count_filter, reorderable=True)
def _run_filter(pred: Callable[[Any], bool], it: Iterator[Any]) -> Iterator[Any]:
    for item in it:
        if pred(item):
            yield item


@traits(_count_scan)
def _run_scan(
    fn: Callable[[Any, Any], Any], init: Any, it: Iterator[Any]
) -> Iterator[Any]:
    state = init
    for item in it:
        state = fn(state, item)
        yield state


@traits(_count_flat_map, reorderable=True)
def _run_flat_map(
    fn: Callable[[Any], Iterable[Any]], it: Iterator[Any]
) -> Iterator[Any]:
    for item in it:
        yield from fn(item)


@traits(_count_batch)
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


@traits(_count_window)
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


@traits(_count_take)
def _run_take(n: int, it: Iterator[Any]) -> Iterator[Any]:
    for _, item in zip(range(n), it):
        yield item


@traits(_count_concat, reorderable=True)
def _run_concat(*its: Iterator[Any]) -> Iterator[Any]:
    for it in its:
        yield from it


@traits(_count_zip)
def _run_zip_with(fn: Callable[..., Any], *its: Iterator[Any]) -> Iterator[Any]:
    yield from map(fn, *its)  # builtin map stops at the shortest stream


@traits(_count_select)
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


class Pipeline:
    """A lazy, re-iterable stream. Each `iter()` is a fresh epoch; use
    `iter_epoch` or `run` to say which one."""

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
        """Randomize order: a streaming buffer of `buffer_size` items here,
        plus a shard-order shuffle of the sources below. The latter reaches a
        source only through operators that treat items independently (`map`,
        `filter`, `flat_map`, `concat`, `repeat`, `mix(until="all")`) and not
        when the source has an order of its own. Above `take`, `batch`,
        `window`, `scan`, `through`, `zip`, `select` and the like only the
        buffer is shuffled, so order the source itself:
        `ds.samples(order="shuffled", seed=...)`.

        `full=True` asks for a true uniform permutation instead, which
        requires the dataset to fit in the local cache budget (checked at
        iteration start)."""
        node = self._node
        if isinstance(node, SampleSourceNode) and node.buffer_size is None:
            if full:
                raise ValueError("use order='global' for full sample permutations")
            return Pipeline(
                SampleSourceNode(
                    node.population,
                    node.dataset,
                    node.prefetch,
                    node.start_epoch,
                    buffer_size,
                    seed,
                )
            )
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
        """Loop the upstream `times` times (forever when None, but an
        upstream that yields nothing ends the loop)."""
        return Pipeline(RepeatNode(self._node, times))

    # -- planning -------------------------------------------------------------

    def check(self) -> PlanReport:
        """Dry-run the feasibility check without touching storage."""
        return feasibility(bind(self._node), Execution())[0]

    def plan(self, execution: Execution | None = None) -> ExecutionPlan:
        """What one rank will do in one epoch: disk it must hold, bytes
        already cached and still to transfer, items to expect, and risks
        such as idle workers or ranks of unequal length. Looks into the
        local cache but not at the remote, and reports an infeasible
        pipeline (`ok=False`) instead of raising."""
        return make_plan(bind(self._node), execution or Execution())

    # -- derivation identity --------------------------------------------------

    def source_versions(self) -> dict[str, str]:
        """The committed datasets this pipeline reads, as `{name: version}` —
        the upstream dependency set that (together with the transform DAG)
        determines a derived dataset's identity."""
        sources = bind(self._node).sources
        return {s.node.dataset.name: s.node.dataset.version for s in sources}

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
        return start(
            self._node, Execution(epoch=epoch, num_workers=num_workers, worker=worker)
        )

    def iter_epoch(self, epoch: int) -> Generator[Any, None, None]:
        """Stream one given epoch. Unlike `iter()`, neither reads nor
        advances the pipeline's own epoch counter: the same epoch is the same
        stream, however often the pipeline has been iterated."""
        return start(self._node, Execution(epoch=epoch))

    def run(self, execution: Execution | None = None) -> Run:
        """One worker's stream of one epoch, as a cursor that can be saved
        and restored (see `Run`). Leaves the epoch counter alone."""
        return Run(self._node, execution or Execution())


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
    DataLoader worker of every rank by default — right for side/control
    streams, wrong for a primary dataset (`shard=True` slices one logical
    stream across workers instead)."""
    return Pipeline(IterableSourceNode(source, shard))


def random_stream(seed: int | None = None) -> Pipeline:
    """An endless Pipeline of uniform floats in [0, 1). Seeded: a pure
    function of (seed, epoch, lane, position in the DAG). The primitive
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
