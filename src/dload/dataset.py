"""Metadata-first access to immutable snapshots; views keep parent ordinals."""

from __future__ import annotations

import hashlib
import itertools
import json
import random
import statistics
from bisect import bisect_right
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from functools import cached_property, partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Generic, TypeVar, overload

from .catalog import Row, Table, matches
from .codecs import Codec, decode
from .config import format_size
from .errors import DloadError
from .io_policy import is_offline
from .manifest import Manifest, ShardInfo
from .pack import Sample

if TYPE_CHECKING:
    from .access import SampleRef
    from .indexes import Index
    from .pipeline import Pipeline
    from .repo import Progress, Repository

T = TypeVar("T")


class Dataset(Generic[T]):
    """A snapshot, not an iterator. `samples` is always raw, `stream` decodes."""

    _projection: tuple[str, ...] | None = None
    _attached: tuple[Index, ...] = ()
    _raw = False

    def __init__(self, repo: Repository, manifest: Manifest) -> None:
        self.repo = repo
        self.manifest = manifest

    @property
    def name(self) -> str:
        return self.manifest.name

    @cached_property
    def version(self) -> str:
        return self.manifest.version

    @property
    def meta(self) -> Row:
        return self.manifest.meta

    @property
    def description(self) -> str:
        return self.meta.get("description", "")

    @property
    def parents(self) -> dict[str, str]:
        return self.meta.get("derived_from", {})

    @property
    def codec(self) -> Codec[T] | None:
        return None if self._raw else self.repo.codec_for(self.meta.get("layout"))

    @property
    def shards(self) -> tuple[ShardInfo, ...]:
        return self.manifest.shards

    @property
    def _base(self) -> Dataset:
        return self

    @property
    def _selection_id(self) -> str | None:
        return None

    @cached_property
    def content_id(self) -> str:
        """Ordered shard identity, independent of commit time and other metadata."""
        digest = hashlib.sha256()
        for shard in self.manifest.shards:
            digest.update(bytes.fromhex(shard.digest))
        if self._selection_id is not None:
            digest.update(bytes.fromhex(self._selection_id))
        return digest.hexdigest()

    @cached_property
    def _ends(self) -> tuple[int, ...]:
        return tuple(itertools.accumulate(s.num_samples for s in self.manifest.shards))

    @property
    def _positions(self) -> Sequence[int]:
        return range(self._ends[-1] if self._ends else 0)

    def __len__(self) -> int:
        return len(self._positions)

    def __repr__(self) -> str:
        m = self.manifest
        layout = self.meta.get("layout", "raw")
        size = format_size(sum(s.size for s in self.shards))
        idx = self.index()
        state = idx.coverage if idx is not None else "not built"
        return (
            f"{type(self).__name__}({m.name}@{self.version[:12]}, {layout}, "
            f"{len(self)} samples, {len(self.shards)} shards, {size})"
            + (f"\n{self.description}" if self.description else "")
            + f"\nParent index: {state}"
        )

    def versions(self) -> list[Manifest]:
        return self.repo.versions(self.name)

    def _groups(self) -> tuple[tuple[ShardInfo, Sequence[int] | None], ...]:
        return tuple((s, None) for s in self.shards)

    def samples(
        self,
        *,
        prefetch: int = 3,
        order: str = "sequential",
        seed: int | None = None,
        fill_empty_lanes: bool = False,
        partition: str = "shard",
        filter_refs: Callable[[SampleRef], bool] | None = None,
        start_epoch: int | None = None,
    ) -> Pipeline:
        """Raw samples. By default lanes own shards; fill_empty_lanes splits
        small pools and duplicates samples only if there are too few.

        `partition="sample"` stripes one logical sequence of positions. Put
        `.shuffle(...).repeat()` directly on this source to shuffle references
        before striping continuously across passes. `filter_refs` is evaluated
        once on metadata, but removes positions *after* striping. `start_epoch`
        fixes the first pass independently of the enclosing execution epoch.
        """
        from .nodes import SampleSourceNode, SourceNode
        from .pipeline import Pipeline

        if partition == "sample":
            if fill_empty_lanes or order != "sequential" or seed is not None:
                raise ValueError(
                    "sample partitioning uses .shuffle(...) and .repeat(), "
                    "not order, seed or fill_empty_lanes"
                )
            selected = self if filter_refs is None else self.filter_refs(filter_refs)
            return Pipeline(SampleSourceNode(self, selected, prefetch, start_epoch))
        if partition != "shard":
            raise ValueError("partition must be 'shard' or 'sample'")
        if filter_refs is not None or start_epoch is not None:
            raise ValueError("filter_refs and start_epoch require partition='sample'")
        return Pipeline(SourceNode(self, prefetch, order, seed, fill_empty_lanes))

    def stream(
        self,
        *,
        prefetch: int = 3,
        order: str = "sequential",
        seed: int | None = None,
        fill_empty_lanes: bool = False,
    ) -> Pipeline:
        pipe = self.samples(
            prefetch=prefetch, order=order, seed=seed, fill_empty_lanes=fill_empty_lanes
        )
        codec = self.codec
        return pipe if codec is None else pipe.map(partial(decode, codec))

    def __iter__(self) -> Iterator[T]:
        return iter(self.stream())

    def fetch(self, *, workers: int = 8, progress: Progress | None = None) -> None:
        """Materialize the selected whole shards, not a new manifest."""
        self.repo._fetch_shards(self.name, self.shards, workers, progress)

    def ref(self, position: int) -> SampleRef:
        from .access import sample_ref

        ref = sample_ref(self._base, self._positions[position])
        return ref if self._projection is None else ref.project(self._projection)

    def refs(self) -> Iterator[SampleRef]:
        from .access import iter_refs

        if self is self._base:
            yield from iter_refs(self)
        else:
            for i in range(len(self)):
                yield self.ref(i)

    @overload
    def __getitem__(self, key: int) -> T: ...

    @overload
    def __getitem__(self, key: slice | Sequence[int]) -> DatasetView[T]: ...

    def __getitem__(self, key: int | slice | Sequence[int]) -> T | DatasetView[T]:
        if isinstance(key, slice):
            return DatasetView(self, self._positions[key])
        if isinstance(key, Sequence):
            if isinstance(key, (str, bytes)):
                raise TypeError("use by_key() for a sample key")
            return DatasetView(self, tuple(self._positions[i] for i in key))
        sample = self.ref(key).read()
        codec = self.codec
        if codec is not None:
            return codec.decode(sample)
        return sample  # type: ignore[return-value]  # Unregistered layouts stay raw.

    @property
    def raw(self) -> DatasetView[Sample]:
        return DatasetView(self, self._positions, raw=True)

    def project(self, *fields: str) -> DatasetView[Sample]:
        """A raw view: a partial record need not satisfy its original codec."""
        if not fields or len(set(fields)) != len(fields):
            raise ValueError("project requires distinct field names")
        if self._projection is not None and not set(fields) <= set(self._projection):
            raise KeyError("field outside the current projection")
        return DatasetView(self, self._positions, raw=True, projection=fields)

    def preview(self, position: int = 0, **options: Any) -> Any:
        """Never silently decode a whole sample in place of a bounded preview."""
        hook = getattr(self.codec, "preview", None)
        if hook is None:
            if options:
                raise ValueError("this codec does not implement preview")
            return self._describe(self.ref(position))
        return hook(self.ref(position), **options)

    def inspect(self, position: int = 0) -> Table:
        """Field inventory with optional codec-specific header details."""
        ref = self.ref(position)
        inspect_fields = getattr(self.codec, "inspect_fields", None)
        details = inspect_fields(ref) if inspect_fields is not None else {}
        return Table(
            (
                {"field": name, "bytes": ref.field(name).size, **details.get(name, {})}
                for name in ref.fields
            ),
            coverage=f"{self.name}@{self.version[:12]} · {ref.key}",
        )

    def _describe(self, ref: SampleRef) -> Row:
        hook = getattr(self.codec, "describe", None)
        return {
            **(hook(ref) if hook is not None else {}),
            "key": ref.key,
            "fields": list(ref.fields),
            "size": ref.size,
        }

    def _key_positions(self, keys: set[str]) -> dict[str, list[int]]:
        from .access import find_positions

        found: dict[str, list[int]] = {}
        index = self.index()
        if index is not None and index.complete:
            pairs = index.lookup(keys)
        elif len(keys) == 1 and self is self._base:
            key = next(iter(keys))
            return {key: find_positions(self, key)}
        else:
            pairs = ((ref.position, ref.key) for ref in self.refs())
        for position, key in pairs:
            if key in keys:
                found.setdefault(key, []).append(position)
        if self is not self._base and index is not None and index.complete:
            lookup = {p: k for k, places in found.items() for p in places}
            found.clear()
            for p in self._positions:
                if p in lookup:
                    found.setdefault(lookup[p], []).append(p)
        return found

    def select(self, *, keys: Iterable[str]) -> DatasetView[T]:
        """Exact keys in request order. Singular keys must be unambiguous."""
        wanted = list(keys)
        found = self._key_positions(set(wanted)) if wanted else {}
        positions = []
        for key in wanted:
            hits = found.get(key)
            if not hits:
                raise KeyError(key)
            if len(hits) > 1:
                raise ValueError(f"ambiguous key {key!r}; select by position")
            positions.append(hits[0])
        return DatasetView(self, tuple(positions))

    def by_key(self, key: str) -> T:
        return self.select(keys=[key])[0]

    def select_shards(self, selection: slice | Sequence[int]) -> DatasetView[T]:
        """Restrict to shard ordinals in this view, in the requested order."""
        groups = self._group_positions()
        wanted = (
            range(len(groups))[selection] if isinstance(selection, slice) else selection
        )
        if isinstance(wanted, range) and wanted.step == 1 and self is self._base:
            if not wanted:
                return DatasetView(self, ())
            start = self._ends[wanted.start - 1] if wanted.start else 0
            return DatasetView(self, range(start, self._ends[wanted.stop - 1]))
        return DatasetView(self, tuple(p for i in wanted for p in groups[i][1]))

    def _group_positions(self) -> tuple[tuple[int, Sequence[int]], ...]:
        return tuple(
            (i, range(end - self.shards[i].num_samples, end))
            for i, end in enumerate(self._ends)
        )

    def sample(self, n: int, *, seed: int | None = None) -> DatasetView[T]:
        return DatasetView(self, tuple(random.Random(seed).sample(self._positions, n)))

    def filter_refs(self, predicate: Callable[[SampleRef], bool]) -> DatasetView[T]:
        """Select in view order using pack metadata, without reading any fields
        unless the predicate requests them. Retains repeated ordinals."""
        return DatasetView(
            self, tuple(ref.position for ref in self.refs() if predicate(ref))
        )

    def ensure_index(
        self,
        *,
        max_shards: int | None = None,
        name: str = "default",
        version: int = 1,
        extractor: Callable[[SampleRef], Row] | None = None,
    ) -> Index:
        """Resolve a snapshot index locally, then remotely, then by extraction.

        max_shards is an absolute prefix, not a number of additional shards.
        A bounded call never fetches a potentially much larger published index.
        An existing longer local index is returned intact.
        """
        if max_shards is not None and max_shards < 1:
            raise ValueError("max_shards must be positive")
        base = self._base
        target = len(base.shards)
        if max_shards is not None:
            target = min(target, max_shards)
        idx = base.index(name, version=version)
        if idx is not None and idx.shards >= target:
            return idx
        if max_shards is None and not is_offline():
            idx = base.index(name, version=version, remote=True)
            if idx is not None and idx.complete:
                return idx
        return base.build_index(
            name=name,
            extractor=extractor,
            version=version,
            max_shards=None
            if max_shards is None
            else max(1, target - (idx.shards if idx else 0)),
        )

    def build_index(
        self,
        *,
        name: str = "default",
        extractor: Callable[[SampleRef], Row] | None = None,
        version: int = 1,
        max_shards: int | None = None,
        refresh: bool = False,
    ) -> Index:
        from .indexes import build_index

        if self is not self._base:
            raise ValueError("build indexes on the parent snapshot, not a view")
        return build_index(
            self,
            name=name,
            version=version,
            extractor=extractor,
            max_shards=max_shards,
            refresh=refresh,
        )

    def index(
        self, name: str = "default", *, version: int = 1, remote: bool = False
    ) -> Index | None:
        from .indexes import load_index

        return load_index(self._base, name=name, version=version, remote=remote)

    def publish_index(self, name: str = "default", *, version: int = 1) -> str:
        from .indexes import publish_index

        return publish_index(self._base, name=name, version=version)

    def with_index(
        self, name: str, *, version: int = 1, remote: bool = True
    ) -> DatasetView[T]:
        index = self.index(name, version=version, remote=remote)
        if index is None or not index.complete:
            raise DloadError(f"missing or incomplete index: {name}@{version}")
        return DatasetView(self, self._positions, attach=index)

    def _rows(self, *, require_complete: bool = True) -> Iterator[Row]:
        default = self.index()
        if default is not None and not default.complete and require_complete:
            raise DloadError("incomplete index; finish build_index() before filtering")
        if default is None and not self._attached:
            if require_complete:
                raise DloadError("call build_index() or attach a published index first")
            for ref in self.refs():
                yield {**self._describe(ref), "position": ref.position}
            return
        indexes = ((default,) if default is not None else ()) + self._attached
        positions = self._positions
        if default is not None and not default.complete and self is not self._base:
            positions = tuple(p for p in positions if p < default.count)
        streams = [
            idx.rows() if self is self._base else idx.rows_at(positions)
            for idx in indexes
        ]
        for group in zip(*streams, strict=True):
            p, row = group[0]
            for _, extra in group[1:]:
                row.update(extra)
            yield {**row, "position": p}

    def table(
        self,
        *,
        columns: Sequence[str] | None = None,
        limit: int | None = 32,
        offset: int = 0,
    ) -> Table:
        """Bounded metadata preview. Unbounded scans require an explicit index."""
        idx = self.index()
        coverage = idx.coverage if idx is not None else "no default index"
        if offset < 0 or (limit is not None and limit < 0):
            raise ValueError("table offset and limit must be non-negative")
        # Never decode or scan earlier records just to display a late page.
        page = self[offset:] if offset else self
        rows = page._rows(require_complete=limit is None)
        return Table(
            (
                row if columns is None else {k: row.get(k) for k in columns}
                for row in itertools.islice(rows, limit)
            ),
            coverage=coverage,
        )

    def where(
        self, *predicates: Callable[[Row], bool], **equals: Any
    ) -> DatasetView[T]:
        positions = tuple(
            row["position"] for row in self._rows() if matches(row, predicates, equals)
        )
        return DatasetView(self, positions)

    def count_by(self, name: str) -> dict[Any, int]:
        return dict(Counter(row.get(name) for row in self._rows()))

    def describe(self, name: str) -> Row:
        values = [r[name] for r in self._rows() if r.get(name) is not None]
        if not values:
            return {"count": 0}
        return {
            "count": len(values),
            "min": min(values),
            "max": max(values),
            "mean": statistics.fmean(values),
        }

    @property
    def schema(self) -> Row:
        """Report declared schema separately from observed per-field coverage."""
        result: Row = {
            "declared": self.meta.get("schema"),
            "layout": self.meta.get("layout"),
        }
        index = self.index()
        if index is not None:
            observed = Counter()
            for row in self._rows(require_complete=False):
                observed.update(row.get("fields", ()))
            result.update(observed=dict(observed), coverage=index.coverage)
        return result

    def summary(self) -> Row:
        unique = {s.digest: s.size for s in self.shards}
        return {
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "samples": len(self),
            "shards": len(unique),
            "shard_bytes": sum(unique.values()),
            "cold_bytes": sum(
                size
                for digest, size in unique.items()
                if not self.repo.cache.contains(digest)
            ),
            "parents": self.parents,
            "schema": self.schema,
        }

    def split(
        self, *, valid: float, seed: int, group_by: str | None = None
    ) -> tuple[DatasetView[T], DatasetView[T]]:
        """Split by distinct groups, preserving parent order inside each side."""
        if not 0 < valid < 1:
            raise ValueError("valid must be between zero and one")
        groups = (
            self._positions if group_by is None else [r[group_by] for r in self._rows()]
        )
        ids = list(dict.fromkeys(groups))
        if len(ids) < 2:
            raise ValueError("need at least two distinct groups")
        n = min(len(ids) - 1, max(1, round(valid * len(ids))))
        held = set(random.Random(seed).sample(ids, n))
        train, validation = [], []
        for pos, key in zip(self._positions, groups, strict=True):
            (validation if key in held else train).append(pos)
        return DatasetView(self, tuple(train)), DatasetView(self, tuple(validation))

    def export_directory(self, destination: str | Path) -> Path:
        from .files import export_directory

        return export_directory(self, Path(destination))

    def materialize(self) -> Path:
        from .files import materialize

        return materialize(self)


class DatasetView(Dataset[T]):
    """Absolute parent positions, including duplicates. No synthetic manifest."""

    def __init__(
        self,
        parent: Dataset,
        positions: Sequence[int],
        *,
        raw: bool = False,
        projection: tuple[str, ...] | None = None,
        attach: Index | None = None,
    ) -> None:
        super().__init__(parent.repo, parent.manifest)
        self.parent = parent._base
        self._ordinals = (
            positions if isinstance(positions, (tuple, range)) else tuple(positions)
        )
        self._raw = parent._raw or raw
        self._projection = projection or parent._projection
        self._attached = parent._attached + ((attach,) if attach is not None else ())

    @property
    def _base(self) -> Dataset:
        return self.parent

    @property
    def _positions(self) -> Sequence[int]:
        return self._ordinals

    @property
    def _selection_id(self) -> str:
        return self._view_digest

    @cached_property
    def _view_digest(self) -> str:
        digest = hashlib.sha256(
            json.dumps(
                [
                    self.version,
                    self._projection,
                    [idx.identity for idx in self._attached],
                ]
            ).encode()
        )
        for p in self._positions:
            digest.update(p.to_bytes(8, "little"))
        return digest.hexdigest()

    @cached_property
    def _runs(self) -> tuple[tuple[int, Sequence[int]], ...]:
        if isinstance(self._positions, range) and self._positions.step == 1:
            first, last = self._positions.start, self._positions.stop
            return tuple(
                (i, range(max(first, group.start), min(last, group.stop)))
                for i, group in self.parent._group_positions()
                if isinstance(group, range)
                and first < last
                and group.stop > first
                and group.start < last
            )
        return tuple(
            (i, tuple(group))
            for i, group in itertools.groupby(
                self._positions, lambda p: bisect_right(self._ends, p)
            )
        )

    def _group_positions(self) -> tuple[tuple[int, Sequence[int]], ...]:
        return self._runs

    @property
    def shards(self) -> tuple[ShardInfo, ...]:
        return tuple(self.manifest.shards[i] for i, _ in self._runs)

    def _groups(self) -> tuple[tuple[ShardInfo, Sequence[int] | None], ...]:
        result = []
        for i, positions in self._runs:
            shard = self.manifest.shards[i]
            start = self._ends[i] - shard.num_samples
            if isinstance(positions, range):
                local = range(positions.start - start, positions.stop - start)
                result.append(
                    (shard, None if len(local) == shard.num_samples else local)
                )
            else:
                result.append((shard, tuple(p - start for p in positions)))
        return tuple(result)
