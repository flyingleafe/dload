"""Random access to single samples without downloading their shards.

A `SampleRef` knows where one sample's fields live; a `FieldRef` reads one of
them, whole or in part. Bytes come from the shard cache when the shard is
there, and from ranged GETs of the remote otherwise. Remotes that cannot serve
ranges fall back to downloading the shard.

Locating a sample takes its pack's index, a few KB at the end of the file.
Decoded indexes are kept in memory up to a limit, and those fetched from the
remote are also written to `<cache>/pack-index/`, so a pack's index is
downloaded once per machine. These files are keyed by shard digest and so
never go stale; they do not count towards the shard budget.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import threading
import weakref
from bisect import bisect_right
from collections import OrderedDict, deque
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .errors import PackFormatError
from .io_policy import charge, propagate
from .pack import FOOTER_SIZE, PackIndex, PackReader, Sample, index_offset
from .remote import _atomic_write

if TYPE_CHECKING:
    from _typeshed import WriteableBuffer

    from .cache import PinnedShard, ShardCache
    from .dataset import Dataset
    from .manifest import ShardInfo
    from .repo import Repository

#: Fields closer together than this are fetched with one GET, gap included.
_MAX_GAP = 16 * 1024
#: Read-ahead of `FieldRef.open()`.
_STREAM_BUFFER = 64 * 1024
#: Smallest speculative read of a pack's tail.
_MIN_TAIL = 4 * 1024
#: Limit on decoded indexes held in memory, per cache.
_INDEX_MEMORY = 128 * 1024 * 1024
#: Heap bytes a decoded index takes per byte of its msgpack encoding.
_DECODED_RATIO = 12
#: Indexes loaded ahead while walking a whole dataset.
_INDEX_WINDOW = 8
_CHECKSUM_SIZE = hashlib.sha256().digest_size


# -- shard bytes ---------------------------------------------------------------


def _pin_local(repo: "Repository", shard: "ShardInfo") -> "PinnedShard | None":
    """The shard's local file, or None when it should be read by range."""
    pinned = repo.cache.pin_existing(shard.digest)
    if pinned is None and not hasattr(repo.remote, "get_range"):
        return repo.open_shard(shard)
    return pinned


def _get_range(
    repo: "Repository", shard: "ShardInfo", offset: int, length: int
) -> bytes:
    from .repo import _shard_key

    remote: Any = repo.remote  # get_range is optional on the Remote protocol
    return remote.get_range(_shard_key(shard.digest), offset, length, size=shard.size)


def _coalesce(spans: Sequence[Sequence[int]]) -> list[tuple[int, int, list[int]]]:
    """Group nearby non-empty spans into `(start, end, span numbers)` runs."""
    runs: list[tuple[int, int, list[int]]] = []
    for i in sorted(range(len(spans)), key=lambda i: spans[i][0]):
        offset, length = spans[i]
        if not length:
            continue
        if runs and offset - runs[-1][1] <= _MAX_GAP:
            start, end, members = runs[-1]
            members.append(i)
            runs[-1] = (start, max(end, offset + length), members)
        else:
            runs.append((offset, offset + length, [i]))
    return runs


def _read_spans(
    repo: "Repository", shard: "ShardInfo", spans: Sequence[Sequence[int]]
) -> list[bytes]:
    """The bytes of each `[offset, length]` span, in the order given."""
    total = sum(length for _, length in spans)
    out = [b""] * len(spans)
    if not total:
        return out
    pinned = _pin_local(repo, shard)
    if pinned is not None:
        with pinned as path, path.open("rb") as f:
            for i, (offset, length) in enumerate(spans):
                f.seek(offset)
                out[i] = f.read(length)
        charge(total, remote=False)
        return out
    for start, end, members in _coalesce(spans):
        data = _get_range(repo, shard, start, end - start)
        if len(members) == 1:
            out[members[0]] = data
            continue
        view = memoryview(data)
        for i in members:
            offset, length = spans[i]
            out[i] = bytes(view[offset - start : offset - start + length])
    return out


# -- pack indexes --------------------------------------------------------------


class _IndexCache:
    """Pack indexes by shard digest: an LRU in memory over files on disk."""

    def __init__(self, root: Path) -> None:
        self._root = root / "pack-index"
        self._lock = threading.Lock()
        self._loaded: OrderedDict[str, tuple[PackIndex, int]] = OrderedDict()
        self._memory = 0
        # Threads missing the same index wait for one load. Striped, so the
        # set of locks stays bounded.
        self._loading = [threading.Lock() for _ in range(64)]

    def get(self, repo: "Repository", shard: "ShardInfo") -> PackIndex:
        index = self._recall(shard.digest)
        if index is not None:
            return index
        with self._loading[hash(shard.digest) % len(self._loading)]:
            index = self._recall(shard.digest)
            if index is None:
                index = self._load(repo, shard)
                self._remember(shard, index)
            return index

    def _recall(self, digest: str) -> PackIndex | None:
        with self._lock:
            entry = self._loaded.get(digest)
            if entry is None:
                return None
            self._loaded.move_to_end(digest)
            return entry[0]

    def _remember(self, shard: "ShardInfo", index: PackIndex) -> None:
        cost = (shard.size - index.payload_size) * _DECODED_RATIO
        with self._lock:
            self._loaded[shard.digest] = (index, cost)
            self._memory += cost
            while self._memory > _INDEX_MEMORY and len(self._loaded) > 1:
                self._memory -= self._loaded.popitem(last=False)[1][1]

    def _load(self, repo: "Repository", shard: "ShardInfo") -> PackIndex:
        saved = self._root / shard.digest[:2] / shard.digest
        tail = self._load_saved(saved)
        if tail is not None:
            charge(len(tail), remote=False)
            return _decode_tail(tail, shard.size)
        pinned = _pin_local(repo, shard)
        if pinned is not None:
            with pinned as path, PackReader(path) as reader:
                charge(shard.size - reader.index.payload_size, remote=False)
                return reader.index
        tail = _fetch_tail(repo, shard)
        index = _decode_tail(tail, shard.size)
        content = hashlib.sha256(tail).digest() + tail
        _atomic_write(saved, lambda tmp: tmp.write_bytes(content))
        return index

    @staticmethod
    def _load_saved(path: Path) -> memoryview | None:
        """The saved tail, or None when missing or damaged."""
        try:
            content = memoryview(path.read_bytes())
        except FileNotFoundError:
            return None
        tail = content[_CHECKSUM_SIZE:]
        if hashlib.sha256(tail).digest() != content[:_CHECKSUM_SIZE]:
            return None
        return tail


def _decode_tail(tail: bytes | memoryview, file_size: int) -> PackIndex:
    """Decode `tail`, which is exactly a pack's index and footer."""
    return PackIndex.decode(memoryview(tail)[:-FOOTER_SIZE], file_size - len(tail))


def _fetch_tail(repo: "Repository", shard: "ShardInfo") -> bytes:
    """Download a pack's index and footer: one GET when the guess at the
    index size is large enough, two otherwise."""
    size = shard.size
    guess = min(size, max(_MIN_TAIL, min(128 * shard.num_samples, size // 8)))
    tail = _get_range(repo, shard, size - guess, guess)
    start = index_offset(tail, size)
    missing = size - guess - start
    if missing > 0:
        return _get_range(repo, shard, start, missing) + tail
    return tail[-missing:]


# Keyed by the ShardCache rather than stored on it, so pickled repositories
# do not carry decoded indexes into every worker.
_index_caches: weakref.WeakKeyDictionary[ShardCache, _IndexCache] = (
    weakref.WeakKeyDictionary()
)
_index_caches_lock = threading.Lock()


def _reset_index_caches() -> None:
    global _index_caches, _index_caches_lock
    _index_caches = weakref.WeakKeyDictionary()
    _index_caches_lock = threading.Lock()


if hasattr(os, "register_at_fork"):
    # Other threads may hold any of the locks at the moment of the fork.
    os.register_at_fork(after_in_child=_reset_index_caches)


def pack_index(repo: "Repository", shard: "ShardInfo") -> PackIndex:
    """The shard's index, downloading no more than the end of the pack."""
    with _index_caches_lock:
        cache = _index_caches.get(repo.cache)
        if cache is None:
            cache = _index_caches[repo.cache] = _IndexCache(repo.cache.root)
    index = cache.get(repo, shard)
    if len(index) != shard.num_samples:
        raise PackFormatError(
            f"shard {shard.digest} holds {len(index)} samples, "
            f"its manifest says {shard.num_samples}"
        )
    return index


def _pack_indexes(ds: "Dataset") -> Iterator[PackIndex]:
    """The index of every shard of the whole dataset, in manifest order,
    loading further ahead the longer the caller keeps going."""
    shards = ds.manifest.shards
    pending: deque[Future[PackIndex]] = deque()
    submitted = 0
    window = 1
    with ThreadPoolExecutor(_INDEX_WINDOW, "dload-index") as pool:
        try:
            while pending or submitted < len(shards):
                while submitted < len(shards) and len(pending) < window:
                    pending.append(
                        pool.submit(propagate(pack_index), ds.repo, shards[submitted])
                    )
                    submitted += 1
                yield pending.popleft().result()
                window = min(2 * window, _INDEX_WINDOW)
        finally:
            for future in pending:
                future.cancel()


# -- references ----------------------------------------------------------------


class _FieldStream(io.RawIOBase):
    """Unbuffered file over one field; every read is a ranged read."""

    def __init__(self, source: "FieldRef") -> None:
        super().__init__()
        self._source = source
        self._position = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._position

    def seek(self, offset: int, whence: int = io.SEEK_SET, /) -> int:
        if whence == io.SEEK_CUR:
            offset += self._position
        elif whence == io.SEEK_END:
            offset += self._source.size
        elif whence != io.SEEK_SET:
            raise ValueError(f"unsupported whence {whence!r}")
        if offset < 0:
            raise ValueError(f"negative seek position {offset}")
        self._position = offset
        return offset

    def readinto(self, buffer: "WriteableBuffer", /) -> int:
        view = memoryview(buffer).cast("B")
        data = self._source.read_range(self._position, len(view))
        view[: len(data)] = data
        self._position += len(data)
        return len(data)

    def readall(self) -> bytes:
        # The inherited version issues many small reads.
        data = self._source.read_range(self._position, self._source.size)
        self._position += len(data)
        return data


@dataclass(frozen=True, slots=True)
class FieldRef:
    """One field of one sample; nothing is read until asked for."""

    name: str
    size: int
    _offset: int = field(repr=False)
    _shard: "ShardInfo" = field(repr=False)
    _repo: "Repository" = field(repr=False, compare=False)

    def read(self) -> bytes:
        return self.read_range(0, self.size)

    def read_range(self, offset: int, length: int) -> bytes:
        """Up to `length` bytes from `offset`; short at the end of the field,
        like reading a file."""
        if offset < 0 or length < 0:
            raise ValueError(f"negative offset or length: {offset}, {length}")
        length = min(length, self.size - offset)
        if length <= 0:
            return b""
        span = (self._offset + offset, length)
        return _read_spans(self._repo, self._shard, [span])[0]

    def open(self) -> io.BufferedReader:
        """A seekable binary file that fetches the parts being read."""
        return io.BufferedReader(_FieldStream(self), _STREAM_BUFFER)

    def json(self) -> Any:
        return json.loads(self.read())


@dataclass(frozen=True, slots=True)
class SampleRef:
    """Where one sample lives, identified by dataset version and position.

    `position` counts from the start of the whole dataset. `size` is the
    total size of the fields in bytes.
    """

    key: str
    position: int
    dataset_version: str
    shard_index: int
    size: int
    _spans: Mapping[str, Sequence[int]] = field(repr=False, compare=False)
    _shard: "ShardInfo" = field(repr=False, compare=False)
    _repo: "Repository" = field(repr=False, compare=False)

    @property
    def fields(self) -> tuple[str, ...]:
        return tuple(self._spans)

    def field(self, name: str) -> FieldRef:
        """Raises KeyError if the sample has no such field."""
        offset, length = self._spans[name]
        return FieldRef(name, length, offset, self._shard, self._repo)

    def project(self, fields: Sequence[str]) -> SampleRef:
        """Restrict the reference itself, not just a subsequent read()."""
        spans = {name: self._spans[name] for name in fields}
        return replace(self, _spans=spans, size=sum(n for _, n in spans.values()))

    def read(self, fields: Sequence[str] | None = None) -> Sample:
        """The sample, or only the named `fields` of it, reading neighbouring
        fields together. Raises KeyError if a field is missing."""
        names = self.fields if fields is None else fields
        spans = [self._spans[name] for name in names]
        return self.key, dict(zip(names, _read_spans(self._repo, self._shard, spans)))


def _make_ref(
    ds: "Dataset",
    version: str,
    shard_index: int,
    start: int,
    index: PackIndex,
    local: int,
) -> SampleRef:
    spans = index.samples[local]
    return SampleRef(
        key=index.keys[local],
        position=start + local,
        dataset_version=version,
        shard_index=shard_index,
        size=sum(length for _, length in spans.values()),
        _spans=spans,
        _shard=ds.manifest.shards[shard_index],
        _repo=ds.repo,
    )


def sample_ref(ds: "Dataset", position: int) -> SampleRef:
    """The sample at `position` of the whole dataset, whatever `ds` selects.
    `position` must be in range."""
    shard_index = bisect_right(ds._ends, position)
    start = ds._ends[shard_index - 1] if shard_index else 0
    index = pack_index(ds.repo, ds.manifest.shards[shard_index])
    return _make_ref(ds, ds.version, shard_index, start, index, position - start)


def iter_refs(ds: "Dataset") -> Iterator[SampleRef]:
    """Every sample of the whole dataset in stored order, whatever `ds`
    selects. Reads indexes only."""
    version = ds.version
    start = 0
    for shard_index, index in enumerate(_pack_indexes(ds)):
        for local in range(len(index)):
            yield _make_ref(ds, version, shard_index, start, index, local)
        start += len(index)


def find_positions(ds: "Dataset", key: str) -> list[int]:
    """Positions of every sample of the whole dataset stored under `key`,
    ascending; empty if there is none."""
    found: list[int] = []
    start = 0
    for index in _pack_indexes(ds):
        found.extend(start + local for local in index.positions(key))
        start += len(index)
    return found
