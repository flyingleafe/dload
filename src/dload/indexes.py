"""Semantic indexes: one JSON row per sample of an exact dataset version.

An index caches what an *extractor* says about every sample (keys, labels,
durations, custom annotations) so it can be queried without touching payload
bytes. It is identified by dataset version + index name + extractor version;
nothing is ever reused across dataset versions.

Locally an index is an SQLite file that is immutable once visible: building,
extending and importing all write a temp sibling and atomically rename it.

    <cache>/indexes/<dataset version>/<index name>/v<extractor version>.sqlite

A complete index can be published for other machines as gzipped JSON lines (a
header, then one row per sample). SQLite files never cross the network: a
crafted database is an attack surface, JSON rows are only data.

    indexes/<dataset>/<dataset version>/<index name>/v<extractor version>.jsonl.gz

Coverage is always a prefix of the snapshot's shards. The identity is a sha256
chained over the header and each covered shard's rows, so it depends neither on
how many calls built the index nor on whether it was built or downloaded.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import re
import shutil
import sqlite3
import zlib
from collections import deque
from collections.abc import Callable, Generator, Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing, contextmanager
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, cast

from .cache import _DigestLock
from .errors import DloadError, IntegrityError, NotFoundError
from .io_policy import propagate
from .remote import _atomic_write

if TYPE_CHECKING:
    from .access import SampleRef
    from .repo import Dataset

INDEX_FORMAT_VERSION = 1

#: Upper bound for one encoded row, enforced when building and importing.
MAX_ROW_BYTES = 16 * 1024 * 1024

#: Samples of an uncached shard described at once, each by ranged reads.
_WORKERS = 16

_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._-]*")

_SCHEMA = """
PRAGMA journal_mode = MEMORY;
PRAGMA synchronous = OFF;
CREATE TABLE header (value TEXT NOT NULL);
CREATE TABLE shards (shard INTEGER PRIMARY KEY, identity TEXT NOT NULL);
CREATE TABLE rows (
    position INTEGER PRIMARY KEY, key TEXT NOT NULL, data TEXT NOT NULL
);
"""

Extractor = Callable[["SampleRef"], dict[str, Any]]

#: A sample key and the JSON encoding of its row.
_Line = tuple[str, bytes]


def index_prefix(dataset: str, version: str | None = None) -> str:
    """Remote key prefix of every published index of a dataset, or of one
    (full) dataset version."""
    prefix = f"indexes/{dataset}/"
    return prefix if version is None else f"{prefix}{version}/"


@dataclass(frozen=True, slots=True)
class Index:
    """Read handle to a local index; picklable, holds no open file.

    The handle describes the rows present when it was created. Extending the
    index later does not change it; rebuilding it with different rows makes
    reads raise `IntegrityError`.
    """

    path: Path
    identity: str  # sha256 hex of the header and all covered rows
    count: int  # samples covered
    total: int  # samples in the snapshot
    shards: int  # shards covered
    total_shards: int  # shards in the snapshot

    @property
    def complete(self) -> bool:
        return self.shards == self.total_shards

    @property
    def coverage(self) -> str:
        return (
            f"{self.shards}/{self.total_shards} shards, "
            f"{self.count}/{self.total} samples"
        )

    def __len__(self) -> int:
        return self.count

    def rows(self) -> Iterator[tuple[int, dict[str, Any]]]:
        """(absolute position, row) for every covered sample, in order."""
        with self._connect() as conn:
            for position, text in conn.execute(
                "SELECT position, data FROM rows WHERE position < ? ORDER BY position",
                (self.count,),
            ):
                yield position, json.loads(text)

    def rows_at(self, positions: Iterable[int]) -> Iterator[tuple[int, dict[str, Any]]]:
        """Like `rows()` for `positions` in the order given, repeats included.
        Positions that are not covered are skipped."""
        with self._connect() as conn:
            for position in positions:
                if 0 <= position < self.count:
                    (text,) = conn.execute(
                        "SELECT data FROM rows WHERE position = ?", (position,)
                    ).fetchone()
                    yield position, json.loads(text)

    def row(self, position: int) -> dict[str, Any]:
        """One row, or KeyError if it is not covered. Opens the file each
        time; use `rows_at()` for more than a few."""
        for _, row in self.rows_at((position,)):
            return row
        raise KeyError(f"position {position} is not indexed ({self.coverage})")

    def lookup(self, keys: Iterable[str]) -> Iterator[tuple[int, str]]:
        """(absolute position, key) of every covered sample stored under one
        of `keys`, without scanning; positions of one key are ascending."""
        with self._connect() as conn:
            for key in keys:
                for (position,) in conn.execute(
                    "SELECT position FROM rows WHERE key = ? AND position < ? "
                    "ORDER BY position",
                    (key, self.count),
                ):
                    yield position, key

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        with _reading(self.path) as conn:
            if self.shards:
                found = conn.execute(
                    "SELECT identity FROM shards WHERE shard = ?", (self.shards - 1,)
                ).fetchone()
                if found != (self.identity,):
                    raise IntegrityError(
                        f"index {self.path} was rebuilt with different rows; load it again"
                    )
            yield conn


def build_index(
    ds: "Dataset",
    *,
    name: str = "default",
    extractor: Extractor | None = None,
    version: int = 1,
    max_shards: int | None = None,
    refresh: bool = False,
    rows: Iterable[dict[str, Any]] | None = None,
) -> Index:
    """Build, or continue building, the local index of a whole snapshot.

    `extractor(ref)` returns the row of one sample: a dict with string keys
    and JSON values (numpy scalars and arrays are converted). It defaults to
    the dataset's own description. Every row carries the sample key as "key",
    added when the extractor leaves it out. Bump `version` when its output
    changes: an existing index is never compared against the extractor.
    Samples of shards that are not cached are described in several threads,
    reading only the ranges the extractor asks for.

    `max_shards` bounds how many *further* shards this call indexes; call
    again to continue. If extraction fails, shards already finished are kept
    and the next call resumes after them. `refresh` starts from scratch and
    replaces the old index only on success.

    `rows` supplies prepared rows instead, exactly one per sample in commit
    order and each with its "key"; samples are then not read at all.
    """
    if rows is not None and (extractor is not None or max_shards is not None):
        raise ValueError("rows= cannot be combined with extractor= or max_shards=")
    if max_shards is not None and max_shards < 1:
        raise ValueError(f"max_shards must be >= 1, got {max_shards}")
    target = _Target.of(ds, name, version)
    with target.lock():
        existing = None if refresh else target.open()
        if existing is not None and existing.complete:
            return existing
        if rows is not None:
            target.write(None, _encoded(rows))
        else:
            describe = extractor or ds._describe
            with closing(_extracted(ds, describe, existing, max_shards)) as extracted:
                target.write(
                    existing,
                    _encoded(extracted, existing.count if existing else 0),
                    max_shards=max_shards,
                    keep_finished=not refresh,
                )
        return target.require()


def _extracted(
    ds: "Dataset", describe: Extractor, base: Index | None, max_shards: int | None
) -> Generator[dict[str, Any]]:
    """Rows of the samples after `base`, in stored order. Never works ahead
    into another shard, so a consumer stopping between shards wastes nothing."""

    def row(ref: "SampleRef") -> dict[str, Any]:
        return _keyed(describe(ref), ref.key)

    first, start = (base.shards, base.count) if base else (0, 0)
    # refs() also loads pack indexes ahead, right only when all are needed.
    refs = (
        ds.refs()
        if first == 0 and max_shards is None
        else map(ds.ref, range(start, len(ds)))
    )
    in_thread = propagate(row)
    pending: deque[Future[dict[str, Any]]] = deque()
    with ThreadPoolExecutor(_WORKERS, "dload-extract") as pool:
        try:
            for shard in ds.manifest.shards[first:]:
                shard_refs = islice(refs, shard.num_samples)
                if ds.repo.cache.contains(shard.digest) or not hasattr(
                    ds.repo.remote, "get_range"
                ):
                    yield from map(row, shard_refs)
                    continue
                for ref in shard_refs:
                    pending.append(pool.submit(in_thread, ref))
                    if len(pending) >= 2 * _WORKERS:
                        yield pending.popleft().result()
                while pending:
                    yield pending.popleft().result()
        finally:
            for future in pending:
                future.cancel()


def load_index(
    ds: "Dataset", *, name: str = "default", version: int = 1, remote: bool = False
) -> Index | None:
    """The local index, possibly incomplete, or None if there is none.

    With `remote=True`, a published index is downloaded and validated unless
    the local one is already complete.
    """
    target = _Target.of(ds, name, version)
    if not remote:
        return target.open()
    with target.lock():
        index = target.open()
        if index is not None and index.complete:
            return index
        try:
            ds.repo.remote.get_to_file(target.key, target.archive)
            target.load_archive()
        except NotFoundError:
            return index
        finally:
            target.archive.unlink(missing_ok=True)
        return target.require()


def publish_index(ds: "Dataset", *, name: str = "default", version: int = 1) -> str:
    """Upload the complete local index; returns its remote key.

    Published indexes are immutable: publishing identical rows again is a
    no-op, publishing different rows under the same version raises.
    """
    target = _Target.of(ds, name, version)
    remote = ds.repo.remote
    with target.lock():
        index = target.open()
        if index is None:
            raise NotFoundError(f"{target.label} has not been built")
        if not index.complete:
            raise DloadError(
                f"{target.label} is incomplete ({index.coverage}); "
                f"finish it before publishing"
            )
        try:
            if not remote.exists(target.key):
                target.save_archive(index)
                create = getattr(remote, "put_if_absent", None)
                if create is None:
                    remote.put_file(target.key, target.archive)
                    return target.key
                if create(target.key, target.archive):
                    return target.key
            remote.get_to_file(target.key, target.archive)
            with target.reading_archive() as (_, identity):
                if identity != index.identity:
                    raise DloadError(
                        f"{target.label} is already published with different "
                        f"rows; build and publish it under a new version"
                    )
        finally:
            target.archive.unlink(missing_ok=True)
    return target.key


@dataclass(frozen=True, slots=True)
class _Target:
    """Where one index lives and what it has to match."""

    label: str
    path: Path
    key: str
    header: dict[str, Any]
    shard_samples: tuple[int, ...]

    @classmethod
    def of(cls, ds: "Dataset", name: str, version: int) -> "_Target":
        if not _NAME.fullmatch(name):
            raise ValueError(f"invalid index name {name!r}")
        if isinstance(version, bool) or not isinstance(version, int) or version < 0:
            raise ValueError(f"index version must be an integer >= 0, got {version!r}")
        if ds._selection_id is not None:
            raise ValueError("indexes cover whole snapshots, not views of them")
        snapshot = ds.version
        return cls(
            label=f"index {name!r} v{version} of {ds.name}@{snapshot[:12]}",
            path=ds.repo.cache.root
            / "indexes"
            / snapshot
            / name
            / f"v{version}.sqlite",
            key=f"{index_prefix(ds.name, snapshot)}{name}/v{version}.jsonl.gz",
            header={
                "format": INDEX_FORMAT_VERSION,
                "dataset": ds.name,
                "dataset_version": snapshot,
                "name": name,
                "version": version,
            },
            shard_samples=tuple(s.num_samples for s in ds.manifest.shards),
        )

    @property
    def archive(self) -> Path:
        """Scratch file for transfers; only touch it while holding the lock."""
        return self.path.with_suffix(".jsonl.gz")

    @property
    def num_samples(self) -> int:
        return sum(self.shard_samples)

    @property
    def seed(self) -> str:
        """Identity of the index with no shard covered."""
        return hashlib.sha256(_dumps(self.header).encode()).hexdigest()

    @contextmanager
    def lock(self) -> Iterator[None]:
        """One writer at a time, across threads and processes."""
        lock = _DigestLock(self.path.with_suffix(".lock"))
        try:
            lock.acquire_exclusive(math.inf)
            yield
        finally:
            lock.close()

    # -- local database ------------------------------------------------------

    def open(self) -> Index | None:
        if not self.path.exists():
            return None
        with _reading(self.path) as conn:
            header = conn.execute("SELECT value FROM header").fetchone()
            if header != (_dumps(self.header),):
                raise IntegrityError(
                    f"{self.path} is not {self.label}; rebuild it with refresh=True"
                )
            last = conn.execute(
                "SELECT shard, identity FROM shards ORDER BY shard DESC LIMIT 1"
            ).fetchone()
        covered, identity = (last[0] + 1, last[1]) if last else (0, self.seed)
        return Index(
            path=self.path,
            identity=identity,
            count=sum(self.shard_samples[:covered]),
            total=self.num_samples,
            shards=covered,
            total_shards=len(self.shard_samples),
        )

    def require(self) -> Index:
        index = self.open()
        assert index is not None
        return index

    def write(
        self,
        base: Index | None,
        lines: Iterator[_Line],
        *,
        max_shards: int | None = None,
        keep_finished: bool = False,
        identity: str | None = None,
    ) -> None:
        """Install `base` extended by `lines`, the encoded rows that follow it.

        Without `max_shards`, `lines` must end exactly with the snapshot.
        `identity` is the expected result, if known. On failure nothing is
        installed, unless `keep_finished` and a new shard was finished.
        """
        first = base.shards if base else 0
        remaining = len(self.shard_samples) - first
        stop = first + min(remaining, max_shards or remaining)
        failure: BaseException | None = None

        def fill(tmp: Path) -> None:
            nonlocal failure
            if base is not None:
                shutil.copyfile(base.path, tmp)
            with closing(sqlite3.connect(tmp)) as conn:
                if base is None:
                    conn.executescript(_SCHEMA)
                    with conn:
                        conn.execute(
                            "INSERT INTO header VALUES (?)", (_dumps(self.header),)
                        )
                else:
                    conn.executescript(
                        "PRAGMA journal_mode = MEMORY; PRAGMA synchronous = OFF;"
                    )
                chain = base.identity if base else self.seed
                start = base.count if base else 0
                done = first
                try:
                    for shard in range(first, stop):
                        count = self.shard_samples[shard]
                        chain = _add_shard(conn, shard, start, count, lines, chain)
                        start += count
                        done += 1
                    if max_shards is None and next(lines, None) is not None:
                        raise ValueError(
                            f"{self.label}: more rows than the {self.num_samples} samples"
                        )
                    if identity is not None and chain != identity:
                        raise IntegrityError(
                            f"{self.label}: rows do not match their digest"
                        )
                except BaseException as e:
                    if not keep_finished or done == first:
                        raise
                    failure = e
                # Sorting all keys once is faster than inserting them unsorted.
                conn.execute("CREATE INDEX IF NOT EXISTS rows_by_key ON rows (key)")
            with tmp.open("rb") as f:
                os.fsync(f.fileno())

        _atomic_write(self.path, fill)
        if failure is not None:
            raise failure

    # -- published archive ---------------------------------------------------

    def save_archive(self, index: Index) -> None:
        head = _dumps({**self.header, "identity": index.identity})
        with (
            index._connect() as conn,
            self.archive.open("wb") as raw,
            gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as out,
        ):
            out.write(head.encode() + b"\n")
            for (text,) in conn.execute("SELECT data FROM rows ORDER BY position"):
                out.write(text.encode() + b"\n")

    @contextmanager
    def reading_archive(self) -> Iterator[tuple[BinaryIO, str]]:
        """(stream positioned at the first row, claimed identity). Everything
        in the file is untrusted; damage surfaces as `IntegrityError`."""
        try:
            with gzip.open(self.archive, "rb") as stream:
                head = _parse(_read_line(cast(BinaryIO, stream)))
                identity = head.pop("identity", None)
                if head != self.header or not isinstance(identity, str):
                    raise IntegrityError(
                        f"remote object {self.key} is not {self.label}"
                    )
                yield cast(BinaryIO, stream), identity
        except (EOFError, gzip.BadGzipFile, zlib.error, ValueError) as e:
            raise IntegrityError(f"corrupt remote object {self.key}: {e}") from e

    def load_archive(self) -> None:
        def lines(stream: BinaryIO) -> Iterator[_Line]:
            while line := _read_line(stream):
                key = _parse(line).get("key")
                if not isinstance(key, str):
                    raise ValueError("row has no sample key")
                yield key, line

        with self.reading_archive() as (stream, identity):
            self.write(None, lines(stream), identity=identity)


@contextmanager
def _reading(path: Path) -> Iterator[sqlite3.Connection]:
    """Read-only connection. Visible files never change, so SQLite can skip
    locking and an open connection outlives a concurrent replacement."""
    uri = f"{path.absolute().as_uri()}?mode=ro&immutable=1"
    try:
        # Row iterators may be finished or collected in another thread.
        with closing(sqlite3.connect(uri, uri=True, check_same_thread=False)) as conn:
            yield conn
    except sqlite3.DatabaseError as e:
        raise IntegrityError(
            f"cannot read index {path}: {e}; rebuild it with refresh=True"
        ) from e


def _add_shard(
    conn: sqlite3.Connection,
    shard: int,
    start: int,
    count: int,
    lines: Iterator[_Line],
    identity: str,
) -> str:
    """Insert the next `count` rows in one transaction; returns the identity
    extended by them."""
    digest = hashlib.sha256(identity.encode())

    def records() -> Iterator[tuple[int, str, str]]:
        for position in range(start, start + count):
            entry = next(lines, None)
            if entry is None:
                raise ValueError(f"index rows end at position {position}")
            key, line = entry
            digest.update(line)
            digest.update(b"\n")
            yield position, key, line.decode()

    with conn:
        conn.executemany("INSERT INTO rows VALUES (?, ?, ?)", records())
        identity = digest.hexdigest()
        conn.execute("INSERT INTO shards VALUES (?, ?)", (shard, identity))
    return identity


def _dumps(value: Any) -> str:
    # ASCII output: one row is one line, and lone surrogates survive.
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), default=_plain_value
    )


def _plain_value(value: Any) -> Any:
    """Numpy scalars and arrays, without importing numpy."""
    if hasattr(value, "tolist"):
        return value.tolist()
    raise TypeError(f"{type(value).__name__} is not JSON serializable")


def _keyed(row: dict[str, Any], key: str) -> dict[str, Any]:
    if not isinstance(row, dict):
        raise ValueError(f"extractor returned {type(row).__name__} for {key!r}")
    if "key" not in row:
        return {"key": key, **row}
    if row["key"] != key:
        raise ValueError(f"extractor returned key {row['key']!r} for {key!r}")
    return row


def _encoded(rows: Iterable[dict[str, Any]], start: int = 0) -> Iterator[_Line]:
    for position, row in enumerate(rows, start):
        if not isinstance(row, dict) or not all(isinstance(k, str) for k in row):
            raise ValueError(f"index row {position} is not a dict with string keys")
        if not isinstance(row.get("key"), str):
            raise ValueError(f"index row {position} has no sample key")
        try:
            line = _dumps(row).encode()
        except (TypeError, ValueError) as e:
            raise ValueError(f"index row {position}: {e}") from e
        if len(line) > MAX_ROW_BYTES:
            raise ValueError(
                f"index row {position} is {len(line)} bytes, limit is {MAX_ROW_BYTES}"
            )
        yield row["key"], line


def _read_line(stream: BinaryIO) -> bytes:
    """Next line without its newline; empty at the end of the stream."""
    line = stream.readline(MAX_ROW_BYTES + 2)
    if not line:
        return line
    if len(line) == 1 or not line.endswith(b"\n"):
        raise ValueError("malformed or oversized line")
    return line[:-1]


def _parse(line: bytes) -> dict[str, Any]:
    try:
        value = json.loads(line.decode())
    except RecursionError:
        raise ValueError("row is nested too deeply") from None
    if not isinstance(value, dict):
        raise ValueError("row is not a JSON object")
    return value
