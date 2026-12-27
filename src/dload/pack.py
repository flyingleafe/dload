"""Shard pack format: many samples in one file, msgpack index in the footer.

Layout (all little-endian):

    [payload region: field blobs, concatenated in write order]
    [index: msgpack bytes]
    [u64: byte length of the msgpack index]
    [8-byte magic: b"DLOADPK1"]

The index is a msgpack-encoded dict:

    {
        "keys": [str, ...],                       # sample keys, in order
        "samples": [                              # parallel to "keys"
            {field_name: [offset, length], ...},  # offsets into payload region
            ...
        ],
    }

Design notes:
- Footer placement lets `PackWriter` stream payload bytes without knowing
  the total up front, and lets a reader grab the index with a single
  ranged read of the file tail.
- Files are immutable once finished and content-addressed by sha256 of the
  complete file; `PackWriter.finish()` computes the digest while writing so
  the file never needs re-reading.
"""

from __future__ import annotations

import hashlib
import struct
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import cast

import msgpack

from .errors import PackFormatError

MAGIC = b"DLOADPK1"
FOOTER_SIZE = 16  # u64 index length + 8-byte magic

Sample = tuple[str, dict[str, bytes]]
"""A sample: (key, {field_name: payload_bytes})."""


def index_offset(tail: bytes, file_size: int) -> int:
    """Where the msgpack index starts in a pack of `file_size` bytes.

    `tail` is any suffix of the file that includes the footer, so a remote
    reader can fetch the end of a pack speculatively and learn from it how
    much of the index it still lacks. Raises PackFormatError on a bad footer.
    """
    if file_size < FOOTER_SIZE or len(tail) < FOOTER_SIZE:
        raise PackFormatError(
            f"pack file too small ({file_size} bytes) to contain a footer"
        )
    magic = bytes(tail[-len(MAGIC) :])
    if magic != MAGIC:
        raise PackFormatError(f"bad magic {magic!r}, expected {MAGIC!r}")
    (index_len,) = struct.unpack_from("<Q", tail, len(tail) - FOOTER_SIZE)
    start = file_size - FOOTER_SIZE - index_len
    if start < 0:
        raise PackFormatError(
            f"corrupt index length {index_len} for file of size {file_size}"
        )
    return start


@dataclass(frozen=True, slots=True, eq=False)
class PackIndex:
    """The decoded index of one pack: where every field of every sample lives.

    `keys` and `samples` are parallel, in stored order; each sample maps a
    field name to its `[offset, length]` in the payload region. Keys may
    repeat, so a position (not a key) identifies a sample. Treat instances as
    immutable: they are shared between readers.
    """

    keys: list[str]
    samples: list[dict[str, list[int]]]
    payload_size: int

    @classmethod
    def decode(cls, encoded: bytes | memoryview, payload_size: int) -> "PackIndex":
        """Parse msgpack index bytes, checking that every field lies within
        the payload region. Raises PackFormatError otherwise."""
        try:
            index = msgpack.unpackb(encoded, raw=False, strict_map_key=False)
        except Exception as e:
            raise PackFormatError(f"corrupt msgpack index: {e}") from e
        if (
            not isinstance(index, dict)
            or not isinstance(index.get("keys"), list)
            or not isinstance(index.get("samples"), list)
            or len(index["keys"]) != len(index["samples"])
        ):
            raise PackFormatError("malformed pack index")
        for position, entry in enumerate(index["samples"]):
            if type(entry) is not dict:
                raise PackFormatError(f"malformed pack index at sample {position}")
            for name, span in entry.items():
                if (
                    type(span) is not list
                    or len(span) != 2
                    or type(span[0]) is not int
                    or type(span[1]) is not int
                    or span[0] < 0
                    or span[1] < 0
                    or span[0] + span[1] > payload_size
                ):
                    raise PackFormatError(
                        f"corrupt pack index: field {name!r} of sample {position} "
                        f"has span {span!r} in a payload of {payload_size} bytes"
                    )
        return cls(index["keys"], index["samples"], payload_size)

    def __len__(self) -> int:
        return len(self.keys)

    def positions(self, key: str) -> list[int]:
        """Every position holding `key`, ascending; empty if absent."""
        found: list[int] = []
        start = 0
        while True:
            try:
                position = self.keys.index(key, start)
            except ValueError:
                return found
            found.append(position)
            start = position + 1


def read_tail(
    read_at: Callable[[int, int], bytes], size: int, *, tail_bytes: int = FOOTER_SIZE
) -> bytes:
    """Read exactly the encoded index and footer via (offset, length) reads."""
    if tail_bytes < FOOTER_SIZE or size < 0:
        raise ValueError("invalid pack size or tail smaller than footer")
    n = min(size, tail_bytes)
    tail = read_at(size - n, n)
    if len(tail) != n:
        raise PackFormatError("short read of pack footer")
    start = index_offset(tail, size)
    missing = size - n - start
    if missing <= 0:
        return tail[-missing:]
    prefix = read_at(start, missing)
    if len(prefix) != missing:
        raise PackFormatError("short read of pack index")
    return prefix + tail


def read_index(
    read_at: Callable[[int, int], bytes], size: int, *, tail_bytes: int = FOOTER_SIZE
) -> PackIndex:
    """Decode a pack over a caller-owned range reader, without populating caches."""
    tail = read_tail(read_at, size, tail_bytes=tail_bytes)
    return PackIndex.decode(memoryview(tail)[:-FOOTER_SIZE], size - len(tail))


class PackWriter:
    """Streams samples into a pack file.

    Usage:
        w = PackWriter(tmp_path)
        w.add("utt-0001", {"audio": wav, "meta": js})
        ...
        digest, size, n = w.finish()   # sha256 hex, file size, sample count

    `tell()` returns the current payload byte count so callers can cut
    shards at a target size. After `finish()` the writer is closed.
    `abort()` closes and deletes the partial file.
    """

    def __init__(self, path: Path) -> None:
        self._path = Path(path)
        self._file = self._path.open("wb")
        self._hash = hashlib.sha256()
        self._offset = 0
        self._keys: list[str] = []
        self._samples: list[dict[str, list[int]]] = []
        self._closed = False

    def _write(self, data: bytes) -> None:
        self._file.write(data)
        self._hash.update(data)

    def add(self, key: str, fields: dict[str, bytes]) -> None:
        if self._closed:
            raise ValueError("writer is closed")
        entry: dict[str, list[int]] = {}
        for name, data in fields.items():
            entry[name] = [self._offset, len(data)]
            self._write(data)
            self._offset += len(data)
        self._keys.append(key)
        self._samples.append(entry)

    def tell(self) -> int:
        return self._offset

    @property
    def num_samples(self) -> int:
        return len(self._keys)

    def finish(self) -> tuple[str, int, int]:
        if self._closed:
            raise ValueError("writer is closed")
        index = {"keys": self._keys, "samples": self._samples}
        # msgpack's stub types packb() as returning `bytes | None` to cover
        # the `stream=` overload; without one it always returns bytes.
        index_bytes = cast(bytes, msgpack.packb(index, use_bin_type=True))
        self._write(index_bytes)
        self._write(struct.pack("<Q", len(index_bytes)))
        self._write(MAGIC)
        digest = self._hash.hexdigest()
        size = self._file.tell()
        self._file.close()
        self._closed = True
        return digest, size, len(self._keys)

    def abort(self) -> None:
        if not self._closed:
            self._file.close()
            self._closed = True
        self._path.unlink(missing_ok=True)


class PackReader:
    """Reads a pack file; loads only the index eagerly, payload lazily (mmap
    or seek+read — implementation's choice, must be cheap for sequential
    full-shard iteration AND for single-sample access).

    Usage:
        with PackReader(path) as r:
            len(r)                      # sample count
            r.keys                      # list[str]
            r.index                     # the PackIndex
            r.read(i) -> Sample         # by position
            r.read(i, ["label"])        # only those fields (raises KeyError)
            r.read_key(key) -> Sample   # by key (raises KeyError); the last
                                        # one stored if the key repeats
            for key, fields in r: ...   # in stored order

    Raises PackFormatError on bad magic / truncated / corrupt index.
    """

    def __init__(self, path: Path) -> None:
        self._path = Path(path)
        self._file = self._path.open("rb")
        try:
            self.index = self._read_index()
        except Exception:
            self._file.close()
            raise

    def _read_index(self) -> PackIndex:
        size = self._file.seek(0, 2)
        self._file.seek(max(0, size - FOOTER_SIZE))
        start = index_offset(self._file.read(FOOTER_SIZE), size)
        self._file.seek(start)
        return PackIndex.decode(self._file.read(size - FOOTER_SIZE - start), start)

    @cached_property
    def _key_to_index(self) -> dict[str, int]:
        return {k: i for i, k in enumerate(self.index.keys)}

    def __len__(self) -> int:
        return len(self.index)

    @property
    def keys(self) -> list[str]:
        return list(self.index.keys)

    def read(self, index: int, fields: Sequence[str] | None = None) -> Sample:
        """The sample at `index`; with `fields`, only those are read."""
        spans = self.index.samples[index]
        payload = {}
        for name in spans if fields is None else fields:
            offset, length = spans[name]
            self._file.seek(offset)
            payload[name] = self._file.read(length)
        return self.index.keys[index], payload

    def read_key(self, key: str) -> Sample:
        try:
            index = self._key_to_index[key]
        except KeyError:
            raise KeyError(key) from None
        return self.read(index)

    def __iter__(self) -> Iterator[Sample]:
        for i in range(len(self)):
            yield self.read(i)

    def close(self) -> None:
        self._file.close()

    def __enter__(self) -> "PackReader":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
