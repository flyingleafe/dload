"""Storage backends: the `Remote` protocol, S3/R2 implementation, and a
filesystem-backed implementation for tests.

Keys are forward-slash paths relative to the configured prefix (the
implementations prepend the prefix). All methods raise
dload.errors.RemoteError (NotFoundError for missing keys).

Both implementations also offer two optional capabilities, which callers
must check for because the protocol does not require them:

    get_range(key, offset, length, *, size) -> bytes
    put_if_absent(key, data) -> bool

Every operation reports to `io_policy`, which may veto it.
"""

from __future__ import annotations

import io
import os
import random
import shutil
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import IO, Any, NamedTuple, Protocol, runtime_checkable

import boto3
from boto3.exceptions import Boto3Error
from botocore.config import Config as BotoConfig
from botocore.exceptions import (
    BotoCoreError,
    ClientError,
    FlexibleChecksumError,
    HTTPClientError,
    IncompleteReadError,
)
from urllib3.exceptions import HTTPError as Urllib3Error

from . import io_policy
from .errors import NotFoundError, RemoteError


@runtime_checkable
class Remote(Protocol):
    def get_bytes(self, key: str) -> bytes: ...

    def get_to_file(self, key: str, dest: Path) -> None:
        """Download to `dest` (parent dirs created; write to a temp sibling
        then atomic-rename so readers never observe partial files)."""
        ...

    def put_bytes(self, key: str, data: bytes) -> None: ...

    def put_file(self, key: str, src: Path) -> None: ...

    def exists(self, key: str) -> bool: ...

    def size(self, key: str) -> int: ...

    def list(self, prefix: str = "") -> Iterator[str]:
        """All keys under `prefix` (relative keys, prefix included)."""
        ...

    def delete(self, key: str) -> None:
        """Idempotent: deleting a missing key is not an error."""
        ...


def _atomic_write(dest: Path, write: Callable[[Path], object]) -> None:
    """Run `write` against a temp sibling of `dest`, then atomic-rename it
    into place so readers never observe partial files; the temp file is
    removed on failure."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / f".{dest.name}.tmp-{uuid.uuid4().hex}"
    try:
        write(tmp)
        os.replace(tmp, dest)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _check_bounds(key: str, offset: int, length: int, size: int) -> None:
    if offset < 0 or length < 0 or offset + length > size:
        raise ValueError(
            f"range [{offset}, {offset + length}) is outside {key} ({size} bytes)"
        )


_CHUNK_SIZE = 1 << 20

#: Pauses before re-requesting a response body that broke mid-transfer.
#: Failures before the body starts are already retried by botocore.
_BODY_RETRY_DELAYS_S = (0.1, 0.5, 1.0, 2.0)

#: What reading a response body can raise when the connection is at fault.
_BODY_ERRORS = (
    HTTPClientError,
    IncompleteReadError,
    FlexibleChecksumError,
    Urllib3Error,
    OSError,
)

# boto3's default session is not safe for concurrent client creation.
_client_lock = threading.Lock()


def _reset_client_lock() -> None:
    global _client_lock
    _client_lock = threading.Lock()


if hasattr(os, "register_at_fork"):
    # Another thread may hold the lock at the moment of the fork.
    os.register_at_fork(after_in_child=_reset_client_lock)


def _count_attempt(**_kwargs: object) -> None:
    io_policy.charge_request()


class _Span(NamedTuple):
    """A byte range of an object of `size` bytes."""

    offset: int
    length: int
    size: int


def _check_partial(resp: dict[str, Any], key: str, span: _Span) -> None:
    """Reject a response that is not exactly `span`. A server that ignores
    Range answers 200 with the whole object, which must not be read."""
    status = resp.get("ResponseMetadata", {}).get("HTTPStatusCode")
    want = f"bytes {span.offset}-{span.offset + span.length - 1}/{span.size}"
    got = resp.get("ContentRange")
    if status != 206 or got != want or resp.get("ContentLength") != span.length:
        raise RemoteError(
            f"bad range response for {key}: wanted {want!r} ({span.length} bytes), "
            f"got status {status}, {got!r} ({resp.get('ContentLength')} bytes)"
        )


class S3Remote:
    """boto3-backed remote for any S3-compatible store (Cloudflare R2).

    - Client created lazily and per-instance config: endpoint_url, bucket,
      prefix. Credentials/region come from boto3's standard chain.
    - One client per process, shared by its threads. Forked children make
      their own rather than share sockets, and pickles carry only the config.
    - Downloads are one streaming GET; if the connection breaks, the rest is
      requested from where it stopped, a bounded number of times.
    - Uploads of files use boto3's transfer manager, so multipart kicks in
      for large shards.
    - Translates ClientError 404/NoSuchKey into NotFoundError, every other
      boto failure into RemoteError (chaining the original).
    - `list` paginates.
    """

    def __init__(self, endpoint_url: str, bucket: str, prefix: str = "") -> None:
        self.endpoint_url = endpoint_url
        self.bucket = bucket
        stripped = prefix.strip("/")
        self.prefix = f"{stripped}/" if stripped else ""
        self._client: tuple[int, Any] | None = None  # (owning pid, client)

    def __getstate__(self) -> dict[str, Any]:
        return {**self.__dict__, "_client": None}

    @property
    def _s3(self) -> Any:
        pid = os.getpid()
        owned = self._client
        if owned is None or owned[0] != pid:
            with _client_lock:
                owned = self._client
                if owned is None or owned[0] != pid:
                    client = boto3.client(
                        "s3",
                        endpoint_url=self.endpoint_url,
                        config=BotoConfig(max_pool_connections=64),
                    )
                    client.meta.events.register("before-send.s3", _count_attempt)
                    owned = self._client = (pid, client)
        return owned[1]

    def _full_key(self, key: str) -> str:
        return f"{self.prefix}{key}"

    @staticmethod
    def _error_code(e: ClientError) -> tuple[str, int | None]:
        return (
            e.response.get("Error", {}).get("Code", ""),
            e.response.get("ResponseMetadata", {}).get("HTTPStatusCode"),
        )

    @classmethod
    @contextmanager
    def _translated(cls) -> Iterator[None]:
        """Raise boto failures in the block as RemoteError/NotFoundError."""
        try:
            yield
        except ClientError as e:
            code, status = cls._error_code(e)
            if code in ("404", "NoSuchKey", "NotFound") or status == 404:
                raise NotFoundError(str(e)) from e
            raise RemoteError(str(e)) from e
        except (BotoCoreError, Boto3Error) as e:
            raise RemoteError(str(e)) from e

    def _stream(self, key: str, sink: IO[bytes], wanted: _Span | None = None) -> None:
        """Copy an object, or the `wanted` part of it, into the empty `sink`.

        If the body breaks off, continue from the last byte received, with
        If-Match so that the parts belong to the same object. Without an ETag
        to match, or if the checksum of the whole failed, start over."""
        io_policy.require_online()
        span = wanted
        etag: str | None = None
        for delay in (*_BODY_RETRY_DELAYS_S, None):
            outstanding = 0  # charged for this attempt but not received
            body = None
            try:
                request: dict[str, str] = {}
                expected: int | None = None
                if span is not None:
                    expected = span.length
                    io_policy.charge(expected)
                    outstanding = expected
                    last = span.offset + span.length - 1
                    request["Range"] = f"bytes={span.offset}-{last}"
                    if etag is not None:
                        request["IfMatch"] = etag
                with self._translated():
                    resp = self._s3.get_object(
                        Bucket=self.bucket, Key=self._full_key(key), **request
                    )
                body = resp["Body"]
                if span is not None:
                    _check_partial(resp, key, span)
                else:
                    expected = resp.get("ContentLength")
                    if expected is not None:
                        io_policy.charge(expected)
                        outstanding = expected
                        span = _Span(0, expected, expected)
                etag = resp.get("ETag")

                while True:
                    try:
                        chunk = body.read(_CHUNK_SIZE)
                    except _BODY_ERRORS as e:
                        error = e
                        break
                    if not chunk:
                        return
                    if expected is None:
                        io_policy.charge(len(chunk))
                    else:
                        outstanding -= len(chunk)
                    sink.write(chunk)
            finally:
                io_policy.refund(outstanding)
                if body is not None:
                    body.close()

            if delay is None:
                raise RemoteError(
                    f"download of {key} failed after "
                    f"{len(_BODY_RETRY_DELAYS_S) + 1} attempts: {error}"
                ) from error
            if span is not None and etag is not None and outstanding:
                received = span.length - outstanding
                span = _Span(span.offset + received, outstanding, span.size)
            else:
                span, etag = wanted, None
                sink.seek(0)
                sink.truncate()
            time.sleep(delay * random.uniform(0.5, 1.0))

    def get_bytes(self, key: str) -> bytes:
        buf = io.BytesIO()
        self._stream(key, buf)
        return buf.getvalue()

    def get_range(self, key: str, offset: int, length: int, *, size: int) -> bytes:
        """`length` bytes at `offset` of an object known to be `size` bytes.
        Raises RemoteError, without reading the body, if the server does not
        return exactly that range of an object of that size."""
        _check_bounds(key, offset, length, size)
        if length == 0:
            return b""  # HTTP cannot express an empty range.
        buf = io.BytesIO()
        self._stream(key, buf, _Span(offset, length, size))
        return buf.getvalue()

    def get_to_file(self, key: str, dest: Path) -> None:
        def download(tmp: Path) -> None:
            with tmp.open("wb") as f:
                self._stream(key, f)

        _atomic_write(dest, download)

    def put_bytes(self, key: str, data: bytes) -> None:
        io_policy.require_online()
        with self._translated():
            self._s3.put_object(Bucket=self.bucket, Key=self._full_key(key), Body=data)

    def put_if_absent(self, key: str, data: bytes | Path) -> bool:
        """Atomically create `key`; False if it already exists. False may
        also mean that our own write landed but its response was lost, so
        read the key back to learn the winning value."""
        if isinstance(data, Path):
            with data.open("rb") as stream:
                return self._conditional_put(key, stream)
        return self._conditional_put(key, data)

    def _conditional_put(self, key: str, data: bytes | IO[bytes]) -> bool:
        io_policy.require_online()
        for delay in (*_BODY_RETRY_DELAYS_S, None):
            if not isinstance(data, bytes):
                data.seek(0)
            with self._translated():
                try:
                    self._s3.put_object(
                        Bucket=self.bucket,
                        Key=self._full_key(key),
                        Body=data,
                        IfNoneMatch="*",
                    )
                    return True
                except ClientError as e:
                    _, status = self._error_code(e)
                    if status == 412:
                        return False
                    # 409: a conflicting write is in progress; S3 says retry.
                    if status != 409 or delay is None:
                        raise
            time.sleep(delay * random.uniform(0.5, 1.0))
        raise AssertionError("unreachable")

    def put_file(self, key: str, src: Path) -> None:
        # The transfer manager sends from its own threads, which do not see
        # the caller's policy, so count the upload as one request here.
        io_policy.charge_request()
        with self._translated():
            self._s3.upload_file(str(src), self.bucket, self._full_key(key))

    def _head(self, key: str) -> dict | None:
        """head_object, or None when the key is missing. Raises the usual
        translated RemoteError on any other failure."""
        io_policy.require_online()
        try:
            with self._translated():
                return self._s3.head_object(Bucket=self.bucket, Key=self._full_key(key))
        except NotFoundError:
            return None

    def exists(self, key: str) -> bool:
        return self._head(key) is not None

    def size(self, key: str) -> int:
        resp = self._head(key)
        if resp is None:
            raise NotFoundError(f"key not found: {key}")
        return resp["ContentLength"]

    def list(self, prefix: str = "") -> Iterator[str]:
        io_policy.require_online()
        return self._list(self._full_key(prefix))

    def _list(self, full_prefix: str) -> Iterator[str]:
        with self._translated():
            paginator = self._s3.get_paginator("list_objects_v2")
            pages = iter(paginator.paginate(Bucket=self.bucket, Prefix=full_prefix))
        while True:
            # Not around the yield: the consumer's errors are its own.
            with self._translated():
                page = next(pages, None)
            if page is None:
                return
            for obj in page.get("Contents", []):
                yield obj["Key"][len(self.prefix) :]

    def delete(self, key: str) -> None:
        io_policy.require_online()
        with self._translated():
            self._s3.delete_object(Bucket=self.bucket, Key=self._full_key(key))


class LocalRemote:
    """Directory-backed remote with identical semantics; for tests and for
    'remote on a network mount' setups. Also counts operations
    (self.op_counts: dict[str, int]) so tests can assert read-efficiency.
    """

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.op_counts: dict[str, int] = {}

    def _count(self, name: str) -> None:
        io_policy.charge_request()
        self.op_counts[name] = self.op_counts.get(name, 0) + 1

    def _path(self, key: str) -> Path:
        return self.root / key

    def _existing(self, key: str) -> Path:
        p = self._path(key)
        if not p.is_file():
            raise NotFoundError(f"key not found: {key}")
        return p

    def get_bytes(self, key: str) -> bytes:
        self._count("get_bytes")
        p = self._existing(key)
        io_policy.charge(p.stat().st_size)
        return p.read_bytes()

    def get_range(self, key: str, offset: int, length: int, *, size: int) -> bytes:
        """See `S3Remote.get_range`."""
        _check_bounds(key, offset, length, size)
        if length == 0:
            return b""
        self._count("get_range")
        with self._existing(key).open("rb") as f:
            actual = os.fstat(f.fileno()).st_size
            if actual != size:
                raise RemoteError(f"{key} is {actual} bytes, expected {size}")
            io_policy.charge(length)
            f.seek(offset)
            data = f.read(length)
        if len(data) != length:
            raise RemoteError(f"short read from {key}: {len(data)} of {length} bytes")
        return data

    def get_to_file(self, key: str, dest: Path) -> None:
        self._count("get_to_file")
        p = self._existing(key)
        io_policy.charge(p.stat().st_size)
        _atomic_write(dest, lambda tmp: shutil.copyfile(p, tmp))

    def put_bytes(self, key: str, data: bytes) -> None:
        self._count("put_bytes")
        _atomic_write(self._path(key), lambda tmp: tmp.write_bytes(data))

    def put_if_absent(self, key: str, data: bytes | Path) -> bool:
        """See `S3Remote.put_if_absent`. Needs a filesystem with hard links."""
        self._count("put_if_absent")
        dest = self._path(key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.parent / f".{dest.name}.tmp-{uuid.uuid4().hex}"
        try:
            if isinstance(data, Path):
                shutil.copyfile(data, tmp)
            else:
                tmp.write_bytes(data)
            # Unlike a rename, linking fails if the target exists.
            os.link(tmp, dest)
            return True
        except FileExistsError:
            return False
        except OSError as e:
            raise RemoteError(f"cannot atomically create {key}: {e}") from e
        finally:
            tmp.unlink(missing_ok=True)

    def put_file(self, key: str, src: Path) -> None:
        self._count("put_file")
        _atomic_write(self._path(key), lambda tmp: shutil.copyfile(src, tmp))

    def exists(self, key: str) -> bool:
        self._count("exists")
        return self._path(key).is_file()

    def size(self, key: str) -> int:
        self._count("size")
        return self._existing(key).stat().st_size

    def list(self, prefix: str = "") -> Iterator[str]:
        self._count("list")
        keys = [
            p.relative_to(self.root).as_posix()
            for p in sorted(self.root.rglob("*"))
            if p.is_file() and p.relative_to(self.root).as_posix().startswith(prefix)
        ]
        return iter(keys)

    def delete(self, key: str) -> None:
        self._count("delete")
        self._path(key).unlink(missing_ok=True)
