"""S3Remote against an in-process fake S3 endpoint with fault injection, the
range/conditional-write capabilities of both remotes, and I/O policies."""

from __future__ import annotations

import hashlib
import multiprocessing
import os
import pickle
import re
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import NamedTuple
from urllib.parse import parse_qs, unquote, urlsplit

import pytest

import dload.remote as remote_mod
from dload.errors import NotFoundError, RemoteError
from dload.io_policy import (
    OfflineError,
    ReadBudgetExceeded,
    charge,
    is_offline,
    offline,
    propagate,
    read_budget,
)
from dload.remote import LocalRemote, S3Remote

BUCKET = "bucket"


class Request(NamedTuple):
    method: str
    key: str
    headers: dict[str, str]


class FakeS3:
    """Just enough S3. `faults` is consulted before each request; a fault may
    answer the request itself (return True) or let it proceed."""

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}
        self.requests: list[Request] = []
        self.faults: list[Callable[[Handler], bool]] = []
        self.lock = threading.Lock()
        fake = self

        class Bound(Handler):
            s3 = fake

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Bound)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(
            target=self.server.serve_forever, args=(0.01,), daemon=True
        ).start()

    def ranges(self) -> list[str | None]:
        return [r.headers.get("range") for r in self.requests if r.method == "GET"]


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    s3: FakeS3

    def log_message(self, format: str, *args: object) -> None:
        pass

    @property
    def key(self) -> str:
        return unquote(urlsplit(self.path).path).removeprefix(f"/{BUCKET}").lstrip("/")

    def reply(
        self,
        status: int,
        body: bytes = b"",
        headers: dict[str, str] | None = None,
        *,
        send: int | None = None,
    ) -> None:
        """Announce all of `body` but send only `send` bytes of it."""
        self.send_response(status)
        for name, value in {
            "Content-Length": str(len(body)),
            **(headers or {}),
        }.items():
            self.send_header(name, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body if send is None else body[:send])
        if send is not None:
            self.close_connection = True

    def error(self, status: int, code: str) -> None:
        body = f"<Error><Code>{code}</Code><Message>{code}</Message></Error>"
        self.reply(status, body.encode())

    def body(self) -> bytes:
        data = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        if "aws-chunked" not in self.headers.get("Content-Encoding", ""):
            return data
        out = b""
        while data:
            head, _, data = data.partition(b"\r\n")
            n = int(head.split(b";")[0], 16)
            if n == 0:
                break
            out, data = out + data[:n], data[n + 2 :]
        return out

    def get(self, *, send: int | None = None) -> None:
        data = self.s3.objects.get(self.key)
        if data is None:
            return self.error(404, "NoSuchKey")
        etag = f'"{hashlib.md5(data).hexdigest()}"'
        if self.headers.get("If-Match", etag) != etag:
            return self.error(412, "PreconditionFailed")
        m = re.fullmatch(r"bytes=(\d+)-(\d+)", self.headers.get("Range", ""))
        if m is None:
            return self.reply(200, data, {"ETag": etag}, send=send)
        first, last = int(m[1]), min(int(m[2]), len(data) - 1)
        content_range = f"bytes {first}-{last}/{len(data)}"
        self.reply(
            206,
            data[first : last + 1],
            {"ETag": etag, "Content-Range": content_range},
            send=send,
        )

    def handle_request(self) -> None:
        data = self.body()
        with self.s3.lock:
            headers = {k.lower(): v for k, v in self.headers.items()}
            self.s3.requests.append(Request(self.command, self.key, headers))
            fault = self.s3.faults.pop(0) if self.s3.faults else None
        if fault is not None and fault(self):
            return
        query = parse_qs(urlsplit(self.path).query)
        if self.command == "GET" and "list-type" in query:
            return self.list(query)
        if self.command in ("GET", "HEAD"):
            return self.get()
        if self.command == "DELETE":
            self.s3.objects.pop(self.key, None)
            return self.reply(204)
        with self.s3.lock:
            taken = self.headers.get("If-None-Match") == "*" and (
                self.key in self.s3.objects
            )
            if not taken:
                self.s3.objects[self.key] = data
        if taken:
            return self.error(412, "PreconditionFailed")
        self.reply(200)

    do_GET = do_HEAD = do_PUT = do_DELETE = handle_request

    def list(self, query: dict[str, list[str]]) -> None:
        """One key per page, to exercise pagination."""
        prefix = query.get("prefix", [""])[0]
        after = query.get("continuation-token", [""])[0]
        keys = [k for k in sorted(self.s3.objects) if k.startswith(prefix)]
        keys = [k for k in keys if k > after]
        body = "<ListBucketResult>"
        if keys:
            body += f"<Contents><Key>{keys[0]}</Key></Contents>"
        if len(keys) > 1:
            body += (
                "<IsTruncated>true</IsTruncated>"
                f"<NextContinuationToken>{keys[0]}</NextContinuationToken>"
            )
        self.reply(200, (body + "</ListBucketResult>").encode())


def cut_after(n: int) -> Callable[[Handler], bool]:
    """Fault: drop the connection after `n` body bytes."""

    def fault(h: Handler) -> bool:
        h.get(send=n)
        return True

    return fault


def answer(status: int, code: str) -> Callable[[Handler], bool]:
    def fault(h: Handler) -> bool:
        h.error(status, code)
        return True

    return fault


@pytest.fixture
def s3(monkeypatch) -> Iterator[FakeS3]:
    for name in ("AWS_PROFILE", "AWS_SESSION_TOKEN", "AWS_MAX_ATTEMPTS"):
        monkeypatch.delenv(name, raising=False)
    for name, value in {
        "AWS_ACCESS_KEY_ID": "test",
        "AWS_SECRET_ACCESS_KEY": "test",
        "AWS_DEFAULT_REGION": "auto",
        "AWS_CONFIG_FILE": os.devnull,
        "AWS_SHARED_CREDENTIALS_FILE": os.devnull,
        "AWS_EC2_METADATA_DISABLED": "true",
        "NO_PROXY": "127.0.0.1",
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr("boto3.DEFAULT_SESSION", None)
    monkeypatch.setattr(remote_mod, "_BODY_RETRY_DELAYS_S", (0.0, 0.0))
    fake = FakeS3()
    yield fake
    fake.server.shutdown()
    fake.server.server_close()


@pytest.fixture
def r(s3) -> S3Remote:
    return S3Remote(s3.url, BUCKET, prefix="p")


@pytest.fixture(params=["local", "s3"])
def any_remote(request, tmp_path) -> LocalRemote | S3Remote:
    if request.param == "local":
        return LocalRemote(tmp_path / "remote")
    return S3Remote(request.getfixturevalue("s3").url, BUCKET, prefix="p")


BLOB = bytes(range(256)) * 12_000  # ~3 MB: several read chunks


def test_cold_s3_streaming_workers_and_interactive_queries(tmp_path, s3, r):
    """Actual boto3 HTTP requests, including serialization after client creation."""
    torch = pytest.importorskip("torch")
    from dload.cache import ShardCache
    from dload.repo import Repository
    from dload.torch import as_iterable_dataset
    from helpers import make_samples

    writer = Repository(r, ShardCache(tmp_path / "writer", None))
    samples = make_samples(16, size=64)
    manifest = writer.commit("data", samples, target_shard_size=256, index=True)
    writer.dataset("data").publish_index()
    reader = Repository(r, ShardCache(tmp_path / "reader", None))
    ds = reader.dataset("data")
    with reader.read_budget("1MB") as budget:
        assert ds.index(remote=True) is not None
        assert ds.table(limit=2)["key"] == ["s00000", "s00001"]
        assert ds.by_key("s00009") == samples[9]
    assert 0 < budget.stats.remote_bytes < 1_000_000
    assert reader.cache.used_bytes() == 0
    with reader.offline(), pytest.raises(OfflineError):
        list(ds.samples())
    with reader.read_budget(1), pytest.raises(ReadBudgetExceeded):
        ds.fetch()
    s3.requests.clear()
    loader = torch.utils.data.DataLoader(
        as_iterable_dataset(ds.samples()),
        batch_size=None,
        num_workers=2,
        multiprocessing_context="spawn",
    )
    assert sorted((key, fields) for key, fields in loader) == samples
    assert s3.ranges() == [None] * len(manifest.shards)
    assert reader.cache.used_bytes() == manifest.total_bytes
    with reader.offline():
        assert list(ds.samples()) == samples


# -- S3 basics ---------------------------------------------------------------------


def test_s3_object_lifecycle(s3, r, tmp_path):
    src = tmp_path / "src"
    src.write_bytes(BLOB)
    r.put_file("d/file", src)
    r.put_bytes("d/bytes", b"abc")

    assert set(s3.objects) == {"p/d/file", "p/d/bytes"}
    assert list(r.list("d/")) == ["d/bytes", "d/file"]
    assert r.size("d/file") == len(BLOB)
    assert r.get_bytes("d/bytes") == b"abc"
    r.delete("d/bytes")
    assert not r.exists("d/bytes")
    with pytest.raises(NotFoundError):
        r.get_bytes("d/bytes")


def test_download_is_a_single_plain_get(s3, r, tmp_path):
    # Above the 8 MB threshold where the transfer manager would split it.
    s3.objects["p/k"] = big = BLOB * 4
    r.get_to_file("k", tmp_path / "out")
    assert (tmp_path / "out").read_bytes() == big
    assert [q.method for q in s3.requests] == ["GET"]
    assert s3.ranges() == [None]


def test_unreachable_endpoint_is_a_remote_error(s3, monkeypatch):
    monkeypatch.setenv("AWS_MAX_ATTEMPTS", "1")
    with pytest.raises(RemoteError):
        S3Remote("http://127.0.0.1:1", BUCKET).get_bytes("k")


# -- interrupted downloads -----------------------------------------------------------


def test_broken_download_resumes_where_it_stopped(s3, r, tmp_path):
    s3.objects["p/k"] = BLOB
    s3.faults = [cut_after(2 << 20)]
    with read_budget(len(BLOB)) as budget:
        r.get_to_file("k", tmp_path / "out")
    assert (tmp_path / "out").read_bytes() == BLOB
    assert s3.ranges() == [None, f"bytes={2 << 20}-{len(BLOB) - 1}"]
    assert budget.stats.remote_bytes == len(BLOB)
    assert budget.stats.remote_requests == 2


def test_broken_range_resumes_inside_the_range(s3, r):
    s3.objects["p/k"] = BLOB
    s3.faults = [cut_after(1 << 20)]
    assert r.get_range("k", 10, 2 << 20, size=len(BLOB)) == BLOB[10 : 10 + (2 << 20)]
    assert s3.ranges() == [
        f"bytes=10-{10 + (2 << 20) - 1}",
        f"bytes={10 + (1 << 20)}-{10 + (2 << 20) - 1}",
    ]


def test_object_replaced_during_download_is_not_spliced(s3, r, tmp_path):
    s3.objects["p/k"] = BLOB

    def cut_and_replace(h: Handler) -> bool:
        h.get(send=1 << 20)
        s3.objects["p/k"] = BLOB[::-1]
        return True

    s3.faults = [cut_and_replace]
    with pytest.raises(RemoteError):
        r.get_to_file("k", tmp_path / "out")
    assert list(tmp_path.iterdir()) == []


def test_download_without_etag_restarts_from_scratch(s3, r, tmp_path):
    s3.objects["p/k"] = BLOB

    def cut_without_etag(h: Handler) -> bool:
        h.reply(200, b"x" * len(BLOB), send=1 << 20)
        return True

    s3.faults = [cut_without_etag]
    r.get_to_file("k", tmp_path / "out")
    assert (tmp_path / "out").read_bytes() == BLOB
    assert s3.ranges() == [None, None]


def test_persistent_breakage_gives_up_and_leaves_nothing(s3, r, tmp_path):
    s3.objects["p/k"] = BLOB
    s3.faults = [cut_after(0)] * 10
    with read_budget("unlimited") as budget, pytest.raises(RemoteError):
        r.get_to_file("k", tmp_path / "out")
    assert len(s3.requests) == 3
    assert list(tmp_path.iterdir()) == []
    assert budget.stats.remote_bytes == 0


def test_requests_retried_by_botocore_are_counted(s3, r):
    s3.objects["p/k"] = b"abc"
    s3.faults = [answer(503, "SlowDown")]
    with read_budget("unlimited") as budget:
        assert r.get_bytes("k") == b"abc"
    assert budget.stats.remote_requests == 2
    assert budget.stats.remote_bytes == 3


# -- ranges --------------------------------------------------------------------------


def test_get_range(any_remote):
    any_remote.put_bytes("k", b"0123456789")
    with read_budget("unlimited") as budget:
        assert any_remote.get_range("k", 3, 4, size=10) == b"3456"
        assert any_remote.get_range("k", 9, 1, size=10) == b"9"
        assert any_remote.get_range("k", 10, 0, size=10) == b""
    assert budget.stats.remote_bytes == 5
    assert budget.stats.remote_requests == 2


@pytest.mark.parametrize(("offset", "length"), [(-1, 2), (0, -1), (8, 3)])
def test_get_range_rejects_bad_bounds(any_remote, offset, length):
    any_remote.put_bytes("k", b"0123456789")
    with pytest.raises(ValueError):
        any_remote.get_range("k", offset, length, size=10)


def test_get_range_rejects_wrong_object_size(any_remote):
    any_remote.put_bytes("k", b"0123456789")
    with read_budget("unlimited") as budget, pytest.raises(RemoteError):
        any_remote.get_range("k", 0, 2, size=9)
    assert budget.stats.remote_bytes == 0


def test_get_range_missing_key(any_remote):
    with read_budget("unlimited") as budget, pytest.raises(NotFoundError):
        any_remote.get_range("nope", 0, 2, size=9)
    assert budget.stats.remote_bytes == 0


@pytest.mark.parametrize(
    ("status", "content_range"),
    [(200, None), (206, None), (206, "bytes 1-4/10"), (206, "bytes 0-3/*")],
)
def test_get_range_refuses_other_responses_unread(s3, r, status, content_range):
    def fault(h: Handler) -> bool:
        headers = {"Content-Range": content_range} if content_range else {}
        # The body never arrives: reading any of it would trigger a retry.
        h.reply(status, b"0123", headers, send=0)
        return True

    s3.faults = [fault]
    with read_budget("unlimited") as budget, pytest.raises(RemoteError):
        r.get_range("k", 0, 4, size=10)
    assert len(s3.requests) == 1
    assert budget.stats.remote_bytes == 0


# -- conditional create --------------------------------------------------------------


def test_put_if_absent_keeps_the_first_value(any_remote):
    assert any_remote.put_if_absent("a/ref", b"one") is True
    assert any_remote.put_if_absent("a/ref", b"two") is False
    assert any_remote.get_bytes("a/ref") == b"one"
    assert list(any_remote.list()) == ["a/ref"]


def test_put_if_absent_has_one_winner(any_remote):
    with ThreadPoolExecutor(8) as pool:
        won = list(
            pool.map(lambda i: any_remote.put_if_absent("ref", b"%d" % i), range(8))
        )
    assert won.count(True) == 1
    assert any_remote.get_bytes("ref") == b"%d" % won.index(True)


def test_put_if_absent_retries_conflicts_a_bounded_number_of_times(s3, r):
    conflict = answer(409, "ConditionalRequestConflict")
    s3.faults = [conflict]
    assert r.put_if_absent("ref", b"x") is True
    s3.faults = [conflict] * 10
    with pytest.raises(RemoteError):
        r.put_if_absent("other", b"x")
    assert len(s3.requests) == 2 + 3


# -- one client per process ------------------------------------------------------------


def test_threads_share_one_client(s3, r, monkeypatch):
    s3.objects["p/k"] = b"abc"
    created = []
    make = remote_mod.boto3.client

    def counting(*args, **kwargs):
        created.append(1)
        return make(*args, **kwargs)

    monkeypatch.setattr(remote_mod.boto3, "client", counting)
    with ThreadPoolExecutor(8) as pool:
        assert list(pool.map(lambda _: r.get_bytes("k"), range(16))) == [b"abc"] * 16
    assert len(created) == 1


def test_pickle_after_use(s3, r):
    s3.objects["p/k"] = b"abc"
    r.get_bytes("k")
    assert pickle.loads(pickle.dumps(r)).get_bytes("k") == b"abc"


def _child_read(r: S3Remote, parent_client: object, out) -> None:
    out.send((r.get_bytes("k"), r._s3 is parent_client))
    out.close()


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
@pytest.mark.filterwarnings("ignore:.*fork.*:DeprecationWarning")
def test_forked_child_makes_its_own_client(s3, r):
    s3.objects["p/k"] = b"abc"
    r.get_bytes("k")
    ctx = multiprocessing.get_context("fork")
    receiver, sender = ctx.Pipe(duplex=False)
    child = ctx.Process(target=_child_read, args=(r, r._s3, sender))
    child.start()
    sender.close()
    try:
        assert receiver.poll(20)
        assert receiver.recv() == (b"abc", False)
    finally:
        child.join(5)
        child.kill()


# -- policies --------------------------------------------------------------------------


def test_budget_blocks_the_read_that_would_exceed_it(any_remote, tmp_path):
    any_remote.put_bytes("k", b"0123456789")
    with read_budget(15) as budget:
        any_remote.get_bytes("k")
        with pytest.raises(ReadBudgetExceeded):
            any_remote.get_bytes("k")
        with pytest.raises(ReadBudgetExceeded):
            any_remote.get_to_file("k", tmp_path / "out")
        assert any_remote.get_range("k", 0, 5, size=10) == b"01234"
        with pytest.raises(ReadBudgetExceeded):
            any_remote.get_range("k", 0, 1, size=10)
    assert budget.stats.remote_bytes == 15
    assert not (tmp_path / "out").exists()


def test_over_budget_range_sends_no_request(s3, r):
    with read_budget("1KB"), pytest.raises(ReadBudgetExceeded):
        r.get_range("k", 0, 1001, size=5000)
    assert s3.requests == []


def test_metadata_operations_count_as_requests(any_remote, tmp_path):
    src = tmp_path / "src"
    src.write_bytes(b"abc")
    with read_budget(0) as budget:
        any_remote.put_bytes("k", b"abc")
        any_remote.put_file("f", src)
        any_remote.exists("k")
        any_remote.size("k")
        any_remote.delete("k")
        list(any_remote.list())
    assert budget.stats.remote_requests == 6
    assert budget.stats.remote_bytes == 0


def test_nested_budgets_all_charge_and_the_tightest_wins():
    with read_budget(10) as outer:
        with read_budget(100) as inner:
            charge(8)
            charge(1000, remote=False)
            with pytest.raises(ReadBudgetExceeded):
                charge(8)
        charge(2)
    charge(50)
    assert (outer.stats.remote_bytes, inner.stats.remote_bytes) == (10, 8)
    assert (outer.stats.local_bytes, inner.stats.local_bytes) == (1000, 1000)


def test_offline_forbids_every_remote_operation(tmp_path, monkeypatch):
    def no_client(*args, **kwargs):
        raise AssertionError("client created while offline")

    monkeypatch.setattr(remote_mod.boto3, "client", no_client)
    src = tmp_path / "src"
    src.write_bytes(b"abc")
    for r in (LocalRemote(tmp_path / "remote"), S3Remote("http://x", BUCKET)):
        operations: list[Callable[[], object]] = [
            lambda: r.get_bytes("k"),
            lambda: r.get_to_file("k", tmp_path / "out"),
            lambda: r.get_range("k", 0, 1, size=3),
            lambda: r.put_bytes("k", b""),
            lambda: r.put_if_absent("k", b""),
            lambda: r.put_file("k", src),
            lambda: r.exists("k"),
            lambda: r.size("k"),
            lambda: r.list(),
            lambda: r.delete("k"),
        ]
        with offline():
            for operation in operations:
                with pytest.raises(OfflineError):
                    operation()
    assert not is_offline()


def test_listing_started_online_stops_when_offline(s3, r):
    s3.objects = {"p/a": b"", "p/b": b""}
    keys = r.list()
    assert next(keys) == "a"
    with offline(), pytest.raises(OfflineError):
        next(keys)
    assert len(s3.requests) == 1


def test_propagate_carries_policies_into_pool_threads():
    with ThreadPoolExecutor(4) as pool:
        with read_budget(100) as budget:
            list(pool.map(propagate(charge), [1] * 100))
            with pytest.raises(ReadBudgetExceeded):
                pool.submit(propagate(charge), 1).result()
        assert budget.stats.remote_bytes == 100
        with offline():
            assert pool.submit(propagate(is_offline)).result()
        # Nothing leaks into later work on the same threads.
        assert not any(pool.map(lambda _: is_offline(), range(16)))
        list(pool.map(charge, [1] * 16))
    assert budget.stats.remote_bytes == 100
