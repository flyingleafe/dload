import hashlib
import multiprocessing
import os
import pickle
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from dload.cache import ShardCache
from dload.errors import CacheFullError, IntegrityError


def shard(content: bytes) -> tuple[str, int, Callable[[Path], None]]:
    digest = hashlib.sha256(content).hexdigest()

    def fetch(path: Path) -> None:
        path.write_bytes(content)

    return digest, len(content), fetch


def cache(tmp_path: Path, budget: int | None = None) -> ShardCache:
    return ShardCache(tmp_path, budget)


def set_mtime(path: Path, when: float) -> None:
    os.utime(path, (when, when))


def test_pre_locking_cache_pickle_can_read_and_fetch(tmp_path):
    original = cache(tmp_path, budget=100)
    existing = shard(b"already cached")
    path = original.shards_dir / existing[0][:2] / existing[0]
    path.parent.mkdir()
    path.write_bytes(b"already cached")
    # Serialize the fields written by 0.3.0, without a locks directory.
    original.locks_dir.rmdir()
    del original.locks_dir, original.lock_timeout
    restored = pickle.loads(pickle.dumps(original))
    with restored.ensure(*existing) as path:
        assert path.read_bytes() == b"already cached"
        if os.name == "posix":
            assert not cache(tmp_path).evict(existing[0])
    with restored.ensure(*shard(b"new shard")) as path:
        assert path.read_bytes() == b"new shard"


# -- basic hit/miss ----------------------------------------------------------


def test_miss_fetches_and_stores(tmp_path):
    c = cache(tmp_path)
    digest, size, fetch = shard(b"hello world")
    assert not c.contains(digest)

    with c.ensure(digest, size, fetch) as path:
        assert path.read_bytes() == b"hello world"
    assert c.contains(digest)


def test_hit_does_not_refetch(tmp_path):
    c = cache(tmp_path)
    digest, size, fetch = shard(b"payload")
    with c.ensure(digest, size, fetch):
        pass

    def failing_fetch(path: Path) -> None:
        raise AssertionError("fetch should not be called on a cache hit")

    with c.ensure(digest, size, failing_fetch) as path:
        assert path.read_bytes() == b"payload"


def test_ensure_bumps_mtime_and_pins(tmp_path):
    c = cache(tmp_path)
    digest, size, fetch = shard(b"data")
    with c.ensure(digest, size, fetch) as path:
        pass
    set_mtime(path, time.time() - 1000)
    old_mtime = path.stat().st_mtime

    with c.ensure(digest, size, fetch):
        pass
    assert path.stat().st_mtime > old_mtime


def test_no_tmp_files_left_after_successful_fetch(tmp_path):
    c = cache(tmp_path)
    digest, size, fetch = shard(b"clean up nicely")
    with c.ensure(digest, size, fetch):
        pass
    assert list(c.tmp_dir.iterdir()) == []


# -- eviction ordering --------------------------------------------------------


def test_eviction_removes_oldest_first(tmp_path):
    c = cache(tmp_path, budget=100)
    now = time.time()
    digests = {}
    for i, name in enumerate(["a", "b", "c"]):
        digest, size, fetch = shard(name.encode() * 30)
        with c.ensure(digest, size, fetch) as path:
            digests[name] = digest
        set_mtime(path, now - (3 - i) * 100)  # a oldest, c newest

    d_digest, d_size, d_fetch = shard(b"d" * 30)
    with c.ensure(d_digest, d_size, d_fetch):
        pass

    assert not c.contains(digests["a"])
    assert c.contains(digests["b"])
    assert c.contains(digests["c"])
    assert c.contains(d_digest)


def test_entries_sorted_oldest_first(tmp_path):
    c = cache(tmp_path)
    now = time.time()
    order = []
    for i, name in enumerate(["x", "y", "z"]):
        digest, size, fetch = shard(name.encode())
        with c.ensure(digest, size, fetch) as path:
            pass
        set_mtime(path, now - (3 - i) * 50)
        order.append(digest)

    got = [d for d, _, _ in c.entries()]
    assert got == order


@pytest.mark.parametrize("remove_directory", [False, True])
def test_scan_survives_concurrent_eviction(tmp_path, monkeypatch, remove_directory):
    c = cache(tmp_path)
    with c.ensure(*shard(b"disappears")) as victim:
        pass
    with c.ensure(*shard(b"survives")) as survivor:
        pass

    if remove_directory:
        iterdir = Path.iterdir

        def race_listing(path):
            if path == victim.parent:
                victim.unlink()
                path.rmdir()
            return iterdir(path)

        monkeypatch.setattr(Path, "iterdir", race_listing)
    else:
        original_stat = Path.stat
        # A file-type check can succeed before the size lookup races eviction.
        is_file = Path.is_file
        monkeypatch.setattr(Path, "is_file", lambda p: p == victim or is_file(p))

        def race_stat(path, *args, **kwargs):
            if path == victim:
                victim.unlink()
            return original_stat(path, *args, **kwargs)

        monkeypatch.setattr(Path, "stat", race_stat)

    assert [(d, n) for d, n, _ in c.entries()] == [(survivor.name, len(b"survives"))]


# -- pinning survives eviction pressure ---------------------------------------


def test_pinned_shard_survives_eviction_pressure(tmp_path):
    c = cache(tmp_path, budget=100)
    a_digest, a_size, a_fetch = shard(b"a" * 30)
    pinned_a = c.ensure(a_digest, a_size, a_fetch)
    set_mtime(pinned_a.path, time.time() - 1000)  # oldest, but pinned

    b_digest, b_size, b_fetch = shard(b"b" * 30)
    with c.ensure(b_digest, b_size, b_fetch):
        pass

    d_digest, d_size, d_fetch = shard(b"d" * 30)
    with c.ensure(d_digest, d_size, d_fetch):
        pass

    assert c.contains(a_digest)  # pinned, survived despite being oldest
    assert c.contains(d_digest)
    pinned_a.release()


# -- CacheFullError ------------------------------------------------------------


def test_cache_full_when_all_pinned(tmp_path):
    c = cache(tmp_path, budget=60)
    pins = []
    for name in ["a", "b"]:
        digest, size, fetch = shard(name.encode() * 30)
        pins.append(c.ensure(digest, size, fetch))

    d_digest, d_size, d_fetch = shard(b"d" * 30)
    with pytest.raises(CacheFullError):
        c.ensure(d_digest, d_size, d_fetch)
    assert not c.contains(d_digest)

    for p in pins:
        p.release()
    with c.ensure(d_digest, d_size, d_fetch):
        pass
    assert c.contains(d_digest)


def test_cache_full_when_size_exceeds_budget(tmp_path):
    c = cache(tmp_path, budget=10)
    digest, size, fetch = shard(b"x" * 100)
    with pytest.raises(CacheFullError):
        c.ensure(digest, size, fetch)
    assert not c.contains(digest)
    assert list(c.tmp_dir.iterdir()) == []


# -- integrity -----------------------------------------------------------------


def test_integrity_failure_cleans_tmp_and_raises(tmp_path):
    c = cache(tmp_path)
    digest = hashlib.sha256(b"expected content").hexdigest()

    def bad_fetch(path: Path) -> None:
        path.write_bytes(b"wrong content")

    with pytest.raises(IntegrityError):
        c.ensure(digest, 13, bad_fetch)

    assert not c.contains(digest)
    assert list(c.tmp_dir.iterdir()) == []
    assert c.used_bytes() == 0

    def good_fetch(path: Path) -> None:
        path.write_bytes(b"expected content")

    with c.ensure(digest, 17, good_fetch) as path:
        assert path.read_bytes() == b"expected content"


# -- concurrency -----------------------------------------------------------------


def test_concurrent_ensure_same_digest_fetches_once(tmp_path):
    c = cache(tmp_path)
    digest, size, _ = shard(b"shared payload")
    call_count = 0
    count_lock = threading.Lock()

    def fetch(path: Path) -> None:
        nonlocal call_count
        with count_lock:
            call_count += 1
        time.sleep(0.1)
        path.write_bytes(b"shared payload")

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: c.ensure(digest, size, fetch), range(8)))

    assert call_count == 1
    paths = {r.path for r in results}
    assert paths == {c._shard_path(digest)}
    for r in results:
        r.release()


def test_concurrent_ensure_different_digests_respects_budget(tmp_path):
    c = cache(tmp_path, budget=100)

    def make_item(i: int) -> tuple[str, int, Callable[[Path], None]]:
        content = bytes([i]) * 30
        digest = hashlib.sha256(content).hexdigest()

        def fetch(path: Path) -> None:
            time.sleep(0.1)
            path.write_bytes(content)

        return digest, len(content), fetch

    items = [make_item(i) for i in range(5)]

    def do_ensure(item):
        digest, size, fetch = item
        try:
            return c.ensure(digest, size, fetch)
        except CacheFullError:
            return None

    with ThreadPoolExecutor(max_workers=5) as pool:
        results = list(pool.map(do_ensure, items))

    succeeded = [r for r in results if r is not None]
    assert len(succeeded) == 3
    assert c.used_bytes() <= 100
    for r in succeeded:
        r.release()


# -- concurrency across processes ------------------------------------------------
# One cache directory, several processes (the DataLoader-worker case): pins and
# in-flight bookkeeping are per-process, so these two properties can only come
# from the file locks in the cache directory.


def _ensure_in_child(root: str, digest: str, size: int, attempts: str) -> None:
    """Fetch one shard, recording the attempt so the parent can count
    downloads. The sleep makes every sibling miss the cache before the
    winner installs."""
    c = ShardCache(Path(root), None)

    def fetch(path: Path) -> None:
        (Path(attempts) / uuid.uuid4().hex).write_bytes(b"")
        time.sleep(0.5)
        path.write_bytes(b"x" * size)

    with c.ensure(digest, size, fetch) as path:
        assert path.read_bytes() == b"x" * size


def _hold_pin_in_child(root: str, digest: str, holding: str, stop: str) -> None:
    c = ShardCache(Path(root), None)
    pinned = c.pin_existing(digest)
    assert pinned is not None
    Path(holding).write_bytes(b"")
    while not Path(stop).exists():
        time.sleep(0.01)
    pinned.release()


def _await_file(path: Path, timeout: float = 30.0) -> None:
    deadline = time.monotonic() + timeout
    while not path.exists():
        assert time.monotonic() < deadline, f"{path} never appeared"
        time.sleep(0.01)


def test_eviction_excludes_new_pin_until_unlink(tmp_path, monkeypatch):
    pytest.importorskip("fcntl")
    evictor = cache(tmp_path)
    reader = ShardCache(tmp_path, None, lock_timeout=0)
    digest, size, fetch = shard(b"race at unlink")
    with evictor.ensure(digest, size, fetch) as target:
        pass

    unlink = Path.unlink

    def race_unlink(path, *args, **kwargs):
        if path == target:
            assert reader.pin_existing(digest) is None
        return unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", race_unlink)
    assert evictor.evict(digest)
    assert not reader.contains(digest)


def test_miss_loser_reads_while_winner_still_pinned(tmp_path, monkeypatch):
    fcntl = pytest.importorskip("fcntl")
    winner = cache(tmp_path)
    loser = ShardCache(tmp_path, None, lock_timeout=1)
    digest, size, fetch = shard(b"one download")
    flock = fcntl.flock
    pins = []

    def race_election(fd, op):
        if op & fcntl.LOCK_EX and not pins:
            # Another worker installs after our miss, before our exclusive try.
            monkeypatch.setattr(fcntl, "flock", flock)
            pins.append(winner.ensure(digest, size, fetch))
        return flock(fd, op)

    def duplicate(path):
        pytest.fail("loser downloaded an already pinned shard")

    monkeypatch.setattr(fcntl, "flock", race_election)
    try:
        with loser.ensure(digest, size, duplicate) as path:
            assert path.read_bytes() == b"one download"
            assert pins[0].path == path
    finally:
        for pin in pins:
            pin.release()


def test_concurrent_processes_fetch_a_shard_once(tmp_path):
    content = b"x" * 4096
    digest = hashlib.sha256(content).hexdigest()
    attempts = tmp_path / "attempts"
    attempts.mkdir()
    ctx = multiprocessing.get_context("spawn")

    procs = [
        ctx.Process(
            target=_ensure_in_child,
            args=(str(tmp_path / "cache"), digest, len(content), str(attempts)),
        )
        for _ in range(4)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(60)
    assert [p.exitcode for p in procs] == [0, 0, 0, 0]

    assert len(list(attempts.iterdir())) == 1
    c = ShardCache(tmp_path / "cache", None)
    assert c.contains(digest)
    assert list(c.tmp_dir.iterdir()) == []


def test_eviction_spares_a_shard_pinned_by_another_process(tmp_path):
    c = cache(tmp_path)
    digest, size, fetch = shard(b"read by a sibling worker")
    c.ensure(digest, size, fetch).release()

    holding = tmp_path / "holding"
    stop = tmp_path / "stop"
    ctx = multiprocessing.get_context("spawn")
    child = ctx.Process(
        target=_hold_pin_in_child, args=(str(tmp_path), digest, str(holding), str(stop))
    )
    child.start()
    try:
        _await_file(holding)
        assert c.evict(digest) is False
        assert c.contains(digest)
    finally:
        stop.write_bytes(b"")
        child.join(60)
    assert child.exitcode == 0
    assert c.evict(digest) is True


# -- clear / evict --------------------------------------------------------------


def test_evict_removes_unpinned(tmp_path):
    c = cache(tmp_path)
    digest, size, fetch = shard(b"evict me")
    with c.ensure(digest, size, fetch):
        pass
    assert c.evict(digest) is True
    assert not c.contains(digest)


def test_evict_refuses_pinned(tmp_path):
    c = cache(tmp_path)
    digest, size, fetch = shard(b"stay pinned")
    pinned = c.ensure(digest, size, fetch)
    assert c.evict(digest) is False
    assert c.contains(digest)
    pinned.release()
    assert c.evict(digest) is True


def test_evict_missing_returns_false(tmp_path):
    c = cache(tmp_path)
    assert c.evict("nonexistent" * 4) is False


def test_clear_removes_only_unpinned(tmp_path):
    c = cache(tmp_path)
    a_digest, a_size, a_fetch = shard(b"a" * 10)
    b_digest, b_size, b_fetch = shard(b"b" * 20)
    pinned_a = c.ensure(a_digest, a_size, a_fetch)
    with c.ensure(b_digest, b_size, b_fetch):
        pass

    freed = c.clear()
    assert freed == 20
    assert c.contains(a_digest)
    assert not c.contains(b_digest)
    pinned_a.release()


# -- unlimited budget ------------------------------------------------------------


def test_unlimited_budget_never_evicts(tmp_path):
    c = cache(tmp_path, budget=None)
    digests = []
    for i in range(10):
        digest, size, fetch = shard(bytes([i]) * 1000)
        with c.ensure(digest, size, fetch):
            pass
        digests.append(digest)

    assert all(c.contains(d) for d in digests)
    assert c.used_bytes() == 10000


# -- PinnedShard semantics --------------------------------------------------------


def test_pinned_shard_release_idempotent(tmp_path):
    c = cache(tmp_path)
    digest, size, fetch = shard(b"idempotent")
    pinned = c.ensure(digest, size, fetch)
    pinned.release()
    pinned.release()
    assert c.evict(digest) is True


def test_pinned_shard_context_manager_releases_on_exit(tmp_path):
    c = cache(tmp_path, budget=50)
    digest, size, fetch = shard(b"ctx" * 5)
    with c.ensure(digest, size, fetch) as path:
        assert isinstance(path, Path)
        assert c.evict(digest) is False
    assert c.evict(digest) is True


def test_reentrant_pin_stacks_refcount(tmp_path):
    c = cache(tmp_path)
    digest, size, fetch = shard(b"stacked")
    first = c.ensure(digest, size, fetch)
    second = c.ensure(digest, size, fetch)
    first.release()
    assert c.evict(digest) is False  # still pinned once (second)
    second.release()
    assert c.evict(digest) is True
