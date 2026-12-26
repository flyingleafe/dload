"""Local content-addressed shard cache with pinning and LRU eviction.

Layout: <root>/shards/<digest[:2]>/<digest>, plus one zero-byte advisory
lock file per digest under <root>/locks/<digest[:2]>/<digest>.lock.
Recency = file mtime (touched on every access); eviction scans the
directory, so no separate index can drift out of sync.

**One cache, many processes.** The normal consumer is a training loop with
N DataLoader workers: N processes, one cache directory, each holding its
own unpickled `ShardCache`. Two things therefore cannot be in-process
state:

* *Single-flight.* A per-digest `threading.Event` deduplicates threads but
  not processes, so N workers missing the same shard used to start N
  downloads of it — N times the egress, N times the peak bytes in tmp/,
  and no shard installed until the slowest of them finished. Measured on a
  32-worker run: 11 GB pulled and 12 minutes at 0% GPU before the first
  batch. The download is therefore single-flighted across processes with
  an exclusive `flock` on the digest's lock file; late arrivals wake up,
  see the installed shard and take it.
* *Pins.* Pin refcounts are per-process, so one worker's LRU eviction
  could delete a shard another worker was reading. A pin is therefore
  *also* a shared `flock` on the same lock file, and eviction skips any
  digest whose lock is held by anyone.

Downloads still land in <root>/tmp/ and are atomically renamed into place,
so even the degraded paths (lock wait timed out, or no `flock` on this
platform) stay correct: both processes download, one rename wins, the
files are identical by content-addressing.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import stat
import threading
import time
import uuid
from collections.abc import Callable
from pathlib import Path

from dload.errors import CacheFullError, IntegrityError

try:  # POSIX advisory locking; absent on Windows.
    import fcntl
except ImportError:  # pragma: no cover - platform-dependent
    fcntl = None  # type: ignore[assignment]

#: Give up waiting for another process's download and fetch it ourselves.
#: Bounds the damage from a wedged holder (the fallback is the old
#: behaviour: duplicate download, benign rename race) instead of hanging a
#: training run forever.
LOCK_TIMEOUT_S = 900.0

_POLL_MIN_S = 0.01
_POLL_MAX_S = 0.5


class _DigestLock:
    """Cross-process advisory lock for one shard digest.

    `flock` locks are owned by the open file description, so a fresh
    `open()` per lock object makes the same mechanism serialize threads of
    one process and separate processes alike. Closing the file (or dying)
    releases the lock, so a crashed downloader cannot wedge the cache.

    Shared = "someone is reading this shard, do not evict it". Exclusive =
    "I am downloading this shard". The fetcher downgrades exclusive to
    shared on install and hands the lock to the `PinnedShard`.

    Without `fcntl` every acquire succeeds without locking anything: the
    cache degrades to the per-process behaviour rather than breaking.
    """

    __slots__ = ("path", "_fd")

    def __init__(self, path: Path) -> None:
        self.path = path
        self._fd: int | None = None

    # -- acquisition ---------------------------------------------------------

    def acquire_shared(self, timeout: float) -> bool:
        return self._acquire(fcntl.LOCK_SH if fcntl else 0, timeout)

    def acquire_exclusive(self, timeout: float) -> bool:
        return self._acquire(fcntl.LOCK_EX if fcntl else 0, timeout)

    def downgrade_to_shared(self) -> None:
        """Conversion need not be atomic; recheck the path after downgrading."""
        if fcntl is None or self._fd is None:
            return
        fcntl.flock(self._fd, fcntl.LOCK_SH)

    def _acquire(self, operation: int, timeout: float) -> bool:
        if fcntl is None:
            return True
        if self._fd is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o644)
        deadline = time.monotonic() + max(timeout, 0.0)
        delay = _POLL_MIN_S
        while True:
            try:
                fcntl.flock(self._fd, operation | fcntl.LOCK_NB)
                return True
            except BlockingIOError:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                time.sleep(min(delay, remaining))
                delay = min(delay * 2, _POLL_MAX_S)

    # -- ownership -----------------------------------------------------------

    def detach(self) -> "_DigestLock | None":
        """Hand the held lock to a `PinnedShard`; this object stops owning it."""
        if self._fd is None:
            return None
        handed = _DigestLock(self.path)
        handed._fd = self._fd
        self._fd = None
        return handed

    def close(self) -> None:
        if self._fd is not None:
            os.close(self._fd)  # releases the flock
            self._fd = None


class ShardCache:
    def __init__(
        self, root: Path, budget: int | None, *, lock_timeout: float = LOCK_TIMEOUT_S
    ) -> None:
        """budget=None means unlimited. Creates directories."""
        self.root = Path(root)
        self.budget = budget
        self.lock_timeout = lock_timeout
        self.shards_dir = self.root / "shards"
        self.tmp_dir = self.root / "tmp"
        self.locks_dir = self.root / "locks"
        self.shards_dir.mkdir(parents=True, exist_ok=True)
        self.tmp_dir.mkdir(parents=True, exist_ok=True)
        self.locks_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.Lock()
        self._pins: dict[str, int] = {}
        self._inflight: dict[str, threading.Event] = {}
        self._reserved = 0

    # -- pickling ------------------------------------------------------------

    def __getstate__(self) -> dict:
        """Drop the lock, in-flight events and pin bookkeeping — pins are
        documented as per-process, so an unpickled copy (e.g. in a
        DataLoader worker) starts with none held and none in flight. What
        crosses the process boundary is the cache directory, and the file
        locks in it are what keep the copies from fighting."""
        state = self.__dict__.copy()
        del state["_lock"], state["_inflight"], state["_pins"], state["_reserved"]
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        # Pre-0.3.1 pickles predate cross-process locking.
        if "locks_dir" not in state:
            self.locks_dir = self.root / "locks"
            self.lock_timeout = LOCK_TIMEOUT_S
        self._lock = threading.Lock()
        self._pins = {}
        self._inflight = {}
        self._reserved = 0

    # -- internal helpers --------------------------------------------------

    def _shard_path(self, digest: str) -> Path:
        return self.shards_dir / digest[:2] / digest

    def _lock_path(self, digest: str) -> Path:
        return self.locks_dir / digest[:2] / f"{digest}.lock"

    def _tmp_path(self) -> Path:
        return self.tmp_dir / f"{uuid.uuid4().hex}.tmp"

    # -- queries ---------------------------------------------------------

    def contains(self, digest: str) -> bool:
        return self._shard_path(digest).exists()

    def used_bytes(self) -> int:
        """Total payload bytes, including explicitly materialized directories."""
        return sum(size for _, size, _ in self.entries()) + self.materialized_bytes()

    def materialized_bytes(self) -> int:
        total = 0
        for marker in (self.root / "trees").glob("*/size"):
            try:
                total += int(marker.read_text())
            except FileNotFoundError:
                continue
        return total

    def entries(self) -> list[tuple[str, int, float]]:
        """[(digest, size, mtime)] sorted oldest-first."""
        result = []
        if not self.shards_dir.exists():
            return result
        for shard_dir in self.shards_dir.iterdir():
            if not shard_dir.is_dir():
                continue
            try:
                for f in shard_dir.iterdir():
                    try:
                        st = f.stat()
                    except FileNotFoundError:
                        continue  # Evicted since the directory listing.
                    if stat.S_ISREG(st.st_mode):
                        result.append((f.name, st.st_size, st.st_mtime))
            except FileNotFoundError:
                continue  # A concurrent evictor removed the empty directory.
        result.sort(key=lambda e: e[2])
        return result

    # -- the core operation ----------------------------------------------

    def ensure(
        self,
        digest: str,
        size: int,
        fetch: Callable[[Path], None],
    ) -> "PinnedShard":
        """Return a pinned handle to the shard, downloading it if absent.

        If absent: evict LRU *unpinned* shards until `size` fits in the
        budget (raise CacheFullError if everything left is pinned or
        size > budget), then call fetch(tmp_path), verify sha256 of the
        result equals `digest` (raise IntegrityError, delete tmp),
        atomic-rename into place.

        Always bumps mtime and increments the pin count. Concurrent
        ensure() of the same digest downloads once — per-digest event for
        threads, per-digest `flock` for other processes sharing the cache
        directory. The returned pin holds a shared lock on the digest, so
        no other process can evict the shard while it is being read.
        """
        while True:
            with self._lock:
                waiter = self._inflight.get(digest)
                if waiter is None:
                    self._inflight[digest] = threading.Event()

            if waiter is not None:
                waiter.wait()
                continue

            try:
                return self._ensure_locked(digest, size, fetch)
            finally:
                with self._lock:
                    event = self._inflight.pop(digest, None)
                    if event is not None:
                        event.set()

    def _ensure_locked(
        self, digest: str, size: int, fetch: Callable[[Path], None]
    ) -> "PinnedShard":
        """The body of `ensure`, with this process's threads already
        serialized on the digest. Deals with the other processes."""
        path = self._shard_path(digest)
        lock = _DigestLock(self._lock_path(digest))
        deadline = time.monotonic() + self.lock_timeout
        delay = _POLL_MIN_S
        try:
            while True:
                # Always retry as a reader: the winner may keep its pin for
                # the entire epoch after publishing the shard.
                owner = None
                if lock.acquire_shared(deadline - time.monotonic()):
                    if path.exists():
                        return self._pin(digest, path, lock)
                    lock.close()
                    if lock.acquire_exclusive(0):
                        if path.exists():
                            # Installed between the miss and the election.
                            lock.close()
                            continue
                        owner = lock
                    else:
                        remaining = deadline - time.monotonic()
                        if remaining > 0:
                            time.sleep(min(delay, remaining))
                            delay = min(delay * 2, _POLL_MAX_S)
                            continue

                # A timed-out waiter falls back to an independent download.
                with self._lock:
                    self._reserve_locked(digest, size)
                pinned = self._fetch_and_install(digest, size, fetch, owner)
                if pinned is not None:
                    return pinned
                lock.close()
        finally:
            lock.close()

    def _pin(self, digest: str, path: Path, lock: _DigestLock) -> "PinnedShard":
        with self._lock:
            os.utime(path, None)
            self._pins[digest] = self._pins.get(digest, 0) + 1
        return PinnedShard(self, digest, path, lock.detach())

    def _reserve_locked(self, digest: str, size: int) -> None:
        """Evict LRU unpinned shards (and account for other in-flight
        reservations) until `size` fits in the budget. Must be called
        while holding self._lock."""
        if self.budget is None:
            self._reserved += size
            return
        if size > self.budget:
            raise CacheFullError(
                f"shard {digest} ({size} bytes) exceeds cache budget ({self.budget} bytes)"
            )

        entries = self.entries()
        used = (
            sum(entry_size for _, entry_size, _ in entries)
            + self._reserved
            + self.materialized_bytes()
        )
        if used + size <= self.budget:
            self._reserved += size
            return

        for other_digest, other_size, _ in entries:
            if used + size <= self.budget:
                break
            if self._pins.get(other_digest, 0) > 0:
                continue
            if not self._remove_locked(other_digest):
                continue
            used -= other_size

        if used + size > self.budget:
            raise CacheFullError(
                f"cannot fit shard {digest} ({size} bytes) in cache budget "
                f"({self.budget} bytes): remaining shards are pinned"
            )
        self._reserved += size

    def _fetch_and_install(
        self,
        digest: str,
        size: int,
        fetch: Callable[[Path], None],
        lock: "_DigestLock | None",
    ) -> "PinnedShard | None":
        tmp_path = self._tmp_path()
        unreserved = False
        try:
            fetch(tmp_path)
            hasher = hashlib.sha256()
            with tmp_path.open("rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    hasher.update(chunk)
            actual = hasher.hexdigest()
            if actual != digest:
                raise IntegrityError(
                    f"digest mismatch for shard {digest}: got {actual}"
                )

            path = self._shard_path(digest)
            # Install and pin under one lock: a shard visible on disk but
            # not yet pinned would be fair game for concurrent eviction.
            with self._lock:
                self._reserved -= size
                unreserved = True
                path.parent.mkdir(parents=True, exist_ok=True)
                os.replace(tmp_path, path)
                if lock is not None:
                    lock.downgrade_to_shared()
                    if not path.exists():
                        return None  # Evicted during flock conversion; retry.
                os.utime(path, None)
                self._pins[digest] = self._pins.get(digest, 0) + 1
            return PinnedShard(self, digest, path, lock.detach() if lock else None)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            if not unreserved:
                with self._lock:
                    self._reserved -= size
            raise

    def pin_existing(self, digest: str) -> "PinnedShard | None":
        """Pin without fetching; None if absent."""
        path = self._shard_path(digest)
        if not path.exists():
            return None
        lock = _DigestLock(self._lock_path(digest))
        try:
            if not lock.acquire_shared(self.lock_timeout) or not path.exists():
                return None
            return self._pin(digest, path, lock)
        finally:
            lock.close()

    # -- maintenance -------------------------------------------------------

    def _remove_locked(self, digest: str) -> bool:
        path = self._shard_path(digest)
        if not path.exists():
            return False
        lock = _DigestLock(self._lock_path(digest))
        try:
            if not lock.acquire_exclusive(0):
                return False
            try:
                path.unlink()
            except FileNotFoundError:
                return False
            # Keep the bounded set of prefix directories: another digest
            # may be installing into the same directory concurrently.
            return True
        finally:
            lock.close()

    def evict(self, digest: str) -> bool:
        """Remove one shard if present and unpinned — by this process or by
        any other sharing the cache directory. True if removed."""
        with self._lock:
            if self._pins.get(digest, 0) > 0:
                return False
            return self._remove_locked(digest)

    def clear(self) -> int:
        """Remove all unpinned shards and materialized trees; returns bytes freed."""
        freed = 0
        with self._lock:
            for marker in (self.root / "trees").glob("*/size"):
                tree = marker.parent
                lock = _DigestLock(self.root / "locks" / "trees" / tree.name)
                try:
                    if lock.acquire_exclusive(0) and marker.exists():
                        freed += int(marker.read_text())
                        shutil.rmtree(tree)
                finally:
                    lock.close()
            for digest, size, _ in self.entries():
                if self._pins.get(digest, 0) > 0:
                    continue
                if self._remove_locked(digest):
                    freed += size
        return freed

    # -- pin bookkeeping (used by PinnedShard) ------------------------------

    def _release(self, digest: str) -> None:
        with self._lock:
            count = self._pins.get(digest, 0)
            if count <= 1:
                self._pins.pop(digest, None)
            else:
                self._pins[digest] = count - 1


class PinnedShard:
    """Context manager handle; the shard file is guaranteed present until
    release — against this process's eviction (a refcount) and against
    every other process sharing the cache (a shared file lock). Re-entrant
    pinning of the same digest stacks refcounts.

        with cache.ensure(d, size, fetch) as path:
            reader = PackReader(path)

    .path: Path, .digest: str, .release() idempotent; __exit__ releases.
    """

    def __init__(
        self,
        cache: ShardCache,
        digest: str,
        path: Path,
        lock: "_DigestLock | None" = None,
    ) -> None:
        self._cache = cache
        self._lock = lock
        self.digest = digest
        self.path = path
        self._released = False

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        self._cache._release(self.digest)
        if self._lock is not None:
            self._lock.close()
            self._lock = None

    def __enter__(self) -> Path:
        return self.path

    def __exit__(self, *exc: object) -> None:
        self.release()
