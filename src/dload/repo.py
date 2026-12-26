"""Repository: the bridge between the remote store and the local cache.

Bucket layout (under the configured prefix):

    datasets/<name>/manifests/<version>.json
    datasets/<name>/refs/latest
    shards/<aa>/<digest>

Version resolution for reads: explicit argument → `dload.lock` in the
project directory → `refs/latest`.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import tomllib
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextvars import copy_context
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

from typing import TYPE_CHECKING, Any

from .cache import PinnedShard, ShardCache
from .catalog import Catalog
from .codecs import Codec
from .config import Config, format_size
from .dataset import Dataset as Dataset
from .errors import CacheFullError, ConfigError, IntegrityError, NotFoundError
from .io_policy import offline, read_budget
from .indexes import _dumps, build_index, index_prefix
from .manifest import Manifest, ShardInfo
from .pack import PackWriter, Sample
from .recipe import Recipe
from .remote import LocalRemote, Remote, S3Remote, _atomic_write

if TYPE_CHECKING:
    from .pipeline import Pipeline

DEFAULT_SHARD_SIZE = 128 * 1024 * 1024
_FULL_DIGEST_LEN = 64

Progress = Callable[[str], None]


def _shard_key(digest: str) -> str:
    return f"shards/{digest[:2]}/{digest}"


def _manifest_key(name: str, version: str) -> str:
    return f"datasets/{name}/manifests/{version}.json"


def _ref_key(name: str) -> str:
    return f"datasets/{name}/refs/latest"


def _derived_key(name: str, fingerprint: str) -> str:
    return f"datasets/{name}/derived/{fingerprint}"


def _check_name(name: str) -> None:
    if not name or name in (".", "..") or "/" in name or "\\" in name or "\0" in name:
        raise ConfigError(f"invalid dataset name {name!r}")


def _digest(value: str) -> str:
    if not re.fullmatch("[0-9a-f]{64}", value):
        raise IntegrityError(f"invalid content digest: {value!r}")
    return value


def _verified(name: str, version: str, raw: bytes) -> Manifest:
    try:
        manifest = Manifest.from_json(raw.decode())
    except (KeyError, TypeError, ValueError) as exc:
        raise IntegrityError(f"invalid manifest for {name}@{version}") from exc
    if manifest.name != name or manifest.version != version:
        raise IntegrityError(f"manifest identity mismatch: expected {name}@{version}")
    for shard in manifest.shards:
        _digest(shard.digest)
        if shard.num_samples < 0 or shard.size < 0:
            raise IntegrityError(f"invalid shard counts in {name}@{version}")
    return manifest


class Repository:
    """A dataset store = remote (source of truth) + local shard cache."""

    def __init__(
        self,
        remote: Remote,
        cache: ShardCache,
        lock_path: Path | None = None,
        *,
        codecs: Iterable[Codec[Any]] = (),
    ) -> None:
        self.remote = remote
        self.cache = cache
        self.lock_path = lock_path or Path.cwd() / "dload.lock"
        self._codecs: dict[str, Codec[Any]] = {}
        for codec in codecs:
            self.register(codec)

    read_budget = staticmethod(read_budget)
    offline = staticmethod(offline)

    def register(self, codec: Codec[Any]) -> None:
        """Trust a local decoder. Manifest contents never trigger imports."""
        if not codec.layout or not callable(codec.decode):
            raise ValueError("a codec needs a layout and decode(sample)")
        self._codecs[codec.layout] = codec

    def __setstate__(self, state: dict) -> None:
        state.setdefault("_codecs", {})
        self.__dict__.update(state)

    def codec_for(self, layout: str | None) -> Codec[Any] | None:
        if not isinstance(layout, str):
            return None
        return self._codecs.get(layout)

    @classmethod
    def local(
        cls,
        root: str | Path,
        *,
        codecs: Iterable[Codec[Any]] = (),
        budget: int | None = None,
    ) -> "Repository":
        root = Path(root).resolve()
        return cls(
            LocalRemote(root / "remote"),
            ShardCache(root / "cache", budget),
            root / "dload.lock",
            codecs=codecs,
        )

    def __repr__(self) -> str:
        remote = self.remote
        if isinstance(remote, S3Remote):
            source = f"s3://{remote.bucket}/{remote.prefix}"
        elif isinstance(remote, LocalRemote):
            source = str(remote.root)
        else:
            source = type(remote).__name__
        return (
            f"Repository({source}, {len(self.pins())} pins, project={self.lock_path.parent}, "
            f"cache={self.cache.root}, budget={format_size(self.cache.budget)})"
        )

    @property
    def _manifest_dir(self) -> Path:
        return self.cache.root / "manifests"

    def pins(self) -> dict[str, str]:
        """Project pins, without accessing the remote."""
        return self._read_lock()

    def latest(self, name: str) -> str:
        _check_name(name)
        return _digest(self.remote.get_bytes(_ref_key(name)).decode().strip())

    def catalog(
        self, scope: str | None = None, *, details: bool = True, refresh: bool = False
    ) -> Catalog:
        return Catalog.load(self, scope, details=details, refresh=refresh)

    def resolve_uri(self, uri: str) -> Path:
        from .files import resolve_uri

        return resolve_uri(self, uri)

    @classmethod
    def open(
        cls,
        config: Config | None = None,
        *,
        root: str | Path | None = None,
        codecs: Iterable[Codec[Any]] = (),
    ) -> "Repository":
        """Anchor config discovery, relative cache paths and pins at root."""
        base = Path.cwd() if root is None else Path(root).resolve()
        cfg = config or Config.load(cwd=base)
        endpoint, bucket = cfg.require_remote()
        remote = S3Remote(endpoint, bucket, cfg.prefix)
        cache = ShardCache(base / cfg.cache_dir, cfg.cache_budget)
        return cls(remote, cache, base / "dload.lock", codecs=codecs)

    # -- ingest ------------------------------------------------------------

    def commit(
        self,
        name: str,
        samples: Iterable[tuple[str, Any]],
        *,
        codec: Codec[Any] | None = None,
        index: bool = False,
        meta: dict | None = None,
        recipe: str | None = None,
        target_shard_size: int = DEFAULT_SHARD_SIZE,
        progress: Progress | None = None,
    ) -> Manifest:
        """Pack `samples` into shards, upload anything the remote is missing,
        write a new manifest and point `refs/latest` at it.

        Shards are content-addressed, so re-committing identical data is
        cheap (nothing re-uploads) and versions share storage. Freshly
        packed shards are also dropped into the local cache (best effort)
        so training right after committing is warm.
        """
        manifest = self._store(
            name, samples, codec, index, meta, recipe, target_shard_size, progress
        )
        self.remote.put_bytes(_ref_key(name), manifest.version.encode())
        return manifest

    def _store(
        self,
        name: str,
        samples: Iterable[tuple[str, Any]],
        codec: Codec[Any] | None,
        index: bool,
        meta: dict | None,
        recipe: str | None,
        target_shard_size: int,
        progress: Progress | None,
    ) -> Manifest:
        say = progress or (lambda _msg: None)
        _check_name(name)
        if target_shard_size < 1:
            raise ValueError("target_shard_size must be positive")
        if codec is not None:
            if meta and meta.get("layout", codec.layout) != codec.layout:
                raise ValueError("codec and manifest layout disagree")
            self.register(codec)
            meta = {**(meta or {}), "layout": codec.layout}

        # Spool only lightweight rows, never the decoded objects or payloads.
        with tempfile.SpooledTemporaryFile(mode="w+t", max_size=1 << 20) as rows:
            encode = getattr(codec, "encode", None)
            describe = getattr(codec, "describe_item", None)
            if codec is not None and encode is None:
                raise ValueError("this codec is read-only")
            prepared = index and (codec is None or describe is not None)

            def encoded() -> Iterator[Sample]:
                for key, item in samples:
                    fields = item if encode is None else encode(item)
                    if prepared:
                        row = describe(key, item) if describe is not None else {}
                        row = {
                            **row,
                            "key": key,
                            "fields": list(fields),
                            "size": sum(map(len, fields.values())),
                        }
                        rows.write(_dumps(row) + "\n")
                    yield key, fields

            shard_infos = self._pack_shards(encoded(), target_shard_size, say)
            manifest = Manifest(
                name=name,
                created=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                shards=tuple(shard_infos),
                meta=meta or {},
                recipe=recipe,
            )
            if index:
                rows.seek(0)
                build_index(
                    Dataset(self, manifest),
                    rows=(json.loads(line) for line in rows) if prepared else None,
                )

        version = manifest.version
        raw = manifest.to_json().encode()
        self.remote.put_bytes(_manifest_key(name, version), raw)
        self._cache_manifest(name, version, raw)
        say(
            f"committed {name}@{version[:12]}: {manifest.num_samples} samples, "
            f"{len(shard_infos)} shards, {format_size(manifest.total_bytes)}"
        )
        return manifest

    def _pack_shards(
        self,
        samples: Iterable[Sample],
        target_shard_size: int,
        say: Progress,
    ) -> list[ShardInfo]:
        """Pack `samples` into shards of ~`target_shard_size` bytes, uploading
        anything the remote is missing and adopting fresh shards into the
        local cache (best effort)."""
        shard_infos: list[ShardInfo] = []
        writer: PackWriter | None = None
        writer_path: Path | None = None

        def cut() -> None:
            nonlocal writer, writer_path
            assert writer is not None and writer_path is not None
            digest, size, count = writer.finish()
            info = ShardInfo(digest=digest, size=size, num_samples=count)
            key = _shard_key(digest)
            if self.remote.exists(key):
                say(
                    f"shard {len(shard_infos)}: {format_size(size)}, {count} samples — already in remote"
                )
            else:
                self.remote.put_file(key, writer_path)
                say(
                    f"shard {len(shard_infos)}: {format_size(size)}, {count} samples — uploaded {digest[:12]}"
                )
            self._adopt_into_cache(digest, size, writer_path)
            shard_infos.append(info)
            writer = writer_path = None

        try:
            for key, fields in samples:
                if writer is None:
                    fd, tmp = tempfile.mkstemp(prefix="pack-", dir=str(self._tmp_dir()))
                    os.close(fd)
                    writer_path = Path(tmp)
                    writer = PackWriter(writer_path)
                writer.add(key, fields)
                if writer.tell() >= target_shard_size:
                    cut()
            if writer is not None and writer.num_samples:
                cut()
        except BaseException:
            if writer is not None:
                writer.abort()
            raise
        return shard_infos

    def _tmp_dir(self) -> Path:
        d = self.cache.root / "tmp"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _adopt_into_cache(self, digest: str, size: int, src: Path) -> None:
        try:
            self.cache.ensure(
                digest, size, lambda dest: os.replace(src, dest)
            ).release()
        except CacheFullError:
            pass
        finally:
            src.unlink(missing_ok=True)

    # -- derived datasets ----------------------------------------------------

    def derive(
        self,
        name: str,
        pipeline: "Pipeline | Recipe",
        *,
        tag: object = None,
        meta: dict | None = None,
        recipe: str | None = None,
        target_shard_size: int = DEFAULT_SHARD_SIZE,
        progress: Progress | None = None,
    ) -> "Dataset":
        """Materialize a finite, deterministic `pipeline` into a shared,
        content-addressed derived dataset — memoization for preprocessing.

        The pipeline's `fingerprint()` (its source dataset versions + transform
        DAG + every seed/parameter) keys a *derivation ref* in the remote. On a
        hit the snapshot already exists and is returned immediately — no
        recomputation, just a normal `Dataset` streamed shard by shard. On a
        miss the pipeline is run once, its samples committed as a new version of
        `name` (shards dedup against all existing storage), and the ref
        published so every other consumer of the same pipeline hits it.

        Because materialization is deterministic, concurrent first-runs
        converge: identical output dedups to the same shards by content, and
        every reader after the ref settles resolves the same snapshot (a tight
        race may leave one redundant, unreferenced manifest — never wrong data).

        The pipeline must yield storable samples `(key, {field: bytes})` — the
        packer rejects anything else. Preprocess into the encoded domain
        (tokens, features, resampled audio) and store the bytes; decode cheaply
        downstream. `tag` forces a fresh identity when a transform's *code*
        changes without its name (see `Pipeline.fingerprint`).

        `meta` and `recipe` are forwarded to the underlying `commit()` so a
        derived version can carry the same manifest metadata a hand-committed
        one would (e.g. a `layout`/`fields` key a decoder dispatches on). They
        are merged with the reserved derivation keys `derived_from`,
        `fingerprint` and `tag`, which always win on conflict — user `meta`
        can never shadow them. Because the derivation ref is keyed on the
        pipeline `fingerprint` (which does *not* include `meta`), keep `meta`
        a deterministic function of the pipeline: the first materialization to
        publish the ref sets the meta every later consumer resolves.

        Raises `ValueError` (via `fingerprint`) for non-reproducible pipelines.
        Do not run concurrently with `gc()` (same caveat as `commit`).
        """
        say = progress or (lambda _msg: None)
        _check_name(name)
        fingerprint = pipeline.fingerprint(tag=tag)
        ref = _derived_key(name, fingerprint)
        existing = self.derivation(name, fingerprint)
        if existing is not None:
            say(f"derive {name}: hit {fingerprint[:12]} → {existing.version[:12]}")
            return existing

        say(f"derive {name}: miss {fingerprint[:12]}, materializing")
        merged_meta = {
            **(meta or {}),
            "derived_from": pipeline.source_versions(),
            "fingerprint": fingerprint,
            "tag": tag,
        }
        if isinstance(pipeline, Recipe):
            merged_meta["recipe_spec"] = pipeline.spec()
            items = pipeline.items()
            codec = pipeline.codec
        else:
            items = pipeline.iter_epoch(0)
            codec = None
        manifest = self._store(
            name, items, codec, False, merged_meta, recipe, target_shard_size, progress
        )
        if not self._claim(ref, manifest.version):
            winner = self.derivation(name, fingerprint)
            if winner is not None:
                return winner
            # Repair a dangling ref left by a pre-redesign deletion.
            self.remote.put_bytes(ref, manifest.version.encode())
        self.remote.put_bytes(_ref_key(name), manifest.version.encode())
        return Dataset(self, manifest)

    def _claim(self, ref: str, version: str) -> bool:
        create = getattr(self.remote, "put_if_absent", None)
        if create is not None:
            return create(ref, version.encode())
        if self.remote.exists(ref):
            return False
        self.remote.put_bytes(ref, version.encode())
        return True

    def derivation(self, name: str, fingerprint: str) -> Dataset | None:
        """Look up an existing derivation without triggering a build."""
        _check_name(name)
        try:
            ref = _derived_key(name, _digest(fingerprint))
            version = _digest(self.remote.get_bytes(ref).decode().strip())
            return Dataset(self, self.manifest(name, version, refresh=True))
        except NotFoundError:
            return None

    def adopt(
        self, name: str, fingerprint: str, version: str, *, replace: bool = False
    ) -> Dataset:
        """Explicitly attest that an existing snapshot implements this recipe."""
        manifest = self.manifest(name, version, refresh=True)
        ref = _derived_key(name, _digest(fingerprint))
        if replace:
            self.remote.put_bytes(ref, manifest.version.encode())
        elif not self._claim(ref, manifest.version):
            current = self.remote.get_bytes(ref).decode().strip()
            if current != manifest.version:
                raise ValueError("different derivation exists; pass replace=True")
        return Dataset(self, manifest)

    # -- resolution & reads --------------------------------------------------

    def resolve(self, name: str, version: str | None = None) -> str:
        """Resolve to a full version id: explicit (prefixes allowed) →
        dload.lock → refs/latest."""
        _check_name(name)
        if version is not None:
            if len(version) == _FULL_DIGEST_LEN:
                return _digest(version)
            matches = [v for v in self._manifest_digests(name) if v.startswith(version)]
            if not matches:
                raise NotFoundError(f"{name}: no version matching {version!r}")
            if len(matches) > 1:
                raise NotFoundError(f"{name}: version prefix {version!r} is ambiguous")
            return matches[0]
        pinned = self._read_lock().get(name)
        if pinned is not None:
            return _digest(pinned)
        try:
            return self.latest(name)
        except NotFoundError:
            raise NotFoundError(f"dataset {name!r} not found in remote") from None

    def _cache_manifest(self, name: str, version: str, raw: bytes) -> None:
        path = self._manifest_dir / name / f"{version}.json"
        _atomic_write(path, lambda tmp: tmp.write_bytes(raw))

    def manifest(
        self, name: str, version: str | None = None, *, refresh: bool = False
    ) -> Manifest:
        """Verified snapshot. `refresh=True` checks continued remote availability."""
        resolved = self.resolve(name, version)
        path = self._manifest_dir / name / f"{resolved}.json"
        if not refresh and path.exists():
            try:
                return _verified(name, resolved, path.read_bytes())
            except (FileNotFoundError, IntegrityError):
                pass
        raw = self.remote.get_bytes(_manifest_key(name, resolved))
        manifest = _verified(name, resolved, raw)
        self._cache_manifest(name, resolved, raw)
        return manifest

    def dataset(self, name: str, version: str | None = None) -> "Dataset":
        return Dataset(self, self.manifest(name, version))

    def list_datasets(self) -> list[str]:
        names = {
            key.split("/")[1]
            for key in self.remote.list("datasets/")
            if key.count("/") == 3 and "/manifests/" in key and key.endswith(".json")
        }
        return sorted(names)

    def versions(self, name: str) -> list[Manifest]:
        """All manifests of a dataset, newest first."""
        digests = self._manifest_digests(name)
        if not digests:
            raise NotFoundError(f"dataset {name!r} not found in remote")
        return self._load_manifests(name, digests)

    def _load_manifests(self, name: str, digests: list[str]) -> list[Manifest]:
        manifests = [self.manifest(name, d) for d in digests]
        return sorted(manifests, key=lambda m: m.created, reverse=True)

    def _manifest_digests(self, name: str) -> list[str]:
        _check_name(name)
        prefix = f"datasets/{name}/manifests/"
        return [
            key.removeprefix(prefix).removesuffix(".json")
            for key in self.remote.list(prefix)
        ]

    # -- pinning (dload.lock) --------------------------------------------------

    def pin(self, name: str, version: str | None = None) -> str:
        """Pin `name` in dload.lock to `version` (default: current
        refs/latest, deliberately bypassing an existing pin)."""
        if version is not None:
            resolved = self.resolve(name, version)
        else:
            resolved = self.latest(name)
        entries = self._read_lock()
        entries[name] = resolved
        self._write_lock(entries)
        return resolved

    def unpin(self, name: str) -> None:
        entries = self._read_lock()
        if entries.pop(name, None) is not None:
            self._write_lock(entries)

    def _read_lock(self) -> dict[str, str]:
        if not self.lock_path.exists():
            return {}
        return dict(tomllib.loads(self.lock_path.read_text()).get("datasets", {}))

    def _write_lock(self, entries: dict[str, str]) -> None:
        lines = ["# Pinned dataset versions, managed by `dload pin`.", "[datasets]"]
        lines += [
            f'{json.dumps(k, ensure_ascii=False)} = "{v}"'
            for k, v in sorted(entries.items())
        ]
        _atomic_write(
            self.lock_path, lambda tmp: tmp.write_text("\n".join(lines) + "\n")
        )

    # -- shard access ----------------------------------------------------------

    def open_shard(self, shard: ShardInfo) -> PinnedShard:
        """Pinned local handle; downloads from the remote when not cached."""
        key = _shard_key(shard.digest)
        return self.cache.ensure(
            shard.digest, shard.size, lambda dest: self.remote.get_to_file(key, dest)
        )

    def fetch(
        self, manifest: Manifest, *, workers: int = 8, progress: Progress | None = None
    ) -> None:
        """Materialize every shard of `manifest` into the local cache."""
        self._fetch_shards(manifest.name, manifest.shards, workers, progress)

    def _fetch_shards(
        self,
        name: str,
        shards: Sequence[ShardInfo],
        workers: int,
        progress: Progress | None,
    ) -> None:
        say = progress or (lambda _msg: None)
        unique = list(dict.fromkeys(shards))
        total = sum(s.size for s in unique)
        budget = self.cache.budget
        if budget is not None and total + self.cache.materialized_bytes() > budget:
            raise CacheFullError(
                f"{name} is {format_size(total)} but the cache budget "
                f"is {format_size(budget)}; stream it instead of fetching it fully"
            )
        missing = []
        for shard in unique:
            # Warm the target set before evicting unrelated LRU entries. Don't
            # keep a descriptor open per shard on multi-terabyte datasets.
            pin = self.cache.pin_existing(shard.digest)
            if pin is None:
                missing.append(shard)
            else:
                pin.release()
        say(
            f"{name}: {len(unique) - len(missing)} shards cached, fetching {len(missing)}"
        )

        def load(shard: ShardInfo) -> None:
            self.open_shard(shard).release()

        with ThreadPoolExecutor(max_workers=workers) as pool:
            tasks = [pool.submit(copy_context().run, load, s) for s in missing]
            for i, task in enumerate(tasks, 1):
                task.result()
                say(f"fetched {i}/{len(missing)}")

    # -- destructive maintenance -------------------------------------------------

    def delete_dataset(self, name: str, version: str | None = None) -> None:
        """Delete one version, or the whole dataset when version is None.
        Shared shards are left alone — run gc() to reclaim them."""
        _check_name(name)
        resolved = None if version is None else self.resolve(name, version)
        for ref in list(self.remote.list(f"datasets/{name}/derived/")):
            if (
                resolved is None
                or self.remote.get_bytes(ref).decode().strip() == resolved
            ):
                self.remote.delete(ref)
        for key in list(self.remote.list(index_prefix(name, resolved))):
            self.remote.delete(key)
        digests = self._manifest_digests(name) if resolved is None else [resolved]
        for digest in digests:
            self.remote.delete(_manifest_key(name, digest))
            (self._manifest_dir / name / f"{digest}.json").unlink(missing_ok=True)
        if resolved is None:
            self.remote.delete(_ref_key(name))
            return
        remaining = self._load_manifests(name, self._manifest_digests(name))
        if remaining:
            self.remote.put_bytes(_ref_key(name), remaining[0].version.encode())
        else:
            self.remote.delete(_ref_key(name))

    def gc(self, *, progress: Progress | None = None) -> tuple[int, int]:
        """Delete remote shards referenced by no manifest of any dataset.
        Returns (shards_deleted, bytes_freed). Do not run concurrently
        with a commit."""
        say = progress or (lambda _msg: None)
        referenced: set[str] = set()
        for name in self.list_datasets():
            # A dataset observed mid-delete may have no manifests left;
            # skip it rather than aborting the whole collection.
            manifests = self._load_manifests(name, self._manifest_digests(name))
            for m in manifests:
                referenced.update(s.digest for s in m.shards)
        deleted = freed = 0
        for key in list(self.remote.list("shards/")):
            digest = key.rsplit("/", 1)[-1]
            if digest not in referenced:
                freed += self.remote.size(key)
                self.remote.delete(key)
                self.cache.evict(digest)
                deleted += 1
                say(f"deleted orphan shard {digest[:12]}")
        return deleted, freed
