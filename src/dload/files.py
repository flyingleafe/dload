"""Read legacy directory datasets without making file semantics mandatory."""

from __future__ import annotations

import tempfile
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

from .cache import _DigestLock
from .errors import ConfigError

if TYPE_CHECKING:
    from .dataset import Dataset
    from .repo import Repository


def _relative(text: str) -> PurePosixPath:
    path = PurePosixPath(text)
    if (
        not path.parts
        or path.is_absolute()
        or ".." in path.parts
        or "\\" in text
        or ":" in text
        or "\0" in text
    ):
        raise ValueError(f"unsafe file path: {text!r}")
    return path


def _write_tree(ds: Dataset, root: Path, *, managed: bool) -> int:
    layout = ds.meta.get("layout")
    fields = ds.meta.get("fields") or {}
    special = ds.meta.get("meta_sample") or {}
    if not isinstance(fields, dict):
        fields = {}
    if not fields and layout not in (
        None,
        "raw-files",
        "raw-files-v1",
        "sample-dir-v1",
    ):
        raise ValueError(f"no directory mapping for layout {layout!r}")
    cache = ds.repo.cache
    size = 0
    try:
        for ref in ds.refs():
            key = _relative(ref.key)
            for field in ds._projection if ds._projection is not None else ref.fields:
                if ref.key == special.get("key"):
                    rel = _relative(special["fields"][field])
                elif field in fields:
                    ext = fields[field]
                    filename = (
                        ext
                        if "." in ext
                        else (field if ext in ("", "data") else f"{field}.{ext}")
                    )
                    rel = key / _relative(filename)
                elif field in ("", "data"):
                    rel = key
                else:
                    rel = key.with_name(f"{key.name}.{_relative(field)}")
                dest = root / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                source = ref.field(field)
                if managed:
                    with cache._lock:
                        cache._reserve_locked("materialized files", source.size)
                size += source.size
                with dest.open("xb") as out, source.open() as inp:
                    while chunk := inp.read(1 << 20):
                        out.write(chunk)
        return size
    finally:
        if managed:
            with cache._lock:
                cache._reserved -= size


def export_directory(ds: Dataset, destination: Path) -> Path:
    """Atomically export into a new or empty directory; never merge trees."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and (
        not destination.is_dir() or any(destination.iterdir())
    ):
        raise FileExistsError(destination)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        tree = Path(tmp) / "data"
        tree.mkdir()
        _write_tree(ds, tree, managed=False)
        tree.replace(destination)
    return destination


def materialize(ds: Dataset) -> Path:
    """Budgeted, reusable directory retained until explicit cache clearing."""
    cache = ds.repo.cache
    identity = ds._selection_id or ds.version
    parent = cache.root / "trees"
    target = parent / identity
    lock = _DigestLock(cache.root / "locks" / "trees" / identity)
    try:
        if not lock.acquire_exclusive(cache.lock_timeout):
            raise TimeoutError(f"materializing {ds.name}")
        if not target.exists():
            parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=cache.tmp_dir) as tmp:
                staged = Path(tmp) / "tree"
                data = staged / "data"
                data.mkdir(parents=True)
                size = _write_tree(ds, data, managed=True)
                (staged / "size").write_text(str(size))
                staged.rename(target)
        return target / "data"
    finally:
        lock.close()


def resolve_uri(repo: Repository, uri: str) -> Path:
    if not uri.startswith("dload:"):
        return Path(uri)
    spec, _, path = uri[6:].lstrip("/").partition("/")
    name, _, version = spec.partition("@")
    if not name:
        raise ConfigError("expected dload:NAME[@VERSION][/path]")
    suffix = _relative(path) if path else PurePosixPath()
    return repo.dataset(name, version or None).materialize() / suffix
