import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

import dload
from helpers import build_repo, local_remote, make_samples


class Number:
    layout = "number-v1"

    def encode(self, x):
        return {"value": bytes([x])}

    def decode(self, sample):
        return sample[1]["value"][0]


def lengths(source, scale):
    for key, fields in source.samples():
        yield key, len(fields["data"]) * scale


def identity(sample):
    return sample


def test_external_dependencies_and_versioned_transform(tmp_path):
    repo = build_repo(tmp_path)
    repo.commit("raw", make_samples(5, size=2))
    ds = repo.dataset("raw")

    def build(source=ds, version=1, dependency="v1"):
        return dload.Recipe(
            build=lengths,
            version=version,
            inputs={"source": source},
            parameters={"scale": 3},
            dependencies={"weights": dependency},
            codec=Number(),
        )

    recipe = build()
    result = repo.derive("sizes", recipe)
    assert list(result) == [6] * 5
    assert result.parents == {"source": ds.version}
    assert result.meta["recipe_spec"]["inputs"]["source"]["name"] == "raw"
    assert result.meta["recipe_spec"]["dependencies"] == {"weights": "v1"}
    assert repo.derive("sizes", build()).version == result.version
    assert repo.derive("sizes", build(ds[2:])).version != result.version
    assert len(repo.derive("sizes", build(ds[2:]))) == 3
    assert (
        len(
            {
                recipe.fingerprint(),
                build(version=2).fingerprint(),
                build(dependency="v2").fingerprint(),
            }
        )
        == 3
    )
    first = ds.samples().map(dload.transform(version=1)(identity)).fingerprint()
    second = ds.samples().map(dload.transform(version=2)(identity)).fingerprint()
    assert first != second
    with pytest.raises(ValueError, match="distinct"):
        dload.Recipe(lengths, 1, {"source": ds}, {"source": 1}).fingerprint()


def test_canonical_epoch_and_public_adoption(tmp_path):
    repo = build_repo(tmp_path)
    repo.commit("src", make_samples(16), target_shard_size=128)
    pipe = repo.dataset("src").samples().shuffle(seed=2)
    expected = list(pipe)
    out = repo.derive("dst", pipe)
    assert list(out.samples()) == expected
    assert list(pipe) == list(pipe.iter_epoch(1))
    fp = pipe.fingerprint(tag="adopt")
    assert repo.derivation("dst", fp) is None
    assert repo.adopt("dst", fp, out.version[:12]).version == out.version
    assert repo.derive("dst", pipe, tag="adopt").version == out.version
    other = repo.commit("dst", make_samples(2))
    with pytest.raises(ValueError, match="replace"):
        repo.adopt("dst", fp, other.version)
    repo.adopt("dst", fp, other.version, replace=True)
    repo.delete_dataset("dst", out.version)
    assert repo.derivation("dst", pipe.fingerprint()) is None
    assert repo.derive("dst", pipe, tag="adopt").version == other.version
    repo.delete_dataset("dst")
    assert repo.list_datasets() == ["src"]
    assert list(repo.remote.list("datasets/dst/")) == []
    assert list(repo.derive("dst", pipe).samples()) == expected


def test_old_dangling_reference_is_repaired(tmp_path):
    repo = build_repo(tmp_path)
    pipe = dload.from_iterable(make_samples(3))
    key = f"datasets/old/derived/{pipe.fingerprint()}"
    repo.remote.put_bytes(key, b"0" * 64)
    ds = repo.derive("old", pipe)
    assert repo.remote.get_bytes(key).decode() == ds.version
    assert list(repo.derive("old", pipe)) == make_samples(3)


_barrier = threading.Barrier(2)


def simultaneous():
    _barrier.wait(timeout=5)
    yield "one", {"a": b"hello"}


def test_concurrent_first_runs_return_same_manifest(tmp_path):
    repo = build_repo(tmp_path)

    def derive(i):
        r = build_repo(tmp_path, remote=local_remote(repo), cache_name=f"m{i}")
        return r.derive("out", dload.from_iterable(simultaneous), meta={"machine": i})

    with ThreadPoolExecutor(2) as pool:
        a, b = pool.map(derive, range(2))
    assert a.version == b.version == repo.latest("out")
    assert a.meta == b.meta


def test_tree_export_materialization_uri_and_cache_budget(tmp_path):
    repo = build_repo(tmp_path)
    m = repo.commit("files", [("a/b", {"txt": b"1234"}), ("readme", {"data": b"hi"})])
    ds = repo.dataset("files")
    path = ds.export_directory(tmp_path / "export")
    assert (path / "a/b.txt").read_bytes() == b"1234"
    assert (path / "readme").read_bytes() == b"hi"
    with pytest.raises(FileExistsError):
        ds.export_directory(path)
    repo.pin("files")
    tree = ds.materialize()
    assert repo.resolve_uri(f"dload:files@{m.version[:10]}/a/b.txt") == tree / "a/b.txt"
    assert repo.resolve_uri(str(path)) == path
    with repo.offline():
        assert repo.resolve_uri("dload:files/readme").read_bytes() == b"hi"
    assert repo.cache.used_bytes() == m.total_bytes + 6
    assert repo.cache.clear() == m.total_bytes + 6
    assert not tree.exists()
    tight = build_repo(
        tmp_path, remote=local_remote(repo), cache_name="tight", budget=5
    )
    with pytest.raises(dload.CacheFullError):
        tight.dataset("files").materialize()
    assert tight.cache.used_bytes() == 0
    with pytest.raises(ValueError, match="unsafe"):
        repo.resolve_uri("dload:files/../secret")


def test_sample_dir_extensions_and_bookkeeping(tmp_path):
    repo = build_repo(tmp_path)
    meta = {
        "layout": "sample-dir-v1",
        "fields": {"sound": "mix.wav", "tags": "txt"},
        "meta_sample": {"key": "_meta", "fields": {"head": "summary.json"}},
    }
    samples = [("_meta", {"head": b"{}"}), ("clip", {"sound": b"a", "tags": b"b"})]
    repo.commit("clips", samples, meta=meta)
    root = repo.dataset("clips").materialize()
    assert (root / "summary.json").read_bytes() == b"{}"
    assert (root / "clip/mix.wav").read_bytes() == b"a"
    assert (root / "clip/tags.txt").read_bytes() == b"b"


@pytest.mark.parametrize("key", ["../escaped", "/absolute", "..", "dir/../../secret"])
def test_unsafe_paths_never_write_an_export(tmp_path, key):
    repo = build_repo(tmp_path)
    repo.commit("bad", [(key, {"txt": b"bad"})])
    dest = tmp_path / "dest"
    with pytest.raises(ValueError, match="unsafe"):
        repo.dataset("bad").export_directory(dest)
    assert not dest.exists()
