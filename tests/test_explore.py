"""Black-box snapshot inspection, independent of any consumer project."""

import base64
import json
import pickle
from datetime import UTC, datetime

import pytest

import dload
from dload.cache import ShardCache
from helpers import build_repo, freeze_repo_clock, local_remote, make_samples


class Text:
    layout = "text-v1"

    def encode(self, item):
        return {"text": item.encode()}

    def decode(self, sample):
        return sample[1]["text"].decode()

    def describe_item(self, key, item):
        return {"letters": len(item), "family": item[0]}

    def describe(self, ref):
        return self.describe_item(ref.key, ref.field("text").read().decode())


# Captured from the released v0.3.2 writer, not generated with the reader under test.
VERSION = "647f69ce0aead57cc483565ccdfebf32f412356462e986fdfb9e707b0ddf7f87"
DIGEST = "432552610983a8a4e89e634caac9bbbab223064cccc00f7c6f1eb562f0580216"
FP = "29c413dcbb504f7ab5ea555a25b613ff2052b90e8f827ad837fa519f83e5267a"
PACK = (
    "b25ldHdvgqRrZXlzkqFhoWKnc2FtcGxlc5KBpHRleHSSAAOBpHRleHSSAwMmAAAAAAAAAERMT0FEUEsx"
)


def test_existing_bucket_can_be_explored_and_derived_without_writes(tmp_path):
    repo = dload.Repository.local(tmp_path, codecs=[Text()])
    manifest = {
        "created": "2026-01-01T00:00:00Z",
        "format": 1,
        "meta": {"layout": Text.layout},
        "name": "legacy",
        "recipe": None,
        "shards": [{"digest": DIGEST, "num_samples": 2, "size": 60}],
        "version": VERSION,
    }
    remote = local_remote(repo)
    remote.put_bytes(f"shards/43/{DIGEST}", base64.b64decode(PACK))
    remote.put_bytes(
        f"datasets/legacy/manifests/{VERSION}.json", json.dumps(manifest).encode()
    )
    remote.put_bytes(f"datasets/legacy/derived/{FP}", VERSION.encode())
    repo.lock_path.write_text(f'[datasets]\nlegacy = "{VERSION}"\n')
    remote.op_counts.clear()
    ds = repo.dataset("legacy")
    assert ds.version == VERSION
    assert ds[0] == "one" and ds[-1] == "two"
    assert ds.raw[1] == ("b", {"text": b"two"})
    assert ds.by_key("b") == "two"
    assert ds.table()["letters"] == [3, 3]
    ds.build_index()
    assert ds.where(family="t")[0] == "two"
    assert remote.op_counts.get("get_to_file", 0) == 0
    assert list(ds) == ["one", "two"]
    old = ds.samples().shuffle(seed=41)
    assert old.fingerprint() == FP
    assert repo.derive("legacy", old).version == VERSION
    assert not any(k.startswith("put") or k == "delete" for k in remote.op_counts)
    assert list(dload.Repository.local(tmp_path).dataset("legacy")) == list(
        ds.samples()
    )


def test_explicit_root_resolves_cache_and_pins(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    project = tmp_path / "project"
    project.mkdir()
    for key in (
        "DLOAD_BUCKET",
        "DLOAD_ENDPOINT_URL",
        "DLOAD_CACHE_DIR",
        "R2_ACCOUNT_ID",
    ):
        monkeypatch.delenv(key, raising=False)
    (project / "dload.toml").write_text(
        '[remote]\nbucket="example"\nendpoint_url="http://localhost"\n[cache]\ndir="cache"\n'
    )
    repo = dload.Repository.open(root=project)
    assert repo.cache.root == project / "cache"
    repo.pin("a.b", VERSION)
    with repo.offline():
        assert repo.catalog(details=False)[0]["name"] == "a.b"
        assert "1 pins" in repr(repo)
        assert "error" in repo.catalog()[0]
    assert (project / "dload.lock").exists()
    assert not (tmp_path / "dload.lock").exists()


def test_catalog_distinguishes_pins_latest_and_cached_and_survives_restart(tmp_path):
    repo = dload.Repository.local(tmp_path)
    first = repo.commit("first", [("a", "apple")], codec=Text())
    repo.pin("first")
    latest = repo.commit("first", [("b", "blue")], codec=Text())
    repo.commit("other", [], meta={"description": "<script>"})
    repo.pin("gone", VERSION)
    catalog = repo.catalog("remote")
    assert catalog[0]["version"] == latest.version
    assert catalog[0]["pin"] == first.version
    assert catalog.where(layout=Text.layout)["samples"] == [1]
    assert "&lt;script&gt;" in catalog._repr_html_()
    assert list(catalog.to_pandas().name) == ["first", "other"]
    fresh = dload.Repository.local(tmp_path)
    with fresh.offline():
        assert len(fresh.catalog("cached")) == 3
        pinned = fresh.catalog()
        assert pinned[0]["version"] == first.version
        assert pinned[0]["cached_bytes"] == first.total_bytes
        assert "error" in pinned[1]
        assert fresh.dataset("first")[0][0] == "a"
        assert "first" in repr(pinned)


def test_pinned_manifest_cannot_be_substituted(tmp_path):
    repo = build_repo(tmp_path)
    a = repo.commit("a", make_samples(4))
    b = repo.commit("b", make_samples(2))
    key = f"datasets/a/manifests/{a.version}.json"
    cached = tmp_path / "cache" / "manifests" / "a" / f"{a.version}.json"
    cached.write_bytes(b"{")
    assert repo.manifest("a") == a
    repo.remote.put_bytes(key, b.to_json().encode())
    with pytest.raises(dload.IntegrityError):
        repo.manifest("a", refresh=True)
    with repo.offline():
        assert repo.manifest("a", a.version) == a


def test_typed_exploration_table_selection_split_and_training(tmp_path):
    r = dload.Repository.local(tmp_path, codecs=[Text()])
    items = [(str(i), item) for i, item in enumerate(["aa", "ab", "bcd", "cdef", "e"])]
    m = r.commit("letters", items, codec=Text(), index=True, target_shard_size=3)
    ds = r.dataset("letters")
    index = ds.index()
    assert index and index.identity == ds.build_index(refresh=True).identity
    assert ds.count_by("family") == {"a": 2, "b": 1, "c": 1, "e": 1}
    assert len(ds.where(dload.col("fields").contains("text"))) == len(ds)
    assert len(ds.where(dload.col("key").contains("0"))) == 1
    assert ds.describe("letters") == {"count": 5, "min": 1, "max": 4, "mean": 2.4}
    assert ds.schema["observed"] == {"text": 5}
    assert ds.summary()["cold_bytes"] == 0
    assert ds.preview(2)["family"] == "b"
    with pytest.raises(ValueError, match="preview"):
        ds.preview(1, seconds=3)
    assert list(ds.where(dload.col("letters") > 2)) == ["bcd", "cdef"]
    assert list(ds.where(dload.col("family").isin(["a", "e"]))) == ["aa", "ab", "e"]
    train, valid = ds.split(valid=0.5, seed=6, group_by="family")
    assert not set(train.table()["family"]) & set(valid.table()["family"])
    assert len(train) + len(valid) == len(ds)
    assert (
        ds.sample(3, seed=0).table()["position"]
        == ds.sample(3, seed=0).table()["position"]
    )
    assert ds.table(columns=["key"], offset=2, limit=1)[0] == {"key": "2"}
    assert list(ds.select_shards(slice(0, 1))) == ["aa", "ab"]
    assert list(ds.select(keys=["4", "1"])) == ["e", "ab"]
    assert list(ds[::-1]) == [item for _, item in reversed(items)]
    assert list(ds[:0].samples()) == []
    view = ds[[4, 0, 2, 4]]
    assert isinstance(view, dload.DatasetView)
    assert view.version == m.version and view.ref(1).position == 0
    assert view.table()["position"] == [4, 0, 2, 4]
    assert list(pickle.loads(pickle.dumps(view.stream()))) == ["e", "aa", "bcd", "e"]
    assert view[1:3].by_key("2") == "bcd"
    with pytest.raises(KeyError):
        view.by_key("1")
    with pytest.raises(ValueError, match="ambiguous"):
        view.by_key("4")
    with pytest.raises(IndexError):
        ds[-6]
    with pytest.raises(ValueError, match="layout"):
        r.commit("bad", items, codec=Text(), meta={"layout": "wrong"})
    assert ds.stream().fingerprint() != ds.samples().fingerprint()
    assert ds[:2].samples().fingerprint() != ds[2:].samples().fingerprint()
    assert ds[1:3].samples().fingerprint() == ds[[1, 2]].samples().fingerprint()
    assert r.derive("two", ds[1:3].samples()).parents == {"letters": ds.version}


def test_annotations_query_without_payload_reads_and_partial_visibility(tmp_path):
    repo = build_repo(tmp_path)
    repo.commit("d", make_samples(6), target_shard_size=128)
    ds = repo.dataset("d")
    with pytest.raises(dload.DloadError, match="build_index"):
        ds.where(label=1)
    ds.build_index(max_shards=1)
    assert ds.table()["position"] == [0, 1]
    assert "1/3" in ds.table().coverage
    with pytest.raises(dload.DloadError, match="incomplete"):
        ds.where(label=1)
    ds.build_index()
    ds.publish_index()
    ds.build_index(name="labels", extractor=lambda ref: {"label": ref.position % 2})
    key = ds.publish_index("labels")
    cold = dload.Repository(repo.remote, ShardCache(tmp_path / "fresh", None))
    remote_ds = cold.dataset("d")
    remote_ds.index(remote=True)
    annotated = remote_ds.with_index("labels")
    with cold.offline():
        selected = annotated.where(label=1)
        assert selected.table()["key"] == ["s00001", "s00003", "s00005"]
        assert selected.table(limit=None)["size"] == [64] * 3
        assert selected.count_by("label") == {1: 3}
        assert selected.summary()["cold_bytes"] == ds.manifest.total_bytes
    assert cold.cache.used_bytes() == 0
    assert list(selected.samples()) == make_samples(6)[1::2]
    repo.delete_dataset("d", ds.version)
    assert not repo.remote.exists(key)


def test_projection_and_shard_selection_preserve_order_and_skip_downloads(tmp_path):
    repo = build_repo(tmp_path)
    samples = [(str(i), {"a": b"a", "b": bytes([i])}) for i in range(8)]
    repo.commit("d", samples, target_shard_size=4)
    cold = build_repo(tmp_path, remote=local_remote(repo), cache_name="cold")
    ds = cold.dataset("d")
    view = ds.select_shards([2, 0]).project("b")
    expected = [(str(i), {"b": bytes([i])}) for i in (4, 5, 0, 1)]
    assert view[-1] == expected[-1]
    assert view.ref(0).read() == expected[0]
    assert view.inspect()["field"] == ["b"]
    with pytest.raises(KeyError):
        view.ref(0).field("a")
    assert list(view.samples()) == expected
    assert local_remote(repo).op_counts.get("get_to_file") == 2
    assert len(view.shards) == 2
    assert sorted(view.samples(order="global", seed=1)) == sorted(expected)
    assert (
        view.samples().fingerprint() != ds.select_shards([2, 0]).samples().fingerprint()
    )
    assert len(view[[1, 0]].shards) == 1


def test_content_id_and_historical_versions_are_distinct(tmp_path, monkeypatch):
    repo = build_repo(tmp_path)
    freeze_repo_clock(monkeypatch, [datetime(2026, 1, i, tzinfo=UTC) for i in (1, 2)])
    versions = [repo.commit("d", make_samples(3)).version for _ in range(2)]
    a, b = (repo.dataset("d", v) for v in versions)
    assert a.content_id == b.content_id
    assert [m.version for m in a.versions()] == versions[::-1]
    assert a.version != b.version
