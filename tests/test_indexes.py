from __future__ import annotations

import gzip
import json
import math
import pickle
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from dload.errors import DloadError, IntegrityError, NotFoundError
from dload.indexes import build_index, index_prefix, load_index, publish_index
from dload.io_policy import ReadBudgetExceeded, read_budget
from helpers import build_repo, local_remote, make_samples

SIZE = 64


def committed(repo, name="ds", n=10, per_shard=3, seed=0):
    repo.commit(name, make_samples(n, SIZE, seed), target_shard_size=SIZE * per_shard)
    return repo.dataset(name)


@pytest.fixture
def repo(tmp_path):
    return build_repo(tmp_path)


@pytest.fixture
def ds(repo):
    return committed(repo)  # 4 shards: 3 + 3 + 3 + 1


def cold(tmp_path, repo, name="ds"):
    """The same dataset seen from a machine with an empty cache."""
    other = build_repo(tmp_path, remote=local_remote(repo), cache_name="cold")
    return other.dataset(name)


def position_row(ref):
    return {"position": ref.position}


class Recorder:
    def __init__(self, fail_at=None):
        self.seen = []
        self.fail_at = fail_at

    def __call__(self, ref):
        if ref.position == self.fail_at:
            raise RuntimeError("extractor failed")
        self.seen.append(ref.position)
        return {"position": ref.position}


def rewrite_archive(repo, key, edit):
    """Replace a published index by `edit(lines)`."""
    lines = gzip.decompress(repo.remote.get_bytes(key)).splitlines()
    data = b"".join(line + b"\n" for line in edit(lines))
    repo.remote.put_bytes(key, gzip.compress(data))


# -- building ---------------------------------------------------------------


def test_ensure_index_bounds_continues_then_uses_published_snapshot(tmp_path, repo, ds):
    ds.build_index()
    ds.publish_index()
    reader = cold(tmp_path, repo)
    first = reader.ensure_index(max_shards=1)
    assert not first.complete and first.count == 3
    assert reader.ensure_index(max_shards=1).identity == first.identity
    assert reader.ensure_index(max_shards=2).count == 6
    with pytest.raises(ValueError):
        reader.ensure_index(max_shards=0)
    remote = local_remote(repo)
    assert remote.op_counts.get("get_to_file", 0) == 0
    complete = reader.ensure_index()
    assert complete.complete and remote.op_counts["get_to_file"] == 1
    with reader.repo.offline():
        assert reader.ensure_index().identity == complete.identity
        assert reader.where(key="s00002").table()["key"] == ["s00002"]


def test_ensure_index_offline_and_unpublished(ds):
    with ds.repo.offline():
        assert ds.ensure_index().complete
    other = ds.ensure_index(name="extra", extractor=position_row)
    assert other.row(4)["position"] == 4


def test_default_index_describes_every_sample_in_order(ds):
    index = build_index(ds)
    rows = list(index.rows())
    assert [p for p, _ in rows] == list(range(10))
    assert [r["key"] for _, r in rows] == [f"s{i:05d}" for i in range(10)]
    assert index.complete
    assert index.count == 10
    assert index.coverage == "4/4 shards, 10/10 samples"
    assert index.row(7) == rows[7][1]


def test_rows_at_keeps_requested_order_and_skips_uncovered_positions(ds):
    index = build_index(ds, extractor=position_row, max_shards=2)
    found = list(index.rows_at([5, 0, 6, 5, -1, 99]))
    assert [p for p, _ in found] == [5, 0, 5]
    assert [r["position"] for _, r in found] == [5, 0, 5]


def test_lookup_finds_every_covered_position_of_a_key(repo):
    keys = ["b", "a", "b", "c", "b", "a"]
    repo.commit("dup", [(k, {"d": b"x" * SIZE}) for k in keys], target_shard_size=SIZE)
    ds = repo.dataset("dup")
    partial = build_index(ds, max_shards=4)
    full = build_index(ds)
    assert sorted(partial.lookup({"a", "b", "zz"})) == [(0, "b"), (1, "a"), (2, "b")]
    assert list(full.lookup(["b"])) == [(0, "b"), (2, "b"), (4, "b")]
    assert list(full.lookup(["c", "a"])) == [(3, "c"), (1, "a"), (5, "a")]


def test_uncached_shards_are_indexed_by_ranged_reads_within_budget(tmp_path, repo):
    n, size = 40, 50_000
    repo.commit("big", make_samples(n, size), target_shard_size=size * 20)
    fresh = cold(tmp_path, repo, "big")

    def head(ref):
        return {"head": ref.field("data").read_range(0, 4).hex()}

    with read_budget("200KB") as budget:
        rows = [r for _, r in build_index(fresh, extractor=head).rows()]
    assert rows == [
        {"key": key, "head": fields["data"][:4].hex()}
        for key, fields in make_samples(n, size)
    ]
    assert 0 < budget.stats.remote_bytes < 200_000
    with read_budget(0), pytest.raises(ReadBudgetExceeded):
        build_index(fresh, extractor=head, refresh=True)


def test_custom_annotations_roundtrip(ds):
    def annotate(ref):
        return {
            "text": "naïve \n \ud800",
            "tags": ["a", {"b": None}],
            "big": 2**80,
            "snr": np.float32(0.5),
            "peaks": np.arange(3),
            "loss": math.inf,
        }

    row = build_index(ds, name="custom", extractor=annotate).row(3)
    assert row == {
        "key": "s00003",
        "text": "naïve \n \ud800",
        "tags": ["a", {"b": None}],
        "big": 2**80,
        "snr": 0.5,
        "peaks": [0, 1, 2],
        "loss": math.inf,
    }


@pytest.mark.parametrize(
    "bad", [{"key": "other"}, {1: "x"}, {"raw": b"bytes"}, ["not", "a", "dict"]]
)
def test_unusable_rows_are_rejected(ds, bad):
    with pytest.raises(ValueError):
        build_index(ds, extractor=lambda ref: bad)
    assert load_index(ds) is None


def test_existing_index_is_reused_until_refreshed(ds):
    build_index(ds, extractor=lambda ref: {"v": 1})
    assert build_index(ds, extractor=lambda ref: {"v": 2}).row(0)["v"] == 1
    refreshed = build_index(ds, extractor=lambda ref: {"v": 2}, refresh=True)
    assert refreshed.row(0)["v"] == 2


def test_empty_dataset_is_complete(repo):
    repo.commit("empty", [])
    index = build_index(repo.dataset("empty"))
    assert index.complete
    assert list(index.rows()) == []


def test_concurrent_builds_extract_once(ds):
    extract = Recorder()
    with ThreadPoolExecutor(4) as pool:
        jobs = [pool.submit(build_index, ds, extractor=extract) for _ in range(4)]
        assert len({job.result().identity for job in jobs}) == 1
    assert sorted(extract.seen) == list(range(10))


# -- partial coverage -------------------------------------------------------


def test_incremental_build_continues_where_it_stopped(ds):
    extract = Recorder()
    partial = build_index(ds, extractor=extract, max_shards=1)
    assert not partial.complete
    assert partial.coverage == "1/4 shards, 3/10 samples"
    with pytest.raises(KeyError):
        partial.row(3)

    build_index(ds, extractor=extract, max_shards=2)
    full = build_index(ds, extractor=extract, max_shards=5)
    assert full.complete
    assert extract.seen == list(range(10))
    # The older handle still describes exactly what it covered.
    assert [p for p, _ in partial.rows()] == [0, 1, 2]

    in_one_go = build_index(ds, extractor=Recorder(), refresh=True)
    assert in_one_go.identity == full.identity != partial.identity


def test_failed_build_keeps_finished_shards(ds):
    with pytest.raises(RuntimeError, match="extractor failed"):
        build_index(ds, extractor=Recorder(fail_at=7))
    index = load_index(ds)
    assert index is not None and index.count == 6

    extract = Recorder()
    assert build_index(ds, extractor=extract).complete
    assert extract.seen == [6, 7, 8, 9]


def test_failed_refresh_keeps_the_old_index(ds):
    before = build_index(ds, extractor=position_row)
    with pytest.raises(RuntimeError):
        build_index(ds, extractor=Recorder(fail_at=7), refresh=True)
    assert load_index(ds) == before


def test_handle_survives_pickling_but_not_a_different_rebuild(ds):
    index = pickle.loads(pickle.dumps(build_index(ds, extractor=position_row)))
    assert index.row(4)["position"] == 4
    build_index(ds, extractor=lambda ref: {"v": 1}, refresh=True)
    with pytest.raises(IntegrityError):
        index.row(4)


# -- prepared rows ----------------------------------------------------------


def test_prepared_rows_match_extraction_without_reading_samples(tmp_path, repo, ds):
    fresh = cold(tmp_path, repo)
    ops = dict(local_remote(repo).op_counts)
    prepared = build_index(
        fresh, rows=({"key": f"s{i:05d}", "position": i} for i in range(10))
    )
    assert local_remote(repo).op_counts == ops
    assert prepared.complete
    assert prepared.identity == build_index(ds, extractor=position_row).identity


@pytest.mark.parametrize("n", [0, 9, 11])
def test_prepared_rows_must_cover_the_snapshot_exactly(ds, n):
    with pytest.raises(ValueError):
        build_index(ds, rows=[{"key": "k"}] * n)
    assert load_index(ds) is None


# -- identity ---------------------------------------------------------------


def test_index_belongs_to_exact_dataset_name_and_extractor_version(repo, ds):
    index = build_index(ds, extractor=position_row)
    assert load_index(ds) == index
    assert load_index(ds, version=2) is None
    assert load_index(ds, name="other") is None

    newer = committed(repo, seed=1)
    assert load_index(newer) is None
    assert build_index(newer, extractor=position_row).identity != index.identity


def test_file_of_another_version_or_damaged_file_is_rejected(ds):
    v1 = build_index(ds)
    v2 = build_index(ds, version=2)
    v2.path.write_bytes(v1.path.read_bytes())
    with pytest.raises(IntegrityError):
        load_index(ds, version=2)
    v2.path.write_bytes(b"garbage" * 100)
    with pytest.raises(IntegrityError):
        load_index(ds, version=2)
    assert build_index(ds, version=2, refresh=True).complete


@pytest.mark.parametrize("name", ["", "..", "a/b", ".hidden"])
def test_index_name_cannot_escape_its_directory(ds, name):
    with pytest.raises(ValueError):
        build_index(ds, name=name)


# -- sharing ----------------------------------------------------------------


def test_publish_and_load_on_a_cold_machine(tmp_path, repo, ds):
    built = build_index(ds, name="notes", extractor=position_row)
    key = publish_index(ds, name="notes")
    assert key.startswith(index_prefix("ds", ds.version))
    assert repo.list_datasets() == ["ds"]

    fresh = cold(tmp_path, repo)
    assert load_index(fresh, name="notes") is None
    assert load_index(fresh, name="notes", version=2, remote=True) is None
    loaded = load_index(fresh, name="notes", remote=True)
    assert loaded is not None and loaded.complete
    assert loaded.identity == built.identity
    assert list(loaded.rows()) == list(built.rows())

    gets = local_remote(repo).op_counts["get_to_file"]
    assert load_index(fresh, name="notes", remote=True) == loaded
    assert local_remote(repo).op_counts["get_to_file"] == gets


def test_remote_load_replaces_a_partial_index_only_if_published(tmp_path, repo, ds):
    fresh = cold(tmp_path, repo)
    partial = build_index(fresh, extractor=position_row, max_shards=1)
    assert load_index(fresh, remote=True) == partial
    build_index(ds, extractor=position_row)
    publish_index(ds)
    loaded = load_index(fresh, remote=True)
    assert loaded is not None and loaded.complete


def test_only_complete_indexes_are_published(ds):
    with pytest.raises(NotFoundError):
        publish_index(ds)
    build_index(ds, max_shards=1)
    with pytest.raises(DloadError, match="incomplete"):
        publish_index(ds)


def test_published_index_is_immutable(repo, ds):
    build_index(ds, extractor=lambda ref: {"v": 1})
    key = publish_index(ds)
    data = repo.remote.get_bytes(key)
    assert publish_index(ds) == key

    build_index(ds, extractor=lambda ref: {"v": 2}, refresh=True)
    with pytest.raises(DloadError, match="new version"):
        publish_index(ds)
    assert repo.remote.get_bytes(key) == data


@pytest.mark.parametrize(
    "edit",
    [
        pytest.param(
            lambda ls: [*ls[:5], b'{"key":"s00004","v":9}', *ls[6:]], id="row"
        ),
        pytest.param(lambda ls: ls[:-1], id="missing"),
        pytest.param(lambda ls: [*ls, ls[-1]], id="extra"),
        pytest.param(lambda ls: [*ls[:3], b"[1]", *ls[4:]], id="not-an-object"),
        pytest.param(lambda ls: [*ls[:3], b"[" * 100_000, *ls[4:]], id="nested"),
        pytest.param(lambda ls: [], id="empty"),
        pytest.param(
            lambda ls: [
                json.dumps({**json.loads(ls[0]), "version": 2}).encode(),
                *ls[1:],
            ],
            id="header",
        ),
    ],
)
def test_tampered_remote_index_is_rejected(tmp_path, repo, ds, edit):
    build_index(ds, extractor=position_row)
    rewrite_archive(repo, publish_index(ds), edit)
    fresh = cold(tmp_path, repo)
    with pytest.raises(IntegrityError):
        load_index(fresh, remote=True)
    assert load_index(fresh) is None


def test_remote_sqlite_or_truncated_object_is_rejected(tmp_path, repo, ds):
    index = build_index(ds)
    key = publish_index(ds)
    archive = repo.remote.get_bytes(key)
    fresh = cold(tmp_path, repo)
    for data in (index.path.read_bytes(), archive[: len(archive) // 2], b""):
        repo.remote.put_bytes(key, data)
        with pytest.raises(IntegrityError):
            load_index(fresh, remote=True)
        assert load_index(fresh) is None
