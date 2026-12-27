"""Sparse access through a Repository: what is read, and how much of it is
downloaded."""

from __future__ import annotations

import io
import json
import random
import struct
import zipfile
from concurrent.futures import ThreadPoolExecutor

import msgpack
import pytest
from helpers import build_repo, local_remote

import dload.access as access
from dload.access import find_positions, iter_refs, sample_ref
from dload.errors import PackFormatError
from dload.io_policy import OfflineError, ReadBudgetExceeded, offline, read_budget
from dload.pack import FOOTER_SIZE, Sample
from dload.remote import LocalRemote

AUDIO = 100_000


def speech_samples(n: int) -> list[Sample]:
    """`label` and `audio` are adjacent; `meta` lies beyond the audio."""
    rng = random.Random(0)
    return [
        (
            f"utt{i:03d}",
            {
                "label": f"label-{i}".encode(),
                "audio": rng.randbytes(AUDIO),
                "meta": json.dumps({"n": i}).encode(),
            },
        )
        for i in range(n)
    ]


def commit(tmp_path, samples, *, per_shard_bytes=3 * AUDIO):
    """Commit `samples`; returns a repository on the same remote with an
    empty cache, and the dataset opened through it."""
    writer = build_repo(tmp_path, cache_name="writer")
    writer.commit("ds", samples, target_shard_size=per_shard_bytes)
    repo = build_repo(tmp_path, remote=local_remote(writer))
    ds = repo.dataset("ds")
    local_remote(repo).op_counts.clear()
    return repo, ds


def shard_path(repo, shard):
    return local_remote(repo).root / "shards" / shard.digest[:2] / shard.digest


# -- locating samples ----------------------------------------------------------


def test_filter_refs_keeps_view_order_and_repeats_without_payload(tmp_path):
    repo, ds = commit(tmp_path, speech_samples(6))
    with repo.read_budget("16KB"):
        chosen = ds[[4, 1, 0, 4]].filter_refs(
            lambda ref: ref.position % 2 == 0 and "audio" in ref.fields
        )
        assert [r.position for r in chosen.refs()] == [4, 0, 4]
    assert not repo.cache.used_bytes()
    assert [key for key, _ in chosen] == ["utt004", "utt000", "utt004"]


def test_refs_describe_and_read_every_sample(tmp_path):
    samples = speech_samples(8)
    _, ds = commit(tmp_path, samples)
    assert [s.num_samples for s in ds.manifest.shards] == [3, 3, 2]

    for position, (key, fields) in enumerate(samples):
        ref = sample_ref(ds, position)
        assert (ref.key, ref.position) == (key, position)
        assert ref.shard_index == position // 3
        assert ref.dataset_version == ds.version
        assert ref.fields == ("label", "audio", "meta")
        assert ref.size == sum(map(len, fields.values()))
        assert ref.read() == (key, fields)

    assert list(iter_refs(ds)) == [sample_ref(ds, i) for i in range(8)]


def test_duplicate_keys_are_distinct_samples(tmp_path):
    keys = ["dup", "a", "dup", "b", "c", "dup"]
    samples = [(k, {"v": bytes([i]) * 10}) for i, k in enumerate(keys)]
    _, ds = commit(tmp_path, samples, per_shard_bytes=30)
    assert len(ds.manifest.shards) == 2

    positions = find_positions(ds, "dup")
    assert positions == [0, 2, 5]
    assert [sample_ref(ds, p).read() for p in positions] == [
        samples[p] for p in positions
    ]
    assert find_positions(ds, "absent") == []


# -- how much is downloaded ----------------------------------------------------


def test_projected_read_downloads_only_those_fields(tmp_path):
    samples = speech_samples(6)
    repo, ds = commit(tmp_path, samples)
    ops = local_remote(repo).op_counts
    ref = sample_ref(ds, 4)
    assert ops == {"get_range": 1}

    label, meta = samples[4][1]["label"], samples[4][1]["meta"]
    with read_budget("unlimited") as budget:
        assert ref.read(["meta", "label"]) == (ref.key, {"meta": meta, "label": label})
    assert budget.stats.remote_requests == 2  # the audio between them is skipped
    assert budget.stats.remote_bytes == len(label) + len(meta)

    with read_budget("unlimited") as budget:
        assert ref.read() == samples[4]
    assert budget.stats.remote_requests == 1
    assert budget.stats.remote_bytes == ref.size
    assert "get_to_file" not in ops


def test_nearby_fields_share_a_request(tmp_path):
    fields = {"a": b"first", "gap": bytes(1000), "empty": b"", "b": b"second"}
    repo, ds = commit(tmp_path, [("k", fields)])
    ref = sample_ref(ds, 0)

    with read_budget("unlimited") as budget:
        assert ref.read(["b", "empty", "a"])[1] == {
            "b": b"second",
            "empty": b"",
            "a": b"first",
        }
    assert budget.stats.remote_requests == 1

    with read_budget(0) as budget:
        assert ref.read(["empty"]) == ("k", {"empty": b""})
        assert ref.read([]) == ("k", {})
    assert budget.stats.remote_requests == 0


def test_index_larger_than_the_first_tail_read(tmp_path):
    samples: list[Sample] = [(f"key-{i:05d}", {"v": b"%05d" % i}) for i in range(2000)]
    repo, ds = commit(tmp_path, samples)
    assert len(ds.manifest.shards) == 1

    assert sample_ref(ds, 1234).read() == samples[1234]
    assert local_remote(repo).op_counts == {"get_range": 3}  # index twice, payload


def test_walking_refs_reads_no_payload(tmp_path):
    _, ds = commit(tmp_path, speech_samples(30))
    shards = len(ds.manifest.shards)
    with read_budget("unlimited") as budget:
        assert len(list(iter_refs(ds))) == 30
    assert budget.stats.remote_requests == shards
    assert budget.stats.remote_bytes < ds.manifest.total_bytes / 7

    with read_budget(0):
        assert find_positions(ds, "utt007") == [7]


def test_policies_reach_index_loads_in_threads(tmp_path):
    _, ds = commit(tmp_path, speech_samples(30))
    with read_budget("10KB"), pytest.raises(ReadBudgetExceeded):
        list(iter_refs(ds))
    with offline(), pytest.raises(OfflineError):
        find_positions(ds, "utt029")


def test_concurrent_misses_download_an_index_once(tmp_path):
    samples = speech_samples(3)
    repo, ds = commit(tmp_path, samples)
    with ThreadPoolExecutor(8) as pool:
        refs = list(pool.map(lambda i: sample_ref(ds, i % 3), range(24)))
    assert [r.key for r in refs[:3]] == [k for k, _ in samples]
    assert local_remote(repo).op_counts == {"get_range": 1}


# -- caching and offline use ---------------------------------------------------


def test_indexes_survive_restart_and_work_offline(tmp_path):
    samples = speech_samples(7)
    repo, ds = commit(tmp_path, samples)
    list(iter_refs(ds))

    reopened = build_repo(tmp_path, remote=local_remote(repo)).dataset("ds")
    with offline():
        assert [r.key for r in iter_refs(reopened)] == [k for k, _ in samples]
        assert find_positions(reopened, "utt005") == [5]
        with pytest.raises(OfflineError):
            sample_ref(reopened, 5).read(["label"])


def test_cached_shards_are_read_locally(tmp_path):
    samples = speech_samples(4)
    repo, ds = commit(tmp_path, samples)
    repo.open_shard(ds.manifest.shards[0]).release()

    with offline(), read_budget("unlimited") as budget:
        ref = sample_ref(ds, 1)
        before = budget.stats.local_bytes
        assert ref.read(["meta", "label"])[1] == {
            name: samples[1][1][name] for name in ("meta", "label")
        }
        assert budget.stats.local_bytes - before == ref.size - AUDIO
        assert ref.field("audio").read() == samples[1][1]["audio"]
        with pytest.raises(OfflineError):
            sample_ref(ds, 3)


def test_index_evicted_from_memory_is_not_downloaded_again(tmp_path, monkeypatch):
    monkeypatch.setattr(access, "_INDEX_MEMORY", 0)
    samples = speech_samples(9)
    _, ds = commit(tmp_path, samples)
    expected = [k for k, _ in samples]
    assert [r.key for r in iter_refs(ds)] == expected
    with offline():
        assert [r.key for r in iter_refs(ds)] == expected


@pytest.mark.parametrize("damage", ["flip", "truncate", "empty"])
def test_damaged_saved_index_is_replaced(tmp_path, damage):
    samples = speech_samples(2)
    repo, ds = commit(tmp_path, samples)
    sample_ref(ds, 0)
    [saved] = [p for p in (repo.cache.root / "pack-index").rglob("*") if p.is_file()]
    good = saved.read_bytes()
    saved.write_bytes(
        {
            "flip": good[:-30] + bytes([good[-30] ^ 1]) + good[-29:],
            "truncate": good[: len(good) // 2],
            "empty": b"",
        }[damage]
    )

    reopened = build_repo(tmp_path, remote=local_remote(repo)).dataset("ds")
    assert sample_ref(reopened, 1).read() == samples[1]
    assert saved.read_bytes() == good


@pytest.mark.parametrize("damage", ["magic", "length", "span"])
def test_corrupt_remote_index_raises_and_is_not_kept(tmp_path, damage):
    samples = speech_samples(2)
    repo, ds = commit(tmp_path, samples)
    [shard] = ds.manifest.shards
    path = shard_path(repo, shard)
    good = path.read_bytes()
    (index_len,) = struct.unpack("<Q", good[-FOOTER_SIZE:-8])
    start = len(good) - FOOTER_SIZE - index_len
    if damage == "magic":
        bad = good[:-1] + b"9"
    elif damage == "length":
        bad = good[:-FOOTER_SIZE] + struct.pack("<Q", 1 << 60) + good[-8:]
    else:
        index = msgpack.unpackb(good[start:-FOOTER_SIZE])
        # Same encoded width, so the file size still matches the manifest.
        index["samples"][1]["audio"][0] += AUDIO
        encoded = msgpack.packb(index)
        assert encoded is not None and len(encoded) == index_len
        bad = good[:start] + encoded + good[-FOOTER_SIZE:]
    path.write_bytes(bad)
    with pytest.raises(PackFormatError):
        sample_ref(ds, 0)

    path.write_bytes(good)
    assert sample_ref(ds, 1).read() == samples[1]


def test_remote_without_ranges_downloads_the_shard(tmp_path):
    class WholeObjectRemote(LocalRemote):
        @property
        def get_range(self):  # type: ignore[override]
            raise AttributeError("get_range")

    samples = speech_samples(6)
    commit(tmp_path, samples)
    remote = WholeObjectRemote(tmp_path / "remote")
    ds = build_repo(tmp_path, remote=remote).dataset("ds")
    assert sample_ref(ds, 4).read(["label"])[1] == {"label": b"label-4"}
    assert sample_ref(ds, 5).read() == samples[5]
    assert remote.op_counts["get_to_file"] == 1


# -- fields --------------------------------------------------------------------


def test_read_range_clips_like_a_file(tmp_path):
    samples = speech_samples(2)
    _, ds = commit(tmp_path, samples)
    ref = sample_ref(ds, 0)
    label = ref.field("label")
    assert (label.name, label.size) == ("label", 7)
    assert label.read_range(2, 3) == b"bel"
    # Neither end may leak the neighbouring field.
    assert label.read_range(5, 100) == b"-0"
    assert label.read_range(7, 1) == label.read_range(50, 1) == b""
    with pytest.raises(ValueError):
        label.read_range(-1, 3)
    with pytest.raises(ValueError):
        label.read_range(0, -3)
    assert ref.field("meta").json() == {"n": 0}
    with pytest.raises(KeyError):
        ref.field("nope")
    with pytest.raises(KeyError):
        ref.read(["label", "nope"])


def test_open_matches_an_in_memory_file(tmp_path):
    samples = speech_samples(2)
    _, ds = commit(tmp_path, samples)
    data = samples[1][1]["audio"]
    expected = io.BytesIO(data)
    rng = random.Random(1)
    with sample_ref(ds, 1).field("audio").open() as f:
        assert f.seekable() and f.readable()
        for _ in range(200):
            offset, whence = rng.choice(
                [(rng.randrange(AUDIO + 50), 0), (-rng.randrange(AUDIO), 2), (0, 1)]
            )
            assert f.seek(offset, whence) == expected.seek(offset, whence)
            n = rng.choice([0, 1, 100, 70_000])
            assert f.read(n) == expected.read(n)
        f.seek(10)
        assert f.read() == data[10:]
        assert f.read() == b""


def test_open_fetches_only_what_a_parser_needs(tmp_path):
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("big", random.Random(0).randbytes(2_000_000))
        z.writestr("small", b"found me")
    _, ds = commit(tmp_path, [("k", {"zip": archive.getvalue()})])
    field = sample_ref(ds, 0).field("zip")

    with read_budget("400KB") as budget:
        with field.open() as f, zipfile.ZipFile(f) as z:
            assert z.read("small") == b"found me"
    assert budget.stats.remote_requests < 10

    with read_budget("unlimited") as budget, field.open() as f:
        assert f.read() == archive.getvalue()
    assert budget.stats.remote_requests == 1
