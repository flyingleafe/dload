"""Explicit epochs, lanes, plans, cursors, source orders, views and the
fingerprint stability of all of it. Torch-free; see test_torch.py for the
DataLoader and distributed adapters."""

from __future__ import annotations

import json
import math
import multiprocessing
import pickle
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pytest

from dload.errors import DloadError, InfeasiblePipelineError
from dload.execution import Execution
from dload.io_policy import offline, read_budget
from dload.manifest import Manifest, ShardInfo
from dload.nodes import SourceNode
from dload.pipeline import (
    Pipeline,
    choice,
    concat,
    from_iterable,
    mix,
    random_stream,
    zip_streams,
)
from dload.repo import Dataset
from helpers import (
    build_repo,
    local_remote,
    shard_index_of,
    shard_tagged_samples,
)


def key(sample):
    return sample[0]


def double(x):
    return [x, x]


def is_even(x):
    return int(x[-1]) % 2 == 0


def dataset(tmp_path, num_shards=9, per_shard=4, *, budget=None):
    repo = build_repo(tmp_path, budget=budget)
    samples = shard_tagged_samples(num_shards, per_shard, size=64, seed=1)
    repo.commit("ds", samples, target_shard_size=64 * per_shard)
    return repo.dataset("ds"), [k for k, _ in samples]


def uneven_dataset(tmp_path, name="uneven"):
    """Shards of 8, 5, 4, 4 and 2 samples."""
    repo = build_repo(tmp_path)
    samples = [(f"u{i:03d}", {"d": bytes([i]) * (8 + i)}) for i in range(23)]
    repo.commit(name, samples, target_shard_size=90)
    ds = repo.dataset(name)
    assert len({s.num_samples for s in ds.shards}) > 1
    return ds, [k for k, _ in samples]


def keys(ds, **kwargs):
    return Pipeline(SourceNode(ds, **kwargs)).map(key)


def lanes_of(pipe, world_size=1, num_workers=1, **kwargs):
    return [
        list(
            pipe.run(
                Execution(
                    rank=r,
                    world_size=world_size,
                    worker=w,
                    num_workers=num_workers,
                    **kwargs,
                )
            )
        )
        for r in range(world_size)
        for w in range(num_workers)
    ]


def flat(streams):
    return [x for stream in streams for x in stream]


# -- explicit epochs -----------------------------------------------------------


def test_iter_epoch_is_independent_of_the_implicit_counter(tmp_path):
    ds, _ = dataset(tmp_path)

    def build():
        return ds.samples().shuffle(8, seed=3).map(key)

    implicit = build()
    epochs = [list(implicit) for _ in range(3)]
    assert epochs[0] != epochs[1]

    pipe = build()
    assert list(pipe.iter_epoch(2)) == epochs[2]
    assert list(pipe.iter_epoch(2)) == epochs[2]
    list(pipe.run(Execution(epoch=7)))
    pipe.plan(Execution(epoch=7))
    assert list(pipe) == epochs[0]  # the counter was neither read nor moved
    assert list(pipe.iter_epoch(0)) == epochs[0]
    assert list(pipe) == epochs[1]


def test_unseeded_pipeline_replays_an_epoch(tmp_path):
    ds, _ = dataset(tmp_path)
    pipe = mix([ds.samples().shuffle(8), ds.samples()], until="all").map(key)
    assert list(pipe.iter_epoch(1)) == list(pipe.iter_epoch(1))
    assert list(pipe.iter_epoch(1)) != list(pipe.iter_epoch(2))


# -- lanes ----------------------------------------------------------------------


@pytest.mark.parametrize("world_size,num_workers", [(1, 3), (3, 1), (2, 2), (4, 3)])
@pytest.mark.parametrize("order", ["sequential", "shuffled", "global"])
def test_ranks_and_workers_partition_every_epoch(
    tmp_path, world_size, num_workers, order
):
    ds, expected = uneven_dataset(tmp_path)
    pipe = keys(ds, order=order, seed=None if order == "sequential" else 5)
    for epoch in range(3):
        streams = lanes_of(pipe, world_size, num_workers, epoch=epoch)
        assert sorted(flat(streams)) == expected


def test_repeated_shuffled_source_stays_partitioned_in_every_cycle(tmp_path):
    # Lanes consume different amounts of order randomness per cycle; sharing
    # one rng across cycles made them disagree on the next shard order.
    ds, expected = uneven_dataset(tmp_path)
    pipe = ds.samples().shuffle(4, seed=1).repeat(3).map(key)
    for epoch in range(10):
        counts = Counter(flat(lanes_of(pipe, 1, 3, epoch=epoch)))
        assert counts == dict.fromkeys(expected, 3)


def test_ranks_reject_unseeded_source_orders_only(tmp_path):
    ds, expected = dataset(tmp_path)
    second_rank = Execution(rank=1, world_size=2)
    for pipe in (ds.samples().shuffle(4), keys(ds, order="global")):
        assert not pipe.plan(second_rank).ok
        with pytest.raises(InfeasiblePipelineError, match="seed"):
            pipe.run(second_rank)
        list(pipe.run(Execution(num_workers=2)))  # one process built it: fine
    unseeded_buffer = keys(ds, order="shuffled", seed=1).shuffle(4)
    assert sorted(flat(lanes_of(unseeded_buffer, 2))) == expected


@pytest.mark.parametrize("steps", [None, 23])
def test_logical_lanes_make_order_independent_of_worker_count(tmp_path, steps):
    ds, expected = dataset(tmp_path, num_shards=8, per_shard=5)
    pipe = ds.samples().shuffle(4, seed=2).map(key)

    def loader(num_workers):
        """Take turns between workers, like a DataLoader does."""
        runs = [
            pipe.run(Execution(num_workers=num_workers, worker=w, lanes=4, steps=steps))
            for w in range(num_workers)
        ]
        out = []
        while runs:
            alive = []
            for run in runs:
                for item in run:
                    out.append(item)
                    alive.append(run)
                    break
            runs = alive
        return out

    one, two, four = loader(1), loader(2), loader(4)
    assert one == two == four
    assert len(one) == (steps or len(expected))
    assert len(set(one)) == len(one)


def test_steps_gives_every_rank_the_same_length(tmp_path):
    ds, _ = uneven_dataset(tmp_path)
    pipe = ds.samples().shuffle(4, seed=2).map(key)
    natural = [len(s) for s in lanes_of(pipe, 3)]
    assert len(set(natural)) > 1

    for steps in (0, 1, 5, 40):
        streams = lanes_of(pipe, 2, 2, steps=steps)
        assert [len(a) + len(b) for a, b in (streams[:2], streams[2:])] == [
            steps,
            steps,
        ]
    # A short lane starts over: whole passes, in the same order.
    lane = list(pipe.run(Execution(rank=0, world_size=3)))
    long = list(pipe.run(Execution(rank=0, world_size=3, steps=2 * len(lane) + 1)))
    assert long == lane + lane + lane[:1]


def test_steps_fail_on_every_rank_when_one_has_no_data(tmp_path):
    ds, _ = dataset(tmp_path, num_shards=2)
    pipe = ds.samples().map(key)
    for rank in range(3):
        with pytest.raises(InfeasiblePipelineError, match="no data"):
            pipe.run(Execution(rank=rank, world_size=3, steps=4))
    # Not knowable in advance: fails when reached instead of spinning.
    never = ds.samples().filter(lambda s: False)
    with pytest.raises(DloadError, match="no items"):
        next(never.run(Execution(steps=1)))


@pytest.mark.parametrize(
    "bad",
    [
        {"rank": 1},
        {"rank": -1},
        {"worker": 2, "num_workers": 2},
        {"num_workers": 2, "lanes": 3},
        {"lanes": 0},
        {"steps": -1},
    ],
)
def test_execution_rejects_impossible_topologies(bad):
    with pytest.raises(ValueError):
        Execution(**bad)


# -- empty streams ---------------------------------------------------------------


def test_small_pool_splits_then_reuses_only_if_needed(tmp_path):
    ds, expected = dataset(tmp_path, num_shards=1, per_shard=7)
    source = ds.samples(fill_empty_lanes=True).shuffle(4, seed=2).map(key)
    for n in (1, 4, 7, 10):
        lanes = lanes_of(source, num_workers=n)
        assert all(lanes)
        assert set(flat(lanes)) == set(expected)
        assert len(flat(lanes)) == max(n, len(expected))
        for w, items in enumerate(lanes):
            plan = source.plan(Execution(num_workers=n, worker=w))
            assert plan.cardinality.min == plan.cardinality.max == len(items)
            assert any("repeats samples" in r for r in plan.risks) == (n > 7)
    view = ds[[1, 4]].stream(fill_empty_lanes=True).repeat().take(3).map(key)
    assert lanes_of(view, world_size=2, num_workers=2) == [
        [expected[i]] * 3 for i in (1, 1, 4, 4)
    ]
    assert not list(ds[:0].samples(fill_empty_lanes=True).repeat())
    assert len(flat(lanes_of(ds.samples(), num_workers=10))) == 7


@pytest.mark.parametrize("shuffled", [False, True])
@pytest.mark.parametrize(("size", "workers"), [(3, 5), (3, 8), (4, 6)])
def test_small_pool_rotates_extra_draws(tmp_path, shuffled, size, workers):
    ds, expected = dataset(tmp_path, num_shards=2, per_shard=size)
    pool = ds[::2].samples(fill_empty_lanes=True)
    if shuffled:
        pool = pool.shuffle(4, seed=123)
    source = pool.map(key)
    draws = lanes_of(source.repeat(size), num_workers=workers)
    assert draws == lanes_of(source.repeat(size), num_workers=workers)
    counts = Counter()
    for cycle in zip(*draws, strict=True):
        counts.update(cycle)
        assert max(counts.values()) - min(counts.values()) <= 1
    target = Counter({k: workers for k in expected[::2]})
    assert counts == target
    epochs = [flat(lanes_of(source, num_workers=workers, epoch=i)) for i in range(size)]
    assert Counter(flat(epochs)) == target


@pytest.mark.parametrize("workers", [1, 3, 5, 12])
@pytest.mark.parametrize("buffer", [1, 4, 512])
def test_sample_stripes_replay_standalone_epochs(tmp_path, workers, buffer):
    ds, _ = dataset(tmp_path, num_shards=3, per_shard=3)
    serial = ds.samples().shuffle(buffer, seed=123)
    expected = [k for e in range(7, 12) for k, _ in serial.iter_epoch(e)]
    source = ds.samples(partition="sample").shuffle(buffer, seed=123)
    pipe = source.repeat(5).map(key)
    lanes = lanes_of(pipe, num_workers=workers, epoch=7)
    assert lanes == [expected[i::workers] for i in range(workers)]
    for w, lane in enumerate(lanes):
        plan = pipe.plan(Execution(worker=w, num_workers=workers, epoch=7))
        assert plan.cardinality.min == plan.cardinality.max == len(lane)
    assert lanes_of(source.repeat().take(3).map(key), num_workers=workers, epoch=7) == [
        lane[:3] for lane in lanes
    ]


def test_stripe_filter_skips_payloads_but_keeps_global_positions(tmp_path):
    ds, expected = dataset(tmp_path, num_shards=8, per_shard=1)
    cold = build_repo(tmp_path, remote=local_remote(ds.repo), cache_name="cold")
    view = cold.dataset("ds")[[7, 0, 6, 1, 4, 3, 2]]
    source = view.samples(
        partition="sample", filter_refs=lambda r: r.position >= 2, start_epoch=0
    )
    pipe = source.shuffle(3, seed=47).repeat(4).map(key)
    serial = ds[[7, 0, 6, 1, 4, 3, 2]].samples().shuffle(3, seed=47)
    draws = [k for e in range(4) for k, _ in serial.iter_epoch(e)]
    restored = pickle.loads(pickle.dumps(pipe))
    assert lanes_of(restored, num_workers=3, epoch=10) == [
        [k for k in draws[w::3] if k not in expected[:2]] for w in range(3)
    ]
    assert [cold.cache.contains(s.digest) for s in ds.shards] == [
        i in (2, 3, 4, 6, 7) for i in range(8)
    ]
    other = source.shuffle(2, seed=47).repeat(4).map(key)
    assert pipe.fingerprint() != other.fingerprint()


def test_sequential_stripes_do_not_spin_on_empty_lanes(tmp_path):
    ds, keys = dataset(tmp_path, num_shards=1, per_shard=4)
    source = ds.samples(partition="sample", filter_refs=lambda r: r.position == 1)
    assert lanes_of(source.repeat().take(3).map(key), num_workers=2) == [
        [],
        [keys[1]] * 3,
    ]
    assert not list(ds[:0].samples(partition="sample").shuffle(seed=7).repeat())


def test_endless_repeat_of_nothing_ends(tmp_path):
    ds, _ = dataset(tmp_path, num_shards=2)
    assert list(from_iterable([]).repeat()) == []
    assert list(ds.samples().filter(lambda s: False).repeat()) == []
    assert list(from_iterable([]).repeat(3)) == []
    # A lane without shards must end, too, rather than hang its worker.
    assert [len(s) for s in lanes_of(ds.samples().repeat().take(3), 1, 4)] == [
        3,
        3,
        0,
        0,
    ]
    assert list(from_iterable([1, 2]).repeat().take(5)) == [1, 2, 1, 2, 1]


# -- where a shuffle reaches ------------------------------------------------------


def test_shuffle_keeps_order_sensitive_operators_intact(tmp_path):
    ds, expected = dataset(tmp_path)
    source = ds.samples().map(key)

    windows = [tuple(expected[i : i + 3]) for i in range(0, len(expected), 3)]
    assert sorted(source.window(3).map(tuple).shuffle(50, seed=1)) == windows
    assert sorted(source.batch(3).map(tuple).shuffle(50, seed=1)) == windows
    assert sorted(source.take(5).shuffle(50, seed=1)) == expected[:5]
    numbered = zip_streams(source, from_iterable(range(1000)))
    assert sorted(numbered.shuffle(50, seed=1)) == list(zip(expected, range(1000)))
    assert sorted(source.through(iter_through).shuffle(50, seed=1)) == expected[::2]


def iter_through(it):
    for i, x in enumerate(it):
        if i % 2 == 0:
            yield x


def test_shuffle_still_reaches_sources_through_independent_operators(tmp_path):
    ds, expected = dataset(tmp_path)
    source = ds.samples()
    pipes = [
        source.shuffle(1, seed=1).map(key),
        source.map(key).shuffle(1, seed=1),
        source.map(key).filter(bool).flat_map(double).shuffle(1, seed=1),
        concat([source, source]).shuffle(1, seed=1).map(key),
        source.repeat(2).shuffle(1, seed=1).map(key),
    ]
    for pipe in pipes:  # buffer_size=1 leaves only the source order
        got = list(pipe.iter_epoch(0))
        assert got != sorted(got)
        assert set(got) == set(expected)


def test_explicit_source_order_ignores_everything_downstream(tmp_path):
    ds, expected = dataset(tmp_path)
    for order in ("shuffled", "global"):
        base = list(keys(ds, order=order, seed=4).iter_epoch(1))
        assert sorted(base) == expected and base != expected
        same = [
            keys(ds, order=order, seed=4).map(str).map(str),
            keys(ds, order=order, seed=4).batch(1).flat_map(list),
            keys(ds, order=order, seed=4).shuffle(1, seed=99),
        ]
        for pipe in same:
            assert list(pipe.iter_epoch(1)) == base
        assert list(keys(ds, order=order, seed=5).iter_epoch(1)) != base

    windows = list(keys(ds, order="shuffled", seed=4).window(4).shuffle(8, seed=1))
    for window in windows:  # windows follow the source order: shard by shard
        assert len({shard_index_of(k) for k in window}) == 1


def test_source_node_validates_order_and_seed(tmp_path):
    ds, _ = dataset(tmp_path, num_shards=1)
    with pytest.raises(ValueError, match="order"):
        SourceNode(ds, order="random")
    with pytest.raises(ValueError, match="seed"):
        SourceNode(ds, seed=1)


# -- one pipeline used twice --------------------------------------------------------


def test_reused_pipeline_is_the_same_stream_each_time(tmp_path):
    ds, expected = uneven_dataset(tmp_path)
    p = ds.samples().shuffle(4, seed=1).map(key)
    for lane in range(2):
        ex = Execution(worker=lane, num_workers=2)
        pairs = list(zip_streams(p, p).run(ex))
        assert pairs and all(a == b for a, b in pairs)
    both = concat([p, p])
    assert Counter(flat(lanes_of(both, 1, 2))) == dict.fromkeys(expected, 2)

    source = ds.samples()  # two shuffles of one source keep their own seeds
    pairs = zip_streams(source.shuffle(1, seed=1), source.shuffle(1, seed=2))
    one, two = zip(*((a[0], b[0]) for a, b in pairs))
    assert sorted(one) == sorted(two) == expected
    assert one != two


def test_fingerprint_tells_reuse_from_equal_copies():
    r = random_stream(seed=1)
    shared = zip_streams(r, r).take(3)
    copies = zip_streams(random_stream(seed=1), random_stream(seed=1)).take(3)
    assert list(shared) != list(copies)
    assert shared.fingerprint() != copies.fingerprint()


# -- fingerprints ---------------------------------------------------------------------


def fixed_dataset():
    shards = (ShardInfo("0" * 64, 10, 2), ShardInfo("1" * 64, 20, 3))
    return Dataset(None, Manifest("fixed", "2026-01-01T00:00:00Z", shards))  # type: ignore[arg-type]


def test_released_fingerprints_are_unchanged():
    # Digests computed with dload 0.3.2. Derived datasets are found by them.
    src = fixed_dataset().samples
    golden = {
        "aa3a0fdbad8d91910dd85b7133c7d1cc4013055958aab08fa3b6103329c1792d": src(),
        "e5125473e74b8661c83fcca61e1e1dad6bea3e374d23398c4e1b382691a61833": src()
        .shuffle(8, seed=1)
        .map(key),
        "90ffbeb5a31cc4ae5b4063b0ca8113dafb9f103edc4a2263d90eb25029e16876": src()
        .shuffle(full=True, seed=1)
        .repeat(2),
        "38c224468df26b6039eb210cbcc07874cc0ad502f3ae3c0f062ec87a0833563e": concat(
            [src().map(key).filter(is_even), src().map(key)]
        )
        .flat_map(double)
        .shuffle(8, seed=2),
        "abca8413545de5611ca63704d531c241551caa0c4637e30511a4bc044f203bd3": mix(
            [src().shuffle(8, seed=1).batch(2), src()], [2, 1], seed=3
        ).take(4),
        "65814d8e012399c8bb3ea4cdb5822e897cfc4ab1eb19b850c7aff82e5b2e2cc5": src()
        .map(key)
        .maybe(str.upper, 0.5, seed=4),
    }
    for digest, pipe in golden.items():
        assert pipe.fingerprint(tag="t") == digest


@pytest.mark.parametrize("module", [b"dload.nodes", b"dload.pipeline"])
def test_pickled_pipelines_from_old_releases_still_run(tmp_path, monkeypatch, module):
    # Written by 0.3.2, relative to the working directory. Before that, the
    # node classes lived in dload.pipeline.
    old = (Path(__file__).parent / "data" / "pipeline-0.3.2.pickle").read_bytes()
    assert b"dload.nodes" in old
    monkeypatch.chdir(tmp_path)
    samples = [(f"{i:03d}", {"d": bytes([i]) * 40}) for i in range(12)]
    build_repo(Path()).commit("old", samples, target_shard_size=80)

    pipe = pickle.loads(old.replace(b"dload.nodes", module))
    order = "011 010 008 002 000 005 001 002 003 007 009 003 "
    order += "004 000 001 006 004 005 006 007 008 009 010 011"
    assert list(pipe) == order.split()
    assert pipe.plan().rank_cardinality == (24, 24)
    pipe.fingerprint()


def test_fingerprint_covers_everything_new_that_changes_the_stream(tmp_path):
    ds, _ = dataset(tmp_path)
    src = ds.samples
    pipes = [
        src(),
        keys(ds),
        src().take(5).shuffle(4, seed=1),
        src().shuffle(4, seed=1).take(5),
        *(
            Pipeline(SourceNode(ds, order=o, seed=s))
            for o in ("shuffled", "global")
            for s in (1, 2)
        ),
        ds[:5].samples(),
        ds[1:6].samples(),
        ds.project("data").samples(),
    ]
    assert len({p.fingerprint() for p in pipes}) == len(pipes)
    # Unchanged behaviour, unchanged form; prefetch is not part of the stream.
    assert src(prefetch=5).fingerprint() == src().fingerprint()
    with pytest.raises(ValueError, match="seed"):
        Pipeline(SourceNode(ds, order="shuffled")).fingerprint()


@dataclass(frozen=True, slots=True)
class Scaled:
    layout: str
    factor: int = 1

    def decode(self, sample):
        return len(sample[1]["data"]) * self.factor


class Stateless:
    layout = "plain"
    version = 1

    def decode(self, sample):
        return sample


def versioned(x):
    return x


def test_fingerprint_of_codecs_and_versioned_functions(tmp_path, monkeypatch):
    from functools import partial

    from dload.codecs import decode

    ds, _ = dataset(tmp_path, num_shards=1)

    def fp(codec):
        return ds.samples().map(partial(decode, codec)).fingerprint()

    assert fp(Stateless()) == fp(Stateless())
    assert fp(Scaled("x", 1)) == fp(Scaled("x", 1))
    # Same layout, different output: must not share a derived dataset.
    assert len({fp(Scaled("x", 1)), fp(Scaled("x", 2)), fp(Scaled("y", 1))}) == 3
    before = fp(Stateless())
    monkeypatch.setattr(Stateless, "version", 2)
    assert fp(Stateless()) != before

    pipe = ds.samples().map(versioned)
    before = pipe.fingerprint()
    monkeypatch.setattr(versioned, "__dload_version__", 2, raising=False)
    assert pipe.fingerprint() != before


# -- views -----------------------------------------------------------------------------


def test_views_stream_in_selection_order_and_project(tmp_path):
    ds, expected = dataset(tmp_path)
    picks = [30, 2, 3, 17, 2, 31, 0]
    view = ds[picks]
    wanted = [expected[i] for i in picks]
    assert list(view.samples().map(key)) == wanted
    # Lanes split a view by runs within a shard.
    assert sorted(flat(lanes_of(view.samples().map(key), 2, 2))) == sorted(wanted)
    assert [set(f) for _, f in ds.project("data")[:3].samples()] == [{"data"}] * 3
    assert list(ds[:0].samples()) == []


@pytest.mark.parametrize("num_workers", [1, 3])
@pytest.mark.parametrize("order", ["shuffled", "global"])
def test_shuffled_views_are_permutations_and_open_shards_once(
    tmp_path, order, num_workers
):
    ds, expected = dataset(tmp_path)
    picks = [i for i in range(0, 36, 3)] * 2 + [1]  # revisits shards, repeats items
    view = ds[picks]
    wanted = sorted(expected[i] for i in picks)
    pipe = keys(view, order=order, seed=3)
    for epoch in range(3):
        got = flat(lanes_of(pipe, 1, num_workers, epoch=epoch))
        assert sorted(got) == wanted and got != wanted
    plan = pipe.plan()
    assert plan.sources[0].shards == len({shard_index_of(k) for k in wanted})
    if order == "shuffled" and num_workers == 1:
        visited = [shard_index_of(k) for k in pipe.iter_epoch(0)]
        runs = 1 + sum(a != b for a, b in zip(visited, visited[1:]))
        assert runs == len(set(visited))


def test_full_shuffle_of_a_view_needs_only_the_selected_shards(tmp_path):
    ds, expected = dataset(tmp_path)
    budget = 3 * max(s.size for s in ds.shards)
    small = build_repo(
        tmp_path, budget=budget, remote=local_remote(ds.repo), cache_name="small"
    )
    ds = small.dataset("ds")
    assert not ds.samples().shuffle(full=True, seed=1).check().ok
    got = [k for k, _ in ds[4:12].samples().shuffle(full=True, seed=1)]
    assert sorted(got) == expected[4:12]
    small.cache.clear()
    assert small.cache.used_bytes() == 0  # no pin survived


def test_jumping_view_streams_within_its_planned_footprint(tmp_path):
    ds, expected = dataset(tmp_path, num_shards=12)
    picks = [(i * 7) % 48 for i in range(48)]
    plan = ds[picks].samples(prefetch=2).plan()
    assert any("jumps between shards" in risk for risk in plan.risks)
    tight = build_repo(
        tmp_path,
        budget=plan.resident_bytes,
        remote=local_remote(ds.repo),
        cache_name="tight",
    )
    pipe = tight.dataset("ds")[picks].samples(prefetch=2).map(key)
    assert list(pipe) == [expected[i] for i in picks]


# -- plans ------------------------------------------------------------------------------


def test_plan_reports_disk_transfer_and_counts(tmp_path):
    ds, _ = dataset(tmp_path)
    cold = build_repo(tmp_path, remote=local_remote(ds.repo), cache_name="cold")
    ds = cold.dataset("ds")
    sizes = [s.size for s in ds.shards]
    pipe = ds.samples(prefetch=2).batch(8)
    remote = local_remote(cold)
    before = dict(remote.op_counts)

    plan = pipe.plan(Execution(num_workers=3, worker=1))
    assert dict(remote.op_counts) == before
    assert plan.ok and "requires" in plan.message
    assert (plan.cached_bytes, plan.transfer_bytes) == (0, sum(sizes))
    assert plan.resident_bytes == 6 * max(sizes)
    assert plan.cardinality == (2, 2)  # 12 samples in batches of 8, per worker
    assert plan.rank_cardinality == (6, 6)

    cold.open_shard(ds.shards[0]).release()
    half = pipe.plan(Execution(rank=0, world_size=2))
    assert half.cached_bytes == sizes[0]
    assert half.transfer_bytes == sum(sizes[0::2]) - sizes[0]
    # A shard used by two sources is transferred once.
    twice = concat([ds.samples(), ds.samples()]).plan()
    assert twice.cached_bytes + twice.transfer_bytes == sum(sizes)


def test_plan_counts_match_what_every_lane_yields(tmp_path):
    ds, _ = uneven_dataset(tmp_path)
    src = ds.samples().map(key)
    shuffled = ds.samples().shuffle(4, seed=1).map(key)
    exact = [
        src,
        shuffled,
        ds.samples().shuffle(full=True, seed=1),
        shuffled.batch(3),
        shuffled.batch(3, drop_last=True),
        src.window(3, 2),
        src.window(3, 2, drop_last=True),
        src.window(2, 5),
        src.window(2, 5, drop_last=True),
        src.scan(max, "").take(4),
        concat([src, shuffled]),
        zip_streams(src, from_iterable(range(3))),
        from_iterable(range(10), shard=True),
        src.repeat(2),
        src.maybe(str.upper, 0.5, seed=1),
        mix([src, shuffled], seed=1, until="all"),
        src.repeat().take(50),
    ]
    bounded = [
        shuffled.repeat(3),
        src.filter(is_even),
        src.flat_map(double),
        mix([src, shuffled], seed=1),
        choice([src, shuffled], seed=1),
        src.through(iter_through),
    ]
    for pipe in exact + bounded:
        for worker in range(3):
            for epoch in range(2):
                ex = Execution(epoch=epoch, worker=worker, num_workers=3)
                lo, hi = pipe.plan(ex).cardinality
                assert lo <= len(list(pipe.run(ex))) <= hi
                assert lo == hi or pipe not in exact
    assert random_stream(1).plan().cardinality == (math.inf, math.inf)
    assert src.repeat().plan().cardinality.min == math.inf


def test_plan_names_risks(tmp_path):
    ds, _ = uneven_dataset(tmp_path)
    src = ds.samples().map(key)

    def risks(pipe, **kwargs):
        return "\n".join(pipe.plan(Execution(**kwargs)).risks)

    assert risks(src) == ""
    assert "3 lanes read nothing" in risks(src, num_workers=8)
    assert "different numbers of items" in risks(src, world_size=2)
    assert "different numbers of items" not in risks(src, world_size=2, steps=5)
    assert "repeat items" in risks(src, steps=100)
    assert "unread" in risks(src, steps=1)
    assert "only mixes its own buffer" in risks(src.batch(2).shuffle(4, seed=1))
    assert "repeat the data" in risks(from_iterable([1]), num_workers=2)
    assert "repeat the data" not in risks(from_iterable([1], shard=True), num_workers=2)

    size = max(s.size for s in ds.shards)
    small = build_repo(
        tmp_path, budget=3 * size, remote=local_remote(ds.repo), cache_name="s"
    )
    ds = small.dataset("uneven")
    assert "every epoch downloads again" in risks(ds.samples())
    with offline():
        assert "offline" in risks(ds.samples())


def test_all_workers_must_fit_the_shared_budget(tmp_path):
    ds, _ = dataset(tmp_path)
    size = max(s.size for s in ds.shards)
    small = build_repo(
        tmp_path, budget=5 * size, remote=local_remote(ds.repo), cache_name="s"
    )
    pipe = small.dataset("ds").samples(prefetch=2).map(key)
    assert pipe.plan(Execution(num_workers=2)).ok
    assert not pipe.plan(Execution(num_workers=3)).ok
    with pytest.raises(InfeasiblePipelineError, match="number of workers"):
        pipe.run(Execution(num_workers=3))
    # Lanes hold windows of their own, whichever worker runs them.
    assert not pipe.plan(Execution(lanes=3)).ok


def test_materialized_directories_shrink_the_budget(tmp_path):
    ds, _ = dataset(tmp_path)
    size = max(s.size for s in ds.shards)
    small = build_repo(
        tmp_path, budget=4 * size, remote=local_remote(ds.repo), cache_name="s"
    )
    pipe = small.dataset("ds").samples(prefetch=3)
    assert pipe.check().ok
    marker = small.cache.root / "trees" / "t" / "size"
    marker.parent.mkdir(parents=True)
    marker.write_text(str(2 * size))
    assert not pipe.check().ok


# -- I/O policy ---------------------------------------------------------------------------


@pytest.mark.parametrize("order", ["sequential", "global"])
def test_background_downloads_obey_the_callers_policy(tmp_path, order):
    ds, expected = dataset(tmp_path)
    cold = build_repo(tmp_path, remote=local_remote(ds.repo), cache_name="cold")
    pipe = keys(
        cold.dataset("ds"), order=order, seed=None if order == "sequential" else 1
    )
    with offline(), pytest.raises(DloadError):
        list(pipe)
    assert cold.cache.used_bytes() == 0
    with read_budget("unlimited") as budget:
        assert sorted(pipe) == expected
    assert budget.stats.remote_bytes == sum(s.size for s in ds.shards)


def test_global_order_downloads_stay_bounded_and_unpinned(tmp_path):
    ds, expected = dataset(tmp_path, num_shards=30, per_shard=2)
    cold = build_repo(tmp_path, remote=local_remote(ds.repo), cache_name="cold")
    it = keys(cold.dataset("ds"), order="global", seed=1).iter_epoch(0)
    got = [next(it)]
    it.close()
    assert not cold.cache._pins or max(cold.cache._pins.values()) <= 1
    got = list(keys(cold.dataset("ds"), order="global", seed=1).iter_epoch(0))
    assert sorted(got) == expected
    assert cold.cache._pins == {}


# -- cursors ---------------------------------------------------------------------------------


def cursor_pipe(ds):
    return mix(
        [ds.samples().shuffle(4, seed=1).repeat(2), ds.samples()],
        [2, 1],
        seed=3,
        until="all",
    ).map(key)


@pytest.mark.parametrize("position", [0, 1, 7])
@pytest.mark.parametrize("topology", [{}, {"world_size": 2, "lanes": 2, "steps": 40}])
def test_cursor_resumes_exactly_in_a_rebuilt_pipeline(tmp_path, position, topology):
    ds, _ = uneven_dataset(tmp_path)
    saved = Execution(epoch=4, **topology)
    run = cursor_pipe(ds).run(saved)
    for _ in range(position):
        next(run)
    state = json.loads(json.dumps(run.state_dict()))
    rest = list(run)

    resumed = cursor_pipe(ds).run(Execution(epoch=0, **topology))
    if position:
        next(resumed)  # an already moving cursor moves to the saved place
    resumed.load_state_dict(state)
    assert resumed.execution == saved
    assert resumed.state_dict() == state  # before the replay happens, too
    assert list(resumed) == rest
    resumed.load_state_dict(state)
    assert list(resumed) == rest


def test_cursor_refuses_a_different_stream(tmp_path):
    ds, _ = dataset(tmp_path)
    state = ds.samples().shuffle(4, seed=1).run().state_dict()
    others = [
        ds.samples().shuffle(4, seed=2),
        ds.samples().shuffle(5, seed=1),
        ds.samples(),
        ds[:4].samples().shuffle(4, seed=1),
    ]
    for pipe in others:
        with pytest.raises(ValueError, match="different pipeline"):
            pipe.run().load_state_dict(state)
    with pytest.raises(ValueError, match="cannot resume"):
        ds.samples().shuffle(4, seed=1).run(Execution(num_workers=2)).load_state_dict(
            state
        )

    unseeded = ds.samples().shuffle(4)
    run = unseeded.run()
    next(run)
    state = run.state_dict()
    rest = list(run)
    again = unseeded.run()
    again.load_state_dict(state)
    assert list(again) == rest
    with pytest.raises(ValueError, match="unseeded"):
        ds.samples().shuffle(4).run().load_state_dict(state)


@pytest.mark.parametrize("position", [-1, 1.5, None])
def test_cursor_rejects_an_invalid_position(position):
    run = from_iterable([1, 2]).run()
    with pytest.raises(ValueError, match="position"):
        run.load_state_dict({**run.state_dict(), "position": position})
    assert list(run) == [1, 2]


def test_cursor_detects_a_shrunken_replay():
    items = [1, 2, 3]
    pipe = from_iterable(lambda: list(items))
    run = pipe.run()
    assert [next(run), next(run)] == [1, 2]
    state = run.state_dict()
    del items[1:]
    run.load_state_dict(state)
    with pytest.raises(DloadError, match="not deterministic"):
        next(run)


# -- across processes -------------------------------------------------------------------------


def _stream_worker(pipe, executions, results):
    for ex in executions:
        run = pipe.run(ex)
        head = [next(run) for _ in range(min(2, ex.steps or 2))]
        state = run.state_dict()
        tail = list(run)
        run.load_state_dict(state)
        assert list(run) == tail
        results.put((ex.rank, ex.worker, head + tail))


def test_spawned_workers_reproduce_a_fixed_topology(tmp_path):
    ds, expected = dataset(tmp_path, num_shards=8)
    pipe = ds.samples().shuffle(4, seed=1).map(key)
    topology = [
        Execution(epoch=2, rank=r, world_size=2, worker=w, num_workers=2)
        for r in range(2)
        for w in range(2)
    ]
    ctx = multiprocessing.get_context("spawn")
    results = ctx.Queue()
    workers = [
        ctx.Process(target=_stream_worker, args=(pipe, [ex], results))
        for ex in topology
    ]
    for p in workers:
        p.start()
    got = dict(
        ((r, w), items) for r, w, items in (results.get(timeout=60) for _ in workers)
    )
    for p in workers:
        p.join(60)
        assert p.exitcode == 0
    assert got == {(ex.rank, ex.worker): list(pipe.run(ex)) for ex in topology}
    assert sorted(flat(got.values())) == expected


def test_cursor_state_survives_a_new_interpreter(tmp_path):
    ds, _ = dataset(tmp_path)
    program = (
        "import json, sys; from pathlib import Path\n"
        "from helpers import build_repo\n"
        "from test_execution import cursor_pipe\n"
        "run = cursor_pipe(build_repo(Path(sys.argv[1])).dataset('ds')).run()\n"
        "run.load_state_dict(json.loads(sys.argv[2])); print(json.dumps(list(run)))\n"
    )
    run = cursor_pipe(ds).run()
    for _ in range(9):
        next(run)
    state = json.dumps(run.state_dict())
    out = subprocess.run(
        [sys.executable, "-c", program, str(tmp_path), state],
        cwd=Path(__file__).parent,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert out.returncode == 0, out.stderr
    assert json.loads(out.stdout) == list(run)
