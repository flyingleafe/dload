"""FrameCodec: the tdframe-v1 wire layout, metadata rows and bounded previews."""

from __future__ import annotations

import json
import sys
from fractions import Fraction
from typing import Any

import pytest

from dload.integrations.tdseries import FrameCodec
from dload.repo import Repository

np = pytest.importorskip("numpy")
td = pytest.importorskip("tdseries")

CODEC = FrameCodec()
SEC = 1_000_000_000


class StoredField:
    """In-memory stand-in for ``dload.access.FieldRef`` that logs its reads."""

    def __init__(self, name: str, data: bytes, log: list[tuple[str, int]]) -> None:
        self.name, self.data, self.log = name, data, log
        self.size = len(data)

    def read(self) -> bytes:
        self.log.append((self.name, self.size))
        return self.data

    def read_range(self, offset: int, length: int) -> bytes:
        assert 0 <= offset and 0 < length and offset + length <= self.size
        self.log.append((self.name, length))
        return self.data[offset : offset + length]


class StoredSample:
    """In-memory stand-in for ``dload.access.SampleRef``."""

    def __init__(self, key: str, fields: dict[str, bytes]) -> None:
        self.key, self.fields, self._data = key, tuple(fields), fields
        self.log: list[tuple[str, int]] = []

    def field(self, name: str) -> StoredField:
        return StoredField(name, self._data[name], self.log)

    def array_bytes(self) -> int:
        return sum(length for name, length in self.log if name != "_frame")


def stored(frame: Any, key: str = "rec") -> Any:
    return StoredSample(key, CODEC.encode(frame))


def npy(descr: str, shape: str, payload: bytes) -> bytes:
    """A version 1.0 ``.npy`` file, assembled from the format specification."""
    header = (
        f"{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape}, }}".encode()
    )
    header += b" " * (-(10 + len(header) + 1) % 64) + b"\n"
    return b"\x93NUMPY\x01\x00" + len(header).to_bytes(2, "little") + header + payload


def i64(*values: int) -> bytes:
    return b"".join(v.to_bytes(8, "little", signed=True) for v in values)


# One stored sample written out by hand: a labelled two-channel int16 grid that
# starts at 2 s, stamped events, spans, and nested metadata.
WIRE: dict[str, bytes] = {
    "audio": npy("<i2", "(2, 3)", bytes([1, 0, 2, 0, 3, 0, 4, 0, 5, 0, 6, 0])),
    "imu/acc#time.stamps": npy("<i8", "(2,)", i64(0, 500_000_000)),
    "imu/acc": npy("<i8", "(2,)", i64(7, -8)),
    "vad#time.starts": npy("<i8", "(1,)", i64(100)),
    "vad#time.ends": npy("<i8", "(1,)", i64(900)),
    "vad#time.ids": npy("<i8", "(1,)", i64(42)),
    "vad": npy("|b1", "(1,)", b"\x01"),
    "_frame": (
        b'{"format":"tdframe-v1","frame":{"kind":"frame","entries":{'
        b'"audio":{"kind":"series","dims":["mic","time"],"indexes":{'
        b'"mic":{"type":"label","labels":["front","rear"]},'
        b'"time":{"type":"grid","sr_num":3,"sr_den":1,"size":3,'
        b'"t_start_ticks":2000000000,"dur_ticks":1000000000,"phase":0.0}}},'
        b'"imu":{"kind":"frame","entries":{'
        b'"acc":{"kind":"series","dims":["time"],"indexes":{'
        b'"time":{"type":"stamps","t_start_ticks":2000000000,"dur_ticks":600000000}}}},'
        b'"t_start_ticks":2000000000,"t_end_ticks":2600000000},'
        b'"vad":{"kind":"series","dims":["time"],"indexes":{'
        b'"time":{"type":"spans","t_start_ticks":2000000000,"dur_ticks":1000}}},'
        b'"meta":{"kind":"frame","entries":{'
        b'"recording_id":{"kind":"value","value":"flight-1"},'
        b'"operating":{"kind":"frame","entries":{'
        b'"condition":{"kind":"value","value":"hover"}}}}}},'
        b'"t_start_ticks":1000000000,"t_end_ticks":4000000000}}'
    ),
}


def test_hand_written_sample_decodes_and_re_encodes_to_the_same_bytes():
    frame = CODEC.decode(("key", dict(WIRE)))

    audio = frame["audio"]
    assert audio.dims == ("mic", "time")
    assert audio.data.dtype == np.int16
    assert audio.data.tolist() == [[1, 2, 3], [4, 5, 6]]
    assert audio.tindex.rate == 3
    assert (audio.t_start_ticks, audio.t_end_ticks) == (2 * SEC, 3 * SEC)
    assert audio.sel["mic", "rear"].data.tolist() == [4, 5, 6]
    assert frame["imu"]["acc"].tindex.abs_stamps_ticks.tolist() == [
        2 * SEC,
        2 * SEC + SEC // 2,
    ]
    vad = frame["vad"].tindex
    assert (vad.starts.tolist(), vad.ends.tolist(), vad.ids.tolist()) == (
        [100],
        [900],
        [42],
    )
    assert (frame.t_start_ticks, frame.t_end_ticks) == (1 * SEC, 4 * SEC)
    assert frame["meta"]["operating"]["condition"] == "hover"

    # Bytes and field order define the shard digest of a republished dataset.
    assert list(CODEC.encode(frame).items()) == list(WIRE.items())


def rich_frame() -> Any:
    rng = np.random.default_rng(0)
    return td.Frame(
        {
            "audio": td.Series(
                rng.normal(size=(4, 441)).astype(np.float32),
                ("mic", "time"),
                {"time": td.GridIndex.create(44100, 441, t_start=1.25)},
            ),
            "rps": td.Series(
                rng.normal(size=(4, 9)),
                ("rotor", "time"),
                {
                    "time": td.GridIndex.create((44100, 256), 9, t_start=1.25),
                    "rotor": td.LabelIndex(("fl", "fr", "rl", "rr")),
                },
            ),
            "telemetry": td.Frame(
                {
                    "battery": td.events(
                        np.array([1.251, 1.252, 1.252]), np.array([9, 8, 7])
                    )
                }
            ),
            "vad": td.spans([1.25, 1.2505], [1.252, 1.259], np.array([True, False])),
            "mic_pos": td.wrap(np.arange(12.0).reshape(4, 3), dims=("mic", None)),
            "gain": 0.5,
            "meta": td.Frame(
                {"recording_id": "r1", "system": td.Frame({"n_rotors": 4})}
            ),
        }
    )


def assert_same(a: Any, b: Any) -> None:
    assert type(a) is type(b)
    if isinstance(a, td.Frame):
        assert list(a) == list(b)
        assert (a.t_start_ticks, a.t_end_ticks) == (b.t_start_ticks, b.t_end_ticks)
        for name in a:
            assert_same(a[name], b[name])
    elif isinstance(a, td.Series):
        assert a.equal(b)
        assert a.data.dtype == b.data.dtype
    else:
        assert a == b


def test_sparse_series_preserves_clocks_without_reading_sibling_payloads(tmp_path):
    frame = rich_frame().with_entry("large", td.wrap(np.zeros(200_000), dims=(None,)))
    repo = Repository.local(tmp_path)
    repo.commit("sensor", [("one", frame)], codec=CODEC)
    repo.cache.clear()
    ref = repo.dataset("sensor").ref(0)
    with repo.read_budget("32KB"):
        for name, original in [
            ("telemetry/battery", frame["telemetry"]["battery"]),
            ("vad", frame["vad"]),
            ("rps", frame["rps"]),
            ("mic_pos", frame["mic_pos"]),
        ]:
            assert_same(CODEC.read_series(ref, name), original)
        with pytest.raises(KeyError):
            CODEC.read_series(ref, "missing")
    assert not repo.cache.used_bytes()
    unkeyed = td.Frame({"value": 3})
    assert_same(CODEC.decode_fields(CODEC.encode(unkeyed)), unkeyed)


def test_round_trip_is_exact_including_a_mid_sample_cut():
    frame = rich_frame()
    assert_same(CODEC.decode(("k", CODEC.encode(frame))), frame)

    # Cuts that fall between samples leave a fractional grid phase.
    start = frame.t_start_ticks
    cut = frame.slice_ticks(start + 1_234_567, start + 7_654_321)
    assert cut["audio"].tindex.phase != 0
    assert_same(CODEC.decode(("k", CODEC.encode(cut))), cut)


@pytest.mark.parametrize(
    ("entries", "expected"),
    [
        ({}, {"recording_id": "key"}),
        ({"meta": {"split": "a"}}, {"split": "a", "recording_id": "key"}),
        ({"meta": {"recording_id": None}}, {"recording_id": "key"}),
        ({"meta": {"recording_id": "own"}}, {"recording_id": "own"}),
    ],
)
def test_sample_key_is_the_default_recording_id(entries, expected):
    frame = td.Frame({name: td.Frame(value) for name, value in entries.items()})
    meta = CODEC.decode(("key", CODEC.encode(frame)))["meta"]
    assert {name: meta[name] for name in meta} == expected


@pytest.mark.parametrize(
    ("entries", "error", "match"),
    [
        ({"a/b": 1}, ValueError, "reserved"),
        ({"_frame": 1}, ValueError, "reserved"),
        ({"x": td.events([0.0, 1.0])}, TypeError, "index-only"),
        ({"x": td.wrap(np.array([{}], dtype=object))}, TypeError, "object array"),
        ({"x": {1, 2}}, TypeError, "plain set"),
        (
            {
                "x": td.wrap(
                    np.zeros(1), dims=("m",), indexes={"m": td.LabelIndex(((1, 2),))}
                )
            },
            TypeError,
            "tuple labels",
        ),
    ],
)
def test_encode_rejects_what_the_layout_cannot_hold(entries, error, match):
    with pytest.raises(error, match=match):
        CODEC.encode(td.Frame(entries))


def test_foreign_and_incomplete_samples_are_explained():
    foreign: Any = StoredSample("_meta", {"metadata": b"{}"})
    with pytest.raises(ValueError, match="'_meta' has no '_frame' field"):
        CODEC.decode(("_meta", {"metadata": b"{}"}))
    with pytest.raises(ValueError, match="'_meta' has no '_frame' field"):
        CODEC.describe(foreign)
    with pytest.raises(ValueError, match="unsupported frame layout 'tdframe-v2'"):
        CODEC.decode(("k", {"_frame": b'{"format":"tdframe-v2"}'}))
    with pytest.raises(ValueError, match="'imu/acc#time.stamps' is missing"):
        CODEC.decode(("k", {k: v for k, v in WIRE.items() if "stamps" not in k}))


def test_describe_reads_headers_only():
    ref = stored(rich_frame(), key="key-1")
    row = CODEC.describe(ref)
    assert row == {
        "recording_id": "r1",
        "split": None,
        "channels": 4,
        "sr": 44100,
        "duration_s": 0.01,
        "entries": ["audio", "rps", "telemetry/battery", "vad", "mic_pos"],
        "gain": 0.5,
        "system.n_rotors": 4,
    }
    assert [name for name, _ in ref.log] == ["_frame", "audio"]
    assert ref.array_bytes() <= 256


def test_describe_works_without_optional_dependencies(monkeypatch):
    ref: Any = StoredSample("key", WIRE)
    for name in ("tdseries", "numpy"):
        monkeypatch.setitem(sys.modules, name, None)
    row = CODEC.describe(ref)
    assert (row["recording_id"], row["channels"], row["sr"]) == ("flight-1", 2, 3)
    assert row["operating.condition"] == "hover"
    assert ref.array_bytes() == 0  # the channel count is in the labels


@pytest.mark.parametrize(
    "frame",
    [
        rich_frame(),
        td.Frame({"note": "no series"}),
        td.Frame({"imu": td.events([1.0, 3.0], np.zeros(2), t_start=0.5, t_end=4.5)}),
        td.Frame({"rps": td.uniform(np.zeros((2, 30)), Fraction(44100, 512))}),
        td.Frame({"spec": td.uniform(np.zeros((2, 5, 30)), 100)}),
        td.Frame(
            {
                "a": td.uniform(np.zeros(4), 2),
                "meta": td.Frame(
                    {"split": "train", "label": {"kind": "x", "span": (1, 2)}}
                ),
            }
        ),
    ],
)
def test_describe_item_equals_describe_after_storage(frame):
    row = CODEC.describe_item("key", frame)
    assert row == CODEC.describe(stored(frame, key="key"))
    assert json.loads(json.dumps(row)) == row


def test_non_finite_metadata_is_stored_but_described_as_missing():
    frame = td.Frame(
        {"meta": td.Frame({"wind": float("nan"), "gps": [1.0, float("inf")]})}
    )
    ref = stored(frame)
    row = CODEC.describe(ref)
    assert (row["wind"], row["gps"]) == (None, [1.0, None])
    assert CODEC.describe_item("rec", frame) == row
    decoded = CODEC.decode(("rec", CODEC.encode(frame)))
    assert np.isnan(decoded["meta"]["wind"])


def test_describe_picks_the_main_series_and_keeps_clashing_metadata():
    def row(entries: dict[str, Any]) -> dict[str, Any]:
        return CODEC.describe_item("key", td.Frame(entries))

    def main(entries: dict[str, Any]) -> tuple[Any, Any, Any]:
        r = row(entries)
        return r["channels"], r["sr"], r["duration_s"]

    slow, fast = td.uniform(np.zeros((4, 20)), 10), td.uniform(np.zeros(800), 400)
    assert main({"rps": slow, "mixture": fast}) == (1, 400, 2.0)
    assert main({"audio": slow, "ultrasound": fast}) == (4, 10, 2.0)
    assert main({"rps": td.uniform(np.zeros((2, 30)), Fraction(5, 2))}) == (
        2,
        2.5,
        12.0,
    )
    assert main({"spec": td.uniform(np.zeros((2, 5, 30)), 100)}) == (None, 100, 0.3)
    assert main({"imu": td.events([1.0], np.zeros(1), t_start=0.5, t_end=4.5)}) == (
        None,
        None,
        4,
    )
    assert main({"note": "x"}) == (None, None, None)

    clash = row(
        {
            "audio": slow,
            "tag": "root",
            "meta": td.Frame({"sr": 48000, "tag": "meta", "label": {"kind": "x"}}),
        }
    )
    assert (clash["sr"], clash["meta.sr"]) == (10, 48000)
    assert (clash["tag"], clash["meta.tag"]) == ("root", "meta")
    assert clash["label.kind"] == "x"
    assert row({"meta": td.Frame({"size": "large"})})["meta.size"] == "large"


@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("dims", [("mic", "time"), ("time", "mic")])
@pytest.mark.parametrize("channels", [2, [3, 1], [1, 2], None])
def test_preview_equals_the_same_cut_of_the_decoded_series(order, dims, channels):
    n, sr = 8000, 1000
    shape = (4, n) if dims[1] == "time" else (n, 4)
    data = np.arange(4 * n, dtype=">i4").reshape(shape)
    index = td.GridIndex.create(sr, n, t_start=5.0)
    mics = td.LabelIndex(("a", "b", "c", "d"))
    series = td.Series(
        np.asarray(data, order=order), dims, {"time": index, "mic": mics}
    )
    ref = stored(td.Frame({"audio": series}))

    got = CODEC.preview(ref, start_s=1.0005, duration_s=0.25, channels=channels)

    begin = 6 * SEC + 500_000
    want = series.slice_ticks(begin, begin + SEC // 4)
    if channels is not None:
        want = want.slice["mic", channels]
    assert got.equal(want)
    assert got.data.dtype == data.dtype
    # 251 samples touch the window; at worst all 4 channels are read.
    assert ref.array_bytes() <= 256 + 4 * 251 * 4


def test_preview_defaults_to_one_channel_and_clips_at_the_end():
    audio = np.arange(6000, dtype=np.int16).reshape(2, 3000)
    rps = np.arange(30.0)
    frame = td.Frame(
        {"rps": td.uniform(rps, 10), "audio": td.uniform(audio, 1000, t_start=1.0)}
    )
    ref = stored(frame)

    clip = CODEC.preview(ref, start_s=2.5)
    assert clip.dims == ("time",)
    assert clip.data.tolist() == audio[0, 2500:].tolist()
    assert (clip.t_start, clip.t_end) == (3.5, 4.0)

    assert CODEC.preview(ref, "rps", duration_s=1).data.tolist() == rps[:10].tolist()

    ref.log.clear()
    whole = CODEC.preview(ref, channels=None)
    assert whole.equal(frame["audio"])
    # Adjacent runs are merged: descriptor, .npy header, one data read.
    assert [name for name, _ in ref.log] == ["_frame", "audio", "audio"]


def test_uncached_dataset_is_inspected_with_ranged_reads(tmp_path):
    audio = np.random.default_rng(0).normal(size=(8, 200_000)).astype(np.float32)
    frame = td.Frame(
        {"audio": td.uniform(audio, 16000), "meta": td.Frame({"split": "test"})}
    )
    Repository.local(tmp_path / "a").commit("flights", [("f0", frame)], codec=CODEC)

    (tmp_path / "b").mkdir()
    (tmp_path / "a" / "remote").rename(tmp_path / "b" / "remote")
    ds = Repository.local(tmp_path / "b", codecs=[CODEC]).dataset("flights")
    with ds.repo.read_budget("200KB"):
        assert CODEC.describe(ds.ref(0)) == CODEC.describe_item("f0", frame)
        info = ds.inspect().where(field="audio")[0]
        assert info["shape"] == (8, 200_000)
        assert info["sr"] == 16000 and info["dtype"] == "<f4"
        assert ds.build_index().row(0)["split"] == "test"
        assert ds.where(split="test").table()["channels"] == [8]
        clip = ds.preview(0, start_s=3.0, duration_s=0.5, channels=5)
    assert clip.data.tolist() == audio[5, 48_000:56_000].tolist()
    assert_same(ds[0]["audio"], frame["audio"])


def test_preview_explains_what_it_cannot_do_before_reading_data():
    frame = td.Frame(
        {
            "audio": td.uniform(np.zeros((2, 5000), np.float32), 1000),
            "imu": td.events([0.0, 1.0], np.zeros(2)),
            "vad": td.spans([0.0], [1.0], np.ones(1)),
            "pos": td.wrap(np.zeros((2, 3))),
            "spec": td.uniform(np.zeros((2, 5, 50)), 10),
        }
    )
    ref = stored(frame)
    cases: list[tuple[str, dict[str, Any], str]] = [
        ("imu", {}, "stamps time index"),
        ("vad", {}, "spans time index"),
        ("pos", {}, "no time axis"),
        ("spec", {}, "only time plus one channel"),
        ("nope", {}, "no series 'nope'"),
        ("audio", {"channels": 2}, "has 2 channel"),
        ("audio", {"channels": []}, "has 2 channel"),
        ("audio", {"start_s": 5.0}, "lasts 5.0 s"),
        ("audio", {"start_s": -1}, "lasts 5.0 s"),
        ("audio", {"duration_s": 0}, "is empty"),
        ("audio", {"channels": None, "max_bytes": 39_999}, "takes 40000 bytes"),
    ]
    for entry, options, match in cases:
        with pytest.raises(ValueError, match=match):
            CODEC.preview(ref, entry, **options)
    assert all(length <= 256 for name, length in ref.log if name != "_frame")

    with pytest.raises(ValueError, match="no regular-grid series"):
        CODEC.preview(stored(td.Frame({"imu": frame["imu"]})))
