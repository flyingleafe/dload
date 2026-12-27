"""``FrameCodec``: tdseries Frames as dload samples (layout ``tdframe-v1``).

One sample holds one ``td.Frame``:

- ``_frame``: JSON ``{"format": "tdframe-v1", "frame": <descriptor>}`` with
  the dims, index parameters and plain values of every entry;
- ``<path>``: the data of each Series as ``.npy``, nested Frames joined with
  ``/``;
- ``<path>#<dim>.stamps`` / ``.starts`` / ``.ends`` / ``.ids``: the int64
  arrays of a stamp or span time index.

The module and ``FrameCodec.describe`` need neither tdseries nor numpy; the
other methods import them on first use.
"""

from __future__ import annotations

import ast
import json
from collections.abc import Callable, Iterator, Mapping, Sequence
from operator import index as as_int
from typing import TYPE_CHECKING, Any, NamedTuple

from ..codecs import json_bytes, json_from, npy_bytes, npy_from
from ..pack import Sample

if TYPE_CHECKING:
    import tdseries as td

    from ..access import FieldRef, SampleRef

LAYOUT = "tdframe-v1"
_HEADER = "_frame"
_TICKS_PER_SECOND = 1_000_000_000
#: Columns the Dataset itself adds to every row.
_DATASET_COLUMNS = frozenset({"key", "position", "fields", "size"})

#: Receives every array of a frame under its field name.
_Put = Callable[[str, Any], None]


class FrameCodec:
    """Store ``td.Frame`` items losslessly and inspect them without decoding.

    Two limits come from the layout: a grid phase is kept as a float64, and a
    Frame without any temporal entry does not keep an explicit time domain.
    """

    layout = LAYOUT
    version = 1

    def encode(self, item: td.Frame) -> dict[str, bytes]:
        """The sample fields of a Frame. Rejects what the layout cannot hold:
        index-only Series, object arrays, non-JSON plain values, and entry
        names containing ``/`` or ``#``."""
        fields: dict[str, bytes] = {}

        def put(path: str, array: Any) -> None:
            fields[path] = npy_bytes(array)

        desc = _encode_frame(item, "", put)
        fields[_HEADER] = json_bytes({"format": LAYOUT, "frame": desc})
        return fields

    def decode(self, sample: Sample) -> td.Frame:
        """Rebuild the Frame. The sample key becomes ``meta.recording_id``
        when the Frame does not carry one."""
        import tdseries as td

        key, fields = sample
        if _HEADER not in fields:
            raise _not_a_frame(key, fields)
        frame = self.decode_fields(fields)
        meta = frame["meta"] if "meta" in frame else {}
        if isinstance(meta, Mapping):
            meta = td.Frame(meta)
        if isinstance(meta, td.Frame) and (
            "recording_id" not in meta or meta["recording_id"] is None
        ):
            frame = frame.with_entry("meta", meta.with_entry("recording_id", key))
        return frame

    def decode_fields(self, fields: Mapping[str, bytes]) -> td.Frame:
        """Restore exactly the stored entries, without adding a sample key."""
        return _decode_frame(_frame_desc(json_from(fields[_HEADER])), "", fields)

    def read_series(self, ref: SampleRef, name: str) -> td.Series:
        """One whole series, including its native indexes. Nested paths use `/`."""
        entry = _series(_read_header(ref))[name]
        _, fields = ref.read(
            [field for field in ref.fields if field.partition("#")[0] == name]
        )
        return _decode_series(entry, name, fields)

    def describe(self, ref: SampleRef) -> dict[str, Any]:
        """A flat, JSON-compatible metadata row, without reading array data.

        ``recording_id``, ``split``, ``channels``, ``sr``, ``duration_s`` and
        ``entries`` (Series paths) are always present. ``channels``, ``sr``
        and ``duration_s`` belong to the main regular-grid Series: ``audio``,
        else the one with the highest rate; ``duration_s`` falls back to the
        Frame's domain. Unknown and non-finite values are None.

        Plain values follow under dotted names relative to ``meta``
        (``operating.condition``). A ``meta`` value whose name is taken is
        kept as ``meta.<name>``; a plain value at the root of the Frame never
        replaces one of the columns above. The Dataset's own columns (``key``,
        ``position``, ``fields``, ``size``) count as taken.

        Reads the ``_frame`` field, plus the ``.npy`` header of the main
        Series when its channel count is not in the descriptor.
        """
        return _describe(
            ref.key,
            _read_header(ref),
            lambda path: _read_npy_header(ref.field(path)).shape,
        )

    def inspect_fields(self, ref: SampleRef) -> dict[str, dict[str, Any]]:
        """Read only the descriptor and NPY headers, including optional series."""
        result = {}
        for name, entry in _series(_read_header(ref)).items():
            header = _read_npy_header(ref.field(name))
            clock = entry["indexes"].get("time", {})
            result[name] = {
                "dtype": header.descr,
                "shape": header.shape,
                "dims": tuple(entry["dims"]),
                "clock": clock.get("type"),
                "sr": clock["sr_num"] / clock["sr_den"]
                if clock.get("type") == "grid"
                else None,
            }
        return result

    def describe_item(self, key: str, item: td.Frame) -> dict[str, Any]:
        """The row ``describe`` returns once ``item`` is stored under ``key``,
        computed without serializing the arrays."""
        shapes: dict[str, tuple[int, ...]] = {}

        def put(path: str, array: Any) -> None:
            shapes[path] = array.shape

        # Through JSON, so that values match the stored ones (tuple -> list).
        text = json.dumps(_encode_frame(item, "", put))
        desc = json.loads(text, parse_constant=_no_constant)
        return _describe(key, desc, shapes.__getitem__)

    def preview(
        self,
        ref: SampleRef,
        entry: str | None = None,
        *,
        start_s: float = 0.0,
        duration_s: float = 10.0,
        channels: int | Sequence[int] | None = 0,
        max_bytes: int = 16 * 1024 * 1024,
    ) -> td.Series:
        """Read a time window of some channels of one regular-grid Series.

        ``entry`` is a Series path as listed by ``describe`` (default: the
        main Series). ``start_s`` counts from the beginning of the entry; the
        window is clipped at its end. ``channels`` are positions: an int drops
        the channel dimension, a sequence keeps it, None takes all channels.
        The result keeps its exact place on the recording's time axis.

        Only the bytes of the window are read, at most ``max_bytes`` of array
        data. Raises ValueError, before reading any array data, for a larger
        window and for entries that have no regular grid, more than one
        dimension besides time, or pickled objects.
        """
        import numpy as np
        import tdseries as td

        series = _series(_read_header(ref))
        path = _main_series(series) if entry is None else entry
        if path is None:
            raise ValueError(
                f"sample {ref.key!r} has no regular-grid series to preview "
                f"(series: {sorted(series)}); decode the full sample instead"
            )
        if path not in series:
            raise ValueError(
                f"sample {ref.key!r} has no series {path!r} (series: {sorted(series)})"
            )
        what = f"cannot preview {path!r} of sample {ref.key!r}"
        desc = series[path]
        dims, indexes = tuple(desc["dims"]), desc["indexes"]
        if "time" not in dims or indexes["time"]["type"] != "grid":
            found = (
                f"{indexes['time']['type']} time index"
                if "time" in dims
                else "no time axis"
            )
            raise ValueError(
                f"{what}: it has {found}, and only a regular time grid maps a "
                "time window to a byte range; decode the full sample instead"
            )
        if len(dims) > 2:
            raise ValueError(
                f"{what}: its dims are {dims}, and only time plus one channel "
                "dimension is supported; decode the full sample instead"
            )

        grid = _decode_index(indexes["time"], path, "time", {})
        start = int(td.secs_to_ticks(start_s))
        length = int(td.secs_to_ticks(duration_s))
        if not 0 <= start < grid.dur_ticks or length <= 0:
            raise ValueError(
                f"{what}: window start_s={start_s}, duration_s={duration_s} is empty or "
                f"starts outside the entry, which lasts {grid.dur_ticks / _TICKS_PER_SECOND} s"
            )
        begin = int(grid.t_start_ticks) + start
        window, rows = grid.slice(begin, min(begin + length, int(grid.t_end_ticks)))
        first, count = int(rows.start), window.n

        field = ref.field(path)
        header = _read_npy_header(field)
        dtype = np.lib.format.descr_to_dtype(header.descr)
        if dtype.hasobject:
            raise ValueError(f"{what}: it holds pickled Python objects")
        time_axis = dims.index("time")
        n_time = header.shape[time_axis]
        n_channels = 1 if len(dims) == 1 else header.shape[1 - time_axis]
        if channels is None:
            picked = list(range(n_channels))
        elif isinstance(channels, Sequence):
            picked = [as_int(c) for c in channels]
        else:
            picked = [as_int(channels)]
        if not picked or not all(0 <= c < n_channels for c in picked):
            raise ValueError(
                f"{what}: channels={channels!r}, but it has {n_channels} channel(s)"
            )

        # Planar: each channel is one contiguous run of samples in the file.
        planar = len(dims) == 1 or (time_axis == 1) != header.fortran
        n_read = count * dtype.itemsize * (len(picked) if planar else n_channels)
        if n_read > max_bytes:
            raise ValueError(
                f"{what}: the window takes {n_read} bytes, over max_bytes={max_bytes}; "
                "shorten duration_s"
                + (", select fewer channels" if len(picked) > 1 and planar else "")
                + " or raise max_bytes"
            )
        if planar:
            size = count * dtype.itemsize
            runs: list[list[int]] = []
            for c in picked if size else ():
                offset = header.length + (c * n_time + first) * dtype.itemsize
                if runs and sum(runs[-1]) == offset:
                    runs[-1][1] += size
                else:
                    runs.append([offset, size])
            raw = b"".join(field.read_range(offset, size) for offset, size in runs)
            data = np.ndarray((len(picked), count), dtype, raw)
        else:
            offset = header.length + first * n_channels * dtype.itemsize
            raw = field.read_range(offset, n_read) if n_read else b""
            data = np.ndarray((count, n_channels), dtype, raw)[:, picked].T

        if len(dims) == 1 or not isinstance(channels, Sequence | None):
            return td.Series(data[0], ("time",), {"time": window})
        kept: dict[str, Any] = {"time": window}
        channel_dim = dims[1 - time_axis]
        if channel_dim in indexes:
            index = _decode_index(indexes[channel_dim], path, channel_dim, {})
            kept[channel_dim] = index.take(np.asarray(picked))
        return td.Series(data if time_axis == 1 else data.T, dims, kept)


# --- frame -> descriptor + arrays ---------------------------------------------


def _encode_frame(frame: td.Frame, prefix: str, put: _Put) -> dict[str, Any]:
    import tdseries as td

    entries: dict[str, Any] = {}
    for name in frame:
        if "/" in name or "#" in name or name == _HEADER:
            raise ValueError(
                f"frame entry name {name!r} cannot be stored: '/', '#' and "
                f"the name {_HEADER!r} are reserved"
            )
        path = f"{prefix}{name}"
        entry = frame[name]
        if isinstance(entry, td.Series):
            entries[name] = _encode_series(entry, path, put)
        elif isinstance(entry, td.Frame):
            entries[name] = _encode_frame(entry, f"{path}/", put)
        else:
            entries[name] = {"kind": "value", "value": _json_value(entry, path)}
    desc: dict[str, Any] = {"kind": "frame", "entries": entries}
    if _has_time(desc):
        desc["t_start_ticks"] = int(frame.t_start_ticks)
        desc["t_end_ticks"] = int(frame.t_end_ticks)
    return desc


def _has_time(desc: Mapping[str, Any]) -> bool:
    return any("time" in entry["dims"] for entry in _series(desc).values())


def _encode_series(series: td.Series, path: str, put: _Put) -> dict[str, Any]:
    import numpy as np
    import tdseries as td

    data = np.asarray(series.data)
    if data.dtype.hasobject:
        what = "an index-only series" if series.data is None else "an object array"
        raise TypeError(f"frame entry {path!r} is {what}, which {LAYOUT} cannot store")
    indexes: dict[str, Any] = {}
    for dim in series.dims:
        if dim is None:
            continue
        index = series.dim_index(dim)
        if not isinstance(index, td.RangeIndex):  # the default, not recorded
            indexes[dim] = _encode_index(index, path, dim, put)
    put(path, data)
    return {"kind": "series", "dims": list(series.dims), "indexes": indexes}


def _encode_index(index: Any, path: str, dim: str, put: _Put) -> dict[str, Any]:
    import numpy as np
    import tdseries as td

    if isinstance(index, td.GridIndex):
        return {
            "type": "grid",
            "sr_num": int(index.sr_num),
            "sr_den": int(index.sr_den),
            "size": int(index.n),
            "t_start_ticks": int(index.t_start_ticks),
            "dur_ticks": int(index.dur_ticks),
            "phase": float(index.phase),
        }
    if isinstance(index, td.LabelIndex):
        labels = [_json_value(label, f"{path}#{dim}") for label in index.labels]
        if any(isinstance(label, (list, tuple)) for label in labels):
            raise TypeError(
                f"frame entry {path!r}: {LAYOUT} cannot store tuple labels ({dim!r})"
            )
        return {"type": "label", "labels": labels}
    if isinstance(index, td.StampIndex):
        kind, arrays = "stamps", ("stamps",)
    elif isinstance(index, td.SpanIndex):
        kind, arrays = "spans", ("starts", "ends", "ids")
    else:
        raise TypeError(
            f"frame entry {path!r}: {LAYOUT} cannot store a {type(index).__name__} ({dim!r})"
        )
    for name in arrays:
        put(f"{path}#{dim}.{name}", np.asarray(getattr(index, name)))
    return {
        "type": kind,
        "t_start_ticks": int(index.t_start_ticks),
        "dur_ticks": int(index.dur_ticks),
    }


def _json_value(value: Any, path: str) -> Any:
    import numpy as np

    if isinstance(value, (np.integer, np.floating, np.bool_)):
        value = value.item()
    try:
        json.dumps(value)
    except TypeError as exc:
        raise TypeError(
            f"frame entry {path!r} is a plain {type(value).__name__} that JSON "
            "cannot hold; wrap arrays in td.wrap(...) and use native Python scalars"
        ) from exc
    return value


# --- descriptor + arrays -> frame ---------------------------------------------


def _not_a_frame(key: str, fields: Any) -> ValueError:
    return ValueError(
        f"sample {key!r} has no {_HEADER!r} field, so it is not a {LAYOUT} item "
        f"(fields: {sorted(fields)})"
    )


def _frame_desc(header: dict[str, Any]) -> dict[str, Any]:
    if header.get("format") != LAYOUT:
        raise ValueError(
            f"unsupported frame layout {header.get('format')!r}, expected {LAYOUT!r}"
        )
    return header["frame"]


def _read_header(ref: SampleRef) -> dict[str, Any]:
    if _HEADER not in ref.fields:
        raise _not_a_frame(ref.key, ref.fields)
    return _frame_desc(
        json.loads(ref.field(_HEADER).read(), parse_constant=_no_constant)
    )


def _decode_frame(
    desc: Mapping[str, Any], prefix: str, fields: Mapping[str, bytes]
) -> td.Frame:
    import tdseries as td

    entries: dict[str, Any] = {}
    for name, entry in desc["entries"].items():
        path = f"{prefix}{name}"
        kind = entry["kind"]
        if kind == "series":
            entries[name] = _decode_series(entry, path, fields)
        elif kind == "frame":
            entries[name] = _decode_frame(entry, f"{path}/", fields)
        elif kind == "value":
            entries[name] = entry["value"]
        else:
            raise ValueError(f"unknown kind {kind!r} of frame entry {path!r}")
    if "t_start_ticks" not in desc:
        return td.Frame(entries)
    # tdseries 0.3 reads a bare int as seconds; 0.2 reads it as ticks and has
    # no unit marker.
    ticks = getattr(td, "ticks", int)
    return td.Frame(
        entries, t_start=ticks(desc["t_start_ticks"]), t_end=ticks(desc["t_end_ticks"])
    )


def _decode_series(
    entry: Mapping[str, Any], path: str, fields: Mapping[str, bytes]
) -> td.Series:
    import tdseries as td

    return td.Series(
        _array(fields, path),
        tuple(entry["dims"]),
        {
            dim: _decode_index(index, path, dim, fields)
            for dim, index in entry["indexes"].items()
        },
    )


def _decode_index(
    desc: Mapping[str, Any], path: str, dim: str, fields: Mapping[str, bytes]
) -> Any:
    import tdseries as td

    kind = desc["type"]
    if kind == "grid":
        return td.GridIndex(
            sr_num=desc["sr_num"],
            size=desc["size"],
            sr_den=desc["sr_den"],
            t_start_ticks=desc["t_start_ticks"],
            dur_ticks=desc["dur_ticks"],
            phase=desc["phase"],
        )
    if kind == "stamps":
        return td.StampIndex(
            _array(fields, f"{path}#{dim}.stamps"),
            desc["t_start_ticks"],
            desc["dur_ticks"],
        )
    if kind == "spans":
        return td.SpanIndex(
            _array(fields, f"{path}#{dim}.starts"),
            _array(fields, f"{path}#{dim}.ends"),
            _array(fields, f"{path}#{dim}.ids"),
            desc["t_start_ticks"],
            desc["dur_ticks"],
        )
    if kind == "label":
        return td.LabelIndex(tuple(desc["labels"]))
    if kind == "range":
        return td.RangeIndex(desc["size"])
    raise ValueError(f"unknown index type {kind!r} of frame entry {path!r} ({dim!r})")


def _array(fields: Mapping[str, bytes], name: str) -> Any:
    if name not in fields:
        raise ValueError(
            f"field {name!r} is missing; decoding a {LAYOUT} item needs all of its "
            "fields, so do not project them away"
        )
    return npy_from(fields[name])


# --- inspection ---------------------------------------------------------------


def _no_constant(_name: str) -> None:
    """NaN and infinities are not JSON; a metadata row holds None instead."""


def _leaves(
    desc: Mapping[str, Any], prefix: str = ""
) -> Iterator[tuple[str, dict[str, Any]]]:
    for name, entry in desc["entries"].items():
        if entry["kind"] == "frame":
            yield from _leaves(entry, f"{prefix}{name}/")
        else:
            yield f"{prefix}{name}", entry


def _series(desc: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    return {path: entry for path, entry in _leaves(desc) if entry["kind"] == "series"}


def _main_series(series: Mapping[str, dict[str, Any]]) -> str | None:
    rates = {
        path: entry["indexes"]["time"]["sr_num"] / entry["indexes"]["time"]["sr_den"]
        for path, entry in series.items()
        if "time" in entry["dims"] and entry["indexes"]["time"]["type"] == "grid"
    }
    if "audio" in rates:
        return "audio"
    return max(rates, key=rates.__getitem__, default=None)


def _values(path: str, value: Any) -> Iterator[tuple[str, Any]]:
    if isinstance(value, dict):
        for name, child in value.items():
            yield from _values(f"{path}.{name}", child)
    else:
        yield path, value


def _describe(
    key: str, desc: Mapping[str, Any], shape_of: Callable[[str], tuple[int, ...]]
) -> dict[str, Any]:
    series = _series(desc)
    values = dict(
        pair
        for path, entry in _leaves(desc)
        if entry["kind"] == "value"
        for pair in _values(path.replace("/", "."), entry["value"])
    )
    channels = sr = duration = None
    main = _main_series(series)
    if main is not None:
        dims, indexes = series[main]["dims"], series[main]["indexes"]
        grid = indexes["time"]
        whole = grid["sr_num"] % grid["sr_den"] == 0
        sr = (
            grid["sr_num"] // grid["sr_den"]
            if whole
            else grid["sr_num"] / grid["sr_den"]
        )
        duration = grid["dur_ticks"] / _TICKS_PER_SECOND
        if len(dims) == 1:
            channels = 1
        elif len(dims) == 2:
            axis = 1 - dims.index("time")
            labels = indexes.get(dims[axis], {}).get("labels")
            channels = shape_of(main)[axis] if labels is None else len(labels)
    elif "t_start_ticks" in desc:
        duration = (desc["t_end_ticks"] - desc["t_start_ticks"]) / _TICKS_PER_SECOND

    recording_id = values.pop("meta.recording_id", None)
    row: dict[str, Any] = {
        "recording_id": key if recording_id is None else recording_id,
        "split": values.pop("meta.split", None),
        "channels": channels,
        "sr": sr,
        "duration_s": duration,
        "entries": list(series),
    }
    # Names outside meta have no longer form, so they go first.
    for name in sorted(values, key=lambda name: name.startswith("meta.")):
        short = name.removeprefix("meta.")
        taken = short in row or short in _DATASET_COLUMNS
        row.setdefault(name if taken else short, values[name])
    return row


class _NpyHeader(NamedTuple):
    descr: Any
    fortran: bool
    shape: tuple[int, ...]
    length: int  # bytes before the array data


def _read_npy_header(field: FieldRef) -> _NpyHeader:
    """Parse a ``.npy`` header, in one small read unless the dtype is huge."""
    head = field.read_range(0, min(256, field.size))
    if head[:6] != b"\x93NUMPY" or head[6] not in (1, 2, 3):
        raise ValueError(f"not a supported .npy array (starts with {head[:8]!r})")
    start = 10 if head[6] == 1 else 12
    length = start + int.from_bytes(head[8:start], "little")
    if length > len(head):
        head += field.read_range(len(head), length - len(head))
    text = head[start:length].decode("utf-8" if head[6] == 3 else "latin1")
    header = ast.literal_eval(text.strip())
    return _NpyHeader(header["descr"], header["fortran_order"], header["shape"], length)
