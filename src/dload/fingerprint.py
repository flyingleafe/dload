"""Derivation fingerprint: a canonical, worker-independent structural
digest of a pipeline DAG.

It answers "does this pipeline produce exactly the same finite stream as
that one?" so a derived dataset can be materialized once and shared (see
`Repository.derive`). The digest is a pure function of the source dataset
versions, DAG structure, transform functions (by module + qualname), and
every explicit parameter (seeds included). Two pipelines with the same
fingerprint yield byte-identical samples in the same order.

Existing derived datasets are found by these digests. A feature must
therefore add to the canonical form only where it changes the stream, and
leave every other pipeline's digest alone. Bump `FINGERPRINT_VERSION` only
when the canonical form changes for all, so old and new never collide.
"""

from __future__ import annotations

import hashlib
import json
from functools import partial

from .nodes import (
    IterableSourceNode,
    MixNode,
    Node,
    RandomNode,
    RepeatNode,
    SampleSourceNode,
    ShuffleNode,
    SourceNode,
    TransformNode,
)
from .planning import confined_to_buffer

FINGERPRINT_VERSION = 1


def fingerprint_structure(node: Node, tag: object = None) -> str:
    """sha256 of the canonical structure of `node`'s DAG; see
    `Pipeline.fingerprint` for the public contract."""
    structure = [FINGERPRINT_VERSION, _fingerprint_node(node)]
    sharing = _sharing(node)
    if sharing is not None:
        structure.append(["shared", sharing])
    if tag is not None:
        structure.append(_fingerprint_value(tag))
    return _digest(structure)


def stream_identity(node: Node) -> str:
    """Best-effort identity for a cursor over any pipeline, including those
    `fingerprint_structure` refuses. Undetected by it: a different lambda or
    local function of the same name, or a different opaque object of the same
    type. Unseeded nodes are identified by the seed they drew."""
    return _digest(["cursor", _fingerprint_node(node, strict=False), _sharing(node)])


def _digest(structure: list[object]) -> str:
    canonical = json.dumps(structure, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _sharing(root: Node) -> list[int] | None:
    """Which positions of the expanded DAG are the same node, if that
    matters: a stochastic node used twice repeats one random stream, while two
    equal nodes can have a stream each, yet both expand to the same tree."""
    first_seen: dict[Node, int] = {}
    occurrences: list[int] = []

    def visit(node: Node) -> None:
        occurrences.append(first_seen.setdefault(node, len(first_seen)))
        for child in node.children:
            visit(child)

    visit(root)
    if len(first_seen) == len(occurrences):
        return None
    if any(
        isinstance(n, (ShuffleNode, MixNode, RandomNode))
        or (isinstance(n, SourceNode) and n.order != "sequential")
        for n in first_seen
    ):
        return occurrences
    return None


def _seed_of(node: Node, what: str, strict: bool) -> object:
    if node.seed is not None:
        return node.seed
    if strict:
        raise ValueError(
            f"derive requires an explicit seed on {what} so the result is "
            "reproducible; an unseeded stream draws fresh entropy and cannot "
            "be memoized. Pass seed=..."
        )
    return ["auto", node.auto_seed]


def _fn_identity(fn: object) -> object:
    """Identity of a callable by module + qualname, plus the version declared
    by `dload.transform`. Refuses lambdas and locally-defined functions —
    they have no stable cross-process identity (and the worker-pickling
    contract already forbids them)."""
    if isinstance(fn, partial):
        return _fingerprint_value(fn)
    qualname = getattr(fn, "__qualname__", None)
    if not isinstance(qualname, str):
        raise ValueError(
            f"derive cannot fingerprint {fn!r}: no stable qualified name. "
            "Transforms must be module-level functions or functools.partial "
            "over them."
        )
    if "<lambda>" in qualname or "<locals>" in qualname:
        raise ValueError(
            f"derive cannot fingerprint {qualname!r}: lambdas and locally "
            "defined functions have no stable identity. Use a module-level "
            "function (see the combinator-substrate note in CLAUDE.md)."
        )
    identity = ["fn", getattr(fn, "__module__", None), qualname]
    version = getattr(fn, "__dload_version__", None)
    return identity if version is None else [*identity, version]


def _codec_identity(codec: object, layout: str, strict: bool) -> object:
    """A codec is its layout and version, plus the state it would be pickled
    with: two decoders of one layout at different settings differ."""
    state = codec.__getstate__()  # dict, or (dict or None, slots), or None
    config = [
        {k: v for k, v in part.items() if k not in ("layout", "version")}
        if isinstance(part, dict)
        else part
        for part in (state if isinstance(state, tuple) else (state,))
    ]
    identity: list[object] = ["codec", layout, getattr(codec, "version", 1)]
    return identity + [_fingerprint_value(part, strict) for part in config if part]


def _fingerprint_value(v: object, strict: bool = True) -> object:
    """Canonicalize an arbitrary pipeline parameter to a JSON-able structure.
    Callables collapse to their module+qualname identity; bytes to a digest;
    containers recurse. Anything else (numpy arrays, opaque objects) raises —
    an un-fingerprintable parameter means the stream is not reproducibly
    identifiable and must not be memoized. Without `strict` it is reduced to
    its type or name instead."""
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    if isinstance(v, bytes):
        return ["bytes", hashlib.sha256(v).hexdigest()]
    if isinstance(v, partial):
        return [
            "partial",
            _fingerprint_value(v.func, strict),
            [_fingerprint_value(a, strict) for a in v.args],
            [
                [k, _fingerprint_value(val, strict)]
                for k, val in sorted(v.keywords.items())
            ],
        ]
    if isinstance(v, (list, tuple, range)):
        return ["seq", [_fingerprint_value(x, strict) for x in v]]
    if isinstance(v, dict):
        items = sorted(v.items(), key=lambda kv: str(kv[0]))
        return ["dict", [[str(k), _fingerprint_value(val, strict)] for k, val in items]]
    layout = getattr(v, "layout", None)
    if (
        isinstance(layout, str)
        and callable(getattr(v, "decode", None))
        and not isinstance(v, type)
    ):
        return _codec_identity(v, layout, strict)
    if not strict:
        named = v if hasattr(v, "__qualname__") else type(v)
        version = getattr(v, "__dload_version__", None)
        return [
            "opaque",
            getattr(named, "__module__", None),
            named.__qualname__,
            version,
        ]  # type: ignore[attr-defined]
    if callable(v):
        return _fn_identity(v)
    raise ValueError(
        f"derive cannot fingerprint a value of type {type(v).__name__}: no "
        "stable canonical form. Pass a module-level factory function instead."
    )


def _node_params(node: Node, strict: bool) -> dict[str, object]:
    if isinstance(node, SourceNode):
        # prefetch is a cache-window depth, not part of the produced stream.
        ds = node.dataset
        params: dict[str, object] = {"name": ds.name, "version": ds.version}
        if ds._selection_id is not None:
            params["selection"] = ds._selection_id
        if ds._projection is not None:
            params["projection"] = list(ds._projection)
        if isinstance(node, SampleSourceNode):
            params["population"] = node.population._selection_id
            params["start_epoch"] = node.start_epoch
            params["buffer_size"] = node.buffer_size
        if node.fill_empty_lanes:
            params["fill_empty_lanes"] = True
        if node.order != "sequential":
            params["order"] = node.order
            params["seed"] = _seed_of(node, f"samples(order={node.order!r})", strict)
        return params
    if isinstance(node, ShuffleNode):
        seed = _seed_of(node, ".shuffle()", strict)
        if node.full:
            return {"seed": seed, "full": True}
        params = {"buffer_size": node.buffer_size, "seed": seed, "full": False}
        if confined_to_buffer(node):
            # It once shuffled the sources below too, under the plain form.
            params["scope"] = "buffer"
        return params
    if isinstance(node, RepeatNode):
        if node.times is None and strict:
            raise ValueError(
                "derive requires a finite pipeline; .repeat() with no count "
                "never terminates. Pass .repeat(n)."
            )
        return {"times": node.times}
    if isinstance(node, MixNode):
        return {
            "weights": [float(w) for w in node.weights],
            "seed": _seed_of(node, "mix()", strict),
            "until": node.until,
        }
    if isinstance(node, RandomNode):
        return {"seed": _seed_of(node, "random_stream()/choice()/.maybe()", strict)}
    if isinstance(node, IterableSourceNode):
        return {"source": _fingerprint_value(node.source, strict), "shard": node.shard}
    if isinstance(node, TransformNode):
        return {"fn": _fingerprint_value(node.fn, strict)}
    if not strict:
        return {}
    raise ValueError(f"derive cannot fingerprint node type {type(node).__name__}")


def _fingerprint_node(node: Node, strict: bool = True) -> list[object]:
    return [
        type(node).__name__,
        _node_params(node, strict),
        [_fingerprint_node(c, strict) for c in node.children],
    ]
