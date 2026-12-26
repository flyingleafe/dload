"""Explicit dependencies for recipes which aren't stream transformations."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, TypeVar

from .codecs import Codec
from .dataset import Dataset
from .fingerprint import _codec_identity, _fn_identity

F = TypeVar("F", bound=Callable[..., Any])


def transform(*, version: int | str) -> Callable[[F], F]:
    """Declare the implementation revision of a module-level pipeline function."""

    def decorate(fn: F) -> F:
        setattr(fn, "__dload_version__", version)
        return fn

    return decorate


@dataclass(frozen=True)
class Recipe:
    """`build(**inputs, **parameters)` yields keyed items for `codec` or raw samples.

    Dependencies records external identities (weights, calibration tables, etc.),
    not implicitly discovered inputs. Bump version when changing the algorithm.
    """

    build: Callable[..., Iterable[tuple[str, Any]]]
    version: int | str
    inputs: Mapping[str, Dataset] = field(default_factory=dict)
    parameters: Mapping[str, Any] = field(default_factory=dict)
    dependencies: Mapping[str, str] = field(default_factory=dict)
    codec: Codec[Any] | None = None

    def source_versions(self) -> dict[str, str]:
        return {alias: ds.version for alias, ds in self.inputs.items()}

    def spec(self) -> dict[str, Any]:
        if self.inputs.keys() & self.parameters.keys():
            raise ValueError("recipe inputs and parameters must have distinct names")
        return {
            "build": _fn_identity(self.build),
            "version": self.version,
            "inputs": {
                alias: {
                    "name": ds.name,
                    "version": ds.version,
                    "view": ds._selection_id,
                    "decode": codec_id(ds.codec),
                }
                for alias, ds in self.inputs.items()
            },
            "parameters": dict(self.parameters),
            "dependencies": dict(self.dependencies),
            "codec": codec_id(self.codec),
        }

    def fingerprint(self, tag: object = None) -> str:
        return _digest(["recipe-v1", self.spec(), tag])

    def items(self) -> Iterable[tuple[str, Any]]:
        return self.build(**self.inputs, **self.parameters)


def codec_id(codec: Codec[Any] | None) -> object:
    if codec is None:
        return None
    return _codec_identity(codec, codec.layout, strict=True)


def _digest(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()
