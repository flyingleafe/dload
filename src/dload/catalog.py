"""Small notebook tables. Rendering is bounded and never performs I/O."""

from __future__ import annotations

import operator
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextvars import copy_context
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from html import escape
from itertools import islice
from typing import TYPE_CHECKING, Any, Self

from .config import format_size
from .errors import DloadError

if TYPE_CHECKING:
    from .repo import Repository

Row = dict[str, Any]


@dataclass(frozen=True)
class Predicate:
    name: str
    compare: Callable[[Any, Any], bool]
    value: Any

    def __call__(self, row: Row) -> bool:
        return row.get(self.name) is not None and self.compare(
            row[self.name], self.value
        )


def _in(value: Any, choices: Any) -> bool:
    return value in choices


class Column:
    def __init__(self, name: str):
        self.name = name

    def __gt__(self, value: Any) -> Predicate:
        return Predicate(self.name, operator.gt, value)

    def __ge__(self, value: Any) -> Predicate:
        return Predicate(self.name, operator.ge, value)

    def __lt__(self, value: Any) -> Predicate:
        return Predicate(self.name, operator.lt, value)

    def __le__(self, value: Any) -> Predicate:
        return Predicate(self.name, operator.le, value)

    def isin(self, choices: Iterable[Any]) -> Predicate:
        return Predicate(self.name, _in, frozenset(choices))

    def contains(self, value: Any) -> Predicate:
        """Substring or list membership, e.g. col('entries').contains('audio')."""
        return Predicate(self.name, operator.contains, value)


def col(name: str) -> Column:
    """Build a metadata predicate, e.g. col('duration_s') > 30."""
    return Column(name)


def matches(row: Row, predicates: Sequence[Callable[[Row], bool]], equals: Row) -> bool:
    return all(k in row and row[k] == v for k, v in equals.items()) and all(
        fn(row) for fn in predicates
    )


def _text(value: Any) -> str:
    text = str(value) if value is not None else ""
    return text if len(text) <= 80 else text[:79] + "…"


class Table(Sequence[Row]):
    """Rows are plain dictionaries. Pandas is only needed for to_pandas()."""

    def __init__(self, rows: Iterable[Row], *, coverage: str = ""):
        self._rows = tuple(rows)
        self.coverage = coverage

    def __len__(self) -> int:
        return len(self._rows)

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, str):
            return [r.get(key) for r in self]
        if isinstance(key, slice):
            return type(self)(self._rows[key], coverage=self.coverage)
        return self._rows[key]

    def __iter__(self) -> Iterator[Row]:
        return iter(self._rows)

    def where(self, *predicates: Callable[[Row], bool], **equals: Any) -> Self:
        return type(self)(
            (row for row in self if matches(row, predicates, equals)),
            coverage=self.coverage,
        )

    def to_pandas(self):
        from pandas import DataFrame

        df = DataFrame.from_records(self._rows)
        df.attrs["coverage"] = self.coverage
        return df

    def _display_rows(self) -> Iterator[Row]:
        for row in islice(self, 20):
            leading = ("position", "key")
            yield {k: row[k] for k in leading if k in row} | row

    def _display(self) -> tuple[list[str], list[list[str]]]:
        rows = list(self._display_rows())
        keys = list(dict.fromkeys(k for r in rows for k in r))
        return keys, [[_text(row.get(k)) for k in keys] for row in rows]

    def _caption(self) -> str:
        more = " (first 20 shown)" if len(self) > 20 else ""
        unit = "row" if len(self) == 1 else "rows"
        extra = f" · {self.coverage}" if self.coverage else ""
        return f"{len(self)} {unit}{more}{extra}"

    def __repr__(self) -> str:
        keys, rows = self._display()
        columns = zip(keys, *rows)
        widths = [max(map(len, column)) for column in columns]
        lines = [
            "  ".join(value.ljust(n) for value, n in zip(row, widths)).rstrip()
            for row in [keys, *rows]
        ]
        return "\n".join([self._caption(), *lines])

    def _repr_html_(self) -> str:
        keys, rows = self._display()

        def cells(tag: str, values: list[str]) -> str:
            return "".join(
                f'<{tag} style="text-align:left;padding:4px 8px">{escape(v)}</{tag}>'
                for v in values
            )

        body = "".join(f"<tr>{cells('td', row)}</tr>" for row in rows)
        return (
            '<div style="overflow-x:auto;margin:0.5em 0;font:14px system-ui">'
            '<table style="border-collapse:collapse;white-space:nowrap">'
            f'<caption style="text-align:left;padding:4px 8px">{escape(self._caption())}</caption>'
            f'<thead style="border-bottom:1px solid"><tr>{cells("th", keys)}</tr></thead>'
            f"<tbody>{body}</tbody></table></div>"
        )


class Catalog(Table):
    """One row per selected dataset version, including unavailable pins."""

    def _display_rows(self) -> Iterator[Row]:
        # Keep exact identities and byte counts in the data, not on screen.
        for row in super()._display_rows():
            version, pin = row.get("version"), row.get("pin")
            if version:
                row["version"] = version[:12]
            if pin:
                row["pin"] = "yes" if pin == version else pin[:12]
            if "cached_bytes" in row:
                row.pop("bytes")
                row["cached"] = format_size(row.pop("cached_bytes"))
            yield row

    @classmethod
    def load(
        cls, repo: Repository, scope: str | None, *, details: bool, refresh: bool
    ) -> Self:
        pins = repo.pins()
        if scope is None:
            scope = "pinned" if repo.lock_path.exists() else "remote"
        pairs: list[tuple[str, str | None]]
        if scope == "pinned":
            pairs = sorted(pins.items())
        elif scope == "remote":
            pairs = [(name, None) for name in repo.list_datasets()]
        elif scope == "cached":
            pairs = sorted(
                (p.parent.name, p.stem) for p in repo._manifest_dir.glob("*/*.json")
            )
        else:
            raise ValueError("scope must be pinned, remote or cached")

        def describe(pair: tuple[str, str | None]) -> Row:
            name, version = pair
            row: Row = {"name": name, "version": version, "pin": pins.get(name)}
            if not details:
                return row
            try:
                if version is None:
                    version = repo.latest(name)
                    row["version"] = version
                m = repo.manifest(name, version, refresh=refresh and scope != "cached")
                cached = sum(s.size for s in m.shards if repo.cache.contains(s.digest))
                row.update(
                    layout=m.meta.get("layout"),
                    samples=m.num_samples,
                    shards=len(m.shards),
                    size=format_size(m.total_bytes),
                    bytes=m.total_bytes,
                    cached_bytes=cached,
                    created=m.created,
                    description=m.meta.get("description"),
                )
            except (DloadError, OSError, ValueError) as exc:
                row["error"] = str(exc)
            return row

        if scope == "cached":
            with repo.offline():
                return cls(map(describe, pairs))
        if not details or len(pairs) < 2:
            return cls(map(describe, pairs))
        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = [pool.submit(copy_context().run, describe, p) for p in pairs]
            return cls(f.result() for f in futures)
