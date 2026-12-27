"""dload — dataset management, storage, caching and streaming for ML training.

Typical usage:

    import dload

    repo = dload.Repository.open()          # from env / dload.toml config
    ds = repo.dataset("librispeech")        # resolves dload.lock / latest

    pipe = (
        ds.samples()
        .shuffle(seed=0)
        .map(my_decode)
        .batch(32)
    )
    for batch in pipe:                      # prefetches, caches, streams
        ...
"""

from . import codecs
from .access import FieldRef, SampleRef, pack_index
from .catalog import Catalog, Table, col
from .codecs import Codec
from .dataset import DatasetView
from .execution import Execution, Run
from .planning import Cardinality, ExecutionPlan, SourcePlan
from .indexes import Index
from .io_policy import OfflineError, ReadBudgetExceeded
from .pack import PackIndex
from .recipe import Recipe, transform
from .config import Config, format_size, parse_size
from .errors import (
    CacheFullError,
    ConfigError,
    DloadError,
    InfeasiblePipelineError,
    IntegrityError,
    NotFoundError,
    PackFormatError,
    RemoteError,
)
from .manifest import Manifest, ShardInfo
from .pipeline import (
    Pipeline,
    PlanReport,
    choice,
    concat,
    from_iterable,
    mix,
    random_stream,
    seeded,
    seeded_rng,
    select,
    zip_streams,
    zip_with,
)
from .pipeline import zip_streams as zip  # noqa: A004 — deliberate: dload.zip
from .repo import Dataset, Repository, shard_key

__version__ = "0.5.0"

__all__ = [
    "Cardinality",
    "Execution",
    "ExecutionPlan",
    "Run",
    "SourcePlan",
    "Catalog",
    "Codec",
    "DatasetView",
    "FieldRef",
    "Index",
    "OfflineError",
    "PackIndex",
    "ReadBudgetExceeded",
    "Recipe",
    "SampleRef",
    "Table",
    "col",
    "pack_index",
    "shard_key",
    "transform",
    "CacheFullError",
    "Config",
    "ConfigError",
    "Dataset",
    "DloadError",
    "InfeasiblePipelineError",
    "IntegrityError",
    "Manifest",
    "NotFoundError",
    "PackFormatError",
    "Pipeline",
    "PlanReport",
    "RemoteError",
    "Repository",
    "ShardInfo",
    "choice",
    "codecs",
    "concat",
    "format_size",
    "from_iterable",
    "mix",
    "parse_size",
    "random_stream",
    "seeded",
    "seeded_rng",
    "select",
    "zip",
    "zip_streams",
    "zip_with",
    "__version__",
]
