"""Optional PyTorch integration. Importing this module requires torch;
the rest of dload stays torch-free.

    from dload.torch import as_iterable_dataset

    loader = torch.utils.data.DataLoader(
        as_iterable_dataset(pipe),
        batch_size=None,        # batch in the pipeline, or here — your call
        num_workers=4,
        persistent_workers=True,
    )
    for epoch in range(n):
        loader.dataset.set_epoch(epoch)   # keeps shuffling deterministic
        for batch in loader: ...

Sharding: every DataLoader worker of every distributed rank receives every
k-th shard of the planned (per-epoch, seeded) shard order, so no shard is
read twice and the union of all workers covers the dataset exactly once per
epoch. The cache budget is shared by all workers on the machine, and
`num_workers × window` must fit it.

Distributed training: rank and world size come from `torch.distributed` once
it is initialized, or from `rank=`/`world_size=` (pass `rank=0, world_size=1`
to give every rank the full data, e.g. for evaluation). Source shuffles need
explicit seeds there. Shards rarely divide evenly, and a rank that runs out
of batches first leaves the others waiting, so set `steps`:

    as_iterable_dataset(pipe, steps=1000)   # exactly 1000 items on each rank

`steps` counts what the pipeline yields: batches if it ends in `.batch(...)`
and the loader has `batch_size=None`.
"""

from __future__ import annotations

import logging
import multiprocessing as mp
import os
from typing import Any

import torch.distributed as dist
import torch.utils.data as tud

from .execution import Execution, Run
from .pipeline import Pipeline

logger = logging.getLogger("dload")


class PipelineDataset(tud.IterableDataset[Any]):
    """A Pipeline as a torch IterableDataset, split across ranks and workers.

    Picklable (spawn-safe) as long as the pipeline's map/filter/collate
    functions are module-level, not lambdas or closures.

    The epoch lives in shared memory: persistent DataLoader workers hold a
    long-lived copy of this object, so a plain attribute set from the main
    process would never reach them and `set_epoch` would silently stop
    reshuffling. Call `set_epoch` *before* starting an epoch's iteration.

    Iterating returns a `dload.Run`, i.e. inside a worker the position can be
    saved. A plain DataLoader does not expose its workers' positions; to
    resume mid-epoch without them, iterate `Pipeline.run` directly.
    """

    def __init__(
        self,
        pipeline: Pipeline,
        *,
        rank: int | None = None,
        world_size: int | None = None,
        lanes: int | None = None,
        steps: int | None = None,
    ) -> None:
        if (rank is None) != (world_size is None):
            raise ValueError("pass rank and world_size together")
        self._pipe = pipeline
        self._place = None if rank is None or world_size is None else (rank, world_size)
        self._lanes = lanes
        self._steps = steps
        rank, world_size = self._place or (0, 1)
        Execution(
            rank=rank, world_size=world_size, lanes=lanes, steps=steps
        )  # validate
        # A lock from the default (fork) context cannot be sent to spawned
        # workers; one from the spawn context reaches forked ones as well.
        self._epoch = mp.get_context("spawn").Value("q", 0)

    def __getstate__(self) -> dict[str, Any]:
        # A spawned worker is not a member of its rank's process group, so
        # the rank must tell it. Before initialization there is nothing to
        # tell: the copy may be on its way to a rank that will find out.
        return {**self.__dict__, "_place": self._place or _process_group()}

    def set_epoch(self, epoch: int) -> None:
        with self._epoch.get_lock():
            self._epoch.value = epoch

    def __iter__(self) -> Run:
        info = tud.get_worker_info()
        worker, num_workers = (info.id, info.num_workers) if info else (0, 1)
        place = self._place or _process_group()
        if place is None:
            place = (0, 1)
            if worker == 0 and int(os.environ.get("WORLD_SIZE") or 1) > 1:
                logger.warning(
                    "WORLD_SIZE is set but torch.distributed is not initialized: "
                    "every rank reads the full dataset. Initialize it first, or "
                    "pass rank= and world_size="
                )
        return self._pipe.run(
            Execution(
                epoch=int(self._epoch.value),
                rank=place[0],
                world_size=place[1],
                num_workers=num_workers,
                worker=worker,
                lanes=self._lanes,
                steps=self._steps,
            )
        )


def _process_group() -> tuple[int, int] | None:
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank(), dist.get_world_size()
    return None


def as_iterable_dataset(
    pipeline: Pipeline,
    *,
    rank: int | None = None,
    world_size: int | None = None,
    lanes: int | None = None,
    steps: int | None = None,
) -> PipelineDataset:
    """Adapt `pipeline` for `torch.utils.data.DataLoader`. See `Execution`
    for `lanes` (order independent of `num_workers`) and `steps` (equal
    length on every rank)."""
    return PipelineDataset(
        pipeline, rank=rank, world_size=world_size, lanes=lanes, steps=steps
    )
