# dload — design

Dataset management, storage, caching and streaming for ML training. Single
source of truth is an S3-compatible bucket (Cloudflare R2). Local machines
keep a content-addressed shard cache whose size budget adapts to the
environment (multi-TB scratch → keep everything; 100 GB ephemeral disk →
sliding-window LRU).

## Data model

- **Sample** = string key + named byte fields: `(key, {"audio": b"...", "meta": b"..."})`.
  Fields are opaque bytes; codecs (json/npy/audio) live at the edges.
- **Shard (pack file)** = many samples concatenated into one large object
  (default target 128 MiB) with a msgpack index in the footer. One shard =
  one R2 GET → read-efficient (R2 bills per operation, not egress).
  Shards are content-addressed by sha256 → automatic dedup across versions.
- **Manifest** = JSON document listing shard digests/sizes/sample-counts plus
  user metadata and an optional *recipe* (the original download script,
  preserved verbatim). Manifest digest = sha256 of canonical JSON = the
  dataset **version id**. DVC-style pinning falls out for free.

## Bucket layout

```
datasets/<name>/manifests/<version>.json    # immutable
datasets/<name>/refs/latest                 # text file: current version id
datasets/<name>/derived/<fingerprint>       # text file: version id (derived datasets)
indexes/<name>/<version>/<index>/v<N>.jsonl.gz  # optional metadata, not part of snapshot
shards/<aa>/<digest>                        # content-addressed, shared
```

## Local layout

```
<cache_dir>/shards/<aa>/<digest>            # mirrors bucket, LRU-evicted
<cache_dir>/locks/<aa>/<digest>.lock        # advisory flock: single-flight + pins
<cache_dir>/tmp/<uuid>.tmp                  # in-flight download, atomic-renamed
<cache_dir>/manifests/<name>/<version>.json # verified manifests
<cache_dir>/pack-index/<aa>/<digest>        # checksummed footer cache
<cache_dir>/indexes/<version>/<index>/      # local SQLite metadata
<cache_dir>/trees/<identity>/data/          # explicit materializations
```

Config resolution (first hit wins): env vars (`DLOAD_*`) → `dload.toml` in
cwd or ancestors → `~/.config/dload/config.toml` → defaults. Cache budget:
`"unlimited"`, `"auto"` (half of free disk), or `"50GB"`.

`dload.lock` (TOML, committed to the experiment repo) pins dataset name →
version id; `Repository.dataset(name)` resolves through it when present.

## Inspection and compatibility

`Dataset` keeps its resolved manifest. A `DatasetView` identifies original
ordinals and optional projected fields and annotations; it never claims a
new committed version. Physical indexes map ordinals and keys to field
spans. A codec can interpret descriptors and lightweight headers, or return
a bounded excerpt. Inspection first pins a cached pack, otherwise it reads
the requested ranges. Unlike a whole-pack fetch, a sparse read cannot verify
the entire shard digest. Semantic indexes are independent, versioned,
optional JSON-lines archives, rebuilt into a local SQLite database after
validation. They are never required to stream. `cache.clear()` clears
materialized trees and unpinned shards, not metadata caches. Only payloads
and materialized trees count towards the shard budget.

Existing `DLOADPK1` files, manifest format 1, lockfiles, raw streams and
unaffected version-1 derivation identities remain readable as-is. Old
datasets can be indexed from footers and codec descriptors without publishing
new payloads. The default decoder is raw; only explicitly trusted codecs are
registered. Changed ordering semantics, shared stochastic graphs, view
selections and declared transform revisions enter the fingerprint. Resolve
an old snapshot directly or use `adopt` only after checking equivalence.

## Streaming pipeline

`Dataset.samples()` returns a `Pipeline`; operators (`map`, `filter`,
`shuffle`, `batch`, `take`, `repeat`, and top-level `mix`/`concat`) build a
lazy DAG. `iter(pipeline)`:

1. **Plan** — bind explicit source orders and buffered shuffles. A shuffle
   cannot reorder the input of a prefix, window, scan, batch or pairing.
2. **Feasibility check** — sum the rank's concurrent lane windows per
   cache, capped by each source's physical bytes (or the whole selection
   for `shuffle(full=True)` global random access). If it exceeds the cache
   budget → `InfeasiblePipelineError` at iteration start, not 3 hours in.
3. **Execute** — a background prefetcher downloads shards ahead of the
   consumer (window per source), pinning them in the cache; consumed shards
   are unpinned and become LRU-evictable. Cold start streams immediately;
   warm cache is pure local reads.

Randomness = shard-order shuffle (per epoch, seeded) + a sample-level
shuffle buffer — the standard bounded-memory approach. `mix` draws from
child pipelines with given weights.

Operators are built in three layers: planner-aware nodes that cannot be
stream combinators (`SourceNode`, `ShuffleNode`, plus `RepeatNode`/`MixNode`
for structural reasons); a fundamental core — `TransformNode` (the
universal n-ary `fn(*iters) → iterator` substrate, where `.close()`
propagation is centralized), `from_iterable` (non-shard leaf, invisible to
feasibility, replicated per worker), `random_stream` (randomness as a
stream), and `scan`/`flat_map`/`zip_with`/`select`/`through`; and a derived
layer (`map`, `filter`, `batch`, `window`, `choice`, `maybe`, ...) that is
thin wrappers or pure composition — e.g. `choice` = `select` over an index
stream computed by `zip_with` from `random_stream` and a (possibly
stream-valued) probability.

## Derived datasets

Some pipelines are expensive and shared by many consumers — tokenization,
feature extraction, resampling. `Repository.derive(name, pipeline)`
memoizes the *result* of running a pipeline, not just its inputs: it
commits the pipeline's output as an ordinary dataset version, keyed by a
fingerprint of what produced it, so the second caller — any machine, any
time later — gets the snapshot instead of recomputing it.

Identity is structural, not textual. `Pipeline.fingerprint()` sha256-hashes
a canonical JSON encoding of the source datasets' resolved versions, the
transform DAG shape, each transform function's module + qualname (never
its source), and every explicit parameter including seeds. This is a cache
key, not a proof of Python function purity. Materialization uses epoch zero.
`Recipe` also records named inputs, parameters and external dependencies.
`derive` looks up
`datasets/<name>/derived/<fingerprint>`: present → return that version's
`Dataset` after verifying its manifest; absent → run the pipeline
once, `commit` its samples as a new version of `name`, and publish the ref
pointing at it.

Determinism is a precondition, not a convenience: fingerprinting raises
`ValueError` on anything that can't be assigned a stable identity — an
unseeded `shuffle`/`mix`/`random_stream`/`choice`/`.maybe` (fresh entropy
each run), an unbounded `.repeat()` (never terminates), or a lambda/local
transform (no cross-process identity). Reject first, don't memoize a lie.
A `tag` parameter is mixed into the hash verbatim, for the one case
structure can't see: an implementation change behind an unrenamed function.

On LocalRemote and S3, competing writers create the derivation ref
conditionally and adopt the winning version. This avoids divergent refs,
not duplicate work; a race can leave another historical manifest. Custom
backends without conditional writes require external writer coordination.
Never race destructive maintenance against publication.

A derived dataset is not a separate concept from a committed one — it's a
normal manifest/version/shard set with one extra pointer (the derivation
ref) that lets *discovery* work by recomputing a fingerprint instead of
remembering a version id. `ls`, `gc`, pinning, and the N-GETs streaming
path all apply unmodified.

## Modules

| module        | role |
|---------------|------|
| `errors.py`   | exception hierarchy |
| `codecs.py`   | json/npy/text ↔ bytes helpers |
| `pack.py`     | shard pack format: `PackWriter`, `PackReader` |
| `manifest.py` | `Manifest`/`ShardInfo` dataclasses, canonical JSON, digests |
| `config.py`   | layered config resolution, size parsing |
| `remote.py`   | `Remote` protocol; `S3Remote` (boto3), `LocalRemote` (tests) |
| `cache.py`    | `ShardCache`: content-addressed store, pins, LRU eviction |
| `repo.py`     | `Repository`: commit/list/resolve datasets, lock file; `Dataset` handle |
| `nodes.py`    | node DAG classes: sources, shuffle, mix, `TransformNode` substrate |
| `access.py`, `indexes.py` | sparse physical access and semantic index lifecycle |
| `dataset.py`, `catalog.py`, `files.py` | snapshots, views, tables, file trees |
| `pipeline.py` | `Pipeline` combinator API |
| `planning.py`, `execution.py` | feasibility, source ordering, topology, replay |
| `recipe.py` | explicit recipe dependencies and transform versions |
| `io_policy.py` | offline reads, network budgets and counters |
| `fingerprint.py` | derived-stream identity (fingerprint machinery) |
| `torch.py`    | optional `IterableDataset` adapter with worker sharding |
| `cli.py`      | `dload` CLI (click) |

Concurrency note: one cache directory is safely shared by many processes
(the N-DataLoader-worker case). Pin refcounts and in-flight bookkeeping are
per-process, so both are backed by a per-digest advisory `flock` on
`<cache_dir>/locks/<aa>/<digest>.lock`: an exclusive lock elects one
downloader per shard (without it, N workers missing the same shard start N
downloads — N× egress and no shard installed until the slowest finishes),
and a pin holds a shared lock so another process's LRU eviction cannot
unlink a shard mid-read. The budget itself is still approximate under
concurrency: each process reserves against a directory scan, so K
simultaneous distinct downloads can overshoot by their sizes. Where `flock`
is unavailable the cache degrades to per-process behaviour (duplicate
downloads, benign atomic-rename race).
