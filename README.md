# DLS-OR

**Dynamic Leakage-Suppressed Oblivious Retrieval** is a reference implementation
of encrypted vector retrieval with SQL predicates. It combines a semantic view
(View-S) and an attribute view (View-A) in a unified pool of fixed-capacity
AES-256-GCM encrypted buckets. Each online access randomly shuffles a batch of `M` distinct real/decoy slots,
downloads it in one read RTT, and uniformly samples `k_re` batch positions for
fresh-nonce re-encryption and a permutation of their physical slots. An exact-query
LRU cache uses `M` uniformly random cover reads on a hit and performs the same
`k_re` writes. Insertions and deletions conservatively invalidate the cache.

Dynamic records remain staged until their `(flushed_S, flushed_A)` flags both
confirm encrypted storage. Compaction updates the 16-bin View-S range sketch;
unflushed records contribute a separate routing summary. Every `epoch_period`
queries, the client downloads the full pool before uploading every bucket with a
fresh nonce and a newly sampled uniform permutation. The default settings are
`k_re=2`, `lru_capacity=128`, and `epoch_period=200`.

These mechanisms equalize online message counts and lengths. Stateful physical
address histories can still reveal query relationships; the included audit
measures this separately from message shape.

## Repository

```text
dls_or/
  __init__.py           Public DLSORConfig and DLSORIndex API
  core.py               Dual-View construction, encrypted access, queries, updates
  datasets.py           Synthetic fixtures and explicit-path dataset loaders
  evaluation.py         Paired churn, reference queries, and encrypted shards
  audit.py              Passive metrics on locally generated physical histories
scripts/
  run_smoke.py          Standalone synthetic correctness checks
  run_self_eval.py      Configurable DLS-OR self-evaluation
  run_leakage_audit.py  Stateful mixed, near-duplicate, and Zipf self-audits
  run_epoch_memory.py   Epoch bandwidth, latency tails, and client memory
requirements.txt        Exact tested runtime dependencies
LICENSE                 MIT License
```

## Installation

Tested with Python 3.12 on Windows. From the repository root:

```bash
python -m venv .venv
```

Activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell, or
`source .venv/bin/activate` on Linux/macOS, then install:

```bash
python -m pip install -r requirements.txt
```

NumPy, FAISS CPU, and cryptography support the core protocol. The leakage audit
also uses scikit-learn and SciPy. Exact tested versions are in `requirements.txt`.
Dataset feature extraction is performed separately from this repository.

## One-command smoke test

```bash
python scripts/run_smoke.py
```

The test uses 1,024 synthetic 512-dimensional vectors and requires no external
data, network access, or GPU. It validates both views, int32 joint
attribute indexing, AES-256-GCM round trips and tamper rejection, six query
workloads, the actual shuffled store-read order, uniform partial write-back,
identical cache hit/miss message shapes, and nonce-inclusive byte counters. It
also checks two-view flush completion, a previously empty range bin, a real epoch
boundary, live-ID recovery, overflow retention, and four encrypted shards.
It prints a metric table and exits with code 0 on success. The smoke test checks
a 15-second budget; its full-view probe setting is chosen for correctness checks.

## Self-evaluation

Run the complete evaluation on a synthetic dataset:

```bash
python scripts/run_self_eval.py --dataset synthetic
python scripts/run_self_eval.py --dataset synthetic --smoke-test
```

The self-evaluation runs the released
`DLSORIndex` directly. It reports six local latency components (routing, fetch,
decryption, reranking, compaction, and write-back), range-width sweeps, paired
0%, 10%, 25%, 40%, and 50% delete-plus-equal-insert churn, and 1/2/4/8 independently
encrypted shards. Each churn point starts from the same initial pool with a fixed
bucket capacity. The micro-compaction and lazy-deletion arms use identical fresh
insertions, live IDs and exact ground truth, filter tombstones **before ranking**,
and merge their own unflushed routed records. The report includes live Recall@10,
backlog `|W|`, peak `|W|`, physical Fill%, and remote flush completion steps/time.
The lazy ablation retains physical tombstones during maintenance. Shard candidates
are merged using their decrypted SQ8 reconstructions and global record IDs.

The six query workloads are:

| Mode | Semantics |
| --- | --- |
| `pure` | Nearest vectors by squared Euclidean distance |
| `eq` | Equality predicate followed by ANN |
| `range` | Inclusive numeric range followed by ANN |
| `join` | Equi-join with a client dimension table having unique equality keys |
| `groupby` | Nearest retrieved vector per equality group, up to `top_k` groups |
| `orderby` | Range-filtered ANN top-k, then numeric attribute ascending |

Recall compares returned IDs with the complete plaintext reference for each
workload; GROUP BY uses all requested groups in its reference. The join interface
accepts the unique dimension-table keys as `join_keys`. These are explicit
operators, with no general SQL parser.

Example with prepared datasets:

```bash
python scripts/run_self_eval.py --dataset all --data-root ./data --max-vectors 20000 --n-queries 24
python scripts/run_self_eval.py --dataset sift1m --data-root ./data --max-vectors 0 --buckets 4096 --probes 44
```

Real-data runs default to at most 20,000 vectors; `--max-vectors 0` reads the full
dataset. `--buckets`, `--probes`, `--threads`, `--seed`, `--shards`, and `--output`
control the run; `--k-re`, `--epoch-period`, and `--lru-capacity` configure protocol
maintenance. `--smoke-test` limits an evaluation to 1,024 vectors and four scored
queries per operator; churn still executes a real epoch. All scripts print to the
terminal by default. Optional `--output ./new_result.json` creates a new JSON file
and refuses to overwrite existing results. Evaluation artifacts are not distributed.

## Stateful leakage self-audit

```bash
python scripts/run_leakage_audit.py --smoke-test
python scripts/run_leakage_audit.py --epoch-periods 200 500 1000 --lru-capacities 32 128
```

This self-contained synthetic audit uses three numerical seeds and reports mean
and sample standard deviation (`ddof=1`; undefined for fewer than two seeds).
`W1_Mixed` combines four query operators with
25% requested immediate repeats and owner-generated background inserts (32 in
smoke mode, 500 otherwise). These inserts grant no chosen-insertion probes to the
passive observer. `W2_NearDup` perturbs semantic anchors so all exact query hashes
are distinct; it compares within-epoch and cross-epoch search-pattern AUC.
`W3_Zipf` samples hotspots with exponent 1.2.

The observer uses physical read/write IDs, public counts/lengths, earlier physical
history and epoch markers. A labelled subset from the chronological prefix trains
the classifiers; later queries form the holdout. Client intent and cache labels
are withheld from features. H-Red% is a classifier-specific confusion-information
estimate adjusted using label permutations; InfAcc and QT-AUC measure held-out
inference, and SP-AUC uses a physical-overlap linkage score. Cache Shape AUC uses
online counts/lengths only, whereas Cache Hist AUC includes stateful history.
An AUC with only one observed cache branch is reported as `N/A`. Uniform message
shape alone does not establish full-history indistinguishability, ORAM security,
or forward/backward privacy. Synthetic smoke values are not full-dataset results.

## Epoch bandwidth and client memory

```bash
python scripts/run_epoch_memory.py --smoke-test
python scripts/run_epoch_memory.py
```

Both modes cross an actual epoch boundary for each `E=200/500/1000`. The report
separates online download, `k_re` upload, slot-ID requests, the full-pool amortized
bidirectional cost `2 * server_bytes / E`, and their total. It prints local
p50/p95/p99/max latency including epoch work, plus online-only quantiles in an
optional JSON. Client memory is split into routing/location metadata, `W`, `T`,
LRU cache, and decryption/epoch workspace. The reported total sums components at
one common peak time; individual component maxima are also available in JSON.
Steady pre-epoch and total peaks are separate, and the full-pool receive buffer
is included. The query-only workload leaves `W` and `T` empty apart from their
container storage; mixed-update occupancy is measured by the churn evaluation.

## Dataset preparation

Prepare datasets independently and keep the following layout under the path
supplied to `--data-root`:

```text
data/
  cifar10/cifar-10-batches-py/data_batch_1 ... data_batch_5
  coco_clip/gallery.npy
  sift1m/sift_base.fvecs
  sift1m/sift_query.fvecs
```

- **CIFAR-10:** obtain the Python version from the
  [official dataset page](https://www.cs.toronto.edu/~kriz/cifar.html), and extract
  its five training batches into `data/cifar10/`. The loader scales pixels by
  1/255 and applies the evaluation's seeded Gaussian projection to 128 dimensions.
- **COCO-CLIP:** obtain images from the
  [COCO dataset site](https://cocodataset.org/#download), encode them with a fixed
  [CLIP checkpoint and preprocessing](https://github.com/openai/CLIP), and save a
  float32 `(N, D)` matrix as `data/coco_clip/gallery.npy`. Record the
  checkpoint, image split/order, and normalization used to create the features;
  the loader preserves the supplied features without renormalization.
- **SIFT1M:** obtain the SIFT vectors from the
  [TEXMEX ANN dataset collection](http://corpus-texmex.irisa.fr/), and place the
  base and query `.fvecs` files in `data/sift1m/`. The evaluator recomputes exact
  ground truth for the selected subset and predicates.

As in the self-evaluation setup, equality and numeric SQL attributes are generated
with a fixed seed when no attribute files are provided; they are synthetic
metadata, rather than dataset annotations. CIFAR-10 and COCO queries are sampled
from the supplied vectors unless a separate query file is specified. SIFT1M uses
its query vectors. To evaluate precomputed vectors and your own metadata:

```bash
python scripts/run_self_eval.py --dataset custom --vectors ./data/vectors.npy --queries ./data/queries.npy --equality ./data/equality.npy --numeric ./data/numeric.npy
```

Vector files may be `.npy` or `.fvecs`. Attributes are one-dimensional `.npy`
arrays aligned with the vector rows; equality keys must be integers in
`[0, n_groups)`, with at most 256 groups. Insertions use fresh int32 record IDs.
Represent a record modification by deleting its old ID and inserting a fresh ID.
Inserts outside the training vector bounds are clipped by the SQ8 quantizer.

## Measurement scope

The reference client and server stores run in one process. Latencies measure
local execution; shard queries execute sequentially on one host. They exclude
network RTT and transport serialization. The online protocol has **one read RTT
for `M` buckets, followed by a one-way upload of `k_re` buckets** after decryption;
this is not a measured end-to-end network latency or an acknowledged write RTT.
Epoch download/upload is additional maintenance, reported separately and amortized.

Each bucket payload is `4 + C * (D + 9)` bytes: a count plus int32 IDs, SQ8 vectors,
uint8 equality keys and float32 numeric attributes. **All bucket communication
counters include a 12-byte nonce and
a 16-byte GCM tag**: `bucket_plain_bytes + 28`. Slot-ID requests use separate
4-byte counters; transport framing is excluded. Epoch cost uses the same wire
size in both directions.

Memory values account for owned protocol arrays, payloads and containers plus
FAISS flat-index payloads, including dynamic state and the epoch receive buffer.
They exclude allocator slack, the Python runtime, fixture data, server storage,
and tracing instrumentation. They are not isolated process RSS measurements.
Random seeds fix numerical workloads; keys, nonces, permutations and maintenance
sampling use fresh operating-system randomness.

The SQL predicates are exact over retrieved candidates; ANN recall is approximate
under bucket probing and SQ8 quantization. Full-pool capacity overflow is counted
and retained in `W`, with no silent truncation. An oversubscribed pool cannot
guarantee a zero backlog at an epoch; the smoke test verifies draining with
sufficient reserved capacity. The implementation is single-client and does not
provide crash recovery or distributed durable-storage acknowledgements. The
repository does not ship historical comparison results.

Third-party baseline implementations are excluded from this public repository
because of original copyright and source-availability restrictions. Only the
DLS-OR implementation and its self-contained evaluation utilities are distributed.

## License

MIT; see [LICENSE](LICENSE). Dataset and feature-extractor licenses remain with
their respective providers.
