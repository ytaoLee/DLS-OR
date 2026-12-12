#!/usr/bin/env python3
"""DLS-OR self-evaluation: latency, SQL+ANN, churn, and encrypted shards."""
import argparse
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

sys.dont_write_bytecode = True
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import faiss
import numpy as np

from dls_or.datasets import load_dataset
from dls_or.evaluation import (PROFILE_KEYS, build_index, config_for,
    evaluate_churn, evaluate_modes, evaluate_selectivity, evaluate_shards)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("synthetic", "cifar10", "coco_clip", "sift1m", "custom", "all"), default="synthetic")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--vectors", type=Path, help="Custom .npy or .fvecs matrix")
    parser.add_argument("--queries", type=Path, help="Optional .npy or .fvecs queries")
    parser.add_argument("--equality", type=Path, help="Optional .npy integer equality attributes")
    parser.add_argument("--numeric", type=Path, help="Optional .npy numeric attributes")
    parser.add_argument("--max-vectors", type=int, help="0 reads all vectors; default: 2048 synthetic / 20000 real")
    parser.add_argument("--n-queries", type=int, default=12)
    parser.add_argument("--buckets", type=int, default=0, help="0 chooses a size-dependent bucket count")
    parser.add_argument("--probes", type=int, default=0, help="0 chooses min(44, buckets)")
    parser.add_argument("--shards", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke-test", action="store_true", help="Smaller evaluation: at most 1024 vectors, 4 queries")
    parser.add_argument("--k-re", type=int, default=2)
    parser.add_argument("--epoch-period", type=int, default=200)
    parser.add_argument("--lru-capacity", type=int, default=128)
    parser.add_argument("--output", type=Path, help="Optional new JSON file; existing files are never overwritten")
    args = parser.parse_args()
    if args.threads < 1 or args.n_queries < 1 or (args.max_vectors is not None and args.max_vectors < 0):
        parser.error("Threads and queries must be positive; max-vectors must be nonnegative")
    if args.buckets < 0 or args.probes < 0 or any(count not in (1, 2, 4, 8) for count in args.shards):
        parser.error("Buckets/probes must be nonnegative; shard counts must be 1, 2, 4, or 8")
    faiss.omp_set_num_threads(args.threads)
    start = time.perf_counter()
    names = ["cifar10", "coco_clip", "sift1m"] if args.dataset == "all" else [args.dataset]
    results = {"seed": args.seed, "threads": args.threads,
        "measurement": "local execution; sequential encrypted shards; no simulated network latency",
        "ciphertext_bytes": "12-byte nonce + payload + 16-byte GCM tag; slot-ID requests separate", "datasets": []}
    for name in names:
        limit = args.max_vectors if args.max_vectors is not None else (2048 if name == "synthetic" else 20000)
        n_queries = args.n_queries
        if args.smoke_test:
            limit, n_queries = min(limit or 1024, 1024), min(n_queries, 4)
        data = load_dataset(name, args.data_root, limit, n_queries, args.seed,
            args.vectors, args.queries, args.equality, args.numeric)
        cfg = config_for(data, args.buckets, args.probes, args.seed)
        cfg.k_re, cfg.epoch_period, cfg.lru_capacity = args.k_re, args.epoch_period, args.lru_capacity
        t0 = time.perf_counter()
        index = build_index(data, cfg)
        build_sec = time.perf_counter() - t0
        modes = evaluate_modes(index, data)
        block = {"dataset": name, "vectors": len(data.vectors), "dimensions": data.vectors.shape[1],
            "queries": len(data.queries), "config": asdict(cfg), "build_sec": round(build_sec, 6),
            "client_owned_metadata_bytes": index._metadata_bytes,
            "encrypted_pool_bytes": sum(len(nonce) + len(ct) for nonce, ct in index.server_store.values()),
            "sql_ann": modes, "range_selectivity": evaluate_selectivity(index, data),
            "churn": evaluate_churn(data, cfg), "sharding": evaluate_shards(data, cfg, tuple(args.shards))}
        results["datasets"].append(block)
        print(f"\nDLS-OR self-eval | {name} | N={len(data.vectors)} | D={data.vectors.shape[1]} | build={build_sec:.3f}s")
        print(f"{'Mode':<12} {'Recall@10':>10} {'Mean ms':>10} {'Read MiB':>10}")
        for row in modes:
            print(f"{row['mode']:<12} {row['recall_at_k']:>10.4f} {row['mean_ms']:>10.3f} {row['read_ciphertext_mib']:>10.4f}")
        print("Latency components (mean across modes, ms): " + ", ".join(
            f"{key}={np.mean([row['breakdown_ms'][key] for row in modes]):.3f}" for key in PROFILE_KEYS))
        print("Dynamic operations:")
        for row in block["churn"]:
            print(f"  churn={row['deleted_pct']:2d}% | {row['variant']:<24} | live R@10={row['live_recall_at10']:.4f} "
                f"| W={row['W_backlog']} peak={row['W_peak']} | Fill={row['physical_fill_pct']:.2f}%")
        print("Encrypted shards (sequential local execution):")
        for row in block["sharding"]:
            print(f"  shards={row['shards']} probed={row['probed_shards']} | R@10={row['recall_at_k']:.4f} | {row['sequential_query_ms']:.3f} ms")
    results["elapsed_sec"] = round(time.perf_counter() - start, 6)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(results, indent=2, allow_nan=False) + "\n")
        print(f"Results: {args.output}")
    print(f"\nSelf-eval passed | elapsed={results['elapsed_sec']:.3f}s | exit=0")


if __name__ == "__main__":
    main()
