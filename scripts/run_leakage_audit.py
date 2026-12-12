#!/usr/bin/env python3
"""Audit owner-generated synthetic DLS-OR traces without external services."""
import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import faiss
import numpy as np

from dls_or import DLSORConfig, DLSORIndex
from dls_or.audit import audit, sample_standard_deviation
from dls_or.datasets import synthetic
from dls_or.evaluation import configuration

MODES = ("pure", "eq", "range", "join")
METRICS = ("H_Red_pct", "InfAcc", "QT_AUC", "SP_AUC", "SP_AUC_cross_epoch",
    "Cache_Shape_AUC", "Cache_Hist_AUC")


def workload(data, labels, name, count, seed):
    rng = np.random.default_rng(seed + 101)
    hot = rng.choice(len(data.vectors), min(256, len(data.vectors)), replace=False)
    weights = np.arange(1, len(hot) + 1, dtype=float) ** -1.2
    weights /= weights.sum()
    groups = int(data.equality.max()) + 1
    rows = []
    for step in range(count):
        if name == "W1_Mixed" and step and rng.random() < 0.25:
            rows.append({**rows[-1], "exact_repeat_requested": True})
            continue
        if name == "W2_NearDup":
            anchor = int(rng.choice(hot[:32]))
        elif name == "W3_Zipf":
            anchor = int(rng.choice(hot, p=weights))
        else:
            anchor = int(rng.integers(len(data.vectors)))
        mode = int(rng.integers(4))
        q = data.vectors[anchor].copy()
        if name == "W2_NearDup":
            scale = max(float(np.linalg.norm(q)), 1.0) / math.sqrt(q.size)
            q += rng.normal(0, 1e-3 * scale, q.shape).astype(np.float32)
        target = int(data.equality[anchor])
        lo = max(0.0, min(850.0, float(data.numeric[anchor]) - 75))
        params = {"target_eq": target, "lo": lo, "hi": lo + 150,
            "join_keys": [target, (target + 1) % groups]}
        signature = hashlib.sha256(q.tobytes() + repr((mode, params)).encode()).hexdigest()
        rows.append({"q": q, "mode": mode, "params": params, "anchor": anchor,
            "semantic_key": f"{anchor}:{mode}", "exact_key": signature,
            "label": int(labels[anchor]), "role": "normal", "exact_repeat_requested": False})
    if name == "W2_NearDup":
        assert len({r["exact_key"] for r in rows}) == count
    return rows


def case(data, base, labels, name, count, epoch, capacity, seed, inserts):
    index = base.fork(epoch_period=epoch, lru_capacity=capacity)
    rows = workload(data, labels, name, count, seed)
    traces = []
    for step, row in enumerate(rows):
        if name == "W1_Mixed" and step == count // 4 and inserts:
            rng = np.random.default_rng(seed + 7001)
            sources = rng.choice(len(data.vectors), inserts, replace=True)
            vectors = np.ascontiguousarray(data.vectors[sources]
                + rng.normal(0, 0.002, (inserts, data.vectors.shape[1])), dtype=np.float32)
            index.insert_many(np.arange(len(data.vectors), len(data.vectors) + inserts),
                vectors, data.equality[sources], data.numeric[sources])
        index.query_sql_ann(row["q"], mode=MODES[row["mode"]], **row["params"])
        traces.append(index.last_trace.copy())
    metrics = audit(traces, rows, seed, 1)
    if name == "W2_NearDup":
        assert metrics["cache_hit_rate"] == 0, "Near-duplicate stream must bypass exact-hash caching"
    wire = index.bucket_plain_bytes + 28
    for trace in traces:
        assert len(trace["read_slots"]) == index.cfg.n_probe_real + index.cfg.n_decoy
        assert len(trace["write_slots"]) == index.cfg.k_re
        assert trace["write_lengths"] == [wire] * index.cfg.k_re
    return {"workload": name, "config": configuration(data, index, count,
            {"eq": "anchor category", "range_width": 150, "numeric_domain": [0, 1000]}),
        "insertions": inserts if name == "W1_Mixed" else 0,
        "insert_authority": "owner-generated background updates; passive observer, no chosen-insert probes",
        "semantic_labels": "eight seeded vector k-means clusters; labels withheld from observer features",
        "zipf_alpha": 1.2 if name == "W3_Zipf" else None,
        "epochs_observed": len(index.epoch_events), "metrics": metrics}


def aggregate(runs):
    result = {}
    keys = sorted({(r["workload"], r["config"]["E"], r["config"]["all_parameters"]["lru_capacity"]) for r in runs})
    for name, epoch, capacity in keys:
        selected = [r for r in runs if r["workload"] == name and r["config"]["E"] == epoch
            and r["config"]["all_parameters"]["lru_capacity"] == capacity]
        summary = {}
        for metric in METRICS:
            values = [r["metrics"][metric] for r in selected if r["metrics"][metric] is not None]
            summary[metric] = {"mean": float(np.mean(values)), "std": sample_standard_deviation(values),
                "valid_seeds": len(values)} if values else None
        result[f"{name}:E={epoch}:LRU={capacity}"] = summary
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true", help="1024 x 32 synthetic data, 640 queries per stream")
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 29, 47])
    parser.add_argument("--epoch-periods", type=int, nargs="+", default=[200])
    parser.add_argument("--lru-capacities", type=int, nargs="+", default=[128])
    parser.add_argument("--n-queries", type=int, default=2400)
    parser.add_argument("--output", type=Path, help="Optional new JSON file; no file is created by default")
    args = parser.parse_args()
    if args.n_queries < 200 or any(e < 1 for e in args.epoch_periods) or any(c < 0 for c in args.lru_capacities):
        parser.error("Queries >= 200, epoch periods > 0 and cache capacities >= 0 are required")
    faiss.omp_set_num_threads(1)
    n, dim, count = (1024, 32, 640) if args.smoke_test else (4096, 64, args.n_queries)
    if count <= max(args.epoch_periods):
        parser.error("Use more queries than every selected epoch period to measure cross-epoch linkage")
    runs = []
    for seed in args.seeds:
        data = synthetic(n=n, dim=dim, n_queries=8, seed=seed)
        km = faiss.Kmeans(dim, 8, niter=6, seed=seed, verbose=False)
        km.train(data.vectors)
        _, assigned = km.index.search(data.vectors, 1)
        labels = assigned[:, 0]
        base = DLSORIndex(DLSORConfig(n_buckets_per_view=32, n_probe_real=4, n_decoy=4,
            k_re=2, kmeans_iters=6, seed=seed))
        base.build(data.vectors, data.equality, data.numeric)
        for name in ("W1_Mixed", "W2_NearDup", "W3_Zipf"):
            for epoch in args.epoch_periods:
                for capacity in args.lru_capacities:
                    runs.append(case(data, base, labels, name, count, epoch, capacity, seed,
                        32 if args.smoke_test else 500))
    summary = aggregate(runs)
    print(f"DLS-OR passive stateful self-audit | synthetic N={n} D={dim} Q={count} | seeds={args.seeds}")
    print("Case                                H-Red%       InfAcc       QT-AUC       SP-within    SP-cross     Cache-Shape  Cache-Hist")
    for key, metrics in summary.items():
        cells = []
        for metric in METRICS:
            value = metrics[metric]
            if value is None:
                cells.append("N/A")
            elif value["std"] is None:
                cells.append(f"{value['mean']:.3f} (std=N/A)")
            else:
                cells.append(f"{value['mean']:.3f}+/-{value['std']:.3f}")
        print(f"{key:<35} " + " ".join(f"{cell:<12}" for cell in cells))
    print("W2 exact-cache hit rate=0; branch AUC=N/A when only misses occur.")
    print("Cache-Shape uses online counts/lengths; Cache-Hist also uses prior physical history and public epoch events.")
    print("Fixed traffic shapes do not imply unlinkable histories; these measured audits are not a privacy proof.")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump({"scope": "local synthetic, passive observer; chronological held-out labels; no network target",
                "std": "sample standard deviation across seeds (ddof=1); undefined with fewer than two seeds", "runs": runs, "summary": summary}, stream,
                indent=2, allow_nan=False)
    print("PASS | all three workloads completed | exit=0")


if __name__ == "__main__":
    main()
