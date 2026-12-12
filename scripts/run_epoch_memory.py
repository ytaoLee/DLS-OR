#!/usr/bin/env python3
"""Measure online/epoch bytes, local latency tails and accounted client memory."""
import argparse
import copy
import json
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
from dls_or.datasets import synthetic
from dls_or.evaluation import configuration, percentiles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true", help="Small corpus; still crosses every actual epoch boundary")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, help="Optional new JSON file; no file is created by default")
    args = parser.parse_args()
    faiss.omp_set_num_threads(1)
    data = synthetic(n=256 if args.smoke_test else 4096, dim=16 if args.smoke_test else 128,
        n_queries=16, seed=args.seed)
    B = 8 if args.smoke_test else 32
    base = DLSORIndex(DLSORConfig(n_buckets_per_view=B, n_probe_real=min(4, B),
        n_decoy=2, k_re=2, kmeans_iters=5, seed=args.seed))
    base.build(data.vectors, data.equality, data.numeric)
    rows = []
    print("DLS-OR epoch/memory | local execution | MiB = 2^20 bytes | each E crosses a real boundary")
    print("E     Q    Download   Writeback  Epoch/E    Total bi   p50      p95      p99      max ms   Client peak MiB")
    for epoch in (200, 500, 1000):
        index = base.fork(epoch_period=epoch)
        rng = np.random.default_rng(args.seed + epoch)
        latencies, online_latencies = [], []
        steady_peak = None
        observed_epoch = 0
        count = epoch + 16
        for qi in range(count):
            q = np.ascontiguousarray(data.queries[qi % len(data.queries)]
                + rng.normal(0, 1e-4, data.queries.shape[1]), dtype=np.float32)
            _, elapsed, _ = index.query_pure_ann(q)
            latencies.append(elapsed)
            if not index.last_trace["epoch_events"]:
                online_latencies.append(elapsed)
            observed_epoch += index.last_query_epoch_bytes
            if qi + 1 == epoch - 1:
                steady_peak = copy.deepcopy(index.client_peak)
        wire = index.bucket_plain_bytes + 28
        download = (index.cfg.n_probe_real + index.cfg.n_decoy) * wire
        writeback = index.cfg.k_re * wire
        requests = index.last_query_request_bytes
        amortized = 2 * index.server_bytes() / epoch
        assert len(index.epoch_events) == 1 and observed_epoch == 2 * index.server_bytes()
        assert index.client_peak["component_maxima"]["decrypt_and_epoch_workspace"] >= index.server_bytes()
        row = {"config": configuration(data, index, count, {"mode": "pure"}),
            "online_read_RTT": 1, "wire_bytes_per_bucket": wire,
            "online_download_MiB": download / 2**20, "online_writeback_MiB": writeback / 2**20,
            "request_MiB": requests / 2**20, "online_bidir_MiB": (download + writeback + requests) / 2**20,
            "epoch_amortized_bidir_MiB": amortized / 2**20,
            "total_amortized_bidir_MiB": (download + writeback + requests + amortized) / 2**20,
            "observed_epoch_bidir_MiB_per_query": observed_epoch / count / 2**20,
            "actual_epoch_events": index.epoch_events, "latency_including_epoch_ms": percentiles(latencies),
            "latency_online_only_ms": percentiles(online_latencies),
            "client_steady_peak_before_first_epoch": steady_peak,
            "client_total_peak_including_epoch": copy.deepcopy(index.client_peak),
            "memory_accounting": index.update_summary()["memory_accounting"]}
        rows.append(row)
        p = row["latency_including_epoch_ms"]
        print(f"{epoch:<5} {count:<4} {row['online_download_MiB']:<10.5f} {row['online_writeback_MiB']:<10.5f} "
            f"{row['epoch_amortized_bidir_MiB']:<10.5f} {row['total_amortized_bidir_MiB']:<10.5f} "
            f"{p['p50']:<8.3f} {p['p95']:<8.3f} {p['p99']:<8.3f} {p['max']:<8.3f} {index.client_peak['total_bytes']/2**20:.5f}")
        for label, peak in (("steady", steady_peak), ("with epoch", index.client_peak)):
            values = ", ".join(f"{key}={value/2**20:.5f}" for key, value in peak["components"].items())
            print(f"  {label} peak (MiB at one common time): {values}")
    print("Accounted owned arrays/payloads/containers + FAISS payload; allocator/runtime/server/fixture/tracing excluded.")
    print("Full client epoch receive buffer is included. These are accounted bytes, not isolated process RSS.")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump({"scope": "single-process synthetic; nonce + tag included; latency includes real epoch work",
                "rows": rows}, stream, indent=2, allow_nan=False)
    print("PASS | E=200/500/1000 maintenance measured | exit=0")


if __name__ == "__main__":
    main()
