#!/usr/bin/env python3
"""Exercise the released protocol on synthetic data within a 15-second budget."""
import os
import sys
import time
from pathlib import Path

START = time.perf_counter()
sys.dont_write_bytecode = True
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import faiss
import numpy as np
from cryptography.exceptions import InvalidTag

from dls_or import DLSORConfig, DLSORIndex
from dls_or.datasets import synthetic
from dls_or.evaluation import evaluate_modes, evaluate_shards, verify_inventory


class ObservedStore(dict):
    """Record the actual dictionary boundary, independently of client trace fields."""
    def __init__(self, values):
        super().__init__(values)
        self.reads, self.writes = [], []

    def __getitem__(self, slot):
        self.reads.append(slot)
        return super().__getitem__(slot)

    def __setitem__(self, slot, value):
        self.writes.append(slot)
        super().__setitem__(slot, value)


def bucket_ids(index, logical):
    nonce, ct = index.server_store[int(index.slot_map[logical])]
    return index._unpack_bucket(index.aesgcm.decrypt(nonce, ct, None))[0]


def pool_ids(index, view):
    B = index.cfg.n_buckets_per_view
    return [int(rid) for logical in range(view * B, (view + 1) * B) for rid in bucket_ids(index, logical)]


def touch_until(index, logical, predicate):
    for _ in range(128):
        if predicate():
            return
        index._oblivious_batch_access([logical])
    raise AssertionError("Real bucket was never selected for random maintenance")


def check_access_shape():
    data = synthetic(n=256, dim=16, n_queries=1, seed=17)
    cfg = DLSORConfig(n_buckets_per_view=8, n_probe_real=4, n_decoy=2,
        epoch_period=0, kmeans_iters=3)
    index = DLSORIndex(cfg)
    index.build(data.vectors, data.equality, data.numeric)
    index.server_store = ObservedStore(index.server_store)
    write_positions = np.zeros(6, dtype=int)
    real_positions = np.zeros(6, dtype=int)
    nonces = set()
    real = [0, 1, 2, 3]
    for _ in range(96):
        before = index.slot_map.copy()
        index.server_store.reads.clear(); index.server_store.writes.clear()
        index._oblivious_batch_access(real)
        trace = index.last_trace
        assert index.server_store.reads == trace["read_slots"]
        assert index.server_store.writes == trace["write_slots"]
        observed_logicals = np.argsort(before)[trace["read_slots"]]
        real_positions += np.isin(observed_logicals, real)
        for slot in trace["write_slots"]:
            write_positions[trace["read_slots"].index(slot)] += 1
        for nonce in trace["write_nonce_hex"]:
            assert len(bytes.fromhex(nonce)) == 12 and nonce not in nonces
            nonces.add(nonce)
        assert len(trace["write_slots"]) == 2 and len(set(trace["read_slots"])) == 6
        assert np.array_equal(np.sort(index.slot_map), np.arange(16))
    assert np.all(real_positions > 0) and np.all(real_positions < 96), real_positions
    assert np.all(write_positions > 0), write_positions
    first, _, _ = index.query_pure_ann(data.queries[0])
    miss = index.last_trace.copy()
    index.server_store.reads.clear(); index.server_store.writes.clear()
    second, _, _ = index.query_pure_ann(data.queries[0])
    hit = index.last_trace.copy()
    assert not miss["cache_hit"] and hit["cache_hit"] and np.array_equal(first, second)
    for key in ("download_bytes", "writeback_bytes", "request_bytes", "write_lengths", "online_read_round_trips"):
        assert miss[key] == hit[key], key
    assert len(index.server_store.reads) == 6 and len(index.server_store.writes) == 2
    assert hit["read_slots"] == index.server_store.reads and hit["write_slots"] == index.server_store.writes
    wire = index.bucket_plain_bytes + 28
    assert hit["download_bytes"] == index.last_query_read_ciphertext_bytes == 6 * wire
    assert hit["writeback_bytes"] == index.last_query_write_ciphertext_bytes == 2 * wire
    index.insert_record(256, data.vectors[17], 2, 750)
    assert not index.cache
    index.query_pure_ann(data.queries[0])
    assert index.cache
    index.delete_record(17)
    assert not index.cache
    return real_positions.tolist(), write_positions.tolist()


def check_dual_flush_and_range():
    data = synthetic(n=512, dim=16, n_queries=1, seed=85)
    numeric = np.zeros(512, dtype=np.float32); numeric[-1] = 1000
    index = DLSORIndex(DLSORConfig(n_buckets_per_view=8, n_probe_real=1, n_decoy=3,
        epoch_period=0, lru_capacity=0, kmeans_iters=3))
    index.build(data.vectors, data.equality, numeric)
    bin_id = int(index._range_to_bin(np.asarray([750.0], dtype=np.float32))[0])
    assert np.all(index.rng_cnt_s[:, bin_id] == 0)
    q = data.vectors[23]
    index.insert_record(512, q, 2, 750)
    record = index.pending_inserts[512]
    S, A = record.bucket_S, record.bucket_A
    assert not record.flushed_S and not record.flushed_A
    assert index.pending_range_hist[S, bin_id] == 1
    assert 512 in index.query_hybrid_range_ann(q, 700, 800)[0]
    touch_until(index, S, lambda: record.flushed_S)
    assert 512 in index.pending_inserts and record.flushed_S and not record.flushed_A
    assert index.pending_range_hist[S, bin_id] == 0 and index.rng_cnt_s[S, bin_id] == 1
    assert 512 in index.query_hybrid_range_ann(q, 700, 800)[0]
    touch_until(index, A, lambda: 512 not in index.pending_inserts)
    assert record.flushed_A and 512 in pool_ids(index, 0) and 512 in pool_ids(index, 1)
    index.delete_record(512)
    touch_until(index, S, lambda: 512 not in bucket_ids(index, S))
    touch_until(index, A, lambda: 512 not in index.tombstones)
    assert index.rng_cnt_s[S, bin_id] == 0 and not len(index.query_hybrid_range_ann(q, 700, 800)[0])
    for logical in range(8):
        nonce, ct = index.server_store[int(index.slot_map[logical])]
        _, _, _, values = index._unpack_bucket(index.aesgcm.decrypt(nonce, ct, None))
        assert np.array_equal(index.rng_cnt_s[logical], np.bincount(index._range_to_bin(values), minlength=16))


def check_epoch_and_overflow():
    data = synthetic(n=128, dim=16, n_queries=1, seed=7)
    cfg = DLSORConfig(n_buckets_per_view=4, n_probe_real=4, n_decoy=2,
        epoch_period=4, kmeans_iters=3)
    index = DLSORIndex(cfg)
    index.build(data.vectors, data.equality, data.numeric)
    old_nonces = {nonce for nonce, _ in index.server_store.values()}
    index.delete_record(17)
    index.insert_record(128, data.vectors[17], 2, 400)
    record = index.W[128]
    for _ in range(4):
        index.query_pure_ann(data.vectors[0])
    assert not index.W and not index.bucket_pending_ins and not index.tombstones
    assert record.flushed_S and record.flushed_A and index.epoch_id == 1
    assert index.last_query_epoch_bytes == 2 * index.server_bytes()
    assert old_nonces.isdisjoint({nonce for nonce, _ in index.server_store.values()})
    expected = np.asarray(sorted((set(range(128)) - {17}) | {128}), dtype=np.int32)
    verify_inventory(index, expected)
    assert set(index.query_pure_ann(data.vectors[0], top_k=128)[0]) == set(expected)
    assert index.query_pure_ann(data.vectors[17], top_k=1)[0].tolist() == [128]
    assert index.client_peak["component_maxima"]["decrypt_and_epoch_workspace"] >= index.server_bytes()

    stress = DLSORIndex(DLSORConfig(n_buckets_per_view=2, n_probe_real=2, n_decoy=0,
        epoch_period=0, lru_capacity=0, cap_factor=1.0, kmeans_iters=3))
    stress.build(data.vectors, data.equality, data.numeric)
    for i in range(160):
        stress.insert_record(128 + i, data.vectors[0], 0, 50)
    for _ in range(8):
        stress._oblivious_batch_access([0, 1]); stress._oblivious_batch_access([2, 3])
    verify_inventory(stress, np.arange(288))
    assert stress.overflow_events > 0 and stress.W
    assert set(range(128, 288)) <= set(stress.query_pure_ann(data.vectors[0], top_k=288)[0])
    for rid in range(288):
        stress.delete_record(rid)
    assert not len(stress.query_pure_ann(data.vectors[0])[0])
    try:
        DLSORIndex(DLSORConfig(n_buckets_per_view=2, n_probe_real=3))
    except ValueError:
        pass
    else:
        raise AssertionError("Impossible probe count was accepted")


def main():
    faiss.omp_set_num_threads(1)
    data = synthetic(n=1024, dim=512, n_queries=4)
    cfg = DLSORConfig(n_buckets_per_view=16, n_probe_real=16, n_decoy=4,
        cap_factor=1.6, n_groups=8, kmeans_iters=6)
    index = DLSORIndex(cfg)
    started = time.perf_counter()
    index.build(data.vectors, data.equality, data.numeric)
    build_ms = (time.perf_counter() - started) * 1000
    for view in (0, 1):
        ids = pool_ids(index, view)
        assert len(ids) == len(set(ids)) == len(data.vectors)
        assert set(ids) == set(range(len(data.vectors)))
    assert len(index.key) == 32
    assert len({len(ct) for _, ct in index.server_store.values()}) == 1
    nonce, ciphertext = next(iter(index.server_store.values()))
    plaintext = index.aesgcm.decrypt(nonce, ciphertext, None)
    assert len(plaintext) == index.bucket_plain_bytes and len(nonce) == 12
    try:
        index.aesgcm.decrypt(nonce, ciphertext[:-1] + bytes([ciphertext[-1] ^ 1]), None)
    except InvalidTag:
        pass
    else:
        raise AssertionError("AES-GCM accepted an altered authentication tag")
    rows = evaluate_modes(index, data)
    assert all(row["recall_at_k"] >= 0.85 for row in rows), rows
    wire = index.bucket_plain_bytes + 28
    assert index.last_query_read_ciphertext_bytes == 20 * wire
    assert index.last_query_write_ciphertext_bytes == 2 * wire
    real_positions, write_positions = check_access_shape()
    check_dual_flush_and_range()
    check_epoch_and_overflow()
    shard_rows = evaluate_shards(data, cfg, shard_counts=(4,), probe_all=True)
    assert shard_rows[0]["recall_at_k"] >= 0.85
    elapsed = time.perf_counter() - START
    assert elapsed < 15, f"Smoke exceeded 15 seconds: {elapsed:.3f}"
    print("DLS-OR smoke | N=1024 | D=512 | queries/mode=4 | threads=1")
    print(f"Dual-View build: {build_ms:.2f} ms | encrypted buckets: 32 | M=20 | k_re=2")
    print(f"{'SQL+ANN mode':<16} {'Recall@10':>10} {'Mean ms':>10} {'Read MiB':>10}")
    for row in rows:
        print(f"{row['mode']:<16} {row['recall_at_k']:>10.4f} {row['mean_ms']:>10.3f} {row['read_ciphertext_mib']:>10.4f}")
    print("PASS | 512-D int32 attribute indexing; both views; AES-GCM round-trip and tamper rejection")
    print(f"PASS | actual store read order shuffled; real-position coverage={real_positions}")
    print(f"PASS | uniform write-back covers every batch position={write_positions}; fresh 96-bit nonces")
    print("PASS | cache miss/hit identical M/k_re/bytes/RTT; insert/delete invalidate cache; nonce+tag counted")
    print("PASS | dual-view flags retain W until both stored; initially empty range bin updated and cleared")
    print("PASS | actual Epoch boundary drains W, removes tombstones, reencrypts pool; all live IDs recalled")
    print("PASS | full-pool overflow retained and reported; empty result; slot-map permutation")
    print(f"PASS | 4 encrypted shards, global-ID merge, Recall@10={shard_rows[0]['recall_at_k']:.4f}")
    print(f"PASS | elapsed={elapsed:.3f} s (<15 s) | no external data | exit=0")


if __name__ == "__main__":
    main()
