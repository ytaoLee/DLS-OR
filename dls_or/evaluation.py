"""Measured self-evaluation using the released DLSORIndex, without external methods."""
from __future__ import annotations

import hashlib
import math
from dataclasses import asdict
import time
from dataclasses import replace

import faiss
import numpy as np

from .core import DLSORConfig, DLSORIndex
from .datasets import Dataset

MODES = ("pure", "eq", "range", "join", "groupby", "orderby")
PROFILE_KEYS = ("route_ms", "fetch_ms", "decrypt_ms", "rerank_ms", "compact_ms", "write_back_ms")


def config_for(data: Dataset, buckets: int = 0, probes: int = 0, seed: int = 42) -> DLSORConfig:
    n = len(data.vectors)
    if n < 16:
        raise ValueError("Evaluation requires at least 16 vectors")
    auto_b = max(2, min(4096, 2 ** int(math.log2(max(2, n // 80)))))
    B = buckets or auto_b
    if B > n:
        raise ValueError("Bucket count cannot exceed vector count")
    groups = int(np.max(data.equality)) + 1
    return DLSORConfig(n_buckets_per_view=B, n_probe_real=probes or min(44, B),
        n_decoy=min(8, B), n_groups=groups, kmeans_iters=8,
        kmeans_train_cap=min(200000, n), seed=seed)


def build_index(data: Dataset, cfg: DLSORConfig) -> DLSORIndex:
    index = DLSORIndex(cfg)
    index.build(data.vectors, data.equality, data.numeric)
    return index


def query_parameters(data: Dataset, qi: int) -> dict:
    groups = int(data.equality.max()) + 1
    span = max(float(np.ptp(data.numeric)), 1.0)
    lo = float(data.numeric.min()) + (0.1 + 0.05 * (qi % 5)) * span
    return {"target_eq": qi % groups, "lo": lo, "hi": lo + 0.4 * span,
        "join_keys": [qi % groups, (qi + 1) % groups]}


def exact_ids(data: Dataset, q: np.ndarray, mode: str, k: int, params: dict,
              live_ids: np.ndarray | None = None) -> np.ndarray:
    """Compute the complete plaintext reference for this vector/predicate workload."""
    ids = np.arange(len(data.vectors), dtype=np.int32) if live_ids is None else np.asarray(live_ids)
    if mode == "eq":
        ids = ids[data.equality[ids] == params["target_eq"]]
    elif mode in {"range", "orderby"}:
        ids = ids[(data.numeric[ids] >= params["lo"]) & (data.numeric[ids] <= params["hi"])]
    elif mode == "join":
        ids = ids[np.isin(data.equality[ids], params["join_keys"])]
    if not len(ids):
        return np.empty(0, dtype=np.int32)
    # Chunk the exact distance computation to avoid a full N x D temporary.
    distances = np.empty(len(ids), dtype=np.float32)
    for start in range(0, len(ids), 8192):
        selected = ids[start:start + 8192]
        distances[start:start + len(selected)] = np.sum((data.vectors[selected] - q) ** 2, axis=1)
    if mode == "groupby":
        chosen = [positions[np.argmin(distances[positions])] for group in np.unique(data.equality[ids])
            for positions in [np.flatnonzero(data.equality[ids] == group)]]
        return ids[np.asarray(chosen[:k])]
    order = np.lexsort((ids, distances))[:k]
    if mode == "orderby":
        order = order[np.lexsort((ids[order], data.numeric[ids[order]]))]
    return ids[order]


def recall(pred: np.ndarray, truth: np.ndarray) -> float:
    return len(set(pred.tolist()) & set(truth.tolist())) / len(truth) if len(truth) else float(len(pred) == 0)


def validate_result(data: Dataset, pred: np.ndarray, mode: str, params: dict) -> None:
    if len(np.unique(pred)) != len(pred) or np.any(pred < 0) or np.any(pred >= len(data.vectors)):
        raise AssertionError("Invalid or duplicate result IDs")
    if mode == "eq" and not np.all(data.equality[pred] == params["target_eq"]):
        raise AssertionError("Equality predicate violated")
    if mode in {"range", "orderby"}:
        if not np.all((data.numeric[pred] >= params["lo"]) & (data.numeric[pred] <= params["hi"])):
            raise AssertionError("Range predicate violated")
    if mode == "join" and not np.all(np.isin(data.equality[pred], params["join_keys"])):
        raise AssertionError("Join predicate violated")
    if mode == "groupby" and len(np.unique(data.equality[pred])) != len(pred):
        raise AssertionError("GROUP BY returned multiple rows per group")
    if mode == "orderby" and not np.all(np.diff(data.numeric[pred]) >= 0):
        raise AssertionError("ORDER BY sequence violated")


def evaluate_modes(index: DLSORIndex, data: Dataset, k: int = 10) -> list[dict]:
    rows = []
    for mode in MODES:
        profiles, recalls, wire, read_write = [], [], [], []
        for qi, q in enumerate(data.queries):
            params = query_parameters(data, qi)
            truth = exact_ids(data, q, mode, k, params)
            pred, _, slots = index.query_sql_ann(q, mode=mode, top_k=k, **params)
            validate_result(data, pred, mode, params)
            if len(slots) != index.cfg.n_probe_real + index.cfg.n_decoy or len(set(slots)) != len(slots):
                raise AssertionError("Fixed-batch shape violated")
            profiles.append(index.last_query_profile_ms.copy())
            recalls.append(recall(pred, truth))
            wire.append(index.last_query_comm_mb)
            read_write.append(index.last_query_read_write_comm_mb)
        row = {"mode": mode, "recall_at_k": round(float(np.mean(recalls)), 6),
            "mean_ms": round(float(np.mean([p["total_ms"] for p in profiles])), 6),
            "read_ciphertext_mib": round(float(np.mean(wire)), 6),
            "read_write_ciphertext_mib": round(float(np.mean(read_write)), 6)}
        row["breakdown_ms"] = {key: round(float(np.mean([p[key] for p in profiles])), 6) for key in PROFILE_KEYS}
        rows.append(row)
    return rows


def evaluate_selectivity(index: DLSORIndex, data: Dataset, k: int = 10) -> list[dict]:
    rows = []
    span = max(float(np.ptp(data.numeric)), 1.0)
    for pct in (5, 10, 20, 40):
        scores, times = [], []
        for qi, q in enumerate(data.queries):
            lo = float(data.numeric.min()) + (qi % 3) * 0.1 * span
            params = {"lo": lo, "hi": lo + span * pct / 100}
            truth = exact_ids(data, q, "range", k, params)
            pred, ms, _ = index.query_hybrid_range_ann(q, params["lo"], params["hi"], top_k=k)
            validate_result(data, pred, "range", params)
            scores.append(recall(pred, truth)); times.append(ms)
        rows.append({"range_width_pct": pct, "recall_at_k": round(float(np.mean(scores)), 6),
            "mean_ms": round(float(np.mean(times)), 6)})
    return rows


def percentiles(values) -> dict:
    values = np.asarray(values, dtype=float)
    if not len(values):
        return {}
    return {f"p{p}": float(np.percentile(values, p)) for p in (50, 95, 99)} | {"max": float(values.max())}


def configuration(data: Dataset, index: DLSORIndex, queries: int, selectivity=None) -> dict:
    return {"N": len(data.vectors), "D": data.vectors.shape[1], "Q": int(queries),
        "B_S": index.cfg.n_buckets_per_view, "B_A": index.cfg.n_buckets_per_view,
        "C": index.cap_c, "n_probe": index.cfg.n_probe_real, "n_decoy": index.cfg.n_decoy,
        "k_re": index.cfg.k_re, "E": index.cfg.epoch_period,
        "selectivity": selectivity, "seed": index.cfg.seed, "all_parameters": asdict(index.cfg)}


def verify_inventory(index: DLSORIndex, live: np.ndarray) -> list[dict]:
    """Count each live ID exactly once per persisted view plus its unflushed delta."""
    expected = set(map(int, live))
    B = index.cfg.n_buckets_per_view
    reports = []
    for view in (0, 1):
        ids = []
        for logical in range(view * B, (view + 1) * B):
            nonce, ciphertext = index.server_store[int(index.slot_map[logical])]
            row, _, _, _ = index._unpack_bucket(index.aesgcm.decrypt(nonce, ciphertext, None))
            ids.extend(int(rid) for rid in row if int(rid) in expected)
        ids.extend(rid for rid, record in index.W.items() if rid in expected
            and not (record.flushed_A if view else record.flushed_S))
        if len(ids) != len(set(ids)) or set(ids) != expected:
            raise AssertionError("A live record was lost or duplicated between a view and W")
        reports.append({"view": "A" if view else "S", "live_records_exactly_once": len(ids)})
    return reports


def evaluate_churn(data: Dataset, cfg: DLSORConfig, k: int = 10) -> list[dict]:
    """Paired fixed-capacity delete+insert churn, with pre-ranking filtering in both arms.

    Lazy retains physical tombstones even at an epoch; it never changes result
    filtering. Both arms merge staged records for the same routed buckets.
    """
    base = build_index(data, cfg)
    rng = np.random.default_rng(cfg.seed + 2718)
    n = len(data.vectors)
    permutation = rng.permutation(n)
    rows = []
    for pct in (0, 10, 25, 40, 50):
        count = n * pct // 100
        deleted = permutation[:count]
        alive = np.setdiff1d(np.arange(n, dtype=np.int32), deleted)
        sources = rng.choice(n, count, replace=False)
        additions = np.ascontiguousarray(data.vectors[sources]
            + rng.normal(0, 0.002, (count, data.vectors.shape[1])), dtype=np.float32)
        extended = Dataset(data.name, np.vstack((data.vectors, additions)), data.queries,
            np.concatenate((data.equality, data.equality[sources])),
            np.concatenate((data.numeric, data.numeric[sources])))
        inserted_ids = np.arange(n, n + count, dtype=np.int32)
        live = np.concatenate((alive, inserted_ids))
        truths = [exact_ids(extended, q, "pure", k, {}, live_ids=live) for q in data.queries]
        reference_hash = hashlib.sha256(live.tobytes()
            + b"".join(truth.tobytes() for truth in truths)).hexdigest()
        for variant, enabled in (("Lazy Deletion", False), ("DLS-OR Micro-Compaction", True)):
            index = base.fork(micro_compaction=enabled, lru_capacity=0)
            delete_ms = [index.delete_record(int(rid)) for rid in deleted]
            insert_total = index.insert_many(inserted_ids, additions,
                extended.equality[n:], extended.numeric[n:])
            def measure():
                scores, times = [], []
                for q, truth in zip(data.queries, truths):
                    pred, ms, _ = index.query_pure_ann(q, top_k=k)
                    if not set(map(int, pred)) <= set(map(int, live)):
                        raise AssertionError("A deleted or unknown record reached the result")
                    scores.append(recall(pred, truth)); times.append(ms)
                return float(np.mean(scores)), times
            before, _ = measure()
            horizon = max(len(data.queries), cfg.epoch_period) + len(data.queries)
            while index.query_count < horizon:
                qi = index.query_count % len(data.queries)
                index.query_sql_ann(data.queries[qi], mode="eq" if index.query_count % 2 else "pure",
                    target_eq=qi % cfg.n_groups)
            after, times = measure()
            state = index.update_summary()
            inventory = verify_inventory(index, live)
            if enabled and cfg.epoch_period and state["pending_records"]:
                raise AssertionError("Epoch left live staged records despite reserved capacity")
            rows.append({"variant": variant, "deleted_pct": pct, "inserted_pct": pct,
                "deleted_count": count, "inserted_count": count, "capacity_C_fixed": index.cap_c,
                "same_live_set_and_truth_sha256": reference_hash, "pre_rank_tombstone_filtering": True,
                "insert_source": "seeded input-row resampling without replacement plus Gaussian sigma=0.002",
                "live_recall_at10_initial": before, "live_recall_at10": after,
                "recall_at_k": after, "mean_ms": float(np.mean(times)),
                "latency_ms": percentiles(times), "delete_mean_ms": float(np.mean(delete_ms)) if delete_ms else 0.0,
                "insert_mean_ms": insert_total / count if count else 0.0,
                "W_backlog": state["pending_records"], "W_peak": state["W_peak"],
                "physical_fill_pct": 100 * state["fill_ratio_physical"], "state": state,
                "two_view_live_inventory": inventory,
                "initial_N": n, "live_N": len(live), "total_record_ids": n + count,
                "config": configuration(data, index, index.query_count, {"deleted_pct": pct, "inserted_pct": pct})})
        assert rows[-2]["same_live_set_and_truth_sha256"] == rows[-1]["same_live_set_and_truth_sha256"]
    return rows


def evaluate_shards(data: Dataset, cfg: DLSORConfig, shard_counts=(1, 2, 4, 8),
                     probe_all: bool = False, k: int = 10) -> list[dict]:
    """Build real encrypted shard indices; query and merge sequentially on this host."""
    X = data.vectors
    rows = []
    truths = [exact_ids(data, q, "pure", k, {}) for q in data.queries]
    for count in shard_counts:
        start_build = time.perf_counter()
        if count == 1:
            assignment = np.zeros(len(X), dtype=np.int32)
            centroids = X.mean(axis=0, keepdims=True)
        else:
            km = faiss.Kmeans(X.shape[1], count, niter=8, verbose=False, seed=cfg.seed)
            km.train(X[:min(len(X), 100000)])
            centroids = km.centroids
            _, assigned = km.index.search(X, 1)
            assignment = assigned[:, 0]
        shards = []
        for shard_id in range(count):
            ids = np.flatnonzero(assignment == shard_id)
            if len(ids) < 2:
                raise ValueError("Too few records in a shard; use more input vectors or fewer shards")
            sub = Dataset(data.name, X[ids], data.queries, data.equality[ids], data.numeric[ids])
            local_b = max(1, min(cfg.n_buckets_per_view // count, max(1, len(ids) // 40)))
            local_cfg = replace(cfg, n_buckets_per_view=local_b,
                n_probe_real=min(cfg.n_probe_real, local_b), n_decoy=min(cfg.n_decoy, local_b),
                k_re=min(cfg.k_re, min(cfg.n_probe_real, local_b) + min(cfg.n_decoy, local_b)))
            shards.append((ids, build_index(sub, local_cfg)))
        build_sec = time.perf_counter() - start_build
        probed = count if probe_all else min(count, 2 if count <= 4 else 3)
        scores, times, communication = [], [], []
        for q, truth in zip(data.queries, truths):
            t0 = time.perf_counter()
            nearest = np.argsort(np.sum((centroids - q) ** 2, axis=1))[:probed]
            global_ids, reconstructed, wire = [], [], 0
            for shard_id in nearest:
                ids, index = shards[int(shard_id)]
                pred, _, _ = index.query_pure_ann(q, top_k=k)
                if not np.array_equal(np.sort(index.slot_map), np.arange(2 * index.cfg.n_buckets_per_view)):
                    raise AssertionError("Shard slot map is not a permutation")
                global_ids.extend(ids[pred].tolist())
                reconstructed.append(index.last_result_vectors)
                wire += index.last_query_read_ciphertext_bytes
            if global_ids:
                merged = np.asarray(global_ids, dtype=np.int32)
                distance = np.sum((np.vstack(reconstructed) - q) ** 2, axis=1)
                pred = merged[np.lexsort((merged, distance))[:k]]
            else:
                pred = np.empty(0, dtype=np.int32)
            times.append((time.perf_counter() - t0) * 1000)
            scores.append(recall(pred, truth)); communication.append(wire)
        rows.append({"shards": count, "probed_shards": probed,
            "recall_at_k": round(float(np.mean(scores)), 6),
            "sequential_query_ms": round(float(np.mean(times)), 6), "build_sec": round(build_sec, 6),
            "read_ciphertext_mib": round(float(np.mean(communication)) / 1024 ** 2, 6),
            "encrypted_pool_bytes": sum(sum(len(nonce) + len(ct) for nonce, ct in idx.server_store.values()) for _, idx in shards)})
    return rows
