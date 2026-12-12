"""DLS-OR dual-view encrypted retrieval reference implementation.

Single-client, in-process reference implementation. Fixed message shapes do
not establish obliviousness of a stateful address history. See the audit script.
"""
from __future__ import annotations

import copy
import hashlib
import math
import os
import random
import struct
import sys
import time
from array import array
from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

import faiss
import numpy as np
from cryptography.hazmat.primitives.ciphers.aead import AESGCM


@dataclass
class DLSORConfig:
    n_buckets_per_view: int = 4096
    cap_factor: float = 1.32
    n_probe_real: int = 44
    n_decoy: int = 8
    gamma_eq: float = 0.85
    gamma_rng: float = 0.35
    n_groups: int = 8
    n_range_bins: int = 16
    kmeans_iters: int = 15
    kmeans_train_cap: int = 200000
    seed: int = 42
    k_re: int = 2
    epoch_period: int = 200
    lru_capacity: int = 128
    micro_compaction: bool = True



def _balanced_assign(X, centroids, cap_c):
    index = faiss.IndexFlatL2(centroids.shape[1])
    index.add(np.ascontiguousarray(centroids, dtype=np.float32))
    _, candidates = index.search(X, min(64, len(centroids)))
    buckets = [[] for _ in range(len(centroids))]
    counts = np.zeros(len(centroids), dtype=np.int32)
    fallback = 0
    for rid, near in enumerate(candidates):
        target = next((int(b) for b in near if counts[int(b)] < cap_c), None)
        if target is None:
            available = np.flatnonzero(counts < cap_c)
            if not len(available):
                raise OverflowError("No bucket capacity remains during build; no records were silently discarded")
            target = int(available[np.argmin(np.sum((centroids[available] - X[rid]) ** 2, axis=1))])
            fallback += 1
        buckets[target].append(rid)
        counts[target] += 1
    if sum(map(len, buckets)) != len(X):
        raise AssertionError("Incomplete balanced assignment")
    return buckets, fallback

class _BucketLayout:
    def __init__(self, cfg: DLSORConfig):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.key = AESGCM.generate_key(bit_length=256)
        self.aesgcm = AESGCM(self.key)

        self.dim: int = 0
        self.n_records: int = 0
        self.cap_c: int = 0
        self.bucket_plain_bytes: int = 0
        self.v_min: Optional[np.ndarray] = None
        self.v_scale: Optional[np.ndarray] = None
        self.r_min_global: float = 0.0
        self.r_max_global: float = 1000.0

        self.centroids_s: Optional[np.ndarray] = None
        self.centroids_a: Optional[np.ndarray] = None
        self.index_s: Optional[faiss.IndexFlatL2] = None
        self.index_a: Optional[faiss.IndexFlatL2] = None

        self.rng_cnt_s: Optional[np.ndarray] = None  # (B, n_range_bins)
        self.eq_cnt_a: Optional[np.ndarray] = None   # (B, n_groups)

        self.slot_map: Optional[np.ndarray] = None
        self.server_store: Dict[int, Tuple[bytes, bytes]] = {}

        self.server_write_buffer: List[Tuple[bytes, bytes]] = []
        self.tombstones: Set[int] = set()
        self.pending_inserts: Dict[int, Tuple[np.ndarray, int, float]] = {}
        self.bucket_pending_ins: Dict[int, List[int]] = {}
        self.build_stats: Dict[str, float] = {}
        self.last_query_read_ciphertext_bytes: int = 0
        self.last_query_write_ciphertext_bytes: int = 0
        self.last_query_comm_mb: float = 0.0
        self.last_query_read_write_comm_mb: float = 0.0

    def _quantize_sq8(self, X: np.ndarray) -> np.ndarray:
        return np.clip(np.round((X - self.v_min) / self.v_scale * 255.0), 0, 255).astype(np.uint8)

    def _dequantize_sq8(self, X_sq8: np.ndarray) -> np.ndarray:
        return (X_sq8.astype(np.float32) / 255.0) * self.v_scale + self.v_min

    def _range_to_bin(self, vals: np.ndarray) -> np.ndarray:
        span = max(self.r_max_global - self.r_min_global, 1e-6)
        return np.clip(((vals - self.r_min_global) / span * self.cfg.n_range_bins).astype(np.int32), 0, self.cfg.n_range_bins - 1)

    def _pack_bucket(
        self, ids: np.ndarray, sq8_vecs: np.ndarray, eq_vals: np.ndarray, rng_vals: np.ndarray
    ) -> bytes:
        buf = bytearray(self.bucket_plain_bytes)
        n_real = len(ids)
        if n_real > self.cap_c:
            raise ValueError("Bucket capacity exceeded; excess records must remain staged")
        buf[0:4] = n_real.to_bytes(4, "little")
        if n_real > 0:
            buf[4:4 + n_real * 4] = ids[:n_real].astype(np.int32).tobytes()
            off_v = 4 + self.cap_c * 4
            buf[off_v:off_v + n_real * self.dim] = sq8_vecs[:n_real].astype(np.uint8).tobytes()
            off_eq = off_v + self.cap_c * self.dim
            buf[off_eq:off_eq + n_real] = eq_vals[:n_real].astype(np.uint8).tobytes()
            off_rg = off_eq + self.cap_c
            buf[off_rg:off_rg + n_real * 4] = rng_vals[:n_real].astype(np.float32).tobytes()
        return bytes(buf)

    def _unpack_bucket(self, pt: bytes) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n_real = int.from_bytes(pt[0:4], "little")
        if n_real == 0:
            return (
                np.empty(0, dtype=np.int32),
                np.empty((0, self.dim), dtype=np.uint8),
                np.empty(0, dtype=np.uint8),
                np.empty(0, dtype=np.float32),
            )
        ids_arr = np.frombuffer(pt, dtype=np.int32, count=n_real, offset=4).copy()
        off_v = 4 + self.cap_c * 4
        sq8_arr = np.frombuffer(pt, dtype=np.uint8, count=n_real * self.dim, offset=off_v).reshape(n_real, self.dim).copy()
        off_eq = off_v + self.cap_c * self.dim
        eq_arr = np.frombuffer(pt, dtype=np.uint8, count=n_real, offset=off_eq).copy()
        off_rg = off_eq + self.cap_c
        rg_arr = np.frombuffer(pt, dtype=np.float32, count=n_real, offset=off_rg).copy()
        return ids_arr, sq8_arr, eq_arr, rg_arr

    def build(self, X: np.ndarray, attr_eq: np.ndarray, attr_range: np.ndarray) -> dict:
        t_start = time.perf_counter()
        X = np.ascontiguousarray(X, dtype=np.float32)
        attr_eq = np.ascontiguousarray(attr_eq, dtype=np.uint8)
        attr_range = np.ascontiguousarray(attr_range, dtype=np.float32)

        self.n_records, self.dim = X.shape
        self.record_bucket_s = np.full(max(128, 2 * self.n_records), -1, dtype=np.int32)
        self.record_bucket_a = np.full(max(128, 2 * self.n_records), -1, dtype=np.int32)
        self.r_min_global = float(attr_range.min())
        self.r_max_global = float(attr_range.max())
        B = self.cfg.n_buckets_per_view
        self.cap_c = int(math.ceil((self.n_records / B) * self.cfg.cap_factor)) + 4
        rec_bytes = 4 + self.dim + 1 + 4
        self.bucket_plain_bytes = 4 + self.cap_c * rec_bytes

        self.v_min = X.min(axis=0)
        self.v_scale = np.maximum(X.max(axis=0) - self.v_min, 1e-6)
        X_sq8 = self._quantize_sq8(X)

        train_n = min(self.n_records, self.cfg.kmeans_train_cap)
        train_idx = self.rng.choice(self.n_records, size=train_n, replace=False)

        # --- View-S: Semantic-Range Balanced Partition ---
        ts0 = time.perf_counter()
        km_s = faiss.Kmeans(d=self.dim, k=B, niter=self.cfg.kmeans_iters, verbose=False, seed=self.cfg.seed)
        km_s.cp.min_points_per_centroid = 1
        km_s.train(X[train_idx])
        self.centroids_s = np.ascontiguousarray(km_s.centroids, dtype=np.float32)
        buckets_s, fb_s = _balanced_assign(X, self.centroids_s, self.cap_c)
        self.index_s = faiss.IndexFlatL2(self.dim)
        self.index_s.add(self.centroids_s)

        self.rng_cnt_s = np.zeros((B, self.cfg.n_range_bins), dtype=np.int32)
        all_bins = self._range_to_bin(attr_range)
        for b_id, ids in enumerate(buckets_s):
            if ids:
                self.rng_cnt_s[b_id] = np.bincount(all_bins[ids], minlength=self.cfg.n_range_bins)
        t_view_s = time.perf_counter() - ts0

        # --- View-A: Attribute-Stratified Joint Balanced Partition ---
        ta0 = time.perf_counter()
        mean_norm = float(np.mean(np.linalg.norm(X[:min(10000, self.n_records)], axis=1)))
        G = self.cfg.n_groups
        X_joint = np.empty((self.n_records, self.dim + G + 1), dtype=np.float32)
        X_joint[:, :self.dim] = X
        X_joint[:, self.dim:self.dim + G] = 0.0
        col_idx = self.dim + attr_eq.astype(np.int32)  # Safe int32 indexing
        X_joint[np.arange(self.n_records, dtype=np.int32), col_idx] = self.cfg.gamma_eq * mean_norm
        r_span = max(self.r_max_global - self.r_min_global, 1.0)
        X_joint[:, self.dim + G] = (self.cfg.gamma_rng * mean_norm) * ((attr_range - self.r_min_global) / r_span)

        km_a = faiss.Kmeans(d=X_joint.shape[1], k=B, niter=self.cfg.kmeans_iters, verbose=False, seed=self.cfg.seed + 1)
        km_a.cp.min_points_per_centroid = 1
        km_a.train(X_joint[train_idx])
        centroids_joint = km_a.centroids
        self.centroids_joint_a = np.ascontiguousarray(centroids_joint, dtype=np.float32)
        self.centroids_a = np.ascontiguousarray(centroids_joint[:, :self.dim], dtype=np.float32)
        buckets_a, fb_a = _balanced_assign(X_joint, centroids_joint, self.cap_c)
        del X_joint
        self.index_a = faiss.IndexFlatL2(self.dim)
        self.index_a.add(self.centroids_a)

        self.eq_cnt_a = np.zeros((B, G), dtype=np.int32)
        for b_id, ids in enumerate(buckets_a):
            if ids:
                self.eq_cnt_a[b_id] = np.bincount(attr_eq[ids], minlength=G)
        t_view_a = time.perf_counter() - ta0

        # --- Unified AES-256-GCM Encrypted Shuffled Slot Pool ---
        te0 = time.perf_counter()
        total_buckets = 2 * B
        self.slot_map = np.arange(total_buckets, dtype=np.int32)
        self.transport_rng.shuffle(self.slot_map)
        self.server_store.clear()

        for b_id in range(B):
            ids = np.array(buckets_s[b_id], dtype=np.int32)
            self.record_bucket_s[ids] = b_id
            pt = self._pack_bucket(ids, X_sq8[ids], attr_eq[ids], attr_range[ids]) if len(ids) > 0 else bytes(self.bucket_plain_bytes)
            nn = os.urandom(12)
            self.server_store[int(self.slot_map[b_id])] = (nn, self.aesgcm.encrypt(nn, pt, None))

        for b_id in range(B):
            ids = np.array(buckets_a[b_id], dtype=np.int32)
            self.record_bucket_a[ids] = B + b_id
            pt = self._pack_bucket(ids, X_sq8[ids], attr_eq[ids], attr_range[ids]) if len(ids) > 0 else bytes(self.bucket_plain_bytes)
            nn = os.urandom(12)
            self.server_store[int(self.slot_map[B + b_id])] = (nn, self.aesgcm.encrypt(nn, pt, None))
        t_enc = time.perf_counter() - te0

        server_mb = (total_buckets * (self.bucket_plain_bytes + 28)) / (1024 ** 2)
        # Layout-only metadata estimate; _Protocol reports actual owned arrays
        client_mb = 0.0  # Replaced by owned metadata accounting after construction.
        self.last_query_read_ciphertext_bytes = 0
        self.last_query_write_ciphertext_bytes = 0
        self.last_query_comm_mb = 0.0
        self.last_query_read_write_comm_mb = 0.0

        self.build_stats = {
            "n_records": int(self.n_records),
            "dim": int(self.dim),
            "buckets_per_view": int(B),
            "total_unified_buckets": int(total_buckets),
            "bucket_cap_C": int(self.cap_c),
            "fallback_view_s": int(fb_s),
            "fallback_view_a": int(fb_a),
            "build_view_s_sec": round(t_view_s, 2),
            "build_view_a_sec": round(t_view_a, 2),
            "build_aesgcm_sec": round(t_enc, 2),
            "build_total_sec": round(time.perf_counter() - t_start, 2),
            "server_store_mb": round(server_mb, 2),
            "client_meta_mb": round(client_mb, 3),
            "comm_mb_per_query": 0.0,  # Filled from actual ciphertexts after each query.
            "comm_read_write_mb_per_query": 0.0,
        }
        return self.build_stats


@dataclass(slots=True)
class PendingInsert:
    rec_id: int
    vector: np.ndarray
    equality: int
    numeric: float
    bucket_S: int
    bucket_A: int
    flushed_S: bool
    flushed_A: bool
    accepted_step: int
    accepted_time: float
    accounted_bytes: int = 0


class _Protocol:
    def __init__(self, cfg):
        B = cfg.n_buckets_per_view
        if B < 1 or not 1 <= cfg.n_probe_real <= B:
            raise ValueError("Require 1 <= n_probe_real <= buckets per view")
        if cfg.n_decoy < 0 or cfg.n_probe_real + cfg.n_decoy > 2 * B:
            raise ValueError("Fixed batch exceeds unified pool")
        if not 1 <= cfg.k_re <= cfg.n_probe_real + cfg.n_decoy:
            raise ValueError("k_re must fit in the fixed batch")
        if cfg.epoch_period < 0 or cfg.lru_capacity < 0 or cfg.cap_factor < 1:
            raise ValueError("Invalid epoch/cache/capacity configuration")
        if not 1 <= cfg.n_groups <= 256 or cfg.n_range_bins != 16:
            raise ValueError("Use 1..256 equality groups and exactly 16 range bins")
        super().__init__(cfg)
        self._reset_state()

    def _reset_state(self):
        self.transport_rng = random.SystemRandom()
        self.query_count = 0
        self._current_step = 0
        self.epoch_id = 0
        self.cache = OrderedDict()
        self.W = {}
        self.pending_inserts = self.W
        self.bucket_pending_ins = {}
        self.server_write_buffer = {}
        self.tombstones = set()
        self._delete_acks = {}
        self._delete_journal = {}
        self._w_payload_bytes = 0
        self._t_payload_bytes = 0
        self._cache_bytes = 0
        self._queue_bytes = 0
        self.W_peak = 0
        self.T_peak = 0
        self.overflow_events = 0
        self.global_fallback_events = 0
        self.quantizer_clipped_coordinates = 0
        self.inserted_coordinates = 0
        self.completed_updates = 0
        self.cancelled_updates = 0
        self.completion_steps = array("i")
        self.completion_ms = array("d")
        self.delete_completion_steps = array("i")
        self.delete_completion_ms = array("d")
        self.epoch_events = []
        self.last_trace = {}
        self.last_query_profile_ms = {}
        self.last_result_vectors = np.empty((0, getattr(self, "dim", 0)), dtype=np.float32)
        self.last_query_download_bytes = 0
        self.last_query_writeback_bytes = 0
        self.last_query_request_bytes = 0
        self.last_query_epoch_bytes = 0
        self._metadata_bytes = 0
        self.client_peak = {"total_bytes": 0, "components": {}, "component_maxima": {}}

    def build(self, X, attr_eq, attr_range):
        X = np.ascontiguousarray(X, dtype=np.float32)
        eq = np.asarray(attr_eq)
        ranges = np.asarray(attr_range)
        if X.ndim != 2 or len(X) < self.cfg.n_buckets_per_view or X.shape[1] < 1:
            raise ValueError("Insufficient vectors for the requested buckets")
        if eq.shape != (len(X),) or ranges.shape != (len(X),):
            raise ValueError("One equality/range attribute is required per vector")
        if not np.isfinite(X).all() or not np.isfinite(ranges).all():
            raise ValueError("Vectors and numeric attributes must be finite")
        if not np.isfinite(eq).all() or np.any(eq != np.floor(eq)) or np.any(eq < 0) or np.any(eq >= self.cfg.n_groups):
            raise ValueError("Equality keys must be integers in [0, n_groups)")
        if self.cfg.kmeans_train_cap < self.cfg.n_buckets_per_view or self.cfg.kmeans_iters < 1:
            raise ValueError("K-means training capacity/iterations are too small")
        self._reset_state()
        stats = super().build(X, eq, ranges)
        self._counts = np.concatenate((self.rng_cnt_s.sum(axis=1), self.eq_cnt_a.sum(axis=1))).astype(np.int32)
        self._live_reserved = self._counts.copy()
        self.pending_range_hist = np.zeros_like(self.rng_cnt_s)
        self.pending_eq_hist = np.zeros_like(self.eq_cnt_a)
        self.joint_index_a = faiss.IndexFlatL2(self.centroids_joint_a.shape[1])
        self.joint_index_a.add(self.centroids_joint_a)
        self._mean_norm = float(np.mean(np.linalg.norm(X[:min(10000, len(X))], axis=1)))
        self._max_record_id = len(X) - 1
        self.active_records = len(X)
        self._refresh_metadata_bytes()
        self._memory_sample(0)
        stats.update({"protocol_version": "2", "k_re": self.cfg.k_re,
            "epoch_period": self.cfg.epoch_period, "lru_capacity": self.cfg.lru_capacity,
            "client_meta_mb": self._metadata_bytes / 2 ** 20,
            "wire_bytes_per_bucket": self.bucket_plain_bytes + 28,
            "server_store_bytes": self.server_bytes(), "communication_scope": "nonce + GCM ciphertext; request slot IDs separate"})
        return stats

    def fork(self, *, micro_compaction=None, epoch_period=None, lru_capacity=None):
        """Fork an initial built state; immutable ciphertexts/centroids are shared."""
        if self.W or self.tombstones or self.query_count:
            raise ValueError("Fork the pristine built state, before queries/updates")
        clone = copy.copy(self)
        clone.cfg = copy.copy(self.cfg)
        if micro_compaction is not None:
            clone.cfg.micro_compaction = bool(micro_compaction)
        if epoch_period is not None:
            clone.cfg.epoch_period = int(epoch_period)
        if lru_capacity is not None:
            clone.cfg.lru_capacity = int(lru_capacity)
        clone._reset_state()
        clone.server_store = self.server_store.copy()
        clone.slot_map = self.slot_map.copy()
        clone.build_stats = self.build_stats.copy()
        for name in ("rng_cnt_s", "eq_cnt_a", "pending_range_hist", "pending_eq_hist",
                     "_counts", "_live_reserved", "record_bucket_s", "record_bucket_a"):
            setattr(clone, name, getattr(self, name).copy())
        clone._max_record_id = self.n_records - 1
        clone.active_records = self.n_records
        clone._refresh_metadata_bytes()
        clone._memory_sample(0)
        return clone

    def _pack_bucket(self, ids, vectors, eq, ranges):
        if len(ids) > self.cap_c:
            raise ValueError("Packing past bucket capacity would silently drop records")
        return super()._pack_bucket(ids, vectors, eq, ranges)

    def server_bytes(self):
        return 2 * self.cfg.n_buckets_per_view * (self.bucket_plain_bytes + 28)

    def _refresh_metadata_bytes(self):
        names = ("centroids_s", "centroids_a", "centroids_joint_a", "slot_map", "rng_cnt_s",
            "eq_cnt_a", "pending_range_hist", "pending_eq_hist", "_counts", "_live_reserved",
            "record_bucket_s", "record_bucket_a", "v_min", "v_scale")
        self._metadata_bytes = sum(getattr(self, name).nbytes + 128 for name in names)
        self._metadata_bytes += sum(idx.ntotal * idx.d * 4 for idx in (self.index_s, self.index_a, self.joint_index_a))

    def _memory_sample(self, workspace_bytes=0):
        components = {
            "static_routing_and_location_metadata": self._metadata_bytes,
            "write_buffer_W": self._w_payload_bytes + self._queue_bytes + sys.getsizeof(self.W)
                + sys.getsizeof(self.bucket_pending_ins) + sys.getsizeof(self.server_write_buffer),
            "tombstones_T": self._t_payload_bytes + sys.getsizeof(self.tombstones)
                + sys.getsizeof(self._delete_acks) + sys.getsizeof(self._delete_journal),
            "lru_cache_C": self._cache_bytes + sys.getsizeof(self.cache),
            "decrypt_and_epoch_workspace": int(workspace_bytes),
        }
        total = sum(components.values())
        maxima = self.client_peak["component_maxima"]
        for key, value in components.items():
            maxima[key] = max(maxima.get(key, 0), value)
        if total >= self.client_peak["total_bytes"]:
            self.client_peak.update(total_bytes=total, components=components)
        self.W_peak = max(self.W_peak, len(self.W))
        self.T_peak = max(self.T_peak, len(self.tombstones))

    def _ensure_record_capacity(self, rid):
        if rid < len(self.record_bucket_s):
            return
        length = max(rid + 1, 2 * len(self.record_bucket_s))
        for name in ("record_bucket_s", "record_bucket_a"):
            old = getattr(self, name)
            expanded = np.full(length, -1, dtype=np.int32)
            expanded[:len(old)] = old
            setattr(self, name, expanded)
        self._refresh_metadata_bytes()

    def _joint_vector(self, vec, eq, numeric):
        result = np.zeros(self.dim + self.cfg.n_groups + 1, dtype=np.float32)
        result[:self.dim] = vec
        result[self.dim + int(eq)] = self.cfg.gamma_eq * self._mean_norm
        result[-1] = self.cfg.gamma_rng * self._mean_norm * ((numeric - self.r_min_global)
            / max(self.r_max_global - self.r_min_global, 1.0))
        return result

    def _choose_insert_bucket(self, vector, candidates, view):
        B = self.cfg.n_buckets_per_view
        offset = B if view else 0
        for bucket in candidates:
            bucket = int(bucket)
            if self._live_reserved[offset + bucket] < self.cap_c:
                return offset + bucket
        available = np.flatnonzero(self._live_reserved[offset:offset + B] < self.cap_c)
        if len(available):
            centers = self.centroids_joint_a if view else self.centroids_s
            chosen = available[np.argmin(np.sum((centers[available] - vector) ** 2, axis=1))]
            self.global_fallback_events += 1
            return offset + int(chosen)
        # No physical space is invented. The record stays in W and remains a routed candidate.
        self.overflow_events += 1
        return offset + int(candidates[0])

    def _queue_append(self, bucket, rid):
        values = self.bucket_pending_ins.get(bucket)
        if values is None:
            values = []
            self.bucket_pending_ins[bucket] = values
            self._queue_bytes += sys.getsizeof(values)
        before = sys.getsizeof(values)
        values.append(rid)
        self._queue_bytes += sys.getsizeof(values) - before

    def _stage_insert(self, rid, vector, quantized, eq, numeric, candidates_s, candidates_a, joint):
        if rid <= self._max_record_id or not 0 <= rid < 2 ** 31:
            raise ValueError("Insertion IDs must be fresh monotonically increasing int32 IDs")
        self._ensure_record_capacity(rid)
        bucket_s = self._choose_insert_bucket(vector, candidates_s, 0)
        bucket_a = self._choose_insert_bucket(joint, candidates_a, 1)
        self._max_record_id = rid
        record = PendingInsert(rid, quantized.copy(), int(eq), float(numeric), bucket_s,
            bucket_a, False, False, self.query_count, time.perf_counter())
        payload = b"I" + struct.pack("<iBf", rid, int(eq), float(numeric)) + record.vector.tobytes()
        nonce = os.urandom(12)
        ciphertext = self.aesgcm.encrypt(nonce, payload, None)
        record.accounted_bytes = (sys.getsizeof(record) + sys.getsizeof(record.vector)
            + sys.getsizeof(ciphertext) + sys.getsizeof(nonce) + sys.getsizeof(rid) + 64)
        self.W[rid] = record
        self.server_write_buffer[rid] = (nonce, ciphertext)
        self._w_payload_bytes += record.accounted_bytes
        self.record_bucket_s[rid] = bucket_s
        self.record_bucket_a[rid] = bucket_a
        self._live_reserved[bucket_s] += 1
        self._live_reserved[bucket_a] += 1
        self._queue_append(bucket_s, rid)
        self._queue_append(bucket_a, rid)
        bin_id = int(self._range_to_bin(np.asarray([numeric], dtype=np.float32))[0])
        self.pending_range_hist[bucket_s, bin_id] += 1
        self.pending_eq_hist[bucket_a - self.cfg.n_buckets_per_view, int(eq)] += 1
        self.active_records += 1
        self._memory_sample(0)

    def insert_record(self, rec_id, vec, eq_val, rng_val):
        start = time.perf_counter()
        vec = np.ascontiguousarray(vec, dtype=np.float32).reshape(-1)
        if vec.shape != (self.dim,) or not np.isfinite(vec).all() or not np.isfinite(rng_val):
            raise ValueError("Invalid inserted vector or numeric attribute")
        if int(eq_val) != eq_val or not 0 <= eq_val < self.cfg.n_groups or int(rec_id) != rec_id:
            raise ValueError("Invalid equality attribute or record ID")
        eq_val, rec_id = int(eq_val), int(rec_id)
        joint = self._joint_vector(vec, eq_val, rng_val)
        _, candidates_s = self.index_s.search(vec.reshape(1, -1), min(64, self.cfg.n_buckets_per_view))
        _, candidates_a = self.joint_index_a.search(joint.reshape(1, -1), min(64, self.cfg.n_buckets_per_view))
        self.quantizer_clipped_coordinates += int(np.count_nonzero((vec < self.v_min) | (vec > self.v_min + self.v_scale)))
        self.inserted_coordinates += self.dim
        self._stage_insert(rec_id, vec, self._quantize_sq8(vec.reshape(1, -1))[0], eq_val, rng_val,
            candidates_s[0], candidates_a[0], joint)
        self.cache.clear(); self._cache_bytes = 0
        return (time.perf_counter() - start) * 1000

    def insert_many(self, rec_ids, vectors, equality, numeric, chunk_size=512):
        """Batch routing preserves the same per-record admission and durability semantics."""
        start = time.perf_counter()
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        equality, numeric = np.asarray(equality), np.asarray(numeric, dtype=np.float32)
        rec_ids = np.asarray(rec_ids)
        if vectors.shape != (len(rec_ids), self.dim) or equality.shape != (len(rec_ids),) or numeric.shape != (len(rec_ids),):
            raise ValueError("Malformed insertion batch")
        if len(rec_ids) and (rec_ids[0] <= self._max_record_id or np.any(np.diff(rec_ids) <= 0)):
            raise ValueError("Batch IDs must be fresh and sorted")
        if np.any(equality < 0) or np.any(equality >= self.cfg.n_groups) or np.any(equality != np.floor(equality)):
            raise ValueError("Invalid equality attributes")
        if not np.isfinite(vectors).all() or not np.isfinite(numeric).all():
            raise ValueError("Nonfinite insertion batch")
        self.cache.clear(); self._cache_bytes = 0
        for offset in range(0, len(rec_ids), chunk_size):
            V = vectors[offset:offset + chunk_size]
            eq = equality[offset:offset + len(V)]
            rg = numeric[offset:offset + len(V)]
            joint = np.vstack([self._joint_vector(v, e, r) for v, e, r in zip(V, eq, rg)])
            quantized = self._quantize_sq8(V)
            _, near_s = self.index_s.search(V, min(64, self.cfg.n_buckets_per_view))
            _, near_a = self.joint_index_a.search(joint, min(64, self.cfg.n_buckets_per_view))
            self.quantizer_clipped_coordinates += int(np.count_nonzero((V < self.v_min) | (V > self.v_min + self.v_scale)))
            self.inserted_coordinates += V.size
            for i in range(len(V)):
                self._stage_insert(int(rec_ids[offset + i]), V[i], quantized[i], int(eq[i]), float(rg[i]), near_s[i], near_a[i], joint[i])
        return (time.perf_counter() - start) * 1000

    def delete_record(self, rec_id):
        start = time.perf_counter()
        rec_id = int(rec_id)
        if not 0 <= rec_id <= self._max_record_id:
            raise ValueError("Unknown record ID")
        if rec_id in self.tombstones:
            return (time.perf_counter() - start) * 1000
        s, a = int(self.record_bucket_s[rec_id]), int(self.record_bucket_a[rec_id])
        if s < 0 or a < 0:
            raise ValueError("Unknown record ID")
        self.tombstones.add(rec_id)
        self._delete_acks[rec_id] = 0
        self._live_reserved[s] -= 1
        self._live_reserved[a] -= 1
        payload = b"D" + struct.pack("<iBf", rec_id, 0, 0.0) + bytes(self.dim)
        nonce = os.urandom(12)
        ct = self.aesgcm.encrypt(nonce, payload, None)
        self._delete_journal[rec_id] = (nonce, ct, self.query_count, time.perf_counter())
        self._t_payload_bytes += sys.getsizeof(rec_id) + sys.getsizeof(nonce) + sys.getsizeof(ct) + 64
        self.active_records -= 1
        self.cache.clear(); self._cache_bytes = 0
        self._memory_sample(0)
        return (time.perf_counter() - start) * 1000

    def _delete_ack(self, rid, view):
        if rid not in self.tombstones:
            return
        self._delete_acks[rid] = self._delete_acks.get(rid, 0) | (1 << view)
        if self._delete_acks[rid] == 3 and rid not in self.W:
            nonce, ct, accepted_step, accepted_time = self._delete_journal.pop(rid)
            self.delete_completion_steps.append(self._current_step - accepted_step)
            self.delete_completion_ms.append((time.perf_counter() - accepted_time) * 1000)
            self._t_payload_bytes -= sys.getsizeof(rid) + sys.getsizeof(nonce) + sys.getsizeof(ct) + 64
            self._delete_acks.pop(rid)
            self.tombstones.remove(rid)
            self.record_bucket_s[rid] = -1
            self.record_bucket_a[rid] = -1

    def _mark_flushed(self, rid, view):
        record = self.W[rid]
        if view == 0:
            if record.flushed_S:
                return
            record.flushed_S = True
            bin_id = int(self._range_to_bin(np.asarray([record.numeric], dtype=np.float32))[0])
            self.pending_range_hist[record.bucket_S, bin_id] -= 1
        else:
            if record.flushed_A:
                return
            record.flushed_A = True
            self.pending_eq_hist[record.bucket_A - self.cfg.n_buckets_per_view, record.equality] -= 1
        if record.flushed_S and record.flushed_A:
            # A live insertion is dequeued only after both authenticated bucket writes are stored.
            self._w_payload_bytes -= record.accounted_bytes
            self.W.pop(rid)
            self.server_write_buffer.pop(rid)
            if rid in self.tombstones:
                self.cancelled_updates += 1
                self._delete_ack(rid, view)
            else:
                self.completed_updates += 1
                self.completion_steps.append(self._current_step - record.accepted_step)
                self.completion_ms.append((time.perf_counter() - record.accepted_time) * 1000)

    def _compact_bucket(self, logical, plaintext):
        ids, vectors, eq, ranges = self._unpack_bucket(plaintext)
        B = self.cfg.n_buckets_per_view
        view = int(logical >= B)
        removed = []
        if self.cfg.micro_compaction and len(ids) and self.tombstones:
            keep = np.asarray([int(rid) not in self.tombstones for rid in ids], dtype=bool)
            removed.extend(int(rid) for rid in ids[~keep])
            ids, vectors, eq, ranges = ids[keep], vectors[keep], eq[keep], ranges[keep]
        available = self.cap_c - len(ids)
        queued = self.bucket_pending_ins.get(logical, [])
        remaining, additions, completions = [], [], []
        for rid in queued:
            record = self.W.get(rid)
            if record is None:
                continue
            if rid in self.tombstones:
                removed.append(rid)
                completions.append(rid)
            elif len(additions) < available:
                additions.append(record)
                completions.append(rid)
            else:
                remaining.append(rid)
        if additions:
            ids = np.concatenate((ids, np.asarray([r.rec_id for r in additions], dtype=np.int32)))
            vectors = np.vstack((vectors, np.vstack([r.vector for r in additions])))
            eq = np.concatenate((eq, np.asarray([r.equality for r in additions], dtype=np.uint8)))
            ranges = np.concatenate((ranges, np.asarray([r.numeric for r in additions], dtype=np.float32)))
        packed = self._pack_bucket(ids, vectors, eq, ranges)
        # Completion flags are committed by the caller only after ciphertext storage succeeds.
        return packed, (logical, ids, eq, ranges, queued, remaining, completions, removed)

    def _commit_bucket_update(self, update):
        logical, ids, eq, ranges, queued, remaining, completions, removed = update
        B = self.cfg.n_buckets_per_view
        self._counts[logical] = len(ids)
        if logical < B:
            self.rng_cnt_s[logical] = np.bincount(self._range_to_bin(ranges), minlength=16)
        else:
            self.eq_cnt_a[logical - B] = np.bincount(eq, minlength=self.cfg.n_groups)
        if queued:
            self._queue_bytes -= sys.getsizeof(queued)
            if remaining:
                self.bucket_pending_ins[logical] = remaining
                self._queue_bytes += sys.getsizeof(remaining)
            else:
                self.bucket_pending_ins.pop(logical, None)
        for rid in removed:
            self._delete_ack(rid, int(logical >= B))
        for rid in completions:
            if rid in self.W:
                self._mark_flushed(rid, int(logical >= B))

    def _oblivious_batch_access(self, real_logical_buckets):
        start = time.perf_counter()
        total = 2 * self.cfg.n_buckets_per_view
        M = self.cfg.n_probe_real + self.cfg.n_decoy
        real = list(dict.fromkeys(int(v) for v in real_logical_buckets))[:self.cfg.n_probe_real]
        if any(v < 0 or v >= total for v in real):
            raise ValueError("Invalid logical bucket")
        chosen = set(real)
        while len(chosen) < M:
            chosen.add(self.transport_rng.randrange(total))
        logicals = list(chosen)
        self.transport_rng.shuffle(logicals)
        slots = [int(self.slot_map[b]) for b in logicals]
        selected_positions = self.transport_rng.sample(range(M), self.cfg.k_re)
        real_set = set(real)
        profile = {"route_ms": (time.perf_counter() - start) * 1000}
        tf = time.perf_counter()
        fetched = [self.server_store[slot] for slot in slots]
        profile["fetch_ms"] = (time.perf_counter() - tf) * 1000
        td = time.perf_counter()
        plaintexts = [self.aesgcm.decrypt(nonce, ct, None) for nonce, ct in fetched]
        profile["decrypt_ms"] = (time.perf_counter() - td) * 1000
        workspace = sum(len(pt) + 33 for pt in plaintexts)
        self._memory_sample(workspace)
        tc = time.perf_counter()
        updates = {}
        for pos in selected_positions:
            if logicals[pos] in real_set:
                plaintexts[pos], update = self._compact_bucket(logicals[pos], plaintexts[pos])
                updates[pos] = update
        profile["compact_ms"] = (time.perf_counter() - tc) * 1000
        tw = time.perf_counter()
        destinations = [slots[pos] for pos in selected_positions]
        self.transport_rng.shuffle(destinations)
        write_nonces = []
        for pos, destination in zip(selected_positions, destinations):
            nonce = os.urandom(12)
            ct = self.aesgcm.encrypt(nonce, plaintexts[pos], None)
            self.server_store[destination] = (nonce, ct)
            self.slot_map[logicals[pos]] = destination
            write_nonces.append(nonce.hex())
        for update in updates.values():
            self._commit_bucket_update(update)
        profile["write_back_ms"] = (time.perf_counter() - tw) * 1000
        decoded = []
        for logical, plaintext in zip(logicals, plaintexts):
            if logical in real_set:
                decoded.append(self._unpack_bucket(plaintext))
        # Unflushed deltas for the routed buckets are candidates, regardless of maintenance selection.
        staged = {}
        for logical in real:
            for rid in self.bucket_pending_ins.get(logical, []):
                record = self.W.get(rid)
                if record is not None and rid not in self.tombstones:
                    staged[rid] = record
        if staged:
            records = list(staged.values())
            decoded.append((np.asarray([r.rec_id for r in records], dtype=np.int32),
                np.vstack([r.vector for r in records]), np.asarray([r.equality for r in records], dtype=np.uint8),
                np.asarray([r.numeric for r in records], dtype=np.float32)))
        workspace += sum(a.nbytes for row in decoded for a in row)
        self._memory_sample(workspace)
        wire = self.bucket_plain_bytes + 28
        self.last_query_download_bytes = M * wire
        self.last_query_writeback_bytes = self.cfg.k_re * wire
        self.last_query_request_bytes = (M + self.cfg.k_re) * 4
        # Alias attributes share the same nonce-inclusive wire accounting.
        self.last_query_read_ciphertext_bytes = self.last_query_download_bytes
        self.last_query_write_ciphertext_bytes = self.last_query_writeback_bytes
        self.last_query_comm_mb = self.last_query_download_bytes / 2 ** 20
        self.last_query_read_write_comm_mb = (self.last_query_download_bytes + self.last_query_writeback_bytes) / 2 ** 20
        self.last_query_profile_ms = profile
        self.last_trace = {"query_step": self.query_count + 1, "epoch_id": self.epoch_id,
            "read_slots": slots, "write_slots": destinations, "download_bytes": self.last_query_download_bytes,
            "writeback_bytes": self.last_query_writeback_bytes, "request_bytes": self.last_query_request_bytes,
            "write_lengths": [wire] * self.cfg.k_re, "write_nonce_hex": write_nonces,
            "online_read_round_trips": 1, "writeback_semantics": "post-fetch one-way upload, completed before local return",
            "epoch_events": []}
        self._last_workspace = workspace
        return decoded, slots

    def _epoch_shuffle(self):
        """Bulk download all ciphertexts before an unlinkable-order fresh-nonce upload."""
        start = time.perf_counter()
        total = 2 * self.cfg.n_buckets_per_view
        wire = self.bucket_plain_bytes + 28
        received = bytearray(total * wire)
        view = memoryview(received)
        for slot in range(total):
            nonce, ct = self.server_store[slot]
            offset = slot * wire
            view[offset:offset + 12] = nonce
            view[offset + 12:offset + wire] = ct
        self._memory_sample(len(received) + 4 * wire)
        new_map = np.asarray(self.transport_rng.sample(range(total), total), dtype=np.int32)
        inverse_new = np.argsort(new_map)
        old_map = self.slot_map.copy()
        new_store = {}
        for destination in range(total):
            logical = int(inverse_new[destination])
            source = int(old_map[logical])
            offset = source * wire
            nonce = bytes(view[offset:offset + 12])
            ct = bytes(view[offset + 12:offset + wire])
            plaintext = self.aesgcm.decrypt(nonce, ct, None)
            plaintext, update = self._compact_bucket(logical, plaintext)
            new_nonce = os.urandom(12)
            new_store[destination] = (new_nonce, self.aesgcm.encrypt(new_nonce, plaintext, None))
            self._commit_bucket_update(update)
        self.server_store = new_store
        self.slot_map = new_map
        self.epoch_id += 1
        event = {"kind": "bulk_full_pool_download_then_fresh_nonce_upload", "epoch_id": self.epoch_id,
            "query_step": self.query_count, "read_slots": list(range(total)), "write_slots": list(range(total)),
            "download_bytes": total * wire, "upload_bytes": total * wire,
            "local_elapsed_ms": (time.perf_counter() - start) * 1000,
            "client_receive_buffer_bytes": len(received), "logical_permutation_not_in_server_trace": True}
        self.epoch_events.append({k: v for k, v in event.items() if k not in {"read_slots", "write_slots"}})
        self.last_trace["epoch_events"].append(event)
        self.last_query_epoch_bytes = 2 * total * wire

    def _rank(self, decoded, q, mode, top_k, target_eq, lo, hi, join_keys):
        rows = [row for row in decoded if len(row[0])]
        if not rows:
            return np.empty(0, dtype=np.int32)
        ids, vectors, eq, numeric = [np.concatenate([row[i] for row in rows]) for i in range(4)]
        _, unique = np.unique(ids, return_index=True)
        ids, vectors, eq, numeric = ids[unique], vectors[unique], eq[unique], numeric[unique]
        alive = np.asarray([int(rid) not in self.tombstones for rid in ids], dtype=bool)
        if mode == "eq":
            alive &= eq == target_eq
        elif mode in {"range", "orderby"}:
            alive &= (numeric >= lo) & (numeric <= hi)
        elif mode == "join":
            alive &= np.isin(eq, join_keys)
        ids, vectors, eq, numeric = ids[alive], vectors[alive], eq[alive], numeric[alive]
        if not len(ids):
            return np.empty(0, dtype=np.int32)
        reconstructed = self._dequantize_sq8(vectors)
        distance = np.sum((reconstructed - q) ** 2, axis=1)
        self._memory_sample(self._last_workspace + reconstructed.nbytes * 2 + vectors.nbytes + ids.nbytes + numeric.nbytes + eq.nbytes)
        if mode == "groupby":
            order = np.asarray([positions[np.argmin(distance[positions])] for group in np.unique(eq)
                for positions in [np.flatnonzero(eq == group)]], dtype=np.int64)[:top_k]
        else:
            order = np.lexsort((ids, distance))[:top_k]
            if mode == "orderby":
                order = order[np.lexsort((ids[order], numeric[order]))]
        self.last_result_vectors = reconstructed[order].copy()
        return ids[order]

    def query_sql_ann(self, q, mode="pure", top_k=10, target_eq=0, lo=0.0, hi=1000.0, join_keys=None):
        if not self.server_store:
            raise RuntimeError("Build the index before querying")
        if mode not in {"pure", "eq", "range", "join", "groupby", "orderby"} or top_k < 1:
            raise ValueError("Unsupported workload or top_k")
        q = np.ascontiguousarray(q, dtype=np.float32).reshape(-1)
        if q.shape != (self.dim,) or not np.isfinite(q).all():
            raise ValueError("Invalid query vector")
        if mode == "eq" and (int(target_eq) != target_eq or not 0 <= target_eq < self.cfg.n_groups):
            raise ValueError("Invalid equality key")
        if mode in {"range", "orderby"} and (not np.isfinite([lo, hi]).all() or lo > hi):
            raise ValueError("Invalid numeric range")
        keys = tuple(sorted(set([int(target_eq)] if join_keys is None else [int(k) for k in join_keys])))
        if any(k < 0 or k >= self.cfg.n_groups for k in keys):
            raise ValueError("Invalid join keys")
        start = time.perf_counter()
        self._current_step = self.query_count + 1
        signature = hashlib.sha256(q.tobytes() + repr((mode, top_k, int(target_eq), float(lo), float(hi), keys)).encode()).digest()
        hit = signature in self.cache
        self.last_result_vectors = np.empty((0, self.dim), dtype=np.float32)
        if hit:
            decoded, slots = self._oblivious_batch_access([])
            entry = self.cache.pop(signature)
            self.cache[signature] = entry
            pred, self.last_result_vectors = entry[0].copy(), entry[1].copy()
            self.last_query_profile_ms["rerank_ms"] = 0.0
        else:
            B, budget = self.cfg.n_buckets_per_view, self.cfg.n_probe_real
            if mode in {"eq", "join"}:
                groups = [int(target_eq)] if mode == "eq" else list(keys)
                counts = self.eq_cnt_a + self.pending_eq_hist
                eligible = np.flatnonzero(counts[:, groups].sum(axis=1) > 0)
                distance = np.sum((self.centroids_a[eligible] - q) ** 2, axis=1)
                chosen = (B + eligible[np.argsort(distance, kind="stable")[:budget]]).tolist()
            else:
                distance = np.sum((self.centroids_s - q) ** 2, axis=1)
                if mode in {"range", "orderby"}:
                    b_lo, b_hi = self._range_to_bin(np.asarray([lo, hi], dtype=np.float32))
                    counts = self.rng_cnt_s + self.pending_range_hist
                    nonempty = counts[:, int(b_lo):int(b_hi) + 1].sum(axis=1) > 0
                    chosen = np.lexsort((distance, ~nonempty))[:budget].tolist()
                else:
                    chosen = np.argsort(distance, kind="stable")[:budget].tolist()
            route_ms = (time.perf_counter() - start) * 1000
            decoded, slots = self._oblivious_batch_access(chosen)
            self.last_query_profile_ms["route_ms"] += route_ms
            tr = time.perf_counter()
            pred = self._rank(decoded, q, mode, top_k, int(target_eq), float(lo), float(hi), keys)
            self.last_query_profile_ms["rerank_ms"] = (time.perf_counter() - tr) * 1000
            if self.cfg.lru_capacity:
                entry = (pred.copy(), self.last_result_vectors.copy())
                self.cache[signature] = entry
                self._cache_bytes += sys.getsizeof(signature) + sum(sys.getsizeof(v) for v in entry) + 56
                while len(self.cache) > self.cfg.lru_capacity:
                    key, old = self.cache.popitem(last=False)
                    self._cache_bytes -= sys.getsizeof(key) + sum(sys.getsizeof(v) for v in old) + 56
        self.query_count += 1
        self.last_query_epoch_bytes = 0
        self.last_trace["cache_hit"] = bool(hit)
        self.last_trace["cache_branch_is_audit_ground_truth"] = True
        if self.cfg.epoch_period and self.query_count % self.cfg.epoch_period == 0:
            self._epoch_shuffle()
        elapsed = (time.perf_counter() - start) * 1000
        self.last_query_profile_ms["total_ms"] = elapsed
        self.last_query_profile_ms["epoch_ms"] = sum(e["local_elapsed_ms"] for e in self.last_trace["epoch_events"])
        self.last_trace["local_client_elapsed_ms_not_a_network_measurement"] = elapsed
        self._memory_sample(0)
        self.build_stats["comm_mb_per_query"] = self.last_query_comm_mb
        self.build_stats["comm_read_write_mb_per_query"] = self.last_query_read_write_comm_mb
        return pred, elapsed, slots

    def query_pure_ann(self, q, top_k=10):
        return self.query_sql_ann(q, "pure", top_k)

    def query_hybrid_eq_ann(self, q, target_eq, top_k=10):
        return self.query_sql_ann(q, "eq", top_k, target_eq=target_eq)

    def query_hybrid_range_ann(self, q, lo, hi, top_k=10):
        return self.query_sql_ann(q, "range", top_k, lo=lo, hi=hi)

    def update_summary(self):
        steps = np.asarray(self.completion_steps)
        milliseconds = np.asarray(self.completion_ms)
        pending_views = {"S": sum(not r.flushed_S for r in self.W.values()),
                         "A": sum(not r.flushed_A for r in self.W.values())}
        def percentiles(values):
            return {f"p{p}": float(np.percentile(values, p)) for p in (50, 95, 99)} | {"max": float(values.max())} if len(values) else None
        return {"completed_both_views": self.completed_updates, "cancelled": self.cancelled_updates,
            "pending_records": len(self.W), "pending_views": pending_views, "W_peak": self.W_peak,
            "T_peak": self.T_peak, "remote_completion_query_steps": percentiles(steps),
            "remote_completion_ms": percentiles(milliseconds), "right_censored_at_query_step": self.query_count,
            "deletions_removed_from_both_views": len(self.delete_completion_steps),
            "deletions_still_pending": len(self.tombstones),
            "delete_remote_completion_query_steps": percentiles(np.asarray(self.delete_completion_steps)),
            "delete_remote_completion_ms": percentiles(np.asarray(self.delete_completion_ms)),
            "overflow_events_retained_not_dropped": self.overflow_events,
            "global_nearest_nonfull_fallbacks": self.global_fallback_events,
            "fill_ratio_physical": float(self._counts.sum() / (len(self._counts) * self.cap_c)),
            "fill_ratio_live_reserved": float(self._live_reserved.sum() / (len(self._live_reserved) * self.cap_c)),
            "client_memory_peak": copy.deepcopy(self.client_peak),
            "memory_accounting": "owned protocol array/payload/container bytes plus FAISS flat-index payload; excludes allocator slack, process runtime, benchmark data/server and instrumentation; full epoch receive buffer included",
            "quantizer_clipped_fraction": self.quantizer_clipped_coordinates / max(1, self.inserted_coordinates)}


class DLSORIndex(_Protocol, _BucketLayout):
    """Encrypted SQL+ANN retrieval with LRU cover traffic and epoch maintenance."""
