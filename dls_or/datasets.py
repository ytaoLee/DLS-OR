"""Small synthetic fixtures and explicit-path research dataset loaders."""
from __future__ import annotations

import math
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Dataset:
    name: str
    vectors: np.ndarray
    queries: np.ndarray
    equality: np.ndarray
    numeric: np.ndarray


def read_fvecs(path: Path, limit: int = 0) -> np.ndarray:
    """Read at most limit rows of the standard little-endian fvecs format."""
    with path.open("rb") as stream:
        header = stream.read(4)
    if len(header) != 4:
        raise ValueError(f"Empty fvecs file: {path}")
    dim = int.from_bytes(header, "little", signed=True)
    if dim <= 0 or path.stat().st_size % (4 * (dim + 1)):
        raise ValueError(f"Invalid fvecs layout: {path}")
    rows = path.stat().st_size // (4 * (dim + 1))
    count = min(rows, limit) if limit else rows
    raw = np.memmap(path, dtype="<i4", mode="r", shape=(rows, dim + 1))[:count]
    if np.any(raw[:, 0] != dim):
        raise ValueError(f"Inconsistent fvecs dimensions: {path}")
    return np.ascontiguousarray(raw[:, 1:].view("<f4"), dtype=np.float32)


def read_vectors(path: Path, limit: int = 0) -> np.ndarray:
    if path.suffix.lower() == ".fvecs":
        return read_fvecs(path, limit)
    if path.suffix.lower() == ".npy":
        values = np.load(path, mmap_mode="r", allow_pickle=False)
        if values.ndim != 2:
            raise ValueError("Vector arrays must have shape (records, dimensions)")
        return np.ascontiguousarray(values[:limit] if limit else values, dtype=np.float32)
    raise ValueError("Expected a .npy or .fvecs vector file")


def synthetic(n: int = 1024, dim: int = 512, n_queries: int = 8, seed: int = 42) -> Dataset:
    rng = np.random.default_rng(seed)
    centers = rng.normal(0, 0.8, (8, dim)).astype(np.float32)
    labels = rng.integers(0, 8, n)
    vectors = np.ascontiguousarray(centers[labels] + rng.normal(0, 0.2, (n, dim)), dtype=np.float32)
    queries = np.ascontiguousarray(vectors[rng.choice(n, n_queries, replace=n_queries > n)]
        + rng.normal(0, 0.01, (n_queries, dim)), dtype=np.float32)
    return Dataset("synthetic", vectors, queries, rng.integers(0, 8, n, dtype=np.uint8),
        rng.integers(0, 1000, n).astype(np.float32))


def load_dataset(name: str, data_root: Path | None, limit: int, n_queries: int,
                 seed: int = 42, vectors_path: Path | None = None,
                 queries_path: Path | None = None, equality_path: Path | None = None,
                 numeric_path: Path | None = None) -> Dataset:
    """Retain the latest evaluation's seeded projection/attribute conventions."""
    if name == "synthetic":
        return synthetic(n=limit or 2048, dim=128, n_queries=n_queries, seed=seed)
    rng = np.random.default_rng(seed)
    if name == "custom":
        if vectors_path is None:
            raise ValueError("--vectors is required for --dataset custom")
        X = read_vectors(vectors_path, limit)
    else:
        if data_root is None:
            raise ValueError("--data-root is required for real datasets")
        if name == "cifar10":
            batches = sorted((data_root / "cifar10").rglob("data_batch_*"))
            if not batches:
                raise FileNotFoundError("Missing cifar10/cifar-10-batches-py/data_batch_1..5")
            chunks, count = [], 0
            for batch in batches:
                with batch.open("rb") as stream:
                    chunks.append(pickle.load(stream, encoding="bytes")[b"data"])
                count += len(chunks[-1])
                if limit and count >= limit:
                    break
            pixels = np.vstack(chunks)
            pixels = pixels[:limit] if limit else pixels
            projection = rng.normal(0, 1 / math.sqrt(128), (pixels.shape[1], 128)).astype(np.float32)
            X = np.ascontiguousarray((pixels.astype(np.float32) / 255) @ projection)
        elif name == "coco_clip":
            X = read_vectors(data_root / "coco_clip/gallery.npy", limit)
        elif name == "sift1m":
            X = read_vectors(data_root / "sift1m/sift_base.fvecs", limit)
            if queries_path is None:
                queries_path = data_root / "sift1m/sift_query.fvecs"
        else:
            raise ValueError(f"Unknown dataset: {name}")
    if queries_path is not None:
        Q = read_vectors(queries_path, n_queries)
    else:
        Q = X[rng.choice(len(X), n_queries, replace=n_queries > len(X))].copy()
    # Synthetic SQL metadata is generated when no attribute files are provided.
    attr_rng = np.random.default_rng(seed)
    equality = np.load(equality_path, allow_pickle=False)[:len(X)] if equality_path else attr_rng.integers(0, 10, len(X), dtype=np.uint8)
    numeric = np.load(numeric_path, allow_pickle=False)[:len(X)] if numeric_path else attr_rng.integers(0, 1000, len(X)).astype(np.float32)
    if len(Q) == 0 or Q.shape[1] != X.shape[1]:
        raise ValueError("Queries must be nonempty and match vector dimensionality")
    return Dataset(name, X, Q, np.asarray(equality), np.asarray(numeric, dtype=np.float32))
