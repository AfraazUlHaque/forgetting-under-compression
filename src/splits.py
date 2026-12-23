"""Deterministic, stratified train/validation split of CIFAR-100 (no torch needed)."""
from __future__ import annotations

import hashlib

import numpy as np


def stratified_split(labels: np.ndarray, val_per_class: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Return sorted (train_idx, val_idx); exactly val_per_class images of every class go to val."""
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    val = []
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        if len(idx) <= val_per_class:
            raise ValueError(f"class {c} has only {len(idx)} images")
        val.append(rng.choice(idx, size=val_per_class, replace=False))
    val_idx = np.sort(np.concatenate(val))
    train_mask = np.ones(len(labels), dtype=bool)
    train_mask[val_idx] = False
    return np.flatnonzero(train_mask), val_idx


def drop_class(idx: np.ndarray, labels: np.ndarray, cls: int | None) -> np.ndarray:
    """Remove every index whose label is cls (no-op when cls is None)."""
    if cls is None:
        return idx
    labels = np.asarray(labels)
    return idx[labels[idx] != cls]


def image_hashes(x: np.ndarray) -> np.ndarray:
    """MD5 of every image's raw bytes, used to find byte-identical copies."""
    return np.array([hashlib.md5(img.tobytes()).hexdigest() for img in x])


def drop_hashes(idx: np.ndarray, hashes: np.ndarray, forbidden: set[str]) -> np.ndarray:
    """Remove every index whose image hash is in `forbidden`.

    CIFAR-100 contains byte-identical images across train/test and even across classes
    (e.g. the same photo labelled 'otter' and 'seal'), so label-based filtering alone can
    leak a forgotten class or test images into training.
    """
    return idx[~np.isin(hashes[idx], list(forbidden))]


def split_fingerprint(idx: np.ndarray) -> str:
    """Short hash of an index set, logged so every run can prove it used the same split."""
    return hashlib.sha256(np.asarray(idx, dtype=np.int64).tobytes()).hexdigest()[:16]
