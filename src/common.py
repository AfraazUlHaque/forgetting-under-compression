"""Shared experiment plumbing: config loading, data subsets, paths and run ids."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: str | Path) -> dict:
    """YAML config with optional `inherit: other.yaml` (deep-merged, child wins)."""
    path = Path(path)
    if not path.is_absolute() and not path.exists():
        path = ROOT / path
    cfg = yaml.safe_load(path.read_text())
    if "inherit" in cfg:
        parent = load_config(path.parent / cfg.pop("inherit"))
        cfg = _merge(parent, cfg)
    return cfg


def resolve(cfg: dict, key: str) -> Path:
    p = Path(cfg[key])
    return p if p.is_absolute() else ROOT / p


def limit_per_class(idx: np.ndarray, labels: np.ndarray, k: int | None, seed: int = 0) -> np.ndarray:
    """First k indices of every class after a seeded shuffle (smoke tests); k=None keeps all."""
    if k is None:
        return idx
    rng = np.random.default_rng(seed)
    idx = rng.permutation(idx)
    keep = np.concatenate([idx[labels[idx] == c][:k] for c in np.unique(labels[idx])])
    return np.sort(keep)


def run_id(kind: str, seed: int, cls: str | None = None, method: str | None = None) -> str:
    parts = [kind] + ([method] if method else []) + [f"s{seed}"] + ([cls] if cls else [])
    return "_".join(parts)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(path)


def read_json(path: Path):
    return json.loads(Path(path).read_text())


@dataclass
class Ctx:
    """Everything a stage needs: config, data, splits and output locations."""

    cfg: dict
    data: object
    splits: object
    test_idx: np.ndarray
    results: Path
    ckpts: Path


def build_ctx(cfg: dict) -> Ctx:
    """Load CIFAR-100, make the fixed split and apply the smoke-test subset if configured."""
    from .data import load_cifar100, make_splits

    data = load_cifar100(str(resolve(cfg, "data_root")))
    splits = make_splits(data, cfg["split_seed"], cfg["val_per_class"])
    k = cfg.get("limit_per_class")
    splits.train = limit_per_class(splits.train, data.y_train, k)
    splits.val = limit_per_class(splits.val, data.y_train, k)
    test_idx = limit_per_class(np.arange(len(data.y_test)), data.y_test, k)
    results, ckpts = resolve(cfg, "results_dir"), resolve(cfg, "ckpt_root")
    results.mkdir(parents=True, exist_ok=True)
    ckpts.mkdir(parents=True, exist_ok=True)
    return Ctx(cfg, data, splits, test_idx, results, ckpts)
