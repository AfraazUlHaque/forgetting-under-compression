"""Fine-tune an Original model (all classes) or a Retrained model (class X removed).

Usage:
  python scripts/train.py --config configs/pilot.yaml --seed 0                 # Original
  python scripts/train.py --config configs/pilot.yaml --seed 0 --forget otter  # Retrained
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from src.cifar_meta import CLASSES
from src.common import build_ctx, load_config, run_id, write_json
from src.data import DeviceBatches, forget_class_hashes, training_indices
from src.manifest import Manifest
from src.models import create_vit
from src.splits import split_fingerprint
from src.train_loop import seed_everything, train_classifier


def train(cfg: dict, seed: int, forget: str | None, device: torch.device) -> Path:
    ctx = build_ctx(cfg)
    kind = "retrained" if forget else "original"
    rid = run_id(kind, seed, forget)
    manifest = Manifest(ctx.results / "manifest.json")
    ckpt_dir = ctx.ckpts / rid
    if manifest.is_done(rid) and (ckpt_dir / "final.pt").exists():
        print(f"[skip] {rid} already done")
        return ckpt_dir
    manifest.mark(rid, "running", device=str(device))
    seed_everything(seed)
    x_cls = CLASSES.index(forget) if forget else None
    idx = training_indices(ctx.splits, ctx.data, x_cls)
    n_x_in_train = None
    if x_cls is not None:  # by label and by image content
        x_hashes = forget_class_hashes(ctx.data, x_cls)
        n_x_in_train = int(np.sum(ctx.data.y_train[idx] == x_cls) + np.isin(ctx.data.h_train[idx], list(x_hashes)).sum())
        if n_x_in_train != 0:
            raise RuntimeError("forget class leaked into Retrained training data")
    tcfg = cfg["train"]
    train_b = DeviceBatches(ctx.data.x_train[idx], ctx.data.y_train[idx], cfg["batch_size"], device,
                            train=True, seed=seed, drop_last=True, img_size=cfg["img_size"])
    val_b = DeviceBatches(ctx.data.x_train[ctx.splits.val], ctx.data.y_train[ctx.splits.val],
                          cfg["eval_batch_size"], device, train=False, img_size=cfg["img_size"])
    model = create_vit(cfg["model"], 100, cfg["pretrained"])
    extra = [Path(p) / rid for p in os.environ.get("RESUME_DIRS", "").split(os.pathsep) if p]
    t0 = time.time()
    try:
        hist = train_classifier(model, train_b, val_b, tcfg, ckpt_dir, device, extra, tcfg.get("max_steps"))
    except Exception as e:
        manifest.mark(rid, "failed", error=repr(e))
        raise
    write_json(ctx.results / "runs" / f"{rid}.json", {
        "run_id": rid, "kind": kind, "seed": seed, "forget_class": forget, "model": cfg["model"],
        "n_train_images": int(len(idx)), "n_forget_class_in_train": n_x_in_train,
        "split_fingerprint": ctx.splits.fingerprint, "dedup": ctx.splits.dedup, "train_idx_fingerprint": split_fingerprint(idx),
        "train_cfg": tcfg, "history": hist, "wall_seconds_this_session": time.time() - t0,
        "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
    })
    manifest.mark(rid, "done")
    return ckpt_dir


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/pilot.yaml")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--forget", default=None, help="CIFAR-100 class name to exclude (Retrained)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    train(load_config(args.config), args.seed, args.forget, torch.device(args.device))


if __name__ == "__main__":
    main()
