"""Unlearn class X from the Original model and select hyper-parameters on validation at r=0.

Merging is OFF for every number this script looks at (preregistered rule 4).

Usage: python scripts/unlearn.py --config configs/pilot.yaml --seed 0 --forget otter --method rl
       add --merge-aware for the Phase 6 variant (random ToMe rate per step).
"""
from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from src.cifar_meta import CLASSES
from src.common import build_ctx, load_config, run_id, write_json
from src.data import DeviceBatches, training_indices
from src.decisions import select_unlearning
from src.manifest import Manifest
from src.metrics import collect, summarize
from src.models import create_vit
from src.tome import Reducer
from src.train_loop import seed_everything

MERGE_AWARE_RATES = [0, 4, 8, 12, 16]


def load_trained(cfg: dict, ckpt_dir: Path, device: torch.device) -> torch.nn.Module:
    model = create_vit(cfg["model"], 100, pretrained=False)
    model.load_state_dict(torch.load(ckpt_dir / "final.pt", map_location="cpu", weights_only=True))
    return model.to(device).eval()


def val_scores(model, batches, x_cls: int, device) -> dict:
    """Validation forget/retain accuracy with merging off (r=0)."""
    return summarize(collect(model, batches, Reducer(r=0), device), x_cls)


def unlearn_one(cfg: dict, seed: int, forget: str, method: str, device: torch.device, merge_aware: bool = False) -> dict:
    from src.unlearning import unlearn

    ctx = build_ctx(cfg)
    name = method + ("_ma" if merge_aware else "")
    rid = run_id("unlearn", seed, forget, name)
    manifest = Manifest(ctx.results / "manifest.json")
    out_json = ctx.results / "unlearn" / f"{rid}.json"
    if manifest.is_done(rid) and out_json.exists():
        print(f"[skip] {rid} already done")
        return {}
    manifest.mark(rid, "running")
    x_cls = CLASSES.index(forget)
    y = ctx.data.y_train
    tr, va = ctx.splits.train, ctx.splits.val
    forget_idx = tr[y[tr] == x_cls]
    retain_idx = training_indices(ctx.splits, ctx.data, x_cls)  # = Retrained's training set
    uc = cfg["unlearn"]
    mk = lambda idx, bs, train, s=seed: DeviceBatches(ctx.data.x_train[idx], y[idx], bs, device, train=train,
                                                         seed=s, img_size=cfg["img_size"])
    val_b = mk(va, cfg["eval_batch_size"], False)

    original = load_trained(cfg, ctx.ckpts / run_id("original", seed), device)
    retrained = load_trained(cfg, ctx.ckpts / run_id("retrained", seed, forget), device)
    ref_orig = val_scores(original, val_b, x_cls, device)
    ref_ret = val_scores(retrained, val_b, x_cls, device)
    del retrained

    candidates, states = [], []
    for i, hp in enumerate(uc["grids"][method]):
        seed_everything(seed)
        model = copy.deepcopy(original)
        log = unlearn(model, method, mk(forget_idx, uc["forget_batch"], True, seed + i),
                      mk(retain_idx, uc["retain_batch"], True, seed + 100 + i), x_cls, hp, device,
                      merge_rates=MERGE_AWARE_RATES if merge_aware else None, seed=seed)
        s = val_scores(model, val_b, x_cls, device)
        candidates.append({"hp": hp, "retain_acc": s["retain_acc"], "forget_acc": s["forget_acc"],
                           "forget_margin": s["forget_margin"], "log": log})
        states.append({k: v.cpu() for k, v in model.state_dict().items()})
        print(f"[{rid}] hp={hp} val retain={s['retain_acc']:.2f} forget={s['forget_acc']:.2f}")

    chosen = select_unlearning(candidates, ref_orig["retain_acc"], ref_ret["forget_acc"], uc["select_tol"])
    result = {
        "run_id": rid, "method": method, "merge_aware": merge_aware, "seed": seed, "forget_class": forget,
        "tuning": "validation split, merging off (r=0) only",
        "reference_val": {"original": ref_orig, "retrained": ref_ret},
        "candidates": candidates, "selected": chosen, "method_failed": chosen is None,
    }
    if chosen is not None:
        k = candidates.index(chosen)
        ckpt = ctx.ckpts / rid
        ckpt.mkdir(parents=True, exist_ok=True)
        torch.save(states[k], ckpt / "final.pt")
    write_json(out_json, result)
    manifest.mark(rid, "done", method_failed=chosen is None)
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/pilot.yaml")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--forget", required=True)
    ap.add_argument("--method", choices=["ga", "rl", "salun"], required=True)
    ap.add_argument("--merge-aware", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    unlearn_one(load_config(a.config), a.seed, a.forget, a.method, torch.device(a.device), a.merge_aware)


if __name__ == "__main__":
    main()
