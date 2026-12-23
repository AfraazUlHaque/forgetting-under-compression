"""Evaluate Original, Retrained and every unlearned model at every merge rate and mode.

Writes results/eval/eval_s{seed}_{class}.json with summaries, aligned per-image arrays for
the bootstrap, linear probes, membership inference, feature drift, token counts, GMACs and
latency. Also runs the two exploratory arms (worst-case schedule, INT8) when enabled.

Usage: python scripts/evaluate.py --config configs/pilot.yaml --seed 0 --forget otter
"""
from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from src.cifar_meta import CLASSES
from src.common import build_ctx, limit_per_class, load_config, read_json, run_id, write_json
from src.data import DeviceBatches, training_indices
from src.metrics import (collect, cosine_drift, linear_probe, membership_auroc, per_image_forget,
                         per_image_loss, summarize)
from src.schedule import tokens_per_layer, vit_gmacs
from src.tome import Reducer
from scripts.unlearn import load_trained

EMBED_DIM = {"deit_tiny_patch16_224": 192, "deit_small_patch16_224": 384}  # both depth 12, patch 16


def model_list(ctx, seed: int, forget: str) -> dict[str, Path]:
    """Checkpoints to evaluate; unlearned models whose method failed selection are skipped
    (and reported as failed by analyze.py from the unlearn JSON)."""
    models = {"original": ctx.ckpts / run_id("original", seed),
              "retrained": ctx.ckpts / run_id("retrained", seed, forget)}
    for p in sorted((ctx.results / "unlearn").glob(f"unlearn_*_s{seed}_{forget}.json")):
        info = read_json(p)
        if not info["method_failed"]:
            name = info["method"] + ("_ma" if info["merge_aware"] else "")
            models[f"unlearned_{name}"] = ctx.ckpts / info["run_id"]
    return models


@torch.no_grad()
def latency_ms(model, batches, reducer, device, n_batches: int = 3) -> float:
    """Mean forward time per image (ms) over a few batches, after one warm-up batch."""
    from src.models import reduced_forward

    it = iter(batches)
    x, _ = next(it)
    with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        reduced_forward(model, x, reducer)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0, n = time.perf_counter(), 0
        for _ in range(n_batches):
            reduced_forward(model, x, reducer)
            n += x.shape[0]
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    return 1000 * (time.perf_counter() - t0) / n


def evaluate_setting(model, sets, reducer, x_cls, device, ref_feats=None) -> tuple[dict, np.ndarray]:
    """All metrics for one model under one reducer. Returns (record, X-test features)."""
    test = collect(model, sets["test"], reducer, device)
    ftr = collect(model, sets["forget_train"], reducer, device)
    ptr = collect(model, sets["probe_train"], reducer, device)
    is_x_test = test["labels"] == x_cls
    rec = {"test": summarize(test, x_cls), "forget_train": summarize(ftr, x_cls),
           "per_image": per_image_forget(test, x_cls)}
    rec["probe"] = linear_probe(ptr["feats"], ptr["labels"] == x_cls, test["feats"], is_x_test)
    member = per_image_loss(ftr["logits"], ftr["labels"])
    nonmember = per_image_loss(test["logits"][is_x_test], test["labels"][is_x_test])
    rec["mia_auroc"] = membership_auroc(member, nonmember)
    x_feats = test["feats"][is_x_test]
    if ref_feats is not None:
        d = cosine_drift(x_feats, ref_feats)
        rec["drift_to_original"] = {"mean": float(d.mean()), "per_image": d.tolist()}
    return rec, x_feats


def sample_schedules(budget_r: int, depth: int, n: int, seed: int, n_tokens: int = 197) -> list[list[int]]:
    """Random per-layer merge schedules removing exactly as many tokens as constant budget_r."""
    target = n_tokens - tokens_per_layer(n_tokens, budget_r, depth)[-1]
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        rs = rng.multinomial(target, rng.dirichlet(np.ones(depth))).tolist()
        if max(rs) <= 2 * budget_r and n_tokens - tokens_per_layer(n_tokens, rs, depth)[-1] == target:
            out.append(rs)
    return out


def evaluate(cfg: dict, seed: int, forget: str, device: torch.device) -> Path:
    ctx = build_ctx(cfg)
    x_cls = CLASSES.index(forget)
    y = ctx.data.y_train
    tr = ctx.splits.train
    forget_idx = tr[y[tr] == x_cls]
    probe_nonx = limit_per_class(training_indices(ctx.splits, ctx.data, x_cls), y, cfg["probe_nonx_per_class"], seed=2)
    probe_idx = np.sort(np.r_[forget_idx, probe_nonx])
    bs, img = cfg["eval_batch_size"], cfg["img_size"]
    sets = {
        "test": DeviceBatches(ctx.data.x_test[ctx.test_idx], ctx.data.y_test[ctx.test_idx], bs, device, False, img),
        "forget_train": DeviceBatches(ctx.data.x_train[forget_idx], y[forget_idx], bs, device, False, img),
        "probe_train": DeviceBatches(ctx.data.x_train[probe_idx], y[probe_idx], bs, device, False, img),
    }
    rates, modes = cfg["merge_rates"], cfg["modes"]
    depth = 12
    out = {
        "seed": seed, "forget_class": forget, "forget_idx": x_cls, "model": cfg["model"],
        "n_test_x": int(np.sum(ctx.data.y_test[ctx.test_idx] == x_cls)),
        "merge_rates": rates, "modes": modes,
        "expected_tokens_per_layer": {str(r): tokens_per_layer(197, r, depth) for r in rates},
        "gmacs": {str(r): vit_gmacs(r, dim=EMBED_DIM[cfg["model"]]) for r in rates},
        "models": {}, "latency_ms_per_image": {}, "exploratory": {},
    }
    ckpts = model_list(ctx, seed, forget)
    orig_feats: dict[tuple, np.ndarray] = {}
    for name in ["original"] + [m for m in ckpts if m != "original"]:
        model = load_trained(cfg, ckpts[name], device)
        out["models"][name] = {}
        for mode in modes:
            out["models"][name][mode] = {}
            for r in rates:
                red = Reducer(r=r, mode=mode, seed=seed)
                key = (mode, r)
                ref = None if name == "original" else orig_feats[key]
                rec, feats = evaluate_setting(model, sets, red, x_cls, device, ref)
                if name == "original":
                    orig_feats[key] = feats
                out["models"][name][mode][str(r)] = rec
                print(f"[eval s{seed} {forget}] {name:22s} {mode:6s} r={r:2d} "
                      f"forget={rec['test'].get('forget_acc', float('nan')):6.2f} "
                      f"retain={rec['test'].get('retain_acc', float('nan')):6.2f}")
        if name == "original":
            out["latency_ms_per_image"] = {
                mode: {str(r): latency_ms(model, sets["test"], Reducer(r=r, mode=mode), device) for r in rates}
                for mode in modes}
        del model

    ex = cfg.get("exploratory", {})
    if ex.get("worst_case_schedule"):
        out["exploratory"]["worst_case_schedule"] = worst_case(cfg, ctx, ckpts, x_cls, sets, device, seed)
    if ex.get("int8_quantization"):
        out["exploratory"]["int8"] = int8_arm(cfg, ctx, ckpts, x_cls)
    path = ctx.results / "eval" / f"eval_s{seed}_{forget}.json"
    write_json(path, out)
    return path


def worst_case(cfg, ctx, ckpts, x_cls, sets, device, seed) -> dict:
    """Exploratory: search merge schedules (equal total merges) that maximise the unlearned
    model's X margin on *validation* X images, then score the chosen schedule on test."""
    wc = cfg["exploratory"]["worst_case_schedule"]
    y = ctx.data.y_train
    val_x = ctx.splits.val[y[ctx.splits.val] == x_cls]
    val_b = DeviceBatches(ctx.data.x_train[val_x], y[val_x], cfg["eval_batch_size"], device, False, cfg["img_size"])
    schedules = sample_schedules(wc["budget_r"], 12, wc["n_candidates"], seed)
    res = {"budget_r": wc["budget_r"], "n_candidates": len(schedules), "selection": "validation X margin", "methods": {}}
    for name in [m for m in ckpts if m.startswith("unlearned_")]:
        model = load_trained(cfg, ckpts[name], device)
        margins = [summarize(collect(model, val_b, Reducer(r=s), device), x_cls)["forget_margin"] for s in schedules]
        best = schedules[int(np.argmax(margins))]
        per_model = {}
        for m2 in ["original", "retrained", name]:
            mdl = model if m2 == name else load_trained(cfg, ckpts[m2], device)
            test = collect(mdl, sets["test"], Reducer(r=best), device)
            per_model[m2] = {"test": summarize(test, x_cls), "per_image": per_image_forget(test, x_cls)}
        res["methods"][name] = {"schedule": best, "val_margins": margins, "models": per_model}
    return res


def int8_arm(cfg, ctx, ckpts, x_cls) -> dict:
    """Exploratory: dynamic INT8 weight quantization of all Linear layers (CPU), r=0 only.
    A bridge to the LLM quantization-recovery literature. Uses all X test images plus 10
    test images of every other class (CPU time)."""
    cpu = torch.device("cpu")
    yt = ctx.data.y_test
    idx = ctx.test_idx
    sub = np.sort(np.r_[idx[yt[idx] == x_cls], limit_per_class(idx[yt[idx] != x_cls], yt, 10, seed=3)])
    test_cpu = DeviceBatches(ctx.data.x_test[sub], yt[sub], 64, cpu, False, cfg["img_size"])
    res = {"n_images": int(len(sub))}
    for name, path in ckpts.items():
        model = load_trained(cfg, path, cpu)
        q = torch.ao.quantization.quantize_dynamic(copy.deepcopy(model), {torch.nn.Linear}, dtype=torch.qint8)
        res[name] = {}
        for tag, mdl in [("fp32", model), ("int8", q)]:
            out = collect(mdl, test_cpu, Reducer(r=0), cpu)
            res[name][tag] = {"test": summarize(out, x_cls), "per_image": per_image_forget(out, x_cls)}
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/pilot.yaml")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--forget", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    print(evaluate(load_config(a.config), a.seed, a.forget, torch.device(a.device)))


if __name__ == "__main__":
    main()
