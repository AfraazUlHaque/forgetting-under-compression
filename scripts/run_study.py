"""Run a whole study (smoke, pilot or full) end to end, skipping runs the manifest marks done.

Stages: class overlap -> timing projection -> train Original + Retrained (one job per GPU in
parallel) -> confirm forget classes on Original's validation accuracy -> unlearn (validation,
r=0) -> evaluate (test, all r and modes) -> analyze -> figures -> report.

Usage:
  python scripts/run_study.py --config configs/smoke.yaml     # CPU, minutes
  python scripts/run_study.py --config configs/pilot.yaml     # Kaggle GPU
  python scripts/run_study.py --config configs/pilot.yaml --only project   # timing only
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from src.cifar_meta import CLASSES, SUPERCLASS_OF
from src.common import ROOT, load_config, read_json, resolve, run_id, write_json

PY = sys.executable


def run_parallel(jobs: list[list[str]], config: str, n_gpus: int) -> None:
    """Run script jobs, at most one per GPU at a time (independent runs, not DDP)."""
    slots = max(1, n_gpus)
    running: list[tuple[subprocess.Popen, list[str], int]] = []
    failed = []
    queue = list(jobs)
    free = list(range(slots))
    while queue or running:
        while queue and free:
            gpu = free.pop(0)
            args = queue.pop(0)
            env = dict(os.environ)
            device = "cpu"
            if n_gpus > 0:
                env["CUDA_VISIBLE_DEVICES"] = str(gpu)
                device = "cuda"
            cmd = [PY, *args, "--config", config, "--device", device]
            print(f"[launch gpu{gpu}] {' '.join(args)}", flush=True)
            running.append((subprocess.Popen(cmd, cwd=ROOT, env=env), args, gpu))
        time.sleep(2)
        for p, args, gpu in list(running):
            if p.poll() is not None:
                running.remove((p, args, gpu))
                free.append(gpu)
                if p.returncode != 0:
                    failed.append(" ".join(args))
    if failed:
        raise RuntimeError(f"failed jobs (see logs above; manifest marks them failed): {failed}")


def project_compute(cfg: dict, n_train_runs: int, n_gpus: int, device: torch.device) -> dict:
    """Time a short training run and project the GPU hours for the training stage."""
    from src.models import create_vit

    model = create_vit(cfg["model"], 100, cfg["pretrained"]).to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    bs = cfg["batch_size"]
    x = torch.randn(bs, 3, cfg["img_size"], cfg["img_size"], device=device)
    y = torch.randint(0, 100, (bs,), device=device)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    times = []
    for i in range(25 if use_amp else 3):
        if use_amp:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
            loss = torch.nn.functional.cross_entropy(model(x), y)
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        if use_amp:
            torch.cuda.synchronize()
        if i >= (5 if use_amp else 1):
            times.append(time.perf_counter() - t0)
    sec_per_step = float(np.mean(times))
    steps_per_run = cfg["train"]["epochs"] * (45_000 // bs)
    hours_per_run = sec_per_step * steps_per_run / 3600
    gpu_hours_train = hours_per_run * n_train_runs
    return {
        "measured_on": torch.cuda.get_device_name(device) if use_amp else "cpu",
        "measured_sec_per_step": sec_per_step, "batch_size": bs,
        "projected_hours_per_training_run": hours_per_run,
        "n_training_runs": n_train_runs,
        "projected_gpu_hours_training": gpu_hours_train,
        "projected_wall_hours_training": gpu_hours_train / max(1, n_gpus),
        "note": "excludes data loading on the first epoch, unlearning and evaluation; "
                "Kaggle counts quota per session-hour, so 2 GPUs in one session cost wall hours",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


def confirm_classes(cfg: dict, results: Path, ckpts: Path, k: int) -> list[str]:
    """Rule from Phase 2: chosen classes must reach the median per-class validation accuracy
    of the Original trained with the config's first seed. Any replacement is logged as a deviation."""
    ov = read_json(results / "class_overlap.json")
    hist = read_json(ckpts / run_id("original", cfg["seeds"][0]) / "history.json")
    val = dict(zip(CLASSES, hist["val_acc_per_class"]))
    median = float(np.median(list(val.values())))
    chosen, log = [], []
    for name in ov["chosen"][:k] + [c for c in ov["ranking_one_per_superclass"] if c not in ov["chosen"][:k]]:
        if len(chosen) == k:
            break
        if SUPERCLASS_OF[name] in {SUPERCLASS_OF[c] for c in chosen}:
            continue
        if cfg["forget_classes"] == "auto" and val[name] < median:
            log.append(f"{name} rejected: Original val acc {val[name]:.1f} < median {median:.1f}")
            continue
        chosen.append(name)
    ov.update({"confirmed": chosen, "val_acc_confirmed": True, "val_median": median,
               "val_acc_of_candidates": {c: val[c] for c in ov["ranking_one_per_superclass"]},
               "confirmation_log": log})
    write_json(results / "class_overlap.json", ov)
    return chosen


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/pilot.yaml")
    ap.add_argument("--only", default=None, help="run a single stage: overlap|project|train|unlearn|evaluate|analyze|report")
    a = ap.parse_args()
    cfg = load_config(a.config)
    results, ckpts = resolve(cfg, "results_dir"), resolve(cfg, "ckpt_root")
    n_gpus = torch.cuda.device_count()
    dev = torch.device("cuda" if n_gpus else "cpu")
    k = cfg["n_forget_classes"]
    do = lambda s: a.only in (None, s)
    started = time.time()

    # The projection needs only the number of forget classes, not their names, so it runs
    # before (and without) the class-overlap stage.
    n_train = len(cfg["seeds"]) * (1 + k)
    if do("project"):
        proj = project_compute(cfg, n_train, n_gpus, dev)
        write_json(results / "compute_projection.json", proj)
        print(f"[project] {proj['projected_gpu_hours_training']:.2f} GPU-h for {n_train} training runs")
        if a.only == "project":
            return

    if do("overlap") and not (results / "class_overlap.json").exists():
        subprocess.run([PY, "scripts/class_overlap.py", "--config", a.config, "--device", str(dev)], cwd=ROOT, check=True)
    classes = read_json(results / "class_overlap.json")["chosen"][:k]

    if do("train"):
        jobs = []
        for s in cfg["seeds"]:
            jobs.append(["scripts/train.py", "--seed", str(s)])
            jobs += [["scripts/train.py", "--seed", str(s), "--forget", c] for c in classes]
        run_parallel(jobs, a.config, n_gpus)
        confirmed = confirm_classes(cfg, results, ckpts, k)
        extra = [c for c in confirmed if c not in classes]
        if extra:  # a replacement class needs its own Retrained models
            run_parallel([["scripts/train.py", "--seed", str(s), "--forget", c] for s in cfg["seeds"] for c in extra],
                         a.config, n_gpus)
    ov = read_json(results / "class_overlap.json")
    classes = ov.get("confirmed", classes)

    if do("unlearn"):
        jobs = [["scripts/unlearn.py", "--seed", str(s), "--forget", c, "--method", m]
                for s in cfg["seeds"] for c in classes for m in cfg["methods"]]
        run_parallel(jobs, a.config, n_gpus)

    if do("evaluate"):
        jobs = [["scripts/evaluate.py", "--seed", str(s), "--forget", c] for s in cfg["seeds"] for c in classes]
        run_parallel(jobs, a.config, n_gpus)

    if do("analyze"):
        subprocess.run([PY, "scripts/analyze.py", "--config", a.config], cwd=ROOT, check=True)
    if do("report"):
        subprocess.run([PY, "scripts/make_figures.py", "--config", a.config], cwd=ROOT, check=True)
        subprocess.run([PY, "scripts/make_report.py"], cwd=ROOT, check=True)

    log = results / "session_log.json"
    sessions = read_json(log) if log.exists() else []
    sessions.append({"config": cfg["name"], "stage": a.only or "all", "gpus": n_gpus,
                     "gpu_name": torch.cuda.get_device_name(0) if n_gpus else None,
                     "wall_hours": (time.time() - started) / 3600,
                     "finished": time.strftime("%Y-%m-%dT%H:%M:%S")})
    write_json(log, sessions)


if __name__ == "__main__":
    main()
