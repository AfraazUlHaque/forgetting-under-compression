"""Fine-tuning loop with mixed precision, per-epoch checkpoints and automatic resume."""
from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn as nn


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def cosine_with_warmup(total_steps: int, warmup_steps: int) -> Callable[[int], float]:
    def f(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    return f


@torch.no_grad()
def accuracy_per_class(model: nn.Module, batches, num_classes: int = 100) -> np.ndarray:
    """Per-class accuracy (percent) of a plain model over an iterable of (x, y)."""
    model.eval()
    correct = np.zeros(num_classes)
    total = np.zeros(num_classes)
    for x, y in batches:
        with torch.autocast(x.device.type, dtype=torch.float16, enabled=x.device.type == "cuda"):
            pred = model(x).argmax(-1)
        y, pred = y.cpu().numpy(), pred.cpu().numpy()
        np.add.at(total, y, 1)
        np.add.at(correct, y, pred == y)
    return 100 * correct / np.maximum(total, 1)


def find_checkpoint(ckpt_dir: Path, extra_dirs: list[Path]) -> Path | None:
    """Most advanced 'last.pt' among the run's own dir and any earlier-session copies."""
    best, best_epoch = None, -1
    for d in [ckpt_dir, *extra_dirs]:
        p = Path(d) / "last.pt"
        if p.exists():
            epoch = torch.load(p, map_location="cpu", weights_only=False)["epoch"]
            if epoch > best_epoch:
                best, best_epoch = p, epoch
    return best


def train_classifier(
    model: nn.Module,
    train_batches,
    val_batches,
    cfg: dict,
    ckpt_dir: str | Path,
    device: torch.device,
    extra_ckpt_dirs: list[Path] | None = None,
    max_steps: int | None = None,
    stop_after_epochs: int | None = None,
) -> dict:
    """Fine-tune `model` with AdamW + cosine schedule; resumes from the latest checkpoint.

    cfg keys: epochs, lr, weight_decay, warmup_epochs, label_smoothing, amp.
    stop_after_epochs: end this session early after that many epochs (the schedule still
    assumes cfg['epochs']); the next call resumes. Used to fit Kaggle session limits.
    Returns a history dict (also written to ckpt_dir/history.json when training finishes).
    """
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    steps_per_epoch = len(train_batches)
    total = cfg["epochs"] * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, cosine_with_warmup(total, int(cfg["warmup_epochs"] * steps_per_epoch))
    )
    use_amp = bool(cfg.get("amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"])
    history = {"epochs": [], "resumed_from": None}
    start_epoch = 0

    found = find_checkpoint(ckpt_dir, extra_ckpt_dirs or [])
    if found is not None:
        state = torch.load(found, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        scaler.load_state_dict(state["scaler"])
        train_batches.gen.set_state(state["batch_rng"])
        torch.set_rng_state(state["torch_rng"])
        history = state["history"]
        history["resumed_from"] = f"{found} (epoch {state['epoch']})"
        start_epoch = state["epoch"] + 1

    step = start_epoch * steps_per_epoch
    for epoch in range(start_epoch, cfg["epochs"]):
        model.train()
        t0, running, n = time.time(), 0.0, 0
        for x, y in train_batches:
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                loss = loss_fn(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            running += loss.item()
            n += 1
            step += 1
            if max_steps is not None and n >= max_steps:
                break
        val = accuracy_per_class(model, val_batches)
        history["epochs"].append(
            {"epoch": epoch, "train_loss": running / max(n, 1), "val_acc_mean": float(np.mean(val)),
             "seconds": time.time() - t0, "steps": n}
        )
        history["val_acc_per_class"] = val.tolist()
        state = {
            "epoch": epoch, "model": model.state_dict(), "opt": opt.state_dict(),
            "sched": sched.state_dict(), "scaler": scaler.state_dict(),
            "batch_rng": train_batches.gen.get_state(), "torch_rng": torch.get_rng_state(),
            "history": history,
        }
        tmp = ckpt_dir / "last.tmp"
        torch.save(state, tmp)
        tmp.replace(ckpt_dir / "last.pt")
        if stop_after_epochs is not None and epoch + 1 - start_epoch >= stop_after_epochs and epoch + 1 < cfg["epochs"]:
            history["stopped_early_at_epoch"] = epoch
            return history

    torch.save(model.state_dict(), ckpt_dir / "final.pt")
    (ckpt_dir / "history.json").write_text(json.dumps(history, indent=2))
    return history
