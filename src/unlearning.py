"""Class unlearning: gradient ascent, random labels and SalUn, optionally merge-aware.

Every method starts from the Original model and only sees the forget set (training images
of class X) and, where the method needs it, retain data (training images of other classes).
"""
from __future__ import annotations

import itertools
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .models import reduced_forward
from .tome import Reducer

METHODS = ("ga", "rl", "salun")


def _forward(model: nn.Module, x: torch.Tensor, rates: Sequence[int] | None, rng: np.random.Generator):
    """Plain forward, or (merge-aware) a forward with a randomly drawn ToMe merge rate."""
    if not rates:
        return model(x)
    r = int(rng.choice(rates))
    return reduced_forward(model, x, Reducer(r=r, mode="tome"))[0]


def random_other_labels(y: torch.Tensor, forget_class: int, num_classes: int, gen: torch.Generator) -> torch.Tensor:
    """Uniform random labels from the classes other than forget_class."""
    r = torch.randint(0, num_classes - 1, y.shape, generator=gen).to(y.device)
    return r + (r >= forget_class).long()


def saliency_mask(model: nn.Module, forget_batches, sparsity: float, device: torch.device) -> dict[str, torch.Tensor]:
    """SalUn weight saliency: 1 for the `sparsity` fraction of weights with the largest
    |gradient of the forget loss|, 0 elsewhere (one global threshold)."""
    model.eval()
    grads = {n: torch.zeros_like(p) for n, p in model.named_parameters() if p.requires_grad}
    for x, y in forget_batches:
        model.zero_grad(set_to_none=True)
        F.cross_entropy(model(x), y).backward()
        for n, p in model.named_parameters():
            if p.grad is not None:
                grads[n] += p.grad.detach().abs()
    flat = torch.cat([g.flatten() for g in grads.values()])
    k = max(1, int(sparsity * flat.numel()))
    threshold = flat.float().kthvalue(flat.numel() - k + 1).values
    model.zero_grad(set_to_none=True)
    return {n: (g >= threshold).to(g.dtype) for n, g in grads.items()}


def unlearn(
    model: nn.Module,
    method: str,
    forget_batches,
    retain_batches,
    forget_class: int,
    hp: dict,
    device: torch.device,
    merge_rates: Sequence[int] | None = None,
    num_classes: int = 100,
    seed: int = 0,
) -> dict:
    """Run one unlearning method in place on `model`.

    hp: lr, epochs, (salun) sparsity. merge_rates: if given, each step uses ToMe with a
    random r from this list (merge-aware unlearning, Phase 6).
    Returns a small log dict.
    """
    if method not in METHODS:
        raise ValueError(method)
    model.to(device)
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    mask = saliency_mask(model, forget_batches, hp["sparsity"], device) if method == "salun" else None
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=0.0)
    retain_iter = itertools.cycle(retain_batches) if retain_batches is not None else None
    losses = []
    model.train()
    for _ in range(hp["epochs"]):
        for x, y in forget_batches:
            if method == "ga":
                loss = -F.cross_entropy(_forward(model, x, merge_rates, rng), y)
            else:  # rl and salun: relabel X randomly, keep fitting retain data
                y_rand = random_other_labels(y, forget_class, num_classes, gen)
                loss = F.cross_entropy(_forward(model, x, merge_rates, rng), y_rand)
                xr, yr = next(retain_iter)
                loss = loss + F.cross_entropy(_forward(model, xr, merge_rates, rng), yr)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if mask is not None:
                for n, p in model.named_parameters():
                    if p.grad is not None:
                        p.grad.mul_(mask[n])
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
    model.eval()
    return {"method": method, "hp": hp, "merge_rates": list(merge_rates or []), "steps": len(losses),
            "final_loss": losses[-1] if losses else None}
