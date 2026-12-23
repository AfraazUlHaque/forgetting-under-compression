"""Tests for training plumbing: resume from checkpoint and the unlearning methods."""
import copy

import numpy as np
import timm
import torch

from src.data import DeviceBatches
from src.train_loop import train_classifier
from src.unlearning import random_other_labels, saliency_mask, unlearn

CFG = {"lr": 1e-3, "weight_decay": 0.05, "warmup_epochs": 0, "label_smoothing": 0.1, "amp": False, "epochs": 2}
CPU = torch.device("cpu")


def tiny_vit():
    torch.manual_seed(0)
    return timm.create_model("vit_tiny_patch16_224", pretrained=False, num_classes=10,
                             img_size=32, patch_size=8, depth=2)


def toy_data(n=64, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (n, 32, 32, 3), dtype=np.uint8), rng.integers(0, 10, n)


def batches(x, y, train=True, seed=0):
    return DeviceBatches(x, y, 16, "cpu", train=train, img_size=32, seed=seed, drop_last=train)


def test_resume_gives_identical_weights(tmp_path):
    x, y = toy_data()
    straight = tiny_vit()
    train_classifier(straight, batches(x, y), batches(x, y, False), CFG, tmp_path / "a", CPU)

    # session 1 ends after one epoch; session 2 builds everything fresh and resumes
    first = tiny_vit()
    h1 = train_classifier(first, batches(x, y), batches(x, y, False), CFG, tmp_path / "b", CPU, stop_after_epochs=1)
    assert h1["stopped_early_at_epoch"] == 0 and not (tmp_path / "b" / "final.pt").exists()
    second = tiny_vit()
    h2 = train_classifier(second, batches(x, y), batches(x, y, False), CFG, tmp_path / "b", CPU)
    assert h2["resumed_from"] is not None and len(h2["epochs"]) == 2
    for (k, a), b in zip(straight.state_dict().items(), second.state_dict().values()):
        assert torch.allclose(a, b, atol=1e-6), k


def test_resume_from_earlier_session_directory(tmp_path):
    x, y = toy_data()
    train_classifier(tiny_vit(), batches(x, y), batches(x, y, False), CFG, tmp_path / "old", CPU, stop_after_epochs=1)
    h = train_classifier(tiny_vit(), batches(x, y), batches(x, y, False), CFG, tmp_path / "new", CPU,
                         extra_ckpt_dirs=[tmp_path / "old"])
    assert "old" in h["resumed_from"]


def test_random_other_labels_never_returns_forget_class():
    y = torch.full((5000,), 3)
    r = random_other_labels(y, 3, 10, torch.Generator().manual_seed(0))
    assert (r != 3).all() and set(r.tolist()) == set(range(10)) - {3}


def test_saliency_mask_keeps_requested_fraction():
    x, y = toy_data(16)
    mask = saliency_mask(tiny_vit(), batches(x, y, train=False), 0.5, CPU)
    kept = sum(m.sum().item() for m in mask.values())
    total = sum(m.numel() for m in mask.values())
    assert abs(kept / total - 0.5) < 0.01


def test_unlearning_methods_lower_forget_class_logit(tmp_path):
    x, y = toy_data(64)
    y[:16] = 0  # class 0 is forgotten
    base = tiny_vit()
    train_classifier(base, batches(x, y), batches(x, y, False), {**CFG, "epochs": 3}, tmp_path, CPU)
    fx, fy, rx, ry = x[y == 0], y[y == 0], x[y != 0], y[y != 0]
    probe = next(iter(batches(fx, fy, False)))[0]
    with torch.no_grad():
        before = base.eval()(probe)[:, 0].mean()
    for method in ["ga", "rl", "salun"]:
        m = copy.deepcopy(base)
        unlearn(m, method, batches(fx, fy, seed=1), batches(rx, ry, seed=2), 0,
                {"lr": 1e-3, "epochs": 3, "sparsity": 0.5}, CPU, num_classes=10)
        with torch.no_grad():
            after = m(probe)[:, 0].mean()
        assert after < before, method


def test_merge_aware_unlearning_runs():
    x, y = toy_data(64)
    y[:20] = 0  # at least one full batch of 16 forget images
    log = unlearn(tiny_vit(), "rl", batches(x[y == 0], y[y == 0]), batches(x[y != 0], y[y != 0]), 0,
                  {"lr": 1e-4, "epochs": 1}, CPU, merge_rates=[0, 2, 4], num_classes=10)
    assert log["steps"] > 0 and log["merge_rates"] == [0, 2, 4]
