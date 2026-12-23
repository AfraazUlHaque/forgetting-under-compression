"""Evaluation metrics: forget/retain accuracy, logit margin and rank of X, linear probe,
loss-based membership inference and feature drift back towards the Original model."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .models import reduced_forward
from .tome import Reducer


@torch.no_grad()
def collect(model: nn.Module, batches, reducer: Reducer | None, device: torch.device) -> dict[str, np.ndarray]:
    """Run the (token-reduced) model and keep logits, features, labels and the token trace."""
    model.eval()
    logits, feats, labels, trace = [], [], [], None
    for x, y in batches:
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            lg, ft, tr = reduced_forward(model, x, reducer, return_trace=True)
        logits.append(lg.float().cpu())
        feats.append(ft.float().cpu())
        labels.append(y.cpu())
        trace = tr
    return {
        "logits": torch.cat(logits).numpy(),
        "feats": torch.cat(feats).numpy(),
        "labels": torch.cat(labels).numpy(),
        "tokens_per_layer": np.array(trace),
    }


def margin_of(logits: np.ndarray, cls: int) -> np.ndarray:
    """Per-image logit of `cls` minus the largest other logit (> 0 means cls is predicted)."""
    other = np.delete(logits, cls, axis=1).max(axis=1)
    return logits[:, cls] - other


def rank_of(logits: np.ndarray, cls: int) -> np.ndarray:
    """Per-image rank of `cls` among all logits (1 = top)."""
    return 1 + (logits > logits[:, [cls]]).sum(axis=1)


def per_image_loss(logits: np.ndarray, labels: np.ndarray) -> np.ndarray:
    return F.cross_entropy(torch.from_numpy(logits), torch.from_numpy(labels).long(), reduction="none").numpy()


def summarize(out: dict, forget_class: int) -> dict:
    """Accuracy, margin and rank summaries from collect() output."""
    pred = out["logits"].argmax(1)
    y = out["labels"]
    is_x = y == forget_class
    correct = (pred == y).astype(float)
    res = {"n_images": int(len(y)), "tokens_per_layer": out["tokens_per_layer"].tolist()}
    if is_x.any():
        res["forget_acc"] = 100 * float(correct[is_x].mean())
        res["forget_margin"] = float(margin_of(out["logits"][is_x], forget_class).mean())
        res["forget_rank"] = float(rank_of(out["logits"][is_x], forget_class).mean())
    if (~is_x).any():
        res["retain_acc"] = 100 * float(correct[~is_x].mean())
    return res


def per_image_forget(out: dict, forget_class: int) -> dict[str, list]:
    """Aligned per-image arrays for images of X, used by the bootstrap (same order every run)."""
    is_x = out["labels"] == forget_class
    lg = out["logits"][is_x]
    return {
        "correct": (100.0 * (lg.argmax(1) == forget_class)).tolist(),
        "margin": margin_of(lg, forget_class).tolist(),
        "rank": rank_of(lg, forget_class).tolist(),
    }


def linear_probe(train_feats, train_is_x, test_feats, test_is_x, seed: int = 0) -> dict:
    """Is X still linearly decodable from frozen features? Balanced logistic regression,
    fit on training-split features, scored on test features."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(train_feats)
    clf = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed)
    clf.fit(scaler.transform(train_feats), train_is_x)
    scores = clf.decision_function(scaler.transform(test_feats))
    pred = scores > 0
    return {
        "auroc": float(roc_auc_score(test_is_x, scores)),
        "balanced_acc": 100 * float(balanced_accuracy_score(test_is_x, pred)),
        # per-image correctness on X test images, for the paired bootstrap
        "x_correct": (100.0 * pred[test_is_x.astype(bool)]).tolist(),
        "nonx_correct": (100.0 * ~pred[~test_is_x.astype(bool)]).tolist(),
    }


def membership_auroc(member_losses: np.ndarray, nonmember_losses: np.ndarray) -> float:
    """Loss-based MIA: AUROC of 'lower loss => member'. 0.5 = no membership signal."""
    from sklearn.metrics import roc_auc_score

    y = np.r_[np.ones(len(member_losses)), np.zeros(len(nonmember_losses))]
    s = -np.r_[member_losses, nonmember_losses]
    return float(roc_auc_score(y, s))


def cosine_drift(feats_a: np.ndarray, feats_b: np.ndarray) -> np.ndarray:
    """Per-image cosine similarity between two models' features on the same images."""
    a = feats_a / np.linalg.norm(feats_a, axis=1, keepdims=True)
    b = feats_b / np.linalg.norm(feats_b, axis=1, keepdims=True)
    return (a * b).sum(axis=1)
