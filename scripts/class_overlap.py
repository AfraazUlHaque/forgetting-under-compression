"""Phase 2: rank CIFAR-100 classes by overlap with ImageNet and pick forget classes.

Measured overlap (primary): run the ImageNet-pretrained model with its original 1000-way head
on CIFAR-100 *training-split* images. A class that ImageNet already "has" maps consistently
and confidently to one ImageNet label. score = consistency x mean confidence, in [0, 1].
Name overlap (secondary): the hand table in src/cifar_meta.py, checked against timm's labels.

Usage: python scripts/class_overlap.py --config configs/pilot.yaml
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from src.cifar_meta import CLASSES, HAND_OVERLAP, SUPERCLASS_OF
from src.common import build_ctx, limit_per_class, load_config, write_json
from src.data import DeviceBatches
from src.decisions import allowed_classes, choose_forget_classes
from src.models import create_vit


def imagenet_names() -> list[str]:
    from timm.data import ImageNetInfo

    info = ImageNetInfo()
    return [info.index_to_description(i) for i in range(1000)]


@torch.no_grad()
def measure(ctx, device: torch.device) -> dict:
    cfg = ctx.cfg
    model = create_vit(cfg["model"], num_classes=1000, pretrained=cfg["pretrained"]).to(device).eval()
    idx = limit_per_class(ctx.splits.train, ctx.data.y_train, cfg["overlap_images_per_class"], seed=1)
    batches = DeviceBatches(ctx.data.x_train[idx], ctx.data.y_train[idx], cfg["eval_batch_size"], device, train=False)
    top1, conf, labels = [], [], []
    for x, y in batches:
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            p = model(x).float().softmax(-1)
        c, t = p.max(-1)
        top1.append(t.cpu()), conf.append(c.cpu()), labels.append(y.cpu())
    top1, conf, labels = torch.cat(top1).numpy(), torch.cat(conf).numpy(), torch.cat(labels).numpy()
    names = imagenet_names()
    rows = {}
    for ci, cname in enumerate(CLASSES):
        m = labels == ci
        modal, count = Counter(top1[m].tolist()).most_common(1)[0]
        consistency = count / m.sum()
        rows[cname] = {
            "n_images": int(m.sum()),
            "modal_imagenet_label": names[modal],
            "consistency": float(consistency),
            "mean_confidence": float(conf[m].mean()),
            "score": float(consistency * conf[m].mean()),
            "superclass": SUPERCLASS_OF[cname],
            "hand_level": HAND_OVERLAP[cname][0],
            "hand_imagenet_names": HAND_OVERLAP[cname][1],
        }
    return rows


def check_hand_names() -> list[str]:
    """Hand-listed ImageNet names that do not match any real ImageNet-1k label."""
    labels = [{s.strip().lower() for s in d.split(",")} for d in imagenet_names()]
    missing = []
    for cname, (_, names) in HAND_OVERLAP.items():
        for n in names:
            if not any(n.lower() in lab for lab in labels):
                missing.append(f"{cname}: '{n}'")
    return missing


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/pilot.yaml")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    cfg = load_config(args.config)
    ctx = build_ctx(cfg)
    out = ctx.results / "class_overlap.json"
    rows = measure(ctx, torch.device(args.device))
    scores = {c: r["score"] for c, r in rows.items()}
    # Classes or superclasses used by an earlier study are removed before ranking.
    excl_c, excl_s = cfg.get("exclude_classes", []), cfg.get("exclude_superclasses", [])
    ok = allowed_classes(scores, SUPERCLASS_OF, excl_c, excl_s)
    scores = {c: scores[c] for c in ok}
    n_super = len({SUPERCLASS_OF[c] for c in ok})
    ranking = choose_forget_classes(scores, SUPERCLASS_OF, None, k=n_super)  # one per superclass, lowest first
    if cfg["forget_classes"] == "auto":
        chosen, why = ranking[:3], "auto: 3 lowest measured-overlap classes, one per superclass"
    else:
        chosen, why = list(cfg["forget_classes"]), "set by hand in the config"
    write_json(out, {
        "rule": "score = consistency x mean confidence of the ImageNet head on training-split images",
        "rows": rows,
        "ranking_one_per_superclass": ranking,
        "excluded": {"classes": excl_c, "superclasses": excl_s},
        "chosen": chosen,
        "why": why,
        "val_acc_confirmed": False,
        "hand_names_not_found": check_hand_names(),
    })
    print(f"chosen forget classes: {chosen} ({why}); table -> {out}")


if __name__ == "__main__":
    main()
