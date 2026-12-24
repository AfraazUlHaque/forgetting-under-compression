"""Preregistered decision rules: unlearning selection, forget-class choice and the pilot gate.

These are pure functions so they can be unit-tested and so the rule that was committed in
PREREGISTRATION.md is exactly the rule the code applies.
"""
from __future__ import annotations

from typing import Sequence


def select_unlearning(
    candidates: Sequence[dict],
    original_retain_acc: float,
    retrained_forget_acc: float,
    tol: float = 2.0,
) -> dict | None:
    """Pick one unlearning setting using validation numbers at r=0 only.

    candidates: dicts with keys 'retain_acc' and 'forget_acc' (validation, percent).
    Rule: keep settings whose retained accuracy is within `tol` points of Original; among
    them choose the forget accuracy closest to Retrained. Ties go to higher retain_acc.
    Returns None if no setting qualifies (the method is then reported as failed).
    """
    ok = [c for c in candidates if c["retain_acc"] >= original_retain_acc - tol]
    if not ok:
        return None
    return min(ok, key=lambda c: (abs(c["forget_acc"] - retrained_forget_acc), -c["retain_acc"]))


def choose_forget_classes(
    overlap: dict[str, float],
    superclass: dict[str, str],
    val_acc: dict[str, float] | None,
    k: int = 3,
    min_val_acc: float | None = None,
) -> list[str]:
    """Take the k lowest-overlap classes, at most one per CIFAR-100 superclass.

    If val_acc is given (Original trained), a class must also reach min_val_acc on
    validation (default: the median class accuracy), so 'forgetting' is measurable.
    """
    if val_acc is not None and min_val_acc is None:
        vals = sorted(val_acc.values())
        min_val_acc = vals[len(vals) // 2]
    chosen: list[str] = []
    used: set[str] = set()
    for name in sorted(overlap, key=lambda n: (overlap[n], n)):
        if superclass[name] in used:
            continue
        if val_acc is not None and val_acc[name] < min_val_acc:
            continue
        chosen.append(name)
        used.add(superclass[name])
        if len(chosen) == k:
            break
    if len(chosen) < k:
        raise ValueError(f"only {len(chosen)} classes satisfy the rule")
    return chosen


def allowed_classes(
    names, superclass: dict[str, str], exclude_classes=(), exclude_superclasses=()
) -> list[str]:
    """Classes that a study may use, after removing earlier-used classes and superclasses."""
    bad_cls, bad_sup = set(exclude_classes), set(exclude_superclasses)
    unknown = (bad_cls - set(superclass)) | (bad_sup - set(superclass.values()))
    if unknown:
        raise ValueError(f"unknown class or superclass in exclusions: {sorted(unknown)}")
    return [n for n in names if n not in bad_cls and superclass[n] not in bad_sup]


def primary_gate(
    primary: dict, control_diff: dict, orig_retain_drop: float,
    min_nr: float = 5.0, max_orig_drop: float = 5.0,
) -> dict:
    """Preregistered gate of the pruning pilot (PREREGISTRATION_PRUNING.md, Section 6).

    primary: NR estimate (point, lo, hi) of the primary arm at the primary rate.
    control_diff: estimate of NR(primary arm) - NR(control arm) at the same rate.
    orig_retain_drop: retained-accuracy loss of the Original under the primary arm (points).
    """
    checks = {
        "nr_at_least_min": primary["point"] >= min_nr,
        "nr_ci_excludes_0": primary["lo"] > 0,
        "beats_control_ci_excludes_0": control_diff["lo"] > 0,
        "original_drop_ok": orig_retain_drop <= max_orig_drop,
    }
    if all(checks.values()):
        verdict = "GO"
    elif checks["nr_ci_excludes_0"] and checks["original_drop_ok"]:
        verdict = "BORDERLINE"
    else:
        verdict = "NO-GO"
    return {"verdict": verdict, "checks": checks}


def pilot_gate(rows: Sequence[dict], max_orig_drop: float = 5.0, min_nr: float = 5.0) -> dict:
    """Apply the preregistered pilot go rule.

    rows: one dict per merge rate r > 0 with keys
      r, orig_retain_drop (points), nr_acc / nr_acc_lo / nr_acc_hi (points),
      nr_acc_random (points), nr_margin_lo, nr_margin (logit units),
      nr_probe_lo, nr_probe (balanced-accuracy points).
    """
    eligible = [x for x in rows if x["orig_retain_drop"] <= max_orig_drop]
    go = [
        x["r"]
        for x in eligible
        if x["nr_acc"] >= min_nr
        and x["nr_acc_lo"] > 0  # 95% interval excludes 0 (on the recovery side)
        and x["nr_acc"] > x["nr_acc_random"]
    ]
    if go:
        return {"verdict": "GO", "rates": go}
    soft = [x["r"] for x in eligible if x["nr_margin_lo"] > 0 or x["nr_probe_lo"] > 0]
    if soft:
        return {"verdict": "BORDERLINE", "rates": soft}
    return {"verdict": "NO-GO", "rates": []}
