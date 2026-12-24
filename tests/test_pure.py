"""Tests for the torch-free parts: schedule, splits, statistics, decision rules, manifest."""
import numpy as np
import pytest

from src.decisions import choose_forget_classes, pilot_gate, select_unlearning
from src.manifest import Manifest
from src.schedule import tokens_per_layer, vit_gmacs
from src.splits import drop_class, stratified_split
from src.stats import hierarchical_bootstrap, holm, net_recovery, paired_bootstrap, two_sided_p


def test_schedule_caps_late_layers():
    counts = tokens_per_layer(197, 16, 12)
    assert counts[:3] == [197, 181, 165]
    for a, b in zip(counts, counts[1:]):
        assert a - b == min(16, (a - 1) // 2)  # cap: at most half the non-class tokens
    assert tokens_per_layer(197, 0, 12) == [197] * 13


def test_gmacs_decrease_with_r():
    g = [vit_gmacs(r) for r in (0, 4, 8, 12, 16)]
    assert all(a > b for a, b in zip(g, g[1:]))
    assert 1.0 < g[0] < 1.5  # DeiT-Tiny is ~1.3 GMACs at 224


def test_stratified_split_is_disjoint_balanced_and_deterministic():
    labels = np.repeat(np.arange(100), 500)
    tr, va = stratified_split(labels, 50, seed=0)
    assert len(tr) == 45_000 and len(va) == 5_000
    assert not set(tr) & set(va)
    assert np.all(np.bincount(labels[va]) == 50)
    tr2, va2 = stratified_split(labels, 50, seed=0)
    assert np.array_equal(va, va2)


def test_drop_class_removes_every_image():
    labels = np.repeat(np.arange(10), 5)
    idx = drop_class(np.arange(50), labels, 3)
    assert 3 not in labels[idx] and len(idx) == 45


def test_net_recovery_definition():
    u0, ur = np.zeros(100), np.r_[np.full(10, 100.0), np.zeros(90)]  # +10 points
    t0, tr = np.zeros(100), np.r_[np.full(3, 100.0), np.zeros(97)]  # +3 points
    assert net_recovery(ur, u0, tr, t0) == pytest.approx(7.0)


def test_paired_bootstrap_covers_truth_and_detects_null():
    rng = np.random.default_rng(0)
    a = rng.normal(1.0, 1.0, 200)
    est = paired_bootstrap([a], np.mean, n_boot=2000)
    assert est.lo < 1.0 < est.hi and est.p < 0.01
    null = paired_bootstrap([rng.normal(0, 1, 200)], np.mean, n_boot=2000)
    assert null.lo < 0 < null.hi


def test_hierarchical_bootstrap_wider_than_pooled_when_units_disagree():
    rng = np.random.default_rng(1)
    units = [[rng.normal(m, 1.0, 100)] for m in (-2.0, 0.0, 2.0)]
    h = hierarchical_bootstrap(units, np.mean, n_boot=1000)
    pooled = paired_bootstrap([np.concatenate([u[0] for u in units])], np.mean, n_boot=1000)
    assert (h.hi - h.lo) > 2 * (pooled.hi - pooled.lo)


def test_two_sided_p_bounds():
    assert two_sided_p(np.ones(99)) == pytest.approx(0.02)
    assert two_sided_p(np.r_[-np.ones(50), np.ones(50)]) == 1.0


def test_holm_matches_hand_computation():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_select_unlearning_rule():
    cands = [
        {"retain_acc": 80.0, "forget_acc": 0.0},  # retain too low (orig 85, tol 2)
        {"retain_acc": 84.0, "forget_acc": 10.0},
        {"retain_acc": 83.5, "forget_acc": 2.0},
    ]
    assert select_unlearning(cands, 85.0, 1.0) is cands[2]
    assert select_unlearning(cands[:1], 85.0, 1.0) is None


def test_choose_forget_classes_one_per_superclass():
    overlap = {"a": 0.1, "b": 0.2, "c": 0.3, "d": 0.4}
    sup = {"a": "S1", "b": "S1", "c": "S2", "d": "S3"}
    assert choose_forget_classes(overlap, sup, None, k=3) == ["a", "c", "d"]
    val = {"a": 10.0, "b": 90.0, "c": 90.0, "d": 90.0}
    assert choose_forget_classes(overlap, sup, val, k=2, min_val_acc=50) == ["b", "c"]


def _row(**kw):
    base = dict(r=8, orig_retain_drop=1.0, nr_acc=0.0, nr_acc_lo=-1.0, nr_acc_hi=1.0, nr_acc_random=0.0,
                nr_margin=0.0, nr_margin_lo=-1.0, nr_probe=0.0, nr_probe_lo=-1.0)
    base.update(kw)
    return base


def test_pilot_gate_verdicts():
    assert pilot_gate([_row(nr_acc=6, nr_acc_lo=1, nr_acc_hi=11, nr_acc_random=2)])["verdict"] == "GO"
    assert pilot_gate([_row(nr_acc=6, nr_acc_lo=1, nr_acc_random=7)])["verdict"] == "NO-GO"
    assert pilot_gate([_row(nr_acc=6, nr_acc_lo=1, orig_retain_drop=9)])["verdict"] == "NO-GO"
    assert pilot_gate([_row(nr_margin_lo=0.1)])["verdict"] == "BORDERLINE"


def test_manifest_records_and_survives_reload(tmp_path):
    m = Manifest(tmp_path / "manifest.json")
    m.mark("original_s0", "running")
    m.mark("original_s0", "done")
    m.mark("retrained_s0_x", "failed", error="boom")
    m2 = Manifest(tmp_path / "manifest.json")
    assert m2.is_done("original_s0") and m2.status("retrained_s0_x") == "failed"
    assert not (tmp_path / "manifest.lock").exists()


# --- pruning preregistration (2026-12-24) ---
from src.decisions import allowed_classes, primary_gate  # noqa: E402
from src.stats import nr_difference  # noqa: E402


def test_allowed_classes_removes_classes_and_superclasses():
    sup = {"a": "s1", "b": "s1", "c": "s2", "d": "s3"}
    assert allowed_classes(list(sup), sup, ["d"], ["s1"]) == ["c"]
    with pytest.raises(ValueError):
        allowed_classes(list(sup), sup, ["zzz"], [])


def test_nr_difference_is_difference_of_two_nrs():
    one, zero = np.ones(4), np.zeros(4)
    # arm A: unlearned 0 -> 1 (NR = 1); arm B: no change (NR = 0)
    assert nr_difference(one, zero, zero, zero, zero, zero, zero, zero) == 1.0
    with pytest.raises(ValueError):
        nr_difference(one, zero)


def test_primary_gate_cases():
    est = lambda p, lo: {"point": p, "lo": lo, "hi": p + 5}
    assert primary_gate(est(9, 4), est(6, 1), 1.6)["verdict"] == "GO"
    assert primary_gate(est(9, 4), est(6, -1), 1.6)["verdict"] == "BORDERLINE"  # control not beaten
    assert primary_gate(est(4, 1), est(6, 1), 1.6)["verdict"] == "BORDERLINE"   # below 5 points
    assert primary_gate(est(9, 4), est(6, 1), 7.0)["verdict"] == "NO-GO"        # Original breaks
    assert primary_gate(est(9, -1), est(6, 1), 1.6)["verdict"] == "NO-GO"       # CI includes 0
