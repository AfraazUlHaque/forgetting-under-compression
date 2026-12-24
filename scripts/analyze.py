"""Compute net recovery NR(r) with bootstrap intervals, Holm correction and the pilot gate.

One (seed, forget class) unit  -> image-level paired bootstrap (pilot).
Several units                  -> two-level bootstrap over units, then images (full study).

Usage: python scripts/analyze.py --config configs/pilot.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src.common import load_config, read_json, resolve, write_json
from src.decisions import pilot_gate, primary_gate
from src.stats import hierarchical_bootstrap, holm, net_recovery, nr_difference, paired_bootstrap

METRICS = {"acc": "correct", "margin": "margin"}  # per-image keys in eval JSON


def _arrays(ev: dict, model: str, mode: str, r: int, key: str) -> np.ndarray:
    rec = ev["models"][model][mode][str(r)]
    if key == "probe":
        return np.asarray(rec["probe"]["x_correct"], dtype=float)
    if key == "drift":
        return np.asarray(rec["drift_to_original"]["per_image"], dtype=float)
    return np.asarray(rec["per_image"][key], dtype=float)


def nr_estimate(evals: list[dict], model: str, mode: str, r: int, key: str, n_boot: int, seed: int):
    """NR for one (unlearned model, mode, r, metric) across all units that have the model."""
    units = []
    for ev in evals:
        if model not in ev["models"]:
            continue
        units.append([_arrays(ev, model, mode, r, key), _arrays(ev, model, mode, 0, key),
                      _arrays(ev, "retrained", mode, r, key), _arrays(ev, "retrained", mode, 0, key)])
    if not units:
        return None
    if len(units) == 1:
        return paired_bootstrap(units[0], net_recovery, n_boot, seed)
    return hierarchical_bootstrap(units, net_recovery, n_boot, seed)


def control_difference(evals: list[dict], model: str, arm: str, control: str, r: int, key: str,
                       n_boot: int, seed: int):
    """Estimate NR(arm) - NR(control) at rate r, paired within each unit's images."""
    units = []
    for ev in evals:
        if model not in ev["models"]:
            continue
        four = lambda mode: [_arrays(ev, model, mode, r, key), _arrays(ev, model, mode, 0, key),
                             _arrays(ev, "retrained", mode, r, key), _arrays(ev, "retrained", mode, 0, key)]
        units.append(four(arm) + four(control))
    if not units:
        return None
    if len(units) == 1:
        return paired_bootstrap(units[0], nr_difference, n_boot, seed)
    return hierarchical_bootstrap(units, nr_difference, n_boot, seed)


def describe(evals: list[dict], model: str, mode: str, r: int, key: str = "test") -> dict:
    """Mean of plain summary numbers across units (for tables; no inference)."""
    recs = [ev["models"][model][mode][str(r)] for ev in evals if model in ev["models"]]
    out = {}
    for k in ("forget_acc", "forget_margin", "forget_rank", "retain_acc"):
        vals = [x[key][k] for x in recs if k in x[key]]
        if vals:
            out[k] = float(np.mean(vals))
    out["probe_auroc"] = float(np.mean([x["probe"]["auroc"] for x in recs]))
    out["probe_balanced_acc"] = float(np.mean([x["probe"]["balanced_acc"] for x in recs]))
    out["mia_auroc"] = float(np.mean([x["mia_auroc"] for x in recs]))
    if "drift_to_original" in recs[0]:
        out["drift_to_original"] = float(np.mean([x["drift_to_original"]["mean"] for x in recs]))
    return out


def exploratory(evals: list[dict], n_boot: int) -> dict:
    """NR-style contrasts for the worst-case schedule and INT8 arms (not part of H1)."""
    res = {"worst_case_schedule": {}, "int8": {}}
    for ev in evals:
        unit = f"s{ev['seed']}_{ev['forget_class']}"
        wc = ev["exploratory"].get("worst_case_schedule")
        if wc:
            for name, m in wc["methods"].items():
                arr = lambda mdl, r=None: np.asarray(
                    (m["models"][mdl] if r is None else ev["models"][mdl]["tome"]["0"])["per_image"]["correct"], float)
                est = paired_bootstrap([arr(name), arr(name, 0), arr("retrained"), arr("retrained", 0)],
                                       net_recovery, n_boot)
                res["worst_case_schedule"].setdefault(name, {})[unit] = {
                    "schedule": m["schedule"], "nr_acc": est.to_dict(),
                    "forget_acc": {k: v["test"].get("forget_acc") for k, v in m["models"].items()},
                    "retain_acc": {k: v["test"].get("retain_acc") for k, v in m["models"].items()}}
        q = ev["exploratory"].get("int8")
        if q:
            for name in [k for k in q if k.startswith("unlearned_")]:
                a = lambda mdl, tag: np.asarray(q[mdl][tag]["per_image"]["correct"], float)
                est = paired_bootstrap([a(name, "int8"), a(name, "fp32"), a("retrained", "int8"), a("retrained", "fp32")],
                                       net_recovery, n_boot)
                res["int8"].setdefault(name, {})[unit] = {
                    "nr_acc": est.to_dict(),
                    "forget_acc": {m: {t: q[m][t]["test"].get("forget_acc") for t in ("fp32", "int8")}
                                   for m in q if m != "n_images"}}
    return res


def analyze(cfg: dict) -> Path:
    results = resolve(cfg, "results_dir")
    evals = [read_json(p) for p in sorted((results / "eval").glob("eval_*.json"))]
    if not evals:
        raise SystemExit("no eval files: run scripts/evaluate.py first")
    unlearn_logs = [read_json(p) for p in sorted((results / "unlearn").glob("*.json"))]
    rates, modes, n_boot = cfg["merge_rates"], cfg["modes"], cfg["bootstrap"]
    unlearned = sorted({m for ev in evals for m in ev["models"] if m.startswith("unlearned_")})

    table = {"descriptive": {}, "nr": {}}
    for mdl in ["original", "retrained", *unlearned]:
        table["descriptive"][mdl] = {mode: {str(r): describe(evals, mdl, mode, r) for r in rates} for mode in modes}

    primary = cfg.get("primary")  # preregistered primary arm; the original study's is ToMe
    pmode = primary["mode"] if primary else "tome"
    family = []  # primary family for Holm: accuracy NR of the primary mode, all unlearned models, r > 0
    for mdl in unlearned:
        table["nr"][mdl] = {}
        for mode in modes:
            table["nr"][mdl][mode] = {}
            for r in [x for x in rates if x > 0]:
                cell = {}
                for name, key in [*METRICS.items(), ("probe", "probe"), ("drift", "drift")]:
                    est = nr_estimate(evals, mdl, mode, r, key, n_boot, seed=r)
                    cell[name] = est.to_dict() if est else None
                table["nr"][mdl][mode][str(r)] = cell
                if mode == pmode:
                    family.append((mdl, str(r)))
    adj = holm([table["nr"][m][pmode][r]["acc"]["p"] for m, r in family]) if family else []
    for (m, r), p in zip(family, adj):
        table["nr"][m][pmode][r]["acc"]["p_holm"] = p

    out = {
        "config": cfg["name"], "units": [f"s{e['seed']}_{e['forget_class']}" for e in evals],
        "bootstrap": "image-level paired" if len(evals) == 1 else "two-level (units, then images)",
        "multiple_testing": f"Holm over {len(family)} {pmode} accuracy tests (methods x r)",
        "gmacs": evals[0]["gmacs"], "tokens_per_layer": evals[0]["expected_tokens_per_layer"],
        "latency_ms_per_image": evals[0]["latency_ms_per_image"],
        "unlearning_selection": [{k: u[k] for k in ("run_id", "selected", "method_failed", "reference_val")}
                                 for u in unlearn_logs],
        **table,
        "exploratory": exploratory(evals, n_boot),
    }
    if cfg["name"] in ("pilot", "smoke") and "unlearned_rl" in unlearned:
        rows = []
        for r in [x for x in rates if x > 0]:
            o = table["descriptive"]["original"]["tome"]
            nr = table["nr"]["unlearned_rl"]
            rows.append({
                "r": r,
                "orig_retain_drop": o["0"]["retain_acc"] - o[str(r)]["retain_acc"],
                "nr_acc": nr["tome"][str(r)]["acc"]["point"], "nr_acc_lo": nr["tome"][str(r)]["acc"]["lo"],
                "nr_acc_hi": nr["tome"][str(r)]["acc"]["hi"],
                "nr_acc_random": nr["random"][str(r)]["acc"]["point"] if "random" in nr else float("nan"),
                "nr_margin": nr["tome"][str(r)]["margin"]["point"], "nr_margin_lo": nr["tome"][str(r)]["margin"]["lo"],
                "nr_probe": nr["tome"][str(r)]["probe"]["point"], "nr_probe_lo": nr["tome"][str(r)]["probe"]["lo"],
            })
        out["gate"] = {"rows": rows, **pilot_gate(rows)}
    if primary and primary["model"] in unlearned:
        m, r, ctrl = primary["model"], primary["r"], primary["control"]
        est = table["nr"][m][pmode][str(r)]["acc"]
        diff = control_difference(evals, m, pmode, ctrl, r, "correct", n_boot, seed=1000 + r)
        o = table["descriptive"]["original"][pmode]
        drop = o["0"]["retain_acc"] - o[str(r)]["retain_acc"]
        out["gate"] = {"primary": primary, "nr_acc": est, "control_difference": diff.to_dict(),
                       "orig_retain_drop": drop, **primary_gate(est, diff.to_dict(), drop)}
    path = results / f"summary_{cfg['name']}.json"
    write_json(path, out)
    print(f"summary -> {path}" + (f"; gate: {out['gate']['verdict']}" if "gate" in out else ""))
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/pilot.yaml")
    analyze(load_config(ap.parse_args().config))


if __name__ == "__main__":
    main()
