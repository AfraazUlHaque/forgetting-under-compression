"""Rebuild every figure from results/summary_*.json (one command, no GPU).

Smoke-test summaries are drawn into results/smoke/figures/ only, never into figures/.

Usage: python scripts/make_figures.py --config configs/pilot.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.common import ROOT, load_config, read_json, resolve

COLORS = {"tome": "#2a6fdb", "random": "#9a9a9a", "prune": "#e07b22", "random_prune": "#c9a27a",
          "original": "#222222", "retrained": "#2e9e5b"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def _rates(s: dict) -> list[int]:
    return sorted(int(r) for r in s["gmacs"])


def fig_net_recovery(s: dict, out: Path, metric: str = "acc", ylabel: str = "Net recovery of X (points)") -> None:
    """Main figure: NR(r) with 95% CI, ToMe vs random merging vs attention pruning."""
    methods = sorted(s["nr"])
    fig, axes = plt.subplots(1, len(methods), figsize=(4.2 * len(methods), 3.4), squeeze=False)
    for ax, m in zip(axes[0], methods):
        for mode, cells in s["nr"][m].items():
            rs = sorted(int(r) for r in cells)
            pts = [cells[str(r)][metric] for r in rs]
            xs = [0] + rs
            ys = [0] + [p["point"] for p in pts]
            lo = [0] + [p["lo"] for p in pts]
            hi = [0] + [p["hi"] for p in pts]
            ax.plot(xs, ys, "o-", color=COLORS[mode], label=mode)
            ax.fill_between(xs, lo, hi, color=COLORS[mode], alpha=0.15)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_title(m.replace("unlearned_", "unlearned: "))
        ax.set_xlabel("tokens removed per layer r  (GMACs: " + ", ".join(f"{s['gmacs'][str(r)]:.2f}" for r in _rates(s)) + ")",
                      fontsize=8)
        ax.set_ylabel(ylabel)
    axes[0][0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_forget_acc(s: dict, out: Path) -> None:
    """Raw forget accuracy and retained accuracy vs r for every model (no inference)."""
    modes = list(s["descriptive"]["original"])
    fig, axes = plt.subplots(2, len(modes), figsize=(4 * len(modes), 6), squeeze=False, sharex=True)
    for j, mode in enumerate(modes):
        for mdl, d in s["descriptive"].items():
            rs = sorted(int(r) for r in d[mode])
            color = COLORS.get(mdl)
            ls = "-" if mdl in ("original", "retrained") else "--"
            axes[0][j].plot(rs, [d[mode][str(r)].get("forget_acc", float("nan")) for r in rs], ls, marker="o",
                            color=color, label=mdl)
            axes[1][j].plot(rs, [d[mode][str(r)].get("retain_acc", float("nan")) for r in rs], ls, marker="o",
                            color=color, label=mdl)
        axes[0][j].set_title(mode)
        axes[0][j].set_ylabel("forget-class test acc (%)")
        axes[1][j].set_ylabel("retained test acc (%)")
        axes[1][j].set_xlabel("tokens removed per layer r")
    axes[0][0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/pilot.yaml")
    cfg = load_config(ap.parse_args().config)
    summary = resolve(cfg, "results_dir") / f"summary_{cfg['name']}.json"
    s = read_json(summary)
    out = (resolve(cfg, "results_dir") / "figures") if cfg["name"].startswith("smoke") else ROOT / "figures"
    out.mkdir(parents=True, exist_ok=True)
    name = cfg["name"]
    fig_net_recovery(s, out / f"{name}_net_recovery_acc.png")
    fig_net_recovery(s, out / f"{name}_net_recovery_margin.png", "margin", "Net recovery of X logit margin")
    fig_net_recovery(s, out / f"{name}_net_recovery_probe.png", "probe", "Net recovery, linear-probe recall of X (points)")
    fig_net_recovery(s, out / f"{name}_drift_to_original.png", "drift", "Net drift back to Original (cosine)")
    fig_forget_acc(s, out / f"{name}_accuracy_vs_r.png")
    print(f"figures -> {out}")


if __name__ == "__main__":
    main()
