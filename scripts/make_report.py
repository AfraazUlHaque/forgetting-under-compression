"""Write every reported number into README.md, paper/numbers.tex and COMPUTE_LOG.md.

Numbers come only from results/summary_full.json (preferred) or results/summary_pilot.json, and\nthe pruning pilot's results/pruning_pilot/summary_pruning_pilot.json.
Smoke-test results are never read. Anything missing is written as NOT RUN.

Usage: python scripts/make_report.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import ROOT, read_json

NOT_RUN = "NOT RUN"


def pick_summary() -> tuple[str, dict | None]:
    for name in ("full", "pilot"):
        p = ROOT / "results" / f"summary_{name}.json"
        if p.exists():
            return name, read_json(p)
    return "none", None


def headline_r(s: dict, max_drop: float = 5.0) -> int | None:
    """Preregistered headline rate: the largest r at which Original loses <= 5 retained points (ToMe)."""
    o = s["descriptive"]["original"]["tome"]
    ok = [int(r) for r in o if int(r) > 0 and o["0"]["retain_acc"] - o[r]["retain_acc"] <= max_drop]
    return max(ok) if ok else None


def fmt(x: float | None, nd: int = 1) -> str:
    return NOT_RUN if x is None else f"{x:.{nd}f}"


def results_markdown(kind: str, s: dict | None, source: str | None = None) -> str:
    if s is None:
        return (f"**Status: {NOT_RUN}.** No experiment has been run on GPU yet, so there is no finding. "
                "See PROGRESS.md for how to run the pilot.\n")
    r = headline_r(s)
    lines = [f"Source: `{source or f'results/summary_{kind}.json'}` ({len(s['units'])} unit(s): {', '.join(s['units'])}; "
             f"bootstrap: {s['bootstrap']}; {s['multiple_testing']}).", ""]
    if "gate" in s and "primary" not in s["gate"]:
        lines.append(f"**Pilot gate verdict: {s['gate']['verdict']}** (preregistered rule, ToMe rows only). "
                     "One seed decides whether to continue; it does not support a claim.")
        lines.append("")
    lines += ["| model | mode | r | NR acc (pts) | 95% CI | p (raw) | p (Holm) | NR margin | NR probe (pts) |",
              "|---|---|---|---|---|---|---|---|---|"]
    for m, modes in s["nr"].items():
        for mode, cells in modes.items():
            for rr, c in cells.items():
                acc = c["acc"]
                lines.append(f"| {m} | {mode} | {rr} | {acc['point']:+.1f} | [{acc['lo']:+.1f}, {acc['hi']:+.1f}] | "
                             f"{acc['p']:.3f} | {'—' if acc.get('p_holm') is None else format(acc['p_holm'], '.3f')} | {c['margin']['point']:+.2f} | "
                             f"{c['probe']['point']:+.1f} |")
    lines += ["", f"Headline merge rate (largest r where Original loses <= 5 retained points): {r}.",
              "GMACs per r: " + ", ".join(f"r={k}: {v:.3f}" for k, v in s["gmacs"].items())]
    return "\n".join(lines) + "\n"


WORDS = {0: "Zero", 4: "Four", 8: "Eight", 12: "Twelve", 16: "Sixteen"}
MODE_TAG = {"tome": "Tome", "random": "Random", "prune": "Prune", "random_prune": "RandPrune"}
MODE_NAME = {"tome": "ToMe", "random": "random merging", "prune": "attention pruning",
             "random_prune": "random pruning"}
METHOD_LABEL = {"unlearned_rl": "RL", "unlearned_salun": "SalUn", "unlearned_ga": "GA"}
METHOD_TAG = {"unlearned_rl": "Rl", "unlearned_salun": "Salun", "unlearned_ga": "Ga"}
PILOTS = [("tp", "results/summary_pilot.json", "ToMe pilot"),
          ("pp", "results/pruning_pilot/summary_pruning_pilot.json", "pruning pilot")]


def signed(x: float | None, nd: int = 1) -> str:
    return NOT_RUN if x is None else f"{x:+.{nd}f}".replace("-", "$-$")


def pilot_macros(tag: str, s: dict) -> dict[str, str]:
    """Macros for one pilot. Names: <pilot><Mode><Method><Rate>[Lo|Hi|P], e.g. \ppPruneRlEight."""
    m: dict[str, str] = {}
    m[tag + "Units"] = str(len(s["units"]))
    m[tag + "UnitList"] = ", ".join(u.replace("_", " ") for u in s["units"])
    m[tag + "Boot"] = f"{next(iter(next(iter(s['nr'].values())).values()))['4']['acc']['n_boot']:,}"
    for mdl, modes in s["nr"].items():
        for mode, rates in modes.items():
            for r, cell in rates.items():
                k = f"{tag}{MODE_TAG[mode]}{METHOD_TAG[mdl]}{WORDS[int(r)]}"
                a = cell["acc"]
                m[k], m[k + "Lo"], m[k + "Hi"] = signed(a["point"]), signed(a["lo"]), signed(a["hi"])
                m[k + "P"] = fmt(a["p_holm"] if "p_holm" in a else a["p"], 3)
                m[k + "Margin"] = signed(cell["margin"]["point"], 2)
    d = s["descriptive"]
    for mdl in d:
        name = {"original": "Orig", "retrained": "Retr"}.get(mdl, METHOD_TAG.get(mdl, mdl))
        z = d[mdl]["tome"]["0"]
        m[f"{tag}Fa{name}"] = fmt(z["forget_acc"])
        m[f"{tag}Ret{name}"] = fmt(z["retain_acc"])
        m[f"{tag}Mia{name}"] = fmt(z["mia_auroc"], 3)
    o = d["original"]
    for mode in o:
        for r in o[mode]:
            if r != "0":
                m[f"{tag}OrigDrop{MODE_TAG[mode]}{WORDS[int(r)]}"] = fmt(o[mode]["0"]["retain_acc"] - o[mode][r]["retain_acc"])
    for r, g in s["gmacs"].items():
        m[f"{tag}Gmacs{WORDS[int(r)]}"] = fmt(g, 3)
    m[tag + "Gate"] = s["gate"]["verdict"] if "gate" in s else NOT_RUN
    g = s.get("gate", {})
    if "control_difference" in g:
        c = g["control_difference"]
        m[tag + "Diff"], m[tag + "DiffLo"], m[tag + "DiffHi"] = signed(c["point"]), signed(c["lo"]), signed(c["hi"])
        m[tag + "DiffP"] = fmt(c["p"], 3)
        m[tag + "PrimaryR"] = str(g["primary"]["r"])
    ex = s.get("exploratory", {})
    for name, units in ex.get("worst_case_schedule", {}).items():
        for u, x in units.items():
            e = x["nr_acc"]
            m[tag + "WorstNr"], m[tag + "WorstNrLo"], m[tag + "WorstNrHi"] = signed(e["point"]), signed(e["lo"]), signed(e["hi"])
            m[tag + "WorstBudget"] = str(sum(x["schedule"]))
    for name, units in ex.get("int8", {}).items():
        for u, x in units.items():
            e = x["nr_acc"]
            m[tag + "IntNr"], m[tag + "IntNrLo"], m[tag + "IntNrHi"] = signed(e["point"]), signed(e["lo"]), signed(e["hi"])
    return m


def nr_table(tag: str, s: dict, caption: str, label: str) -> str:
    """LaTeX table: accuracy NR [95% CI] for every unlearned model x mode x r (generated)."""
    rates = sorted({int(r) for mdl in s["nr"].values() for mode in mdl.values() for r in mode})
    lines = [r"\begin{table*}[t]\centering\small", r"\begin{tabular}{ll" + "c" * len(rates) + "}", r"\toprule",
             "Unlearning & Reduction & " + " & ".join(f"$r={r}$" for r in rates) + r" \\", r"\midrule"]
    for mdl, modes in s["nr"].items():
        for mode, cells in modes.items():
            row = []
            for r in rates:
                a = cells[str(r)]["acc"]
                star = "$^\\dagger$" if a.get("p_holm", 1) < 0.05 else ""
                row.append(f"{signed(a['point'])} [{signed(a['lo'])}, {signed(a['hi'])}]{star}")
            lines.append(f"{METHOD_LABEL[mdl]} & {MODE_NAME[mode]} & " + " & ".join(row) + r" \\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}", f"\\caption{{{caption}}}\\label{{{label}}}", r"\end{table*}"]
    return "% Generated by scripts/make_report.py. Do not edit.\n" + "\n".join(lines) + "\n"


def compute_hours() -> dict[str, str]:
    out, total = {}, 0.0
    for tag, rel in (("tp", "results"), ("pp", "results/pruning_pilot")):
        p = ROOT / rel / "session_log.json"
        h = sum(e["wall_hours"] for e in read_json(p) if e["gpus"]) if p.exists() else 0.0
        out[tag + "Hours"] = fmt(h, 2)
        total += h
    out["totalHours"] = fmt(total, 2)
    return out


def sci(x: float) -> str:
    m, e = f"{x:.0e}".split("e")
    return f"${m}\\times10^{{{int(e)}}}$"


def design_macros() -> dict[str, str]:
    """Design constants, read from configs, run records and code defaults (not typed in the paper)."""
    import inspect
    from src.common import load_config
    from src.decisions import primary_gate
    out: dict[str, str] = {}
    run = read_json(ROOT / "results/pruning_pilot/runs/original_s1.json")
    out["trainEpochs"] = str(run["train_cfg"]["epochs"])
    out["trainLr"] = sci(run["train_cfg"]["lr"])
    out["trainImages"] = f"{run['n_train_images']:,}"
    out["dedupVal"] = str(run["dedup"]["val_removed_identical_to_test"])
    out["dedupTrain"] = str(run["dedup"]["train_removed_identical_to_val_or_test"])
    cfg = load_config(ROOT / "configs/pruning_pilot.yaml")
    out["selectTol"] = f"{cfg['unlearn']['select_tol']:g}"
    out["ppSeeds"] = " and ".join(str(x) for x in cfg["seeds"])
    out["ppRates"] = ", ".join(str(r) for r in cfg["merge_rates"])
    out["ppExcludedClasses"] = " and ".join(c.replace("_", " ") for c in cfg["exclude_classes"])
    out["ppExcludedSuper"] = " and ".join(c.replace("_", " ") for c in cfg["exclude_superclasses"])
    out["ppClasses"] = " and ".join(read_json(ROOT / "results/pruning_pilot/class_overlap.json")["confirmed"])
    out["tpClass"] = read_json(ROOT / "results/class_overlap.json")["confirmed"][0].replace("_", " ")
    defaults = {k: v.default for k, v in inspect.signature(primary_gate).parameters.items()
                if v.default is not inspect.Parameter.empty}
    out["gateMinNr"], out["gateMaxDrop"] = f"{defaults['min_nr']:g}", f"{defaults['max_orig_drop']:g}"
    ov = read_json(ROOT / "results/pruning_pilot/class_overlap.json")
    out["ppRejected"] = "; ".join(x.replace("_", " ") for x in ov["confirmation_log"])
    ov0 = read_json(ROOT / "results/class_overlap.json")
    out["tpRejected"] = "; ".join(x.replace("_", " ") for x in ov0.get("confirmation_log", []))
    man = read_json(ROOT / "results/pruning_pilot/manifest.json")
    out["ppTrainRuns"] = str(sum(1 for k, v in man.items() if k.startswith(("original", "retrained")) and v["status"] == "done"))
    return out


def write_paper_numbers() -> None:
    macros: dict[str, str] = {}
    for tag, rel, label in PILOTS:
        p = ROOT / rel
        if not p.exists():
            continue
        s = read_json(p)
        macros.update(pilot_macros(tag, s))
        units = ", ".join(u.replace("_", " ") for u in s["units"])
        boot = "image-level paired bootstrap" if len(s["units"]) == 1 else "two-level bootstrap over units, then images"
        fam = s["multiple_testing"].replace("_", " ")
        n_sig = sum(1 for mdl in s["nr"].values() for mode in mdl.values() for c in mode.values()
                    if c["acc"].get("p_holm", 1) < 0.05)
        cap = (f"{label[0].upper() + label[1:]} (units: {units}; {boot}). Net recovery (NR) of forget-class test "
               f"accuracy in points with 95\\% CI. {fam}; $^\\dagger$: Holm-adjusted $p<0.05$ ({n_sig} cell(s)).")
        (ROOT / "paper" / f"table_{tag}.tex").write_text(nr_table(tag, s, cap, f"tab:{tag}"), encoding="utf-8")
    macros.update(compute_hours())
    macros.update(design_macros())
    body = "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(macros.items()))
    (ROOT / "paper" / "numbers.tex").write_text(
        "% Generated by scripts/make_report.py from results/**/*.json. Do not edit.\n" + body, encoding="utf-8")


STUDY_DIRS = [("original study (ToMe)", "results"), ("pruning pilot", "results/pruning_pilot")]


def compute_markdown() -> str:
    lines, wall_all = [], 0.0
    for label, rel in STUDY_DIRS:
        res = ROOT / rel
        if not res.exists():
            continue
        lines.append(f"**{label}** (`{rel}/`)")
        p = res / "compute_projection.json"
        if p.exists():
            j = read_json(p)
            lines.append(f"- Measured on {j['measured_on']}: {j['measured_sec_per_step']:.3f} s/step at batch "
                         f"{j['batch_size']}; projected {j['projected_gpu_hours_training']:.2f} GPU-h for "
                         f"{j['n_training_runs']} training runs ({j['timestamp']}).")
        else:
            lines.append(f"- Timing projection: {NOT_RUN}.")
        p = res / "session_log.json"
        if p.exists():
            wall = gpu_h = 0.0
            for e in read_json(p):
                if not e["gpus"]:  # local CPU stages (e.g. report) use no GPU quota
                    continue
                wall += e["wall_hours"]
                gpu_h += e["wall_hours"] * e["gpus"]
                lines.append(f"- {e['finished']}: {e['config']} / {e['stage']} on {e['gpus']} GPU(s) "
                             f"({e['gpu_name']}), {e['wall_hours']:.2f} h wall")
            wall_all += wall
            lines.append(f"- Session wall-clock (Kaggle quota) logged here: {wall:.2f} h "
                         f"(GPU-hours summed over GPUs: {gpu_h:.2f}).")
        else:
            lines.append(f"- GPU sessions: {NOT_RUN}.")
        lines.append("")
    lines.append(f"- **Kaggle GPU quota used by logged sessions, all studies: {wall_all:.2f} h.** Runs that "
                 "failed before the study script wrote its log are recorded by hand below.")
    return "\n".join(lines) + "\n"


def pruning_markdown() -> str:
    p = ROOT / "results" / "pruning_pilot" / "summary_pruning_pilot.json"
    if not p.exists():
        return f"**Status: {NOT_RUN}.** See PREREGISTRATION_PRUNING.md for the design.\n"
    s = read_json(p)
    g = s["gate"]
    pr = g["primary"]
    lines = [f"**Pruning-pilot gate verdict: {g['verdict']}** (PREREGISTRATION_PRUNING.md, Section 6). "
             f"Primary: NR of X accuracy for `{pr['model']}` under `{pr['mode']}` at r = {pr['r']}.", "",
             f"- Primary NR: {g['nr_acc']['point']:+.1f} points, 95% CI [{g['nr_acc']['lo']:+.1f}, "
             f"{g['nr_acc']['hi']:+.1f}], Holm p = {g['nr_acc'].get('p_holm', float('nan')):.3f}.",
             f"- NR({pr['mode']}) - NR({pr['control']}): {g['control_difference']['point']:+.1f} points, "
             f"95% CI [{g['control_difference']['lo']:+.1f}, {g['control_difference']['hi']:+.1f}].",
             f"- Original's retained-accuracy loss under {pr['mode']} at r = {pr['r']}: "
             f"{g['orig_retain_drop']:.2f} points.",
             "- Checks: " + ", ".join(f"{k} = {v}" for k, v in g["checks"].items()), ""]
    body = results_markdown("pruning_pilot", s, source="results/pruning_pilot/summary_pruning_pilot.json")
    return "\n".join(lines) + "\n" + body


def summary_markdown() -> str:
    """Two-pilot summary for the top of the README (generated; plain-text numbers)."""
    paths = {tag: ROOT / rel for tag, rel, _ in PILOTS}
    if not all(p.exists() for p in paths.values()):
        return f"**Status: {NOT_RUN}** for at least one pilot."
    tp, pp = read_json(paths["tp"]), read_json(paths["pp"])

    def cell(s, mode, r, mdl="unlearned_rl"):
        a = s["nr"][mdl][mode][str(r)]["acc"]
        return f"{a['point']:+.1f} points (95% CI [{a['lo']:+.1f}, {a['hi']:+.1f}])"

    g = pp["gate"]
    r = g["primary"]["r"]
    c = g["control_difference"]
    return "\n".join([
        "Two preregistered pilots, both **NO-GO**. Token reduction did not bring a forgotten class back.",
        "",
        f"1. **ToMe pilot** ({len(tp['units'])} unit: {', '.join(tp['units'])}). Token merging made the forgotten "
        f"class look *more* forgotten, not less: net recovery at r = 12 was {cell(tp, 'tome', 12)}. "
        f"Gate: {tp['gate']['verdict']}. An exploratory arm, attention pruning, gave {cell(tp, 'prune', 8)} at r = 8.",
        f"2. **Pruning pilot** ({len(pp['units'])} new units: {', '.join(pp['units'])}). That lead, preregistered "
        f"as the primary question, did not replicate: {cell(pp, 'prune', r)} at r = {r}. Attention pruning did beat "
        f"random pruning ({c['point']:+.1f} points, CI [{c['lo']:+.1f}, {c['hi']:+.1f}]), but the gap comes from random pruning *lowering* the "
        f"unlearned model's leftover accuracy on X ({cell(pp, 'random_prune', r)}), not from X coming back. Gate: {g['verdict']}.",
        "",
        f"Neither single-unit effect from pilot 1 survived pilot 2 (ToMe r = 12: {cell(pp, 'tome', 12)}). "
        "Image-level intervals from one (seed, class) unit understated the uncertainty. "
        "Paper: [paper/main.pdf](paper/main.pdf).",
    ]) + "\n"


def replace_block(path: Path, tag: str, body: str) -> None:
    text = path.read_text(encoding="utf-8")
    pat = re.compile(rf"(<!-- {tag}:START -->\n).*?(<!-- {tag}:END -->)", re.S)
    if not pat.search(text):
        raise RuntimeError(f"markers for {tag} missing in {path}")
    path.write_text(pat.sub(lambda m: m.group(1) + body + m.group(2), text), encoding="utf-8")


def main() -> None:
    kind, s = pick_summary()
    replace_block(ROOT / "README.md", "RESULTS", results_markdown(kind, s))
    write_paper_numbers()
    replace_block(ROOT / "README.md", "PRUNING", pruning_markdown())
    replace_block(ROOT / "README.md", "SUMMARY", summary_markdown())
    replace_block(ROOT / "COMPUTE_LOG.md", "COMPUTE", compute_markdown())
    print(f"report written from: {kind}")


if __name__ == "__main__":
    main()
