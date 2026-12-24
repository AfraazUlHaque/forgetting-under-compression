"""Build a self-contained, private Kaggle notebook that runs the tests and a study stage.

The repository's code is embedded in the notebook as a base64 zip, so the notebook needs no
GitHub access. Credentials are never embedded.

Usage:
  python kaggle/build_notebook.py --config configs/pilot.yaml --user <kaggle-username>
  kaggle kernels push -p kaggle/pilot --accelerator NvidiaTeslaT4
  kaggle kernels status <user>/forgetting-compression-pilot
  kaggle kernels output <user>/forgetting-compression-pilot -p kaggle_outputs/pilot

To resume after a session ended early: download the previous output, upload it as a private
dataset, add its slug with --resume-dataset, rebuild and push again.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import zipfile
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.common import load_config  # noqa: E402
INCLUDE = ["src", "scripts", "configs", "tests", "requirements.txt", "PREREGISTRATION.md", "PREREGISTRATION_PRUNING.md",
           "README.md", "COMPUTE_LOG.md", "paper/numbers.tex"]


def bundle() -> str:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for item in INCLUDE:
            p = ROOT / item
            files = [p] if p.is_file() else sorted(p.rglob("*"))
            for f in files:
                if f.is_file() and "__pycache__" not in f.parts and f.suffix != ".pyc":
                    z.write(f, f.relative_to(ROOT).as_posix())
    return base64.b64encode(buf.getvalue()).decode()


def cell(src: str, kind: str = "code") -> dict:
    c = {"cell_type": kind, "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)}
    if kind == "code":
        c.update({"execution_count": None, "outputs": []})
    return c


def build(config: str, user: str, resume_dataset: str | None, stage: str | None) -> Path:
    name = Path(config).stem
    out = ROOT / "kaggle" / name
    out.mkdir(parents=True, exist_ok=True)
    resume = f"/kaggle/input/{resume_dataset.split('/')[-1]}" if resume_dataset else ""
    only = f', "--only", "{stage}"' if stage else ""
    results_dir = load_config(config)["results_dir"]  # e.g. results or results/pruning_pilot
    cells = [
        cell(f"# Forgetting under compression: {name}\nPrivate run. Code is embedded below; see the repo README.", "markdown"),
        cell(f'''
import base64, io, zipfile, os, subprocess, sys, shutil
WORK = "/kaggle/working/repo"
os.makedirs(WORK, exist_ok=True)
zipfile.ZipFile(io.BytesIO(base64.b64decode("{bundle()}"))).extractall(WORK)
os.chdir(WORK)
print(sorted(os.listdir(WORK)))
'''),
        cell('''
# Keep Kaggle's torch; pin only what the code depends on. ToMe is a test reference (CC BY-NC 4.0).
# ToMe's setup.py pins timm==0.4.12, which conflicts with timm 1.0.11; only tome.patch.timm is
# used (in one test), so it is installed without its declared dependencies.
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "timm==1.0.11", "pytest"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps",
                "git+https://github.com/facebookresearch/ToMe"], check=True)
import torch, timm; print(torch.__version__, timm.__version__, torch.cuda.device_count(), "GPU(s)")
'''),
        cell('''
# All tests must pass before any GPU time is spent on training.
r = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests"], capture_output=True, text=True)
print(r.stdout[-4000:], r.stderr[-2000:])
assert r.returncode == 0, "tests failed: stopping"
'''),
        cell(f'''
# Resume support: checkpoints from an earlier session (attached as a dataset) are reused.
RESUME = "{resume}"
if RESUME and os.path.isdir(RESUME):
    for sub in ("results", "checkpoints"):
        src = os.path.join(RESUME, sub)
        if os.path.isdir(src):
            shutil.copytree(src, os.path.join(WORK, sub), dirs_exist_ok=True)
    print("resumed from", RESUME)
'''),
        cell(f'''
subprocess.run([sys.executable, "scripts/run_study.py", "--config", "{config}", "--only", "project"], check=True)
print(open("{results_dir}/compute_projection.json").read())
'''),
        cell(f'''
# A failure here is reported after the outputs are saved (next cell), so a rerun can resume.
STUDY = subprocess.run([sys.executable, "scripts/run_study.py", "--config", "{config}"{only}])
print("exit code", STUDY.returncode)
'''),
        cell('''
# Save outputs (results + final checkpoints) so the next session or the laptop can use them.
OUT = "/kaggle/working/out"
os.makedirs(OUT, exist_ok=True)
shutil.copytree("results", f"{OUT}/results", dirs_exist_ok=True)
# Compact copies (no indentation) of every result file except the large per-image eval files, so
# each stays under Kaggle's 100 KB file-preview limit and can be fetched without the CLI.
import json, pathlib
for f in pathlib.Path("results").rglob("*.json"):
    if "eval" in f.parts:
        continue
    dst = pathlib.Path(OUT, "results_min", f)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(json.loads(f.read_text()), separators=(",", ":")))
if os.path.isdir("figures"):
    shutil.copytree("figures", f"{OUT}/figures", dirs_exist_ok=True)
for root, _, files in os.walk("checkpoints"):
    for f in files:
        if f in ("final.pt", "last.pt", "history.json"):
            dst = os.path.join(OUT, root)
            os.makedirs(dst, exist_ok=True)
            shutil.copy2(os.path.join(root, f), dst)
shutil.rmtree(WORK + "/data", ignore_errors=True)
print(subprocess.run(["du", "-sh", OUT], capture_output=True, text=True).stdout)
assert STUDY.returncode == 0, f"run_study.py failed with exit code {STUDY.returncode}; outputs saved for resume"
'''),
    ]
    nb = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    (out / f"{name}.ipynb").write_text(json.dumps(nb, indent=1))
    meta = {
        "id": f"{user}/forgetting-compression-{name}", "title": f"forgetting-compression-{name}",
        "code_file": f"{name}.ipynb", "language": "python", "kernel_type": "notebook",
        "is_private": True, "enable_gpu": True, "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [resume_dataset] if resume_dataset else [],
        "competition_sources": [], "kernel_sources": [],
    }
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/pilot.yaml")
    ap.add_argument("--user", default="KAGGLE_USERNAME")
    ap.add_argument("--resume-dataset", default=None, help="owner/dataset-slug holding a previous output")
    ap.add_argument("--stage", default=None)
    a = ap.parse_args()
    print(build(a.config, a.user, a.resume_dataset, a.stage))


if __name__ == "__main__":
    main()
