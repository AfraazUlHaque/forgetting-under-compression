# Progress

Resume point for any new session. Updated after each phase.

## Status (2026-12-23)

| Phase | State |
|---|---|
| 1 Novelty check | **Done.** No paper answers the exact question for ViTs. See RELATED_WORK.md (18 papers opened and checked). |
| 2 Setup, forget classes | **Code done.** Measured ImageNet-overlap ranking and the forget-class choice run on Kaggle as the first pilot stage: **NOT RUN** on real data. |
| 3 Implementation + tests | **Done.** All tests pass locally on CPU (see below). |
| CPU smoke run | See "Smoke run" below. |
| 4 Pilot + gate | **NOT RUN.** Needs a Kaggle GPU session; notebook is built at `kaggle/pilot/`. |
| 5 Full study | NOT RUN (waits for the pilot gate). |
| 6 Merge-aware fix | Code done (`--merge-aware`), NOT RUN; only if recovery is confirmed. |
| 7 Demo | Code done (`demo/app.py`); real models NOT RUN. |
| 8 Paper + README | Drafts done; every number is generated and currently reads NOT RUN. |

## What blocks GPU work

- No Kaggle credentials on this machine (`~/.kaggle/` absent, no `KAGGLE_API_TOKEN`) and the Kaggle
  CLI is not installed. Per the project rules the token is set up by the author, never by Claude.
- Workaround ready: `kaggle/pilot/pilot.ipynb` is self-contained. Upload steps: `kaggle/README.md`.

## Local environment notes

- The system Python's PyTorch is blocked by Windows Application Control (`shm.dll`), and DLLs fail
  to load from very deep folders (Windows path length). Local tests therefore run from a venv at a
  short path, created with `python -m venv` and `requirements.txt`.
- `git config core.longpaths true` is set in this repo for the same reason.

## Findings so far (engineering, not results)

- CIFAR-100 contains byte-identical images: 14 duplicate groups inside the training set (9 across
  two labels, e.g. otter/seal, baby/girl) and 10 test images identical to training images. Without
  content de-duplication a "Retrained without otter" model would still train on 3 otter photos
  labelled "seal". Fixed by hashing image bytes (`src/splits.py`, `src/data.py`); regression test
  `tests/test_data.py::test_known_cross_label_duplicate_is_removed`.
- Our from-scratch ToMe matches the official implementation numerically at r = 4, 8, 16
  (`tests/test_tome.py::test_matches_official_tome`).

## Next steps

1. Author: set up the Kaggle token (`kaggle auth login`, or `~/.kaggle/access_token`).
2. `python kaggle/build_notebook.py --config configs/pilot.yaml --user <kaggle-username>`
3. `kaggle kernels push -p kaggle/pilot --accelerator NvidiaTeslaT4` (or upload by hand).
4. Download outputs, copy `out/results/*` to `results/`, run
   `python scripts/run_study.py --config configs/pilot.yaml --only report`.
5. Read `results/summary_pilot.json` -> `gate.verdict`. **Stop at the gate** and decide on Phase 5.

## Smoke run (2026-12-23/24, laptop CPU, ~45 min)

`python scripts/run_study.py --config configs/smoke.yaml` ran every stage end to end and exited 0:
class overlap -> timing -> Original + Retrained -> unlearning (GA, RL, SalUn) -> evaluation
(3 modes x r in {0, 8, 16}, probes, MIA, drift, worst-case schedule, INT8) -> analysis + gate ->
figures -> report. It uses 3 images per class and 2 training steps per epoch, so **its numbers
mean nothing** and live only in `results/smoke/` (git-ignored). The report step correctly found
no real summary and left every reported number as NOT RUN.

Checked from the smoke output: the Retrained data held 0 images of X by label or content; token
counts per layer match the schedule (r=16: 197 -> 181 -> ... -> 21 -> 11); the hand-made ImageNet
name table matched real ImageNet-1k labels with no misses. The demo's predict function ran on smoke
checkpoints (copied to a scratch folder, not `demo/models/`) for tome / random / prune.

## Tests

42 tests, all passing locally (CPU, Python 3.11, torch 2.5.1, timm 1.0.11): `pytest -q tests`.
