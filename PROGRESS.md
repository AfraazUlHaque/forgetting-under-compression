# Progress

Resume point for any new session. Updated after each phase.

## Status (2026-12-24)

| Phase | State |
|---|---|
| 1 Novelty check | **Done.** No paper answers the exact question for ViTs. See RELATED_WORK.md (18 papers opened and checked). |
| 2 Setup, forget classes | **Code done.** Measured ImageNet-overlap ranking and the forget-class choice run on Kaggle as the first pilot stage: **NOT RUN** on real data. |
| 3 Implementation + tests | **Done.** All tests pass locally on CPU (see below). |
| CPU smoke run | See "Smoke run" below. |
| 4 Pilot + gate | **Done. Gate verdict: NO-GO** (preregistered rule). Kaggle Version 3, code 4efa717. Waiting for the author's decision on Phase 5. |
| 5 Full study | NOT RUN. The gate says stop; the author decides (options below). |
| 4b Pruning pilot | **Running.** Author chose option 3. PREREGISTRATION_PRUNING.md committed (934694f) before any run; private Kaggle notebook `afraazulhaque/forgetting-compression-pruning-pilot`, Version 1, GPU T4 x2. Seeds 1, 2; 2 new classes; stops at its own gate. |
| 6 Merge-aware fix | Code done (`--merge-aware`), NOT RUN; only if recovery is confirmed. |
| 7 Demo | Code done (`demo/app.py`); real models NOT RUN. |
| 8 Paper + README | Drafts done; every number is generated and currently reads NOT RUN. |

## GPU access

- 2026-12-24: the author signed in to Kaggle in the app's browser; the pilot notebook was imported
  by hand (File > Import Notebook), set to GPU T4 x2 with internet on, kept private, and started
  with Save Version > Save & Run All (Commit). Kaggle showed 30 GPU-hours left this week before the run.
- Still no Kaggle CLI token on this machine; outputs are downloaded from the notebook's Output tab.
- Version 1 failed after 22 s at `pip install`: ToMe's setup.py pins `timm==0.4.12`. Fix: install
  ToMe with `--no-deps` (commit 2286165).
- Version 2 failed after 321 s: all 42 tests passed on Kaggle (torch 2.11.0+cu130, Python 3.13,
  2x T4), then `--only project` read `class_overlap.json` before it existed. Fix: the projection
  needs only the number of classes and now runs first; notebook steps fail loudly (commit 4efa717).
- Version 3: tests passed again (42/42); timing projection on a T4 written to
  `results/compute_projection.json`; class-overlap stage chose lobster, palm_tree, flatfish
  (pending the validation-accuracy check); training started on both GPUs.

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

## Pilot result (2026-12-24) — numbers from `results/summary_pilot.json`

Read the generated table in README.md (RESULTS block); the points below only describe it.
One seed, one class (palm_tree), 100 test images of X, so every point is 1 image.

- **Primary (ToMe): no recovery.** Net recovery of X accuracy is negative at every r
  (r=12: -7 points, 95% CI [-12, -2], Holm p = 0.006). Merging made the unlearned model forget
  X slightly *more*; logit-margin recovery is also negative. Gate rule -> NO-GO.
- **Random-merge control:** also no recovery; it destroys retained accuracy at high r.
- **Exploratory (attention pruning, EViT-style):** X accuracy *does* come back: +9 points at r=8
  (CI [+4, +15]) and +14 at r=16 (CI [+5, +23]), while the Original loses at most 7 retained points.
  The logit margin does not recover with it. Exploratory, one seed, no multiple-testing correction:
  a lead, not a finding.
- **Exploratory, other arms:** worst-case merge schedule found no recovery (-3, CI [-7, 0]); INT8
  dynamic quantization +1 (CI [0, +3]).
- The linear probe separates palm_tree from other classes even in the Retrained model (AUROC ~0.99),
  so probe recall is a weak signal for this class.

## Next steps (author's decision — the spec says stop here)

The preregistered gate is NO-GO for the ToMe hypothesis. Options:
1. Stop the ToMe study and write the negative result (pilot-scale) honestly.
2. Run Phase 5 anyway as a preregistered negative-result study (more seeds/classes, 3 methods);
   compute is projected from this pilot's timing before anything runs.
3. Make attention pruning the new primary question: requires a new, dated preregistration
   (written before any new run), then a fresh pilot on other classes/seeds so the pilot data
   that suggested it is not reused as evidence.

**Decision (2026-12-24): option 3.** What was added for it (commit 934694f):
- `random_prune` arm (drops random tokens on the same schedule) as the control for H2.
- Class/superclass exclusions (`exclude_classes`, `exclude_superclasses`) applied before ranking.
- `primary` block in the config: Holm family and gate follow the declared primary arm.
- `nr_difference` statistic and `primary_gate` (GO / BORDERLINE / NO-GO), with tests (49 pass).
- CPU smoke run `configs/smoke_pruning.yaml` passed end to end (outputs in results/smoke_pruning/,
  never reported).
- Results of this pilot go to `results/pruning_pilot/`; README block `PRUNING` is generated.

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
