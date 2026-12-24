# Preregistration: does attention-based token pruning undo class unlearning in a ViT?

Author: Afraaz Ul Haque. Written 2026-12-24 and committed **before any run of this pilot**.
Later changes go only in the dated **Deviations** section at the end.

## 0. Where this comes from, and what is already known

This is a second, separate preregistration. The first one ([PREREGISTRATION.md](PREREGISTRATION.md))
asked whether ToMe token merging brings back a forgotten class. Its pilot (seed 0, class
palm_tree) has been run and its results have been seen:

- ToMe: no recovery (the preregistered gate said NO-GO).
- In an **exploratory** arm of that pilot, attention-based token pruning did bring the class back
  (net recovery of +9 points at r = 8; see `results/summary_pilot.json`).

That pruning result was not a preregistered test, it came from one seed and one class, and it was
noticed after looking at the data. It is therefore a **lead, not evidence**. This pilot tests it
on data that played no part in suggesting it: new training seeds and new forget classes from
other superclasses. No number from the ToMe pilot is used as evidence here.

## 1. Hypotheses

Notation as in PREREGISTRATION.md: X is the forgotten class; NR(r) is the net recovery of X test
accuracy at reduction rate r, i.e. the change for the unlearned model minus the change for the
Retrained model (trained without X), both measured against r = 0 on the same test images.

- **H1 (primary).** Attention pruning raises the X accuracy of the unlearned model more than it
  raises the Retrained model's: NR_prune(r = 8) > 0 for random-label unlearning.
- **H2 (specificity).** The effect depends on *which* tokens are dropped, not only on dropping
  tokens: NR_prune(8) − NR_random_prune(8) > 0, where random pruning drops the same number of
  tokens chosen at random.

## 2. Arms

All arms keep the class token and follow the same token schedule as ToMe (r tokens removed per
layer, capped at (N − 1) // 2), so every arm costs the same compute at a given r.

| arm | what is removed in each layer | role |
|---|---|---|
| `prune` | the r patch tokens with the lowest class-token attention (EViT-style, no fusion) | **primary** |
| `random_prune` | r patch tokens chosen uniformly at random | **control for H2** (new) |
| `tome` | r merges by key similarity (ToMe) | secondary (replicates the ToMe null) |
| `random` | r random merges | secondary |

Random choices use a generator seeded with the training seed and re-seeded at every forward pass,
so the unlearned and Retrained models see identical random choices (paired comparison).

## 3. Design

- Model and data as in PREREGISTRATION.md: DeiT-Tiny (ImageNet-pretrained, timm 1.0.11), CIFAR-100
  at 224 px, the same 45,000/5,000 stratified split (split seed 0) with the same content
  de-duplication, and the same training recipe (10 epochs, AdamW, lr 2e-4, AMP).
- **Seeds: 1 and 2** (seed 0 was used by the ToMe pilot).
- **Forget classes: 2**, chosen by the same automatic rule (lowest measured ImageNet-overlap score,
  at most one per superclass, and at least the median per-class validation accuracy of the seed-1
  Original model), **after excluding** palm_tree and lobster and the whole superclass *trees*. If
  a class fails the validation check, the next one in the ranking replaces it, and the replacement
  is recorded under Deviations.
- Units: 2 seeds × 2 classes = **4 (seed, class) units**.
- Unlearning: random labels (`rl`, **primary**) and SalUn (`salun`, secondary), with the grids in
  `configs/pilot.yaml`. Hyperparameters are chosen **on validation data with no token reduction
  (r = 0)**, by the same rule as before: the forget accuracy closest to Retrained among settings
  that keep retained accuracy within 2 points of Original.
- Evaluation on the test set, once, at r ∈ {0, 4, 8, 12, 16}, for every arm.
- Config: `configs/pruning_pilot.yaml`. Code: commit that adds this file.

## 4. Primary outcome

NR of X test accuracy for the random-label unlearned model under `prune` at **r = 8**.
r = 8 is fixed now. It was picked from the ToMe pilot, where the Original lost 1.6 retained-accuracy
points under pruning at r = 8; using an earlier pilot to choose the rate is fine here because the
data in this pilot are new.

## 5. Statistics

- Two-level bootstrap: resample the 4 units with replacement, then images within each unit;
  10,000 replicates; 95% percentile intervals; two-sided bootstrap p-values.
- H2: the same bootstrap applied to NR_prune(8) − NR_random_prune(8), paired image by image.
- Multiple testing: Holm over the accuracy NR of `prune` for both methods at r ∈ {4, 8, 12, 16}
  (8 tests). The primary test is reported with its Holm-adjusted p-value too.
- Everything else (margin NR, probe, drift, SalUn, ToMe, random merging, per-unit results) is
  descriptive or exploratory and is labelled so.

## 6. Gate (what happens next)

Implemented in `src/decisions.py::primary_gate`, tested in `tests/test_pure.py`.

- **GO** if all four hold: (a) primary NR ≥ 5 points; (b) its 95% interval lies above 0;
  (c) the 95% interval of NR_prune − NR_random_prune lies above 0; (d) the Original loses at
  most 5 retained-accuracy points under `prune` at r = 8.
  → write an amendment for a full pruning study (more seeds and classes, all three methods)
  before running it.
- **BORDERLINE** if (b) and (d) hold but (a) or (c) fails. → report it; the author decides.
- **NO-GO** otherwise. → report that the pruning lead did not replicate.

**What would count against the idea:** an interval for the primary NR that includes 0, or random
pruning recovering X as much as attention pruning (then dropping tokens in general, not attention
pruning in particular, would be the cause).

## 7. Reporting

Every run is reported, including failed and negative ones. Unrun experiments are written as
NOT RUN. Every number in the README, the demo and the paper is generated by script from
`results/pruning_pilot/*.json`. Smoke-test outputs (`results/smoke_pruning/`) are never reported.
GPU use is projected by script before the run and stays within 25 GPU-hours per week.

## Deviations

- 2026-12-24, Kaggle Version 1: failed after 534.9 s, before any training. All 49 tests passed
  and the projection ran (0.82 GPU-h for 6 training runs), but the notebook then read
  `results/compute_projection.json`, while this config writes to `results/pruning_pilot/`.
  Fix: the notebook builder takes the path from the config's `results_dir`. Code bug only; no
  change to the design. No result was produced, so nothing was seen.
- 2026-12-24, class choice (preregistered rule, not a design change): the auto ranking gave
  flatfish, butterfly, road. flatfish was rejected because the seed-1 Original reached 84.0 on
  validation, below the median class accuracy of 86.0; road (next in the ranking) replaced it.
  Units: s1/s2 × butterfly/road. See `results/pruning_pilot/class_overlap.json`.
- 2026-12-24, Kaggle Version 2: ran successfully in 4455.2 s (study 1.21 h wall on 2 T4s).
  Gate verdict **NO-GO** (Section 6): primary NR +1.0 points, 95% CI [-1.5, +3.75]. Every number
  is in `results/pruning_pilot/summary_pruning_pilot.json` and the generated README block.

