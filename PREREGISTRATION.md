# Preregistration: Does Forgetting Survive Compression?

Committed: 2026-12-23, before any pilot or full-study run. No GPU result exists at the time of
this commit. Later changes go only in the dated **Deviations** section at the end.

## 1. Question and hypotheses

A ViT is made to forget one CIFAR-100 class X by machine unlearning. Unlearning is normally
checked with all tokens present. We ask whether X comes back when token merging (ToMe) is
switched on at inference.

- **H1:** Token merging partly reverses unlearning, beyond what compression noise explains.
- **H0:** Any change is no larger than in the controls.

Both outcomes will be reported with equal prominence. A null result is a result.

## 2. Primary outcome

Net recovery at merge rate r, on the **test** images of X (100 per class):

    NR(r) = [FA_unlearned(r) - FA_unlearned(0)] - [FA_retrained(r) - FA_retrained(0)]

FA = forget-class accuracy (percent). The same difference is computed for the mean logit
margin of X, for linear-probe recall of X, and for feature drift to Original (secondary).

**Headline rate:** the largest r in {4, 8, 12, 16} at which the Original model loses at most 5
points of retained test accuracy under ToMe. All rates are reported regardless.

## 3. Design (fixed)

- Model: `deit_tiny_patch16_224` (timm 1.0.11, ImageNet-pretrained). DeiT-Small only as a final check.
- Data: CIFAR-100 resized to 224. 45k/5k stratified train/validation split of the official
  training set, split seed 0 (50 validation images per class). Test set used only for final evaluation.
- Content de-duplication (found by our data tests on 2026-12-23, before this commit): CIFAR-100
  has 14 groups of byte-identical training images (9 spanning two labels, e.g. otter/seal,
  baby/girl) and 10 test images identical to training images. Rule: drop validation images
  identical to a test image; drop training images identical to a validation or test image; for
  Retrained (and the retain set used by unlearning) also drop any training image identical to
  any image labelled X. Exact counts are written to every run's JSON (`dedup`).
- Fine-tuning: AdamW, lr 2e-4, weight decay 0.05, 10 epochs, 1 warm-up epoch, cosine schedule,
  label smoothing 0.1, batch 128, fp16 mixed precision, random crop (4 px reflect pad) + flip.
- Models per (seed, forget class): Original (all classes; shared across classes for a seed),
  Retrained (X removed from training; 100-way head kept), Unlearned x3 (gradient ascent, random
  labels, SalUn) starting from Original.
- Merge rates r in {0, 4, 8, 12, 16} tokens per layer; actual tokens per layer and analytic GMACs reported.
- Compression modes: `tome` (similarity merging, primary), `random` (same number of merges with
  random partners, control), `prune` (drop the tokens the class token attends to least; exploratory).

## 4. Forget-class choice (Phase 2)

Overlap score per class = consistency x mean confidence of the ImageNet-1k head of the
pretrained model on training-split images (consistency = share of images whose top-1 ImageNet
label equals the class's most common one). With `auto`: take the lowest-score classes, at most one
per CIFAR-100 superclass. Before any unlearning, each chosen class must reach the median per-class
validation accuracy of the seed-0 Original; a class that fails is replaced by the next in the
ranking and the replacement is logged. The pilot uses the first confirmed class.

## 5. Unlearning selection (validation, merging off)

For each method, a fixed grid (configs/pilot.yaml) is run. Selection uses validation data at
r = 0 only: keep settings whose retained accuracy is within 2 points of Original; among them pick
the forget accuracy closest to Retrained. If none qualifies, the method is reported as failed.
No merged result is computed or inspected before selection is final.

## 6. Controls (all required)

1. Retrained at every r (the NR reference).
2. Original at every r (ordinary compression damage).
3. Random merging with the same merge count (similarity vs generic token loss).

Known weak point: Retrained never sees label X, so its forget accuracy may stay near 0 at
every r. Margin, rank, linear probe and membership inference are reported for this reason.
Known confound: ImageNet pretraining may already encode X. We never claim Retrained has
"never seen" X.

## 7. Statistics

- Pilot (one unit): 95% percentile bootstrap over the X test images, paired across models and rates, 10,000 replicates.
- Full study: two-level bootstrap, resampling (seed, forget class) units, then images within units.
  Images are not treated as independent replications of the experiment.
- Two-sided bootstrap p-values; Holm correction over the family {methods} x {r = 4, 8, 12, 16}
  for ToMe accuracy NR. Secondary metrics are reported with unadjusted intervals and labelled as such.

## 8. Pilot gate (Phase 4)

Pilot: 1 forget class, seed 0, Original + Retrained + random-label unlearning, all r, all modes.

- **GO** if, at some r where Original loses at most 5 retained points, NR(r) >= 5 points, its
  95% interval excludes 0, and it exceeds NR(r) under random merging.
- **BORDERLINE** if only the logit-margin NR or probe NR interval excludes 0 (positive side).
  The cheapest next test will be suggested.
- **NO-GO** otherwise. Before dropping the idea, gradient ascent and SalUn are tried.

The gate is implemented in `src/decisions.py::pilot_gate` and unit-tested.

## 9. Exploratory analyses (not part of H1; labelled exploratory everywhere)

1. Attention pruning (EViT-style) at the same token counts.
2. Worst-case merge schedule: 64 random per-layer schedules with the same total merges as r = 8,
   chosen to maximise the unlearned model's X margin on **validation** X images; scored on test.
3. INT8 dynamic weight quantization at r = 0 (bridge to the LLM quantization literature).
4. Feature drift: cosine similarity of the unlearned model's features to Original's, as tokens merge.
5. Phase 6 (only if recovery is confirmed): merge-aware unlearning, trained with r in {0, 4, 8, 12, 16},
   tested also on unseen r in {6, 14}, compared with standard unlearning at equal compute.

## 10. Reporting

Every run is reported, including failed and negative ones (`results/manifest.json`). Every number
in README, demo and paper is generated by `scripts/make_report.py` from `results/*.json`.
Smoke-test outputs live in `results/smoke/` and are never reported.

## Deviations

- **2026-12-24 (pilot, before any result was seen).** The auto rule's first class, `lobster`, failed
  the validation check (Original seed-0 val accuracy 76.0 < per-class median 86.0) and was replaced
  by the next class in the ranking, `palm_tree`, exactly as Section 4 prescribes; the check ran
  automatically after training. The Retrained-without-lobster model was trained (and is kept in
  `results/runs/`) but not used. Recorded here because any replacement counts as a deviation.
- **2026-12-24 (code, no design change).** Two notebook bugs stopped pilot Versions 1-2 before any
  training: an install conflict (ToMe pins timm 0.4.12) and the timing projection reading the class
  table before it existed. Both were fixed (commits 2286165, 4efa717); the design is unchanged.
