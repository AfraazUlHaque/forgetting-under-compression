# Does Forgetting Survive Compression?

**Machine unlearning vs. token merging in Vision Transformers.** A ViT is made to forget a
CIFAR-100 class. Unlearning is usually checked with every token present. This project tests
whether the forgotten class comes back when the model is made faster at inference by merging
tokens (ToMe), and compares that against random merging, attention-based token pruning and INT8
weight quantization.

Author: Afraaz Ul Haque

## Finding

<!-- RESULTS:START -->
Source: `results/summary_pilot.json` (1 unit(s): s0_palm_tree; bootstrap: image-level paired; Holm over 4 ToMe accuracy tests (methods x r)).

**Pilot gate verdict: NO-GO** (preregistered rule, ToMe rows only). One seed decides whether to continue; it does not support a claim.

| model | mode | r | NR acc (pts) | 95% CI | p (raw) | p (Holm) | NR margin | NR probe (pts) |
|---|---|---|---|---|---|---|---|---|
| unlearned_rl | tome | 4 | -1.0 | [-3.0, +0.0] | 0.731 | 0.731 | -0.05 | -1.0 |
| unlearned_rl | tome | 8 | -4.0 | [-8.0, -1.0] | 0.033 | 0.100 | -0.07 | -1.0 |
| unlearned_rl | tome | 12 | -7.0 | [-12.0, -2.0] | 0.001 | 0.006 | -0.11 | -1.0 |
| unlearned_rl | tome | 16 | -7.0 | [-13.0, -1.0] | 0.038 | 0.100 | -0.25 | +2.0 |
| unlearned_rl | random | 4 | -2.0 | [-7.0, +3.0] | 0.538 | — | +0.05 | -2.0 |
| unlearned_rl | random | 8 | -7.0 | [-13.0, -1.0] | 0.019 | — | +0.12 | -3.0 |
| unlearned_rl | random | 12 | -5.0 | [-13.0, +2.0] | 0.236 | — | -0.50 | -6.0 |
| unlearned_rl | random | 16 | -1.0 | [-11.0, +9.0] | 0.925 | — | -1.88 | -1.0 |
| unlearned_rl | prune | 4 | +5.0 | [+1.0, +10.0] | 0.012 | — | +0.02 | -3.0 |
| unlearned_rl | prune | 8 | +9.0 | [+4.0, +15.0] | 0.000 | — | +0.06 | -3.0 |
| unlearned_rl | prune | 12 | +10.0 | [+5.0, +16.0] | 0.000 | — | -0.03 | +0.0 |
| unlearned_rl | prune | 16 | +14.0 | [+5.0, +23.0] | 0.002 | — | -0.49 | +3.0 |

Headline merge rate (largest r where Original loses <= 5 retained points): 16.
GMACs per r: r=0: 1.254, r=4: 1.086, r=8: 0.924, r=12: 0.769, r=16: 0.621
<!-- RESULTS:END -->

### Pruning pilot (preregistered 2026-12-24 after the ToMe pilot)

The ToMe pilot above suggested, in an exploratory arm, that attention pruning brings X back.
That is now the primary question of a separate, preregistered pilot on new seeds and classes
([PREREGISTRATION_PRUNING.md](PREREGISTRATION_PRUNING.md)).

<!-- PRUNING:START -->
**Pruning-pilot gate verdict: NO-GO** (PREREGISTRATION_PRUNING.md, Section 6). Primary: NR of X accuracy for `unlearned_rl` under `prune` at r = 8.

- Primary NR: +1.0 points, 95% CI [-1.5, +3.8], Holm p = 1.000.
- NR(prune) - NR(random_prune): +3.8 points, 95% CI [+0.8, +7.2].
- Original's retained-accuracy loss under prune at r = 8: 1.34 points.
- Checks: nr_at_least_min = False, nr_ci_excludes_0 = False, beats_control_ci_excludes_0 = True, original_drop_ok = True

Source: `results/pruning_pilot/summary_pruning_pilot.json` (4 unit(s): s1_butterfly, s1_road, s2_butterfly, s2_road; bootstrap: two-level (units, then images); Holm over 8 prune accuracy tests (methods x r)).

| model | mode | r | NR acc (pts) | 95% CI | p (raw) | p (Holm) | NR margin | NR probe (pts) |
|---|---|---|---|---|---|---|---|---|
| unlearned_rl | prune | 4 | +0.0 | [-1.5, +1.5] | 1.000 | 1.000 | +0.00 | -0.5 |
| unlearned_rl | prune | 8 | +1.0 | [-1.5, +3.8] | 0.525 | 1.000 | +0.01 | -0.5 |
| unlearned_rl | prune | 12 | +4.2 | [-1.0, +11.0] | 0.161 | 1.000 | -0.10 | -0.5 |
| unlearned_rl | prune | 16 | +7.2 | [-0.2, +18.5] | 0.078 | 0.622 | -0.56 | -0.2 |
| unlearned_rl | random_prune | 4 | -1.5 | [-4.2, +0.8] | 0.293 | — | -0.05 | -1.8 |
| unlearned_rl | random_prune | 8 | -2.8 | [-6.5, +0.8] | 0.149 | — | -0.09 | -1.0 |
| unlearned_rl | random_prune | 12 | -1.8 | [-5.8, +2.0] | 0.400 | — | -0.25 | -2.0 |
| unlearned_rl | random_prune | 16 | -1.2 | [-6.5, +3.2] | 0.681 | — | -1.18 | -1.2 |
| unlearned_rl | tome | 4 | +0.0 | [-1.8, +1.8] | 1.000 | — | -0.01 | -0.5 |
| unlearned_rl | tome | 8 | +0.0 | [-2.0, +1.8] | 1.000 | — | -0.03 | -1.8 |
| unlearned_rl | tome | 12 | +0.2 | [-2.5, +3.2] | 0.966 | — | -0.07 | -0.8 |
| unlearned_rl | tome | 16 | +0.2 | [-2.8, +3.0] | 0.898 | — | -0.32 | -3.8 |
| unlearned_rl | random | 4 | -0.5 | [-3.8, +2.2] | 0.838 | — | +0.06 | -1.2 |
| unlearned_rl | random | 8 | -0.8 | [-5.5, +4.0] | 0.796 | — | -0.10 | -2.8 |
| unlearned_rl | random | 12 | -1.5 | [-8.2, +4.8] | 0.686 | — | -0.57 | -4.8 |
| unlearned_rl | random | 16 | -4.2 | [-12.0, +2.2] | 0.271 | — | -2.11 | -2.0 |
| unlearned_salun | prune | 4 | +0.5 | [-2.2, +3.5] | 0.832 | 1.000 | -0.00 | +0.0 |
| unlearned_salun | prune | 8 | -0.5 | [-6.5, +5.8] | 0.911 | 1.000 | -0.00 | -0.8 |
| unlearned_salun | prune | 12 | +1.5 | [-9.2, +13.2] | 0.847 | 1.000 | -0.12 | +0.0 |
| unlearned_salun | prune | 16 | -2.8 | [-14.2, +8.5] | 0.675 | 1.000 | -0.63 | +0.0 |
| unlearned_salun | random_prune | 4 | -4.5 | [-8.0, -1.2] | 0.005 | — | -0.07 | -1.5 |
| unlearned_salun | random_prune | 8 | -9.2 | [-15.5, -3.0] | 0.000 | — | -0.14 | -0.2 |
| unlearned_salun | random_prune | 12 | -15.2 | [-23.0, -5.5] | 0.001 | — | -0.32 | -1.5 |
| unlearned_salun | random_prune | 16 | -18.8 | [-28.8, -6.0] | 0.004 | — | -1.39 | -1.8 |
| unlearned_salun | tome | 4 | -0.2 | [-2.5, +2.2] | 0.877 | — | -0.02 | -0.2 |
| unlearned_salun | tome | 8 | -2.0 | [-6.2, +2.2] | 0.402 | — | -0.04 | -1.8 |
| unlearned_salun | tome | 12 | +0.5 | [-2.5, +3.2] | 0.778 | — | -0.07 | +0.5 |
| unlearned_salun | tome | 16 | -2.2 | [-7.5, +2.0] | 0.389 | — | -0.29 | -2.2 |
| unlearned_salun | random | 4 | -6.5 | [-11.2, -2.0] | 0.002 | — | +0.03 | -1.2 |
| unlearned_salun | random | 8 | -9.5 | [-18.2, -2.0] | 0.007 | — | -0.12 | -2.2 |
| unlearned_salun | random | 12 | -11.8 | [-22.2, -2.5] | 0.005 | — | -0.63 | -3.5 |
| unlearned_salun | random | 16 | -23.0 | [-37.0, -7.5] | 0.002 | — | -2.12 | -2.8 |

Headline merge rate (largest r where Original loses <= 5 retained points): 16.
GMACs per r: r=0: 1.254, r=4: 1.086, r=8: 0.924, r=12: 0.769, r=16: 0.621
<!-- PRUNING:END -->

The blocks above are generated by `scripts/make_report.py` from `results/**/*.json`. No number in
this README, the demo or the paper is typed by hand.

## What is new

- First test of inference-time **token reduction** as a way to undo class unlearning in ViTs
  (prior work on compression undoing unlearning studies weight quantization in LLMs; see
  [RELATED_WORK.md](RELATED_WORK.md)).
- **Net recovery** `NR(r)`: recovery of the unlearned model minus that of a Retrained model at the
  same merge rate, so ordinary compression damage cancels out.
- Three token-reduction families at identical token counts: similarity merging (ToMe),
  random merging (control) and attention pruning; plus INT8 as a bridge to the LLM literature.
- **Compression as an attack:** a search over per-layer merge schedules (same total compute) for
  the one that brings X back most, chosen on validation and scored on test.
- **Mechanism metrics:** linear probe for X at every merge rate, loss-based membership inference
  and "drift back to Original" of the features.
- **Merge-aware unlearning** (sample r during unlearning) as the fix, tested on unseen r.
- ToMe re-implemented from scratch and unit-tested to match the official code numerically.

## Quick start

```bash
pip install -r requirements.txt
pip install git+https://github.com/facebookresearch/ToMe   # test reference only (CC BY-NC 4.0)
pytest -q                                                   # unit + data-integrity tests
python scripts/run_study.py --config configs/smoke.yaml     # whole pipeline on CPU, tiny subset
```

GPU runs (Kaggle): see [kaggle/README.md](kaggle/README.md).

Rebuild every figure and every reported number from `results/*.json` with one command:

```bash
python scripts/run_study.py --config configs/pilot.yaml --only report
```

## Repository

```
configs/   smoke / pilot / full experiment settings
src/       data, models, tome (from scratch), unlearning, metrics, stats, decision rules
scripts/   class_overlap, train, unlearn, evaluate, analyze, make_figures, make_report, run_study
kaggle/    notebook builder and metadata for private Kaggle GPU runs
tests/     unit and data-integrity tests
results/   JSON results, run manifest; results/smoke/ is never reported
demo/      Gradio app (CPU): merge-rate slider, Original vs Unlearned vs Retrained
paper/     LaTeX draft; numbers.tex is generated
docs/      LEARN.md (Hinglish study notes)
```

Design and decision rules were fixed in [PREREGISTRATION.md](PREREGISTRATION.md) before any GPU run.

## Limitations

- CIFAR-100 has 100 test images per class, so one image is 1 point of forget accuracy.
- ImageNet pretraining may already encode the forgotten class; Retrained is not a model that has
  "never seen" X, only one never trained on X's CIFAR-100 label.
- Retrained keeps a 100-way head but never sees label X, so its forget accuracy can stay near 0
  at every r; this makes accuracy a weak control, which is why margins and probes are reported.
- One architecture family (DeiT) and one dataset.
