# Related work and novelty check (Phase 1)

Search date: 2026-12-23. Sources searched: arXiv, OpenReview, Semantic Scholar and Google Scholar
(via web search), with queries combining *machine unlearning* with *token merging*, *token pruning*,
*quantization*, *weight pruning* and *relearning / recovery*.

Every paper below was opened on its arXiv abstract page on 2026-12-23 and its title, authors and
main claim were checked against that page. Claims are paraphrased from the abstracts only; we did
not verify numbers inside the papers.

## Verdict

**No paper found answers our exact question:** whether *inference-time token reduction* (token
merging or token pruning) in a *Vision Transformer* brings back a class that was removed by
machine unlearning. The nearest work studies **weight quantization** in **LLMs**. The question is
therefore open enough to pursue. We re-run this check before submission.

## 1. Compression reverses unlearning (closest; all LLM, all weight-space)

| Paper | What it shows | How we differ |
|---|---|---|
| Zhang, Wang, Li, Wu, Tang, Liu et al. *Catastrophic Failure of LLM Unlearning via Quantization*. arXiv:2410.16454 (2024; ICLR 2025). https://arxiv.org/abs/2410.16454 | 4-bit quantization of unlearned LLMs restores much of the "forgotten" knowledge; the abstract reports about 21% retained at full precision vs 83% after 4-bit. | Weight quantization in LLMs. We study **activation/token-level** compression (ToMe) in **ViTs**, which changes the computation graph rather than rounding weights. |
| Khan, Sohel. *DurableUn: Quantization-Induced Recovery Attacks in Machine Unlearning*. arXiv:2605.02196 (2026). https://arxiv.org/abs/2605.02196 | INT4 restores forgotten content in LLaMA-3-8B models that pass BF16 audits; proposes a quantization-aware objective. | LLMs and quantization only. Its fix inspires our *merge-aware unlearning* (Phase 6). |
| Mishra, Mehreen. *QUAIL: Quantization Aware Unlearning for Mitigating Misinformation in LLMs*. arXiv:2601.15538 (2026). https://arxiv.org/abs/2601.15538 | Low-bit quantization restores forgotten information; a logit-space hinge loss makes forgetting survive 4-bit. | LLMs, weight quantization. |
| Sadhu, Seth, Sankarapu. *Forgetting That Sticks: Quantization-Permanent Unlearning via Circuit Attribution*. arXiv:2605.15138 (2026). https://arxiv.org/abs/2605.15138 | Explains recovery under NF4 by updates falling below the quantization bin width; proposes null-space unlearning. | LLMs. Their "updates are too small" argument predicts *no* effect for token merging, which does not round weights: a useful competing hypothesis for our H0. |
| Baser, Nawal, Divakaran, Gurusamy. *The Tokens Remember: When Tokenization Bypasses Knowledge Editing and Unlearning*. arXiv:2609.29045 (2026). https://arxiv.org/abs/2609.29045 | Alternative tokenizations of the same text bypass edits and unlearning in LLMs. | Closest *in spirit* (changing the token sequence, not the weights), but text tokenization in LLMs, not inference-time merging in ViTs. |

## 2. Unlearning robustness in vision models

| Paper | What it shows | How we differ |
|---|---|---|
| Siddiqui, Weller, Krueger, Dziugaite, Mozer, Triantafillou. *From Dormant to Deleted: Tamper-Resistant Unlearning Through Weight-Space Regularization*. arXiv:2505.22310 (2025). https://arxiv.org/abs/2505.22310 | Forget-set accuracy in vision classifiers recovers when fine-tuning on retain data alone; resistance tracks weight-space distance and linear mode connectivity. | Recovery by *further training*. Ours needs no training and no data: only a deployment-time efficiency switch. We borrow their weight-distance view as a mechanism metric. |
| Dehghani, Piantanida, Shateri. *Source-Free Class Relearning: Diagnosing Forgetting in Class Unlearning*. arXiv:2609.02018 (2026). https://arxiv.org/abs/2609.02018 | Recovers forget classes with a head-only update; includes ViT-B/16 on CIFAR-100. | Also asks "is the class still in the features?", which motivates our linear probe, but recovery is by an audit update, not by compression. |
| Ranjan, Grover, Lin, Polyzou. *RAZOR: Ratio-Aware Layer Editing for Targeted Unlearning in Vision Transformers and Diffusion Models*. arXiv:2603.14819 (2026). https://arxiv.org/abs/2603.14819 | Layer/head editing for unlearning in CLIP and diffusion; reports forgetting holds under quantization. | Quantization as one evaluation condition; no token reduction. |
| Tong, Wang, Yuan, Hu. *Robust Machine Unlearning for Quantized Neural Networks via Adaptive Gradient Reweighting with Similar Labels*. arXiv:2503.13917 (2025). https://arxiv.org/abs/2503.13917 | Unlearning *for already-quantized* networks. | Unlearning inside a compressed model, not compression applied after unlearning. |
| Jia, Liu, Ram, Yao, Liu, Liu et al. *Model Sparsity Can Simplify Machine Unlearning*. arXiv:2304.04934 (2023). https://arxiv.org/abs/2304.04934 | Weight pruning *before* unlearning narrows the gap to retraining. | Pruning as a helper for unlearning; we test compression *after* unlearning as a threat. |

## 3. Unlearning methods for ViTs (context, no compression)

- Roy, Banerjee, Verma, Dasgupta, Gupta, Rai. *NOVO: Unlearning-Compliant Vision Transformers*. arXiv:2507.03281 (2025). https://arxiv.org/abs/2507.03281
- Tong, Zhang, Yuan, Wang, Hu. *LetheViT: Selective Machine Unlearning for Vision Transformers via Attention-Guided Contrastive Learning*. arXiv:2508.01569 (2025). https://arxiv.org/abs/2508.01569
- Laguna, da Silva Goncalves, Vandenhirtz, Ryser, Cannistraci, Vogt. *Models Designed to Forget: Machine Unlearning via Key Deletion*. arXiv:2603.15033 (2026). https://arxiv.org/abs/2603.15033

None evaluates under token merging or pruning.

## 4. Methods we use

- Bolya, Fu, Dai, Zhang, Feichtenhofer, Hoffman. *Token Merging: Your ViT But Faster*. arXiv:2210.09461 (2022). https://arxiv.org/abs/2210.09461 (ToMe; re-implemented from scratch here.)
- Liang, Ge, Tong, Song, Wang, Xie. *Not All Patches are What You Need: Expediting Vision Transformers via Token Reorganizations*. arXiv:2202.07800 (2022). https://arxiv.org/abs/2202.07800 (EViT; basis of our attention-pruning arm.)
- Fan, Liu, Zhang, Wong, Wei, Liu. *SalUn: Empowering Machine Unlearning via Gradient-based Weight Saliency in Both Image Classification and Generation*. arXiv:2310.12508 (2023). https://arxiv.org/abs/2310.12508
- Touvron, Cord, Douze, Massa, Sablayrolles, Jégou. *Training data-efficient image transformers & distillation through attention*. arXiv:2012.12877 (2020). https://arxiv.org/abs/2012.12877 (DeiT.)
- Vatsal, Malhotra, Chahal, Kumar. *Prune-and-Merge: Training-Free Scaling of Vision Transformers*. arXiv:2610.18039 (2026). https://arxiv.org/abs/2610.18039 (Recent token-reduction work; shows prune+merge is current practice.)

## What is new here

1. First test of whether **token reduction at inference** undoes class unlearning in ViTs.
2. Three compression families compared under one protocol: similarity merging (ToMe), attention
   pruning (EViT-style) and random merging, plus INT8 weight quantization as a bridge to the LLM
   literature.
3. A **worst-case merge schedule** search: compression treated as an attack surface, not just a
   fixed setting.
4. **Mechanism metrics**: linear probe per merge rate, and "drift back to Original" (feature
   similarity of the unlearned model to the Original model as tokens are merged).
5. A cheap fix, **merge-aware unlearning**, tested on unseen merge rates.
