"""Token reduction, written from scratch: ToMe merging, random merging and attention pruning.

Shapes: x is (B, N, C) tokens, size is (B, N, 1) = how many original patches each token
stands for, metric is (B, N, Ck) attention keys averaged over heads, cls_attn is (B, N) the
class token's attention to every token (heads averaged). Token 0 is always the class token.

All three reducers remove exactly the same number of tokens per layer, so any difference
between them comes from *which* tokens are combined, not from how many.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import torch

from .schedule import as_layer_rs, capped_r

MODES = ("tome", "random", "prune", "random_prune")


def _gather(t: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Gather rows idx (B, k) from t (B, N, D)."""
    return t.gather(1, idx.unsqueeze(-1).expand(-1, -1, t.shape[-1]))


def bipartite_merge(
    x: torch.Tensor,
    size: torch.Tensor,
    metric: torch.Tensor,
    r: int,
    generator: torch.Generator | None = None,
    random_pairs: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bipartite soft matching + size-weighted averaging (one layer).

    1. Split tokens alternately into set A (even positions) and set B (odd positions).
    2. Each A token finds its most similar B token (cosine similarity of keys).
    3. The r A-tokens with the highest best-similarity are merged into their B partner.
    4. Merged features are averaged weighted by size, so a token that already stands
       for 5 patches counts 5 times.
    The class token sits at A[0]; its scores are set to -inf so it is never merged.
    With random_pairs=True the similarity scores are replaced by random numbers: the same
    number of merges with random partners (the random-merging control).
    """
    n = x.shape[1]
    r = capped_r(r, n)
    if r == 0:
        return x, size
    with torch.no_grad():  # the choice of pairs is discrete; gradients flow through the averaging
        a_m, b_m = metric[:, ::2], metric[:, 1::2]
        if random_pairs:
            scores = torch.rand(
                a_m.shape[0], a_m.shape[1], b_m.shape[1], generator=generator, device="cpu"
            ).to(device=x.device, dtype=torch.float32)
        else:
            a_m = a_m / a_m.norm(dim=-1, keepdim=True)
            b_m = b_m / b_m.norm(dim=-1, keepdim=True)
            scores = (a_m @ b_m.transpose(-1, -2)).float()
        scores[:, 0, :] = -torch.inf  # protect the class token
        best_score, best_b = scores.max(dim=-1)  # (B, |A|)
        order = best_score.argsort(dim=-1, descending=True)
        src_idx = order[:, :r]  # A tokens that get merged away
        keep_idx = order[:, r:].sort(dim=-1).values  # keep original order -> cls stays first
        dst_idx = best_b.gather(1, src_idx)

    xs = x * size
    xa, xb = xs[:, ::2], xs[:, 1::2]
    sa, sb = size[:, ::2], size[:, 1::2]
    xb = xb.scatter_add(1, dst_idx.unsqueeze(-1).expand(-1, -1, x.shape[-1]), _gather(xa, src_idx))
    sb = sb.scatter_add(1, dst_idx.unsqueeze(-1), _gather(sa, src_idx))
    new_x = torch.cat([_gather(xa, keep_idx), xb], dim=1)
    new_size = torch.cat([_gather(sa, keep_idx), sb], dim=1)
    return new_x / new_size, new_size


def attention_prune(
    x: torch.Tensor, size: torch.Tensor, cls_attn: torch.Tensor, r: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Drop the r patch tokens the class token attends to least (EViT-style, no fusion).

    The cap is the same as for merging, so the token schedule matches ToMe exactly.
    """
    n = x.shape[1]
    r = capped_r(r, n)
    if r == 0:
        return x, size
    with torch.no_grad():
        keep = cls_attn[:, 1:].float().topk(n - 1 - r, dim=-1).indices + 1
        keep = torch.cat([torch.zeros_like(keep[:, :1]), keep.sort(dim=-1).values], dim=1)
    return _gather(x, keep), _gather(size, keep)


def random_prune(
    x: torch.Tensor, size: torch.Tensor, r: int, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Drop r patch tokens chosen uniformly at random (control for attention_prune).

    Same token schedule as attention_prune; only the choice of dropped tokens differs.
    """
    n = x.shape[1]
    r = capped_r(r, n)
    if r == 0:
        return x, size
    with torch.no_grad():
        scores = torch.rand(x.shape[0], n - 1, generator=generator).to(x.device)
        keep = scores.topk(n - 1 - r, dim=-1).indices + 1
        keep = torch.cat([torch.zeros_like(keep[:, :1]), keep.sort(dim=-1).values], dim=1)
    return _gather(x, keep), _gather(size, keep)


@dataclass
class Reducer:
    """Per-forward token-reduction policy.

    r: constant merges per layer, or a per-layer list (used by the worst-case schedule
    search). mode: 'tome', 'random', 'prune' or 'random_prune'. prop_attn: add log(size) to attention
    logits so a merged token keeps the attention mass of all patches it represents.
    """

    r: int | Sequence[int] = 0
    mode: str = "tome"
    prop_attn: bool = True
    seed: int = 0
    trace: list[int] = field(default_factory=list)  # token count after each layer

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")

    def start(self, depth: int, device: torch.device) -> None:
        """Called once per forward pass."""
        self._rs = as_layer_rs(self.r, depth)
        self._gen = torch.Generator(device="cpu").manual_seed(self.seed)
        self.trace = []

    def __call__(self, layer: int, x, size, metric, cls_attn):
        r = self._rs[layer]
        if self.mode == "tome":
            x, size = bipartite_merge(x, size, metric, r)
        elif self.mode == "random":
            x, size = bipartite_merge(x, size, metric, r, generator=self._gen, random_pairs=True)
        elif self.mode == "prune":
            x, size = attention_prune(x, size, cls_attn, r)
        else:
            x, size = random_prune(x, size, r, self._gen)
        self.trace.append(x.shape[1])
        return x, size
