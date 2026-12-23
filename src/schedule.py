"""Token-count schedules and analytic compute cost for token-reduced ViTs (no torch needed)."""
from __future__ import annotations

from typing import Sequence


def as_layer_rs(r: int | Sequence[int], depth: int) -> list[int]:
    """Expand a constant merge rate into a per-layer list (or validate a given list)."""
    if isinstance(r, int):
        return [r] * depth
    rs = list(r)
    if len(rs) != depth:
        raise ValueError(f"need {depth} per-layer rates, got {len(rs)}")
    return rs


def capped_r(r: int, n_tokens: int, protected: int = 1) -> int:
    """Merges actually possible in one layer: bipartite matching can remove at most half
    of the unprotected tokens."""
    return max(0, min(r, (n_tokens - protected) // 2))


def tokens_per_layer(n_tokens: int, r: int | Sequence[int], depth: int, protected: int = 1) -> list[int]:
    """Token count entering each block, plus the final count (length depth + 1).

    Merging happens between attention and MLP, so block l's attention sees counts[l]
    and its MLP sees counts[l + 1].
    """
    counts = [n_tokens]
    t = n_tokens
    for rl in as_layer_rs(r, depth):
        t -= capped_r(rl, t, protected)
        counts.append(t)
    return counts


def vit_gmacs(
    r: int | Sequence[int],
    depth: int = 12,
    dim: int = 192,
    n_patches: int = 196,
    patch: int = 16,
    mlp_ratio: float = 4.0,
    num_classes: int = 100,
) -> float:
    """Analytic multiply-accumulate count (GMACs) of a token-reduced ViT forward pass.

    Counts linear layers and attention matmuls; ignores norms, softmax and the (small)
    merge overhead. Defaults are DeiT-Tiny.
    """
    counts = tokens_per_layer(n_patches + 1, r, depth)
    macs = n_patches * (3 * patch * patch) * dim  # patch embedding
    for layer in range(depth):
        n_attn, n_mlp = counts[layer], counts[layer + 1]
        macs += 4 * n_attn * dim * dim  # qkv + output projection
        macs += 2 * n_attn * n_attn * dim  # QK^T and AV
        macs += 2 * mlp_ratio * n_mlp * dim * dim  # two MLP linears
    macs += dim * num_classes
    return macs / 1e9
