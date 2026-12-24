"""Model creation and a token-reduced forward pass for timm Vision Transformers."""
from __future__ import annotations

import timm
import torch
import torch.nn as nn

from .tome import Reducer


def create_vit(name: str = "deit_tiny_patch16_224", num_classes: int = 100, pretrained: bool = True) -> nn.Module:
    """ImageNet-pretrained timm ViT with a fresh num_classes head (num_classes=1000 keeps it)."""
    return timm.create_model(name, pretrained=pretrained, num_classes=num_classes)


def _attention(attn: nn.Module, x: torch.Tensor, size: torch.Tensor | None):
    """timm Attention re-implemented so we can (a) add proportional attention and
    (b) return the head-averaged keys (merge metric) and the class token's attention."""
    b, n, c = x.shape
    qkv = attn.qkv(x).reshape(b, n, 3, attn.num_heads, c // attn.num_heads).permute(2, 0, 3, 1, 4)
    q, k, v = qkv.unbind(0)
    q, k = attn.q_norm(q), attn.k_norm(k)
    logits = (q * attn.scale) @ k.transpose(-2, -1)
    if size is not None:
        logits = logits + size.log()[:, None, None, :, 0]
    weights = attn.attn_drop(logits.softmax(dim=-1))
    out = (weights @ v).transpose(1, 2).reshape(b, n, c)
    out = getattr(attn, "norm", nn.Identity())(out)
    out = attn.proj_drop(attn.proj(out))
    cls_attn = weights[:, :, 0, :].mean(dim=1)  # (B, N)
    return out, k.mean(dim=1), cls_attn


def reduced_forward(
    vit: nn.Module, images: torch.Tensor, reducer: Reducer | None = None, return_trace: bool = False
):
    """Forward a timm VisionTransformer with token reduction between attention and MLP.

    Returns (logits, features) where features are the pre-logit class-token embedding,
    plus the per-layer token counts if return_trace. With reducer None (or r=0) the
    computation is identical to vit(images).
    """
    reducer = reducer or Reducer(r=0)
    x = vit.patch_embed(images)
    x = vit._pos_embed(x)
    x = vit.patch_drop(x)
    x = vit.norm_pre(x)
    size = torch.ones(x.shape[0], x.shape[1], 1, device=x.device, dtype=x.dtype)
    reducer.start(len(vit.blocks), x.device)
    n0 = x.shape[1]
    for i, blk in enumerate(vit.blocks):
        # sizes are all 1 until the first reduction, and log(1) = 0, so skip the no-op add
        use_size = reducer.prop_attn and reducer.mode not in ("prune", "random_prune") and x.shape[1] < n0
        a, metric, cls_attn = _attention(blk.attn, blk.norm1(x), size if use_size else None)
        x = x + blk.drop_path1(blk.ls1(a))
        x, size = reducer(i, x, size, metric, cls_attn)
        x = x + blk.drop_path2(blk.ls2(blk.mlp(blk.norm2(x))))
    x = vit.norm(x)
    feats = vit.forward_head(x, pre_logits=True)
    logits = vit.head(feats)
    if return_trace:
        return logits, feats, [n0] + list(reducer.trace)
    return logits, feats


class ReducedViT(nn.Module):
    """nn.Module wrapper so a fixed reducer can be used like a normal model (e.g. in the demo)."""

    def __init__(self, vit: nn.Module, reducer: Reducer | None = None):
        super().__init__()
        self.vit = vit
        self.reducer = reducer or Reducer(r=0)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return reduced_forward(self.vit, images, self.reducer)[0]
