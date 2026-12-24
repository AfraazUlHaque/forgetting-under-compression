"""Tests for the from-scratch token reduction (ToMe, random merging, attention pruning)."""
import copy

import pytest
import timm
import torch

from src.models import reduced_forward
from src.schedule import tokens_per_layer
from src.tome import Reducer, attention_prune, bipartite_merge, random_prune

RATES = [0, 4, 8, 12, 16]


@pytest.fixture(scope="module")
def deit():
    torch.manual_seed(0)
    # Random weights: these tests check the computation, not accuracy (no download needed).
    return timm.create_model("deit_tiny_patch16_224", pretrained=False, num_classes=100).eval()


@pytest.fixture(scope="module")
def images():
    torch.manual_seed(1)
    return torch.randn(2, 3, 224, 224)


@torch.no_grad()
def test_r0_matches_unmodified_timm(deit, images):
    ours, _ = reduced_forward(deit, images, Reducer(r=0))
    assert torch.allclose(ours, deit(images), atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("mode", ["tome", "random", "prune", "random_prune"])
@torch.no_grad()
def test_token_counts_follow_schedule(deit, images, mode):
    for r in RATES:
        _, _, trace = reduced_forward(deit, images, Reducer(r=r, mode=mode), return_trace=True)
        assert trace == tokens_per_layer(197, r, 12), (mode, r)


@torch.no_grad()
def test_random_merging_removes_same_number_as_tome(deit, images):
    for r in RATES:
        t = reduced_forward(deit, images, Reducer(r=r, mode="tome"), return_trace=True)[2]
        rnd = reduced_forward(deit, images, Reducer(r=r, mode="random"), return_trace=True)[2]
        assert t == rnd


def _layers(mode: str, r: int = 16, n: int = 197, c: int = 8, seed: int = 0):
    """Apply 12 layers of reduction to random tokens; yield (x, size, cls_vector) each layer."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(3, n, c, generator=g)
    x[:, 0] = 42.0  # tagged class token
    size = torch.ones(3, n, 1)
    for _ in range(12):
        metric = torch.randn(3, x.shape[1], 4, generator=g)
        if mode == "prune":
            x, size = attention_prune(x, size, torch.rand(3, x.shape[1], generator=g), r)
        elif mode == "random_prune":
            x, size = random_prune(x, size, r, g)
        else:
            x, size = bipartite_merge(x, size, metric, r, generator=g, random_pairs=mode == "random")
        yield x, size


@pytest.mark.parametrize("mode", ["tome", "random"])
def test_sizes_always_sum_to_original_count(mode):
    for x, size in _layers(mode):
        assert torch.allclose(size.sum(dim=1), torch.full((3, 1), 197.0))


@pytest.mark.parametrize("mode", ["tome", "random", "prune", "random_prune"])
def test_class_token_never_merged(mode):
    for x, size in _layers(mode):
        assert torch.all(x[:, 0] == 42.0) and torch.all(size[:, 0] == 1.0)


def test_merge_is_size_weighted_average():
    # positions 0,2,4 form set A (0 = class token); positions 1,3 form set B
    x = torch.tensor([[[0.0], [1.0], [3.0], [5.0], [7.0]]])
    size = torch.tensor([[[1.0], [2.0], [1.0], [1.0], [1.0]]])
    metric = torch.tensor([[[1.0, 0], [1.0, 0], [1.0, 0], [0, 1.0], [0.5, 1.0]]])
    new_x, new_size = bipartite_merge(x, size, metric, r=1)
    # token 2 (value 3, size 1) matches token 1 (value 1, size 2) exactly -> (2*1 + 3)/3.
    # Output order: kept A tokens [0, 4], then B tokens [1+2 merged, 3].
    assert new_x[0, :, 0].tolist() == pytest.approx([0.0, 7.0, 5 / 3, 5.0])
    assert new_size[0, :, 0].tolist() == [1.0, 1.0, 3.0, 1.0]


def test_gradients_flow_through_merging(deit, images):
    model = copy.deepcopy(deit).train()
    logits, _ = reduced_forward(model, images, Reducer(r=8))
    logits.sum().backward()
    assert model.patch_embed.proj.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("r", [4, 8, 16])
@torch.no_grad()
def test_matches_official_tome(deit, images, r):
    """Reference check against facebookresearch/ToMe (CC BY-NC 4.0; used only here)."""
    from tome.patch.timm import apply_patch  # pip install git+https://github.com/facebookresearch/ToMe

    ref = copy.deepcopy(deit)
    apply_patch(ref)
    ref.r = r
    ours, _ = reduced_forward(deit, images, Reducer(r=r))
    assert torch.allclose(ours, ref(images), atol=1e-4, rtol=1e-4)


def test_random_prune_keeps_a_random_subset_in_order():
    """Kept tokens are original tokens, in their original order, and not the attention choice."""
    g = torch.Generator().manual_seed(0)
    x = torch.arange(197, dtype=torch.float).view(1, 197, 1).repeat(4, 1, 1)
    size = torch.ones(4, 197, 1)
    out, s2 = random_prune(x, size, 16, g)
    assert out.shape == (4, 181, 1) and torch.all(s2 == 1)
    for b in range(4):
        v = out[b, :, 0]
        assert v[0] == 0 and torch.all(v[1:] > v[:-1])  # CLS first, order kept, no duplicates
    assert not torch.equal(out[0], out[1])  # different images drop different tokens
    attn = torch.arange(197, dtype=torch.float).view(1, 197).repeat(4, 1)  # prune drops lowest ids
    pr, _ = attention_prune(x, size, attn, 16)
    assert not torch.equal(pr, out)


def test_random_prune_is_seeded():
    x, size = torch.randn(2, 197, 3), torch.ones(2, 197, 1)
    a = random_prune(x, size, 8, torch.Generator().manual_seed(5))[0]
    b = random_prune(x, size, 8, torch.Generator().manual_seed(5))[0]
    assert torch.equal(a, b)
