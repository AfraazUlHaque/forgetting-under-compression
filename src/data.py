"""CIFAR-100 loading and on-device batching.

The whole dataset (uint8, 32x32) lives on the GPU; cropping, flipping, resizing to 224 and
normalisation are done there in batch. On Kaggle's 4 CPU cores a normal DataLoader that
resizes to 224 would be the bottleneck, not the GPU.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .cifar_meta import CLASSES
from .splits import drop_class, drop_hashes, image_hashes, split_fingerprint, stratified_split

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


@dataclass
class Cifar100:
    x_train: np.ndarray  # (50000, 32, 32, 3) uint8 -- the official training set
    y_train: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    h_train: np.ndarray  # MD5 of each image's bytes
    h_test: np.ndarray


def load_cifar100(root: str) -> Cifar100:
    from torchvision.datasets import CIFAR100

    tr = CIFAR100(root, train=True, download=True)
    te = CIFAR100(root, train=False, download=True)
    if list(tr.classes) != CLASSES:
        raise RuntimeError("torchvision class order differs from src/cifar_meta.py")
    return Cifar100(tr.data, np.array(tr.targets), te.data, np.array(te.targets),
                    image_hashes(tr.data), image_hashes(te.data))


@dataclass
class Splits:
    train: np.ndarray  # indices into the official training set (about 45k)
    val: np.ndarray  # indices into the official training set (about 5k)
    fingerprint: dict
    dedup: dict  # how many images were removed and why


def make_splits(data: Cifar100, split_seed: int, val_per_class: int = 50) -> Splits:
    """Stratified 45k/5k split, then content de-duplication: no image may appear (byte for
    byte) in more than one of train / val / test."""
    train, val = stratified_split(data.y_train, val_per_class, split_seed)
    test_h = set(data.h_test.tolist())
    val2 = drop_hashes(val, data.h_train, test_h)
    train2 = drop_hashes(train, data.h_train, test_h | set(data.h_train[val2].tolist()))
    dedup = {"val_removed_identical_to_test": int(len(val) - len(val2)),
             "train_removed_identical_to_val_or_test": int(len(train) - len(train2))}
    fp = {"train": split_fingerprint(train2), "val": split_fingerprint(val2)}
    return Splits(train2, val2, fp, dedup)


def forget_class_hashes(data: Cifar100, cls: int) -> set[str]:
    """Hashes of every image labelled cls anywhere in CIFAR-100 (train and test)."""
    return set(data.h_train[data.y_train == cls].tolist()) | set(data.h_test[data.y_test == cls].tolist())


def training_indices(splits: Splits, data: Cifar100, exclude_class: int | None) -> np.ndarray:
    """Training indices; for Retrained models, every image labelled exclude_class is removed,
    and so is any image byte-identical to one (CIFAR-100 has cross-label duplicates)."""
    idx = drop_class(splits.train, data.y_train, exclude_class)
    if exclude_class is None:
        return idx
    return drop_hashes(idx, data.h_train, forget_class_hashes(data, exclude_class))


class DeviceBatches:
    """Iterate over (images, labels) batches built on device from uint8 CIFAR arrays."""

    def __init__(
        self,
        x: np.ndarray,
        y: np.ndarray,
        batch_size: int,
        device: torch.device | str,
        train: bool,
        img_size: int = 224,
        seed: int = 0,
        drop_last: bool = False,
        labels_override: np.ndarray | None = None,
    ):
        self.device = torch.device(device)
        self.x = torch.from_numpy(np.ascontiguousarray(x)).permute(0, 3, 1, 2).contiguous().to(self.device)
        labels = y if labels_override is None else labels_override
        self.y = torch.as_tensor(np.asarray(labels), dtype=torch.long, device=self.device)
        self.batch_size, self.train, self.img_size = batch_size, train, img_size
        self.drop_last = drop_last
        self.gen = torch.Generator(device="cpu").manual_seed(seed)
        self.mean, self.std = MEAN.to(self.device), STD.to(self.device)

    def __len__(self) -> int:
        n = len(self.y)
        return n // self.batch_size if self.drop_last else -(-n // self.batch_size)

    def _augment(self, xb: torch.Tensor) -> torch.Tensor:
        """Random 32x32 crop from a 4-pixel reflect-padded image, then random horizontal flip."""
        b = xb.shape[0]
        padded = F.pad(xb, (4, 4, 4, 4), mode="reflect")
        off = torch.randint(0, 9, (b, 2), generator=self.gen).to(self.device)
        base = torch.arange(32, device=self.device)
        rows = (off[:, 0:1] + base)[:, :, None]  # (B, 32, 1)
        cols = (off[:, 1:2] + base)[:, None, :]  # (B, 1, 32)
        bidx = torch.arange(b, device=self.device)[:, None, None]
        out = padded.permute(0, 2, 3, 1)[bidx, rows, cols].permute(0, 3, 1, 2)
        flip = (torch.rand(b, generator=self.gen) < 0.5).to(self.device)
        return torch.where(flip[:, None, None, None], out.flip(-1), out)

    def prepare(self, xb_uint8: torch.Tensor, augment: bool) -> torch.Tensor:
        xb = xb_uint8.float() / 255.0
        if augment:
            xb = self._augment(xb)
        xb = F.interpolate(xb, size=self.img_size, mode="bilinear", align_corners=False)
        return (xb - self.mean) / self.std

    def __iter__(self):
        n = len(self.y)
        order = torch.randperm(n, generator=self.gen).to(self.device) if self.train else torch.arange(n, device=self.device)
        for s in range(0, n, self.batch_size):
            idx = order[s : s + self.batch_size]
            if self.drop_last and len(idx) < self.batch_size:
                break
            yield self.prepare(self.x[idx], augment=self.train), self.y[idx]


def preprocess_pil(img, img_size: int = 224) -> torch.Tensor:
    """Single PIL image -> normalised (1, 3, H, W) tensor, same pipeline as evaluation
    (downsample to 32x32 first, so demo inputs look like CIFAR to the model)."""
    img = img.convert("RGB").resize((32, 32))
    x = torch.from_numpy(np.asarray(img)).permute(2, 0, 1)[None].float() / 255.0
    x = F.interpolate(x, size=img_size, mode="bilinear", align_corners=False)
    return (x - MEAN) / STD
