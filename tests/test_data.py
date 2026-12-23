"""Data-integrity tests on the real CIFAR-100 (downloads ~170 MB on first run).

CIFAR-100 contains byte-identical images shared between train and test, and even between
classes (the same photo labelled 'otter' and 'seal'). These tests check by image *content*,
not only by index or label.
"""
import numpy as np
import pytest

from src.cifar_meta import CLASSES
from src.common import ROOT, load_config
from src.data import forget_class_hashes, load_cifar100, make_splits, training_indices


@pytest.fixture(scope="module")
def data():
    return load_cifar100(str(ROOT / "data"))


@pytest.fixture(scope="module")
def splits(data):
    return make_splits(data, load_config("configs/pilot.yaml")["split_seed"], 50)


def test_split_sizes_and_index_disjointness(splits):
    removed = splits.dedup["train_removed_identical_to_val_or_test"]
    assert len(splits.train) == 45_000 - removed and removed < 50
    assert len(splits.val) == 5_000 - splits.dedup["val_removed_identical_to_test"]
    assert not set(splits.train.tolist()) & set(splits.val.tolist())


def test_no_identical_image_shared_between_train_val_and_test(data, splits):
    tr = set(data.h_train[splits.train].tolist())
    va = set(data.h_train[splits.val].tolist())
    te = set(data.h_test.tolist())
    assert not tr & va and not tr & te and not va & te


@pytest.mark.parametrize("name", ["otter", "baby", "seal", "oak_tree"])
def test_retrained_training_data_has_no_forget_class(data, splits, name):
    x = CLASSES.index(name)
    idx = training_indices(splits, data, x)
    assert np.sum(data.y_train[idx] == x) == 0  # by label
    assert not set(data.h_train[idx].tolist()) & forget_class_hashes(data, x)  # by content


def test_known_cross_label_duplicate_is_removed(data, splits):
    """Regression: without content filtering, otter photos labelled 'seal' leak into Retrained."""
    x = CLASSES.index("otter")
    naive = splits.train[data.y_train[splits.train] != x]
    leaked = np.isin(data.h_train[naive], list(forget_class_hashes(data, x))).sum()
    assert leaked > 0  # the problem exists in the raw data ...
    assert len(training_indices(splits, data, x)) == len(naive) - leaked  # ... and is removed


def test_split_is_fixed(data, splits):
    assert splits.fingerprint == make_splits(data, 0, 50).fingerprint
