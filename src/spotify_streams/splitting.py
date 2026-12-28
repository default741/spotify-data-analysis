"""Random splits for training, validation and testing."""

from collections.abc import Iterator

import numpy as np


def holdout_split(
    count: int, ratio: float, rng: np.random.RandomState
) -> tuple[np.ndarray, np.ndarray]:
    """Shuffle row positions and hold some out.

    Args:
        count: Number of rows.
        ratio: Share of rows to hold out.
        rng: Source of randomness.

    Returns:
        Positions of the kept rows and of the held-out rows.
    """
    if not 0 < ratio < 1:
        raise ValueError("ratio must be between 0 and 1.")
    order = rng.permutation(count)
    held_out = int(ratio * count)
    return order[held_out:], order[:held_out]


def k_fold(
    count: int, folds: int, rng: np.random.RandomState
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield training and test positions for shuffled k-fold cross-validation."""
    parts = np.array_split(rng.permutation(count), folds)
    for index, test in enumerate(parts):
        train = np.concatenate(parts[:index] + parts[index + 1 :])
        yield train, test


def grouped_k_fold(
    groups: np.ndarray, folds: int, rng: np.random.RandomState
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield folds in which rows of one group never sit on both sides.

    Args:
        groups: One label per row.
        folds: Number of folds.
        rng: Source of randomness.

    Yields:
        Positions of the training rows and of the test rows.
    """
    groups = np.asarray(groups)
    labels = np.unique(groups)
    for _, test in k_fold(len(labels), folds, rng):
        is_test = np.isin(groups, labels[test])
        yield np.flatnonzero(~is_test), np.flatnonzero(is_test)
