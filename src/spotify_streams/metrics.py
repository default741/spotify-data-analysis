"""Regression metrics written from their definitions."""

import numpy as np


def _pair(actual: np.ndarray, predicted: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if actual.shape != predicted.shape:
        raise ValueError("Actual and predicted values must have the same shape.")
    return actual, predicted


def mse(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Return the mean squared error."""
    actual, predicted = _pair(actual, predicted)
    return float(np.mean((actual - predicted) ** 2))


def rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Return the root mean squared error, in the units of the target."""
    return float(np.sqrt(mse(actual, predicted)))


def mae(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Return the mean absolute error, in the units of the target."""
    actual, predicted = _pair(actual, predicted)
    return float(np.mean(np.abs(actual - predicted)))


def r_squared(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Return the share of variance explained.

    Zero matches always predicting the mean of `actual`; below zero is worse.
    """
    actual, predicted = _pair(actual, predicted)
    residual = np.sum((actual - predicted) ** 2)
    total = np.sum((actual - actual.mean()) ** 2)
    return float(1 - residual / total)
