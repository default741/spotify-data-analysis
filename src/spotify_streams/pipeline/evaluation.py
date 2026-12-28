"""Metrics, cross-validation and confidence intervals."""

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, clone

from spotify_streams import metrics
from spotify_streams.pipeline.splitting import Folds

PRIMARY = "rmse_log"


def score(actual_log: np.ndarray, predicted_log: np.ndarray) -> dict[str, float]:
    """Score predictions made on the log10 scale.

    Args:
        actual_log: True log10 streams.
        predicted_log: Predicted log10 streams.

    Returns:
        Errors on the log scale and, after converting back, in streams.
    """
    actual_log = np.asarray(actual_log, dtype=float)
    predicted_log = np.asarray(predicted_log, dtype=float)
    actual, predicted = 10**actual_log, 10**predicted_log
    return {
        "rmse_log": metrics.rmse(actual_log, predicted_log),
        "r2_log": metrics.r_squared(actual_log, predicted_log),
        "mae_streams": metrics.mae(actual, predicted),
        "r2_streams": metrics.r_squared(actual, predicted),
        "median_error_percent": float(
            np.median(np.abs(predicted - actual) / actual) * 100
        ),
    }


def _score_fold(
    estimator: BaseEstimator,
    features: pd.DataFrame,
    target: np.ndarray,
    split: tuple[np.ndarray, np.ndarray],
) -> dict[str, float]:
    train, held_out = split
    model = clone(estimator).fit(features.iloc[train], target[train])
    scores = score(target[held_out], model.predict(features.iloc[held_out]))
    fitted = model.predict(features.iloc[train])
    scores["train_rmse_log"] = metrics.rmse(target[train], fitted)
    return scores


def cross_validate(
    estimators: dict[str, BaseEstimator],
    features: pd.DataFrame,
    target: np.ndarray,
    folds: Folds,
    jobs: int = -1,
) -> pd.DataFrame:
    """Score every estimator on the same folds.

    Args:
        estimators: Unfitted pipelines by name. Each is refitted in every fold.
        features: Training songs.
        target: log10 streams of the training songs.
        folds: Pairs of training and validation positions.
        jobs: Number of parallel processes.

    Returns:
        One row per estimator and fold.
    """
    tasks = [(name, number) for name in estimators for number in range(len(folds))]
    scores = Parallel(n_jobs=jobs, max_nbytes=None)(
        delayed(_score_fold)(estimators[name], features, target, folds[number])
        for name, number in tasks
    )
    rows = [
        {"name": name, "fold": number, **values}
        for (name, number), values in zip(tasks, scores, strict=True)
    ]
    return pd.DataFrame(rows)


def summarise(folds: pd.DataFrame) -> pd.DataFrame:
    """Return the mean of every metric and the spread of the primary one."""
    grouped = folds.drop(columns="fold").groupby("name", sort=False)
    table = grouped.mean()
    table.insert(1, "rmse_log_sd", grouped[PRIMARY].std())
    return table


def paired_difference(folds: pd.DataFrame, name: str, reference: str) -> dict:
    """Compare two estimators fold by fold.

    Args:
        folds: Result of `cross_validate`.
        name: Estimator of interest.
        reference: Estimator to compare with.

    Returns:
        Mean change in the primary error (negative is better) and the number of
        folds won.
    """
    table = folds.pivot(index="fold", columns="name", values=PRIMARY)
    change = table[name] - table[reference]
    return {
        "change": float(change.mean()),
        "folds_won": int((change < 0).sum()),
        "folds": len(change),
    }


def bootstrap(
    actual_log: np.ndarray,
    predictions: dict[str, np.ndarray],
    groups: pd.Series,
    samples: int,
    seed: int,
) -> dict[str, dict[str, np.ndarray]]:
    """Resample test artists to see how uncertain the scores are.

    Whole artists are drawn, because songs by one artist are not independent.

    Args:
        actual_log: True log10 streams.
        predictions: Predicted log10 streams by model.
        groups: Lead artist of every song.
        samples: Number of resamples.
        seed: Seed of the resampling.

    Returns:
        Resampled values by model and metric. All models share each resample.
    """
    rng = np.random.default_rng(seed)
    rows = [np.flatnonzero(groups == name) for name in groups.unique()]
    names = ("rmse_log", "r2_log", "mae_streams", "r2_streams")
    values = {model: {name: [] for name in names} for model in predictions}
    for _ in range(samples):
        drawn = rng.integers(len(rows), size=len(rows))
        chosen = np.concatenate([rows[index] for index in drawn])
        for model, predicted in predictions.items():
            result = score(actual_log[chosen], predicted[chosen])
            for name in names:
                values[model][name].append(result[name])
    return {
        model: {name: np.array(column) for name, column in result.items()}
        for model, result in values.items()
    }


def interval(values: np.ndarray) -> list[float]:
    """Return the middle 95% of some values."""
    return [float(value) for value in np.percentile(values, [2.5, 97.5])]
