"""Reproduce the original assignment, including its known flaws.

One random generator is shared by every step, in the same order as the notebook,
so the published scores can be reproduced digit for digit.
"""

from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LinearRegression as LibraryLinear
from sklearn.linear_model import Ridge

from spotify_streams import metrics
from spotify_streams.data import TARGET, clean
from spotify_streams.features import (
    CHARTS,
    ORIGINAL_DROPPED,
    PLAYLISTS,
    MinMaxScaler,
    build_original_features,
)
from spotify_streams.models import LinearRegression, NeuralNetworkRegressor
from spotify_streams.splitting import holdout_split, k_fold

Config = dict[str, Any]
Scores = dict[str, float]

# The original network left all other columns, such as playlist totals, unscaled.
NETWORK_SCALED = [
    *PLAYLISTS,
    *CHARTS,
    "artist_count",
    "liveness_%",
    "speechiness_%",
    "danceability_%",
    "released_year",
]


def _score(actual: np.ndarray, predicted: np.ndarray) -> Scores:
    return {
        "r2": metrics.r_squared(actual, predicted),
        "mse": metrics.mse(actual, predicted),
        "rmse": metrics.rmse(actual, predicted),
    }


def _linear(config: Config, rng: np.random.RandomState) -> LinearRegression:
    return LinearRegression(rng, **config["linear_regression"])


def _cross_validate(
    features: np.ndarray, target: np.ndarray, config: Config, rng: np.random.RandomState
) -> float:
    """Return the mean R-squared over shuffled folds."""
    scores = []
    for train, test in k_fold(len(target), config["split"]["cv_folds"], rng):
        model = _linear(config, rng).fit(features[train], target[train])
        scores.append(metrics.r_squared(target[test], model.predict(features[test])))
    return float(np.mean(scores))


def _learning_curve(
    train: tuple[np.ndarray, np.ndarray],
    validation: tuple[np.ndarray, np.ndarray],
    config: Config,
    rng: np.random.RandomState,
) -> list[Scores]:
    """Score models trained on growing shares of the training data."""
    curve = []
    for share in np.linspace(0.1, 1.0, 10):
        count = int(share * len(train[1]))
        features, target = train[0][:count], train[1][:count]
        model = _linear(config, rng).fit(features, target)
        curve.append(
            {
                "songs": count,
                "train_r2": metrics.r_squared(target, model.predict(features)),
                "validation_r2": metrics.r_squared(
                    validation[1], model.predict(validation[0])
                ),
            }
        )
    return curve


def _baselines(
    table: pd.DataFrame, features: np.ndarray, target: np.ndarray, rest, test
) -> dict[str, np.ndarray]:
    """Predict the test rows with simple or library models."""
    single = table[["in_spotify_playlists"]].to_numpy(dtype=float)
    return {
        "mean": np.full(len(test), target[rest].mean()),
        "spotify_playlists_only": LibraryLinear()
        .fit(single[rest], target[rest])
        .predict(single[test]),
        "library_ridge": Ridge(alpha=1.0)
        .fit(features[rest], target[rest])
        .predict(features[test]),
    }


def _original_network(
    processed: pd.DataFrame, config: Config, rng: np.random.RandomState
) -> Scores:
    """Run the neural network cell, which the submitted notebook never ran."""
    dropped = [column for column in ORIGINAL_DROPPED if column != "liveness_%"]
    table = processed.drop(columns=[TARGET, *dropped]).astype(float)
    target = processed[TARGET].to_numpy()
    train, test = holdout_split(len(table), config["split"]["test_ratio"], rng)
    scaler = MinMaxScaler().fit(table.iloc[train][NETWORK_SCALED])
    table[NETWORK_SCALED] = scaler.transform(table[NETWORK_SCALED])
    features = table.to_numpy()
    scaled = MinMaxScaler().fit(target[train]).transform(target)
    model = NeuralNetworkRegressor(rng, original=True, **config["neural_network"])
    model.fit(features[train], scaled[train])
    return _score(scaled[test], model.predict(features[test]))


def _split_and_scale(
    table: pd.DataFrame, target: np.ndarray, config: Config, rng: np.random.RandomState
):
    """Split twice, then scale everything with the training rows."""
    rest, test = holdout_split(len(table), config["split"]["test_ratio"], rng)
    kept, held = holdout_split(len(rest), config["split"]["validation_ratio"], rng)
    train, validation = rest[kept], rest[held]
    values = table.to_numpy(dtype=float)
    features = MinMaxScaler().fit(values[train]).transform(values)
    scaler = MinMaxScaler().fit(target[train])
    order = np.concatenate([train, validation])
    return train, validation, order, test, features, scaler


def _repeat_once(
    table: pd.DataFrame, target: np.ndarray, config: Config, seed: int
) -> Scores:
    """Repeat the original procedure on a new random split."""
    rng = np.random.RandomState(seed)
    train, validation, rest, test, features, scaler = _split_and_scale(
        table, target, config, rng
    )
    scaled = scaler.transform(target)
    first = _linear(config, rng).fit(features[train], scaled[train])
    final = _linear(config, rng).fit(features[rest], scaled[rest])
    predictions = {
        "linear_regression": final.predict(features[test]),
        **_baselines(table, features, scaled, rest, test),
    }
    scores = {
        name: metrics.r_squared(scaled[test], values)
        for name, values in predictions.items()
    }
    scores["validation"] = metrics.r_squared(
        scaled[validation], first.predict(features[validation])
    )
    return scores


def run(raw: pd.DataFrame, config: Config, jobs: int = -1) -> dict[str, Any]:
    """Reproduce the assignment and measure how much its scores vary.

    Args:
        raw: Table returned by `spotify_streams.data.load_raw`.
        config: Settings from `configs/original.toml`.
        jobs: Number of parallel processes for the repeated splits.

    Returns:
        Scores, test predictions, coefficients and the stability check.
    """
    rng = np.random.RandomState(config["seed"])
    processed = build_original_features(clean(raw))
    table = processed.drop(columns=[TARGET, *ORIGINAL_DROPPED])
    target = processed[TARGET].to_numpy()
    train, validation, rest, test, features, scaler = _split_and_scale(
        table, target, config, rng
    )
    scaled = scaler.transform(target)

    model = _linear(config, rng).fit(features[train], scaled[train])
    results: dict[str, Any] = {
        "songs": {
            "train": len(train),
            "validation": len(validation),
            "test": len(test),
        },
        "features": table.columns.tolist(),
        "matrix_rank_with_intercept": int(
            np.linalg.matrix_rank(np.column_stack([np.ones(len(table)), features]))
        ),
        "train": _score(scaled[train], model.predict(features[train])),
        "train_cross_validation_r2": _cross_validate(
            features[train], scaled[train], config, rng
        ),
        "validation": _score(scaled[validation], model.predict(features[validation])),
        "learning_curve": _learning_curve(
            (features[train], scaled[train]),
            (features[validation], scaled[validation]),
            config,
            rng,
        ),
    }

    final = _linear(config, rng).fit(features[rest], scaled[rest])
    predicted = final.predict(features[test])
    results["final_train"] = _score(scaled[rest], final.predict(features[rest]))
    results["final_cross_validation_r2"] = _cross_validate(
        features[rest], scaled[rest], config, rng
    )
    results["test"] = _score(scaled[test], predicted)

    actual_streams = target[test]
    predicted_streams = scaler.inverse_transform(predicted)
    results["test_streams"] = {
        "rmse": metrics.rmse(actual_streams, predicted_streams),
        "mae": metrics.mae(actual_streams, predicted_streams),
        "negative_predictions": int((predicted_streams < 0).sum()),
        # Rounded to millions and unnamed, so the file does not republish the data.
        "actual_millions": np.round(actual_streams / 1e6).tolist(),
        "predicted_millions": np.round(predicted_streams / 1e6).tolist(),
    }
    results["test_baselines_r2"] = {
        name: metrics.r_squared(scaled[test], values)
        for name, values in _baselines(table, features, scaled, rest, test).items()
    }
    results["coefficients"] = dict(zip(table.columns, final.coef.tolist(), strict=True))
    results["neural_network_test"] = _original_network(processed, config, rng)

    first_seed = config["stability"]["first_seed"]
    seeds = range(first_seed, first_seed + config["stability"]["num_splits"])
    repeats = pd.DataFrame(
        Parallel(n_jobs=jobs)(
            delayed(_repeat_once)(table, target, config, seed) for seed in seeds
        )
    )
    beats = repeats["linear_regression"] > repeats["spotify_playlists_only"]
    results["stability"] = {
        "splits": len(repeats),
        "beats_playlists_only": int(beats.sum()),
        "r2": {
            name: {
                "mean": float(column.mean()),
                "sd": float(column.std()),
                "p5": float(column.quantile(0.05)),
                "p95": float(column.quantile(0.95)),
            }
            for name, column in repeats.items()
        },
    }
    return results
