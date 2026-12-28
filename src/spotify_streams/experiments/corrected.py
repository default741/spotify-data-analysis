"""Corrected experiment: same question and data, with the known flaws fixed."""

import warnings
from itertools import product
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LinearRegression as LibraryLinear

from spotify_streams import metrics
from spotify_streams.data import TARGET, TITLE, clean, song_groups
from spotify_streams.features import (
    ORIGINAL_DROPPED,
    MinMaxScaler,
    build_corrected_features,
    build_original_features,
    select_significant,
)
from spotify_streams.models import (
    LinearRegression,
    NeuralNetworkRegressor,
    RandomForestRegressor,
)
from spotify_streams.splitting import grouped_k_fold

Config = dict[str, Any]


def _fit_network(
    features: np.ndarray, target: np.ndarray, groups: np.ndarray, config: Config, seed
) -> tuple[NeuralNetworkRegressor, dict[str, float]]:
    """Choose settings on an inner validation split, then refit on all rows."""
    settings = config["neural_network"]
    folds = round(1 / settings["inner_validation_ratio"])
    rng = np.random.RandomState(seed)
    train, validation = next(grouped_k_fold(groups, folds, rng))

    def build(rate: float, epochs: int) -> NeuralNetworkRegressor:
        return NeuralNetworkRegressor(
            np.random.RandomState(seed), settings["hidden_layers"], rate, epochs
        )

    best_score, best = -np.inf, None
    for rate, epochs in product(settings["learning_rates"], settings["epochs"]):
        with warnings.catch_warnings():
            # A diverging candidate produces non-finite scores and is skipped.
            warnings.simplefilter("ignore", RuntimeWarning)
            model = build(rate, epochs).fit(features[train], target[train])
            predicted = model.predict(features[validation])
            score = metrics.r_squared(target[validation], predicted)
        if np.isfinite(score) and score > best_score:
            best_score, best = score, (rate, epochs)
    if best is None:
        raise RuntimeError("Every neural network setting diverged.")
    chosen = {"learning_rate": best[0], "epochs": best[1]}
    return build(*best).fit(features, target), chosen


def _ablate_linear(
    candidates: pd.DataFrame,
    original: pd.DataFrame,
    selected: list[str],
    target: np.ndarray,
    split: tuple[np.ndarray, np.ndarray],
    config: Config,
    seed: int,
) -> dict[str, float]:
    """Undo one correction at a time and return the R-squared of each variant."""
    train, test = split
    table = candidates[selected]
    encoded = [name for name in original if name.startswith(("key_", "mode_"))]
    plain = table.drop(columns=[name for name in table if name in encoded])
    shazam = "in_shazam_charts"
    variants = {
        "corrected": (table, False, True),
        "keep_shazam_charts": (
            table.drop(columns=shazam, errors="ignore").join(candidates[shazam]),
            False,
            True,
        ),
        "keep_playlist_total": (table.join(original["all_playlists"]), False, True),
        "impute_missing_keys": (plain.join(original[encoded]), False, True),
        "penalise_intercept": (table, True, True),
        "allow_negative_streams": (table, False, False),
    }
    scaler = MinMaxScaler().fit(target[train])
    scaled = scaler.transform(target)
    scores = {}
    for name, (columns, penalise, clip) in variants.items():
        values = columns.to_numpy(dtype=float)
        features = MinMaxScaler().fit(values[train]).transform(values)
        model = LinearRegression(
            np.random.RandomState(seed),
            penalise_intercept=penalise,
            **config["linear_regression"],
        ).fit(features[train], scaled[train])
        streams = scaler.inverse_transform(model.predict(features[test]))
        if clip:
            streams = np.maximum(streams, 0)
        scores[name] = metrics.r_squared(target[test], streams)
    return scores


def _run_fold(
    candidates: pd.DataFrame,
    original: pd.DataFrame,
    target: np.ndarray,
    groups: np.ndarray,
    split: tuple[np.ndarray, np.ndarray],
    config: Config,
    seed: int,
) -> dict[str, Any]:
    """Train every model on one fold and score it in streams."""
    train, test = split
    level = config["features"]["significance_level"]
    selected = select_significant(candidates.iloc[train], target[train], level)
    values = candidates[selected].to_numpy(dtype=float)
    features = MinMaxScaler().fit(values[train]).transform(values)
    old_values = original.to_numpy(dtype=float)
    old_features = MinMaxScaler().fit(old_values[train]).transform(old_values)
    single = candidates[["in_spotify_playlists"]].to_numpy(dtype=float)
    scaler = MinMaxScaler().fit(target[train])
    scaled = scaler.transform(target)

    settings = config["linear_regression"]
    linear = LinearRegression(
        np.random.RandomState(seed), penalise_intercept=False, **settings
    ).fit(features[train], scaled[train])
    old_linear = LinearRegression(np.random.RandomState(seed), **settings).fit(
        old_features[train], scaled[train]
    )
    network, chosen = _fit_network(
        features[train], scaled[train], groups[train], config, seed
    )
    forest = RandomForestRegressor(
        np.random.RandomState(seed), **config["random_forest"]
    ).fit(features[train], scaled[train])
    playlists = LibraryLinear().fit(single[train], scaled[train])

    predictions = {
        "mean": np.full(len(test), scaled[train].mean()),
        "spotify_playlists_only": playlists.predict(single[test]),
        "original_linear_regression": old_linear.predict(old_features[test]),
        "linear_regression": linear.predict(features[test]),
        "neural_network": network.predict(features[test]),
        "random_forest": forest.predict(features[test]),
    }
    scores = {}
    for name, predicted in predictions.items():
        streams = scaler.inverse_transform(predicted)
        if name != "original_linear_regression":
            streams = np.maximum(streams, 0)  # A song cannot have negative streams.
        scores[name] = {
            "r2": metrics.r_squared(target[test], streams),
            "rmse": metrics.rmse(target[test], streams),
            "mae": metrics.mae(target[test], streams),
        }
    ablation = _ablate_linear(
        candidates, original, selected, target, split, config, seed
    )
    return {
        "scores": scores,
        "selected": selected,
        "network": chosen,
        "ablation": ablation,
    }


def run(raw: pd.DataFrame, config: Config, jobs: int = -1) -> dict[str, Any]:
    """Compare all models with repeated, grouped cross-validation.

    Args:
        raw: Table returned by `spotify_streams.data.load_raw`.
        config: Settings from `configs/corrected.toml`.
        jobs: Number of parallel processes.

    Returns:
        Scores per fold, their summary and how often each feature was selected.
    """
    data = clean(raw)
    data = data[~data[TITLE].isin(config["data"]["exclude_tracks"])]
    data = data.reset_index(drop=True)
    target = data[TARGET].to_numpy()
    groups = song_groups(data).to_numpy()
    candidates = build_corrected_features(data)
    original = build_original_features(data).drop(columns=[TARGET, *ORIGINAL_DROPPED])

    rng = np.random.RandomState(config["seed"])
    evaluation = config["evaluation"]
    splits = [
        split
        for _ in range(evaluation["repeats"])
        for split in grouped_k_fold(groups, evaluation["folds"], rng)
    ]
    outputs = Parallel(n_jobs=jobs)(
        delayed(_run_fold)(
            candidates, original, target, groups, split, config, config["seed"] + index
        )
        for index, split in enumerate(splits)
    )

    folds = pd.DataFrame(
        {"fold": index, "model": model, **scores}
        for index, output in enumerate(outputs)
        for model, scores in output["scores"].items()
    )
    summary = folds.groupby("model", sort=False)[["r2", "rmse", "mae"]]
    r2 = folds.pivot(index="fold", columns="model", values="r2")
    selected = pd.Series([name for output in outputs for name in output["selected"]])
    network = pd.Series([str(output["network"]) for output in outputs])
    return {
        "songs": len(data),
        "candidate_features": candidates.columns.tolist(),
        "evaluations": len(outputs),
        "mean": summary.mean().to_dict("index"),
        "sd": summary.std().to_dict("index"),
        "wins_over_linear_regression": {
            name: int((r2[name] > r2["linear_regression"]).sum())
            for name in r2
            if name != "linear_regression"
        },
        "ablation_r2": pd.DataFrame([output["ablation"] for output in outputs])
        .mean()
        .to_dict(),
        "features_per_fold": [len(output["selected"]) for output in outputs],
        "times_selected": selected.value_counts().to_dict(),
        "network_settings": network.value_counts().to_dict(),
        "folds": folds.to_dict("records"),
    }
