"""Draw every figure used in the documents."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

from spotify_streams.data import TARGET, clean
from spotify_streams.features import CHARTS, PLAYLISTS

BLUE = "#257de0"
ORANGE = "#f47230"
RED = "#dc3c3d"
INK = "#191919"
MUTED = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
MILLION = 1e6

STYLE = {
    "axes.axisbelow": True,
    "axes.edgecolor": AXIS,
    "axes.grid": True,
    "axes.labelcolor": MUTED,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.titlecolor": INK,
    "axes.titlelocation": "left",
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "figure.constrained_layout.use": True,
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "grid.color": GRID,
    "legend.frameon": False,
    "text.color": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
}

LABELS = {
    "in_spotify_playlists": "Spotify playlists",
    "in_apple_playlists": "Apple playlists",
    "in_deezer_playlists": "Deezer playlists",
    "in_spotify_charts": "Spotify charts",
    "in_apple_charts": "Apple charts",
    "in_deezer_charts": "Deezer charts",
    "in_shazam_charts": "Shazam charts",
    "bpm": "Tempo (BPM)",
    "artist_count": "Artist count",
    "released_year": "Release year",
    "released_month": "Release month",
    "released_day": "Release day",
    TARGET: "Streams",
    "mean": "Always predict the mean",
    "spotify_playlists_only": "Spotify playlists only",
    "original_linear_regression": "Linear regression, original",
    "linear_regression": "Linear regression, corrected",
    "neural_network": "Neural network, corrected",
    "random_forest": "Random forest, corrected",
}


def label(name: str) -> str:
    """Return a readable label for a column or model."""
    return LABELS.get(name, name.replace("_%", "").replace("_", " ").capitalize())


def two_decimals(value: float) -> str:
    """Format a number without showing a negative zero."""
    return f"{round(value, 2) + 0.0:.2f}"


def stream_distribution(data: pd.DataFrame) -> Figure:
    """Draw the distribution of the target."""
    figure, axes = plt.subplots(figsize=(7, 3.6))
    streams = data[TARGET] / MILLION
    axes.hist(streams, bins=np.arange(0, 3800, 100), color=BLUE, rwidth=0.9)
    median = streams.median()
    axes.axvline(median, color=MUTED, linestyle=(0, (6, 4)), linewidth=1.5)
    axes.text(median + 40, axes.get_ylim()[1] * 0.93, f"Median {median:.0f}M")
    axes.set(
        title="Most songs sit far below the biggest hits",
        xlabel="Streams (millions)",
        ylabel="Songs",
    )
    axes.grid(axis="x", visible=False)
    return figure


def correlation_bars(summary: dict[str, Any]) -> Figure:
    """Draw the correlation of each numeric column with streams."""
    values = pd.Series({k: v["r"] for k, v in summary["correlations"].items()})
    values = values.sort_values()
    figure, axes = plt.subplots(figsize=(7, 5.6))
    axes.barh([label(name) for name in values.index], values, height=0.6, color=BLUE)
    for row, value in enumerate(values):
        side = "left" if value >= 0 else "right"
        offset = 0.01 if value >= 0 else -0.01
        axes.text(
            value + offset, row, two_decimals(value), va="center", ha=side, size=8.5
        )
    axes.axvline(0, color=AXIS, linewidth=1)
    axes.set(
        title="Playlist counts track streams; audio features barely do",
        xlabel="Pearson correlation with streams (952 songs)",
        xlim=(-0.35, 0.95),
    )
    axes.grid(axis="y", visible=False)
    return figure


def playlists_scatter(data: pd.DataFrame) -> Figure:
    """Draw streams against the strongest single feature."""
    figure, axes = plt.subplots(figsize=(7, 4.2))
    axes.scatter(
        data["in_spotify_playlists"],
        data[TARGET] / MILLION,
        s=26,
        color=BLUE,
        alpha=0.55,
        edgecolor="white",
        linewidth=0.5,
    )
    outlier = data.loc[data[TARGET].idxmin()]
    axes.annotate(
        "Que Vuelvas: 2,762 streams,\nprobably a data error",
        (outlier["in_spotify_playlists"], outlier[TARGET] / MILLION),
        xytext=(12, 0),
        textcoords="offset points",
        va="center",
        size=9,
    )
    axes.set(
        title="Songs on more Spotify playlists have more streams",
        xlabel="Spotify playlists (log scale)",
        ylabel="Streams in millions (log scale)",
        xscale="log",
        yscale="log",
    )
    return figure


def key_counts(data: pd.DataFrame) -> Figure:
    """Draw how many songs have each key, showing that C never appears."""
    order = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    counts = data["key"].value_counts().reindex(order, fill_value=0)
    counts["Missing"] = int(data["key"].isna().sum())
    figure, axes = plt.subplots(figsize=(7, 3.6))
    colors = [ORANGE if name == "Missing" else BLUE for name in counts.index]
    bars = axes.bar(counts.index, counts, width=0.6, color=colors)
    axes.bar_label(bars, padding=2, size=9)
    axes.set(
        title="No song is in C, while 95 have no key",
        xlabel="Key",
        ylabel="Songs",
        ylim=(0, 135),
    )
    axes.grid(axis="x", visible=False)
    return figure


def popularity_heatmap(data: pd.DataFrame) -> Figure:
    """Draw correlations between the popularity features and streams."""
    columns = [*PLAYLISTS, *CHARTS, TARGET]
    matrix = data[columns].corr().to_numpy()
    names = [label(name) for name in columns]
    colormap = LinearSegmentedColormap.from_list("diverging", [RED, "#efefef", BLUE])
    figure, axes = plt.subplots(figsize=(7, 5.4))
    image = axes.imshow(matrix, cmap=colormap, vmin=-1, vmax=1)
    for row, column in np.ndindex(matrix.shape):
        value = matrix[row, column]
        color = "white" if abs(value) > 0.75 else INK
        axes.text(
            column, row, f"{value:.2f}", ha="center", va="center", color=color, size=9
        )
    axes.set_xticks(range(len(names)), names, rotation=35, ha="right")
    axes.set_yticks(range(len(names)), names)
    axes.set_title("Playlist counts overlap with each other")
    axes.grid(visible=False)
    axes.spines[:].set_visible(False)
    axes.tick_params(length=0)
    figure.colorbar(image, ax=axes, shrink=0.8, label="Pearson correlation")
    return figure


def learning_curve(results: dict[str, Any]) -> Figure:
    """Draw the original learning curve."""
    curve = pd.DataFrame(results["learning_curve"])
    figure, axes = plt.subplots(figsize=(7, 3.8))
    for column, color, name in (
        ("train_r2", BLUE, "Training"),
        ("validation_r2", ORANGE, "Validation"),
    ):
        axes.plot(
            curve["songs"],
            curve[column],
            color=color,
            linewidth=2,
            marker="o",
            markeredgecolor="white",
            markersize=7,
            label=name,
        )
    axes.set(
        title="Validation scores level off after about 370 songs",
        xlabel="Training songs",
        ylabel="R²",
    )
    axes.legend(loc="lower right")
    return figure


def test_predictions(results: dict[str, Any]) -> Figure:
    """Draw predicted against actual streams for the original test songs."""
    streams = results["test_streams"]
    actual = np.array(streams["actual_millions"])
    predicted = np.array(streams["predicted_millions"])
    figure, axes = plt.subplots(figsize=(6, 5.2))
    limit = max(actual.max(), predicted.max()) * 1.05
    axes.plot([0, limit], [0, limit], color=MUTED, linestyle=(0, (6, 4)), lw=1.5)
    axes.text(limit * 0.8, limit * 0.86, "Perfect prediction", ha="right", color=MUTED)
    axes.scatter(
        actual, predicted, s=34, color=BLUE, alpha=0.6, edgecolor="white", lw=0.6
    )
    axes.axhline(0, color=AXIS, linewidth=1)
    axes.set(
        title=f"Original model, test set (R² = {results['test']['r2']:.2f})",
        xlabel="Actual streams (millions)",
        ylabel="Predicted streams (millions)",
    )
    return figure


def split_variation(results: dict[str, Any]) -> Figure:
    """Draw how the original scores vary over random splits."""
    stability = results["stability"]["r2"]
    rows = [
        ("Validation", stability["validation"], results["validation"]["r2"]),
        ("Test", stability["linear_regression"], results["test"]["r2"]),
        (
            "Test, Spotify playlists only",
            stability["spotify_playlists_only"],
            results["test_baselines_r2"]["spotify_playlists_only"],
        ),
    ]
    figure, axes = plt.subplots(figsize=(7, 2.9))
    for row, (_, spread, submitted) in enumerate(reversed(rows)):
        axes.plot(
            [spread["p5"], spread["p95"]],
            [row, row],
            color=BLUE,
            linewidth=2,
            label="Middle 90% of 200 random splits" if row == 0 else None,
        )
        axes.scatter(
            spread["mean"],
            row,
            s=70,
            color=BLUE,
            edgecolor="white",
            linewidth=1.5,
            zorder=3,
            label="Mean" if row == 0 else None,
        )
        axes.scatter(
            submitted,
            row,
            s=70,
            marker="D",
            color=ORANGE,
            edgecolor="white",
            linewidth=1.5,
            zorder=4,
            label="Split used in the assignment" if row == 0 else None,
        )
    axes.set_yticks(range(3), [name for name, _, _ in reversed(rows)])
    axes.set(
        title="The 0.84 validation score was a lucky split",
        xlabel="R²",
        ylim=(-0.6, 2.6),
    )
    axes.grid(axis="y", visible=False)
    figure.legend(loc="outside lower center", ncols=3, fontsize=9)
    return figure


def model_comparison(results: dict[str, Any]) -> Figure:
    """Draw the corrected experiment's score for each model."""
    means = pd.Series({name: v["r2"] for name, v in results["mean"].items()})
    means = means.sort_values()
    folds = pd.DataFrame(results["folds"])
    figure, axes = plt.subplots(figsize=(7, 3.6))
    for row, (name, mean) in enumerate(means.items()):
        scores = folds.loc[folds["model"] == name, "r2"]
        axes.scatter(
            scores,
            np.full(len(scores), row),
            s=22,
            color=BLUE,
            alpha=0.3,
            linewidth=0,
            label="One of 25 test folds" if row == 0 else None,
        )
        axes.scatter(
            mean,
            row,
            s=80,
            color=BLUE,
            edgecolor="white",
            linewidth=1.5,
            zorder=3,
            label="Mean" if row == 0 else None,
        )
        axes.text(mean, row + 0.24, two_decimals(mean), ha="center", size=9)
    axes.set_yticks(range(len(means)), [label(name) for name in means.index])
    axes.set(
        title="The random forest leads on the corrected folds",
        xlabel="R² on held-out songs",
        ylim=(-0.5, len(means) - 0.3),
    )
    axes.grid(axis="y", visible=False)
    figure.legend(loc="outside lower center", ncols=2, fontsize=9)
    return figure


def save_all(raw: pd.DataFrame, results: Path, output: Path) -> list[Path]:
    """Draw and save every figure.

    Args:
        raw: Table returned by `spotify_streams.data.load_raw`.
        results: Folder with the JSON files written by the experiments.
        output: Folder for the PNG files.

    Returns:
        Paths of the written files.

    Raises:
        FileNotFoundError: If an experiment has not been run yet.
    """
    loaded = {}
    for name in ("quality", "original", "corrected"):
        path = results / f"{name}.json"
        if not path.is_file():
            raise FileNotFoundError(f"{path} not found. Run `{name}` first.")
        loaded[name] = json.loads(path.read_text(encoding="utf-8"))

    data = clean(raw)
    original = loaded["original"]
    figures: dict[str, Callable[[], Figure]] = {
        "stream_distribution": lambda: stream_distribution(data),
        "correlations_with_streams": lambda: correlation_bars(loaded["quality"]),
        "playlists_vs_streams": lambda: playlists_scatter(data),
        "key_counts": lambda: key_counts(data),
        "popularity_heatmap": lambda: popularity_heatmap(data),
        "original_learning_curve": lambda: learning_curve(original),
        "original_test_predictions": lambda: test_predictions(original),
        "original_split_variation": lambda: split_variation(original),
        "corrected_model_comparison": lambda: model_comparison(loaded["corrected"]),
    }
    output.mkdir(parents=True, exist_ok=True)
    paths = []
    with plt.rc_context(STYLE):
        for name, draw in figures.items():
            figure = draw()
            path = output / f"{name}.png"
            figure.savefig(path, dpi=180, metadata={"Software": None})
            plt.close(figure)
            paths.append(path)
    return paths
