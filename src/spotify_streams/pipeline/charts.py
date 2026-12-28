"""Draw the course charts from the saved stage results."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from spotify_streams.data import TARGET
from spotify_streams.pipeline.models import REFERENCE
from spotify_streams.pipeline.stages import Course
from spotify_streams.visualization import (
    AXIS,
    BLUE,
    MILLION,
    MUTED,
    ORANGE,
    STYLE,
    two_decimals,
)
from spotify_streams.visualization import label as base_label

DASHED = (0, (6, 4))
LIGHT = "#cce3fd"
LABELS = {
    REFERENCE: "Median predictor",
    "ridge": "Ridge regression",
    "nearest_neighbours": "k-nearest neighbours",
    "support_vector": "Support vector regression",
    "decision_tree": "Decision tree",
    "random_forest": "Random forest",
    "gradient_boosting": "Gradient boosting",
    "ridge_tuned": "Ridge regression, tuned",
    "random_forest_tuned": "Random forest, tuned",
    "gradient_boosting_tuned": "Gradient boosting, tuned",
    "original": "Original model (2024)",
    "log_playlists": "Log of playlist counts",
    "song_age": "Song age",
    "playlist_mix": "Playlist mix",
    "chart_presence": "Number of charts entered",
    "collaboration": "Collaboration flag",
    "release_timing": "Release timing",
    "mood": "Valence × energy",
    "all_features": "All features",
    "significant_only": "Significant only (p < 0.05)",
    "lasso": "Lasso",
    "forest_importance": "Forest importance",
}


def label(name: str) -> str:
    """Return a readable label for a model, feature or option."""
    return LABELS.get(name) or base_label(name)


def _dots(axes, rows: list[tuple[str, float, float]], names: tuple[str, str]) -> None:
    """Draw two dots per row, joined by a line."""
    for row, (_, first, second) in enumerate(rows):
        axes.plot([first, second], [row, row], color=AXIS, linewidth=2, zorder=1)
        for value, color, name in (
            (first, ORANGE, names[0]),
            (second, BLUE, names[1]),
        ):
            axes.scatter(
                value,
                row,
                s=70,
                color=color,
                edgecolor="white",
                linewidth=1.5,
                zorder=3,
                label=name if row == 0 else None,
            )
    axes.set_yticks(range(len(rows)), [name for name, _, _ in rows])
    axes.set_ylim(-0.6, len(rows) - 0.4)
    axes.grid(axis="y", visible=False)


def shazam_blanks(course: Course) -> Figure:
    """Show that blank Shazam values do not behave like zeros."""
    values = course.load("cleaning")["median_spotify_playlists_by_shazam"]
    names = ["Blank", "0", "Above 0"]
    figure, axes = plt.subplots(figsize=(7, 2.6))
    bars = axes.barh(
        names[::-1], list(values.values())[::-1], height=0.5, color=[BLUE, BLUE, ORANGE]
    )
    axes.bar_label(
        bars, labels=[f"{v:,.0f}" for v in list(values.values())[::-1]], padding=4
    )
    axes.set(
        title="Songs with a blank Shazam value are on far more playlists",
        xlabel="Median number of Spotify playlists",
        ylabel="Shazam value",
        xlim=(0, 12000),
    )
    axes.grid(axis="y", visible=False)
    return figure


def validation_plan(course: Course) -> Figure:
    """Draw the test set and the first five cross-validation folds."""
    count = course.config["split"]["folds"]
    folds = course.folds[:count]
    order = np.concatenate([held for _, held in folds])
    total = len(course.train) + len(course.test)
    figure, axes = plt.subplots(figsize=(7, 3.1))
    start_of_test = len(course.train)
    for row, (_, held) in enumerate(folds):
        chosen = np.isin(order, held)
        first, last = np.flatnonzero(chosen)[[0, -1]]
        axes.barh(row, start_of_test - 3, height=0.62, color=LIGHT)
        axes.barh(row, last - first - 2, left=first, height=0.62, color=BLUE)
        axes.barh(row, len(course.test), left=start_of_test, height=0.62, color=ORANGE)
    axes.set_yticks(range(count), [f"Round {row + 1}" for row in range(count)])
    axes.invert_yaxis()
    axes.set(
        title="Each song is used for validation once per repeat",
        xlabel=f"The {total} songs, ordered by validation fold",
        xlim=(0, total),
    )
    axes.grid(visible=False)
    axes.spines["left"].set_visible(False)
    axes.tick_params(axis="y", length=0)
    handles = [
        Patch(color=LIGHT, label="Learn"),
        Patch(color=BLUE, label="Validate"),
        Patch(color=ORANGE, label="Test set, opened once at the end"),
    ]
    figure.legend(handles=handles, loc="outside lower center", ncols=3, fontsize=9)
    return figure


def target_scales(course: Course) -> Figure:
    """Compare raw and log streams."""
    figure, (left, right) = plt.subplots(1, 2, figsize=(7.6, 3.3))
    left.hist(course.train[TARGET] / MILLION, bins=30, color=BLUE, rwidth=0.9)
    left.set(title="Streams", xlabel="Millions", ylabel="Training songs")
    right.hist(course.target, bins=30, color=BLUE, rwidth=0.9)
    right.set(title="log10 of streams", xlabel="7 = 10 million, 9 = 1 billion")
    for axes in (left, right):
        axes.grid(axis="x", visible=False)
    return figure


def rank_links(course: Course) -> Figure:
    """Draw rank correlations of raw features with streams."""
    links = course.load("eda")["links"]
    values = pd.Series({name: v["spearman"] for name, v in links.items()})
    values = values.sort_values()
    figure, axes = plt.subplots(figsize=(7, 5))
    axes.barh([label(name) for name in values.index], values, height=0.6, color=BLUE)
    for row, value in enumerate(values):
        offset, side = (0.012, "left") if value >= 0 else (-0.012, "right")
        text = two_decimals(value)
        axes.text(value + offset, row, text, va="center", ha=side, size=8.5)
    axes.axvline(0, color=AXIS, linewidth=1)
    axes.set(
        title="Playlists and release year have the strongest links",
        xlabel="Spearman correlation with streams (training songs)",
        xlim=(-0.85, 1),
    )
    axes.grid(axis="y", visible=False)
    return figure


def playlists_and_age(course: Course) -> Figure:
    """Draw streams against playlists, separating new and older songs."""
    figure, axes = plt.subplots(figsize=(7, 4.4))
    recent = course.train["released_year"] >= 2022
    for rows, color, name in (
        (~recent, ORANGE, "Released before 2022"),
        (recent, BLUE, "Released in 2022 or 2023"),
    ):
        axes.scatter(
            course.train.loc[rows, "in_spotify_playlists"],
            course.train.loc[rows, TARGET] / MILLION,
            s=28,
            color=color,
            alpha=0.65,
            edgecolor="white",
            linewidth=0.5,
            label=name,
        )
    axes.set(
        title="Streams rise with playlists; older songs tend to have more of both",
        xlabel="Spotify playlists (log scale)",
        ylabel="Streams in millions (log scale)",
        xscale="log",
        yscale="log",
    )
    axes.legend(loc="lower right")
    return figure


def streams_by_release(course: Course) -> Figure:
    """Draw the median streams for each release period."""
    eda = course.load("eda")
    names = [f"{k}\n({n} songs)" for k, n in eda["songs_by_release"].items()]
    values = [value / MILLION for value in eda["median_by_release"].values()]
    figure, axes = plt.subplots(figsize=(7, 3.6))
    bars = axes.bar(names, values, width=0.55, color=BLUE)
    axes.bar_label(bars, fmt="{:,.0f}", padding=2)
    axes.set(
        title="Recent songs have had less time to collect streams",
        ylabel="Median streams (millions)",
        ylim=(0, max(values) * 1.12),
    )
    axes.grid(axis="x", visible=False)
    return figure


def feature_gains(course: Course) -> Figure:
    """Draw how much each engineered group lowers the error."""
    groups = course.load("features")["groups"]
    raw = groups["raw"]
    names = sorted(
        (name for name in groups if name != "raw"), key=lambda n: groups[n]["gain"]
    )
    figure, panels = plt.subplots(1, 2, figsize=(7.6, 3.6), sharey=True)
    for axes, probe in zip(panels, ("ridge", "random_forest"), strict=True):
        key = f"{probe}_rmse_log"
        gains = [raw[key] - groups[name][key] for name in names]
        axes.barh([label(name) for name in names], gains, height=0.55, color=BLUE)
        axes.axvline(0, color=AXIS, linewidth=1)
        axes.set(title=label(probe), xlabel="Reduction in error (log10)")
        axes.grid(axis="y", visible=False)
        axes.set_xlim(-0.006, 0.09)
    return figure


def feature_scenarios(course: Course) -> Figure:
    """Draw how well each kind of information works alone."""
    scenarios = course.load("features")["scenarios"]
    values = {k: v["random_forest_r2_log"] for k, v in reversed(scenarios.items())}
    figure, axes = plt.subplots(figsize=(7, 2.8))
    axes.barh(list(values), list(values.values()), height=0.5, color=BLUE)
    for row, value in enumerate(values.values()):
        side, offset = ("left", 0.01) if value >= 0 else ("right", -0.01)
        axes.text(value + offset, row, two_decimals(value), va="center", ha=side)
    axes.axvline(0, color=AXIS, linewidth=1)
    axes.set(
        title="Sound alone explains nothing here",
        xlabel="Mean cross-validated R² (random forest, log10 streams)",
        xlim=(-0.2, 1),
    )
    axes.grid(axis="y", visible=False)
    return figure


def scaling_effect(course: Course) -> Figure:
    """Draw the error of four models with and without scaling."""
    scores = course.load("selection")["scaling_rmse_log"]
    names = ["random_forest", "nearest_neighbours", "support_vector", "ridge"]
    rows = [
        (label(name), scores[f"{name}|unscaled"], scores[f"{name}|scaled"])
        for name in names
    ]
    figure, axes = plt.subplots(figsize=(7, 2.8))
    _dots(axes, rows, ("Unscaled", "Scaled"))
    axes.set(
        title="Scaling helps some models and not others",
        xlabel="Cross-validated error (RMSE, log10)",
    )
    figure.legend(loc="outside lower center", ncols=2, fontsize=9)
    return figure


def selector_effect(course: Course) -> Figure:
    """Draw the error of both probe models for each selector."""
    options = course.load("selection")["selectors"]
    rows = [
        (
            (
                f"{label(name)}\n{row['features_min']} to {row['features_max']} inputs"
                if row["features_min"] != row["features_max"]
                else f"{label(name)}\n{row['features_min']} inputs"
            ),
            row["ridge"],
            row["random_forest"],
        )
        for name, row in reversed(options.items())
    ]
    figure, axes = plt.subplots(figsize=(7, 3.4))
    _dots(axes, rows, ("Ridge regression", "Random forest"))
    axes.set(
        title="No selector clearly beats keeping all features",
        xlabel="Cross-validated error (RMSE, log10)",
        xlim=(0.18, 0.24),
    )
    figure.legend(loc="outside lower center", ncols=2, fontsize=9)
    return figure


def baseline_scores(course: Course) -> Figure:
    """Draw every fold score of every baseline."""
    baselines = course.load("baselines")
    folds = pd.DataFrame(baselines["folds"])
    names = [REFERENCE, *reversed(baselines["ranking"])]
    figure, axes = plt.subplots(figsize=(7, 4))
    for row, name in enumerate(names):
        values = folds.loc[folds["name"] == name, "rmse_log"]
        mean = values.mean()
        first = row == 0
        axes.scatter(
            values,
            np.full(len(values), row),
            s=24,
            color=BLUE,
            alpha=0.35,
            linewidth=0,
            label="One of 15 folds" if first else None,
        )
        axes.scatter(
            mean,
            row,
            s=80,
            color=BLUE,
            edgecolor="white",
            linewidth=1.5,
            zorder=3,
            label="Mean" if first else None,
        )
        axes.text(mean, row + 0.24, f"{mean:.3f}", ha="center", size=9)
    axes.set_yticks(range(len(names)), [label(name) for name in names])
    axes.set(
        title="The two tree ensembles have the lowest errors",
        xlabel="Validation error (RMSE, log10; lower is better)",
        ylim=(-0.5, len(names) - 0.3),
    )
    axes.grid(axis="y", visible=False)
    figure.legend(loc="outside lower center", ncols=2, fontsize=9)
    return figure


def single_split_risk(course: Course) -> Figure:
    """Compare single validation splits with five-fold means."""
    study = course.load("baselines")["cross_validation_study"]["grouped"]
    result = study["random_forest"]
    bins = np.arange(0.12, 0.29, 0.005)
    figure, panels = plt.subplots(2, 1, figsize=(7, 4), sharex=True)
    for axes, key, name in (
        (panels[0], "single_folds", "One validation split"),
        (panels[1], "five_fold_means", "Mean of five folds"),
    ):
        axes.hist(result[key], bins=bins, color=BLUE, rwidth=0.9)
        axes.set(title=f"{name} ({len(result[key])} results)", ylabel="Count")
        axes.grid(axis="x", visible=False)
    panels[1].set_xlabel("Random forest error (RMSE, log10)")
    return figure


def grouped_folds_effect(course: Course) -> Figure:
    """Compare grouped with ungrouped cross-validation."""
    study = course.load("baselines")["cross_validation_study"]
    rows = [
        (label(name), study["ungrouped"][name]["mean"], study["grouped"][name]["mean"])
        for name in ("nearest_neighbours", "ridge", "random_forest")
    ]
    figure, axes = plt.subplots(figsize=(7, 2.5))
    _dots(axes, rows, ("Artists on both sides", "Artists kept together"))
    axes.set(
        title="Ungrouped folds make every model look a little better",
        xlabel="Mean error over 100 folds (RMSE, log10)",
    )
    figure.legend(loc="outside lower center", ncols=2, fontsize=9)
    return figure


def tuning_search(course: Course) -> Figure:
    """Draw every candidate tried for each tuned model."""
    tuning = course.load("tuning")
    figure, panels = plt.subplots(1, 3, figsize=(7.8, 3.4), sharey=True)
    for axes, (name, result) in zip(panels, tuning["tuned"].items(), strict=True):
        errors = sorted(row["rmse_log"] for row in result["candidates"])
        axes.scatter(range(1, len(errors) + 1), errors, s=18, color=BLUE, linewidth=0)
        default = result["default_scores"]["rmse_log"]
        axes.axhline(default, color=MUTED, linestyle=DASHED, linewidth=1.5)
        axes.text(0, default + 0.0006, f"Default {default:.3f}", va="bottom")
        axes.set_title(label(name), fontsize=11)
        axes.set_ylim(0.185, 0.24)
    panels[0].set_ylabel("Cross-validated error (RMSE, log10)")
    panels[1].set_xlabel("Settings tried, from best to worst")
    return figure


def test_scores(course: Course) -> Figure:
    """Draw the test error in streams with its uncertainty."""
    results = course.load("results")
    names = [
        REFERENCE,
        "original",
        "ridge_tuned",
        "random_forest_tuned",
        "gradient_boosting_tuned",
    ]
    figure, axes = plt.subplots(figsize=(7, 3.4))
    for row, name in enumerate(names):
        scores = results["scores"][name]
        low, high = np.array(scores["interval"]["mae_streams"]) / MILLION
        mean = scores["mae_streams"] / MILLION
        color = ORANGE if name == "original" else BLUE
        axes.plot([low, high], [row, row], color=color, linewidth=2)
        axes.scatter(
            mean, row, s=80, color=color, edgecolor="white", linewidth=1.5, zorder=3
        )
        axes.text(mean, row + 0.22, f"{mean:.0f}", ha="center", size=9)
    axes.set_yticks(range(len(names)), [label(name) for name in names])
    axes.set(
        title="The final model has the lowest average error",
        xlabel="Mean absolute error in millions of streams, with 95% interval",
        xlim=(0, 600),
        ylim=(-0.5, len(names) - 0.3),
    )
    axes.grid(axis="y", visible=False)
    return figure


def test_predictions(course: Course) -> Figure:
    """Draw predicted against actual streams for the final model."""
    results = course.load("results")
    actual = 10 ** np.array(results["actual_log"]) / MILLION
    predicted = 10 ** np.array(results["predicted_log"]) / MILLION
    figure, axes = plt.subplots(figsize=(6.4, 5.2))
    line = np.array([1, 5000])
    axes.fill_between(line, line / 2, line * 2, color=BLUE, alpha=0.1, linewidth=0)
    axes.plot(line, line, color=MUTED, linestyle=DASHED, linewidth=1.5)
    axes.scatter(
        actual, predicted, s=34, color=BLUE, alpha=0.7, edgecolor="white", lw=0.6
    )
    share = results["within_factor_two"]
    axes.text(1.3, 3000, f"{share:.0%} of songs fall in the shaded area:", size=9.5)
    axes.text(1.3, 2150, "between half and double the true value", size=9.5)
    axes.set(
        title="Final model on the test songs",
        xlabel="Actual streams in millions (log scale)",
        ylabel="Predicted streams in millions (log scale)",
        xscale="log",
        yscale="log",
        xlim=(1, 5000),
        ylim=(10, 5000),
    )
    return figure


def family_importance(course: Course) -> Figure:
    """Draw how much shuffling each feature family hurts the final model."""
    importance = course.load("results")["importance"]
    rows = sorted(importance.items(), key=lambda item: item[1]["increase"])
    values = [row["increase"] for _, row in rows]
    figure, axes = plt.subplots(figsize=(7, 2.9))
    axes.barh([name for name, _ in rows], values, height=0.5, color=BLUE)
    for row, value in enumerate(values):
        axes.text(max(value, 0) + 0.005, row, two_decimals(value), va="center")
    axes.axvline(0, color=AXIS, linewidth=1)
    axes.set(
        title="The final model relies mostly on playlists",
        xlabel="Increase in test error when shuffled (RMSE, log10)",
        xlim=(-0.01, 0.35),
    )
    axes.grid(axis="y", visible=False)
    return figure


def error_by_streams(course: Course) -> Figure:
    """Draw the average direction of the error for each quarter of songs."""
    groups = course.load("results")["error_groups"]["streams_quarter"]
    names = ["Lowest", "Second", "Third", "Highest"]
    values = [groups[name]["mean_error"] for name in names]
    figure, axes = plt.subplots(figsize=(7, 3.2))
    axes.bar(names, values, width=0.5, color=BLUE)
    for column, value in enumerate(values):
        side, offset = ("bottom", 0.006) if value >= 0 else ("top", -0.006)
        axes.text(column, value + offset, f"{value:+.2f}", ha="center", va=side)
    axes.axhline(0, color=AXIS, linewidth=1)
    axes.set(
        title="The least-streamed songs are predicted too high",
        xlabel="Quarter of test songs, by actual streams",
        ylabel="Mean error (log10)",
        ylim=(-0.1, 0.34),
    )
    axes.grid(axis="x", visible=False)
    return figure


CHARTS: dict[str, Callable[[Course], Figure]] = {
    "02-shazam-blanks": shazam_blanks,
    "02-validation-plan": validation_plan,
    "03-target-scales": target_scales,
    "03-rank-links": rank_links,
    "03-playlists-and-age": playlists_and_age,
    "03-streams-by-release": streams_by_release,
    "04-feature-gains": feature_gains,
    "04-feature-scenarios": feature_scenarios,
    "05-scaling-effect": scaling_effect,
    "05-selector-effect": selector_effect,
    "06-baseline-scores": baseline_scores,
    "06-single-split-risk": single_split_risk,
    "06-grouped-folds-effect": grouped_folds_effect,
    "07-tuning-search": tuning_search,
    "08-test-scores": test_scores,
    "08-test-predictions": test_predictions,
    "08-family-importance": family_importance,
    "08-error-by-streams": error_by_streams,
}


def save_all(course: Course, output: Path) -> list[Path]:
    """Draw and save every course chart.

    Args:
        course: Prepared course data; every stage must have been run.
        output: Folder for the PNG files.

    Returns:
        Paths of the written files.
    """
    output.mkdir(parents=True, exist_ok=True)
    paths = []
    with plt.rc_context(STYLE):
        for name, draw in CHARTS.items():
            figure = draw(course)
            path = output / f"{name}.png"
            figure.savefig(path, dpi=180, metadata={"Software": None})
            plt.close(figure)
            paths.append(path)
    return paths


def show(name: str, course: Course) -> Any:
    """Draw one chart for a notebook."""
    with plt.rc_context(STYLE):
        return CHARTS[name](course)
