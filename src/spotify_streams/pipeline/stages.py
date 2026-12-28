"""Run each stage of the course. The notebooks and the command line share this."""

import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, KFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline

from spotify_streams.config import load_config
from spotify_streams.data import TARGET, TITLE, clean, load_raw
from spotify_streams.features import (
    AUDIO,
    CHARTS,
    ORIGINAL_DROPPED,
    PLAYLISTS,
    MinMaxScaler,
    build_original_features,
)
from spotify_streams.models import LinearRegression
from spotify_streams.pipeline import evaluation as ev
from spotify_streams.pipeline.cleaning import CleaningLog, clean_songs
from spotify_streams.pipeline.features import (
    CATEGORICAL,
    ENGINEERED,
    POPULARITY,
    RAW,
    add_features,
    feature_names,
)
from spotify_streams.pipeline.models import REFERENCE, baseline_models, search_space
from spotify_streams.pipeline.preprocessing import SELECTORS, make_pipeline
from spotify_streams.pipeline.splitting import (
    Folds,
    artist_overlap,
    lead_artist,
    make_folds,
    split_songs,
)

STAGES = ("cleaning", "eda", "features", "selection", "baselines", "tuning", "results")
FAMILIES = {
    "Playlists": [*PLAYLISTS, *ENGINEERED["log_playlists"], "apple_share"]
    + ["deezer_share"],
    "Charts": [*CHARTS, "charts_entered"],
    "Song age and release": ["released_year", "released_month", "released_day"]
    + ["log_age_days", *ENGINEERED["release_timing"]],
    "Audio, key and mode": [*AUDIO, "bpm", "valence_x_energy", *CATEGORICAL],
    "Artists": ["artist_count", "is_collaboration"],
}


@dataclass
class Course:
    """The data, split and settings shared by all stages."""

    root: Path
    config: dict[str, Any]
    raw: pd.DataFrame
    songs: pd.DataFrame
    log: CleaningLog
    train: pd.DataFrame
    test: pd.DataFrame

    @property
    def seed(self) -> int:
        """Seed used by every random step."""
        return self.config["seed"]

    @cached_property
    def target(self) -> np.ndarray:
        """log10 streams of the training songs."""
        return np.log10(self.train[TARGET].to_numpy())

    @cached_property
    def groups(self) -> pd.Series:
        """Lead artist of every training song."""
        return lead_artist(self.train)

    @cached_property
    def folds(self) -> Folds:
        """The folds shared by every comparison."""
        split = self.config["split"]
        return make_folds(self.groups, split["folds"], split["repeats"], self.seed)

    def load(self, stage: str) -> dict[str, Any]:
        """Read the saved results of an earlier stage.

        Args:
            stage: One of `STAGES`.

        Returns:
            The saved results.

        Raises:
            FileNotFoundError: If the stage has not been run.
        """
        path = self.root / "results" / "course" / f"{stage}.json"
        if not path.is_file():
            raise FileNotFoundError(f"{path} not found. Run the {stage} stage first.")
        return json.loads(path.read_text(encoding="utf-8"))

    def save(self, stage: str, results: dict[str, Any]) -> dict[str, Any]:
        """Save the results of a stage and return them."""
        path = self.root / "results" / "course" / f"{stage}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(results, indent=2, ensure_ascii=False)
        path.write_text(text + "\n", encoding="utf-8", newline="\n")
        return results


def prepare(root: str | Path = ".") -> Course:
    """Load, clean and split the data, always in the same way.

    Args:
        root: Project folder.

    Returns:
        Everything the stages need.
    """
    root = Path(root)
    config = load_config(root / "configs" / "course.toml")
    raw = load_raw(root / config["data"]["path"])
    songs, log = clean_songs(raw, config["data"]["minimum_streams"])
    songs = add_features(songs, config["data"]["reference_date"])
    train, test = split_songs(songs, config["split"]["test_ratio"], config["seed"])
    return Course(root, config, raw, songs, log, train, test)


def run_cleaning(course: Course) -> dict[str, Any]:
    """Describe the cleaning steps and the split."""
    shazam = course.songs["in_shazam_charts"]
    playlists = course.songs["in_spotify_playlists"]
    first_january = (course.songs["released_month"] == 1) & (
        course.songs["released_day"] == 1
    )
    results = {
        "steps": course.log.steps,
        "missing": {
            name: int(count)
            for name, count in course.songs[RAW].isna().sum().items()
            if count
        },
        "median_spotify_playlists_by_shazam": {
            "missing": float(playlists[shazam.isna()].median()),
            "zero": float(playlists[shazam == 0].median()),
            "above_zero": float(playlists[shazam > 0].median()),
        },
        "released_on_1_january": int(first_january.sum()),
        "songs": len(course.songs),
        "train_songs": len(course.train),
        "test_songs": len(course.test),
        "train_artists": int(course.groups.nunique()),
        "test_artists": int(lead_artist(course.test).nunique()),
        "test_songs_sharing_an_artist": artist_overlap(course.train, course.test),
        "folds": len(course.folds),
        "validation_songs_per_fold": sorted({len(held) for _, held in course.folds}),
    }
    return course.save("cleaning", results)


def run_eda(course: Course) -> dict[str, Any]:
    """Describe the target and its links with the raw features, in training only."""
    train, target = course.train, course.target
    streams = train[TARGET]
    links = {}
    for name in [*PLAYLISTS, *CHARTS, *AUDIO, "bpm", "artist_count", "released_year"]:
        known = train[name].notna().to_numpy()
        rank = spearmanr(train[name][known], target[known])
        links[name] = {
            "spearman": float(rank.statistic),
            "p": float(rank.pvalue),
            "pearson_log": float(pearsonr(train[name][known], target[known]).statistic),
        }
    age_groups = pd.cut(
        train["released_year"],
        [0, 1999, 2009, 2019, 2021, 2022, 2023],
        labels=["to 1999", "2000s", "2010s", "2020-21", "2022", "2023"],
    )
    by_age = streams.groupby(age_groups, observed=True)
    results = {
        "songs": len(train),
        "streams": {
            "median": float(streams.median()),
            "mean": float(streams.mean()),
            "max": float(streams.max()),
            "skew": float(streams.skew()),
            "skew_log": float(pd.Series(target).skew()),
            "share_of_top_tenth": float(
                streams.nlargest(len(streams) // 10).sum() / streams.sum()
            ),
        },
        "links": links,
        "median_by_release": {k: float(v) for k, v in by_age.median().items()},
        "songs_by_release": {k: int(v) for k, v in by_age.size().items()},
        "playlist_correlation": train[PLAYLISTS].corr("spearman").to_numpy().tolist(),
    }
    return course.save("eda", results)


def _probes(course: Course) -> dict[str, Any]:
    """Return one linear and one tree model for judging features."""
    return {
        "ridge": Ridge(),
        "random_forest": RandomForestRegressor(300, random_state=course.seed),
    }


def _compare_columns(
    course: Course, options: dict[str, list[str]]
) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    """Score both probe models on several sets of columns."""
    estimators = {
        f"{option}|{probe}": make_pipeline(model, columns)
        for option, columns in options.items()
        for probe, model in _probes(course).items()
    }
    folds = ev.cross_validate(estimators, course.train, course.target, course.folds)
    means = folds.groupby("name")[["rmse_log", "r2_log"]].mean()
    table = {
        option: {
            f"{probe}_{metric}": float(means.loc[f"{option}|{probe}", metric])
            for probe in _probes(course)
            for metric in means
        }
        for option in options
    }
    for row in table.values():
        row["mean_rmse_log"] = (
            row["ridge_rmse_log"] + row["random_forest_rmse_log"]
        ) / 2
    return folds, table


def run_features(course: Course) -> dict[str, Any]:
    """Test whether each engineered group adds information to the raw columns."""
    options = {"raw": RAW}
    options |= {group: feature_names([group]) for group in ENGINEERED}
    folds, table = _compare_columns(course, options)
    for group in ENGINEERED:
        row = table[group]
        row["gain"] = table["raw"]["mean_rmse_log"] - row["mean_rmse_log"]
        for probe in _probes(course):
            row[f"{probe}_folds_won"] = ev.paired_difference(
                folds, f"{group}|{probe}", f"raw|{probe}"
            )["folds_won"]
    minimum = course.config["features"]["minimum_gain"]
    kept = [group for group in ENGINEERED if table[group]["gain"] >= minimum]

    columns = feature_names(kept)
    popular = [name for name in columns if name in POPULARITY]
    others = [name for name in columns if name not in POPULARITY]
    _, scenarios = _compare_columns(
        course,
        {
            "Kept features": columns,
            "Playlists and charts only": popular,
            "Without playlists and charts": others,
            "Audio, key and mode only": [*AUDIO, "bpm", *CATEGORICAL],
        },
    )
    results = {
        "groups": table,
        "kept_groups": kept,
        "columns": columns,
        "scenarios": scenarios,
    }
    return course.save("features", results)


def run_selection(course: Course) -> dict[str, Any]:
    """Test scaling and feature selection inside the pipeline."""
    columns = course.load("features")["columns"]
    models = baseline_models(course.seed)
    scaling = {
        f"{name}|{'scaled' if scale else 'unscaled'}": make_pipeline(
            models[name], columns, scale=scale
        )
        for name in ("ridge", "nearest_neighbours", "support_vector", "random_forest")
        for scale in (False, True)
    }
    scaling_scores = ev.summarise(
        ev.cross_validate(scaling, course.train, course.target, course.folds)
    )

    estimators = {
        f"{selector}|{probe}": make_pipeline(
            model, columns, selector=selector, seed=course.seed
        )
        for selector in SELECTORS
        for probe, model in _probes(course).items()
    }
    folds = ev.cross_validate(estimators, course.train, course.target, course.folds)
    means = folds.groupby("name")["rmse_log"].mean()
    options = {}
    for selector in SELECTORS:
        counts = Parallel(n_jobs=-1, max_nbytes=None)(
            delayed(_selected)(course, columns, selector, train)
            for train, _ in course.folds
        )
        scores = {p: float(means[f"{selector}|{p}"]) for p in _probes(course)}
        chosen = pd.Series([name for names in counts for name in names])
        options[selector] = {
            **scores,
            "mean_rmse_log": sum(scores.values()) / len(scores),
            "features_min": min(map(len, counts)),
            "features_max": max(map(len, counts)),
            "folds_kept": {k: int(v) for k, v in chosen.value_counts().items()},
        }
    best = min(options, key=lambda name: options[name]["mean_rmse_log"])
    gain = options["all_features"]["mean_rmse_log"] - options[best]["mean_rmse_log"]
    if gain < course.config["selection"]["minimum_gain"]:
        best = "all_features"
    results = {
        "scaling_rmse_log": scaling_scores["rmse_log"].to_dict(),
        "selectors": options,
        "chosen": best,
    }
    return course.save("selection", results)


def _selected(
    course: Course, columns: list[str], selector: str, rows: np.ndarray
) -> list[str]:
    """Return the model inputs a selector keeps in one training fold."""
    pipeline = make_pipeline(Ridge(), columns, selector=selector, seed=course.seed)
    pipeline.fit(course.train.iloc[rows], course.target[rows])
    return list(pipeline[:-1].get_feature_names_out())


def make_models(course: Course) -> dict[str, Pipeline]:
    """Put every baseline model into the pipeline chosen so far."""
    columns = course.load("features")["columns"]
    selector = course.load("selection")["chosen"]
    return {
        name: make_pipeline(model, columns, selector=selector, seed=course.seed)
        for name, model in baseline_models(course.seed).items()
    }


def _study_cross_validation(course: Course, models: dict[str, Pipeline]) -> dict:
    """Show why folds are grouped and why one split is not enough."""
    count, repeats = course.config["split"]["folds"], 20
    names = ("ridge", "nearest_neighbours", "random_forest")
    chosen = {name: models[name] for name in names}
    placeholder = np.zeros(len(course.train))
    results = {}
    for kind in ("grouped", "ungrouped"):
        splitter = GroupKFold if kind == "grouped" else KFold
        folds = [
            split
            for repeat in range(repeats)
            for split in splitter(
                count, shuffle=True, random_state=1000 + repeat
            ).split(placeholder, groups=course.groups if kind == "grouped" else None)
        ]
        scores = ev.cross_validate(chosen, course.train, course.target, folds)
        scores["repeat"] = scores["fold"] // count
        rounds = scores.groupby(["name", "repeat"])["rmse_log"].mean()
        results[kind] = {
            name: {
                "mean": float(rows["rmse_log"].mean()),
                "single_fold_sd": float(rows["rmse_log"].std()),
                "five_fold_mean_sd": float(rounds[name].std()),
                "single_folds": rows["rmse_log"].round(5).tolist(),
                "five_fold_means": rounds[name].round(5).tolist(),
            }
            for name, rows in scores.groupby("name")
        }
    return results


def run_baselines(course: Course) -> dict[str, Any]:
    """Compare the reference and six models on the same folds."""
    models = make_models(course)
    folds = ev.cross_validate(models, course.train, course.target, course.folds)
    summary = ev.summarise(folds)
    ranking = summary.drop(REFERENCE)[ev.PRIMARY].sort_values()
    top = ranking.index[: course.config["tuning"]["models"]].tolist()
    results = {
        "summary": summary.to_dict("index"),
        "ranking": ranking.index.tolist(),
        "top": top,
        "against_best": {
            name: ev.paired_difference(folds, name, ranking.index[0])
            for name in ranking.index[1:]
        },
        "folds": folds[["name", "fold", "rmse_log"]].to_dict("records"),
        "cross_validation_study": _study_cross_validation(course, models),
    }
    return course.save("baselines", results)


def _plain(settings: dict[str, Any]) -> dict[str, Any]:
    """Convert NumPy numbers so that the settings can be saved."""
    return {
        name.removeprefix("model__"): (
            value.item() if isinstance(value, np.generic) else value
        )
        for name, value in settings.items()
    }


def _search(course: Course, name: str, model: Pipeline, folds, jobs: int = -1):
    """Create the random search for one model."""
    return RandomizedSearchCV(
        model,
        search_space(name),
        n_iter=course.config["tuning"]["candidates"],
        scoring="neg_root_mean_squared_error",
        cv=folds,
        random_state=course.seed,
        n_jobs=jobs,
    )


def _nested(course: Course, name: str, model: Pipeline) -> list[float]:
    """Repeat the whole search inside each outer fold and score the winner."""
    count = course.config["split"]["folds"]
    scores = []
    for train, held_out in course.folds[:count]:
        inner = make_folds(course.groups.iloc[train], count, 1, course.seed)
        search = _search(course, name, model, inner)
        with parallel_config(max_nbytes=None):
            search.fit(course.train.iloc[train], course.target[train])
        predicted = search.predict(course.train.iloc[held_out])
        scores.append(ev.score(course.target[held_out], predicted)["rmse_log"])
    return scores


def run_tuning(course: Course) -> dict[str, Any]:
    """Tune the best three models with the same folds as before."""
    baselines = course.load("baselines")
    models = make_models(course)
    count = course.config["split"]["folds"]
    tuned, estimators = {}, {}
    for name in baselines["top"]:
        search = _search(course, name, models[name], course.folds)
        # The data is small, so workers receive copies instead of shared files.
        with parallel_config(max_nbytes=None):
            search.fit(course.train, course.target)
        errors = -search.cv_results_["mean_test_score"]
        tuned[name] = {
            "settings": _plain(search.best_params_),
            "candidates": [
                {**_plain(settings), "rmse_log": float(error)}
                for settings, error in zip(
                    search.cv_results_["params"], errors, strict=True
                )
            ],
        }
        estimators[f"{name}|tuned"] = search.best_estimator_
        estimators[f"{name}|default"] = models[name]
    folds = ev.cross_validate(estimators, course.train, course.target, course.folds)
    summary = ev.summarise(folds)
    for name, result in tuned.items():
        result["scores"] = summary.loc[f"{name}|tuned"].to_dict()
        result["default_scores"] = summary.loc[f"{name}|default"].to_dict()
        result["against_default"] = ev.paired_difference(
            folds, f"{name}|tuned", f"{name}|default"
        )
    final = min(tuned, key=lambda name: tuned[name]["scores"][ev.PRIMARY])
    for name in tuned:
        if name != final:
            tuned[name]["against_final"] = ev.paired_difference(
                folds, f"{name}|tuned", f"{final}|tuned"
            )
    nested = _nested(course, final, models[final])
    same = folds[(folds["name"] == f"{final}|tuned") & (folds["fold"] < count)]
    results = {
        "tuned": tuned,
        "final": final,
        "nested": {
            "outer_scores": nested,
            "mean": float(np.mean(nested)),
            "not_nested_same_folds": float(same["rmse_log"].mean()),
        },
    }
    return course.save("tuning", results)


def _original_predictions(course: Course) -> np.ndarray:
    """Retrain the original scratch model on the course's training songs."""
    config = load_config(course.root / "configs" / "original.toml")
    rows = course.train.index.append(course.test.index)
    processed = build_original_features(clean(course.raw.loc[rows]))
    values = processed.drop(columns=[TARGET, *ORIGINAL_DROPPED]).to_numpy(dtype=float)
    streams = processed[TARGET].to_numpy()
    count = len(course.train)
    features = MinMaxScaler().fit(values[:count]).transform(values)
    scaler = MinMaxScaler().fit(streams[:count])
    model = LinearRegression(
        np.random.RandomState(config["seed"]), **config["linear_regression"]
    ).fit(features[:count], scaler.transform(streams[:count]))
    predicted = scaler.inverse_transform(model.predict(features[count:]))
    return predicted


def final_models(course: Course) -> dict[str, Pipeline]:
    """Return the unfitted baselines and tuned models."""
    tuning = course.load("tuning")
    models = make_models(course)
    for name, result in tuning["tuned"].items():
        settings = {f"model__{key}": v for key, v in result["settings"].items()}
        models[f"{name}_tuned"] = make_models(course)[name].set_params(**settings)
    return models


def _importance(course: Course, model: Pipeline, target: np.ndarray) -> dict:
    """Shuffle families of related test columns and measure the damage."""
    columns = course.load("features")["columns"]
    rng = np.random.default_rng(course.seed)
    base = ev.score(target, model.predict(course.test))["rmse_log"]
    results = {}
    for family, members in FAMILIES.items():
        names = [name for name in columns if name in members]
        if not names:
            continue
        increases = []
        for _ in range(course.config["results"]["permutation_repeats"]):
            shuffled = course.test.copy()
            order = rng.permutation(len(shuffled))
            for name in names:
                shuffled[name] = course.test[name].to_numpy()[order]
            error = ev.score(target, model.predict(shuffled))["rmse_log"]
            increases.append(error - base)
        results[family] = {
            "increase": float(np.mean(increases)),
            "sd": float(np.std(increases, ddof=1)),
        }
    return results


def _error_groups(course: Course, target: np.ndarray, predicted: np.ndarray) -> dict:
    """Summarise the errors for groups of test songs."""
    table = pd.DataFrame({"error": predicted - target}, index=course.test.index)
    quarters = pd.qcut(target, 4, labels=["Lowest", "Second", "Third", "Highest"])
    years = pd.cut(
        course.test["released_year"],
        [0, 2019, 2021, 2022, 2023],
        labels=["to 2019", "2020-21", "2022", "2023"],
    )
    results = {}
    for kind, labels in (("streams_quarter", quarters), ("release", years)):
        groups = table.groupby(np.asarray(labels), sort=False)["error"]
        results[kind] = {
            str(name): {
                "songs": len(values),
                "mean_error": float(values.mean()),
                "rmse_log": float(np.sqrt((values**2).mean())),
            }
            for name, values in groups
        }
    return results


def _largest_errors(course: Course, target: np.ndarray, predicted: np.ndarray) -> list:
    """Return the five test songs with the largest errors."""
    order = np.argsort(-np.abs(predicted - target))[:5]
    return [
        {
            "song": str(course.test[TITLE].iloc[row]),
            "actual_millions": round(float(10 ** target[row] / 1e6), 1),
            "predicted_millions": round(float(10 ** predicted[row] / 1e6), 1),
        }
        for row in order
    ]


def run_results(course: Course) -> dict[str, Any]:
    """Open the test set once and compare every model."""
    final = course.load("tuning")["final"]
    target = np.log10(course.test[TARGET].to_numpy())
    predictions, fitted = {}, {}
    for name, model in final_models(course).items():
        fitted[name] = model.fit(course.train, course.target)
        predictions[name] = fitted[name].predict(course.test)
    original = _original_predictions(course)
    lowest = 10 ** course.target.min()
    # The original model can predict negative streams, which have no logarithm.
    predictions["original"] = np.log10(np.maximum(original, lowest))

    settings = course.config["results"]
    resampled = ev.bootstrap(
        target,
        predictions,
        lead_artist(course.test),
        settings["bootstrap_samples"],
        course.seed,
    )
    best = f"{final}_tuned"
    scores = {name: ev.score(target, values) for name, values in predictions.items()}
    for name, values in resampled.items():
        scores[name]["interval"] = {k: ev.interval(v) for k, v in values.items()}
    errors = predictions[best] - target
    results = {
        "final": best,
        "songs": len(target),
        "scores": scores,
        "difference_from_original": {
            metric: {
                "difference": scores[best][metric] - scores["original"][metric],
                "interval": ev.interval(
                    resampled[best][metric] - resampled["original"][metric]
                ),
            }
            for metric in ("rmse_log", "r2_log", "mae_streams", "r2_streams")
        },
        "original_raised_predictions": int((original < lowest).sum()),
        "within_factor_two": float(np.mean(np.abs(errors) <= np.log10(2))),
        "importance": _importance(course, fitted[best], target),
        "error_groups": _error_groups(course, target, predictions[best]),
        "largest_errors": _largest_errors(course, target, predictions[best]),
        "actual_log": np.round(target, 2).tolist(),
        "predicted_log": np.round(predictions[best], 2).tolist(),
    }
    return course.save("results", results)


def run_all(course: Course, stages: tuple[str, ...] = STAGES) -> None:
    """Run the chosen stages in order."""
    for stage in stages:
        globals()[f"run_{stage}"](course)
        print(f"Finished {stage}")
