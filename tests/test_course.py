import numpy as np
import pandas as pd
import pytest

from spotify_streams import data
from spotify_streams.config import load_config
from spotify_streams.pipeline import evaluation, stages
from spotify_streams.pipeline.cleaning import clean_songs
from spotify_streams.pipeline.features import (
    ENGINEERED,
    RAW,
    add_features,
    feature_names,
)
from spotify_streams.pipeline.models import REFERENCE, baseline_models, search_space
from spotify_streams.pipeline.preprocessing import (
    SELECTORS,
    make_pipeline,
    make_preprocessor,
    selected_names,
)
from spotify_streams.pipeline.splitting import lead_artist, make_folds, split_songs


@pytest.fixture
def songs(raw_songs):
    cleaned, _ = clean_songs(raw_songs, 100_000)
    return add_features(cleaned, "2024-01-01")


def test_cleaning_logs_every_change(raw_songs):
    raw_songs.loc[10, "streams"] = "2762"
    cleaned, log = clean_songs(raw_songs, 100_000)
    table = log.table()
    assert table["changed"].tolist() == [0, 1, 1, 1, 1]
    assert table["rows_after"].iloc[-1] == len(cleaned) == len(raw_songs) - 3
    # Missing values stay missing, so that they are filled inside the folds.
    assert cleaned["in_shazam_charts"].isna().sum() == 1
    assert cleaned["key"].isna().sum() == 1


def test_repeated_song_keeps_the_entry_on_more_playlists(raw_songs):
    raw_songs.loc[4, "in_spotify_playlists"] = 10
    raw_songs.loc[5, "in_spotify_playlists"] = 99
    cleaned, _ = clean_songs(raw_songs, 100_000)
    assert 5 in cleaned.index
    assert 4 not in cleaned.index


def test_features_depend_only_on_their_own_row(songs):
    alone = add_features(songs.iloc[[3]], "2024-01-01")
    pd.testing.assert_frame_equal(alone, songs.iloc[[3]])
    assert songs["log_age_days"].ge(0).all()
    names = feature_names(list(ENGINEERED))
    assert len(names) == len(set(names))
    assert "streams" not in names


def test_no_lead_artist_is_on_both_sides(songs):
    train, test = split_songs(songs, 0.2, seed=1)
    assert set(lead_artist(train)).isdisjoint(lead_artist(test))
    assert len(test) >= 0.2 * len(songs)
    assert sorted([*train.index, *test.index]) == sorted(songs.index)
    groups = lead_artist(train)
    folds = make_folds(groups, 3, 2, seed=1)
    assert len(folds) == 6
    for fitted, held_out in folds:
        assert set(groups.iloc[fitted]).isdisjoint(groups.iloc[held_out])


def test_preprocessing_learns_from_training_rows_only():
    train = pd.DataFrame({"bpm": [1.0, 3.0, np.nan], "key": ["A", np.nan, "B"]})
    test = pd.DataFrame({"bpm": [np.nan, 1000.0], "key": ["C", np.nan]})
    steps = make_preprocessor(["bpm", "key"], scale=False).fit(train)
    result = steps.transform(test)
    assert result["bpm"].tolist() == [2.0, 1000.0]
    assert result["missingindicator_bpm"].tolist() == [1.0, 0.0]
    encoded = result[["key_A", "key_B", "key_missing"]].to_numpy()
    assert encoded.tolist() == [[0, 0, 0], [0, 0, 1]]


@pytest.mark.parametrize("selector", SELECTORS)
def test_every_selector_and_model_runs(songs, selector):
    target = np.log10(songs["streams"])
    models = baseline_models(0)
    pipeline = make_pipeline(models["ridge"], RAW, selector=selector)
    # Random targets may leave nothing to select, so use a real signal.
    signal = np.log10(songs["in_spotify_playlists"] + 1.0)
    pipeline.fit(songs, signal)
    assert "in_spotify_playlists" in selected_names(pipeline, songs)
    assert len(pipeline.predict(songs)) == len(target)


def test_there_are_six_models_with_search_spaces():
    names = [name for name in baseline_models(0) if name != REFERENCE]
    assert len(names) == 6
    for name in names:
        settings = baseline_models(0)[name].get_params()
        assert all(
            key.removeprefix("model__") in settings for key in search_space(name)
        )


def test_scores_have_the_documented_meaning():
    actual = np.array([6.0, 7.0, 8.0])
    perfect = evaluation.score(actual, actual)
    assert perfect["rmse_log"] == 0
    assert perfect["r2_streams"] == 1
    doubled = evaluation.score(actual, actual + np.log10(2))
    assert doubled["rmse_log"] == pytest.approx(np.log10(2))
    assert doubled["median_error_percent"] == pytest.approx(100)


def test_bootstrap_is_repeatable_and_keeps_models_paired():
    actual = np.linspace(6, 9, 30)
    groups = pd.Series([f"Artist {i // 3}" for i in range(30)])
    predictions = {"same": actual + 0.1, "copy": actual + 0.1}
    first = evaluation.bootstrap(actual, predictions, groups, 20, seed=1)
    second = evaluation.bootstrap(actual, predictions, groups, 20, seed=1)
    assert np.array_equal(first["same"]["mae_streams"], second["same"]["mae_streams"])
    assert np.array_equal(first["same"]["r2_log"], first["copy"]["r2_log"])


def test_saved_course_results_match_the_code(root):
    config = load_config(root / "configs" / "course.toml")
    if not (root / config["data"]["path"]).is_file():
        pytest.skip("Dataset not downloaded")
    course = stages.prepare(root)
    assert data.TARGET not in course.load("features")["columns"]
    saved = course.load("cleaning")
    assert saved["steps"] == course.log.steps
    assert saved["test_songs"] == len(course.test)
    models = stages.make_models(course)
    ridge = {"ridge": models["ridge"]}
    scores = evaluation.cross_validate(
        ridge, course.train, course.target, course.folds, jobs=1
    )
    expected = course.load("baselines")["summary"]["ridge"]["rmse_log"]
    assert scores["rmse_log"].mean() == pytest.approx(expected, abs=1e-6)
