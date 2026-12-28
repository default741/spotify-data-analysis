import io
import zipfile

import numpy as np
import pandas as pd
import pytest

from spotify_streams import data, features
from spotify_streams.splitting import grouped_k_fold, holdout_split, k_fold


def test_clean_repairs_known_problems(raw_songs):
    cleaned = data.clean(raw_songs)
    assert len(cleaned) == len(raw_songs) - 1
    assert cleaned.loc[0, "in_deezer_playlists"] == 1281
    assert cleaned.loc[1, "in_shazam_charts"] == 0
    assert cleaned["key"].isna().sum() == 1
    assert raw_songs.loc[0, "streams"] == "BPM110KeyA"


def test_load_raw_explains_missing_and_changed_files(tmp_path):
    with pytest.raises(FileNotFoundError, match="download"):
        data.load_raw(tmp_path / "none.csv")
    changed = tmp_path / "changed.csv"
    changed.write_text("streams\n1\n")
    with pytest.raises(ValueError, match="version"):
        data.load_raw(changed)
    assert len(data.load_raw(changed, verify=False)) == 1


def test_download_rejects_unexpected_content(tmp_path, monkeypatch):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(data.DATASET_FILE, "changed")
    buffer.seek(0)
    monkeypatch.setattr(data.urllib.request, "urlopen", lambda *a, **k: buffer)
    with pytest.raises(RuntimeError, match="differs"):
        data.download(tmp_path / "songs.csv")
    assert not (tmp_path / "songs.csv").exists()


def test_scaler_uses_training_range_and_survives_constant_columns():
    train = np.array([[0.0, 5.0], [10.0, 5.0]])
    scaler = features.MinMaxScaler().fit(train)
    scaled = scaler.transform(np.array([[20.0, 5.0]]))
    assert scaled.tolist() == [[2.0, 0.0]]
    assert scaler.inverse_transform(scaled).tolist() == [[20.0, 5.0]]
    with pytest.raises(ValueError, match="not fitted"):
        features.MinMaxScaler().transform(train)


def test_original_key_fill_uses_the_artists_other_songs():
    table = pd.DataFrame(
        {
            "artist(s)_name": ["Ann", "Ann", "Ann", "Bob"],
            "key": ["D", "D", None, None],
        }
    )
    assert features.impute_key_by_artist(table).tolist() == ["D", "D", "D", "NA"]


def test_corrected_features_have_no_missing_or_redundant_columns(raw_songs):
    cleaned = data.clean(raw_songs)
    table = features.build_corrected_features(cleaned)
    assert "streams" not in table
    assert "all_playlists" not in table
    assert not table.isna().any().any()
    missing = cleaned["key"].isna()
    assert (table.loc[missing, ["key_A", "key_B", "key_D"]] == 0).all().all()


def test_selection_keeps_signal_and_drops_noise():
    rng = np.random.RandomState(1)
    signal = rng.normal(size=300)
    noise = rng.normal(size=300)
    target = signal + 0.1 * rng.normal(size=300)
    # Remove any chance correlation so that the outcome is certain.
    noise -= signal * (noise @ signal) / (signal @ signal)
    table = pd.DataFrame({"signal": signal, "noise": noise, "key_A": 0, "flat": 1})
    assert features.select_significant(table, target, 0.05) == ["signal", "key_A"]


def test_splits_cover_every_row_once():
    rng = np.random.RandomState(0)
    kept, held = holdout_split(11, 0.2, rng)
    assert len(held) == 2
    assert sorted([*kept, *held]) == list(range(11))
    tested = np.concatenate([test for _, test in k_fold(11, 3, rng)])
    assert sorted(tested) == list(range(11))


def test_grouped_folds_never_split_a_group():
    groups = np.array([0, 0, 1, 2, 2, 3, 4, 5])
    folds = list(grouped_k_fold(groups, 3, np.random.RandomState(0)))
    assert sorted(np.concatenate([test for _, test in folds])) == list(range(8))
    for train, test in folds:
        assert not set(groups[train]) & set(groups[test])
