import json

import pytest

from spotify_streams import cli, data, quality
from spotify_streams.config import load_config
from spotify_streams.experiments import corrected, original


def test_config_errors_are_clear(tmp_path):
    with pytest.raises(FileNotFoundError, match="not found"):
        load_config(tmp_path / "none.toml")
    broken = tmp_path / "broken.toml"
    broken.write_text("seed = ")
    with pytest.raises(ValueError, match="Invalid TOML"):
        load_config(broken)


def test_command_line_reports_a_missing_dataset(root, tmp_path, capsys):
    configs = tmp_path / "configs"
    configs.mkdir()
    for name in ("original", "corrected"):
        text = (root / "configs" / f"{name}.toml").read_text()
        (configs / f"{name}.toml").write_text(text)
    assert cli.main(["quality", "--root", str(tmp_path)]) == 1
    assert "download" in capsys.readouterr().err


def test_corrected_experiment_is_reproducible(root, raw_songs):
    config = load_config(root / "configs" / "corrected.toml")
    config["evaluation"] = {"folds": 2, "repeats": 1}
    config["neural_network"] |= {"epochs": [5], "learning_rates": [0.01]}
    config["random_forest"]["n_estimators"] = 3
    first = corrected.run(raw_songs, config, jobs=1)
    assert first == corrected.run(raw_songs, config, jobs=1)
    assert first["evaluations"] == 2


@pytest.fixture(scope="module")
def real_songs():
    from conftest import ROOT

    path = ROOT / "data" / "spotify-2023.csv"
    if not path.is_file():
        pytest.skip("Dataset not downloaded")
    return data.load_raw(path)


def test_original_scores_are_reproduced(root, real_songs):
    """Compare with the numbers printed in the 2024 notebook."""
    config = load_config(root / "configs" / "original.toml")
    config["stability"]["num_splits"] = 2
    results = original.run(real_songs, config, jobs=1)
    assert round(results["train"]["r2"], 5) == 0.78150
    assert round(results["train_cross_validation_r2"], 5) == 0.74460
    assert round(results["validation"]["r2"], 5) == 0.84172
    assert round(results["validation"]["rmse"], 5) == 0.07530
    assert round(results["final_train"]["r2"], 5) == 0.80060
    assert round(results["final_cross_validation_r2"], 5) == 0.77876
    assert round(results["test"]["r2"], 5) == 0.73127
    assert round(results["test"]["mse"], 5) == 0.00521
    assert round(results["test"]["rmse"], 5) == 0.07218


def test_saved_quality_summary_is_current(root, real_songs):
    saved = json.loads((root / "results" / "quality.json").read_text("utf-8"))
    current = json.loads(json.dumps(quality.summarise(real_songs)))
    assert current["original_key_fill"] == saved["original_key_fill"]
    assert current["streams"] == pytest.approx(saved["streams"])
