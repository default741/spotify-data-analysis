# What explains a song's stream count?

This project predicts how many Spotify streams a popular song has, using its playlist and chart presence, release details and audio features. The models are written from scratch in NumPy.

It began as an assignment for CSCI 6364 Machine Learning, a graduate course at George Washington University, in March 2024. In 2026 the original results were reproduced, checked and extended with a corrected experiment.

![R² of each model on 25 held-out folds. The random forest leads with 0.81.](figures/corrected_model_comparison.png)

## Key results

| Experiment | Model | R² |
|---|---|---|
| Original, single test set of 190 songs | Always predict the mean | -0.01 |
| | Spotify playlist count only | 0.51 |
| | **Linear regression from scratch** | **0.73** |
| Corrected, mean of 25 test folds | Always predict the mean | 0.00 |
| | Spotify playlist count only | 0.61 |
| | Linear regression from scratch | 0.75 |
| | **Random forest from scratch** | **0.81** |

R² is the share of the differences between songs that a model explains; 1 is perfect. The two experiments use different test songs, so compare models within an experiment, not across them.

- **Playlists matter most.** Spotify playlist count alone has a correlation of 0.79 with streams. No audio feature goes beyond 0.11 in either direction.
- **The split matters.** The original validation score of 0.84 was unusually lucky. Over 200 random splits, the average was 0.76.
- **This is not a hit predictor.** Playlist counts and streams appear to be snapshots from the same period, so the model describes popularity that already exists.

## Data

The [Most Streamed Spotify Songs 2023](https://www.kaggle.com/datasets/nelgiriyewithana/top-spotify-songs-2023) dataset has 953 songs and 24 columns. One row has no valid stream count, which leaves 952 songs. The file is not included here because its licence is unclear.

## Approach

1. Clean the data and build features from playlists, charts, release details, key and audio.
2. Reproduce the original model: linear regression trained by gradient descent with an L2 penalty.
3. Compare it with simple baselines and measure how much its score depends on the random split.
4. Fix the flaws that were found, then compare linear regression, a neural network and a random forest on the same folds.

## Setup

You need [Git](https://git-scm.com/) and [uv](https://docs.astral.sh/uv/getting-started/installation/). uv installs the right Python version and packages.

```bash
git clone https://github.com/default741/spotify-data-analysis.git
cd spotify-data-analysis
uv sync
uv run spotify-streams download
```

## Usage

```bash
uv run spotify-streams all    # recompute every result and figure
uv run pytest                 # run the tests
```

Single steps are also available: `quality`, `original`, `corrected` and `figures`. Settings are in `configs/`. To open the notebooks, run `uv run --with jupyterlab jupyter lab`.

## Project structure

```
configs/                 settings for both experiments
data/                    download instructions; the CSV goes here
docs/                    reports and learning guide
figures/                 charts created by the code
notebooks/               exploration and results
results/                 saved scores as JSON
scripts/build_pdf.py     builds whitepaper.pdf from whitepaper.md
src/spotify_streams/     data, features, models, experiments and charts
tests/                   automated tests
```

## Documents

- [Whitepaper](whitepaper.md) ([PDF](whitepaper.pdf)): the full study
- [Reports](docs/reports/README.md): one short report per topic
- [Learning guide](docs/learning-guide.md): the terms used here, from basic to advanced
- [Dataset instructions](data/README.md)

## Limitations

- The dataset covers only songs that were already popular, so the results say nothing about ordinary songs.
- The dataset does not explain how it was collected, and it contains errors.
- Predictions are rough. The original model's average error is about 185 million streams, while the median song has 291 million.
- Spotify restricts machine learning on its content. Read [licensing](docs/reports/01-data-and-licensing.md#licensing-and-terms) before reusing this work.

## Credits

- **Author:** Abde Manaaf Ghadiali, who completed the course project individually
- **Dataset:** Nidula Elgiriyewithana, on Kaggle
- **Libraries:** NumPy, pandas, SciPy, scikit-learn, Matplotlib and joblib. scikit-learn is used for baselines and to test the from-scratch models.
- **2026 revision:** restructured, tested and documented with the help of Claude Code.

## Licence

The code and documents are available under the [MIT License](LICENSE). It does not cover the dataset, which has its own [unclear terms](docs/reports/01-data-and-licensing.md#licensing-and-terms).

This is an independent project. It is not affiliated with or endorsed by Spotify, Kaggle or George Washington University.
