# What explains a song's stream count?

This project predicts how many Spotify streams a popular song has, using its playlist and chart presence, release details and audio features. It is also a free course: each stage of the work has a lesson and a notebook.

It began as an assignment for CSCI 6364 Machine Learning, a graduate course at George Washington University, in March 2024. It was later reproduced, corrected and rebuilt as a complete pipeline.

![Average error of five models on 206 test songs. The final model has the lowest error, 151 million streams.](figures/course/08-test-scores.png)

## Start here

| You want to | Go to |
|---|---|
| Learn data science step by step | [Course](course/README.md) |
| Read the full study | [Whitepaper](whitepaper.md) ([PDF](whitepaper.pdf)) |
| See the story in 13 slides | [Slides](slides/spotify-streams.pptx) |
| Look up a term | [Learning guide](docs/learning-guide.md) |
| Study one topic in detail | [Reports](docs/reports/README.md) |

## Key results

Tested once on 206 songs by lead artists that were kept out of training:

| Model | Average error (millions) | R² (log scale) | R² (streams) |
|---|---|---|---|
| Median predictor | 431 | 0.00 | -0.14 |
| Original model from 2024, retrained | 198 | 0.10 | 0.81 |
| Ridge regression, tuned | 180 | 0.78 | 0.74 |
| Random forest, tuned | 162 | **0.82** | 0.82 |
| **Gradient boosting, tuned (final)** | **151** | 0.81 | **0.85** |

R² is the share of the differences between songs that a model explains; 1 is perfect. The final model was chosen by cross-validation, before the test set was opened.

- **Playlists matter most.** Shuffling them hurts the final model more than three times as much as shuffling any other group of features.
- **Sound explains almost nothing.** Audio features alone do no better than a constant guess.
- **The average error is 24% lower than the original's.** The 95% interval of the difference is 22 to 72 million streams.
- **This is not a hit predictor.** Playlist counts and streams appear to come from the same period, so the model describes popularity that already exists.

## Data

The [Most Streamed Spotify Songs 2023](https://www.kaggle.com/datasets/nelgiriyewithana/top-spotify-songs-2023) dataset has 953 songs and 24 columns; 947 songs remain after cleaning. The file is not included here because its licence is unclear.

## Approach

1. Clean the data and lock away a test set, keeping songs by one lead artist together.
2. Explore the training songs and turn the findings into features.
3. Fill, encode and scale the data inside pipelines, so that nothing leaks from held-out songs.
4. Compare six models on the same 15 cross-validation folds.
5. Tune the best three and check the tuning with nested cross-validation.
6. Open the test set once, measure uncertainty and study the errors.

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
uv run spotify-streams course   # run the whole course pipeline (a few minutes)
uv run spotify-streams all      # recompute the 2024 results and their corrected version
uv run pytest                   # run the tests
```

To work through the notebooks, run `uv run --with jupyterlab jupyter lab course/notebooks` and open them in order. Settings are in `configs/`.

To rebuild the shared files:

```bash
uv run python scripts/run_notebooks.py   # execute every notebook
uv run python scripts/build_pdf.py       # whitepaper.pdf (needs Edge or Chrome)
uv run python scripts/build_site.py      # web pages in site/
cd slides && npm install && npm run build   # slides (needs Node.js)
```

## Project structure

```
course/                  lessons, notebooks and change log
configs/                 settings for every experiment
data/                    download instructions; the CSV goes here
docs/                    reports and learning guide
figures/                 charts created by the code
notebooks/               the original and corrected experiments
results/                 saved scores as JSON
scripts/                 build the notebooks, PDF and website
site/                    web-ready pages, open site/index.html
slides/                  slide deck and its source
src/spotify_streams/     data, features, models, experiments and charts
tests/                   automated tests
```

## Limitations

- The dataset covers only songs that were already popular, and its collection method is unknown.
- The least-streamed songs are predicted too high, by a factor of about 1.9 on average.
- Earlier versions of this project studied all songs, so the test set is not completely unseen.
- Spotify restricts machine learning on its content. Read the [licensing notes](docs/reports/01-data-and-licensing.md#licensing-and-terms) before reusing this work.

## Credits

- **Author:** Abde Manaaf Ghadiali, who completed the course project individually
- **Dataset:** Nidula Elgiriyewithana, on Kaggle
- **Libraries:** scikit-learn, NumPy, pandas, SciPy, Matplotlib and joblib
- **2026 revision:** restructured, extended, tested and documented with the help of Claude Code

## Licence

The code and documents are available under the [MIT License](LICENSE). It does not cover the dataset, which has its own [unclear terms](docs/reports/01-data-and-licensing.md#licensing-and-terms).

This is an independent project. It is not affiliated with or endorsed by Spotify, Kaggle or George Washington University.
