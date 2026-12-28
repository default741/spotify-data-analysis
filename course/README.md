# Course: a data science project from start to finish

This course follows one real project through eight stages. You will predict how many Spotify streams a popular song has, and learn why each step is done.

**You need** basic Python: variables, functions, loops and imports. You don't need any data science experience.

## Lessons

| Stage | Lesson | Notebook | Main question |
|---|---|---|---|
| 1 | [Data gathering](lessons/01-data-gathering.md) | – | Where does the data come from, and can we trust it? |
| 2 | [Cleaning and processing](lessons/02-cleaning.md) | [Notebook](notebooks/02-cleaning.ipynb) | What is broken, and how do we repair it? |
| 3 | [Exploratory data analysis](lessons/03-eda.md) | [Notebook](notebooks/03-eda.ipynb) | What patterns are in the data? |
| 4 | [Feature engineering](lessons/04-feature-engineering.md) | [Notebook](notebooks/04-features.ipynb) | Which new columns add information? |
| 5 | [Preprocessing and feature selection](lessons/05-preprocessing.md) | [Notebook](notebooks/05-preprocessing.ipynb) | How do we prepare data without cheating? |
| 6 | [Baselines and cross-validation](lessons/06-baselines.md) | [Notebook](notebooks/06-baselines.ipynb) | Which models work, and how sure are we? |
| 7 | [Hyperparameter tuning](lessons/07-tuning.md) | [Notebook](notebooks/07-tuning.ipynb) | Can better settings improve them? |
| 8 | [Metrics and results](lessons/08-results.md) | [Notebook](notebooks/08-results.ipynb) | How good is the final model really? |

The [learning guide](../docs/learning-guide.md) explains every technical term. The [change log](changes.md) lists what changed from the original 2024 project and why.

## Where cross-validation appears

Cross-validation is the thread that runs through the course:

- **Stage 2** plans the folds.
- **Stages 4 and 5** use them to judge features and preprocessing.
- **Stage 6** explains the method in full and shows why one split is not enough.
- **Stage 7** uses it for tuning, and then nested cross-validation to check the tuning.

## Run it yourself

Install [Git](https://git-scm.com/) and [uv](https://docs.astral.sh/uv/getting-started/installation/), then run:

```bash
git clone https://github.com/default741/spotify-data-analysis.git
cd spotify-data-analysis
uv sync
uv run spotify-streams download
uv run --with jupyterlab jupyter lab course/notebooks
```

Run the notebooks in order from 02 to 08, because later ones read results saved by earlier ones. Notebook 07 takes a few minutes.

Before you use the data, read the [licensing notes](lessons/01-data-gathering.md#4-check-whether-you-may-use-it).
