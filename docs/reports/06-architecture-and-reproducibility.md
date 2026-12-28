# 6. Architecture and reproducibility

## From notebook to package

The assignment was one long notebook. Its reusable parts are now a small Python package, and the notebooks only present results.

```
download → load and check → clean → build features → run experiment → save JSON → draw figures
```

| Module in `src/spotify_streams/` | Task |
|---|---|
| `data.py` | Download, checksum, loading and cleaning |
| `quality.py` | Dataset summary quoted in the documents |
| `features.py` | Features for both experiments, scaling and selection |
| `splitting.py` | Hold-out, k-fold and grouped splits |
| `models/` | Linear regression, neural network, trees and forest |
| `metrics.py` | R², MSE, RMSE and MAE |
| `experiments/` | One file each for the original and corrected experiment |
| `visualization.py` | All figures |
| `cli.py` | The `spotify-streams` command |
| `pipeline/` | The course pipeline: cleaning, splitting, features, preprocessing, models, evaluation, stages and charts |

The original and corrected experiments are separate files on purpose. Improving one cannot change the results of the other.

### Course pipeline

Each lesson has a matching function in `pipeline/stages.py`, such as `run_baselines`. The notebooks and the command `uv run spotify-streams course` call the same functions, so they give the same results. Each stage saves its results in `results/course/`, and later stages, charts and slides read them.

## How results are repeated

- **Data:** the code refuses a file whose checksum differs from the version studied here.
- **Packages:** `uv.lock` fixes the version of every package.
- **Randomness:** each experiment starts from a seed in its configuration file. No global random state is used.
- **Order:** the original experiment shares one random generator across its steps, in the order of the notebook. This is what makes the scores match exactly.
- **Results:** scores are saved in `results/`, and figures are drawn from them.

Very small differences in the last decimals are possible on other processors or package versions.

## Tests

The tests cover cleaning, features, splits, metrics, models and the command line. The most important ones compare:

- the original scores with the numbers printed in 2024
- the models and metrics with scikit-learn
- the neural network's gradients with numerical estimates

Most tests use invented songs. The two that need the real dataset are skipped if it has not been downloaded.

Code style is checked with Black and Ruff:

```bash
uv run black --check src tests scripts
uv run ruff check .
```
