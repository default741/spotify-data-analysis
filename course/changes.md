# Change log

This page lists what the course does differently from the original 2024 assignment, and why. The original is still in the project and can be run with `uv run spotify-streams original`.

| Change | Reason |
|---|---|
| Predict log10 of streams instead of raw streams | A few huge hits no longer dominate training, and predictions can't be negative |
| Split by lead artist instead of at random | Tests the model on artists it has not learned from |
| Use repeated, grouped 5-fold cross-validation for every decision | One validation split gave an unusually lucky score |
| Leave blank Shazam values missing, then fill them inside the folds | Songs with blanks are on far more playlists than songs with a 0, so a blank does not seem to mean "not in the chart" |
| Treat a missing key as its own category | The missing key is probably C, so guessing another key adds errors |
| Remove one song with 2,762 streams and four repeated songs | The first is implausible, and copies count twice |
| Add song age, playlist mix and number of charts | They lowered the cross-validated error |
| Judge features by cross-validated error instead of p-values | The p-value rule removes the Shazam feature, although it helps in combination |
| Use scikit-learn models instead of models written from scratch | The assignment required scratch models. scikit-learn is faster, well tested and has pipelines that prevent leakage |
| Compare six models and tune three | The original compared one working model |
| No neural network | The dataset is small, and the repaired network did worse than linear regression |

## Decisions made during the course build

- **Test set size.** The first version of the split drew 20% of *artists*, which gave only 137 test songs. It was changed to draw artists until at least 20% of *songs* are reached, which gives 206. This happened before any test score was calculated.
- **Model choice.** The final model was chosen and saved in the Git history before the test set was opened.
- **Test set exposure.** Earlier versions of this project studied all songs, so the test set is not completely unseen.
