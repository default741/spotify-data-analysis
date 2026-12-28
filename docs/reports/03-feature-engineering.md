# 3. Feature engineering

Both experiments start from the cleaned table in the [data report](01-data-and-licensing.md). They differ in how they turn it into model inputs.

## Shared steps

- **Release flag:** `new_releases_2010` is 1 for songs released after 2010.
- **Playlist total:** the sum of the Spotify, Apple Music and Deezer counts.
- **Log features:** the logarithm of the playlist counts, playlist total, speechiness and danceability. It reduces the gap between ordinary and very large values.
- **Indicator columns:** key and mode become columns of 0s and 1s.
- **Scaling:** every feature and the target are rescaled so that the training data runs from 0 to 1.

## Differences

| Step | Original | Corrected | Reason |
|---|---|---|---|
| Missing key | Filled with the artist's most common key, or "NA" | Its own category | The missing key is probably C, so guessing another key adds errors |
| Redundant columns | Kept | Removed | See below |
| Feature selection | Chosen once from all songs | Chosen again inside each training fold | Test songs must not influence the model |
| Features used | 33 | 27 to 30, depending on the fold | Result of the selection |

### Filling the missing keys

The original code filled 80 of the 95 gaps with another key, most often C# (28 songs). The other 15 became "NA". If the missing key is C, all 80 are wrong.

The code also matched artist names as text patterns, so characters such as `$` or `.` had special meanings and short names could match longer ones. The reproduction keeps this behaviour so that the results stay the same.

### Redundant columns

Three of the 33 original features can be calculated exactly from others: the playlist total, one key column and one mode column. The L2 penalty keeps the model stable despite this, but the weights become harder to interpret.

### Selecting features

The original report removed features whose correlation with streams was not significant, after looking at all songs. This is mild data leakage, because the test songs helped to choose the features.

The corrected experiment applies the same rule, p < 0.05, to the training songs of each fold. Key and mode are always kept, as before. The choices are stable: most features were selected in all 25 folds, danceability in 23, valence in 2 and liveness in 1. Tempo and Shazam were never selected.

Leaving out Shazam turned out to be a mistake of the rule itself. The [evaluation report](05-evaluation.md#why-the-corrected-linear-model-scores-lower) explains why.

## Course pipeline

The course judges features by their effect on the cross-validated error instead of p-values. Each group was added to the raw columns and tested with ridge regression and a random forest.

| Group | Change in error, ridge | Change in error, forest | Kept |
|---|---|---|---|
| Song age | -0.080 | -0.010 | Yes |
| Log of playlist counts | -0.076 | 0.000 | Yes |
| Playlist mix | -0.030 | +0.001 | Yes |
| Number of charts entered | -0.002 | -0.001 | Yes |
| Release timing | +0.001 | 0.000 | No |
| Collaboration | +0.001 | 0.000 | No |
| Mood (valence × energy) | +0.001 | 0.000 | No |

The table shows the change in RMSE on log10 streams; negative is better. The [feature engineering](../../course/lessons/04-feature-engineering.md) and [preprocessing](../../course/lessons/05-preprocessing.md) lessons explain the method.
