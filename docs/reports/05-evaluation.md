# 5. Evaluation

## Metrics

- **R²** is the share of the variation in streams that the model explains. 1 is perfect and 0 is no better than the mean.
- **RMSE** and **MAE** are typical error sizes. RMSE gives large errors more weight.

The assignment reported errors on a 0 to 1 scale. They are also given in streams here, because that is easier to understand.

## Course pipeline

These are the current results. The final model was chosen by cross-validation and tested once on 206 songs by held-out lead artists.

| Model | RMSE (log10) | R² (log) | MAE (millions) | R² (streams) |
|---|---|---|---|---|
| Median predictor | 0.528 | 0.00 | 431 | -0.14 |
| Original model, retrained | 0.501 | 0.10 | 198 | 0.81 |
| Ridge regression, tuned | 0.250 | 0.78 | 180 | 0.74 |
| Random forest, tuned | 0.225 | 0.82 | 162 | 0.82 |
| **Gradient boosting, tuned (final)** | 0.232 | 0.81 | 151 | 0.85 |

The [results lesson](../../course/lessons/08-results.md) covers uncertainty, errors and feature importance. The rest of this report documents the earlier experiments.

### Cross-validation settings

| Question | Answer |
|---|---|
| Folds | 5, repeated 3 times with new folds |
| Grouping | Lead artist |
| Used for | Features, preprocessing, model choice and tuning |
| Extra check | Nested cross-validation for the final model: 0.194, compared with 0.192 without nesting |
| Effect of grouping | Without it, the random forest's error looks like 0.189 instead of 0.197 |

## Original experiment

The 952 songs were split into 610 for training, 152 for validation and 190 for testing. After validation, the final model was trained on training and validation songs together.

| Data | R² | MSE | RMSE |
|---|---|---|---|
| Training (610 songs) | 0.7815 | 0.00533 | 0.0730 |
| Validation (152) | 0.8417 | 0.00567 | 0.0753 |
| Final training (762) | 0.8006 | 0.00533 | 0.0730 |
| Cross-validation (762) | 0.7788 | – | – |
| **Test (190)** | **0.7313** | **0.00521** | **0.0722** |

All of these match the notebook from 2024 to every digit it printed. On the test set, the RMSE equals 257 million streams and the MAE 185 million.

![Predicted against actual streams for the 190 test songs.](../../figures/original_test_predictions.png)

The model predicts negative streams for 9 songs, which is impossible, and it tends to underestimate the largest hits.

### Comparison with baselines

| Model | R² on the same test set | Mean R² over 200 random splits |
|---|---|---|
| Mean | -0.01 | -0.01 |
| Spotify playlists only | 0.51 | 0.61 |
| Linear regression from scratch | 0.73 | 0.77 |
| scikit-learn ridge | 0.73 | 0.77 |

The model beat the playlist baseline on all 200 splits and performs like the library version.

### How much luck was involved?

![Range of scores over 200 random splits compared with the submitted scores.](../../figures/original_split_variation.png)

Across the 200 splits, the test score has a standard deviation of 0.04. The submitted test score of 0.73 is a little below average. The validation score of 0.84 is above the middle 90% of results, so it should not be used as the headline.

### Corrections to the original report

- It listed the training score of the final model (0.80) beside the validation score of the earlier model (0.84). The matching training score is 0.78.
- It reported very little overfitting because the errors were similar. That is reasonable, but it did not mention that R² fell from 0.84 to 0.73. Much of that drop is due to the lucky validation split.
- The notebook labels the final test scores "Validation Data".

![Training and validation R² for growing training sets.](../../figures/original_learning_curve.png)

The learning curve levels off after about 370 songs. More songs of the same kind would probably not help this model much.

## Corrected experiment

The corrected experiment uses 951 songs and five-fold cross-validation, repeated five times. Every model is tested on the same 25 folds, copies of a song stay together, and all preparation uses training songs only. Negative predictions are set to 0, except for the original model.

| Model | Mean R² | SD | RMSE (millions) | MAE (millions) |
|---|---|---|---|---|
| Mean | 0.00 | 0.01 | 565 | 416 |
| Spotify playlists only | 0.61 | 0.07 | 350 | 228 |
| Neural network | 0.70 | 0.06 | 306 | 210 |
| Linear regression, corrected | 0.75 | 0.04 | 278 | 191 |
| Linear regression, original | 0.77 | 0.04 | 271 | 185 |
| **Random forest** | **0.81** | **0.04** | **241** | **156** |

![R² of each model on every fold.](../../figures/corrected_model_comparison.png)

The random forest beat the corrected linear model on 23 of 25 folds. The folds share training songs, so these are not 25 independent tests.

The neural network chose the highest learning rate and the longest training allowed in 23 of 25 folds. It would probably improve with a wider search.

### Why the corrected linear model scores lower

The original linear model beat the corrected one on 24 of 25 folds. To find out why, each correction was undone separately:

| Variant of the corrected model | Mean R² |
|---|---|
| Corrected | 0.753 |
| Shazam feature kept | **0.773** |
| Playlist total kept | 0.752 |
| Missing keys imputed | 0.753 |
| Intercept penalised | 0.753 |
| Negative predictions allowed | 0.748 |

Only Shazam makes a clear difference. On its own it has almost no correlation with streams, so the p-value rule removes it. Together with the other chart features it does help. Testing features one at a time can miss this.

Shazam was not added back to the main corrected model, because that choice would be based on the test folds.

The comparison gives no sign that the original leakage inflated the results.
