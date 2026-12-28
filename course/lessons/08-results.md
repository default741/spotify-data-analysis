# 8. Metrics and results

**Notebook:** [08-results.ipynb](../notebooks/08-results.ipynb)

## Learning objectives

After this lesson you can:

- choose and explain metrics for regression
- report uncertainty with a test score
- analyse errors and feature importance
- draw conclusions that the data supports

## Key concepts

| Metric | Meaning | Good to know |
|---|---|---|
| RMSE (log10) | Typical error on the log scale | Our primary metric. 0.30 means a factor of about 2 |
| R² | Share of variation explained | 1 is perfect, 0 matches a constant guess at the mean |
| MAE | Average error in streams | Easy to explain, dominated by big hits |
| Median error in percent | Typical relative error of one song | Not affected by a few extreme errors |

- **Confidence interval:** a range that shows how uncertain a result is.
- **Bootstrap:** drawing new samples from your data, with repeats, to see how much a result varies.
- **Permutation importance:** the increase in error when a feature is shuffled.

## Steps

### 1. Open the test set once

All 206 test songs are by lead artists that the models have not seen as lead artists. The original model from 2024 was retrained on the same 741 songs, so the comparison is fair.

| Model | RMSE (log10) | R² (log) | MAE (millions) | R² (streams) | Median error |
|---|---|---|---|---|---|
| Median predictor | 0.528 | 0.00 | 431 | -0.14 | 73% |
| Original model (2024) | 0.501 | 0.10 | 198 | 0.81 | 35% |
| Ridge regression, tuned | 0.250 | 0.78 | 180 | 0.74 | 32% |
| Random forest, tuned | **0.225** | **0.82** | 162 | 0.82 | 28% |
| **Gradient boosting, tuned (final)** | 0.232 | 0.81 | **151** | **0.85** | **26%** |

Two honest remarks:

- **The random forest is slightly better on our primary metric.** We still keep gradient boosting. Changing our mind now would mean choosing with the test set.
- **The error is higher than in cross-validation** (0.232 instead of 0.191). The test songs vary more: the median predictor also does worse here. R² on the log scale is similar, with 0.81 against 0.82.

### 2. Show the uncertainty

![Average error with 95% intervals for five models.](../../figures/course/08-test-scores.png)

The intervals come from drawing test artists 2,000 times. To compare the final model with the original, we calculate the *difference* in every sample:

| Metric | Final minus original | 95% interval |
|---|---|---|
| MAE | -47 million streams | -72 to -22 million |
| R² (streams) | +0.05 | 0.00 to 0.09 |

The final model's average error is about 24% lower. The gain in R² is small, and its interval almost reaches 0.

The original model looks much worse on the log scale. It was trained on raw streams, so it cares little about small songs. It also gave 7 songs negative or extremely low predictions.

### 3. Study the errors

![Predicted against actual streams for the final model.](../../figures/course/08-test-predictions.png)

For 82% of the test songs, the prediction is between half and double the true value.

![Average direction of the error by quarter of streams.](../../figures/course/08-error-by-streams.png)

The least-streamed quarter is predicted too high, by a factor of about 1.9 on average. The five largest errors are all of this kind. The model has few such songs to learn from, and nothing in the data explains why they fall behind.

### 4. Look at feature importance

![Increase in error when each family of features is shuffled.](../../figures/course/08-family-importance.png)

Playlists matter most by far, followed by charts and song age. Audio features add nothing measurable.

We shuffle whole families, because related columns can replace each other. This shows what the *model* uses, not what *causes* streams.

## Limitations

- Playlist counts and streams appear to come from the same period. This is an explanation, not a forecast.
- The list contains only popular songs, and its origin is undocumented.
- The 206 test songs come from 65 artists, so the intervals are wide.
- Earlier versions of this project studied all songs. The test set is therefore not completely unseen.
- Many test songs share a featured artist with training.

## Conclusions

1. Playlists, charts and age explain about 81% of the variation in log streams for new lead artists.
2. How a song sounds, as measured here, says almost nothing about its streams within this list of hits.
3. Better framing (log target, song age and honest splits) and a stronger model reduced the average error by about a quarter compared with the original.

## Common mistakes

- Reporting only the metric that looks best.
- Switching models after seeing the test score.
- Reading feature importance as cause and effect.
- Leaving out results that are weak or surprising.

## Takeaways

- One number is never enough. Show several metrics and their uncertainty.
- Study where a model fails, not only how often.
- State clearly what the result does *not* show.

## Practice questions

1. The original model has an R² of 0.81 in streams but 0.10 on the log scale. How is this possible?
2. Why do we draw artists instead of songs in the bootstrap?
3. A record label wants to use this model to choose new songs to promote. What do you tell them?

<details><summary>Suggested answers</summary>

1. R² in streams is dominated by big hits, which the original predicts well. On the log scale, small songs count just as much, and there it makes large relative errors.
2. Songs by one artist are not independent. Drawing single songs would make the results look more certain than they are.
3. It is not suitable. It needs playlist and chart data that a new song does not have, it learned only from hits, and it does not show what causes streams.

</details>

**Previous:** [7. Hyperparameter tuning](07-tuning.md) · **Back to:** [Course overview](../README.md)
