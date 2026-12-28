# 7. Hyperparameter tuning

**Notebook:** [07-tuning.ipynb](../notebooks/07-tuning.ipynb)

## Learning objectives

After this lesson you can:

- explain what hyperparameters are
- run a random search with cross-validation
- check whether tuning gave an overly optimistic score

## Key concepts

- **Hyperparameter:** a setting chosen before training, such as the depth of a tree.
- **Search space:** the values that may be tried.
- **Random search:** trying random combinations from the search space.
- **Nested cross-validation:** a check of the whole tuning process on songs it did not use.

## Steps

### 1. Define the search spaces

| Model | Setting | Range |
|---|---|---|
| Ridge regression | strength of the penalty (`alpha`) | 0.01 to 1,000 |
| Random forest | depth of trees | 6, 10, 15 or no limit |
| | share of features tried per split | 0.15 to 1 |
| | smallest leaf | 1 to 10 songs |
| Gradient boosting | number of trees | 100 to 800 |
| | learning rate | 0.01 to 0.2 |
| | depth of trees | 2 to 5 |
| | smallest leaf | 1 to 30 songs |
| | share of songs per tree | 0.5 to 1 |
| | share of features per split | 0.2 to 1 |

### 2. Search with cross-validation

Each model gets 60 random combinations. Each combination is scored on the same 15 folds as in stage 6.

![Error of all 60 settings for each model, with the default as a dashed line.](../../figures/course/07-tuning-search.png)

### 3. Compare with the defaults

| Model | Default error | Tuned error | Folds improved |
|---|---|---|---|
| Gradient boosting | 0.199 | **0.191** | 14 of 15 |
| Random forest | 0.199 | 0.198 | 9 of 15 |
| Ridge regression | 0.211 | 0.210 | 8 of 15 |

Only gradient boosting gains clearly. The best version uses many small steps: 658 trees with a learning rate of 0.013. The random forest and ridge regression were already close to their best.

### 4. Check for optimism

We picked the best of 60 results on the same folds. Some of its success may be luck. **Nested cross-validation** checks this with two loops:

- The **outer loop** holds out one fold.
- The **inner loop** runs the whole search on the remaining songs, with its own folds.
- The winner is scored on the outer fold, which the search never saw.

| Estimate for gradient boosting | Error |
|---|---|
| Usual cross-validation (same five outer folds) | 0.192 |
| Nested cross-validation | 0.194 |

The difference is small, so the tuned score is only slightly optimistic.

### 5. Fix the final model

Tuned gradient boosting has the lowest error and beats the tuned random forest in 13 of 15 folds. It becomes the final model **now**, before we open the test set.

## Why we did it this way

- **Random instead of grid search.** A grid with six settings needs an enormous number of combinations. Random search covers the space with far fewer.
- **Equal budgets.** Every model gets 60 tries, so none is favoured.

## Common mistakes

- Tuning on the test set.
- Reporting the best tuning score as the final performance.
- Tuning only your favourite model.
- Expecting tuning to rescue poor data.

## Takeaways

- Tuning helped one model clearly and two hardly at all.
- Better features (stage 4) brought more than tuning did for ridge regression.
- Decide on the final model before looking at the test set.

## Practice questions

1. How many times was gradient boosting trained during its search?
2. The best learning rate, 0.013, is close to the lower limit of 0.01. What could you try next?
3. When would nested cross-validation show a large difference?

<details><summary>Suggested answers</summary>

1. 900 times: 60 settings × 15 folds. One more fit on all training songs follows at the end.
2. Extend the range to lower learning rates and allow more trees.
3. With few songs and many settings to try, because luck then plays a larger role.

</details>

**Previous:** [6. Baselines and cross-validation](06-baselines.md) · **Next:** [8. Metrics and results](08-results.md)
