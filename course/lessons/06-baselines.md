# 6. Baselines and cross-validation

**Notebook:** [06-baselines.ipynb](../notebooks/06-baselines.ipynb)

## Learning objectives

After this lesson you can:

- explain cross-validation and why it is safer than one split
- choose folds that suit your data
- compare several models fairly
- recognise overfitting

## Key concepts

- **Baseline:** a simple first version that later work must beat.
- **Fold:** one part of the training data.
- **Overfitting:** learning details that do not repeat in new data.
- **RMSE:** a typical error size that punishes large errors more.

## Cross-validation in depth

### The problem

We need to know how well a model works on songs it has not seen. We could hold out one group of training songs and check there. But which group? Some groups are easier than others.

### The method

1. Divide the training songs into five folds.
2. Fit the **whole pipeline** on four folds.
3. Predict the fifth fold and calculate the error.
4. Repeat until every fold has been held out once.
5. Report the mean and the spread.

In code, this is a short loop:

```python
for learn, validate in folds:
    model = clone(pipeline)
    model.fit(songs.iloc[learn], target[learn])
    predicted = model.predict(songs.iloc[validate])
```

`clone` creates a fresh copy, so nothing carries over from one fold to the next.

### Why one split is not enough

![Random forest error for 100 single splits and for 20 five-fold means.](../../figures/course/06-single-split-risk.png)

This is the same model every time. With a single split, the error has a standard deviation of 0.026. The mean of five folds varies far less, with 0.003. The original project shows the danger: its single validation score of 0.84 was unusually lucky.

### Why artists stay together

![Error with and without grouping by artist.](../../figures/course/06-grouped-folds-effect.png)

If one artist's songs are on both sides, the check is too easy. For the random forest, the error looks like 0.189 instead of 0.197. Grouped folds give the more honest estimate for new artists.

### Which kind to use

| Kind | Use it when |
|---|---|
| k-fold | Rows are independent |
| **Grouped k-fold** | Rows belong together, such as songs by one artist |
| Stratified k-fold | You predict categories and some are rare |
| Time series split | You predict the future from the past |
| Nested | You also tune settings (stage 7) |

We use five grouped folds and repeat them three times. Five is a common compromise: more folds give more training data per round but take longer.

### What cross-validation does not do

- It does not replace the test set. We use the folds for many decisions, so they slowly become too familiar.
- The 15 scores are not independent, because the folds share training songs. Their spread is a guide, not an exact margin of error.

## The six models

| Model | Idea |
|---|---|
| Median predictor (reference) | Always predicts the middle value |
| Ridge regression | Weighted sum of features with small weights |
| k-nearest neighbours | Average of the five most similar songs |
| Support vector regression | A smooth curve that ignores small errors |
| Decision tree | A series of yes-or-no questions |
| Random forest | Average of 300 varied trees |
| Gradient boosting | Trees built in sequence, each correcting the last |

## Results

![Error of each model in every fold.](../../figures/course/06-baseline-scores.png)

| Model | Validation error | SD | Training error | R² (log) |
|---|---|---|---|---|
| Gradient boosting | **0.199** | 0.029 | 0.095 | 0.80 |
| Random forest | **0.199** | 0.029 | 0.071 | 0.80 |
| Ridge regression | 0.211 | 0.029 | 0.190 | 0.77 |
| Support vector regression | 0.229 | 0.033 | 0.114 | 0.74 |
| k-nearest neighbours | 0.260 | 0.026 | 0.199 | 0.66 |
| Decision tree | 0.274 | 0.035 | 0.000 | 0.62 |
| Median predictor | 0.457 | 0.028 | 0.453 | -0.04 |

Errors are RMSE on log10 streams.

- All six models beat the reference clearly.
- Gradient boosting and random forest are practically equal. The difference is 0.0006.
- The decision tree memorises the training songs perfectly and has the worst validation error of the six. This is **overfitting**.
- Ridge regression is simple, yet only slightly behind.

**Top three for tuning:** gradient boosting, random forest and ridge regression.

## Why we did it this way

- **Same folds for all models.** Every model faces the same easy and hard songs, so differences come from the models.
- **A trivial reference.** Without it, an error of 0.2 has no meaning.

## Common mistakes

- Comparing models on different splits.
- Fitting the scaler or selector before the loop.
- Reporting the best fold instead of the mean.
- Choosing a model by its training error.

## Takeaways

- Cross-validation gives a steadier estimate and shows how much it varies.
- Folds must respect groups in the data.
- Averaging many trees fixes much of a single tree's overfitting.

## Practice questions

1. How many times is each training song used for validation in our setup?
2. Model A has an error of 0.199 and model B 0.200, with a standard deviation of 0.029. Is A better?
3. Why does the decision tree have a training error of 0?

<details><summary>Suggested answers</summary>

1. Three times: once in each of the three repeats.
2. We can't tell. The difference is tiny compared with the variation between folds. Comparing them fold by fold would help.
3. Without a depth limit, it keeps asking questions until almost every song has its own answer.

</details>

**Previous:** [5. Preprocessing and feature selection](05-preprocessing.md) · **Next:** [7. Hyperparameter tuning](07-tuning.md)
