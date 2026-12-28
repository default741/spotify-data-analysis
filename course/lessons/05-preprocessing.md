# 5. Preprocessing and feature selection

**Notebook:** [05-preprocessing.ipynb](../notebooks/05-preprocessing.ipynb)

## Learning objectives

After this lesson you can:

- fill gaps, encode categories and scale numbers
- use a pipeline to prevent leakage
- compare ways of selecting features

## Key concepts

- **Imputation:** filling missing values with an estimate.
- **One-hot encoding:** one column of 0s and 1s for each category.
- **Standardisation:** rescaling a column to a mean of 0 and a standard deviation of 1.
- **Pipeline:** a chain of steps that is fitted and applied as one unit.

## Steps

### 1. Fill gaps

- **Numbers:** use the median of the training songs. An extra column marks where the value was missing, because the gap itself is informative (see stage 2).
- **Key:** use the category "missing".

### 2. Encode categories

Models need numbers. Key and mode become columns of 0s and 1s. Numbering the keys from 1 to 12 would wrongly suggest that one key is "larger" than another.

### 3. Scale numbers

![Error with and without scaling for four models.](../../figures/course/05-scaling-effect.png)

- **Support vector regression** improves clearly.
- **Ridge regression and the random forest** hardly change.
- **k-nearest neighbours gets slightly worse.** Without scaling, its distances are dominated by the playlist counts, which happen to be the best features. With scaling, weak features count just as much.

We scale for all models, so that they share one pipeline. The small loss for k-nearest neighbours is the price.

### 4. Put everything into a pipeline

```python
pipeline = make_pipeline(Ridge(), columns)
pipeline.fit(training_songs, target)
pipeline.predict(new_songs)
```

`fit` learns the medians, the categories and the scale from training songs only. In cross-validation, this happens again in every fold.

### 5. Test feature selection

![Error of four selection methods.](../../figures/course/05-selector-effect.png)

| Method | Idea | Inputs kept |
|---|---|---|
| All features | Keep everything | 41 |
| Significant only | Keep p < 0.05, the original project's rule | 17 to 19 |
| Lasso | A linear model that sets weak weights to 0 | 15 to 19 |
| Forest importance | Keep the half that a forest uses most | 21 |

Lasso has the lowest average error, but its advantage is only 0.002. Our limit, set in advance, was 0.005. **We keep all features.**

One detail matters. The p-value rule never keeps the Shazam feature, while Lasso always does. A p-value looks at one feature at a time and misses features that only help in combination.

## Why we did it this way

- **Selection inside the folds.** Choosing features with all songs would let the held-out songs influence the choice.
- **A limit set in advance.** Without it, tiny random differences could decide.

## Common mistakes

- Scaling or selecting before splitting.
- Assuming that scaling always helps.
- Treating a selected feature as a cause.

## Takeaways

- A pipeline is the simplest protection against leakage.
- Test preprocessing choices like any other choice.
- "No clear improvement" is a valid result.

## Practice questions

1. Why do we add a column that marks missing Shazam values?
2. What happens if new data contains the key C?
3. Why would selecting features before cross-validation be a problem?

<details><summary>Suggested answers</summary>

1. Songs with a gap are unusually popular. Filling the gap with the median would hide this.
2. All key columns become 0, and the pipeline continues without an error.
3. The held-out songs would have helped to choose the features, so their scores would be too good.

</details>

**Previous:** [4. Feature engineering](04-feature-engineering.md) · **Next:** [6. Baselines and cross-validation](06-baselines.md)
