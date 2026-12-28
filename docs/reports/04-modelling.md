# 4. Modelling

This project contains two sets of models. The original and corrected experiments use models written from scratch in NumPy, as the assignment required. The course pipeline uses scikit-learn, which is faster and has pipelines that prevent leakage.

## From-scratch models

### Linear regression

The model multiplies each feature by a weight, adds the results and adds an intercept. Training starts with random weights and improves them by gradient descent:

```
error    = prediction - actual
gradient = (2 / n) × (featuresᵀ · error + λ × weights)
weights  = weights - learning rate × gradient
```

| Setting | Value |
|---|---|
| Learning rate | 0.1 |
| Iterations | 8,000 |
| L2 strength (λ) | 1 |

The original report says that the learning rate and iterations were tuned, but no record of that search remains.

The 2026 version calculates `featuresᵀ · features` once instead of repeating the work in every iteration. The updates are mathematically the same and much faster, and a test compares them with the original loop.

**Correction:** the original penalty also shrinks the intercept. The corrected version does not, which is the usual definition. A test confirms that it reaches the same solution as scikit-learn's ridge regression.

### Neural network

The network has two hidden layers of 32 units with ReLU activations and one output.

The original notebook contained this model but no output from it, and the report did not mention it. When run, it scores an R² of -0.84, which is worse than always predicting the mean. The main cause is that gradients were rounded to two decimals. With hundreds of songs, each song's share of the gradient is smaller than 0.005, so it rounds to zero and learning stops after a few steps.

**Corrections:** the rounding was removed, and the starting weights use He initialisation, which suits ReLU layers. The learning rate and number of epochs are chosen on an inner validation split of the training data. A test compares the gradients with numerical estimates.

### Random forest

A forest averages 100 decision trees. Each tree is trained on a random sample of songs drawn with replacement and may ask up to five questions in a row. Every split uses the feature and threshold that reduce variance most. All features are considered at each split, so strictly speaking this is bagging.

The original code stopped with a `KeyError` because it mixed row positions with column names. No original result exists.

**Corrections:** the indexing was repaired and the split search was rewritten to run faster. The settings are unchanged. A test confirms that a single tree matches scikit-learn's.

### Baselines

- **Mean:** predicts the average training value for every song.
- **Spotify playlists only:** linear regression with one feature.
- **Library ridge:** scikit-learn's ridge regression with the same features and penalty.

## Course models

| Model | Settings before tuning | Settings after tuning |
|---|---|---|
| Ridge regression | penalty 1 | penalty 16.4 |
| k-nearest neighbours | 5 neighbours | not tuned |
| Support vector regression | scikit-learn defaults | not tuned |
| Decision tree | no depth limit | not tuned |
| Random forest | 300 trees, no depth limit | depth up to 15, 86% of features per split, at least 3 songs per leaf |
| **Gradient boosting (final)** | 100 trees, learning rate 0.1 | 658 trees, learning rate 0.013, depth 5, 88% of features and 56% of songs per tree or split, at least 14 songs per leaf |

The three best models in cross-validation were tuned. The [baseline](../../course/lessons/06-baselines.md) and [tuning](../../course/lessons/07-tuning.md) lessons explain how.

The [evaluation report](05-evaluation.md) compares the results.
