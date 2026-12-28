# Learning guide

This guide explains the terms used in this project, from basic to advanced. Each entry gives a short definition and an example from the project.

## 1. Spotify and music terms

**Stream.** One play of a song on a streaming service. *Here:* the total number of Spotify streams per song is what the models predict. The median song has 291 million.

**Playlist count.** The number of playlists that contain a song. *Here:* the dataset has counts for Spotify, Apple Music and Deezer. They are the strongest signals.

**Chart.** A ranking of popular songs. *Here:* four columns describe a song's presence in the Spotify, Apple Music, Deezer and Shazam charts.

**Shazam.** An app that identifies a song from a short recording. *Here:* a missing Shazam value is read as "not in the chart".

**Audio features.** Scores that describe how a song sounds. In this dataset, all of the following run from 0 to 100:

| Feature | Meaning |
|---|---|
| Danceability | How suitable the song is for dancing |
| Energy | How intense and active it feels |
| Valence | How positive or cheerful it sounds |
| Acousticness | How likely it is to be acoustic |
| Instrumentalness | How likely it is to have no vocals |
| Liveness | How likely it is to be a live recording |
| Speechiness | How much spoken word it contains |

**BPM.** Beats per minute, the speed of a song.

**Key and mode.** The key is the main note a song is built around, such as D. The mode is major, which often sounds bright, or minor, which often sounds darker. *Here:* no song is listed in the key of C, which revealed a data problem.

**API.** A way for programs to request data from a service. *Here:* the project uses a file from Kaggle, not Spotify's API.

## 2. Data analysis terms

**Dataset, row and column.** A dataset is a table. *Here:* each of the 953 rows is a song, and each of the 24 columns is a property.

**Data cleaning.** Finding and handling errors before analysis. *Here:* "1,281" had to become 1281 before it could be used as a number.

**Missing value.** An empty cell. The right treatment depends on why it is empty. *Here:* an empty Shazam value probably means 0, while an empty key probably means C.

**Imputation.** Filling missing values with an estimate. *Here:* the original code guessed a missing key from the artist's other songs.

**Mean and median.** The mean is the average. The median is the middle value. *Here:* the mean is 514 million streams and the median 291 million, because a few hits pull the mean up.

**Skewed distribution.** Values that stretch far to one side. *Here:* most songs have moderate counts, and a few have billions.

**Outlier.** A value far from the others. *Here:* one song has 2,762 streams, while the next lowest has more than a million.

**Exploratory data analysis (EDA).** Using summaries and charts to understand data before modelling.

**Correlation.** A number from -1 to 1 that shows how closely two columns follow a straight line together. *Here:* Spotify playlists and streams have 0.79, a strong link. Tempo and streams have 0.00.

**Correlation is not causation.** Two things can move together without one causing the other. *Here:* playlists may create streams, but popular songs also get added to playlists.

**P-value.** The probability of seeing a link at least this strong by chance if no real link existed. Small values, often below 0.05, are called significant. *Here:* the p-value for key C# is 0.062, so it is not significant.

## 3. Basic machine learning terms

**Model.** A rule learned from data that turns inputs into a prediction.

**Feature and target.** Features are the inputs, and the target is what is predicted. *Here:* playlist counts are features, and streams are the target.

**Regression.** Predicting a number instead of a category. *Here:* the number of streams.

**Baseline.** A very simple method that a useful model must beat. *Here:* always predicting the mean gives an R² of about 0.

**Training, validation and test data.** The model learns from training data, choices are made with validation data, and the final score comes from test data that was not used before. *Here:* 610, 152 and 190 songs.

**Overfitting and underfitting.** An overfitted model memorises details that do not repeat. An underfitted model misses real patterns. *Here:* training and test scores are close, so the linear model does not overfit much.

**R².** The share of variation a model explains. *Here:* 0.73 on the original test set. A negative value, like the original neural network's -0.84, is worse than predicting the mean.

**MAE and RMSE.** Two typical error sizes. MAE is the average error. RMSE punishes large errors more. *Here:* the original model has an MAE of 185 million and an RMSE of 257 million streams.

**Random seed.** A starting number that makes random steps repeatable. *Here:* seed 42 reproduces the original split.

## 4. Preparing features

**Feature engineering.** Creating useful inputs from raw columns. *Here:* `new_releases_2010` marks songs released after 2010.

**Log transformation.** Replacing a value with its logarithm so that huge values are less extreme. *Here:* used for playlist counts.

**One-hot encoding.** Turning a category into columns of 0s and 1s. *Here:* a song in D gets 1 in `key_D` and 0 in the other key columns.

**Min-max scaling.** Rescaling a column so that its lowest value becomes 0 and its highest becomes 1. *Here:* without it, playlist counts would dwarf the other features during training.

**Feature selection.** Choosing which features to use. *Here:* features were kept if their correlation with streams was significant.

**Multicollinearity.** Features that repeat each other's information. *Here:* the playlist total is the sum of three other columns, so the weights of all four are hard to interpret.

## 5. How the models learn

**Linear regression.** Multiplies each feature by a weight and adds everything up, plus a constant called the intercept.

**Loss function.** The error that training tries to reduce. *Here:* the mean squared error.

**Gradient descent.** Improving the weights in many small steps, each in the direction that reduces the loss. It is like walking downhill in fog by feeling the slope. *Here:* 8,000 steps.

**Learning rate.** The size of each step. Too small is slow, and too large never settles. *Here:* 0.1 for the linear model.

**Regularisation (L2, ridge).** A penalty that keeps weights small, so the model relies less on any one feature.

**Hyperparameter.** A setting chosen before training, such as the learning rate.

**Decision tree.** Predicts by asking yes-or-no questions, such as "is the song on more than 5,000 playlists?" (an invented example).

**Random forest and bagging.** The average of many trees, each trained on a different random sample. *Here:* 100 trees gave the best result, 0.81.

**Neural network.** Layers of simple units that each combine inputs and pass on a result. An **epoch** is one pass over the training data.

**ReLU.** A function that keeps positive values and turns negative ones into 0. It lets a network learn curves instead of only straight lines.

**Backpropagation.** The method for calculating how each weight in a network affects the loss. *Here:* rounding these values to two decimals turned them into 0 and stopped the original network from learning.

**He initialisation.** Starting weights sized to suit ReLU layers.

## 6. Trusting the result

**Cross-validation.** Splitting data into parts and letting each part be the test set once. *Here:* five parts, repeated five times, give 25 scores.

**Standard deviation (SD).** How much values typically differ from their mean. *Here:* the original model's score varies by about 0.04 between random splits.

**Learning curve.** A chart of the score as the training set grows. *Here:* it levels off after about 370 songs.

**Data leakage.** Information from the test data slipping into training. *Here:* the original features were chosen with all songs, including test songs.

**Grouped split.** Keeping related rows on the same side. *Here:* two entries of the same song never appear in both training and test data.

**Inner validation (nested selection).** Choosing settings with a split inside the training data, so that the test fold stays unseen. *Here:* used for the neural network.

**Ablation.** Changing one thing at a time to find what causes a difference. *Here:* it showed that removing Shazam explains why the corrected linear model scores lower.

**Suppressor effect.** A feature that looks useless alone but helps together with others. *Here:* Shazam may be an example.

**Reproducibility.** Being able to repeat a result exactly. *Here:* the 2024 scores can be recreated to every printed digit.
