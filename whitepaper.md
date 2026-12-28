# What Explains a Song's Spotify Streams?

**Abde Manaaf Ghadiali**

*This work began as an assignment for CSCI 6364 Machine Learning, a graduate course at George Washington University, in March 2024. It was reproduced, corrected and rebuilt as a complete pipeline in December 2026.*

## Abstract

Why do some popular songs have billions of streams while others have a fraction of that? This study predicts the total Spotify streams of 947 popular songs from playlist counts, chart presence, release details and audio features. Six models were compared with repeated cross-validation that keeps each lead artist's songs together. The best three were tuned, and the final model was tested once on 206 held-out songs. Tuned gradient boosting explains 81% of the variation in log streams, and 82% of its predictions fall between half and double the true value. Its mean absolute error is 24% lower than that of the original model, a linear regression written from scratch. Playlist counts carry most of the signal, followed by charts and song age. Audio features add nothing measurable. The model describes popularity that already exists and does not predict future hits.

## 1. Problem statement

The original assignment was to implement a machine learning algorithm from basic operations and use it to predict a song's streams. This paper asks three questions:

1. How well can playlists, charts, release details and audio features explain a popular song's streams?
2. Which of these groups matters most?
3. How much do careful framing and evaluation change the result of the original project?

## 2. Data

The data is *Most Streamed Spotify Songs 2023*, published on Kaggle [1]. It has 953 songs and 24 columns: track and artist names, release date, playlist counts and chart presence on several platforms, ten musical properties and the total number of streams.

The dataset page does not explain how or when the values were collected, and its licence is unclear. The file is therefore not shared with this project.

## 3. Preprocessing

**Cleaning.** One row without a numeric stream count and one song with an implausible 2,762 streams were removed. Four repeated songs were reduced to one entry each, which leaves 947 songs. Commas were removed from 86 numbers stored as text.

**Missing values.** Fifty songs have no Shazam value. The original project read this as "not in the chart". However, these songs are on a median of about 10,200 Spotify playlists, compared with 1,500 for songs with a recorded 0. The blanks are therefore treated as unknown. The key is missing for 94 songs, and no song is listed in C. Spotify encodes C as 0 [2], so these values were probably lost. They form their own category.

**Test set.** Lead artists were drawn at random until at least 20% of the songs were set aside. This gives 741 training songs and 206 test songs. No lead artist is on both sides, although 61% of test songs share at least one artist with training through collaborations.

## 4. Exploratory analysis

All target-related analysis used training songs only. Streams are very uneven: the median is 293 million and the mean 503 million. The logarithm is far more balanced, so log10 of streams became the target.

![Figure 1. Rank correlation of each raw feature with streams, training songs only.](figures/course/03-rank-links.png)

Playlist counts have the strongest links with streams, led by Spotify with 0.84. Release year follows with -0.69: older songs had more time to collect streams, and only lasting hits from earlier years are in the list. No audio feature goes beyond 0.13 in either direction.

## 5. Methods

**Features.** Seven groups of new features were tested by adding each to the raw columns. A group was kept if it lowered the cross-validated error. Song age, logarithms of playlist counts, the playlist mix and the number of charts entered were kept. Collaboration, release timing and a mood score were dropped.

**Preprocessing.** Median imputation, one-hot encoding and scaling were part of each model's pipeline and were fitted on training folds only. Four ways of selecting features were compared. None improved the error by more than the limit of 0.005 set in advance, so all features were kept.

**Models.** Six models from scikit-learn [3] were compared: ridge regression [4], k-nearest neighbours, support vector regression, a decision tree, a random forest [5] and gradient boosting [6]. A constant prediction of the median served as the reference.

**Original model.** The 2024 model is a linear regression with an L2 penalty, written in NumPy [7] and trained by gradient descent on raw streams.

## 6. Experimental setup

**Cross-validation.** Every decision used the same 15 folds: five folds, repeated three times, with each lead artist's songs kept together. The main metric is the root mean squared error (RMSE) on log10 streams. An error of 0.30 means being wrong by a factor of about 2.

**Tuning.** The three best models received 60 random settings each [8]. Nested cross-validation then repeated the whole search for the winner, to check whether its score was too optimistic.

**Testing.** The final model was fixed before the test set was opened. The original model was retrained on the same 741 songs. Confidence intervals come from 2,000 bootstrap samples of test artists.

## 7. Results

### 7.1 Cross-validation

![Figure 2. Validation error of each model. Small dots are folds and large dots are means.](figures/course/06-baseline-scores.png)

All six models clearly beat the reference. Gradient boosting and random forest are practically equal at 0.199, and ridge regression is close at 0.211. The decision tree fits the training songs perfectly but has the highest validation error of the six, a clear case of overfitting.

| Model | Default error | Tuned error | Folds improved |
|---|---|---|---|
| Gradient boosting | 0.199 | **0.191** | 14 of 15 |
| Random forest | 0.199 | 0.198 | 9 of 15 |
| Ridge regression | 0.211 | 0.210 | 8 of 15 |

Nested cross-validation gives 0.194 for gradient boosting, compared with 0.192 on the same folds without nesting. The tuned score is therefore only slightly optimistic.

### 7.2 Test set

| Model | RMSE (log10) | R² (log) | MAE (millions) | R² (streams) |
|---|---|---|---|---|
| Median predictor | 0.528 | 0.00 | 431 | -0.14 |
| Original model (2024) | 0.501 | 0.10 | 198 | 0.81 |
| Ridge regression, tuned | 0.250 | 0.78 | 180 | 0.74 |
| Random forest, tuned | **0.225** | **0.82** | 162 | 0.82 |
| Gradient boosting, tuned (final) | 0.232 | 0.81 | **151** | **0.85** |

The final model's mean absolute error is 47 million streams lower than the original's (95% interval: 22 to 72 million). Its R² in streams is 0.05 higher, but the interval of 0.00 to 0.09 almost reaches zero.

The tuned random forest is slightly better on the main metric. The final model was not changed, because that would mean choosing with the test set.

![Figure 3. Predicted against actual streams for the final model.](figures/course/08-test-predictions.png)

### 7.3 Errors and importance

The least-streamed quarter of test songs is predicted too high, by a factor of about 1.9 on average. The five largest errors are all of this kind.

![Figure 4. Increase in test error when each family of features is shuffled.](figures/course/08-family-importance.png)

Shuffling the playlist features raises the error by 0.30, compared with 0.09 for charts and 0.09 for song age and release. Audio features, key and mode have no measurable effect.

## 8. Discussion

**Popularity explains popularity.** Playlists and charts alone reach an R² of 0.73 in cross-validation. Without them, the other features reach 0.51, mostly because of song age. Audio features alone reach -0.07, which is no better than a constant guess.

**Framing mattered.** Ridge regression is close to the original model in kind, but it was given the log target and better features. Its R² on the log scale is 0.78, compared with 0.10 for the original. The original was trained on raw streams, so a few huge hits dominated it.

**The original report was too optimistic.** The 2024 results could be reproduced exactly, including a validation R² of 0.84 and a test R² of 0.73 in streams. Over 200 random splits, the validation score averages 0.76. The higher number came from a lucky split. This is why every decision here rests on repeated cross-validation.

**P-values are a weak filter.** The original project removed features that were not significant on their own. Applied inside the folds, this rule always drops the Shazam feature, although it helps in combination with others.

## 9. Limitations

- Playlist counts, charts and streams appear to come from the same period. The model cannot be used for forecasts, and it does not show what causes streams.
- All songs were already popular, so the results do not apply to ordinary songs.
- The dataset's origin is undocumented, and it contains visible errors.
- The 206 test songs come from 65 lead artists, so the intervals are wide.
- Earlier versions of this project studied all songs, so the test set is not completely unseen.

## 10. Ethics

Stream counts reflect marketing, language, region and platform decisions as well as taste. Using such a model to decide which artists to promote could favour those who are already successful.

Spotify's Developer Terms prohibit training machine learning models on Spotify content [9]. This project used a public Kaggle file and never accessed Spotify's platform, so it is unclear whether those terms apply. The work is shared for education only.

## 11. Future work

- Predict later streams from dated information recorded earlier.
- Collect ordinary songs, not only hits.
- Study why some songs fall behind although they are on many playlists.
- Test the pipeline on newer data with a clear licence.

## 12. Conclusion

Playlists, charts and song age explain about four fifths of the variation in log streams among popular songs. Sound, as measured here, explains almost none of it. A log target, better features, honest validation and a stronger model reduced the average error by about a quarter compared with the original project. The course, code and detailed reports are available at [github.com/default741/spotify-data-analysis](https://github.com/default741/spotify-data-analysis).

## References

1. N. Elgiriyewithana. *Most Streamed Spotify Songs 2023*. Kaggle, 2023. [doi.org/10.34740/KAGGLE/DSV/6367938](https://doi.org/10.34740/KAGGLE/DSV/6367938)
2. Spotify. *Web API reference: Get Track's Audio Features*. Accessed 28 December 2026. [developer.spotify.com](https://developer.spotify.com/documentation/web-api/reference/get-audio-features)
3. F. Pedregosa et al. Scikit-learn: machine learning in Python. *Journal of Machine Learning Research*, 12, 2011. [jmlr.org/papers/v12/pedregosa11a.html](https://jmlr.org/papers/v12/pedregosa11a.html)
4. A. E. Hoerl and R. W. Kennard. Ridge regression: biased estimation for nonorthogonal problems. *Technometrics*, 12(1), 1970. [doi.org/10.1080/00401706.1970.10488634](https://doi.org/10.1080/00401706.1970.10488634)
5. L. Breiman. Random forests. *Machine Learning*, 45, 2001. [doi.org/10.1023/A:1010933404324](https://doi.org/10.1023/A:1010933404324)
6. J. H. Friedman. Greedy function approximation: a gradient boosting machine. *The Annals of Statistics*, 29(5), 2001. [doi.org/10.1214/aos/1013203451](https://doi.org/10.1214/aos/1013203451)
7. C. R. Harris et al. Array programming with NumPy. *Nature*, 585, 2020. [doi.org/10.1038/s41586-020-2649-2](https://doi.org/10.1038/s41586-020-2649-2)
8. J. Bergstra and Y. Bengio. Random search for hyper-parameter optimization. *Journal of Machine Learning Research*, 13, 2012. [jmlr.org/papers/v13/bergstra12a.html](https://jmlr.org/papers/v13/bergstra12a.html)
9. Spotify. *Spotify Developer Terms*. Last updated 8 December 2026. [developer.spotify.com/terms](https://developer.spotify.com/terms)
