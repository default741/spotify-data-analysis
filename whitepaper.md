# Explaining Spotify Stream Counts with Models Built from Scratch

**Abde Manaaf Ghadiali**

*This work began as an assignment for CSCI 6364 Machine Learning, a graduate course at George Washington University, in March 2024. It was reproduced, corrected and extended in December 2026.*

## Abstract

Why do some popular songs have billions of streams while others have a fraction of that? This study predicts total Spotify streams for 952 popular songs from playlist counts, chart presence, release details and audio features. The original model, a linear regression written from scratch, reaches an R² of 0.73 on 190 test songs. A model that uses only the number of Spotify playlists reaches 0.51. A review of the original work found data errors, mild data leakage and a validation score that owed much to a lucky split. A corrected experiment with 25 test folds gives an average R² of 0.75 for linear regression and 0.81 for a random forest. Playlist counts carry most of the signal, while audio features add little. The models describe popularity that already exists and do not predict future hits.

## 1. Problem statement

The assignment was to implement a machine learning algorithm from basic operations and use it to predict a song's streams. This paper asks three questions:

1. How well can a song's streams be explained by its playlist and chart presence, release details and audio features?
2. Which of these groups matters most?
3. Do the original results hold up under stricter evaluation?

## 2. Data

The data is *Most Streamed Spotify Songs 2023*, published on Kaggle [1]. It has 953 songs and 24 columns: track and artist names, release date, playlist counts and chart presence on several platforms, ten musical properties and the total number of streams.

The dataset page does not explain how the values were collected, and its licence is unclear. The file is therefore not shared with this project.

## 3. Preprocessing

- One song was removed because its stream count contained text, leaving 952.
- Commas were removed from numbers such as "1,281".
- Fifty missing Shazam values were read as "not in the chart".
- Key and mode were converted to columns of 0s and 1s.
- Logarithms of playlist counts and a flag for songs released after 2010 were added.
- Features and target were scaled from 0 to 1 using the training songs.

**Missing keys.** The key is missing for 95 songs, and no song is listed in C. Spotify encodes C as 0 [2], so these values were probably lost when 0 was treated as empty. The original work filled 80 of them with other keys. The corrected experiment gives missing keys their own category.

## 4. Exploratory analysis

Streams are very uneven. The median is 291 million, the mean 514 million and the maximum 3.7 billion.

![Figure 1. Correlation of each numeric column with streams.](figures/correlations_with_streams.png)

Spotify and Apple Music playlist counts have correlations of 0.79 and 0.77 with streams. Chart features are weaker, and no audio feature goes beyond 0.11 in either direction. Playlist counts also overlap: those of Spotify and Deezer have a correlation of 0.83.

The original correlation analysis excluded 123 songs because it treated values with commas and blank Shazam entries as missing. These songs were far more popular than the rest, averaging 1.46 billion streams against 374 million. The figures here use all 952 songs.

## 5. Methods

**Linear regression.** The main model minimises squared error with an L2 penalty, as in ridge regression [3]. It is trained by gradient descent for 8,000 steps with a learning rate of 0.1.

**Neural network.** This model has two hidden layers of 32 units with ReLU activations. The original version stopped learning almost at once, because its gradients were rounded to two decimals. The corrected version removes the rounding and uses He initialisation [4].

**Random forest.** The forest averages 100 regression trees with a maximum depth of five, each trained on a bootstrap sample [5]. Every split considers all features. The original code crashed before producing a result and was repaired.

**Baselines.** The simplest baseline predicts the mean for every song. The second is a linear regression on Spotify playlist count alone.

All three main models are written in NumPy [6]. scikit-learn [7] provides baselines and reference results for testing.

## 6. Experimental setup

**Original experiment.** The songs were split at random into 610 for training, 152 for validation and 190 for testing. The final model was trained on training and validation songs together. To see how much the split matters, the procedure was repeated on 200 new random splits.

**Corrected experiment.** Models were compared with five-fold cross-validation, repeated five times. The changes were fixed before the scores were seen:

- features are selected inside each training fold, because choosing them from all songs leaks information [8]
- copies of the same song stay together
- redundant columns are removed, and the intercept is not penalised
- one song with an implausible 2,762 streams is excluded, leaving 951
- negative predictions are set to 0

## 7. Results

### 7.1 Original experiment

The reproduction matches every score printed in the 2024 notebook.

| Model | Test R² | Mean R² over 200 splits |
|---|---|---|
| Mean | -0.01 | -0.01 |
| Spotify playlists only | 0.51 | 0.61 |
| Linear regression | **0.73** | **0.77** |

On the test set, the linear model has a mean absolute error of 185 million streams and a root mean squared error of 257 million. It beat the playlist baseline on all 200 splits.

![Figure 2. The assignment's scores compared with 200 random splits.](figures/original_split_variation.png)

The original validation R² of 0.84 lies above the middle 90% of the repeated results. The test score of 0.73 is a fairer summary.

### 7.2 Corrected experiment

| Model | Mean R² | SD | MAE (millions) |
|---|---|---|---|
| Mean | 0.00 | 0.01 | 416 |
| Spotify playlists only | 0.61 | 0.07 | 228 |
| Neural network | 0.70 | 0.06 | 210 |
| Linear regression, corrected | 0.75 | 0.04 | 191 |
| Linear regression, original | 0.77 | 0.04 | 185 |
| Random forest | **0.81** | 0.04 | **156** |

![Figure 3. Scores on 25 test folds. Small dots are folds and large dots are means.](figures/corrected_model_comparison.png)

The random forest beat the corrected linear model on 23 of 25 folds.

## 8. Discussion

**Popularity explains popularity.** Playlist counts provide most of the signal. One of them alone gives an R² of 0.61 in cross-validation. The other features raise this to 0.75 with a linear model.

**Curves and combinations help.** The random forest can represent effects that a straight line cannot, such as a playlist effect that levels off. This may explain its lead.

**Corrections do not always raise the score.** The corrected linear model scores slightly lower than the original on the same folds. Undoing each correction separately showed that only one makes a clear difference: the significance rule removes the Shazam feature. Keeping it raises the average R² from 0.753 to 0.773. Shazam has almost no correlation with streams by itself, but it helps in combination with other features. Testing features one at a time can miss this.

**The leakage was mild.** The original feature selection used test songs, but the comparison shows no sign that this inflated its score.

## 9. Limitations

- Playlist counts, charts and streams appear to come from the same period. The models cannot be used as forecasts, and they do not show what causes streams.
- All songs were already popular, so the results do not apply to ordinary songs.
- The data has visible errors and an undocumented origin.
- The 25 folds share training songs and are not independent tests.
- The corrected experiment uses the same songs as the original one, so it is not a fully independent check.
- The neural network was tuned only briefly and would probably improve with a wider search.

## 10. Ethics

Stream counts reflect marketing, language, region and platform decisions as well as taste. Using such a model to decide which artists to promote could favour those who are already successful.

Spotify's Developer Terms prohibit training machine learning models on Spotify content [9]. This project used a public Kaggle file and never accessed Spotify's platform, so it is unclear whether those terms apply. The work is shared for education only.

## 11. Future work

- Predict later streams from dated information recorded earlier.
- Measure what audio and release features can explain without popularity features.
- Model the logarithm of streams, so that large hits have less influence.
- Select features together instead of one at a time.

## 12. Conclusion

A linear regression written from scratch explains about three quarters of the variation in streams among popular songs, and a random forest explains about four fifths. Most of this comes from playlist counts. The review also shows why a single score needs context: the original validation result looked better than the model really was, and one automatic rule removed a useful feature.

Code, settings and detailed reports are available at [github.com/default741/spotify-data-analysis](https://github.com/default741/spotify-data-analysis).

## References

1. N. Elgiriyewithana. *Most Streamed Spotify Songs 2023*. Kaggle, 2023. [doi.org/10.34740/KAGGLE/DSV/6367938](https://doi.org/10.34740/KAGGLE/DSV/6367938)
2. Spotify. *Web API reference: Get Track's Audio Features*. Accessed 28 December 2026. [developer.spotify.com](https://developer.spotify.com/documentation/web-api/reference/get-audio-features)
3. A. E. Hoerl and R. W. Kennard. Ridge regression: biased estimation for nonorthogonal problems. *Technometrics*, 12(1), 1970. [doi.org/10.1080/00401706.1970.10488634](https://doi.org/10.1080/00401706.1970.10488634)
4. K. He, X. Zhang, S. Ren and J. Sun. Delving deep into rectifiers: surpassing human-level performance on ImageNet classification. *ICCV*, 2015. [doi.org/10.1109/ICCV.2015.123](https://doi.org/10.1109/ICCV.2015.123)
5. L. Breiman. Random forests. *Machine Learning*, 45, 2001. [doi.org/10.1023/A:1010933404324](https://doi.org/10.1023/A:1010933404324)
6. C. R. Harris et al. Array programming with NumPy. *Nature*, 585, 2020. [doi.org/10.1038/s41586-020-2649-2](https://doi.org/10.1038/s41586-020-2649-2)
7. F. Pedregosa et al. Scikit-learn: machine learning in Python. *Journal of Machine Learning Research*, 12, 2011. [jmlr.org/papers/v12/pedregosa11a.html](https://jmlr.org/papers/v12/pedregosa11a.html)
8. S. Kaufman, S. Rosset, C. Perlich and O. Stitelman. Leakage in data mining: formulation, detection, and avoidance. *ACM Transactions on Knowledge Discovery from Data*, 6(4), 2012. [doi.org/10.1145/2382577.2382579](https://doi.org/10.1145/2382577.2382579)
9. Spotify. *Spotify Developer Terms*. Last updated 8 December 2026. [developer.spotify.com/terms](https://developer.spotify.com/terms)
