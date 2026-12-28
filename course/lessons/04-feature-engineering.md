# 4. Feature engineering

**Notebook:** [04-features.ipynb](../notebooks/04-features.ipynb)

## Learning objectives

After this lesson you can:

- turn findings into new features
- test whether a feature adds information
- accept when an idea does not work

## Key concepts

- **Feature engineering:** creating useful inputs from existing columns.
- **Linear model:** adds up weighted features. It needs help to see curves.
- **Tree model:** asks a series of yes-or-no questions. It can find curves itself.

## Steps

### 1. Turn findings into ideas

| Group | Features | Idea |
|---|---|---|
| Log of playlist counts | three logs | Straighten the link seen in stage 3 |
| Song age | log of days since release | Older songs had more time |
| Playlist mix | share of Apple Music and Deezer | Where a song is popular may matter |
| Number of charts entered | 0 to 4 | Being in several charts shows broad appeal |
| Collaboration | more than one artist | Several fan bases |
| Release timing | Friday release, month | Friday is a common release day |
| Mood | valence × energy | Happy and energetic together |

The date of the snapshot is unknown, so age is measured up to the dataset's publication on 26 August 2023. A different date would shift all ages but keep their order.

### 2. Keep each row separate

Each new value uses only its own row. A feature such as "average streams of this artist" would be dangerous, because it contains the target of other songs and can leak it.

### 3. Test every group

We add one group at a time to the raw features and compare the cross-validated error on the same 15 folds.

![Reduction in error for each feature group, for ridge regression and random forest.](../../figures/course/04-feature-gains.png)

- **Song age** helps both models. The random forest improved in 14 of 15 folds.
- **Logs** and **playlist mix** help ridge regression a lot and the random forest hardly at all.
- **Number of charts** helps slightly.
- **Collaboration, release timing and mood** do not help. We drop them.

The rule was fixed in advance: keep a group if it lowers the average error of the two models by at least 0.001.

### 4. See what each kind of information explains

![R² of a random forest with different kinds of features.](../../figures/course/04-feature-scenarios.png)

| Features | R² (random forest, log scale) |
|---|---|
| All kept features | 0.80 |
| Playlists and charts only | 0.73 |
| Without playlists and charts | 0.51 |
| Audio, key and mode only | -0.07 |

Sound alone is no better than a constant guess. Without playlists and charts, the model still explains about half of the variation, mostly because of song age.

## Why we did it this way

- **Two test models.** A feature can help one kind of model and be useless for another.
- **Error instead of p-values.** We care about better predictions on new songs, so we measure exactly that.

## Common mistakes

- Building features from the target, or from other rows' targets.
- Keeping a feature because it sounds clever.
- Testing a feature on the same songs used for training.

## Takeaways

- The best features came from questions in the EDA.
- Simple features (age and logs) beat clever ones (mood).
- Reporting ideas that failed saves others time.

## Practice questions

1. Why does taking the log of playlist counts not help the random forest?
2. Why is "average streams of the artist's other songs" risky?
3. How could you test whether the assumed snapshot date matters?

<details><summary>Suggested answers</summary>

1. A tree only asks whether a value is above or below a limit. The log keeps the order, so the same questions are possible.
2. It is built from the target. If the other songs are in the test set, their answers leak into training. For new artists the value would not exist at all.
3. Change `reference_date` in `configs/course.toml`, run the stage again and compare the errors.

</details>

**Previous:** [3. Exploratory data analysis](03-eda.md) · **Next:** [5. Preprocessing and feature selection](05-preprocessing.md)
