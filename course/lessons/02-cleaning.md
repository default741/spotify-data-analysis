# 2. Cleaning and processing

**Notebook:** [02-cleaning.ipynb](../notebooks/02-cleaning.ipynb)

## Learning objectives

After this lesson you can:

- find and repair wrong types, missing values, duplicates and outliers
- measure the effect of every cleaning step
- set a test set aside and plan cross-validation

## Key concepts

- **Data type:** whether a column holds numbers or text.
- **Missing value:** an empty cell. *Why* it is empty matters.
- **Outlier:** a value far from the others. It can be an error or a real extreme.
- **Test set:** songs that are locked away until the final evaluation.
- **Data leakage:** information from held-out songs reaching the model.

## Steps

### 1. Repair the file

| Step | Values or rows changed | Songs left |
|---|---|---|
| Load the file | – | 953 |
| Remove the row whose stream count is text | 1 | 952 |
| Turn text such as "1,281" into numbers | 86 | 952 |
| Remove a song with 2,762 streams | 1 | 951 |
| Keep one entry per song | 4 | 947 |

### 2. Study the missing values

Two columns still have gaps: Shazam (50 songs) and key (94 songs).

**Shazam.** The original project assumed that a blank means "not in the chart". But 341 songs already have a recorded 0, and the two groups look very different:

![Median Spotify playlists by Shazam value. Songs with a blank are on far more playlists.](../../figures/course/02-shazam-blanks.png)

Songs with a blank are very popular, so a blank probably means "value not recorded".

**Key.** No song is listed in C, and Spotify's documentation [encodes C as 0](https://developer.spotify.com/documentation/web-api/reference/get-audio-features). The zeros were probably lost. We can't prove this, so "missing" becomes its own category.

We don't fill any gaps yet. That happens in stage 5, inside the training folds.

### 3. Lock away the test set

We draw lead artists at random until at least 20% of the songs are reached. All songs by a lead artist stay together.

| | Songs | Lead artists |
|---|---|---|
| Training | 741 | 393 |
| Test | 206 | 65 |

Featured guests can still appear on both sides: 61% of test songs share at least one artist with training. Collaborations connect so many artists that a perfect separation would not leave a fair split.

### 4. Plan the cross-validation

We need to make many decisions without using the test set. **Cross-validation** does this with the training songs alone:

1. Divide the training songs into five parts, called folds.
2. Learn from four folds and check the result on the fifth.
3. Repeat until every fold has been used for checking once.

![Five rounds of cross-validation. The test set is never used.](../../figures/course/02-validation-plan.png)

We repeat this three times with new folds, so every model gets 15 scores. Lead artists stay together here too. Stage 6 explains the method in detail.

## Why we did it this way

- **Remove or keep an outlier?** A song with 3 billion streams is real, so it stays. A song with 2,762 streams in a list of most-streamed songs is not believable, so it goes.
- **Which duplicate stays?** The entry on more playlists. We did not look at the streams, because the target should not guide cleaning.
- **Why split so early?** Every chart and decision after this point could otherwise be influenced by the test songs.

## Common mistakes

- Filling every gap with 0 without asking why the value is missing.
- Calculating a mean from all songs and using it to fill gaps. That leaks test information.
- Splitting at random when rows belong together, such as songs by one artist.
- Removing real extremes because they make the model look worse.

## Takeaways

- Log every step and how many rows it changed.
- A missing value is a clue, not only a nuisance.
- Split first, then explore.

## Practice questions

1. How do we know that blank Shazam values are not zeros?
2. Why is the text in the `streams` column removed instead of filled?
3. The same song appears twice, once in training and once in the test set. What happens to the test score?

<details><summary>Suggested answers</summary>

1. Songs with a blank are on about 10,200 Spotify playlists (median), and songs with a recorded 0 on about 1,500. The two groups are clearly different.
2. Streams are the target. Teaching the model an invented answer would be wrong.
3. It looks too good, because the model has already seen the answer.

</details>

**Previous:** [1. Data gathering](01-data-gathering.md) · **Next:** [3. Exploratory data analysis](03-eda.md)
