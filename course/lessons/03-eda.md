# 3. Exploratory data analysis

**Notebook:** [03-eda.ipynb](../notebooks/03-eda.ipynb)

## Learning objectives

After this lesson you can:

- turn vague curiosity into questions that a chart can answer
- choose a suitable scale for skewed data
- translate findings into modelling decisions

## Key concepts

- **Distribution:** how often each value occurs.
- **Skew:** a long tail on one side of a distribution.
- **Log scale:** a scale on which each step multiplies instead of adds.
- **Spearman correlation:** how closely two rankings agree, from -1 to 1.

## Steps

All charts use the 741 training songs only.

### Question 1: what does the target look like?

![Streams are strongly skewed. Their logarithm is much more balanced.](../../figures/course/03-target-scales.png)

The median song has 293 million streams, while the mean is 503 million. The top tenth of songs has 35% of all streams. Taking the logarithm changes the skew from 1.76 to -0.20.

**For modelling:** predict log10 of streams. An error of 0.30 then means being wrong by a factor of about 2, whether the song is small or huge.

### Question 2: which columns move with streams?

![Rank correlation of each raw feature with streams.](../../figures/course/03-rank-links.png)

Spotify playlists lead with 0.84. Release year is strongly negative at -0.69. Audio features are weak: none goes beyond 0.13 in either direction.

**For modelling:** expect popularity and age to matter, and audio to add little.

### Question 3: what shape does the link with playlists have?

![Streams against playlists on log scales, split by release date.](../../figures/course/03-playlists-and-age.png)

On log scales, the points form a rough band. On normal scales they would fan out.

**For modelling:** give linear models the logarithm of playlist counts.

### Question 4: does age matter?

![Median streams by release period.](../../figures/course/03-streams-by-release.png)

Songs from 2023 have a median of 114 million streams, and songs from the 2010s 957 million. Two effects probably mix here. Older songs had more time to collect streams, and only lasting hits from earlier years appear in the list.

**For modelling:** create a feature for the song's age.

### Question 5: do playlist counts repeat each other?

Yes. Their rank correlations with each other are high. The [notebook](../notebooks/03-eda.ipynb) shows the table.

**For modelling:** don't judge the importance of a single playlist column alone.

## Why we did it this way

- **Questions first.** A chart without a question is decoration.
- **Spearman instead of Pearson.** It works for curved links and is not dominated by a few hits.
- **Training songs only.** If the test songs shaped our ideas, the final score would be too optimistic.

## Common mistakes

- Reading correlation as cause. Playlists may bring streams, but popular songs are also added to more playlists.
- Trusting groups that are too small. Only 18 training songs are from the 2000s.
- Making many charts and drawing no conclusion.

## Takeaways

- Every finding should lead to a decision.
- Skewed targets often need a log scale.
- Popularity and age are the main signals in this dataset.

## Practice questions

1. Why is the mean of streams so much higher than the median?
2. Release year has a correlation of -0.69 with streams. Does this mean that music is getting less popular?
3. A model is wrong by 0.60 on the log10 scale. What does this mean in streams?

<details><summary>Suggested answers</summary>

1. A few songs with billions of streams pull the mean up. The median ignores how large they are.
2. No. New songs had less time to collect streams, and weak old songs are not in the list.
3. It is wrong by a factor of about 4, because 10 to the power of 0.60 is about 4.

</details>

**Previous:** [2. Cleaning and processing](02-cleaning.md) · **Next:** [4. Feature engineering](04-feature-engineering.md)
