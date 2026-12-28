# 2. Exploratory analysis

> This report describes all 952 songs, as the original project did. The course repeats the analysis with **training songs only**, on a log scale and with rank correlations. Its findings agree: playlists lead, age matters and audio adds little. See the [EDA lesson](../../course/lessons/03-eda.md).

The [exploration notebook](../../notebooks/01-exploration.ipynb) contains the code behind this report.

## The target is very uneven

![Histogram of streams. Most songs are below 500 million, with a long tail to 3.7 billion.](../../figures/stream_distribution.png)

The median song has 291 million streams, the mean is 514 million and the maximum is 3.7 billion. A few very large hits therefore have a strong influence on any model that minimises squared error.

The songs are also mostly recent: 733 of 952 were released in 2020 or later.

## Popularity features matter, audio features barely do

![Correlation of each numeric column with streams.](../../figures/correlations_with_streams.png)

- **Playlists** have the strongest link, led by Spotify (0.79) and Apple Music (0.77).
- **Charts** have a weaker link, from 0.23 to 0.32. Shazam has none (-0.01).
- **Release year** is negative (-0.23). A likely reason is that older songs have had more time to collect streams, and only lasting hits from earlier years are in the list.
- **Audio features** are close to zero. The strongest are danceability and speechiness, both at -0.11.

![Streams against Spotify playlists, both on log scales.](../../figures/playlists_vs_streams.png)

## Playlist counts overlap

![Correlations between popularity features.](../../figures/popularity_heatmap.png)

Spotify and Deezer playlist counts have a correlation of 0.83. When features overlap this much, a linear model can share weight between them in many ways, so its individual weights should not be read as importance.

## Corrections to the original analysis

The March 2024 analysis had problems that change some of its statements.

**Popular songs were dropped by accident.** Values such as "1,281" were read as missing in the correlation step. Together with blank Shazam values, this removed 123 of 952 songs. The removed songs average 1.46 billion streams, compared with 374 million for the rest.

| Correlation with streams | Original, 829 songs | All 952 songs |
|---|---|---|
| Spotify playlists | 0.77 | 0.79 |
| Apple Music playlists | 0.66 | 0.77 |
| Deezer playlists | 0.72 | 0.60 |
| Shazam charts | 0.06 | -0.01 |

This affected the analysis only. The commas were handled correctly before modelling.

**Some statements in the original report were too strong.**

- It called keys A and C# notable. Their p-values were 0.096 and 0.062, above the usual limit of 0.05.
- It said all popularity features had a meaningful link with streams. The Shazam p-value was 0.09.
- It named the test a "T-statistic analysis". The code calculates Pearson correlations and their p-values.
