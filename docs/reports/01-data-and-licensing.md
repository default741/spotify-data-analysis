# 1. Data and licensing

## Source

The data is [Most Streamed Spotify Songs 2023](https://doi.org/10.34740/KAGGLE/DSV/6367938), published on Kaggle by Nidula Elgiriyewithana on 26 August 2023. Kaggle still offers this version, and the file is identical to the one used in 2024.

The dataset page gives "multiple data sources" as its origin. It does not say how or exactly when the values were collected.

## Contents

The file has 953 rows and 24 columns. Each row is one song.

| Group | Columns |
|---|---|
| Identity | track name, artist names |
| Release | artist count, year, month, day |
| Playlists | number of Spotify, Apple Music and Deezer playlists with the song |
| Charts | presence in the Spotify, Apple Music, Deezer and Shazam charts |
| Audio | tempo, key, mode, danceability, valence, energy, acousticness, instrumentalness, liveness, speechiness |
| Target | total streams on Spotify |

## Quality problems

| Problem | Extent | Handling in the original and corrected experiments |
|---|---|---|
| Stream count replaced by text | 1 song | Removed, leaving 952 songs |
| Numbers with commas, such as "1,281" | Deezer playlists and Shazam charts | Commas removed |
| Missing Shazam value | 50 songs | Read as "not in the chart" (0) |
| Missing key | 95 songs | See below |
| Stream count of 2,762 | 1 song ("Que Vuelvas") | Kept in the original experiment, removed in the corrected one. The next lowest count is 1,365,184. |
| Song listed twice | 4 songs | Kept, but never split between training and test data in the corrected experiment |
| Garbled characters in names | 91 rows | Left alone, because names are not used as features |

### Changes in the course pipeline

- **Blank Shazam values** are no longer read as 0. Songs with a blank are on a median of about 10,200 Spotify playlists, and songs with a recorded 0 on about 1,500. The blank more likely means "not recorded".
- **Repeated songs** are reduced to the entry on more playlists.
- **The song with 2,762 streams** is removed.

This leaves 947 songs. In addition, 64 songs are dated 1 January, which may be a placeholder. They were kept. The [cleaning lesson](../../course/lessons/02-cleaning.md) shows every step.

### The missing keys are probably C

Eleven of the twelve musical keys appear in the data. C never does, while 95 songs have no key.

![Songs per key. C has none, and 95 songs have a missing key.](../../figures/key_counts.png)

Spotify's documentation [encodes C as 0](https://developer.spotify.com/documentation/web-api/reference/get-audio-features) and uses -1 when no key is detected. A likely explanation is that 0 was treated as empty when the dataset was made. This is an inference: the dataset does not confirm it, and some songs may truly have no detected key.

## Licensing and terms

These points were checked on 28 December 2026. They are a summary, not legal advice.

- **Dataset licence.** Kaggle shows "Other (specified in description)", but the description gives no terms. Permission to redistribute the file is therefore unclear, and this repository does not include it.
- **Spotify Developer Terms.** The [terms](https://developer.spotify.com/terms), last updated on 8 December 2026, prohibit using Spotify content to train machine learning models.
- **Spotify Developer Policy.** The [policy](https://developer.spotify.com/policy) shown on that date takes effect on 7 January 2027. It also prohibits analysing Spotify content.
- **Do these rules apply here?** This project never used Spotify's API or a developer account. The rules address people who access Spotify's platform. However, some of the dataset's values probably came from it, so the position is unclear.

Anyone who wants to reuse this work, especially commercially, should ask the dataset author and seek proper advice.
