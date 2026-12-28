# 1. Data gathering

*This stage has no notebook. Its job is to understand the data before touching it.*

## Learning objectives

After this lesson you can:

- describe where a dataset comes from and what each column means
- separate known facts from guesses
- check whether you may use and share a dataset

## Key concepts

- **Provenance:** the history of a dataset: who made it, how and when.
- **Snapshot:** data that shows one moment, not changes over time.
- **Selection bias:** a dataset that leaves out part of the world in a systematic way.

## Steps

### 1. Find the source

| Question | Answer |
|---|---|
| Name | Most Streamed Spotify Songs 2023 |
| Author | Nidula Elgiriyewithana |
| Published | 26 August 2023 on [Kaggle](https://www.kaggle.com/datasets/nelgiriyewithana/top-spotify-songs-2023) |
| Size | 953 songs, 24 columns |
| Stated sources | "Multiple data sources" |
| Collection method | **Unknown** |
| Collection date | **Unknown.** The newest song was released on 14 July 2023, so it was probably that summer. |
| How songs were chosen | **Unknown.** The page only calls them the most famous songs of 2023 as listed on Spotify. |

### 2. Understand the columns

| Group | Columns | Notes |
|---|---|---|
| Identity | track name, artist names | Several artists are separated by commas |
| Release | year, month, day, number of artists | 64 songs are dated 1 January, which may be a placeholder |
| Playlists | Spotify, Apple Music, Deezer | Number of playlists that contain the song |
| Charts | Spotify, Apple Music, Deezer, Shazam | **Unclear** whether a value is a rank or a count |
| Audio | tempo, key, mode and seven scores from 0 to 100 | The names match audio features published by Spotify |
| Target | streams | Total streams on Spotify |

### 3. Ask what is missing

- **Time.** Playlist counts and streams appear to come from the same period. We can explain popularity, but we can't test a forecast.
- **Ordinary songs.** Only popular songs are listed. Nothing here applies to a typical song.
- **Marketing, region and language.** They probably matter, but they are not in the data.

### 4. Check whether you may use it

These points were checked on 28 December 2026. They are not legal advice.

- Kaggle lists the licence as "Other (specified in description)", but the description contains no terms. This project therefore doesn't share the file. You download it yourself.
- Spotify's [Developer Terms](https://developer.spotify.com/terms) ban training machine learning models on Spotify content. Its [Developer Policy](https://developer.spotify.com/policy), effective 7 January 2027, also bans analysing it.
- This project never used Spotify's platform, so it is unclear whether those rules apply to this file. Use it for private study, and get advice before doing more.

### 5. Download and verify

```bash
uv run spotify-streams download
```

The command compares the file's checksum, a kind of fingerprint, with the version used here. If the file ever changes, you will know.

## Why we did it this way

We wrote "unknown" wherever the source is silent. A guess that looks like a fact can mislead every later stage.

## Common mistakes

- Starting to model before reading the dataset's description.
- Assuming that a public file is free to use and share.
- Filling gaps in the documentation with guesses.

## Takeaways

- Know the source, the date and the selection of your data.
- The data limits the questions you can answer. Ours can't support forecasts.

## Practice questions

1. Why can't we use this data to predict next year's hits?
2. Name one group of songs that is missing, and explain how this could mislead someone.
3. What would you ask the dataset's author first?

<details><summary>Suggested answers</summary>

1. Playlist counts and streams appear to come from the same time. A forecast needs information recorded before the streams happened.
2. Unpopular songs. Someone could conclude that being on 1,000 playlists guarantees millions of streams, although songs where this failed were never listed.
3. How and when the values were collected, and under which licence.

</details>

**Next:** [2. Cleaning and processing](02-cleaning.md)
