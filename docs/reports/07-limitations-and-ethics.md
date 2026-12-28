# 7. Limitations and ethics

## What the results do not show

- **They do not predict future hits.** Playlist and chart counts appear to describe the same period as the streams. A real forecast would need values recorded before the streams happened.
- **They do not show causes.** Playlists may bring streams, but popular songs also get added to more playlists. The data cannot separate the two.
- **They do not cover ordinary songs.** Every song in the dataset was already popular.
- **They may not hold today.** The data is a snapshot from 2023.

## Weak points

- **Unknown origin.** The dataset does not document its collection method, and it contains visible errors. Others may be hidden.
- **Small sample.** The course's 206 test songs come from 65 lead artists, so its confidence intervals are wide. One random split can move a score a lot.
- **Weak on smaller songs.** The final model predicts the least-streamed quarter of test songs too high, by a factor of about 1.9 on average.
- **Related songs.** The course keeps each lead artist's songs together, but 61% of test songs still share some artist with training through collaborations. The original and corrected experiments keep only copies of a song together, or nothing.
- **Same data, second look.** Earlier versions of this project studied all songs. The course's plan was fixed in advance, but its test set is not completely unseen.
- **Limited tuning.** Each tuned model received 60 random settings. A wider search might improve them slightly.

## Ethics

- **Fairness.** Streams reflect marketing, language, region and platform decisions as well as listener taste. Using such a model to choose which artists to support would favour those who are already successful.
- **Privacy.** The dataset has no listener information. It names artists, but only with public facts about their songs.
- **Permission.** The dataset licence and Spotify's rules leave open questions, described in the [data report](01-data-and-licensing.md#licensing-and-terms).

## Next steps

1. Collect dated data from a source with clear permission, and predict later streams from earlier information.
2. Include ordinary songs, not only hits.
3. Study why some songs on many playlists have few streams.
4. Separate collaborating artists more strictly, if more data allows it.
