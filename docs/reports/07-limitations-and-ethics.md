# 7. Limitations and ethics

## What the results do not show

- **They do not predict future hits.** Playlist and chart counts appear to describe the same period as the streams. A real forecast would need values recorded before the streams happened.
- **They do not show causes.** Playlists may bring streams, but popular songs also get added to more playlists. The data cannot separate the two.
- **They do not cover ordinary songs.** Every song in the dataset was already popular.
- **They may not hold today.** The data is a snapshot from 2023.

## Weak points

- **Unknown origin.** The dataset does not document its collection method, and it contains visible errors. Others may be hidden.
- **Small sample.** With 190 test songs, one random split can move the score a lot.
- **Uneven target.** Large hits dominate squared error. Modelling the logarithm of streams would treat songs more equally, but would answer a slightly different question.
- **Related songs.** Different songs by one artist can be in both training and test data. Only copies of the same song are kept together.
- **Same data, second look.** The corrected experiment was designed after the original data had been studied. Its settings were fixed in advance, but it is not a fully independent test.
- **Limited tuning.** Only the neural network's settings were searched, and only briefly.

## Ethics

- **Fairness.** Streams reflect marketing, language, region and platform decisions as well as listener taste. Using such a model to choose which artists to support would favour those who are already successful.
- **Privacy.** The dataset has no listener information. It names artists, but only with public facts about their songs.
- **Permission.** The dataset licence and Spotify's rules leave open questions, described in the [data report](01-data-and-licensing.md#licensing-and-terms).

## Next steps

1. Collect dated data from a source with clear permission, and predict later streams from earlier information.
2. Compare models with and without popularity features, to see what audio and release details can explain alone.
3. Model the logarithm of streams.
4. Choose features together instead of one at a time.
5. Keep all songs of an artist on the same side of each split.
