"""Set the test songs aside and create the cross-validation folds."""

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from spotify_streams.data import ARTISTS

Folds = list[tuple[np.ndarray, np.ndarray]]


def lead_artist(songs: pd.DataFrame) -> pd.Series:
    """Return the first listed artist of every song."""
    return songs[ARTISTS].str.split(", ").str[0]


def split_songs(
    songs: pd.DataFrame, test_ratio: float, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split the songs so that no lead artist is on both sides.

    Artists are drawn at random until the test set holds enough songs. Drawing a
    fixed share of artists instead would make the test size depend on whether the
    few artists with many songs are drawn.

    Args:
        songs: Cleaned table.
        test_ratio: Smallest share of songs to set aside.
        seed: Seed of the random order.

    Returns:
        Training songs and test songs.
    """
    artists = lead_artist(songs)
    order = np.random.default_rng(seed).permutation(artists.unique())
    reached = artists.value_counts()[order].cumsum()
    drawn = reached.index[: int((reached < test_ratio * len(songs)).sum()) + 1]
    is_test = artists.isin(drawn)
    return songs[~is_test], songs[is_test]


def make_folds(groups: pd.Series, folds: int, repeats: int, seed: int) -> Folds:
    """Create repeated cross-validation folds that keep groups together.

    Args:
        groups: Lead artist of every training song.
        folds: Number of folds.
        repeats: How often to reshuffle and split again.
        seed: Seed of the first repeat.

    Returns:
        Pairs of training and validation positions.
    """
    result: Folds = []
    placeholder = np.zeros(len(groups))
    for repeat in range(repeats):
        splitter = GroupKFold(folds, shuffle=True, random_state=seed + repeat)
        result.extend(splitter.split(placeholder, groups=groups))
    return result


def artist_overlap(train: pd.DataFrame, test: pd.DataFrame) -> float:
    """Return the share of test songs that share any artist with training."""
    known = set(train[ARTISTS].str.split(", ").explode())
    shared = (
        test[ARTISTS].str.split(", ").map(lambda names: not known.isdisjoint(names))
    )
    return float(shared.mean())
