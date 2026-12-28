"""Turn the cleaned table into model inputs."""

import statistics

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

from spotify_streams.data import ARTISTS, TARGET, TITLE

PLAYLISTS = ["in_spotify_playlists", "in_apple_playlists", "in_deezer_playlists"]
CHARTS = [
    "in_spotify_charts",
    "in_apple_charts",
    "in_deezer_charts",
    "in_shazam_charts",
]
AUDIO = [
    "danceability_%",
    "valence_%",
    "energy_%",
    "acousticness_%",
    "instrumentalness_%",
    "liveness_%",
    "speechiness_%",
]
LOG_FEATURES = [*PLAYLISTS, "all_playlists", "speechiness_%", "danceability_%"]
MISSING_KEY = "C_or_missing"

# Columns the original assignment removed after looking at the whole dataset.
ORIGINAL_DROPPED = [
    "valence_%",
    "energy_%",
    "acousticness_%",
    "released_month",
    "released_day",
    "bpm",
    "instrumentalness_%",
    "liveness_%",
]


class MinMaxScaler:
    """Rescale each column so that the fitted data spans 0 to 1."""

    def __init__(self) -> None:
        self.minimum: np.ndarray | float | None = None
        self.span: np.ndarray | float | None = None

    def fit(self, values: np.ndarray) -> "MinMaxScaler":
        """Learn the minimum and range of each column.

        Args:
            values: Training values only, so nothing leaks from other splits.

        Returns:
            The fitted scaler.
        """
        values = np.asarray(values, dtype=float)
        self.minimum = values.min(axis=0)
        span = values.max(axis=0) - self.minimum
        # A constant column carries no information; avoid dividing by zero.
        self.span = np.where(span == 0, 1.0, span)
        return self

    def transform(self, values: np.ndarray) -> np.ndarray:
        """Rescale values with the fitted minimum and range."""
        self._check_fitted()
        return (np.asarray(values, dtype=float) - self.minimum) / self.span

    def inverse_transform(self, values: np.ndarray) -> np.ndarray:
        """Convert scaled values back to the original units."""
        self._check_fitted()
        return np.asarray(values, dtype=float) * self.span + self.minimum

    def _check_fitted(self) -> None:
        if self.minimum is None:
            raise ValueError("Scaler not fitted. Call fit() first.")


def impute_key_by_artist(data: pd.DataFrame) -> pd.Series:
    """Fill missing keys the way the original assignment did.

    Each gap receives the most common key among the listed artists' other songs,
    or "NA" when there is none. Known quirks are kept on purpose: names are
    matched as regular expressions and as substrings, and a pass also fills every
    other gap belonging to the last listed artist.

    Args:
        data: Cleaned table.

    Returns:
        The completed key column.
    """
    data = data[[ARTISTS, "key"]].copy()
    for names in data.loc[data["key"].isna(), ARTISTS]:
        modes: list[str] = []
        for artist in names.split(", "):
            songs = data[data[ARTISTS].str.contains(artist)]
            modes.extend(songs["key"].dropna().mode())
        gaps = songs.index[songs["key"].isna()]
        data.loc[gaps, "key"] = statistics.mode(modes) if modes else "NA"
    return data["key"]


def _add_shared_features(data: pd.DataFrame) -> pd.DataFrame:
    """Add the release flag, playlist total and log features."""
    data["new_releases_2010"] = (data["released_year"] > 2010).astype(int)
    data["all_playlists"] = data[PLAYLISTS].sum(axis=1)
    for column in LOG_FEATURES:
        data[f"log_{column}"] = np.log(data[column] + 1)
    return data


def build_original_features(data: pd.DataFrame) -> pd.DataFrame:
    """Rebuild the processed table of the original assignment.

    Args:
        data: Cleaned table.

    Returns:
        All processed columns, including the target, in the original order.
    """
    data = data.assign(key=impute_key_by_artist(data))
    data = data.drop(columns=[TITLE, ARTISTS])
    data = pd.get_dummies(data, columns=["key", "mode"], dtype=int)
    return _add_shared_features(data)


def build_corrected_features(data: pd.DataFrame) -> pd.DataFrame:
    """Build candidate features without imputed keys or redundant columns.

    A missing key becomes its own category, because the dataset contains no song
    in C and Spotify encodes C as 0. One level of each category is dropped, and
    the raw playlist total is removed because it is the sum of three features.

    Args:
        data: Cleaned table.

    Returns:
        Candidate features, without the target.
    """
    data = data.drop(columns=[TITLE, ARTISTS, TARGET])
    data["key"] = data["key"].fillna(MISSING_KEY)
    data = pd.get_dummies(data, columns=["key", "mode"], dtype=int)
    data = data.drop(columns=[f"key_{MISSING_KEY}", "mode_Minor"])
    return _add_shared_features(data).drop(columns="all_playlists")


def select_significant(
    features: pd.DataFrame, target: np.ndarray, level: float
) -> list[str]:
    """Keep columns whose Pearson correlation with the target is significant.

    Key and mode indicators are always kept, as in the original assignment.

    Args:
        features: Training rows only.
        target: Training target.
        level: Largest accepted p-value.

    Returns:
        Names of the selected columns.
    """
    selected = []
    for column in features:
        values = features[column].to_numpy(dtype=float)
        if column.startswith(("key_", "mode_")):
            selected.append(column)
        elif np.ptp(values) > 0 and pearsonr(values, target).pvalue < level:
            selected.append(column)
    return selected
