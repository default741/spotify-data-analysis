"""Stage 4: build features row by row, without learning from other songs."""

import numpy as np
import pandas as pd

from spotify_streams.features import AUDIO, CHARTS, PLAYLISTS

CATEGORICAL = ["key", "mode"]
RELEASE = ["artist_count", "released_year", "released_month", "released_day"]
RAW_NUMERIC = [*PLAYLISTS, *CHARTS, *RELEASE, "bpm", *AUDIO]
RAW = [*RAW_NUMERIC, *CATEGORICAL]

ENGINEERED: dict[str, list[str]] = {
    "log_playlists": [f"log_{name}" for name in PLAYLISTS],
    "song_age": ["log_age_days"],
    "playlist_mix": ["apple_share", "deezer_share"],
    "chart_presence": ["charts_entered"],
    "collaboration": ["is_collaboration"],
    "release_timing": ["friday_release", "month_sin", "month_cos"],
    "mood": ["valence_x_energy"],
}
POPULARITY = {
    *PLAYLISTS,
    *CHARTS,
    *ENGINEERED["log_playlists"],
    *ENGINEERED["playlist_mix"],
    *ENGINEERED["chart_presence"],
}


def add_features(songs: pd.DataFrame, reference_date: str) -> pd.DataFrame:
    """Add every engineered feature.

    Each value depends only on its own row, so this step is safe before splitting.

    Args:
        songs: Cleaned table.
        reference_date: Date used to calculate the age of a song.

    Returns:
        A copy with the raw and engineered features.
    """
    data = songs.copy()
    for name in PLAYLISTS:
        data[f"log_{name}"] = np.log1p(data[name])

    released = pd.to_datetime(
        {
            "year": data["released_year"],
            "month": data["released_month"],
            "day": data["released_day"],
        }
    )
    age = (pd.Timestamp(reference_date) - released).dt.days
    data["log_age_days"] = np.log1p(age)

    total = data[PLAYLISTS].sum(axis=1)
    data["apple_share"] = data["in_apple_playlists"] / total
    data["deezer_share"] = data["in_deezer_playlists"] / total
    data["charts_entered"] = (data[CHARTS] > 0).sum(axis=1)
    data["is_collaboration"] = (data["artist_count"] > 1).astype(int)
    data["friday_release"] = (released.dt.dayofweek == 4).astype(int)
    # Sine and cosine place December next to January.
    angle = 2 * np.pi * data["released_month"] / 12
    data["month_sin"], data["month_cos"] = np.sin(angle), np.cos(angle)
    data["valence_x_energy"] = data["valence_%"] * data["energy_%"] / 100
    return data


def feature_names(groups: list[str]) -> list[str]:
    """Return the raw features plus the chosen engineered groups."""
    return [*RAW, *(name for group in groups for name in ENGINEERED[group])]
