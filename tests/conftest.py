"""Shared fixtures. No test needs the Kaggle file unless marked otherwise."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def root() -> Path:
    return ROOT


@pytest.fixture
def raw_songs() -> pd.DataFrame:
    """Invented rows that imitate the quirks of the real file."""
    rng = np.random.RandomState(0)
    count = 40
    table = pd.DataFrame(
        {
            "track_name": [f"Song {i}" for i in range(count)],
            "artist(s)_name": [f"Artist {i % 7}" for i in range(count)],
            "artist_count": 1,
            "released_year": rng.randint(1990, 2024, count),
            "released_month": rng.randint(1, 13, count),
            "released_day": rng.randint(1, 29, count),
            "in_spotify_playlists": rng.randint(50, 9000, count),
            "in_spotify_charts": rng.randint(0, 100, count),
            "streams": [str(v) for v in rng.randint(10**7, 10**9, count)],
            "in_apple_playlists": rng.randint(0, 300, count),
            "in_apple_charts": rng.randint(0, 200, count),
            "in_deezer_playlists": [str(v) for v in rng.randint(0, 900, count)],
            "in_deezer_charts": rng.randint(0, 20, count),
            "in_shazam_charts": [str(v) for v in rng.randint(0, 900, count)],
            "bpm": rng.randint(60, 200, count),
            "key": rng.choice(["A", "B", "D"], count),
            "mode": rng.choice(["Major", "Minor"], count),
        }
    )
    for name in (
        "danceability",
        "valence",
        "energy",
        "acousticness",
        "instrumentalness",
        "liveness",
        "speechiness",
    ):
        table[f"{name}_%"] = rng.randint(0, 100, count)
    table = table.astype({"key": object})
    table.loc[0, "streams"] = "BPM110KeyA"
    table.loc[1, "in_deezer_playlists"] = "1,281"
    table.loc[2, "in_shazam_charts"] = np.nan
    table.loc[3, "key"] = np.nan
    table.loc[5, ["track_name", "artist(s)_name"]] = ["Song 4", "Artist 4"]
    return table
