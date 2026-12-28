"""Summarise the dataset and the problems found in it."""

from typing import Any

import pandas as pd
from scipy.stats import pearsonr

from spotify_streams.data import (
    ARTISTS,
    COMMA_COLUMNS,
    TARGET,
    TITLE,
    clean,
    song_groups,
)
from spotify_streams.features import AUDIO, CHARTS, PLAYLISTS, impute_key_by_artist

NUMERIC = [
    *PLAYLISTS,
    *CHARTS,
    *AUDIO,
    "bpm",
    "artist_count",
    "released_year",
    "released_month",
    "released_day",
]
# How the wrongly decoded character U+FFFD appears in the published file.
GARBLED = "\u00ef\u00bf\u00bd"


def correlations(data: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Return the Pearson correlation of every numeric column with streams."""
    results = {}
    for column in NUMERIC:
        test = pearsonr(data[column], data[TARGET])
        results[column] = {"r": float(test.statistic), "p": float(test.pvalue)}
    return results


def summarise(raw: pd.DataFrame) -> dict[str, Any]:
    """Collect every dataset figure quoted in the documents.

    Args:
        raw: Table returned by `spotify_streams.data.load_raw`.

    Returns:
        Counts, target statistics and correlations.
    """
    data = clean(raw)
    # The original analysis turned "1,281" and blanks into missing values.
    numeric = raw[list(COMMA_COLUMNS)].apply(pd.to_numeric, errors="coerce")
    has_streams = pd.to_numeric(raw[TARGET], errors="coerce").notna()
    kept = numeric[has_streams].notna().all(axis=1).to_numpy()
    missing_key = data["key"].isna()
    streams = data[TARGET]
    text = raw[TITLE] + raw[ARTISTS]
    return {
        "raw_rows": len(raw),
        "raw_columns": raw.shape[1],
        "clean_rows": len(data),
        "missing_shazam": int(raw["in_shazam_charts"].isna().sum()),
        "missing_key": int(missing_key.sum()),
        "keys_present": sorted(data["key"].dropna().unique()),
        "original_key_fill": impute_key_by_artist(data)[missing_key]
        .value_counts()
        .to_dict(),
        "songs_listed_twice": int((song_groups(data).value_counts() == 2).sum()),
        "garbled_rows": int(text.str.contains(GARBLED).sum()),
        "streams": {
            "min": float(streams.min()),
            "second_min": float(streams.nsmallest(2).iloc[-1]),
            "median": float(streams.median()),
            "mean": float(streams.mean()),
            "max": float(streams.max()),
            "sd": float(streams.std()),
            "skew": float(streams.skew()),
        },
        "released_2020_or_later": int((data["released_year"] >= 2020).sum()),
        "original_correlation_rows": int(kept.sum()),
        "mean_streams_kept": float(streams[kept].mean()),
        "mean_streams_dropped": float(streams[~kept].mean()),
        "correlations": correlations(data),
        "original_correlations": correlations(data[kept]),
    }
