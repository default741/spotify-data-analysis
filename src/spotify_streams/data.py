"""Download, verify, load and clean the Kaggle dataset."""

import hashlib
import io
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

DATASET_URL = (
    "https://www.kaggle.com/api/v1/datasets/download/"
    "nelgiriyewithana/top-spotify-songs-2023"
)
DATASET_FILE = "spotify-2023.csv"
DATASET_SHA256 = "26fd1292465877c24a9f5bfc6bf933c0715356a9c7d3197f2c4bc8b1a668a215"

TARGET = "streams"
TITLE = "track_name"
ARTISTS = "artist(s)_name"
# These columns hold numbers such as "1,281", so pandas reads them as text.
COMMA_COLUMNS = ("in_deezer_playlists", "in_shazam_charts")


def sha256(content: bytes) -> str:
    """Return the SHA-256 checksum of some bytes."""
    return hashlib.sha256(content).hexdigest()


def download(destination: str | Path, timeout: float = 60) -> Path:
    """Download the dataset from Kaggle and check it is the expected version.

    Args:
        destination: Where to write the CSV file.
        timeout: Seconds to wait for Kaggle.

    Returns:
        The path of the written file.

    Raises:
        RuntimeError: If the download fails or its content has changed.
    """
    destination = Path(destination)
    try:
        with urllib.request.urlopen(DATASET_URL, timeout=timeout) as response:
            archive = zipfile.ZipFile(io.BytesIO(response.read()))
        content = archive.read(DATASET_FILE)
    except (urllib.error.URLError, zipfile.BadZipFile, KeyError, OSError) as error:
        raise RuntimeError(
            f"Could not download the dataset ({error}). "
            "Follow the manual steps in data/README.md."
        ) from error
    if sha256(content) != DATASET_SHA256:
        raise RuntimeError("The Kaggle file differs from the version studied here.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(content)
    return destination


def load_raw(path: str | Path, verify: bool = True) -> pd.DataFrame:
    """Load the CSV file exactly as published.

    Args:
        path: Location of the CSV file.
        verify: Whether to require the checksum of the version studied here.

    Returns:
        The raw table, one row per song.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the checksum does not match.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found. Run `uv run spotify-streams download` first."
        )
    content = path.read_bytes()
    if verify and sha256(content) != DATASET_SHA256:
        raise ValueError(f"{path} is not the dataset version studied here.")
    return pd.read_csv(io.BytesIO(content), encoding="ISO-8859-1")


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Apply the cleaning steps shared by both experiments.

    Rows without a numeric stream count are dropped, thousands separators are
    removed, and a missing Shazam value is read as "not in the charts".

    Args:
        raw: Table returned by `load_raw`.

    Returns:
        A cleaned copy with a fresh index. Missing keys are left missing.
    """
    data = raw.copy()
    data[TARGET] = pd.to_numeric(data[TARGET], errors="coerce")
    data = data[data[TARGET].notna()].reset_index(drop=True)
    for column in COMMA_COLUMNS:
        text = data[column].fillna("0").astype(str).str.replace(",", "")
        data[column] = pd.to_numeric(text)
    return data


def song_groups(data: pd.DataFrame) -> pd.Series:
    """Label songs so that repeated entries share one group.

    Args:
        data: Cleaned table with title and artist columns.

    Returns:
        One integer label per row; equal labels mean the same song.
    """
    return data.groupby([TITLE, ARTISTS], sort=False).ngroup()
