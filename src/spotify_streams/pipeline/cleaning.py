"""Stage 2: clean the raw table and record the effect of every step."""

from dataclasses import dataclass, field

import pandas as pd

from spotify_streams.data import ARTISTS, COMMA_COLUMNS, TARGET, TITLE


@dataclass
class CleaningLog:
    """Collects one line per cleaning step."""

    steps: list[dict[str, object]] = field(default_factory=list)

    def add(self, step: str, data: pd.DataFrame, changed: int, reason: str) -> None:
        """Record a step.

        Args:
            step: What was done.
            data: Table after the step.
            changed: Number of values or rows affected.
            reason: Why it was done.
        """
        self.steps.append(
            {
                "step": step,
                "changed": int(changed),
                "rows_after": len(data),
                "missing_after": int(data.isna().sum().sum()),
                "reason": reason,
            }
        )

    def table(self) -> pd.DataFrame:
        """Return the log as a table."""
        return pd.DataFrame(self.steps)


def clean_songs(
    raw: pd.DataFrame, minimum_streams: float
) -> tuple[pd.DataFrame, CleaningLog]:
    """Clean the dataset without learning anything from it.

    Missing keys and Shazam values stay missing here. They are filled later,
    inside the model pipeline, so that nothing is learned from held-out songs.

    Args:
        raw: Table returned by `spotify_streams.data.load_raw`.
        minimum_streams: Smallest plausible stream count.

    Returns:
        The cleaned table, which keeps the original row labels, and the log.
    """
    log = CleaningLog()
    data = raw.copy()
    log.add("Load the file", data, 0, "Starting point")

    streams = pd.to_numeric(data[TARGET], errors="coerce")
    invalid = streams.isna()
    data[TARGET] = streams
    data = data[~invalid]
    log.add(
        "Remove rows without a numeric stream count",
        data,
        invalid.sum(),
        "The target cannot be guessed",
    )

    changed = 0
    for column in COMMA_COLUMNS:
        text = data[column].astype("string")
        changed += int(text.str.contains(",").sum())
        data[column] = pd.to_numeric(text.str.replace(",", "")).astype(float)
    log.add(
        "Turn text such as '1,281' into numbers",
        data,
        changed,
        "Commas made pandas read numbers as text",
    )

    implausible = data[TARGET] < minimum_streams
    data = data[~implausible]
    log.add(
        "Remove implausible stream counts",
        data,
        implausible.sum(),
        "Far too low for a list of most-streamed songs",
    )

    # Ordered by playlists, not by streams, so the target does not guide the choice.
    ordered = data.sort_values("in_spotify_playlists", ascending=False, kind="stable")
    repeated = ordered.duplicated([TITLE, ARTISTS]).reindex(data.index)
    data = data[~repeated]
    log.add(
        "Keep one entry per song",
        data,
        repeated.sum(),
        "Copies would count twice; the one on more playlists is kept",
    )
    return data, log
