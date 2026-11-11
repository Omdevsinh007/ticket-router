"""Load raw ticket CSVs, validate them and return one clean, deduplicated DataFrame."""

from collections.abc import Sequence
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

REQUIRED_COLUMNS = ("subject", "body", "answer", "queue", "priority", "type", "language")
OUTPUT_COLUMNS = ["ticket_id", "subject", "body", "answer", "queue", "priority", "type"]


class DataValidationError(ValueError):
    """Raised when a raw file does not match the expected schema."""


def _read(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise DataValidationError(f"{path}: missing required columns {missing}")
    return df[list(REQUIRED_COLUMNS)]


def load_tickets(
    paths: Sequence[Path],
    language: str = "en",
    sample_size: int | None = None,
    random_state: int = 42,
) -> pd.DataFrame:
    """Concatenate ``paths`` (in order), keep ``language`` rows with a body and labels,
    drop duplicate bodies (case-insensitive, first wins) and optionally take a stratified sample.

    ``ticket_id`` is the row position in the concatenated raw data, so it is stable across runs.
    """
    df = pd.concat([_read(Path(p)) for p in paths], ignore_index=True)
    df.insert(0, "ticket_id", df.index.astype(int))

    for col in ("subject", "body", "answer", "queue", "priority", "type"):
        df[col] = df[col].str.strip()

    keep = (df["language"] == language) & (df["body"] != "")
    keep &= (df["queue"] != "") & (df["priority"] != "")
    df = df[keep]
    df = df[~df["body"].str.lower().duplicated(keep="first")]

    if sample_size is not None and sample_size < len(df):
        df, _ = train_test_split(
            df, train_size=sample_size, stratify=df["queue"], random_state=random_state
        )

    return df.sort_values("ticket_id")[OUTPUT_COLUMNS].reset_index(drop=True)
