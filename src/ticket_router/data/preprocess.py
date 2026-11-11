"""Text cleaning and the train/test split."""

import re

import pandas as pd
from sklearn.model_selection import train_test_split

from ticket_router.config import Settings
from ticket_router.data.load import load_tickets

_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
_URL = re.compile(r"(?:https?://|www\.)\S+")
_WS = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Lowercase, mask e-mails/URLs as ``<email>``/``<url>``, collapse whitespace. Idempotent."""
    text = _EMAIL.sub("<email>", text)
    text = _URL.sub("<url>", text)
    return _WS.sub(" ", text).strip().lower()


def build_text(subject: str, body: str) -> str:
    """Model input: cleaned ``subject + body`` (just the body when the subject is blank)."""
    subject = subject.strip()
    return clean_text(f"{subject}\n{body}" if subject else body)


def add_text_column(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["text"] = [build_text(s, b) for s, b in zip(out["subject"], out["body"], strict=True)]
    return out


def split_data(df: pd.DataFrame, test_size: float, random_state: int) -> pd.DataFrame:
    """Add a ``split`` column (``train``/``test``), stratified by ``queue``."""
    _, test_idx = train_test_split(
        df.index, test_size=test_size, stratify=df["queue"], random_state=random_state
    )
    out = df.copy()
    out["split"] = "train"
    out.loc[test_idx, "split"] = "test"
    return out


def _prepare_params(settings: Settings) -> dict:
    return {
        "files": list(settings.hf_filenames),
        "revision": settings.hf_revision,
        "language": settings.language,
        "sample_size": settings.sample_size,
        "random_state": settings.random_state,
        "test_size": settings.test_size,
    }


def load_or_prepare(settings: Settings) -> pd.DataFrame:
    """Reuse the processed file only if it was built with the current settings."""
    if settings.processed_path.exists():
        df = pd.read_pickle(settings.processed_path)
        if df.attrs.get("prepare") == _prepare_params(settings):
            return df
    return prepare(settings)


def prepare(settings: Settings) -> pd.DataFrame:
    """Load raw CSVs, build text, split, and write ``settings.processed_path`` (pandas pickle)."""
    df = load_tickets(
        settings.raw_paths,
        language=settings.language,
        sample_size=settings.sample_size,
        random_state=settings.random_state,
    )
    df = split_data(add_text_column(df), settings.test_size, settings.random_state)
    df.attrs["prepare"] = _prepare_params(settings)
    settings.processed_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_pickle(settings.processed_path)
    return df
