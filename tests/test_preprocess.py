import pandas as pd

from ticket_router.data.load import load_tickets
from ticket_router.data.preprocess import add_text_column, build_text, clean_text, split_data


def test_clean_text_replaces_url_and_email():
    """T1.2: URLs and e-mail addresses become placeholder tokens."""
    out = clean_text("See https://status.example.com/x?a=1 or mail Dev.Team@example.co.uk now")
    assert out == "see <url> or mail <email> now"


def test_clean_text_collapses_whitespace():
    """T1.2: runs of spaces, tabs and newlines become one space; ends are stripped."""
    assert clean_text("  Hello \n\n\t World  ") == "hello world"


def test_clean_text_keeps_non_ascii():
    """T1.2: accented letters survive (only case changes)."""
    assert clean_text("Grüße Café") == "grüße café"


def test_clean_text_is_idempotent():
    """T1.2: cleaning twice gives the same result as cleaning once."""
    raw = "Mail ME at a@b.com, see www.example.com/page  NOW"
    once = clean_text(raw)
    assert clean_text(once) == once


def test_build_text_joins_subject_and_body():
    """T1.2: subject and body are joined and cleaned."""
    assert build_text("Login Error", "Cannot log in") == "login error cannot log in"


def test_build_text_empty_subject():
    """T1.2: empty subject gives exactly the cleaned body (no leading separator)."""
    assert build_text("", "  Cannot log in ") == clean_text("Cannot log in")
    assert build_text("   ", "Body") == "body"


def test_add_text_column(sample_csv):
    """T1.2: every row gets a non-empty cleaned text."""
    df = add_text_column(load_tickets([sample_csv]))
    assert "text" in df.columns
    assert (df["text"].str.len() > 0).all()


def test_split_is_stratified_and_deterministic(sample_csv):
    """T1.2: every queue is present in train and test; same seed gives the same split."""
    df = add_text_column(load_tickets([sample_csv]))
    a = split_data(df, test_size=0.2, random_state=42)
    b = split_data(df, test_size=0.2, random_state=42)
    assert set(a["split"]) == {"train", "test"}
    for part in ("train", "test"):
        assert a.loc[a["split"] == part, "queue"].nunique() == 3
    pd.testing.assert_series_equal(a["split"], b["split"])
    assert (a["split"] == "test").sum() == 6  # ceil(27 * 0.2)
