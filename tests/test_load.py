import pandas as pd
import pytest

from ticket_router.data.load import DataValidationError, load_tickets

OUT_COLUMNS = ["ticket_id", "subject", "body", "answer", "queue", "priority", "type"]


def test_load_filters_language(sample_csv):
    """T1.1: keeps English rows with a body (30 - 2 German - 1 empty body = 27)."""
    df = load_tickets([sample_csv])
    assert len(df) == 27
    assert list(df.columns) == OUT_COLUMNS
    assert (df["body"].str.len() > 0).all()


def test_load_fills_missing_subject_with_empty_string(sample_csv):
    """T1.1: missing subjects become "" (not NaN)."""
    df = load_tickets([sample_csv])
    assert df["subject"].isna().sum() == 0
    assert (df["subject"] == "").sum() == 3


def test_load_dedupes_across_files(sample_csv, extra_csv):
    """T1.1: a body repeated in a later file (different case) is dropped; first one kept."""
    df = load_tickets([sample_csv, extra_csv])
    assert len(df) == 29
    dup = df[df["body"].str.lower().str.startswith("i was charged twice")]
    assert len(dup) == 1
    assert dup.iloc[0]["subject"] == "Charged twice"


def test_load_missing_column_raises(tmp_path):
    """T1.1: a file without a required column fails with a clear error."""
    bad = tmp_path / "bad.csv"
    pd.DataFrame({"subject": ["a"], "body": ["b"]}).to_csv(bad, index=False)
    with pytest.raises(DataValidationError, match="queue"):
        load_tickets([bad])


def test_ticket_id_is_stable(sample_csv, extra_csv):
    """T1.1: ticket_id is the row position after concatenation, unique and repeatable."""
    a = load_tickets([sample_csv, extra_csv])
    b = load_tickets([sample_csv, extra_csv])
    assert a["ticket_id"].is_unique
    assert a["ticket_id"].tolist() == b["ticket_id"].tolist()
    assert a["ticket_id"].iloc[0] == 0
    # first row of the extra file (dup) is dropped; the next one keeps its global position 31
    assert 31 in set(a["ticket_id"])


def test_sample_size_keeps_all_queues(sample_csv):
    """T1.1: stratified sampling keeps every queue."""
    df = load_tickets([sample_csv], sample_size=12)
    assert len(df) == 12
    assert set(df["queue"]) == {"Billing and Payments", "Technical Support", "Human Resources"}
