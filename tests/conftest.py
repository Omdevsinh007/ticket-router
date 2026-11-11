from pathlib import Path

import pandas as pd
import pytest

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def sample_csv() -> Path:
    """30 hand-written raw tickets: 3 queues x 10, 2 German rows, 1 empty body."""
    return FIXTURES / "tickets_sample.csv"


@pytest.fixture
def extra_csv() -> Path:
    """3 extra raw tickets; one duplicates a body of sample_csv in a different case."""
    return FIXTURES / "tickets_sample_extra.csv"


@pytest.fixture
def sample_df(sample_csv) -> pd.DataFrame:
    return pd.read_csv(sample_csv, dtype=str, keep_default_na=False)
