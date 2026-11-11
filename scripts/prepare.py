"""Clean + split the raw CSVs into ``data/processed/tickets.pkl``.

Usage: ``uv run python scripts/prepare.py``
"""

from ticket_router.config import get_settings
from ticket_router.data.preprocess import prepare


def main() -> None:
    settings = get_settings()
    df = prepare(settings)
    counts = df["split"].value_counts().to_dict()
    print(f"wrote {settings.processed_path}: {len(df)} rows {counts}")


if __name__ == "__main__":
    main()
