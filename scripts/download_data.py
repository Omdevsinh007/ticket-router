"""Download the pinned dataset CSVs from Hugging Face into ``data/raw/``.

Usage: ``uv run python scripts/download_data.py [--force]``
"""

import argparse
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download

from ticket_router.config import Settings, get_settings


def download(settings: Settings, force: bool = False) -> list[Path]:
    settings.raw_dir.mkdir(parents=True, exist_ok=True)
    for filename, target in zip(settings.hf_filenames, settings.raw_paths, strict=True):
        if target.exists() and not force:
            print(f"skip   {target} (exists, use --force to re-download)")
            continue
        cached = hf_hub_download(
            repo_id=settings.hf_repo_id,
            filename=filename,
            repo_type="dataset",
            revision=settings.hf_revision,
        )
        shutil.copyfile(cached, target)
        print(f"saved  {target}")
    return settings.raw_paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="re-download existing files")
    args = parser.parse_args()
    download(get_settings(), force=args.force)


if __name__ == "__main__":
    main()
