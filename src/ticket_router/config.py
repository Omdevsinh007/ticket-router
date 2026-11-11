"""Application settings, loaded from environment variables (prefix ``TR_``) and ``.env``."""

from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="TR_", env_file=".env", extra="ignore")

    # Data
    raw_dir: Path = Path("data/raw")
    processed_path: Path = Path("data/processed/tickets.parquet")
    models_dir: Path = Path("models")
    reports_dir: Path = Path("reports")
    hf_repo_id: str = "Tobi-Bueck/customer-support-tickets"
    hf_filenames: list[str] = [
        "aa_dataset-tickets-multi-lang-5-2-50-version.csv",
        "dataset-tickets-multi-lang-4-20k.csv",
    ]
    hf_revision: str = "ddf1c81a5475992c4fa6752bf1e8b4e31f07bbeb"
    language: str = "en"
    sample_size: int | None = None
    random_state: int = 42
    test_size: float = 0.2

    # Retrieval
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: SecretStr | None = None
    collection_name: str = "tickets"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384
    embedding_cache_dir: str | None = None

    # UI
    api_url: str = "http://localhost:8000"

    @property
    def raw_paths(self) -> list[Path]:
        return [self.raw_dir / name for name in self.hf_filenames]


@lru_cache
def get_settings() -> Settings:
    return Settings()
