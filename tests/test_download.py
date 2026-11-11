from pathlib import Path

from scripts import download_data
from ticket_router.config import Settings


def _settings(tmp_path: Path) -> Settings:
    return Settings(_env_file=None, raw_dir=tmp_path / "raw")


def test_download_skips_existing(tmp_path, monkeypatch):
    """T0.2: existing raw files are not downloaded again without --force."""
    s = _settings(tmp_path)
    s.raw_dir.mkdir(parents=True)
    for p in s.raw_paths:
        p.write_text("x")
    calls = []
    monkeypatch.setattr(download_data, "hf_hub_download", lambda **kw: calls.append(kw))

    paths = download_data.download(s)

    assert calls == []
    assert paths == s.raw_paths


def test_download_force_calls_hub_with_pinned_revision(tmp_path, monkeypatch):
    """T0.2: --force downloads every file at the pinned revision and copies it to raw_dir."""
    s = _settings(tmp_path)
    cache = tmp_path / "cache"
    cache.mkdir()
    calls = []

    def fake_download(**kw):
        calls.append(kw)
        src = cache / kw["filename"]
        src.write_text("subject,body\n")
        return str(src)

    monkeypatch.setattr(download_data, "hf_hub_download", fake_download)

    paths = download_data.download(s, force=True)

    assert [c["filename"] for c in calls] == s.hf_filenames
    assert all(c["revision"] == s.hf_revision for c in calls)
    assert all(c["repo_type"] == "dataset" for c in calls)
    assert all(p.read_text() == "subject,body\n" for p in paths)
