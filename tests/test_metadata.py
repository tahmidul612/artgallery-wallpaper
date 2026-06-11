import json

import pytest

from artgallery_wallpaper import metadata as metadata_mod
from artgallery_wallpaper.metadata import fetch_metadata
from artgallery_wallpaper.typography import PlacardText

FAKE = {
    "artist": "Claude Monet",
    "title": "The Japanese Footbridge",
    "year": "1899",
    "artist_dates": "French, 1840-1926",
    "period": "Impressionism",
    "description": "A bridge over a lily pond at Giverny.",
}


@pytest.fixture()
def art_file(tmp_path):
    path = tmp_path / "the_japanese_footbridge_1992.9.1.jpg"
    path.write_bytes(b"not-really-a-jpeg")
    return path


def test_no_key_degrades_to_placeholder(art_file, tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    placard = fetch_metadata(art_file, cache_dir=tmp_path / "cache")
    assert placard.artist == "Unknown Artist"
    assert placard.title == "The Japanese Footbridge"
    assert not (tmp_path / "cache").exists()  # placeholders are not cached


def test_fetch_caches_result(art_file, tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    calls = []

    def fake_call(path, model, api_key):
        calls.append((path, model, api_key))
        return dict(FAKE)

    monkeypatch.setattr(metadata_mod, "_call_openai", fake_call)
    cache = tmp_path / "cache"

    first = fetch_metadata(art_file, cache_dir=cache)
    assert first == PlacardText(**FAKE)
    assert len(calls) == 1
    assert calls[0][1] == "gpt-5.4"

    # second fetch is served from cache, offline
    monkeypatch.delenv("OPENAI_API_KEY")
    second = fetch_metadata(art_file, cache_dir=cache)
    assert second == first
    assert len(calls) == 1

    # --refresh bypasses the cache (and needs the key again)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    fetch_metadata(art_file, cache_dir=cache, refresh=True)
    assert len(calls) == 2


def test_api_failure_degrades_to_placeholder(art_file, tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")

    def boom(path, model, api_key):
        raise RuntimeError("rate limited")

    monkeypatch.setattr(metadata_mod, "_call_openai", boom)
    placard = fetch_metadata(art_file, cache_dir=tmp_path / "cache")
    assert placard.artist == "Unknown Artist"


def test_cache_is_content_addressed(art_file, tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setattr(metadata_mod, "_call_openai", lambda *a: dict(FAKE))
    cache = tmp_path / "cache"
    fetch_metadata(art_file, cache_dir=cache)

    art_file.write_bytes(b"different-image-bytes")
    files_before = set(cache.iterdir())
    fetch_metadata(art_file, cache_dir=cache)
    assert len(set(cache.iterdir())) == len(files_before) + 1


def test_extra_fields_ignored(art_file, tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    payload = dict(FAKE, confidence="high")
    monkeypatch.setattr(metadata_mod, "_call_openai", lambda *a: payload)
    placard = fetch_metadata(art_file, cache_dir=tmp_path / "cache")
    assert placard.artist == "Claude Monet"
    cached = json.loads(next((tmp_path / "cache").iterdir()).read_text())
    assert "confidence" not in cached
