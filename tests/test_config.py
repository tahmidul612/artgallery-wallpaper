import pytest

from artgallery_wallpaper.config import (
    MissingAPIKeyError,
    PipelineConfig,
    derive_seed,
    get_api_key,
    parse_resolution,
    ppi_for,
)


def test_preset_lookup():
    assert ppi_for((3440, 1440)) == 110.0
    assert ppi_for((3840, 2160)) == 163.0
    assert ppi_for((1920, 1080)) == 92.0


def test_unknown_resolution_defaults_to_reference():
    assert ppi_for((1234, 567)) == 109.0


def test_explicit_screen_size_wins():
    # 27" 1440p diagonal: sqrt(2560^2 + 1440^2) / 27 ~ 108.8 ppi
    ppi = ppi_for((2560, 1440), screen_size_inches=27.0)
    assert ppi == pytest.approx(108.79, abs=0.01)


def test_parse_resolution():
    assert parse_resolution("3440x1440") == (3440, 1440)
    assert parse_resolution("2560X1440") == (2560, 1440)
    with pytest.raises(ValueError):
        parse_resolution("not-a-resolution")
    with pytest.raises(ValueError):
        parse_resolution("0x100")


def test_seed_deterministic_and_filename_based(tmp_path):
    a = derive_seed("art/foo.jpg")
    assert a == derive_seed("elsewhere/foo.jpg")  # only the filename matters
    assert a == derive_seed("art/foo.jpg", 0)
    assert a != derive_seed("art/foo.jpg", 1)
    assert a != derive_seed("art/bar.jpg")


def test_pipeline_config_seed_and_ppi(tmp_path):
    cfg = PipelineConfig(artwork_path=tmp_path / "foo.jpg")
    assert cfg.seed == derive_seed("foo.jpg")
    assert cfg.ppi == 110.0  # default 3440x1440 preset


def test_get_api_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    with pytest.raises(MissingAPIKeyError) as err:
        get_api_key("openai", purpose="metadata fetch")
    assert "OPENAI_API_KEY" in str(err.value)

    monkeypatch.setenv("GEMINI_API_KEY", "g-key")
    assert get_api_key("google") == "g-key"
    monkeypatch.setenv("GOOGLE_API_KEY", "primary")
    assert get_api_key("google") == "primary"  # first listed env var wins
