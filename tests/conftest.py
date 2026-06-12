from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def assets_dir() -> Path:
    return REPO_ROOT / "assets"


@pytest.fixture(scope="session")
def corner_paths(assets_dir: Path) -> list[Path]:
    paths = sorted((assets_dir / "frames" / "corners").glob("*.jpg"))
    assert len(paths) == 4
    return paths


@pytest.fixture(scope="session")
def art_paths(assets_dir: Path) -> list[Path]:
    paths = sorted((assets_dir / "art").glob("*.jpg"))
    assert len(paths) == 6
    return paths
