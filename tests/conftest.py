"""
tests/conftest.py
==================
Shared pytest fixtures and configuration.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import pytest
from PIL import Image

# Ensure the src package is importable from tests
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))


# ──────────────────────────────────────────────────────────────────────────────
# Image helpers
# ──────────────────────────────────────────────────────────────────────────────


@pytest.fixture()
def rgb_image_64() -> Image.Image:
    return Image.new("RGB", (64, 64), color=(100, 200, 50))


@pytest.fixture()
def rgb_image_large() -> Image.Image:
    return Image.new("RGB", (2048, 1024), color=(10, 20, 30))


@pytest.fixture()
def jpeg_bytes(rgb_image_64: Image.Image) -> bytes:
    buf = io.BytesIO()
    rgb_image_64.save(buf, format="JPEG")
    return buf.getvalue()


@pytest.fixture()
def png_bytes(rgb_image_64: Image.Image) -> bytes:
    buf = io.BytesIO()
    rgb_image_64.save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture()
def tmp_image_file(tmp_path: Path, rgb_image_64: Image.Image) -> Path:
    p = tmp_path / "test_image.jpg"
    rgb_image_64.save(p)
    return p
