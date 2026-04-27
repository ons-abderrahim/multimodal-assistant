"""Unit tests for image loading and preprocessing."""
import base64
import io

import pytest
from PIL import Image

from src.core.vision import (
    ImageLoadError,
    load_image_from_base64,
    preprocess_image,
)


def _make_b64(width: int = 100, height: int = 100, fmt: str = "JPEG") -> str:
    img = Image.new("RGB", (width, height), color=(128, 64, 32))
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode()


class TestLoadImageFromBase64:
    def test_valid_jpeg(self):
        b64 = _make_b64()
        img = load_image_from_base64(b64)
        assert isinstance(img, Image.Image)

    def test_strips_data_uri_prefix(self):
        b64 = _make_b64()
        img = load_image_from_base64(f"data:image/jpeg;base64,{b64}")
        assert isinstance(img, Image.Image)

    def test_invalid_base64_raises(self):
        with pytest.raises(ImageLoadError, match="Invalid base64"):
            load_image_from_base64("not-valid-base64!!!")

    def test_non_image_bytes_raises(self):
        garbage = base64.b64encode(b"this is not an image").decode()
        with pytest.raises(ImageLoadError):
            load_image_from_base64(garbage)


class TestPreprocessImage:
    def test_converts_rgba_to_rgb(self):
        img = Image.new("RGBA", (100, 100))
        out = preprocess_image(img)
        assert out.mode == "RGB"

    def test_resizes_large_image(self):
        img = Image.new("RGB", (2000, 2000))
        out = preprocess_image(img, max_dim=512)
        assert max(out.size) <= 512

    def test_does_not_upscale_small_image(self):
        img = Image.new("RGB", (100, 100))
        out = preprocess_image(img, max_dim=512)
        assert out.size == (100, 100)

    def test_preserves_aspect_ratio(self):
        img = Image.new("RGB", (800, 400))
        out = preprocess_image(img, max_dim=400)
        w, h = out.size
        assert abs(w / h - 2.0) < 0.01  # aspect ratio ~2:1
