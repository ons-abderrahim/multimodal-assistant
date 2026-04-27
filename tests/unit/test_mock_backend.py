"""Unit tests for the mock backend."""
import asyncio

import pytest
from PIL import Image

from src.models.mock_backend import MockBackend


@pytest.fixture
def backend():
    return MockBackend(simulated_latency=0.0)


@pytest.fixture
def sample_image():
    return Image.new("RGB", (224, 224), color=(100, 150, 200))


class TestMockBackend:
    def test_model_name(self, backend):
        assert backend.model_name == "mock-v1"

    def test_device(self, backend):
        assert backend.device == "cpu"

    def test_generate_returns_result(self, backend, sample_image):
        result = asyncio.run(backend.generate(sample_image, "What is this?"))
        assert result.text
        assert result.backend == "mock"
        assert result.model == "mock-v1"
        assert result.prompt_tokens is not None

    def test_caption_detailed(self, backend, sample_image):
        result = asyncio.run(backend.caption(sample_image, "detailed"))
        assert len(result.text) > 20

    def test_caption_brief(self, backend, sample_image):
        result = asyncio.run(backend.caption(sample_image, "brief"))
        assert result.text

    def test_caption_confidence(self, backend, sample_image):
        result = asyncio.run(backend.caption(sample_image))
        assert result.confidence == pytest.approx(0.95)

    def test_deterministic_for_same_image(self, backend, sample_image):
        r1 = asyncio.run(backend.generate(sample_image, "Q"))
        r2 = asyncio.run(backend.generate(sample_image, "Q"))
        assert r1.text == r2.text
