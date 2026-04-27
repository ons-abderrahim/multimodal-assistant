"""Unit tests for Pydantic schemas."""
import pytest
from pydantic import ValidationError

from src.core.schemas import CaptionRequest, ChatRequest


class TestChatRequest:
    def test_valid_url(self):
        req = ChatRequest(image_url="https://example.com/img.jpg", prompt="Describe this.")
        assert req.image_url == "https://example.com/img.jpg"

    def test_valid_base64(self):
        req = ChatRequest(image_base64="abc123==", prompt="What is this?")
        assert req.image_base64 == "abc123=="

    def test_requires_image(self):
        with pytest.raises(ValidationError, match="Provide either image_url or image_base64"):
            ChatRequest(prompt="No image provided")

    def test_rejects_both_sources(self):
        with pytest.raises(ValidationError, match="Provide only one"):
            ChatRequest(
                image_url="https://example.com/img.jpg",
                image_base64="abc123==",
                prompt="Double source",
            )

    def test_temperature_bounds(self):
        with pytest.raises(ValidationError):
            ChatRequest(image_url="https://x.com/img.jpg", prompt="hi", temperature=3.0)

    def test_max_tokens_bounds(self):
        with pytest.raises(ValidationError):
            ChatRequest(image_url="https://x.com/img.jpg", prompt="hi", max_tokens=0)


class TestCaptionRequest:
    def test_valid(self):
        req = CaptionRequest(image_url="https://example.com/img.jpg", style="brief")
        assert req.style.value == "brief"

    def test_default_style_is_detailed(self):
        req = CaptionRequest(image_url="https://x.com/img.jpg")
        assert req.style.value == "detailed"
