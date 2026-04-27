"""
tests/test_models.py
=====================
Unit tests for individual model backend classes.
These tests use mocks for heavy dependencies (torch, transformers, openai)
so they run fast on CI without GPU.
"""

from __future__ import annotations

import io
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────


def _rgb(w: int = 64, h: int = 64) -> Image.Image:
    return Image.new("RGB", (w, h), color=(100, 150, 200))


# ──────────────────────────────────────────────────────────────────────────────
# CLIPModel tests  (no GPU required — torch ops are mocked)
# ──────────────────────────────────────────────────────────────────────────────


class TestCLIPModel:
    @pytest.fixture()
    def clip_model(self):
        import torch

        mock_processor = MagicMock()
        mock_processor.return_value = {"pixel_values": MagicMock()}

        mock_clip = MagicMock()
        # image_features: shape (1, 768)
        feat = torch.randn(1, 768)
        mock_clip.get_image_features.return_value = feat
        mock_clip.get_text_features.return_value = feat

        # logits_per_image: shape (1, 2) → softmax gives 2 scores
        logits = torch.tensor([[1.0, 2.0]])
        mock_outputs = MagicMock()
        mock_outputs.logits_per_image = logits
        mock_clip.return_value = mock_outputs

        with (
            patch("transformers.CLIPProcessor.from_pretrained", return_value=mock_processor),
            patch("transformers.CLIPModel.from_pretrained", return_value=mock_clip),
        ):
            from multimodal_assistant.models.clip_model import CLIPModelBackend
            return CLIPModelBackend(model_name="openai/clip-vit-base-patch32", device="cpu")

    def test_embed_returns_list_of_floats(self, clip_model) -> None:
        vec = clip_model.embed(_rgb())
        assert isinstance(vec, list)
        assert all(isinstance(v, float) for v in vec)

    def test_embed_text_returns_list(self, clip_model) -> None:
        vec = clip_model.embed_text("a photo of a cat")
        assert isinstance(vec, list)

    def test_similarity_returns_correct_count(self, clip_model) -> None:
        scores = clip_model.similarity(_rgb(), ["cat", "dog"])
        assert len(scores) == 2

    def test_similarity_scores_sum_to_one(self, clip_model) -> None:
        scores = clip_model.similarity(_rgb(), ["cat", "dog"])
        assert abs(sum(scores) - 1.0) < 1e-4

    def test_generate_returns_best_label(self, clip_model) -> None:
        result = clip_model.generate(_rgb(), "cat, dog")
        # Should return one of the labels
        assert "cat" in result or "dog" in result

    def test_name(self, clip_model) -> None:
        assert "CLIP" in clip_model.name

    def test_chat_without_image_returns_message(self, clip_model) -> None:
        result = clip_model.chat([], text="Hello", image=None)
        assert "image" in result.lower()


# ──────────────────────────────────────────────────────────────────────────────
# GPT4VisionModel tests  (OpenAI client mocked)
# ──────────────────────────────────────────────────────────────────────────────


class TestGPT4VisionModel:
    @pytest.fixture()
    def gpt4v_model(self):
        mock_client = MagicMock()
        mock_choice = MagicMock()
        mock_choice.message.content = "A beautiful sunset over the ocean."
        mock_client.chat.completions.create.return_value = MagicMock(
            choices=[mock_choice]
        )
        mock_client.models.retrieve.return_value = MagicMock()

        with (
            patch("openai.OpenAI", return_value=mock_client),
            patch("os.environ.get", return_value="sk-fake-key"),
        ):
            from multimodal_assistant.models.gpt4v_model import GPT4VisionModel
            model = GPT4VisionModel(api_key="sk-fake-key")
            model._client = mock_client
            return model

    def test_generate_calls_openai(self, gpt4v_model) -> None:
        result = gpt4v_model.generate(_rgb(), "Describe this image.")
        assert isinstance(result, str)
        assert len(result) > 0

    def test_generate_returns_model_content(self, gpt4v_model) -> None:
        result = gpt4v_model.generate(_rgb(), "What is this?")
        assert result == "A beautiful sunset over the ocean."

    def test_chat_includes_history(self, gpt4v_model) -> None:
        from multimodal_assistant.models.base import ChatMessage
        history = [
            ChatMessage(role="user", content="Hello"),
            ChatMessage(role="assistant", content="Hi there!"),
        ]
        result = gpt4v_model.chat(history, text="What do you see?", image=_rgb())
        assert isinstance(result, str)

    def test_name(self, gpt4v_model) -> None:
        assert "GPT4Vision" in gpt4v_model.name

    def test_health_check_true_when_api_works(self, gpt4v_model) -> None:
        assert gpt4v_model.health_check() is True

    def test_no_api_key_raises(self) -> None:
        with patch("os.environ.get", return_value=None):
            from multimodal_assistant.models.gpt4v_model import GPT4VisionModel
            with pytest.raises(ValueError, match="API key"):
                GPT4VisionModel(api_key=None)

    def test_encode_image_produces_base64(self, gpt4v_model) -> None:
        import base64
        b64 = gpt4v_model._encode_image(_rgb())
        # Should be valid base64
        decoded = base64.b64decode(b64)
        assert len(decoded) > 0


# ──────────────────────────────────────────────────────────────────────────────
# BaseModel contract tests (applied to any compliant subclass)
# ──────────────────────────────────────────────────────────────────────────────


class TestBaseModelContract:
    """Verify that any concrete model satisfies the BaseModel contract."""

    @pytest.mark.parametrize("backend_cls_path,kwargs", [
        # Only test stub / mocked backends here
    ])
    def test_generate_returns_str(self, backend_cls_path, kwargs) -> None:
        pass  # Placeholder — extend with real backends in integration tests

    def test_stub_satisfies_contract(self) -> None:
        """Smoke-test that _StubModel satisfies the abstract interface."""
        from tests.test_assistant import _StubModel
        model = _StubModel()
        img = _rgb()
        assert isinstance(model.generate(img, "prompt"), str)
        assert isinstance(model.chat([], "hi"), str)
        assert isinstance(model.name, str)
        assert model.health_check() is True
