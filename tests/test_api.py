"""
tests/test_api.py
==================
Integration tests for the FastAPI endpoints using TestClient.

These tests run against the real FastAPI app but mock out the
heavy model backend so no GPU or weights are required.
"""

from __future__ import annotations

import io
from typing import Generator
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from PIL import Image

# ──────────────────────────────────────────────────────────────────────────────
# Fixtures
# ──────────────────────────────────────────────────────────────────────────────


def _jpeg_bytes(color: str = "blue") -> bytes:
    img = Image.new("RGB", (64, 64), color=color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


@pytest.fixture(scope="module")
def client() -> Generator[TestClient, None, None]:
    """
    Create a TestClient with a mocked assistant so no real model is loaded.
    """
    from multimodal_assistant.api import app as app_module

    mock_model = MagicMock()
    mock_model.name = "MockModel"
    mock_model.generate.return_value = "A mock caption."
    mock_model.chat.return_value = "A mock reply."
    mock_model.embed.return_value = [0.1, 0.2, 0.3]
    mock_model.similarity.return_value = [0.6, 0.4]

    mock_assistant = MagicMock()
    mock_assistant._backend_name = "mock"
    mock_assistant._model = mock_model
    mock_assistant.caption.return_value = "A mock caption."
    mock_assistant.ask.return_value = "A mock answer."
    mock_assistant.batch_caption.return_value = ["Caption A", "Caption B"]
    mock_assistant.embed.return_value = [0.1, 0.2, 0.3]
    mock_assistant.similarity.return_value = [0.6, 0.4]

    with patch("multimodal_assistant.api.app.get_assistant", return_value=mock_assistant):
        with patch(
            "multimodal_assistant.api.app._assistant", mock_assistant
        ):
            from multimodal_assistant.api.app import app
            with TestClient(app) as c:
                yield c


# ──────────────────────────────────────────────────────────────────────────────
# /health
# ──────────────────────────────────────────────────────────────────────────────


class TestHealthEndpoint:
    def test_returns_200(self, client: TestClient) -> None:
        r = client.get("/v1/health")
        assert r.status_code == 200

    def test_response_schema(self, client: TestClient) -> None:
        body = client.get("/v1/health").json()
        assert "status" in body
        assert "backend" in body
        assert "model" in body

    def test_status_is_ok(self, client: TestClient) -> None:
        body = client.get("/v1/health").json()
        assert body["status"] == "ok"


# ──────────────────────────────────────────────────────────────────────────────
# /v1/caption
# ──────────────────────────────────────────────────────────────────────────────


class TestCaptionEndpoint:
    def test_caption_jpeg(self, client: TestClient) -> None:
        r = client.post(
            "/v1/caption",
            files={"image": ("test.jpg", _jpeg_bytes(), "image/jpeg")},
        )
        assert r.status_code == 200
        body = r.json()
        assert "caption" in body
        assert isinstance(body["caption"], str)

    def test_caption_with_custom_prompt(self, client: TestClient) -> None:
        r = client.post(
            "/v1/caption",
            files={"image": ("test.jpg", _jpeg_bytes(), "image/jpeg")},
            data={"prompt": "Describe in 5 words."},
        )
        assert r.status_code == 200

    def test_caption_missing_image_returns_422(self, client: TestClient) -> None:
        r = client.post("/v1/caption")
        assert r.status_code == 422

    def test_caption_invalid_file_returns_422(self, client: TestClient) -> None:
        r = client.post(
            "/v1/caption",
            files={"image": ("not_an_image.txt", b"hello", "text/plain")},
        )
        assert r.status_code == 422


# ──────────────────────────────────────────────────────────────────────────────
# /v1/ask
# ──────────────────────────────────────────────────────────────────────────────


class TestAskEndpoint:
    def test_ask_returns_answer(self, client: TestClient) -> None:
        r = client.post(
            "/v1/ask",
            files={"image": ("test.jpg", _jpeg_bytes(), "image/jpeg")},
            data={"question": "What colour is this?"},
        )
        assert r.status_code == 200
        body = r.json()
        assert "answer" in body

    def test_ask_missing_question_returns_422(self, client: TestClient) -> None:
        r = client.post(
            "/v1/ask",
            files={"image": ("test.jpg", _jpeg_bytes(), "image/jpeg")},
        )
        assert r.status_code == 422

    def test_ask_missing_image_returns_422(self, client: TestClient) -> None:
        r = client.post("/v1/ask", data={"question": "What is this?"})
        assert r.status_code == 422


# ──────────────────────────────────────────────────────────────────────────────
# /v1/batch
# ──────────────────────────────────────────────────────────────────────────────


class TestBatchEndpoint:
    def test_batch_two_images(self, client: TestClient) -> None:
        r = client.post(
            "/v1/batch",
            files=[
                ("images", ("a.jpg", _jpeg_bytes("red"), "image/jpeg")),
                ("images", ("b.jpg", _jpeg_bytes("blue"), "image/jpeg")),
            ],
            data={"prompt": "Describe this"},
        )
        assert r.status_code == 200
        body = r.json()
        assert body["count"] == 2
        assert len(body["captions"]) == 2

    def test_batch_empty_returns_422(self, client: TestClient) -> None:
        r = client.post("/v1/batch", data={"prompt": "Describe"})
        assert r.status_code == 422


# ──────────────────────────────────────────────────────────────────────────────
# /v1/embed
# ──────────────────────────────────────────────────────────────────────────────


class TestEmbedEndpoint:
    def test_embed_returns_vector(self, client: TestClient) -> None:
        r = client.post(
            "/v1/embed",
            files={"image": ("test.jpg", _jpeg_bytes(), "image/jpeg")},
        )
        assert r.status_code == 200
        body = r.json()
        assert "embedding" in body
        assert "dimension" in body
        assert body["dimension"] == len(body["embedding"])
