"""
Integration tests for the FastAPI server using the mock backend.

Run with:
    pytest tests/integration -v
"""
from __future__ import annotations

import base64
import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from src.api.server import create_app


def _make_b64_image(w: int = 100, h: int = 100) -> str:
    img = Image.new("RGB", (w, h), color=(200, 100, 50))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode()


@pytest.fixture(scope="module")
def client():
    config = {"backend": {"default": "mock"}}
    app = create_app(config)
    with TestClient(app) as c:
        yield c


B64 = _make_b64_image()


class TestHealthEndpoint:
    def test_returns_200(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200

    def test_response_shape(self, client):
        data = client.get("/health").json()
        assert data["status"] == "ok"
        assert "backend" in data
        assert "model" in data
        assert "uptime_seconds" in data


class TestChatEndpoint:
    def test_basic_request(self, client):
        resp = client.post("/chat", json={"image_base64": B64, "prompt": "What is this?"})
        assert resp.status_code == 200
        data = resp.json()
        assert "answer" in data
        assert data["backend"] == "mock"
        assert data["latency_ms"] >= 0

    def test_missing_image_returns_422(self, client):
        resp = client.post("/chat", json={"prompt": "No image"})
        assert resp.status_code == 422

    def test_missing_prompt_returns_422(self, client):
        resp = client.post("/chat", json={"image_base64": B64})
        assert resp.status_code == 422

    def test_invalid_base64_returns_422(self, client):
        resp = client.post("/chat", json={"image_base64": "NOTBASE64!!!", "prompt": "hi"})
        assert resp.status_code == 422

    def test_temperature_out_of_range_returns_422(self, client):
        resp = client.post(
            "/chat", json={"image_base64": B64, "prompt": "hi", "temperature": 5.0}
        )
        assert resp.status_code == 422


class TestCaptionEndpoint:
    def test_basic_caption(self, client):
        resp = client.post("/caption", json={"image_base64": B64})
        assert resp.status_code == 200
        assert "caption" in resp.json()

    def test_brief_style(self, client):
        resp = client.post("/caption", json={"image_base64": B64, "style": "brief"})
        assert resp.status_code == 200

    def test_alt_text_style(self, client):
        resp = client.post("/caption", json={"image_base64": B64, "style": "alt-text"})
        assert resp.status_code == 200

    def test_invalid_style_returns_422(self, client):
        resp = client.post("/caption", json={"image_base64": B64, "style": "not-a-style"})
        assert resp.status_code == 422
