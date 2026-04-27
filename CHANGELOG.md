# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/)
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased]

### Planned
- Streaming responses via Server-Sent Events (SSE)
- 4-bit and 8-bit quantised model support via bitsandbytes
- LLaMA-3.2-Vision backend
- PDF / multi-page document support
- Kubernetes Helm chart

---

## [1.0.0] — 2024-02-01

### Added
- **LLaVA backend** — local inference via HuggingFace Transformers
  - Supports `llava-v1.6-mistral-7b-hf`, `llava-v1.6-vicuna-13b-hf`, `llava-1.5-7b-hf`
  - 4-bit quantisation via bitsandbytes
- **CLIP backend** — image-text similarity and zero-shot classification
  - `embed()` — returns normalised image embedding vector
  - `similarity()` — softmax-normalised image-text scores
- **GPT-4 Vision backend** — OpenAI API integration with automatic retry
- **FastAPI REST server** with full OpenAPI docs
  - `POST /v1/caption` — image captioning
  - `POST /v1/ask` — visual question answering
  - `POST /v1/batch` — batch captioning
  - `POST /v1/embed` — CLIP embeddings
  - `POST /v1/similarity` — CLIP similarity
  - `GET  /v1/health` — health check
- **Gradio web UI** with Caption, VQA, Chat, and Similarity tabs
- **CLI** with `caption`, `ask`, `chat`, `batch`, `server`, `ui` commands
- **Docker** multi-stage build + docker-compose stack
- **GitHub Actions CI** — lint, test (Python 3.10/3.11/3.12), Docker build
- **ImageProcessor** — EXIF-aware loading, aspect-ratio resize, RGB normalisation
- **ChatSession** — multi-turn conversation with persistent image context
- **BackendRouter** — registry-based factory, zero code changes to add new backends
- **AssistantConfig** — pydantic-settings with env var + .env file support
- **Structured logging** with structlog (JSON and console formats)
- Full unit test suite with pytest + mocked backends

---

## [0.1.0] — 2024-01-15

### Added
- Initial project scaffold
- Proof-of-concept LLaVA integration
- Basic FastAPI skeleton

[Unreleased]: https://github.com/your-username/multimodal-assistant/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/your-username/multimodal-assistant/compare/v0.1.0...v1.0.0
[0.1.0]: https://github.com/your-username/multimodal-assistant/releases/tag/v0.1.0
