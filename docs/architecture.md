# Architecture

## Overview

MultiModal Assistant is designed around three principles:

1. **Backend agnosticism** — swap models without touching application code
2. **Layered API surface** — Python SDK → REST API → Gradio UI, each a thin layer over the one below
3. **Production-first** — async, rate-limiting, health checks, and structured logging built in from day one

---

## Component Map

```
┌──────────────────────────────────────────────────────────────────────┐
│                         User Interfaces                               │
│                                                                      │
│   ┌─────────────────┐   ┌──────────────────┐   ┌────────────────┐  │
│   │   Gradio UI     │   │  FastAPI Server   │   │  CLI / Scripts │  │
│   │  (gradio_app)   │   │  (api/app.py)     │   │  (__main__.py) │  │
│   └────────┬────────┘   └────────┬─────────┘   └───────┬────────┘  │
└────────────┼────────────────────┼─────────────────────┼─────────────┘
             │                    │                       │
             └────────────────────┼───────────────────────┘
                                  │
                    ┌─────────────▼──────────────┐
                    │       AssistantCore         │
                    │   multimodal_assistant/     │
                    │   core/assistant.py         │
                    │                             │
                    │  ┌──────────────────────┐  │
                    │  │    ImageProcessor     │  │
                    │  │  (resize, normalise)  │  │
                    │  └──────────────────────┘  │
                    │  ┌──────────────────────┐  │
                    │  │    BackendRouter      │  │
                    │  │  (factory / DI)       │  │
                    │  └──────────────────────┘  │
                    └─────────────┬──────────────┘
                                  │
              ┌───────────────────┼───────────────────┐
              │                   │                   │
   ┌──────────▼─────────┐  ┌─────▼──────────┐  ┌────▼────────────────┐
   │   LLaVA Backend    │  │  CLIP Backend  │  │  GPT-4 Vision Backend│
   │  models/llava_     │  │  models/clip_  │  │  models/gpt4v_model  │
   │  model.py          │  │  model.py      │  │  .py                 │
   │                    │  │                │  │                      │
   │  HuggingFace       │  │  HuggingFace   │  │  OpenAI API          │
   │  Transformers      │  │  CLIP + Torch  │  │  (httpx + retry)     │
   └────────────────────┘  └────────────────┘  └──────────────────────┘
```

---

## Key Classes

### `MultiModalAssistant` (`core/assistant.py`)

The primary entry point. Owns the `ImageProcessor`, `BackendRouter`, and the active `BaseModel`. Exposes `caption()`, `ask()`, `start_chat()`, `batch_caption()`, `embed()`, and `similarity()`.

### `BaseModel` (`models/base.py`)

Abstract interface. Every backend implements `generate(image, prompt)` and `chat(history, text, image)`. Extensions (like `embed`) are additive — the router checks for them at runtime.

### `BackendRouter` (`core/router.py`)

A registry-based factory. Maps string keys (`"llava"`, `"clip"`, `"gpt4v"`) to fully-qualified class paths. New backends are added by updating the `_BACKEND_REGISTRY` dict — no code changes elsewhere.

### `ImageProcessor` (`core/processor.py`)

Normalises any image input (path, URL, bytes, PIL) to a pre-processed RGB `PIL.Image`. Handles EXIF rotation, aspect-ratio-preserving resize, and mode conversion.

### `AssistantConfig` (`utils/config.py`)

Pydantic-settings model. Every field has a default, an env-var override (`MULTIMODAL_*`), and a `.env` file fallback.

---

## Data Flow — Single Request

```
User calls assistant.ask(image_path, "What is this?")
    │
    ▼
ImageProcessor.load(image_path)
    ├── Fetch URL / open file / accept bytes
    ├── EXIF transpose
    ├── Convert to RGB
    └── Resize (longest edge ≤ max_image_size)
    │
    ▼
model.generate(pil_image, prompt)
    │
    ├── LLaVA: tokenise + embed → transformer forward pass → decode tokens
    ├── CLIP:  encode image + texts → cosine similarity → argmax
    └── GPT4V: base64 encode → POST /v1/chat/completions → parse content
    │
    ▼
str response → returned to caller
```

---

## Adding a New Backend

1. Create `src/multimodal_assistant/models/my_model.py`
2. Subclass `BaseModel`, implement `generate()`, `chat()`, `name`
3. Add to `_BACKEND_REGISTRY` in `core/router.py`:
   ```python
   "mybackend": "multimodal_assistant.models.my_model.MyModel"
   ```
4. Add kwargs mapping in `BackendRouter._build_kwargs()`
5. Write tests in `tests/test_models.py`

That's it — the API, CLI, and Gradio UI will pick it up automatically.

---

## Async & Concurrency

- The FastAPI server is fully async; route handlers use `async def`
- Heavy model inference runs in a thread pool via `asyncio.run_in_executor` to avoid blocking the event loop
- `batch_caption` uses `asyncio.gather` with a `Semaphore` to cap parallelism

---

## Configuration Precedence

```
CLI arg / constructor kwarg
        ↓
Environment variable  (MULTIMODAL_*)
        ↓
.env file
        ↓
configs/config.yaml
        ↓
Hard-coded default in AssistantConfig
```
