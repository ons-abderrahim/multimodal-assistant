from __future__ import annotations
import asyncio
from pathlib import Path
from typing import Union
import structlog
from PIL import Image
from multimodal_assistant.core.processor import ImageProcessor
from multimodal_assistant.core.router import BackendRouter
from multimodal_assistant.models.base import BaseModel, ChatMessage
from multimodal_assistant.utils.config import AssistantConfig
logger = structlog.get_logger(__name__)
ImageInput = Union[str, Path, Image.Image, bytes]

class ChatSession:
    def __init__(self, model: BaseModel, image: Image.Image | None = None) -> None:
        self._model = model
        self._image = image
        self._history: list[ChatMessage] = []
    def send(self, text: str) -> str:
        response = self._model.chat(messages=self._history, text=text, image=self._image)
        self._history.append(ChatMessage(role="user", content=text))
        self._history.append(ChatMessage(role="assistant", content=response))
        return response
    def get_history(self) -> list[ChatMessage]:
        return list(self._history)
    def reset(self) -> None:
        self._history.clear()

class MultiModalAssistant:
    def __init__(self, backend: str | None = None, config: AssistantConfig | None = None) -> None:
        self.config = config or AssistantConfig()
        self._backend_name = backend or self.config.default_backend
        self._processor = ImageProcessor(max_size=self.config.max_image_size)
        self._model: BaseModel = BackendRouter.load(self._backend_name, self.config)
        logger.info("Assistant initialised", backend=self._backend_name)
    def caption(self, image: ImageInput, prompt: str | None = None) -> str:
        pil = self._load_image(image)
        return self._model.generate(image=pil, prompt=prompt or "Describe this image in detail.")
    def ask(self, image: ImageInput, question: str) -> str:
        pil = self._load_image(image)
        return self._model.generate(image=pil, prompt=question)
    def start_chat(self, image: ImageInput | None = None) -> ChatSession:
        pil = self._load_image(image) if image is not None else None
        return ChatSession(model=self._model, image=pil)
    def batch_caption(self, images: list[ImageInput], prompt: str | None = None, max_workers: int = 4) -> list[str]:
        return asyncio.run(self._async_batch_caption(images, prompt, max_workers))
    def embed(self, image: ImageInput) -> list[float]:
        pil = self._load_image(image)
        if not hasattr(self._model, "embed"):
            raise NotImplementedError(f"Backend '{self._backend_name}' does not support embeddings.")
        return self._model.embed(pil)
    def similarity(self, image: ImageInput, texts: list[str]) -> list[float]:
        pil = self._load_image(image)
        if not hasattr(self._model, "similarity"):
            raise NotImplementedError(f"Backend '{self._backend_name}' does not support similarity.")
        return self._model.similarity(pil, texts)
    def _load_image(self, source: ImageInput) -> Image.Image:
        return self._processor.load(source)
    async def _async_batch_caption(self, images: list[ImageInput], prompt: str | None, max_workers: int) -> list[str]:
        semaphore = asyncio.Semaphore(max_workers)
        effective_prompt = prompt or "Describe this image in detail."
        async def _one(img: ImageInput) -> str:
            async with semaphore:
                pil = self._load_image(img)
                loop = asyncio.get_event_loop()
                return await loop.run_in_executor(None, self._model.generate, pil, effective_prompt)
        return await asyncio.gather(*[_one(img) for img in images])
    def __repr__(self) -> str:
        return f"MultiModalAssistant(backend={self._backend_name!r})"
