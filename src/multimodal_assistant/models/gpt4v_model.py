"""GPT-4 Vision backend — OpenAI API with base64-encoded images.
Reference: https://platform.openai.com/docs/guides/vision
"""
from __future__ import annotations
import base64, io, os
from typing import Any
import structlog
from PIL import Image
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential
from multimodal_assistant.models.base import BaseModel, ChatMessage
logger = structlog.get_logger(__name__)

class GPT4VisionModel(BaseModel):
    """Cloud GPT-4 Vision backend via OpenAI API.
    
    Requires OPENAI_API_KEY environment variable or api_key parameter.
    """
    def __init__(self, model: str = "gpt-4o", api_key: str | None = None,
                 max_tokens: int = 1024, temperature: float = 0.7, detail: str = "auto") -> None:
        try: import openai
        except ImportError as e: raise ImportError("pip install multimodal-assistant[openai]") from e
        import openai as oa
        key = api_key or os.environ.get("OPENAI_API_KEY")
        if not key: raise ValueError("No OpenAI API key found. Set OPENAI_API_KEY or pass api_key=")
        self._client = oa.OpenAI(api_key=key)
        self._model = model; self._max_tokens = max_tokens; self._temperature = temperature; self._detail = detail
        logger.info("GPT-4 Vision backend ready", model=model)

    @property
    def name(self) -> str: return f"GPT4Vision({self._model})"
    def generate(self, image: Image.Image, prompt: str) -> str:
        return self._call([{"role": "user", "content": [self._img_block(image), {"type": "text", "text": prompt}]}])
    def chat(self, messages, text: str, image=None) -> str:
        api_msgs = [{"role": m.role, "content": m.content} for m in messages]
        content: list[Any] = [{"type": "text", "text": text}]
        if image: content.insert(0, self._img_block(image))
        api_msgs.append({"role": "user", "content": content})
        return self._call(api_msgs)
    def health_check(self) -> bool:
        try: self._client.models.retrieve(self._model); return True
        except: return False
    def _img_block(self, img: Image.Image) -> dict:
        buf = io.BytesIO(); img.convert("RGB").save(buf, format="JPEG", quality=90)
        b64 = base64.b64encode(buf.getvalue()).decode()
        return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": self._detail}}
    @retry(retry=retry_if_exception_type(Exception), wait=wait_exponential(multiplier=1, min=2, max=30), stop=stop_after_attempt(3))
    def _call(self, messages: list[dict]) -> str:
        r = self._client.chat.completions.create(model=self._model, messages=messages, max_tokens=self._max_tokens, temperature=self._temperature)
        return (r.choices[0].message.content or "").strip()
