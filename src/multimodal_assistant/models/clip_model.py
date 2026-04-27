"""CLIP backend — embeddings, similarity, zero-shot classification.
Reference: https://github.com/openai/CLIP
"""
from __future__ import annotations
import torch, torch.nn.functional as F, structlog
from PIL import Image
from transformers import CLIPModel, CLIPProcessor
from multimodal_assistant.models.base import BaseModel, ChatMessage
logger = structlog.get_logger(__name__)

class CLIPModelBackend(BaseModel):
    """CLIP backend for embeddings and image-text similarity.
    
    Best for similarity scoring and zero-shot classification.
    For free-form VQA, use the LLaVA or GPT-4 Vision backend.
    """
    def __init__(self, model_name: str = "openai/clip-vit-large-patch14", device: str | None = None) -> None:
        self._model_name = model_name
        self._device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        logger.info("Loading CLIP", model=model_name, device=self._device)
        self._processor = CLIPProcessor.from_pretrained(model_name)
        self._model = CLIPModel.from_pretrained(model_name).to(self._device)
        self._model.eval()
        logger.info("CLIP ready")

    @property
    def name(self) -> str: return f"CLIP({self._model_name})"
    def generate(self, image: Image.Image, prompt: str) -> str:
        candidates = [c.strip() for c in prompt.split(",")]
        scores = self.similarity(image, candidates)
        best_idx = int(torch.tensor(scores).argmax().item())
        return f"{candidates[best_idx]} (confidence: {scores[best_idx]:.2%})"
    def chat(self, messages, text: str, image=None) -> str:
        if image is None: return "CLIP requires an image."
        return self.generate(image=image, prompt=text)
    def embed(self, image: Image.Image) -> list[float]:
        inputs = self._processor(images=image, return_tensors="pt").to(self._device)
        with torch.inference_mode():
            feat = self._model.get_image_features(**inputs)
        return F.normalize(feat, p=2, dim=-1).squeeze().cpu().tolist()
    def embed_text(self, text: str) -> list[float]:
        inputs = self._processor(text=[text], return_tensors="pt", padding=True).to(self._device)
        with torch.inference_mode():
            feat = self._model.get_text_features(**inputs)
        return F.normalize(feat, p=2, dim=-1).squeeze().cpu().tolist()
    def similarity(self, image: Image.Image, texts: list[str]) -> list[float]:
        inputs = self._processor(text=texts, images=image, return_tensors="pt", padding=True).to(self._device)
        with torch.inference_mode():
            out = self._model(**inputs)
        return out.logits_per_image.softmax(dim=1).squeeze().cpu().tolist()
