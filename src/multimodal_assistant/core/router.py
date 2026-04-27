from __future__ import annotations
import structlog
from multimodal_assistant.models.base import BaseModel
from multimodal_assistant.utils.config import AssistantConfig
logger = structlog.get_logger(__name__)

_BACKEND_REGISTRY: dict[str, str] = {
    "llava":  "multimodal_assistant.models.llava_model.LLaVAModel",
    "clip":   "multimodal_assistant.models.clip_model.CLIPModelBackend",
    "gpt4v":  "multimodal_assistant.models.gpt4v_model.GPT4VisionModel",
}

class BackendRouter:
    @staticmethod
    def load(backend: str, config: AssistantConfig) -> BaseModel:
        key = backend.lower().strip()
        if key not in _BACKEND_REGISTRY:
            available = ", ".join(sorted(_BACKEND_REGISTRY))
            raise ValueError(f"Unknown backend {backend!r}. Available: {available}")
        dotted_path = _BACKEND_REGISTRY[key]
        module_path, class_name = dotted_path.rsplit(".", 1)
        import importlib
        module = importlib.import_module(module_path)
        cls = getattr(module, class_name)
        kwargs = BackendRouter._build_kwargs(key, config)
        return cls(**kwargs)
    @staticmethod
    def _build_kwargs(backend: str, config: AssistantConfig) -> dict:
        if backend == "llava":
            return {"model_path": config.llava_model_path, "load_in_4bit": config.load_in_4bit, "max_new_tokens": config.max_new_tokens, "temperature": config.temperature}
        if backend == "clip":
            return {"model_name": config.clip_model_name}
        if backend == "gpt4v":
            return {"model": config.gpt4v_model, "api_key": config.openai_api_key, "max_tokens": config.max_new_tokens, "temperature": config.temperature}
        return {}
    @staticmethod
    def available_backends() -> list[str]:
        return sorted(_BACKEND_REGISTRY.keys())
