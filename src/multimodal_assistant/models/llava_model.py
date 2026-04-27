"""LLaVA backend — local inference via HuggingFace Transformers.
Reference: https://github.com/haotian-liu/LLaVA
"""
from __future__ import annotations
import structlog, torch
from PIL import Image
from transformers import AutoProcessor, LlavaNextForConditionalGeneration
from multimodal_assistant.models.base import BaseModel, ChatMessage
logger = structlog.get_logger(__name__)

_CHAT_TEMPLATES = {
    "mistral": "[INST] <image>\n{prompt} [/INST]",
    "vicuna": "A chat between a curious human and an AI assistant. USER: <image>\n{prompt} ASSISTANT:",
    "default": "USER: <image>\n{prompt}\nASSISTANT:",
}

class LLaVAModel(BaseModel):
    """Local LLaVA inference backend.
    
    Parameters
    ----------
    model_path : HuggingFace model ID or local directory.
    load_in_4bit : Enable 4-bit quantisation via bitsandbytes.
    max_new_tokens : Maximum tokens to generate.
    temperature : Sampling temperature (0.0 = greedy).
    """
    def __init__(self, model_path: str = "llava-hf/llava-v1.6-mistral-7b-hf",
                 device: str | None = None, load_in_4bit: bool = False,
                 max_new_tokens: int = 512, temperature: float = 0.7) -> None:
        self._model_path = model_path
        self._max_new_tokens = max_new_tokens
        self._temperature = temperature
        self._device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        logger.info("Loading LLaVA", model=model_path, device=self._device)
        load_kwargs: dict = {"device_map": "auto" if self._device == "cuda" else None}
        if load_in_4bit:
            from transformers import BitsAndBytesConfig
            load_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True, bnb_4bit_quant_type="nf4")
        else:
            load_kwargs["torch_dtype"] = torch.float16
        self._processor = AutoProcessor.from_pretrained(model_path)
        self._model = LlavaNextForConditionalGeneration.from_pretrained(model_path, **load_kwargs)
        if self._device == "cpu":
            self._model = self._model.to("cpu")
        self._model.eval()
        logger.info("LLaVA ready")

    @property
    def name(self) -> str: return f"LLaVA({self._model_path})"
    def generate(self, image: Image.Image, prompt: str) -> str:
        tpl = _CHAT_TEMPLATES.get("mistral" if "mistral" in self._model_path.lower() else "vicuna" if "vicuna" in self._model_path.lower() else "default")
        return self._run(image, tpl.format(prompt=prompt))
    def chat(self, messages, text: str, image=None) -> str:
        history = "".join(f"{'USER' if m.role=='user' else 'ASSISTANT'}: {m.content}\n" for m in messages)
        return self._run(image, f"{history}USER: {text}\nASSISTANT:")
    def _run(self, image, text: str) -> str:
        inputs = self._processor(text=text, images=image, return_tensors="pt").to(self._device)
        gen_kw: dict = {"max_new_tokens": self._max_new_tokens}
        if self._temperature > 0:
            gen_kw.update({"do_sample": True, "temperature": self._temperature, "top_p": 0.9})
        else:
            gen_kw["do_sample"] = False
        with torch.inference_mode():
            out = self._model.generate(**inputs, **gen_kw)
        return self._processor.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
