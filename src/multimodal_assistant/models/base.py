from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from PIL import Image

@dataclass
class ChatMessage:
    role: str
    content: str
    image: Image.Image | None = field(default=None, repr=False)

class BaseModel(ABC):
    @abstractmethod
    def generate(self, image: Image.Image, prompt: str) -> str: ...
    @abstractmethod
    def chat(self, messages: list[ChatMessage], text: str, image: Image.Image | None = None) -> str: ...
    @property
    @abstractmethod
    def name(self) -> str: ...
    def health_check(self) -> bool:
        return True
