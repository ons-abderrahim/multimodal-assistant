from __future__ import annotations
import io
from pathlib import Path
from typing import Union
import httpx
import structlog
from PIL import Image, ImageOps
logger = structlog.get_logger(__name__)
ImageInput = Union[str, Path, Image.Image, bytes]

class ImageProcessor:
    def __init__(self, max_size: int = 1024) -> None:
        self._max_size = max_size
    def load(self, source: ImageInput) -> Image.Image:
        if isinstance(source, Image.Image):
            pil = source
        elif isinstance(source, bytes):
            pil = Image.open(io.BytesIO(source))
        elif isinstance(source, (str, Path)):
            s = str(source)
            if s.startswith(("http://", "https://")):
                pil = self._fetch_url(s)
            else:
                pil = Image.open(Path(source))
        else:
            raise TypeError(f"Unsupported image input type: {type(source)}")
        return self._preprocess(pil)
    @staticmethod
    def _fetch_url(url: str) -> Image.Image:
        response = httpx.get(url, follow_redirects=True, timeout=15.0)
        response.raise_for_status()
        return Image.open(io.BytesIO(response.content))
    def _preprocess(self, image: Image.Image) -> Image.Image:
        image = ImageOps.exif_transpose(image)
        image = image.convert("RGB")
        w, h = image.size
        if max(w, h) > self._max_size:
            scale = self._max_size / max(w, h)
            new_size = (int(w * scale), int(h * scale))
            image = image.resize(new_size, Image.LANCZOS)
        return image
