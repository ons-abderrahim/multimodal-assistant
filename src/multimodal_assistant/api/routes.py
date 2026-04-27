"""API route handlers with Pydantic request/response schemas."""
from __future__ import annotations
import io
from typing import Annotated
import structlog
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from PIL import Image
from pydantic import BaseModel as PM, Field
logger = structlog.get_logger(__name__)
router = APIRouter()

class CaptionResponse(PM): caption: str; backend: str
class AskResponse(PM): answer: str; backend: str
class BatchCaptionResponse(PM): captions: list[str]; count: int
class EmbedResponse(PM): embedding: list[float]; dimension: int
class SimilarityResponse(PM): scores: dict[str, float]
class HealthResponse(PM): status: str; backend: str; model: str

def _get_assistant():
    from multimodal_assistant.api.app import get_assistant
    return get_assistant()

AssistantDep = Annotated[object, Depends(_get_assistant)]

async def _pil(file: UploadFile) -> Image.Image:
    data = await file.read()
    try: return Image.open(io.BytesIO(data)).convert("RGB")
    except Exception as e: raise HTTPException(422, f"Cannot decode image: {e}")

@router.get("/health", response_model=HealthResponse, tags=["System"])
async def health(a: AssistantDep) -> HealthResponse:
    return HealthResponse(status="ok", backend=a._backend_name, model=a._model.name)

@router.post("/caption", response_model=CaptionResponse, tags=["Vision"])
async def caption(a: AssistantDep, image: UploadFile = File(...), prompt: str = Form("Describe this image in detail.")) -> CaptionResponse:
    pil = await _pil(image)
    return CaptionResponse(caption=a.caption(pil, prompt=prompt), backend=a._backend_name)

@router.post("/ask", response_model=AskResponse, tags=["Vision"])
async def ask(a: AssistantDep, image: UploadFile = File(...), question: str = Form(...)) -> AskResponse:
    pil = await _pil(image)
    return AskResponse(answer=a.ask(pil, question=question), backend=a._backend_name)

@router.post("/batch", response_model=BatchCaptionResponse, tags=["Vision"])
async def batch(a: AssistantDep, images: list[UploadFile] = File(...), prompt: str = Form("Describe this image.")) -> BatchCaptionResponse:
    pils = [await _pil(img) for img in images]
    captions = a.batch_caption(pils, prompt=prompt)
    return BatchCaptionResponse(captions=captions, count=len(captions))

@router.post("/embed", response_model=EmbedResponse, tags=["Embeddings"])
async def embed(a: AssistantDep, image: UploadFile = File(...)) -> EmbedResponse:
    pil = await _pil(image)
    try: vec = a.embed(pil)
    except NotImplementedError as e: raise HTTPException(400, str(e))
    return EmbedResponse(embedding=vec, dimension=len(vec))

@router.post("/similarity", response_model=SimilarityResponse, tags=["Embeddings"])
async def similarity(a: AssistantDep, image: UploadFile = File(...), texts: list[str] = Form(...)) -> SimilarityResponse:
    pil = await _pil(image)
    try: scores = a.similarity(pil, texts)
    except NotImplementedError as e: raise HTTPException(400, str(e))
    return SimilarityResponse(scores=dict(zip(texts, scores)))
