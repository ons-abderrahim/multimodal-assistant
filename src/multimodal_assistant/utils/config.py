from __future__ import annotations
from functools import lru_cache
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

class AssistantConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="MULTIMODAL_", env_file=".env", env_file_encoding="utf-8", case_sensitive=False, extra="ignore")
    default_backend: str = Field("llava")
    max_image_size: int = Field(1024)
    supported_formats: list[str] = Field(default=["jpg","jpeg","png","webp","gif"])
    llava_model_path: str = Field("llava-hf/llava-v1.6-mistral-7b-hf")
    load_in_4bit: bool = Field(False)
    max_new_tokens: int = Field(512)
    temperature: float = Field(0.7)
    clip_model_name: str = Field("openai/clip-vit-large-patch14")
    gpt4v_model: str = Field("gpt-4o")
    openai_api_key: str | None = Field(None)
    api_host: str = Field("0.0.0.0")
    api_port: int = Field(8000)
    api_rate_limit: int = Field(60)
    api_max_payload_mb: int = Field(20)
    cors_origins: list[str] = Field(default=["*"])
    ui_port: int = Field(7860)
    ui_share: bool = Field(False)
    num_workers: int = Field(4)
    log_level: str = Field("INFO")
    log_format: str = Field("json")

@lru_cache(maxsize=1)
def get_config() -> AssistantConfig:
    return AssistantConfig()
