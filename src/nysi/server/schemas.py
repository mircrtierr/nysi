"""
HTTP API Request and Response Data Schemas.
"""

from dataclasses import asdict, dataclass, field
import time
from typing import Any


@dataclass
class HealthResponse:
    status: str = "ok"
    version: str = "12.0.0"
    uptime_sec: float = 0.0
    backend: str = "NumPy / CPU"


@dataclass
class ModelsResponse:
    object: str = "list"
    data: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class GenerateRequest:
    prompt: str
    max_new_tokens: int = 32
    temperature: float = 0.7
    top_k: int = 40
    top_p: float = 0.9
    repetition_penalty: float = 1.1
    seed: int = 42
    use_cache: bool = True


@dataclass
class GenerateResponse:
    prompt: str
    generated_text: str
    full_text: str
    generated_token_count: int
    generation_time_ms: float
    tokens_per_second: float
    finish_reason: str


@dataclass
class ChatMessagePayload:
    role: str
    content: str


@dataclass
class ChatCompletionRequest:
    messages: list[ChatMessagePayload]
    max_new_tokens: int = 32
    temperature: float = 0.7
    top_k: int = 40
    top_p: float = 0.9
    stream: bool = False
    system_prompt: str = "You are NYSI, a helpful AI assistant."
