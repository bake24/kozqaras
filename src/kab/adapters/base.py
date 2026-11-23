"""Общий интерфейс адаптеров: одно фото + вопрос -> сырой текстовый ответ.

Раннер ничего не знает о провайдерах: он вызывает только Adapter.complete().
Новый способ запуска модели = новый файл в adapters/ и строка в build_adapter().
Фото адаптер берёт только через VisionRequest.image(): так все модели получают одинаковый
вход (3.3: уменьшение до params.max_image_side, kab/images.py).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from kab.config import GenerationParams
from kab.images import SentImage, prepare_image


@dataclass(frozen=True, slots=True)
class VisionRequest:
    image_path: Path
    system_prompt: str
    question: str
    params: GenerationParams

    def image(self) -> SentImage:
        return prepare_image(self.image_path, self.params.max_image_side)


@dataclass(frozen=True, slots=True)
class Completion:
    text: str
    latency_s: float
    model_id_reported: str | None = None  # ID, который вернул провайдер (ловим тихую смену модели)
    provider: str | None = None  # кто реально ответил (у OpenRouter провайдеров несколько)
    finish_reason: str | None = None  # stop; length = ответ обрезан лимитом max_tokens
    usage: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class Adapter(Protocol):
    def complete(self, request: VisionRequest) -> Completion: ...
