"""Фабрика адаптеров по полю adapter из models.yaml."""

from __future__ import annotations

from kab.adapters.base import Adapter, Completion, VisionRequest
from kab.config import AdapterKind, ModelConfig

__all__ = ["Adapter", "Completion", "VisionRequest", "build_adapter"]


def build_adapter(cfg: ModelConfig) -> Adapter:
    # Импорты внутри веток: тяжёлые зависимости (transformers) грузятся только когда нужны.
    match cfg.adapter:
        case AdapterKind.OPENAI_COMPAT:
            from kab.adapters.openai_compat import OpenAICompatAdapter

            return OpenAICompatAdapter(cfg)
        case AdapterKind.TRANSFORMERS:
            from kab.adapters.transformers_local import TransformersAdapter

            return TransformersAdapter(cfg)
        case AdapterKind.OCR:
            from kab.adapters.ocr import OCRAdapter

            return OCRAdapter(cfg)
    raise ValueError(f"Неизвестный адаптер: {cfg.adapter}")
