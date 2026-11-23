"""Базовый уровень без VLM: Tesseract (kaz+rus+eng) или PaddleOCR. Задача 3.8.

Для read_text сравниваем распознанный текст с ответом. Для остальных задач
результат «не применимо», а не ноль.
"""

from __future__ import annotations

from kab.adapters.base import Completion, VisionRequest
from kab.config import ModelConfig


class OCRAdapter:
    def __init__(self, cfg: ModelConfig) -> None:
        self.cfg = cfg

    def complete(self, request: VisionRequest) -> Completion:
        raise NotImplementedError("Задача 3.8: базовый OCR")
