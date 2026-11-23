"""Адаптер через transformers для моделей без поддержки vLLM (Qolda). Задача 3.2.

Запускается на RunPod (Linux, CUDA). torch и transformers не входят в локальное
окружение: ставятся в облачное окружение отдельно (см. train/README.md).
"""

from __future__ import annotations

from kab.adapters.base import Completion, VisionRequest
from kab.config import ModelConfig


class TransformersAdapter:
    def __init__(self, cfg: ModelConfig) -> None:
        self.cfg = cfg

    def complete(self, request: VisionRequest) -> Completion:
        raise NotImplementedError("Задача 3.2: адаптер transformers (Qolda)")
