"""Фото, которое уходит модели. Задача 3.3, решение человека 23 ноября: 2048 px для всех.

Правила (на каждое тест в tests/test_images.py):
- длинная сторона ≤ max_side, или max_side = None — файл из data/work/ уходит байт в байт;
- длинная сторона > max_side — уменьшение до max_side по длинной стороне, пропорции
  сохраняются (короткая сторона округляется), фильтр LANCZOS, JPEG q92 без метаданных;
- результат детерминирован: одно фото и один max_side дают одни и те же байты.
  Версия правил — RESIZE_VERSION; её смена = новые параметры прогона.

Зачем: GPT-6.2 без этого берёт кадр 4284×5712 почти целиком (~28.8k токенов, $0.072 за запрос
у sol), Qwen3-VL — 16.2k. При 2048 px — 3.7k и 3.1k; Gemini сам сжимает до ~1.1k при любом
размере. Одинаковый вход для всех моделей и близко к тому, что отправляют приложения для
незрячих. В data/work/ остаются полные кадры.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, UnidentifiedImageError

RESIZE_VERSION = "s1:lanczos,q92"
JPEG_QUALITY = 92
MIME = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"}


@dataclass(frozen=True, slots=True)
class SentImage:
    data: bytes
    mime: str
    width: int
    height: int
    resized: bool


def target_size(width: int, height: int, max_side: int | None) -> tuple[int, int]:
    """Размер после уменьшения. Меньшие фото не увеличиваются."""
    if max_side is None or max(width, height) <= max_side:
        return width, height
    scale = max_side / max(width, height)
    if width >= height:
        return max_side, max(1, round(height * scale))
    return max(1, round(width * scale)), max_side


def prepare_image(path: Path, max_side: int | None) -> SentImage:
    mime = MIME.get(path.suffix.lower())
    if mime is None:
        raise ValueError(f"Неизвестный формат картинки: {path.name}")
    raw = path.read_bytes()
    try:
        im = Image.open(io.BytesIO(raw))
    except UnidentifiedImageError as e:
        raise ValueError(f"Не картинка: {path.name}") from e
    with im:
        size = target_size(im.width, im.height, max_side)
        if size == (im.width, im.height):
            return SentImage(raw, mime, im.width, im.height, resized=False)
        small = im.convert("RGB").resize(size, Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    small.save(buf, "JPEG", quality=JPEG_QUALITY)  # без exif/icc: метаданные не переносятся
    return SentImage(buf.getvalue(), "image/jpeg", size[0], size[1], resized=True)
