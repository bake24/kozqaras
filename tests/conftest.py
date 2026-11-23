from __future__ import annotations

from typing import Any

import pytest


@pytest.fixture
def annotation_kwargs() -> dict[str, Any]:
    """Корректная разметка: база для тестов, которые ломают по одному полю."""
    return {
        "image_id": "kab_000001",
        "group_id": "g_0001",
        "category": "signs",
        "task_type": "read_text",
        "template_id": "signs.read_kk",
        "question_kk": "Мәтінді қазақ тілінде оқы.",
        "question_ru": "Прочитай текст на казахском.",
        "question_en": "Read the text in Kazakh.",
        "target_lang": "kk",
        "answers": ["Дәріхана"],
        "answerable": True,
        "conditions": ["glare", "tilt"],
        "capture": "blind_like",
        "city": "ALA",
        "photographer": "F1",
        "annotator": "A1",
    }
