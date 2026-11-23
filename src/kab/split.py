"""Разбиение и заморозка. Задачи 4.6 и 4.7.

Группы (group_id), а не фото, делятся на test 60% / train 30% / dev 10%
со стратификацией по категории и языку текста. capture=real_user целиком в test.
Результат: data/manifests/splits.json, его sha256 записывается в журнал.

check_leaks() запускается перед КАЖДЫМ обучением: ни один group_id не встречается
в двух частях, почти одинаковых кадров (phash) между частями нет.
Если проверка красная, обучение не стартует.
"""

from __future__ import annotations

from pathlib import Path

from kab.paths import SPLITS_JSON


def freeze_split(out: Path = SPLITS_JSON, seed: int = 0) -> None:
    raise NotImplementedError("Задача 4.6: разбиение и заморозка")


def check_leaks(splits: Path = SPLITS_JSON) -> list[str]:
    """Список найденных утечек; пустой список = можно обучать."""
    raise NotImplementedError("Задача 4.7: проверка утечек")
