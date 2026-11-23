"""Доверительные интервалы. Задача 3.6.

Бутстреп 95% (1000 повторов) для каждой цифры, парный бутстреп для сравнения
двух моделей на одних и тех же фото. Ресэмплинг по group_id, а не по фото:
кадры одной сцены не независимы. Без интервала цифра в отчёт не идёт.
"""

from __future__ import annotations

from collections.abc import Sequence


def bootstrap_ci(
    values: Sequence[float], n_boot: int = 1000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float, float]:
    """(среднее, нижняя граница, верхняя граница)."""
    raise NotImplementedError("Задача 3.6: бутстреп")


def paired_bootstrap(
    a: Sequence[float], b: Sequence[float], n_boot: int = 1000, seed: int = 0
) -> tuple[float, float]:
    """(средняя разница a-b, p-value)."""
    raise NotImplementedError("Задача 3.6: парный бутстреп")
