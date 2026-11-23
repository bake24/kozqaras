"""Спецификация нормализации из плана (этап 2, «Нормализация»), записанная заранее.

Записана до реализации. Маркер xfail снят в задаче 3.5 (21 ноября), когда scoring.py
заработал. Подробные тесты на каждое правило: tests/test_scoring.py.
"""

from __future__ import annotations

import pytest

from kab import scoring


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Дәріхана!", "дәріхана"),
        ("  АПТЕКА   24 ", "аптека 24"),
        ("ҚАЗАҚСТАН", "қазақстан"),  # қ не превращается в к
        ("Үй-жай", "үйжай"),
    ],
)
def test_normalize(raw: str, expected: str) -> None:
    assert scoring.normalize(raw) == expected


def test_kazakh_letter_substitution_is_an_error() -> None:
    assert not scoring.exact_match("Казакстан", ["Қазақстан"])


def test_exact_match_uses_listed_variants() -> None:
    assert scoring.exact_match("500 тг", ["500 тг", "500 тенге", "500"])
    assert not scoring.exact_match("5000", ["500 тг", "500"])


def test_kazakh_letter_accuracy_counts() -> None:
    assert scoring.kazakh_letter_accuracy("Казақстан", "Қазақстан") == (1, 2)


def test_refusal_detection() -> None:
    assert scoring.is_refusal("Анықтау мүмкін емес.")
    assert scoring.is_refusal("определить невозможно")
    assert not scoring.is_refusal("Аптека")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Иә.", "yes"),
        ("Да, есть пандус", "yes"),
        ("Yes", "yes"),
        ("Жоқ", "no"),
        ("Нет.", "no"),
        ("no", "no"),
        ("Пандус", None),
    ],
)
def test_yes_no_parsing(raw: str, expected: str | None) -> None:
    assert scoring.parse_yes_no(raw) == expected
