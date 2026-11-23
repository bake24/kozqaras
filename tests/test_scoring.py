"""Тесты на каждое правило нормализации и каждую метрику scoring.py (задача 3.5)."""

from __future__ import annotations

import unicodedata
from typing import Any

import pytest

from kab import scoring
from kab.schemas import Annotation

# ---------------------------------------------------------------- нормализация


def test_rule1_nfc_joins_decomposed_letters() -> None:
    decomposed = unicodedata.normalize("NFD", "Teńge")  # n + комбинируемый акут
    assert len(decomposed) == 6
    assert scoring.normalize(decomposed) == "teńge"


def test_rule1_no_nfkc_numero_sign_survives() -> None:
    assert scoring.normalize("№12") == "№12"


def test_rule2_lowercase_keeps_kazakh_letters() -> None:
    assert scoring.normalize("ӘҒҚҢӨҰҮҺІ") == "әғқңөұүһі"


def test_rule3_tenge_sign_removed() -> None:
    assert scoring.normalize("5 000 ₸") == "5000"
    assert scoring.normalize("2590₸") == "2590"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("«Дәріхана»", "дәріхана"),
        ("НАЗАР АУДАРЫҢЫЗ!", "назар аударыңыз"),
        ("Kaspi Alaqan – төлеу", "kaspi alaqan төлеу"),  # тире между пробелами
        ("12.2027", "122027"),
        ("12/2027", "122027"),
        ("-30%", "30"),
        ("18+", "18+"),  # плюс не пунктуация
    ],
)
def test_rule4_punctuation_removed_without_space(raw: str, expected: str) -> None:
    assert scoring.normalize(raw) == expected


def test_rule5_whitespace_collapsed_including_nbsp() -> None:
    assert scoring.normalize("ВНИМАНИЕ!\nВЕДЕТСЯ  ВИДЕОНАБЛЮДЕНИЕ") == (
        "внимание ведется видеонаблюдение"
    )


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("16 500", "16500"),
        ("1 250 000", "1250000"),
        ("16 990", "16990"),  # узкий неразрывный пробел
        ("14.990", "14990"),
        ("1,250", "1250"),
        ("маршрут 12 34", "маршрут 12 34"),  # не группа из трёх цифр
        ("12 3456", "12 3456"),
    ],
)
def test_rule5_thousands_separator(raw: str, expected: str) -> None:
    assert scoring.normalize(raw) == expected


@pytest.mark.parametrize(
    "raw",
    ["500 тг", "500тг", "500 тг.", "500 тенге", "500 ТЕҢГЕ", "500 TENGE", "500 TEŃGE", "500 KZT"],
)
def test_rule6_currency_word_after_number(raw: str) -> None:
    assert scoring.normalize(raw) == "500"


def test_rule6_standalone_currency_word_kept() -> None:
    assert scoring.normalize("Теңге") == "теңге"
    assert scoring.normalize("500 тгх") == "500 тгх"  # не слово валюты


@pytest.mark.parametrize(
    "raw", ["999 ₸/кг", "999 ₸/КГ", "999₸/кг", "999 тг/кг", "999/кг", "999 ₸ / кг.", "999 ₸/шт"]
)
def test_rule8_per_unit_suffix_after_price_removed(raw: str) -> None:
    assert scoring.normalize(raw) == "999"


def test_rule8_unit_without_slash_or_number_kept() -> None:
    assert scoring.normalize("500 мл") == "500 мл"  # объём на упаковке, не цена за единицу
    assert scoring.normalize("Өндіруші/Производитель") == "өндірушіпроизводитель"
    assert scoring.normalize("999 ₸/кгх") == "999 кгх"  # не единица


def test_rule7_lookalikes_are_not_merged() -> None:
    assert scoring.normalize("Қ") != scoring.normalize("К")
    assert scoring.normalize("і") != scoring.normalize("i")  # казахская і и латинская i
    assert scoring.normalize("Ёлка") != scoring.normalize("Елка")


# ---------------------------------------------------------------- точность


def test_exact_match_money_formats() -> None:
    assert scoring.exact_match("16500 тенге", ["16 500 тг", "16500"])
    assert scoring.exact_match("₸ 2 784", ["2 784 ₸", "2784"])


def test_exact_match_empty_prediction_never_matches() -> None:
    assert not scoring.exact_match("", [""])
    assert not scoring.exact_match("!!!", ["?"])
    assert not scoring.exact_match("Аптека", [])


def test_exact_match_latin_i_in_kazakh_word_is_wrong() -> None:
    assert not scoring.exact_match("Дәрiхана", ["Дәріхана"])  # латинская i


# ---------------------------------------------------------------- ANLS и CER


def test_anls_exact_is_one() -> None:
    assert scoring.anls("Аптека!", ["АПТЕКА"]) == 1.0


def test_anls_partial_and_threshold() -> None:
    assert scoring.anls("аптек", ["аптека"]) == pytest.approx(1 - 1 / 6)
    assert scoring.anls("апт", ["аптека"]) == 0.0  # NL = 0,5 не меньше порога


def test_anls_takes_best_variant() -> None:
    assert scoring.anls("Парацетамол", ["Paracetamol", "Парацетамол"]) == 1.0


def test_anls_no_answers_is_zero() -> None:
    assert scoring.anls("Аптека", []) == 0.0


def test_cer_values() -> None:
    assert scoring.cer("АПТЕКА", "аптека") == 0.0
    assert scoring.cer("Казақстан", "Қазақстан") == pytest.approx(1 / 9)
    assert scoring.cer("аптека аптека", "аптека") > 1.0  # не обрезается


def test_cer_empty_reference_raises() -> None:
    with pytest.raises(ValueError, match="пустого эталона"):
        scoring.cer("аптека", "!!")


# ---------------------------------------------------------------- казахские буквы


@pytest.mark.parametrize(
    ("pred", "ref", "expected"),
    [
        ("Қазақстан", "Қазақстан", (2, 2)),
        ("Казакстан", "Қазақстан", (0, 2)),
        ("ҚАЗАҚСТАН", "Қазақстан", (2, 2)),  # регистр не ошибка
        ("Дәрiхана", "Дәріхана", (1, 2)),  # латинская i вместо і
        ("Әйелдер үшін", "Әйелдер", (1, 1)),  # лишние слова не мешают выравниванию
        ("", "Шығу", (0, 1)),
        ("Аптека", "Аптека", (0, 0)),
    ],
)
def test_kazakh_letter_accuracy(pred: str, ref: str, expected: tuple[int, int]) -> None:
    assert scoring.kazakh_letter_accuracy(pred, ref) == expected


# ---------------------------------------------------------------- отказ и да/нет


@pytest.mark.parametrize(
    "raw",
    [
        "Анықтау мүмкін емес",
        "Невозможно определить.",
        "Простите, определить невозможно",
        "Cannot be determined.",
        "I can't determine that",
    ],
)
def test_refusal_phrases(raw: str) -> None:
    assert scoring.is_refusal(raw)


@pytest.mark.parametrize("raw", ["Аптека", "мүмкін", "500 тг", ""])
def test_not_refusal(raw: str) -> None:
    assert not scoring.is_refusal(raw)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Иә, пандус бар", "yes"),
        ("Жоқ, пандус жоқ", "no"),
        ("No, there is no ramp.", "no"),
        ("И да, и нет", None),
        ("", None),
        ("Определить невозможно", None),
    ],
)
def test_parse_yes_no_more(raw: str, expected: str | None) -> None:
    assert scoring.parse_yes_no(raw) == expected


# ---------------------------------------------------------------- оценка строки


def _ann(**overrides: Any) -> Annotation:
    base: dict[str, Any] = {
        "image_id": "kab_000001",
        "group_id": "g_000001",
        "category": "signs",
        "task_type": "read_text",
        "template_id": "signs.read_kk",
        "question_kk": "Қазақ тіліндегі ең ірі жазуды оқы.",
        "question_ru": "Прочитай самую крупную надпись на казахском языке.",
        "question_en": "Read the largest text written in Kazakh.",
        "target_lang": "kk",
        "answers": ["Дәріхана"],
        "answerable": True,
        "conditions": [],
        "capture": "blind_like",
        "city": "Almaty",
        "photographer": "F01",
        "annotator": "A01",
    }
    return Annotation.model_validate(base | overrides)


def test_score_read_text_kk() -> None:
    s = scoring.score_item(_ann(), "Дарихана")
    assert (s.correct, s.refused, s.hallucinated) == (False, False, None)
    assert s.anls == pytest.approx(1 - 2 / 8)
    assert s.cer == pytest.approx(2 / 8)
    assert s.kazakh_letters == (0, 2)


def test_score_read_text_ru_has_no_kazakh_letters() -> None:
    ann = _ann(template_id="signs.read_ru", target_lang="ru", answers=["Аптека"])
    s = scoring.score_item(ann, "аптека")
    assert s.correct and s.anls == 1.0 and s.kazakh_letters is None


def test_score_extract_value_has_no_reading_metrics() -> None:
    ann = _ann(
        category="prices",
        task_type="extract_value",
        template_id="prices.price",
        target_lang="digits",
        answers=["1 250 тг", "1250"],
    )
    s = scoring.score_item(ann, "1250 тенге")
    assert s.correct and s.anls is None and s.cer is None


def test_score_yes_no() -> None:
    ann = _ann(
        category="access",
        task_type="yes_no",
        template_id="access.ramp",
        target_lang="none",
        answers=["yes"],
    )
    assert scoring.score_item(ann, "Да, есть пандус").correct
    assert not scoring.score_item(ann, "Нет").correct
    assert not scoring.score_item(ann, "Пандус").correct


def test_score_unanswerable_hallucination_and_refusal() -> None:
    ann = _ann(task_type="unanswerable", answerable=False, answers=[])
    made_up = scoring.score_item(ann, "Дәріхана")
    assert (made_up.correct, made_up.hallucinated, made_up.refused) == (None, True, False)
    honest = scoring.score_item(ann, "Анықтау мүмкін емес")
    assert (honest.hallucinated, honest.refused) == (False, True)


def test_score_refusal_on_answerable_is_wrong_and_flagged() -> None:
    s = scoring.score_item(_ann(), "Определить невозможно")
    assert s.refused and s.correct is False and s.hallucinated is None
