"""Задача 2.1: шаблоны вопросов и их согласованность с инструкцией разметчикам."""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any

import pytest
from pydantic import ValidationError

from kab.config import TemplateSet, load_templates
from kab.paths import DOCS
from kab.schemas import Annotation, Category, QuestionLang, TargetLang
from kab.validate import check_answers, check_template

GUIDE = (DOCS / "annotation_guide.md").read_text(encoding="utf-8")


def template(**overrides: Any) -> dict[str, Any]:
    base = {
        "id": "signs.read_kk",
        "category": "signs",
        "task_type": "read_text",
        "target_langs": ["kk"],
        "kk": "Оқы.",
        "ru": "Прочитай.",
        "en": "Read.",
    }
    return {**base, **overrides}


def test_every_category_has_three_or_four_templates() -> None:
    """Правило 2 плана: 3–4 формулировки на категорию."""
    per_category = Counter(t.category for t in load_templates().templates)
    assert set(per_category) == set(Category)
    assert all(3 <= n <= 4 for n in per_category.values()), per_category


def test_main_comparison_has_single_language_templates() -> None:
    """Правило 1 плана: есть вопросы, которые проверяют только kk и только ru."""
    single = {t.target_langs[0] for t in load_templates().templates if len(t.target_langs) == 1}
    assert {TargetLang.KK, TargetLang.RU} <= single


def test_guide_lists_every_template_verbatim() -> None:
    for t in load_templates().templates:
        row = next((line for line in GUIDE.splitlines() if line.startswith(f"| `{t.id}` |")), "")
        cells = [c.strip() for c in row.split("|")]
        assert [t.ru, t.kk, t.en, t.task_type.value] == cells[2:6], t.id
        assert cells[6] == ", ".join(x.value for x in t.target_langs), t.id


def test_guide_json_examples_pass_validation() -> None:
    examples = re.findall(r"```json\n(.+?)\n```", GUIDE, flags=re.DOTALL)
    assert len(examples) == 2
    templates = load_templates()
    for text in examples:
        a = Annotation(**json.loads(text))
        assert check_template(a, templates) + check_answers(a) == []


def test_question_by_language() -> None:
    t = load_templates().get("signs.read_kk")
    assert t is not None
    assert t.question(QuestionLang.RU) == t.ru
    assert t.unanswerable_lang is TargetLang.KK
    assert load_templates().get("packages.name").unanswerable_lang is TargetLang.NONE
    assert load_templates().get("нет.такого") is None


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({"id": "prices.read_kk"}, "должен начинаться с категории"),
        ({"task_type": "unanswerable"}, "unanswerable"),
        ({"target_langs": ["kk", "none"]}, "none"),
        ({"id": "access.ramp", "category": "access", "task_type": "yes_no"}, "yes_no"),
        (
            {
                "id": "access.ramp",
                "category": "access",
                "task_type": "yes_no",
                "target_langs": ["none", "kk"],
            },
            "yes_no",
        ),
        ({"target_langs": ["kk", "kk"]}, "Повторы"),
        ({"target_langs": []}, "target_langs"),
        ({"kk": ""}, "kk"),
    ],
)
def test_template_rejects_bad_values(overrides: dict[str, Any], expected: str) -> None:
    with pytest.raises(ValidationError, match=expected):
        TemplateSet.model_validate({"version": "q1", "templates": [template(**overrides)]})


@pytest.mark.parametrize(
    ("answers", "ok"),
    [(["yes"], True), (["no"], True), (["да"], False), (["yes", "no"], False), (["Yes"], False)],
)
def test_yes_no_answers(answers: list[str], ok: bool) -> None:
    """16 ноября: вопросы «есть ли» в access, ответ yes/no не зависит от языка вопроса."""
    t = load_templates().get("access.ramp")
    assert t is not None and t.unanswerable_lang is TargetLang.NONE
    a = Annotation(
        image_id="kab_000100",
        group_id="g_000100",
        category="access",
        task_type="yes_no",
        template_id=t.id,
        question_kk=t.kk,
        question_ru=t.ru,
        question_en=t.en,
        target_lang="none",
        answers=answers,
        answerable=True,
        capture="blind_like",
        city="Almaty",
        photographer="F02",
        annotator="A01",
    )
    assert check_template(a, load_templates()) == []
    assert (check_answers(a) == []) is ok


def test_template_set_rejects_duplicates() -> None:
    same_text = template(id="signs.read_ru", target_langs=["ru"])
    with pytest.raises(ValidationError, match="Повторы в шаблонах, поле kk"):
        TemplateSet.model_validate({"version": "q1", "templates": [template(), same_text]})
    with pytest.raises(ValidationError, match="Повторы в шаблонах, поле id"):
        TemplateSet.model_validate({"version": "q1", "templates": [template(), template()]})
