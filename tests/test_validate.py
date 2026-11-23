"""Задача 2.9. Критерий готовности: валидатор ловит заведомо битый файл."""

from __future__ import annotations

import json
import unicodedata
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from kab.cli import app
from kab.config import load_templates
from kab.schemas import ManifestRow
from kab.storage import write_csv
from kab.validate import ValidationReport, validate_annotations

TEMPLATES = load_templates()
Row = dict[str, Any]


def manifest_row(n: int, **overrides: Any) -> ManifestRow:
    base = {
        "image_id": f"kab_{n:06d}",
        "source_path": f"F01/F01_20261109_1610{n:02d}_01_wa.jpg",
        "sha256": f"{n:064x}",
        "size_bytes": 1000,
        "width": 1200,
        "height": 1600,
        "has_gps": False,
        "transfer": "whatsapp",
        "photographer": "F01",
        "city": "Almaty",
        "group_id": f"g_{n:06d}",
    }
    return ManifestRow(**{**base, **overrides})


def row(n: int, template_id: str = "signs.read_kk", **overrides: Any) -> Row:
    """Корректная строка разметки для фото n по настоящему шаблону."""
    t = TEMPLATES.get(template_id)
    assert t is not None
    base = {
        "image_id": f"kab_{n:06d}",
        "group_id": f"g_{n:06d}",
        "category": t.category.value,
        "task_type": t.task_type.value,
        "template_id": t.id,
        "question_kk": t.kk,
        "question_ru": t.ru,
        "question_en": t.en,
        "target_lang": t.target_langs[0].value,
        "answers": ["Дәріхана"],
        "answerable": True,
        "conditions": ["glare"],
        "capture": "blind_like",
        "city": "Almaty",
        "photographer": "F01",
        "annotator": "A01",
    }
    return {**base, **overrides}


def unanswerable(n: int, template_id: str, target_lang: str) -> Row:
    return row(
        n,
        template_id,
        task_type="unanswerable",
        answerable=False,
        answers=[],
        target_lang=target_lang,
    )


@pytest.fixture
def check(tmp_path: Path) -> Callable[..., ValidationReport]:
    """Манифест на 6 фото: пятое исключено, шестое отсортировано (категория, съёмка)."""
    manifest = tmp_path / "manifest.csv"
    rows = [manifest_row(n) for n in range(1, 5)]
    rows.append(manifest_row(5, excluded=True, exclude_reason="лицо крупно"))
    rows.append(manifest_row(6, category="signs", capture="blind_like"))
    write_csv(manifest, rows, ManifestRow)

    def run(*main: Row | str, second: list[Row] | None = None) -> ValidationReport:
        def dump(path: Path, items: tuple[Row | str, ...] | list[Row]) -> Path:
            lines = [i if isinstance(i, str) else json.dumps(i, ensure_ascii=False) for i in items]
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            return path

        second_path = dump(tmp_path / "annotations_second.jsonl", second) if second else None
        return validate_annotations(
            dump(tmp_path / "annotations.jsonl", main), manifest, second=second_path
        )

    return run


def test_valid_file_has_no_errors(check) -> None:
    report = check(
        row(1),
        row(2, "prices.price", answers=["1 250 тг", "1250"]),
        row(3, "packages.name", target_lang="cyr", answers=["Парацетамол", "Paracetamol"]),
        unanswerable(4, "prices.item_name", "none"),
        row(6),
    )
    assert report.errors == []
    assert report.ok
    assert report.not_annotated == 0
    assert "Строк разметки: 5 (фото: 5)" in report.text()
    assert "«Определить невозможно»: 1 (20%)" in report.text()


def test_reports_every_broken_line_with_its_number(check) -> None:
    """Заведомо битый файл: три разные поломки, все найдены за один проход."""
    report = check(
        "{это не json",
        row(1, category="food"),
        row(2, question_ru=""),
        row(3),
    )
    assert len(report.errors) == 3
    assert report.errors[0].startswith("annotations.jsonl:1 ") and "JSON" in report.errors[0]
    assert report.errors[1].startswith("annotations.jsonl:2 category:")
    assert report.errors[2].startswith("annotations.jsonl:3 question_ru:")
    assert len(report.rows) == 1  # строка 4 исправна и прочитана
    assert report.not_annotated == 4


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        # нет пустых полей, значения из разрешённых списков (схема)
        ({"answers": []}, "хотя бы один"),
        ({"annotator": "  "}, "annotator"),
        ({"conditions": ["blurry"]}, "conditions"),
        ({"comment": "лишнее поле"}, "comment"),
        # шаблоны
        ({"template_id": "signs.read_all"}, "шаблона 'signs.read_all' нет"),
        ({"category": "transport"}, "шаблон signs.read_kk относится к signs"),
        ({"question_kk": "Мынау не?"}, "question_kk: текст не совпадает"),
        ({"task_type": "identify"}, "у шаблона signs.read_kk тип read_text"),
        ({"target_lang": "ru", "answers": ["Аптека"]}, "допускает только: kk"),
        # манифест
        ({"image_id": "kab_000099"}, "нет в манифесте"),
        ({"image_id": "kab_000005", "group_id": "g_000005"}, "исключено в манифесте (лицо крупно)"),
        ({"group_id": "g_000002"}, "group_id: 'g_000002', а в манифесте 'g_000001'"),
        ({"photographer": "F02"}, "photographer: 'F02'"),
        ({"city": "ALA"}, "city: 'ALA'"),
        ({"annotator": "Айгерим"}, "не код вида A01"),
        # ответы
        ({"answers": ["Дәрiхана"]}, "смешаны кириллица и латиница"),  # латинская i
        ({"answers": [unicodedata.normalize("NFD", "Ай")]}, "NFC"),  # й = и + знак краткости
        ({"answers": ["Pharmacy"]}, "нет кириллицы"),
    ],
)
def test_catches_single_defect(check, overrides: Row, expected: str) -> None:
    report = check({**row(1), **overrides})
    assert any(expected in e for e in report.errors), report.errors


@pytest.mark.parametrize(
    ("bad", "expected"),
    [
        (row(1, "prices.price", answers=["тысяча"]), "нет цифр"),
        (row(1, "signs.read_latin", answers=["Магнум"]), "нет латиницы"),
        (row(1, "signs.read_ru", answers=["Дәріхана"]), "есть казахские буквы"),
        (row(1, "packages.name", target_lang="cyr", answers=["Сүт"]), "есть казахские буквы"),
        (unanswerable(1, "signs.read_kk", "none"), "должно быть kk"),
        (unanswerable(1, "packages.name", "kk"), "должно быть none"),
    ],
)
def test_catches_answer_and_language_mismatch(check, bad: Row, expected: str) -> None:
    report = check(bad)
    assert any(expected in e for e in report.errors), report.errors


def test_variants_after_the_first_may_use_another_alphabet(check) -> None:
    ok = row(1, "transport.destination", target_lang="ru", answers=["Аэропорт", "Әуежай"])
    assert check(ok).errors == []


def test_bilingual_sign_may_have_kk_and_ru_questions(check) -> None:
    report = check(row(1), row(1, "signs.read_ru", answers=["Аптека"]), row(2))
    assert report.errors == []
    assert "Строк разметки: 3 (фото: 2)" in report.text()
    assert report.not_annotated == 3


@pytest.mark.parametrize(
    ("extra", "expected"),
    [
        ([row(1, annotator="A02")], "вопрос signs.read_kk для этого фото уже есть в строке 1"),
        ([row(1, "signs.number", answers=["12"])], "второй вопрос разрешён только"),
        ([row(1, "transport.read_ru", answers=["Выход"])], "второй вопрос разрешён только"),
        (
            [row(1, "signs.read_ru", answers=["Аптека"], capture="clean")],
            "capture: clean, а в строке 1 blind_like",
        ),
        (
            [
                row(1, "signs.read_ru", answers=["Аптека"]),
                row(1, "signs.read_latin", answers=["Magnum"]),
            ],
            "annotations.jsonl:3 kab_000001 image_id: фото уже размечено",
        ),
    ],
)
def test_other_second_questions_are_errors(check, extra: list[Row], expected: str) -> None:
    report = check(row(1), *extra)
    assert len(report.errors) == 1, report.errors
    assert expected in report.errors[0]


def test_category_and_capture_must_match_sorted_manifest(check) -> None:
    assert check(row(6)).ok
    report = check(row(6, "prices.price", answers=["100"], capture="clean"))
    assert [e.split(" ", 2)[2] for e in report.errors] == [
        "category: prices, а в манифесте signs",
        "capture: clean, а в манифесте blind_like",
    ]


def test_second_annotation_must_be_independent(check) -> None:
    main = (row(1), row(2), row(3))
    assert check(*main, second=[row(1, annotator="A02", answers=["Дәріхана №1"])]).ok

    report = check(
        *main,
        second=[
            row(1),  # тот же разметчик
            row(2, "signs.read_ru", annotator="A02", answers=["Аптека"]),  # другой вопрос
            row(4, annotator="A02"),  # нет в основной разметке
        ],
    )
    assert report.second_rows == 3
    assert len(report.errors) == 3
    assert "тем же разметчиком A01" in report.errors[0]
    assert "в основной разметке у фото нет вопроса signs.read_ru" in report.errors[1]
    assert "фото нет в основной разметке" in report.errors[2]

    pair = (row(1), row(1, "signs.read_ru", answers=["Аптека"]))
    second_pair = [{**r, "annotator": "A02"} for r in pair]
    report = check(*pair, second=second_pair)
    assert report.ok and report.second_rows == 2


def test_cli_exit_code(tmp_path: Path, check) -> None:
    runner = CliRunner()
    paths = [
        "--annotations",
        tmp_path / "annotations.jsonl",
        "--manifest",
        tmp_path / "manifest.csv",
    ]
    args = ["validate", *map(str, paths), "--second", str(tmp_path / "none.jsonl")]

    check(row(1))
    good = runner.invoke(app, args)
    assert good.exit_code == 0, good.output
    assert "Ошибок нет." in good.output

    check(row(1, group_id="g_000009"), "{")
    bad = runner.invoke(app, args)
    assert bad.exit_code == 1
    assert "Ошибок: 2" in bad.output

    missing = runner.invoke(app, ["validate", "--annotations", str(tmp_path / "нет.jsonl")])
    assert missing.exit_code == 1
