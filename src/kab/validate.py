"""Проверка файла разметки. Задача 2.9.

Ничего не пишет и не исправляет: только читает и возвращает список ошибок.
Собирает все ошибки файла за один проход, каждая с номером строки.

Что проверяется:
- схема Annotation (schemas.py): нет пустых полей, значения из разрешённых списков;
- шаблон: template_id есть в configs/question_templates.yaml, три текста вопроса совпадают
  с ним буква в букву, категория, тип вопроса и язык ответа согласованы с шаблоном;
- манифест: image_id существует и не исключён, group_id, фотограф и город те же;
- ответы: основной ответ answers[0] соответствует target_lang, в одном слове нет смеси
  кириллицы и латиницы (латинская i вместо казахской і портит главную метрику);
- файл: у фото одна строка; две только для двуязычной надписи (read_kk + read_ru);
- категория и тип съёмки совпадают с манифестом, если там проставлены (сортировка 1.3);
- вторая разметка (annotations_second.jsonl, задача 2.6): то же фото и тот же вопрос,
  что в основной, но другой разметчик.

Готово, когда: валидатор ловит заведомо битый файл (tests/test_validate.py).
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import ValidationError

from kab.config import TemplateSet, load_templates
from kab.paths import ANNOTATIONS_JSONL, MANIFEST_CSV, QUESTION_TEMPLATES_YAML
from kab.schemas import (
    YES_NO_ANSWERS,
    Annotation,
    ManifestRow,
    QuestionLang,
    TargetLang,
    TaskType,
)
from kab.scoring import KAZAKH_SPECIFIC
from kab.storage import read_csv, scan_jsonl

ANNOTATOR_CODE = re.compile(r"^A\d{2}$")  # в датасет идут только коды, не имена
_WORD = re.compile(r"[^\W\d_]+")  # подряд идущие буквы любого алфавита
_CYRILLIC_LANGS = (TargetLang.KK, TargetLang.RU, TargetLang.CYR)
Key = tuple[str, str]  # (image_id, template_id): одна строка разметки


# ---------------------------------------------------------------- проверки одной строки


def _scripts(text: str) -> set[str]:
    """Алфавиты букв в тексте: {"CYRILLIC", "LATIN"}. Прочие алфавиты не учитываются."""
    found = set()
    for ch in text:
        if ch.isalpha():
            script = unicodedata.name(ch, "").split(" ")[0]
            if script in ("CYRILLIC", "LATIN"):
                found.add(script)
    return found


def check_answers(a: Annotation) -> list[str]:
    """Ответы написаны тем алфавитом, который заявлен в target_lang."""
    errors = []
    for answer in a.answers:
        if unicodedata.normalize("NFC", answer) != answer:
            errors.append(f"answers: {answer!r} не в форме NFC (буква набрана составным знаком)")
        mixed = [w for w in _WORD.findall(answer) if len(_scripts(w)) > 1]
        if mixed:
            errors.append(
                f"answers: в слове {mixed[0]!r} смешаны кириллица и латиница "
                "(частая причина: латинская i вместо казахской і)"
            )
    if not a.answers:
        return errors
    if a.task_type is TaskType.YES_NO:
        if len(a.answers) != 1 or a.answers[0] not in YES_NO_ANSWERS:
            errors.append(
                f"answers: у вопроса yes_no ровно один ответ: yes или no, а не {a.answers}"
            )
        return errors

    primary, lang = a.answers[0], a.target_lang
    scripts = _scripts(primary)
    if lang is TargetLang.DIGITS and not any(ch.isdigit() for ch in primary):
        errors.append(f"answers: target_lang=digits, но в основном ответе {primary!r} нет цифр")
    if lang is TargetLang.LATIN and "LATIN" not in scripts:
        errors.append(f"answers: target_lang=latin, но в основном ответе {primary!r} нет латиницы")
    if lang in _CYRILLIC_LANGS and "CYRILLIC" not in scripts:
        errors.append(
            f"answers: target_lang={lang.value}, но в основном ответе {primary!r} нет кириллицы"
        )
    if lang in (TargetLang.RU, TargetLang.CYR) and any(ch in KAZAKH_SPECIFIC for ch in primary):
        errors.append(
            f"answers: target_lang={lang.value}, но в основном ответе {primary!r} "
            "есть казахские буквы: это kk"
        )
    return errors


def check_template(a: Annotation, templates: TemplateSet) -> list[str]:
    """Вопрос взят из шаблона и согласован с ним."""
    t = templates.get(a.template_id)
    if t is None:
        return [f"template_id: шаблона {a.template_id!r} нет в question_templates.yaml"]
    errors = []
    if a.category is not t.category:
        errors.append(
            f"category: {a.category.value}, а шаблон {t.id} относится к {t.category.value}"
        )
    for lang in QuestionLang:
        if a.question(lang) != t.question(lang):
            errors.append(f"question_{lang.value}: текст не совпадает с шаблоном {t.id}")
    if a.answerable:
        if a.task_type is not t.task_type:
            errors.append(
                f"task_type: {a.task_type.value}, а у шаблона {t.id} тип {t.task_type.value}"
            )
        if a.target_lang not in t.target_langs:
            allowed = ", ".join(x.value for x in t.target_langs)
            errors.append(
                f"target_lang: {a.target_lang.value}, шаблон {t.id} допускает только: {allowed}"
            )
    elif a.target_lang is not t.unanswerable_lang:
        errors.append(
            f"target_lang: у примера без ответа с шаблоном {t.id} должно быть "
            f"{t.unanswerable_lang.value}, а не {a.target_lang.value}"
        )
    return errors


def check_manifest(a: Annotation, manifest: dict[str, ManifestRow]) -> list[str]:
    """Фото существует, не исключено, и поля из манифеста переписаны без изменений."""
    row = manifest.get(a.image_id)
    if row is None:
        return ["image_id: такого фото нет в манифесте"]
    errors = []
    if row.excluded:
        errors.append(f"image_id: фото исключено в манифесте ({row.exclude_reason})")
    for name in ("group_id", "photographer", "city"):
        ours, theirs = getattr(a, name), getattr(row, name)
        if ours != theirs:
            errors.append(f"{name}: {ours!r}, а в манифесте {theirs!r}")
    for name in ("category", "capture"):  # в манифесте появляются после сортировки 1.3
        ours, theirs = getattr(a, name), getattr(row, name)
        if theirs is not None and ours is not theirs:
            errors.append(f"{name}: {ours.value}, а в манифесте {theirs.value}")
    return errors


def check_row(a: Annotation, templates: TemplateSet, manifest: dict[str, ManifestRow]) -> list[str]:
    errors = check_template(a, templates) + check_manifest(a, manifest) + check_answers(a)
    if not ANNOTATOR_CODE.match(a.annotator):
        errors.append(f"annotator: {a.annotator!r} не код вида A01")
    return errors


# ---------------------------------------------------------------- проверка файлов


@dataclass
class ValidationReport:
    errors: list[str] = field(default_factory=list)
    rows: list[Annotation] = field(default_factory=list)  # основная разметка, прошедшая схему
    second_rows: int = 0
    not_annotated: int = 0  # пригодные фото манифеста, у которых ещё нет разметки

    @property
    def ok(self) -> bool:
        return not self.errors

    def text(self) -> str:
        """Сводка по прочитанным строкам: прогресс разметки и квоты плана."""

        def counts(title: str, c: Counter[str]) -> str:
            return f"  {title}: " + ", ".join(f"{k} {v}" for k, v in sorted(c.items()))

        n, photos = len(self.rows), len({r.image_id for r in self.rows})
        unanswerable = sum(not r.answerable for r in self.rows)
        share = f" ({unanswerable / n:.0%})" if n else ""
        return "\n".join(
            [
                f"Строк разметки: {n} (фото: {photos}), вторая разметка: {self.second_rows}, "
                f"фото без разметки: {self.not_annotated}",
                counts("По категориям", Counter(r.category.value for r in self.rows)),
                counts("По языку ответа", Counter(r.target_lang.value for r in self.rows)),
                f"  «Определить невозможно»: {unanswerable}{share}",
            ]
        )


def _schema_errors(e: Exception) -> list[str]:
    if isinstance(e, ValidationError):
        return [f"{'.'.join(map(str, err['loc'])) or 'строка'}: {err['msg']}" for err in e.errors()]
    return [f"строка не читается как JSON: {e}"]


def _is_language_pair(a: Annotation, b: Annotation, templates: TemplateSet) -> bool:
    """read_kk + read_ru одной категории: двуязычная надпись на одном фото."""
    ta, tb = templates.get(a.template_id), templates.get(b.template_id)
    if ta is None or tb is None or ta.category is not tb.category:
        return False
    if ta.task_type is not TaskType.READ_TEXT or tb.task_type is not TaskType.READ_TEXT:
        return False
    return {ta.target_langs, tb.target_langs} == {(TargetLang.KK,), (TargetLang.RU,)}


def check_second_question(
    earlier: list[tuple[int, Annotation]], item: Annotation, templates: TemplateSet
) -> list[str]:
    """Фото уже размечено. Вторая строка допустима только как пара kk + ru."""
    same = next((n for n, a in earlier if a.template_id == item.template_id), None)
    if same is not None:
        return [f"template_id: вопрос {item.template_id} для этого фото уже есть в строке {same}"]
    line_no, first = earlier[0]
    if len(earlier) > 1 or not _is_language_pair(first, item, templates):
        return [
            f"image_id: фото уже размечено в строке {line_no} ({first.template_id}); второй "
            "вопрос разрешён только для двуязычной надписи: read_kk + read_ru одной категории"
        ]
    if first.capture is not item.capture:
        return [f"capture: {item.capture.value}, а в строке {line_no} {first.capture.value}"]
    return []


def _scan(
    path: Path, templates: TemplateSet, manifest: dict[str, ManifestRow], errors: list[str]
) -> dict[Key, Annotation]:
    """Проверяет строки одного файла, дописывает ошибки. Возвращает принятые строки по ключу."""
    by_photo: dict[str, list[tuple[int, Annotation]]] = {}
    for line_no, item in scan_jsonl(path, Annotation):
        where = f"{path.name}:{line_no}"
        if isinstance(item, Exception):
            errors.extend(f"{where} {msg}" for msg in _schema_errors(item))
            continue
        where = f"{where} {item.image_id}"
        errors.extend(f"{where} {msg}" for msg in check_row(item, templates, manifest))
        earlier = by_photo.setdefault(item.image_id, [])
        conflicts = check_second_question(earlier, item, templates) if earlier else []
        errors.extend(f"{where} {msg}" for msg in conflicts)
        if not conflicts:
            earlier.append((line_no, item))
    return {(a.image_id, a.template_id): a for rows in by_photo.values() for _, a in rows}


def validate_annotations(
    annotations: Path = ANNOTATIONS_JSONL,
    manifest: Path = MANIFEST_CSV,
    templates: Path = QUESTION_TEMPLATES_YAML,
    second: Path | None = None,
) -> ValidationReport:
    """Проверяет разметку. report.ok = файл годен. Вторая разметка проверяется, если файл есть."""
    template_set = load_templates(templates)
    manifest_rows = {r.image_id: r for r in read_csv(manifest, ManifestRow)}
    report = ValidationReport()

    main = _scan(annotations, template_set, manifest_rows, report.errors)
    report.rows = list(main.values())
    annotated = {image_id for image_id, _ in main}
    report.not_annotated = sum(
        1 for r in manifest_rows.values() if not r.excluded and r.image_id not in annotated
    )

    if second is not None and second.is_file():
        extra = _scan(second, template_set, manifest_rows, report.errors)
        report.second_rows = len(extra)
        for key, b in extra.items():
            where = f"{second.name} {b.image_id}"
            a = main.get(key)
            if a is None and b.image_id in annotated:
                report.errors.append(
                    f"{where} template_id: в основной разметке у фото нет вопроса {b.template_id}"
                )
            elif a is None:
                report.errors.append(f"{where} image_id: фото нет в основной разметке")
            elif b.annotator == a.annotator:
                report.errors.append(
                    f"{where} annotator: вторая разметка сделана тем же разметчиком {a.annotator}"
                )
    return report
