"""Локальная страница разметки. Задача 2.3.

`kab annotate --annotator A01` поднимает сервер на 127.0.0.1: фото крупно, вопросы
из шаблонов его категории, поля ответа. Каждая строка до записи проходит те же проверки,
что и `kab validate` (validate.check_row, check_second_question): ошибочная строка
не сохраняется, ошибки показываются на странице.

Правила:
- Сервер слушает только этот компьютер, фото никуда не уходят (как у `kab sort`).
- Разметчик заполняет: вопрос, ответы, язык ответа, «определить невозможно», условия.
  Тексты вопроса, тип вопроса, group_id, фотограф, город, категория и тип съёмки
  подставляются из шаблона и манифеста.
- Файл переписывается атомарно; строка с тем же (image_id, template_id) заменяется.
- `--second`: вторая разметка (задача 2.6) в annotations_second.jsonl. Только фото
  с основной разметкой, тот же вопрос, другой разметчик; чужие ответы не показываются.
"""

from __future__ import annotations

import json
import threading
from http import HTTPStatus
from pathlib import Path
from urllib.parse import urlparse

from pydantic import ValidationError

from kab.audit import is_retired
from kab.config import TemplateSet, load_templates
from kab.paths import (
    ANNOTATIONS_JSONL,
    ANNOTATIONS_SECOND_JSONL,
    MANIFEST_CSV,
    QUESTION_TEMPLATES_YAML,
    RAW,
)
from kab.schemas import Annotation, Condition, ManifestRow, TargetLang, TaskType
from kab.sorting import SortingServer, _Handler
from kab.storage import read_csv, read_jsonl, write_text_atomic
from kab.validate import ANNOTATOR_CODE, check_row, check_second_question

PAGE = Path(__file__).with_name("annotating_page.html")
DEFAULT_PORT = 8766
_write_lock = threading.Lock()


class AnnotationRejected(ValueError):
    """Строка не прошла проверку. errors показываются на странице списком."""

    def __init__(self, errors: list[str]) -> None:
        super().__init__("; ".join(errors))
        self.errors = errors


def load_rows(path: Path) -> list[Annotation]:
    return read_jsonl(path, Annotation) if path.is_file() else []


def _write_rows(path: Path, rows: list[Annotation]) -> None:
    write_text_atomic(path, "".join(r.model_dump_json() + "\n" for r in rows))


def _usable(manifest: Path) -> dict[str, ManifestRow]:
    return {
        r.image_id: r
        for r in read_csv(manifest, ManifestRow)
        if not r.excluded and not is_retired(r) and r.category is not None
    }


def build_annotation(
    payload: dict, photo: ManifestRow, templates: TemplateSet, annotator: str
) -> Annotation:
    """Строка разметки из полей формы. Остальное берётся из шаблона и манифеста."""
    t = templates.get(str(payload.get("template_id", "")))
    if t is None:
        raise AnnotationRejected(["Выбери вопрос из списка"])
    if photo.category is None:
        raise AnnotationRejected(["Фото не отсортировано: поставь категорию в kab sort"])
    if photo.capture is None:
        raise AnnotationRejected(["У фото не указан тип съёмки: поставь его в kab sort"])
    answerable = bool(payload.get("answerable", True))
    answers = [str(a).strip() for a in payload.get("answers", []) if str(a).strip()]
    if not answerable:
        target_lang = t.unanswerable_lang.value
    elif len(t.target_langs) == 1:
        target_lang = t.target_langs[0].value
    else:
        target_lang = payload.get("target_lang") or ""
        if not target_lang:
            raise AnnotationRejected(["Выбери язык ответа"])
    try:
        return Annotation(
            image_id=photo.image_id,
            group_id=photo.group_id,
            category=photo.category,
            task_type=t.task_type if answerable else TaskType.UNANSWERABLE,
            template_id=t.id,
            question_kk=t.kk,
            question_ru=t.ru,
            question_en=t.en,
            target_lang=target_lang,
            answers=answers if answerable else [],
            answerable=answerable,
            conditions=payload.get("conditions", []),
            capture=photo.capture,
            city=photo.city,
            photographer=photo.photographer,
            annotator=annotator,
        )
    except ValidationError as e:
        messages = [err["msg"].removeprefix("Value error, ") for err in e.errors()]
        raise AnnotationRejected(messages) from None


def save_annotation(
    path: Path,
    manifest: Path,
    templates: TemplateSet,
    payload: dict,
    annotator: str,
    main: Path | None = None,
) -> Annotation:
    """Проверяет и записывает одну строку. main задан = это вторая разметка к нему."""
    with _write_lock:
        photos = {r.image_id: r for r in read_csv(manifest, ManifestRow)}
        photo = photos.get(str(payload.get("image_id", "")))
        if photo is None:
            raise AnnotationRejected(["Такого фото нет в манифесте"])
        item = build_annotation(payload, photo, templates, annotator)
        errors = check_row(item, templates, photos)
        rows = load_rows(path)
        others = [
            (n, r)
            for n, r in enumerate(rows, start=1)
            if r.image_id == item.image_id and r.template_id != item.template_id
        ]
        if others:
            errors += check_second_question(others, item, templates)
        if main is not None:
            first = next(
                (
                    r
                    for r in load_rows(main)
                    if (r.image_id, r.template_id) == (item.image_id, item.template_id)
                ),
                None,
            )
            if first is None:
                errors.append("Во второй разметке только вопросы, которые есть в основной")
            elif first.annotator == annotator:
                errors.append(f"Основную разметку этого фото делал {annotator}: нужен другой")
        if errors:
            raise AnnotationRejected(errors)
        key = (item.image_id, item.template_id)
        if any((r.image_id, r.template_id) == key for r in rows):  # правка: на прежнем месте
            rows = [item if (r.image_id, r.template_id) == key else r for r in rows]
        else:
            rows.append(item)
        _write_rows(path, rows)
    return item


def delete_annotation(path: Path, image_id: str, template_id: str) -> bool:
    with _write_lock:
        rows = load_rows(path)
        kept = [r for r in rows if (r.image_id, r.template_id) != (image_id, template_id)]
        if len(kept) == len(rows):
            return False
        _write_rows(path, kept)
    return True


class AnnotationServer(SortingServer):
    def __init__(
        self,
        manifest: Path,
        raw_dir: Path,
        port: int,
        out: Path,
        templates: Path,
        annotator: str,
        main: Path | None,
        only: frozenset[str] | None = None,
    ) -> None:
        super().__init__(manifest, raw_dir, port, handler=_AnnotateHandler)
        self.out, self.templates_path, self.annotator, self.main = out, templates, annotator, main
        self.only = only

    def state(self) -> dict[str, object]:
        templates = load_templates(self.templates_path)
        photos = _usable(self.manifest)
        required: dict[str, list[str]] | None = None
        if self.main is not None:  # вторая разметка: только вопросы основной, без её ответов
            required = {}
            for r in load_rows(self.main):
                if r.image_id in photos and r.annotator != self.annotator:
                    required.setdefault(r.image_id, []).append(r.template_id)
            photos = {k: v for k, v in photos.items() if k in required}
        elif self.only:  # проверка своей разметки: только уже размеченные вопросы этих шаблонов
            required = {}
            for r in load_rows(self.out):
                if r.image_id in photos and r.template_id in self.only:
                    required.setdefault(r.image_id, []).append(r.template_id)
            photos = {k: v for k, v in photos.items() if k in required}
        return {
            "annotator": self.annotator,
            "file": self.out.name,
            "second": self.main is not None,
            "required": required,
            "photos": [
                p.model_dump(mode="json", include={"image_id", "category", "capture", "group_id"})
                for p in sorted(photos.values(), key=lambda p: p.image_id)
            ],
            "templates": [t.model_dump(mode="json") for t in templates.templates],
            "rows": [r.model_dump(mode="json") for r in load_rows(self.out)],
            "conditions": [c.value for c in Condition],
            "langs": [x.value for x in TargetLang],
        }


class _AnnotateHandler(_Handler):
    server: AnnotationServer

    def do_GET(self) -> None:
        if not self._is_local():
            return self._error(HTTPStatus.FORBIDDEN, "Только с этого компьютера")
        url = urlparse(self.path)
        if url.path == "/":
            page = PAGE.read_text(encoding="utf-8").replace("__TOKEN__", self.server.token)
            return self._send(page.encode("utf-8"), "text/html; charset=utf-8")
        if url.path == "/api/state":
            return self._json(self.server.state())
        return super().do_GET()  # /img/<image_id>

    def do_POST(self) -> None:
        if not self._is_local() or self.headers.get("X-Kab-Token") != self.server.token:
            return self._error(HTTPStatus.FORBIDDEN, "Страница устарела: обнови её (F5)")
        path = urlparse(self.path).path
        try:
            payload = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
            if not isinstance(payload, dict):
                raise TypeError
            if path == "/api/annotation":
                templates = load_templates(self.server.templates_path)
                item = save_annotation(
                    self.server.out,
                    self.server.manifest,
                    templates,
                    payload,
                    self.server.annotator,
                    self.server.main,
                )
                return self._json(item.model_dump(mode="json"))
            if path == "/api/delete":
                done = delete_annotation(
                    self.server.out, str(payload["image_id"]), str(payload["template_id"])
                )
                return self._json({"deleted": done})
        except AnnotationRejected as e:
            return self._json({"errors": e.errors}, HTTPStatus.BAD_REQUEST)
        except (ValueError, KeyError, TypeError):
            return self._json({"errors": ["Непонятный запрос"]}, HTTPStatus.BAD_REQUEST)
        except OSError:
            return self._json(
                {"errors": [f"Не удалось записать {self.server.out.name}: он открыт в программе?"]},
                HTTPStatus.CONFLICT,
            )
        self._error(HTTPStatus.NOT_FOUND, "Нет такой страницы")


def make_server(
    annotator: str,
    second: bool = False,
    manifest: Path = MANIFEST_CSV,
    raw_dir: Path = RAW,
    port: int = DEFAULT_PORT,
    templates: Path = QUESTION_TEMPLATES_YAML,
    out: Path | None = None,
    main: Path = ANNOTATIONS_JSONL,
    only: list[str] | None = None,
) -> AnnotationServer:
    """Сервер разметки. second=True пишет вторую разметку и сверяется с main.

    only: показать только уже размеченные вопросы этих шаблонов (проверка по новому правилу).
    """
    if not ANNOTATOR_CODE.match(annotator):
        raise ValueError(f"Код разметчика вида A01, а не {annotator!r}")
    if only:
        known = {tp.id for tp in load_templates(templates).templates}
        bad = [x for x in only if x not in known]
        if bad:
            raise ValueError(f"Нет таких шаблонов: {', '.join(bad)}")
        if second:
            raise ValueError("--template только для основной разметки")
    if out is None:
        out = ANNOTATIONS_SECOND_JSONL if second else ANNOTATIONS_JSONL
    return AnnotationServer(
        manifest,
        raw_dir,
        port,
        out,
        templates,
        annotator,
        main if second else None,
        frozenset(only) if only else None,
    )
