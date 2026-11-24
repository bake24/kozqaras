"""Единственное место, где описаны пути проекта.

Все модули берут пути отсюда, а не собирают их сами. Запись в data/raw/ запрещена
на уровне кода: любая функция записи вызывает ensure_writable().
"""

from __future__ import annotations

import os
from pathlib import Path


def _find_root() -> Path:
    env = os.environ.get("KAB_ROOT")
    if env:
        return Path(env).resolve()
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    return Path.cwd().resolve()


ROOT = _find_root()

DATA = ROOT / "data"
RAW = DATA / "raw"  # оригиналы: только добавление через kab intake, существующие не меняются
INBOX = DATA / "inbox"  # сюда кладутся присланные фото до kab intake
ARCHIVE = DATA / "archive"  # исходные файлы после intake (не удаляются автоматически)
WORK = DATA / "work"  # копии без EXIF, с замазанными лицами и номерами
MANIFESTS = DATA / "manifests"  # manifest.csv, annotations.jsonl, splits.json

CONFIGS = ROOT / "configs"
PROMPTS = CONFIGS / "prompts"
MODELS_YAML = CONFIGS / "models.yaml"
QUESTION_TEMPLATES_YAML = CONFIGS / "question_templates.yaml"

RESULTS = ROOT / "results"
DOCS = ROOT / "docs"

MANIFEST_CSV = MANIFESTS / "manifest.csv"
SOURCES_CSV = MANIFESTS / "sources.csv"  # шаблон имени файла -> фотограф, город, передача
INTAKE_LOG = MANIFESTS / "intake_log.csv"  # откуда и под каким именем пришёл каждый файл
PHOTOGRAPHERS_CSV = MANIFESTS / "photographers.csv"  # код F01 -> имя; приватно, не публикуется
ANNOTATIONS_JSONL = MANIFESTS / "annotations.jsonl"  # итоговая разметка: строка на фото
# Вторая независимая разметка 15% фото (задача 2.6). Раннер этот файл не читает.
ANNOTATIONS_SECOND_JSONL = MANIFESTS / "annotations_second.jsonl"
SPLITS_JSON = MANIFESTS / "splits.json"
PRIVACY_JSONL = MANIFESTS / "privacy.jsonl"  # рамки размытия и отметки ручной проверки (1.6)
MODELS_DIR = DATA / "models"  # веса детекторов лиц и номеров (1.6), скачиваются один раз

IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".heic", ".heif", ".webp"})


class RawDataWriteError(PermissionError):
    """Попытка записать что-либо внутрь data/raw/."""


def _norm(path: Path) -> str:
    return os.path.normcase(str(Path(path).resolve()))


def is_inside(path: Path, parent: Path) -> bool:
    """True, если path совпадает с parent или лежит внутри него (без учёта регистра на Windows)."""
    p, q = _norm(path), _norm(parent)
    return p == q or p.startswith(q.rstrip(os.sep) + os.sep)


def ensure_writable(path: Path, *, raw: Path = RAW) -> Path:
    """Возвращает path, если в него можно писать. Иначе RawDataWriteError."""
    if is_inside(path, raw):
        raise RawDataWriteError(f"Запись в data/raw/ запрещена: {path}")
    return path


def ensure_data_dirs() -> None:
    for d in (RAW, WORK, MANIFESTS):
        d.mkdir(parents=True, exist_ok=True)


def results_file(model_key: str, prompt_version: str, results: Path = RESULTS) -> Path:
    """results/<модель>/<версия промпта>.jsonl (план, задача 3.1)."""
    return results / model_key / f"{prompt_version}.jsonl"


def scores_file(model_key: str, prompt_version: str, results: Path = RESULTS) -> Path:
    """results/<модель>/<версия промпта>.scores.jsonl: оценки строк (3.5), рядом .scores.csv."""
    return results / model_key / f"{prompt_version}.scores.jsonl"


def stats_file(
    prompt_version: str,
    question_lang: str,
    model_keys: list[str],
    results: Path = RESULTS,
    split: str = "all",
) -> Path:
    """results/stats/<промпт>_<язык>[_<часть>]__<модель+модель…>.json: таблица 3.6.

    Набор моделей входит в имя в том порядке, в каком их передали (он задаёт знак a − b):
    таблица по другому набору моделей не затирает эту. Часть разбиения (test, train, dev)
    входит в имя, если таблица не по всем фото.
    """
    if not model_keys:
        raise ValueError("Нужна хотя бы одна модель")
    part = "" if split == "all" else f"_{split}"
    return (
        results / "stats" / f"{prompt_version}_{question_lang}{part}__{'+'.join(model_keys)}.json"
    )


def work_image(image_id: str, work: Path = WORK) -> Path:
    """data/work/<image_id>.jpg: кадр без EXIF, с замазанными лицами и номерами (1.6).

    Модели получают только эти файлы: те же кадры, что уйдут в публикацию.
    """
    return work / f"{image_id}.jpg"
