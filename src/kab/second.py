"""Вторая независимая разметка 15% фото. Задача 2.6.

Второй разметчик работает не на этом компьютере, поэтому получает офлайн-пакет:
- выборка (select_second): 15% размеченных фото, в каждой категории свои 15%,
  порядок внутри категории sha256("<seed>:<image_id>"); записывается один раз
  в data/manifests/second_sample.json и больше не меняется;
- пакет (build_package): data/second/<код>_<дата>/ и zip рядом. В нём только копии
  из data/work/ (без метаданных, лица и номера размыты), страница index.html, которая
  работает без интернета, и инструкция по разметке. Ответов основной разметки в пакете нет:
  вторая разметка независимая;
- страница хранит ответы в браузере и выгружает один файл second_<код>.json;
- импорт (import_answers): каждая строка проходит те же проверки, что и на странице
  разметки (annotating.save_annotation с main=annotations.jsonl), и пишется
  в annotations_second.jsonl. Повторный импорт того же файла заменяет строки, а не дублирует.

Пакет отправляет человек лично второму разметчику, не в публичный сервис.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

from kab import paths
from kab.annotating import AnnotationRejected, load_rows, save_annotation
from kab.config import TemplateSet, load_templates
from kab.schemas import Annotation
from kab.storage import write_json_atomic, write_text_atomic
from kab.validate import ANNOTATOR_CODE

FRACTION = 0.15
SEED = 0
FORMAT = "kab-second-v1"
SAMPLE_JSON = paths.MANIFESTS / "second_sample.json"
PACKAGES = paths.DATA / "second"
PAGE = Path(__file__).with_name("second_page.html")
GUIDE = paths.ROOT / "docs" / "annotation_guide.md"


class SecondError(ValueError):
    pass


def _rank(seed: int, image_id: str) -> str:
    return hashlib.sha256(f"{seed}:{image_id}".encode()).hexdigest()


def select_second(
    annotations: list[Annotation], fraction: float = FRACTION, seed: int = SEED
) -> list[str]:
    """Фото для второй разметки: в каждой категории round(доля × число фото), не меньше 1."""
    by_cat: dict[str, set[str]] = defaultdict(set)
    for a in annotations:
        by_cat[a.category.value].add(a.image_id)
    chosen: list[str] = []
    for _, ids in sorted(by_cat.items()):
        k = max(1, round(fraction * len(ids)))
        chosen += sorted(ids, key=lambda i: _rank(seed, i))[:k]
    return sorted(chosen)


def ensure_sample(
    annotations_path: Path = paths.ANNOTATIONS_JSONL, out: Path = SAMPLE_JSON
) -> tuple[list[str], bool]:
    """(фото выборки, создана ли сейчас). Записанная выборка не пересобирается."""
    if out.is_file():
        return list(json.loads(out.read_text(encoding="utf-8"))["images"]), False
    images = select_second(load_rows(annotations_path))
    write_json_atomic(
        out,
        {
            "fraction": FRACTION,
            "seed": SEED,
            "created_at": datetime.now(UTC).isoformat(),
            "annotations_sha256": hashlib.sha256(annotations_path.read_bytes()).hexdigest(),
            "images": images,
        },
    )
    return images, True


def tasks_for(
    images: list[str], annotations: list[Annotation], templates: TemplateSet
) -> list[dict[str, object]]:
    """Задания для страницы: фото и вопросы основной разметки, без её ответов."""
    wanted = set(images)
    out = []
    for a in sorted(annotations, key=lambda a: (a.image_id, a.template_id)):
        if a.image_id not in wanted:
            continue
        t = templates.get(a.template_id)
        assert t is not None, a.template_id
        out.append(
            {
                "image_id": a.image_id,
                "category": a.category.value,
                "template_id": t.id,
                "task_type": t.task_type.value,
                "target_langs": [x.value for x in t.target_langs],
                "question_kk": t.kk,
                "question_ru": t.ru,
            }
        )
    return out


def build_package(
    annotator: str,
    annotations_path: Path = paths.ANNOTATIONS_JSONL,
    work_dir: Path = paths.WORK,
    out_root: Path = PACKAGES,
    sample_path: Path = SAMPLE_JSON,
    templates: TemplateSet | None = None,
    today: str | None = None,
) -> Path:
    """Собирает папку пакета и zip рядом. Возвращает путь к zip."""
    if not ANNOTATOR_CODE.fullmatch(annotator):
        raise SecondError(f"Код разметчика вида A02, а не {annotator!r}")
    annotations = load_rows(annotations_path)
    if annotator in {a.annotator for a in annotations}:
        raise SecondError(f"{annotator} делал основную разметку: вторая должна быть от другого")
    images, _ = ensure_sample(annotations_path, sample_path)
    tasks = tasks_for(images, annotations, templates or load_templates())
    name = f"{annotator}_{today or datetime.now(UTC).strftime('%Y%m%d')}"
    folder = paths.ensure_writable(out_root / name)
    if folder.exists():
        shutil.rmtree(folder)
    (folder / "photos").mkdir(parents=True)
    for image_id in images:
        src = paths.work_image(image_id, work_dir)
        if not src.is_file():
            raise SecondError(f"Нет {src}: сначала kab privacy и проверка размытия")
        shutil.copyfile(src, folder / "photos" / src.name)
    payload = {
        "format": FORMAT,
        "annotator": annotator,
        "conditions": ["blur", "glare", "tilt", "cropped", "low_light", "far", "occluded"],
        "tasks": tasks,
    }
    page = PAGE.read_text(encoding="utf-8").replace(
        "/*__DATA__*/null", json.dumps(payload, ensure_ascii=False)
    )
    write_text_atomic(folder / "index.html", page)
    shutil.copyfile(GUIDE, folder / "annotation_guide.md")
    write_text_atomic(
        folder / "README.txt",
        "Вторая разметка kaz-assist-bench\n\n"
        "1. Распакуй архив и открой index.html в Chrome или Edge (интернет не нужен).\n"
        "2. Сначала прочитай annotation_guide.md: там правила ответов.\n"
        "3. Ответы сохраняются в браузере сами. Когда закончишь, нажми «Скачать файл ответов»\n"
        f"   и пришли файл second_{annotator}.json обратно.\n"
        "4. Фото никуда не выкладывай и не пересылай другим: это данные проекта.\n",
    )
    archive = shutil.make_archive(str(folder), "zip", root_dir=folder.parent, base_dir=folder.name)
    return Path(archive)


def import_answers(
    answers_file: Path,
    manifest: Path = paths.MANIFEST_CSV,
    out: Path = paths.ANNOTATIONS_SECOND_JSONL,
    main: Path = paths.ANNOTATIONS_JSONL,
    templates_path: Path = paths.QUESTION_TEMPLATES_YAML,
) -> tuple[int, list[str]]:
    """(записано строк, ошибки по строкам). Строка с ошибкой не пишется."""
    data = json.loads(answers_file.read_text(encoding="utf-8"))
    if data.get("format") != FORMAT:
        raise SecondError(f"Это не файл ответов второй разметки ({FORMAT})")
    annotator = str(data.get("annotator", ""))
    templates = load_templates(templates_path)
    saved, problems = 0, []
    for item in data.get("items", []):
        key = f"{item.get('image_id')} {item.get('template_id')}"
        try:
            save_annotation(out, manifest, templates, item, annotator, main=main)
            saved += 1
        except AnnotationRejected as e:
            problems.append(f"{key}: {'; '.join(e.errors)}")
    return saved, problems
