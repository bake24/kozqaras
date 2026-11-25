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
from kab.schemas import Annotation, TaskType
from kab.scoring import SCORING_VERSION, normalize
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


# --- Подсчёт совпадений (2.6) ---------------------------------------------------------
#
# Пара = (image_id, template_id) из выборки, размеченная обоими. Совпадение:
# - оба согласны, есть ли ответ на фото (answerable);
# - если ответ есть: yes_no — одинаковый yes/no; остальные — хотя бы один вариант ответа
#   второго совпадает с одним из вариантов основного после scoring.normalize (та же
#   нормализация, что и у метрики моделей, правила в docstring scoring.py).
# «Строго» — совпадают основные (первые) ответы. Тип вопроса берётся из шаблона, а не из
# строки: у строки «ответа нет» task_type = unanswerable. Ниже THRESHOLD в типе вопроса =
# инструкция для этого типа неоднозначна (план, 2.6): правим её и переразмечаем тип.

THRESHOLD = 0.90


def agreement_file(annotator: str, results: Path = paths.RESULTS) -> Path:
    return results / "agreement" / f"second_{annotator}.json"


def disagreement(main: Annotation, second: Annotation, yes_no: bool) -> str | None:
    """None, если разметки совпали; иначе причина: answerable или answer."""
    if main.answerable != second.answerable:
        return "answerable"
    if not main.answerable:
        return None
    if yes_no:
        return None if main.answers[0].lower() == second.answers[0].lower() else "answer"
    a = {normalize(x) for x in main.answers} - {""}
    b = {normalize(x) for x in second.answers} - {""}
    return None if a & b else "answer"


def _strict(main: Annotation, second: Annotation) -> bool:
    if main.answerable != second.answerable:
        return False
    return not main.answerable or normalize(main.answers[0]) == normalize(second.answers[0])


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% интервал Уилсона для доли k/n; (0, 1) при n = 0."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / d
    return max(0.0, c - h), min(1.0, c + h)


def cohen_kappa(pairs: list[tuple[bool, bool]]) -> float | None:
    """Каппа Коэна для двух бинарных разметок; None, если она не определена."""
    n = len(pairs)
    if n == 0:
        return None
    po = sum(a == b for a, b in pairs) / n
    pa, pb = sum(a for a, _ in pairs) / n, sum(b for _, b in pairs) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return None if pe == 1 else (po - pe) / (1 - pe)


def _share(k: int, n: int) -> dict[str, object]:
    lo, hi = wilson(k, n)
    return {
        "n": n,
        "agree": k,
        "share": k / n if n else None,
        "lo": lo,
        "hi": hi,
        "below_threshold": bool(n) and k / n < THRESHOLD,
    }


def compute_agreement(
    main_rows: list[Annotation],
    second_rows: list[Annotation],
    images: list[str],
    templates: TemplateSet,
) -> dict[str, dict[str, object]]:
    """Сводка совпадений по каждому второму разметчику (ключ — его код)."""
    wanted = set(images)
    main = {(a.image_id, a.template_id): a for a in main_rows if a.image_id in wanted}
    by_annotator: dict[str, dict[tuple[str, str], Annotation]] = defaultdict(dict)
    for s in second_rows:
        by_annotator[s.annotator][(s.image_id, s.template_id)] = s
    out: dict[str, dict[str, object]] = {}
    for annotator, rows in sorted(by_annotator.items()):
        agree = strict = 0
        by_type: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        by_cat: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        reasons: dict[str, int] = defaultdict(int)
        lang = [0, 0]
        cond = [0, 0]
        answerable_pairs: list[tuple[bool, bool]] = []
        disagreements = []
        for key in sorted(main):
            s = rows.get(key)
            if s is None:
                continue
            m = main[key]
            t = templates.get(m.template_id)
            assert t is not None, m.template_id
            ttype = t.task_type.value
            why = disagreement(m, s, t.task_type is TaskType.YES_NO)
            ok = why is None
            agree += ok
            strict += _strict(m, s)
            for bucket, k in ((by_type, ttype), (by_cat, m.category.value)):
                bucket[k][0] += ok
                bucket[k][1] += 1
            answerable_pairs.append((m.answerable, s.answerable))
            cond[0] += set(m.conditions) == set(s.conditions)
            cond[1] += 1
            if m.answerable and s.answerable and m.target_lang and s.target_lang:
                lang[0] += m.target_lang == s.target_lang
                lang[1] += 1
            if why:
                reasons[why] += 1
                disagreements.append(
                    {
                        "image_id": m.image_id,
                        "template_id": m.template_id,
                        "task_type": ttype,
                        "reason": why,
                        "main": {"answerable": m.answerable, "answers": m.answers},
                        "second": {"answerable": s.answerable, "answers": s.answers},
                    }
                )
        n = len(answerable_pairs)
        missing = sorted(f"{i} {t}" for i, t in main if (i, t) not in rows)
        out[annotator] = {
            "pairs": n,
            "missing": missing,
            "total": _share(agree, n),
            "strict_primary": _share(strict, n),
            "answerable_kappa": cohen_kappa(answerable_pairs),
            "by_task_type": {k: _share(*v) for k, v in sorted(by_type.items())},
            "by_category": {k: _share(*v) for k, v in sorted(by_cat.items())},
            "reasons": dict(sorted(reasons.items())),
            "target_lang": _share(*lang),
            "conditions_exact": _share(*cond),
            "disagreements": disagreements,
        }
    return out


def agreement_report(
    main: Path = paths.ANNOTATIONS_JSONL,
    second: Path = paths.ANNOTATIONS_SECOND_JSONL,
    sample_path: Path = SAMPLE_JSON,
    templates_path: Path = paths.QUESTION_TEMPLATES_YAML,
    results: Path = paths.RESULTS,
    now: datetime | None = None,
) -> dict[str, Path]:
    """Считает совпадения и пишет results/agreement/second_<код>.json. Бесплатно, повторяемо."""
    if not second.is_file():
        raise SecondError(f"Нет {second.name}: сначала kab second-import")
    if not sample_path.is_file():
        raise SecondError(f"Нет {sample_path.name}: выборка не создана")
    images = list(json.loads(sample_path.read_text(encoding="utf-8"))["images"])
    summary = compute_agreement(
        load_rows(main), load_rows(second), images, load_templates(templates_path)
    )
    written = {}
    for annotator, body in summary.items():
        path = agreement_file(annotator, results)
        write_json_atomic(
            path,
            {
                "annotator": annotator,
                "created_at": (now or datetime.now(UTC)).isoformat(),
                "threshold": THRESHOLD,
                "scoring_version": SCORING_VERSION,
                "main_sha256": hashlib.sha256(main.read_bytes()).hexdigest(),
                "second_sha256": hashlib.sha256(second.read_bytes()).hexdigest(),
                "sample_images": len(images),
                **body,
            },
        )
        written[annotator] = path
    return written
