"""Разбор ошибок по типам. Задача 3.9.

Выборка (sample_errors):
- источник — results/<модель>/<промпт>.scores.jsonl (3.5) и часть разбиения из splits.json
  по фото (4.6); по умолчанию только test: это анализ, а не подбор, промпт и правила по нему
  не меняются;
- ошибка — неверный ответ на вопрос с ответом (correct is False) или выдумка на фото
  без ответа (hallucinated is True);
- один вопрос фото (image_id, template_id) берётся один раз: из двух языков вопроса
  остаётся тот, у кого меньше sha256("<seed>:<модель>:<фото>:<шаблон>:<язык>");
- из всех ошибок берутся n первых по sha256("<seed>:<модель>:<фото>:<шаблон>") —
  случайно, но повторяемо;
- выборка записывается один раз и больше не меняется: повторный запуск берёт её из файла,
  даже если оценки пересчитали (иначе человек размечал бы движущуюся цель).

Разметка (save_label): человек отмечает один или несколько типов (ErrorType) и заметку.
Страница не показывает, какая модель ответила: тип ошибки не должен зависеть от имени.

Сводка (summarize): число ошибок каждого типа по моделям; у ошибки бывает несколько типов,
поэтому сумма по типам больше числа ошибок.
"""

from __future__ import annotations

import hashlib
import json
import threading
from collections import Counter
from datetime import UTC, datetime
from http import HTTPStatus
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from pydantic import ValidationError

from kab import paths
from kab.schemas import (
    Annotation,
    ErrorLabel,
    ErrorSample,
    ErrorType,
    ScoreRecord,
    Split,
    SplitManifest,
)
from kab.sorting import SortingServer, preview_jpeg
from kab.sorting import _Handler as _BaseHandler
from kab.storage import read_jsonl, write_text_atomic

N_DEFAULT = 50
SEED = 0
PAGE = Path(__file__).with_name("errors_page.html")
DEFAULT_PORT = 8768
_lock = threading.Lock()


class ErrorsError(ValueError):
    pass


def sample_file(model_key: str, prompt: str, split: str, results: Path = paths.RESULTS) -> Path:
    return results / "errors" / f"{model_key}_{prompt}_{split}.sample.jsonl"


def labels_file(model_key: str, prompt: str, split: str, results: Path = paths.RESULTS) -> Path:
    return results / "errors" / f"{model_key}_{prompt}_{split}.labels.jsonl"


def _rank(*parts: str) -> str:
    return hashlib.sha256(":".join(parts).encode()).hexdigest()


def is_error(r: ScoreRecord) -> bool:
    return (r.answerable and r.correct is False) or (not r.answerable and r.hallucinated is True)


def select_errors(
    scores: list[ScoreRecord],
    annotations: dict[tuple[str, str], Annotation],
    split: SplitManifest,
    part: Split,
    n: int = N_DEFAULT,
    seed: int = SEED,
) -> list[ErrorSample]:
    """n ошибок одной модели из части part; повторяемо при том же seed."""
    pool: dict[tuple[str, str], ScoreRecord] = {}
    for r in scores:
        if split.images.get(r.image_id) != part or not is_error(r):
            continue
        k = (r.image_id, r.template_id)
        rank = _rank(str(seed), r.model_key, r.image_id, r.template_id, r.question_lang.value)
        old = pool.get(k)
        if old is None or rank < _rank(
            str(seed), old.model_key, old.image_id, old.template_id, old.question_lang.value
        ):
            pool[k] = r
    chosen = sorted(
        pool.values(), key=lambda r: _rank(str(seed), r.model_key, r.image_id, r.template_id)
    )[:n]
    out = []
    for r in chosen:
        a = annotations.get((r.image_id, r.template_id))
        if a is None:
            raise ErrorsError(f"{r.image_id} {r.template_id}: нет в разметке, пересчитай kab score")
        out.append(
            ErrorSample(
                image_id=r.image_id,
                template_id=r.template_id,
                question_lang=r.question_lang,
                model_key=r.model_key,
                model_id=r.model_id,
                prompt_version=r.prompt_version,
                split=part,
                seed=seed,
                scoring_version=r.scoring_version,
                annotations_sha256=r.annotations_sha256,
                category=r.category,
                target_lang=r.target_lang,
                answerable=r.answerable,
                question=a.question_kk if r.question_lang.value == "kk" else a.question_ru,
                answers=r.answers,
                prediction=r.prediction,
                refused=r.refused,
                hallucinated=r.hallucinated,
            )
        )
    return out


def ensure_sample(
    model_key: str,
    prompt: str,
    part: Split = Split.TEST,
    n: int = N_DEFAULT,
    seed: int = SEED,
    results: Path = paths.RESULTS,
    splits_path: Path = paths.SPLITS_JSON,
    annotations_path: Path = paths.ANNOTATIONS_JSONL,
) -> tuple[list[ErrorSample], bool]:
    """(выборка, создана ли сейчас). Уже записанная выборка не пересобирается."""
    out = sample_file(model_key, prompt, part.value, results)
    if out.is_file():
        return read_jsonl(out, ErrorSample), False
    if not splits_path.is_file():
        raise ErrorsError(f"Нет {splits_path}: сначала kab split (4.6)")
    scores_path = paths.scores_file(model_key, prompt, results)
    if not scores_path.is_file():
        raise ErrorsError(f"Нет {scores_path}: сначала kab score {model_key} --prompt {prompt}")
    split = SplitManifest.model_validate_json(splits_path.read_text(encoding="utf-8"))
    anns = {(a.image_id, a.template_id): a for a in read_jsonl(annotations_path, Annotation)}
    sample = select_errors(read_jsonl(scores_path, ScoreRecord), anns, split, part, n, seed)
    if not sample:
        raise ErrorsError(f"У {model_key} нет ошибок в части {part.value}")
    write_text_atomic(out, "".join(s.model_dump_json() + "\n" for s in sample))
    return sample, True


def load_labels(path: Path) -> dict[tuple[str, str, str, str], ErrorLabel]:
    if not path.is_file():
        return {}
    return {lb.key: lb for lb in read_jsonl(path, ErrorLabel)}


def save_label(
    sample: ErrorSample,
    types: list[str],
    note: str | None,
    labeler: str,
    path: Path,
    now: datetime | None = None,
) -> ErrorLabel | None:
    """Записывает решение по одной ошибке; пустой список типов снимает отметку."""
    with _lock:
        labels = load_labels(path)
        if not types:
            labels.pop(sample.key, None)
            label = None
        else:
            try:
                label = ErrorLabel(
                    image_id=sample.image_id,
                    template_id=sample.template_id,
                    question_lang=sample.question_lang,
                    model_key=sample.model_key,
                    types=tuple(ErrorType(t) for t in types),
                    note=(note or "").strip() or None,
                    labeler=labeler,
                    labeled_at=now or datetime.now(UTC),
                )
            except (ValidationError, ValueError) as e:
                raise ErrorsError(f"Неверная отметка: {e}") from e
            labels[sample.key] = label
        write_text_atomic(
            path, "".join(lb.model_dump_json() + "\n" for _, lb in sorted(labels.items()))
        )
    return label


def import_review(
    export_path: Path,
    samples: dict[str, list[ErrorSample]],
    labels_paths: dict[str, Path],
    labeler: str,
    now: datetime | None = None,
) -> list[ErrorLabel | None]:
    """Переносит выгрузку страницы (строки с id, types, note) в файлы отметок.

    Строка находится по id страницы (_item_id). Записываются только строки, где типы или
    заметка отличаются от сохранённых: их автор — labeler. Остальные отметки не трогаются,
    поэтому повторный импорт того же файла ничего не меняет. Неизвестный id — ошибка,
    до записи.
    """
    by_id = {_item_id(s): s for v in samples.values() for s in v}
    rows = [
        json.loads(x) for x in export_path.read_text(encoding="utf-8").splitlines() if x.strip()
    ]
    unknown = [str(r.get("id")) for r in rows if str(r.get("id")) not in by_id]
    if unknown:
        raise ErrorsError(f"В выгрузке есть строки не из этой выборки: {', '.join(unknown[:5])}")
    current: dict[tuple[str, str, str, str], ErrorLabel] = {}
    for p in labels_paths.values():
        current.update(load_labels(p))
    changed: list[ErrorLabel | None] = []
    for r in rows:
        s = by_id[str(r["id"])]
        types = [str(t) for t in r.get("types") or []]
        note = (r.get("note") or "").strip() or None
        old = current.get(s.key)
        if (
            old is not None
            and sorted(t.value for t in old.types) == sorted(types)
            and (old.note == note)
        ):
            continue
        if old is None and not types:
            continue
        changed.append(save_label(s, types, note, labeler, labels_paths[s.model_key], now))
    return changed


def summarize(
    samples: list[ErrorSample], labels: dict[tuple[str, str, str, str], ErrorLabel]
) -> dict[str, object]:
    """Сводка одной модели: размечено, число ошибок по типам и по языку текста."""
    done = [labels[s.key] for s in samples if s.key in labels]
    by_type = Counter(t.value for lb in done for t in lb.types)
    lang = {s.key: s.target_lang.value for s in samples}
    by_lang: dict[str, Counter[str]] = {}
    for lb in done:
        by_lang.setdefault(lang[lb.key], Counter()).update(t.value for t in lb.types)
    return {
        "sampled": len(samples),
        "labeled": len(done),
        "by_type": {t.value: by_type.get(t.value, 0) for t in ErrorType},
        "by_target_lang": {k: dict(v) for k, v in sorted(by_lang.items())},
    }


# ---------------------------------------------------------------- страница


def _item_id(s: ErrorSample) -> str:
    """Номер ошибки на странице: не раскрывает модель."""
    return _rank("item", *s.key)[:12]


class ErrorsServer(SortingServer):
    def __init__(
        self,
        samples: dict[str, list[ErrorSample]],
        labels_paths: dict[str, Path],
        labeler: str,
        work_dir: Path,
        port: int,
        seed: int = SEED,
    ) -> None:
        super().__init__(paths.MANIFEST_CSV, paths.RAW, port, _Handler)
        self.labeler, self.work_dir, self.labels_paths = labeler, work_dir, labels_paths
        items = [s for v in samples.values() for s in v]
        # модели вперемешку, порядок повторяемый
        self.items = {
            _item_id(s): s for s in sorted(items, key=lambda s: _rank(str(seed), "order", *s.key))
        }

    def state(self) -> dict[str, object]:
        labels: dict[tuple[str, str, str, str], ErrorLabel] = {}
        for p in self.labels_paths.values():
            labels.update(load_labels(p))
        out = []
        for item_id, s in self.items.items():
            lb = labels.get(s.key)
            out.append(
                {
                    "id": item_id,
                    "image_id": s.image_id,
                    "category": s.category.value,
                    "target_lang": s.target_lang.value,
                    "question_lang": s.question_lang.value,
                    "question": s.question,
                    "answerable": s.answerable,
                    "answers": list(s.answers),
                    "prediction": s.prediction,
                    "refused": s.refused,
                    "types": [t.value for t in lb.types] if lb else [],
                    "note": lb.note if lb else "",
                }
            )
        return {"labeler": self.labeler, "types": [t.value for t in ErrorType], "items": out}


class _Handler(_BaseHandler):
    server: ErrorsServer  # type: ignore[assignment]

    def do_GET(self) -> None:
        if not self._is_local():
            return self._error(HTTPStatus.FORBIDDEN, "Только с этого компьютера")
        url = urlparse(self.path)
        s = self.server
        if url.path == "/":
            page = PAGE.read_text(encoding="utf-8").replace("__TOKEN__", s.token)
            return self._send(page.encode("utf-8"), "text/html; charset=utf-8")
        if url.path == "/api/state":
            return self._json(s.state())
        if url.path.startswith("/work/"):
            width = parse_qs(url.query).get("w", ["1600"])[0]
            path = paths.work_image(url.path.removeprefix("/work/"), s.work_dir)
            if not paths.is_inside(path, s.work_dir) or not path.is_file():
                return self._error(HTTPStatus.NOT_FOUND, "Нет файла в data/work/")
            return self._send(
                preview_jpeg(path, int(width) if width.isdigit() else 1600), "image/jpeg"
            )
        self._error(HTTPStatus.NOT_FOUND, "Нет такой страницы")

    def do_POST(self) -> None:
        if not self._is_local() or self.headers.get("X-Kab-Token") != self.server.token:
            return self._error(HTTPStatus.FORBIDDEN, "Страница устарела: обнови её (F5)")
        if urlparse(self.path).path != "/api/label":
            return self._error(HTTPStatus.NOT_FOUND, "Нет такой страницы")
        s = self.server
        try:
            payload = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
            sample = s.items[str(payload["id"])]
            label = save_label(
                sample,
                [str(t) for t in payload.get("types", [])],
                payload.get("note"),
                s.labeler,
                s.labels_paths[sample.model_key],
            )
        except ErrorsError as e:
            return self._error(HTTPStatus.BAD_REQUEST, str(e))
        except (ValueError, KeyError, TypeError, AttributeError):
            return self._error(HTTPStatus.BAD_REQUEST, "Непонятный запрос")
        except OSError:
            return self._error(HTTPStatus.CONFLICT, "Не удалось записать файл отметок")
        self._json({"types": [t.value for t in label.types] if label else []})


def make_server(
    samples: dict[str, list[ErrorSample]],
    labels_paths: dict[str, Path],
    labeler: str,
    work_dir: Path = paths.WORK,
    port: int = DEFAULT_PORT,
) -> ErrorsServer:
    """Сервер разбора ошибок на 127.0.0.1. port=0 = любой свободный порт."""
    return ErrorsServer(samples, labels_paths, labeler, work_dir, port)
