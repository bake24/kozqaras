"""Прогон моделей. Задача 3.1 (адаптеры — 3.2, параметры — 3.3, промпт — 3.4).

Что делает:
- читает annotations.jsonl, configs/models.yaml и configs/prompts/<версия>.yaml;
- на каждую строку разметки (фото + вопрос) и каждый язык вопроса вызывает адаптер
  и сразу дописывает RunRecord в results/<модель>/<промпт>.jsonl: обрыв не теряет готовое;
- фото берёт только из data/work/<image_id>.jpg (после privacy.py, задача 1.6):
  модели видят те же кадры, что уйдут в публикацию, без EXIF, GPS, лиц и номеров.

Идемпотентность. Строка с ответом считается готовой и больше не отправляется.
Строка с ошибкой отправляется снова при следующем запуске; новая запись дописывается
в конец файла, latest_by_key() берёт последнюю удачную.

Защиты:
- в файл результатов нельзя дописать ответы другой модели (model_id) или с другими
  параметрами: смена ID или параметров = новый ключ модели или новая версия промпта;
- пока промпт черновой (status=draft), фото из split=test не отправляются. Если
  разбиения ещё нет, черновой промпт гоняется только на выборке --limit <= 30;
  эти фото видны по prompt_status=draft в результатах, и 4.6 отправляет их в train;
- без --execute только план. С --execute оценка стоимости должна быть не больше
  max_usd (по умолчанию $5, CLAUDE.md); у облачной модели оценка обязательна;
  во время прогона считается фактическая цена (usage.cost): больше max_usd — остановка;
- фото уходит модели, только если у него есть копия в data/work/ и человек отметил
  проверку размытия (privacy.jsonl reviewed=true): иначе прогон не начнётся (mistakes 32);
- один прогон на файл результатов: при отправке рядом лежит <файл>.lock с pid, временем
  старта и отметкой после каждого ответа. Второй запуск при свежем замке отказывается;
  замок без отметок дольше LOCK_STALE_S считается брошенным и забирается (mistakes 36:
  два прогона gemini шли одновременно и дублировали ответы);
- после MAX_CONSECUTIVE_ERRORS ошибок подряд прогон останавливается
  (неверный ключ, кончился баланс, провайдер лёг);
- значения ключей вырезаются из текста ошибок до записи в файл.

Выборка --limit N: N фото по очереди из каждой категории, внутри категории порядок
по sha256("<seed>:<image_id>"). Тот же N на тех же данных даёт те же фото, у всех моделей.

Готово, когда: 30 фото на двух облачных моделях, повторный запуск ничего не отправляет.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from kab import paths
from kab.adapters.base import Adapter, Completion, VisionRequest
from kab.config import (
    GenerationParams,
    ModelConfig,
    ModelGroup,
    PromptSet,
    load_models,
    load_prompt,
)
from kab.schemas import Annotation, PromptStatus, QuestionLang, RunRecord, Split, SplitManifest
from kab.storage import append_jsonl, read_jsonl

DEFAULT_LANGS = (QuestionLang.KK, QuestionLang.RU)
PILOT_MAX_IMAGES = 30  # подбор промпта: 30 пилотных фото (план, задача 3.4)
MAX_USD_WITHOUT_CONFIRMATION = 5.0  # CLAUDE.md: дороже $5 за запуск — только с подтверждения
MAX_CONSECUTIVE_ERRORS = 5
# Замок прогона считается брошенным, если его не обновляли дольше этого. Больше любой паузы
# процесса: таймаут запроса до 600 с, паузы после 429 — минуты.
LOCK_STALE_S = 30 * 60
SAMPLE_SEED = 0
ERROR_MAX_CHARS = 500
LOCAL_TZ = ZoneInfo("Asia/Almaty")

Key = tuple[str, str, str]


class RunError(RuntimeError):
    """Прогон нельзя начать: конфликт с файлом результатов, защита теста, бюджет, нет фото."""


# ---------------------------------------------------------------- план


@dataclass(frozen=True, slots=True)
class Job:
    annotation: Annotation
    lang: QuestionLang
    image_path: Path

    @property
    def key(self) -> Key:
        return (self.annotation.image_id, self.annotation.template_id, self.lang.value)


@dataclass(frozen=True)
class RunPlan:
    model: ModelConfig
    model_id: str
    prompt: PromptSet
    params: GenerationParams
    out_path: Path
    langs: tuple[QuestionLang, ...]
    image_ids: tuple[str, ...]
    n_rows: int  # строк разметки на выбранных фото
    todo: tuple[Job, ...]
    done: int  # запросов, уже имеющих ответ в файле
    retry: int  # из todo: ключи, у которых в файле только ошибка
    excluded_test_images: int  # фото из split=test, скрытые от чернового промпта
    missing_images: tuple[str, ...]  # нет файла в data/work/
    unreviewed_images: tuple[str, ...] = ()  # размытие не проверено человеком (privacy.jsonl)

    @property
    def total(self) -> int:
        return len(self.todo) + self.done

    @property
    def est_usd(self) -> float | None:
        per = self.model.est_usd_per_request
        return None if per is None else per * len(self.todo)


def select_images(
    annotations: Iterable[Annotation], limit: int | None, seed: int = SAMPLE_SEED
) -> list[str]:
    """ID фото для прогона. limit=None — все; иначе по очереди из каждой категории."""
    by_category: dict[str, list[str]] = defaultdict(list)
    seen: set[str] = set()
    for a in annotations:
        if a.image_id not in seen:
            seen.add(a.image_id)
            by_category[a.category.value].append(a.image_id)
    if limit is None:
        return sorted(seen)
    if limit <= 0:
        raise RunError("--limit должен быть больше нуля")

    def rank(image_id: str) -> str:
        return hashlib.sha256(f"{seed}:{image_id}".encode()).hexdigest()

    queues = [sorted(ids, key=rank) for _, ids in sorted(by_category.items())]
    out: list[str] = []
    while len(out) < limit and any(queues):
        for q in queues:
            if q and len(out) < limit:
                out.append(q.pop(0))
    return out


def latest_by_key(records: Iterable[RunRecord]) -> dict[Key, RunRecord]:
    """Последняя удачная запись на ключ; если удачных нет — последняя с ошибкой."""
    best: dict[Key, RunRecord] = {}
    for r in records:
        prev = best.get(r.key)
        if r.error is None or prev is None or prev.error is not None:
            best[r.key] = r
    return best


def load_results(path: Path) -> dict[Key, RunRecord]:
    """Ответы модели по ключу (image_id, template_id, question_lang) для подсчёта метрик."""
    return latest_by_key(read_jsonl(path, RunRecord)) if Path(path).is_file() else {}


def _check_unique(annotations: Sequence[Annotation]) -> None:
    keys = [(a.image_id, a.template_id) for a in annotations]
    dupes = sorted({k for k in keys if keys.count(k) > 1})
    if dupes:
        raise RunError(f"В разметке повторяются строки (image_id, template_id): {dupes[:5]}")


def _check_file_matches(
    records: Sequence[RunRecord], cfg: ModelConfig, model_id: str, params: GenerationParams
) -> None:
    want = params.model_dump()
    for r in records:
        if r.model_key != cfg.key or r.model_id != model_id:
            raise RunError(
                f"В файле ответы модели {r.model_key}/{r.model_id}, а в models.yaml сейчас "
                f"{cfg.key}/{model_id}. Новый ID модели = новый ключ модели в models.yaml: "
                "результаты разных моделей в одном файле не смешиваются."
            )
        if r.params != want:
            raise RunError(
                f"В файле ответы с параметрами {r.params}, сейчас {want}. "
                "Другие параметры = новая версия промпта или новый ключ модели."
            )


def _hide_test_split(
    annotations: list[Annotation], prompt: PromptSet, limit: int | None, splits_path: Path
) -> tuple[list[Annotation], int]:
    """Черновой промпт не видит тестовую часть (CLAUDE.md). Возвращает (строки, скрыто фото)."""
    if prompt.status is PromptStatus.FROZEN:
        return annotations, 0
    if not splits_path.is_file():
        if limit is None or limit > PILOT_MAX_IMAGES:
            raise RunError(
                f"Промпт {prompt.version} — черновик, а разбиения ещё нет (задача 4.6). "
                f"Черновой промпт гоняется только на пилоте: --limit {PILOT_MAX_IMAGES} "
                "или меньше. "
                "Эти фото потом уходят в train. Полный прогон — после status: frozen."
            )
        return annotations, 0
    split = SplitManifest.model_validate_json(splits_path.read_text(encoding="utf-8"))
    allowed = {Split.TRAIN, Split.DEV}  # группа не из разбиения тоже скрыта: вдруг это test
    keep = [a for a in annotations if split.groups.get(a.group_id) in allowed]
    hidden = {a.image_id for a in annotations} - {a.image_id for a in keep}
    return keep, len(hidden)


def plan_run(
    model_key: str,
    prompt_version: str,
    question_langs: Sequence[QuestionLang] = DEFAULT_LANGS,
    limit: int | None = None,
    *,
    annotations_path: Path = paths.ANNOTATIONS_JSONL,
    models_path: Path = paths.MODELS_YAML,
    prompts_dir: Path = paths.PROMPTS,
    results_dir: Path = paths.RESULTS,
    work_dir: Path = paths.WORK,
    splits_path: Path = paths.SPLITS_JSON,
    privacy_path: Path = paths.PRIVACY_JSONL,
    seed: int = SAMPLE_SEED,
) -> RunPlan:
    """Что будет отправлено. Ничего не отправляет и не пишет."""
    models = load_models(models_path)
    cfg = models.get(model_key)
    model_id = cfg.require_model_id()
    params = models.params_for(cfg)
    prompt = load_prompt(prompt_version, prompts_dir)
    langs = tuple(dict.fromkeys(question_langs))
    if not langs:
        raise RunError("Не выбран ни один язык вопроса")

    annotations = read_jsonl(annotations_path, Annotation)
    _check_unique(annotations)
    annotations, hidden = _hide_test_split(annotations, prompt, limit, splits_path)

    image_ids = select_images(annotations, limit, seed)
    chosen = set(image_ids)
    rows = sorted(
        (a for a in annotations if a.image_id in chosen), key=lambda a: (a.image_id, a.template_id)
    )

    out_path = paths.results_file(model_key, prompt_version, results_dir)
    existing = read_jsonl(out_path, RunRecord) if out_path.is_file() else []
    _check_file_matches(existing, cfg, model_id, params)
    latest = latest_by_key(existing)

    todo: list[Job] = []
    done = retry = 0
    for a in rows:
        for lang in langs:
            job = Job(a, lang, paths.work_image(a.image_id, work_dir))
            rec = latest.get(job.key)
            if rec is not None and rec.error is None:
                done += 1
                continue
            retry += rec is not None
            todo.append(job)

    missing = tuple(sorted({j.annotation.image_id for j in todo if not j.image_path.is_file()}))
    reviewed = _reviewed_images(privacy_path)
    unreviewed = tuple(sorted({j.annotation.image_id for j in todo} - reviewed))
    return RunPlan(
        model=cfg,
        model_id=model_id,
        prompt=prompt,
        params=params,
        out_path=out_path,
        langs=langs,
        image_ids=tuple(image_ids),
        n_rows=len(rows),
        todo=tuple(todo),
        done=done,
        retry=retry,
        excluded_test_images=hidden,
        missing_images=missing,
        unreviewed_images=unreviewed,
    )


def _reviewed_images(privacy_path: Path) -> set[str]:
    """Фото, у которых человек отметил проверку размытия."""
    if not privacy_path.is_file():
        return set()
    from kab.schemas import PrivacyRow

    return {r.image_id for r in read_jsonl(privacy_path, PrivacyRow) if r.reviewed}


def format_plan(plan: RunPlan) -> str:
    est = plan.est_usd
    lines = [
        f"Модель:   {plan.model.key} = {plan.model_id}",
        f"Промпт:   {plan.prompt.version} ({plan.prompt.status.value})",
        f"Языки:    {', '.join(lang.value for lang in plan.langs)}",
        f"Фото:     {len(plan.image_ids)}, строк разметки {plan.n_rows}",
        f"Запросов: {plan.total}: готово {plan.done}, отправить {len(plan.todo)}"
        + (f" (из них повтор после ошибки {plan.retry})" if plan.retry else ""),
        "Оценка:   " + ("не задана (est_usd_per_request)" if est is None else f"${est:.2f}"),
        f"Файл:     {plan.out_path}",
    ]
    if plan.excluded_test_images:
        lines.append(f"Скрыто фото из test: {plan.excluded_test_images} (промпт черновой)")
    if plan.missing_images:
        lines.append(
            f"Нет в data/work/: {len(plan.missing_images)} фото, например "
            f"{', '.join(plan.missing_images[:3])}. Сначала kab privacy (1.6)."
        )
    if plan.unreviewed_images:
        lines.append(
            f"Размытие не проверено: {len(plan.unreviewed_images)} фото, например "
            f"{', '.join(plan.unreviewed_images[:3])}. Сначала kab privacy-review."
        )
    return "\n".join(lines)


# ---------------------------------------------------------------- выполнение


@dataclass
class RunStats:
    sent: int = 0
    ok: int = 0
    errors: int = 0
    stopped: str | None = None  # причина остановки до конца плана
    spent_usd: float = 0.0  # по usage.cost от провайдера (OpenRouter присылает его всегда)
    error_samples: list[str] = field(default_factory=list)


def check_budget(plan: RunPlan, max_usd: float = MAX_USD_WITHOUT_CONFIRMATION) -> None:
    if not plan.todo:
        return
    est = plan.est_usd
    if est is None:
        if plan.model.group is ModelGroup.CLOUD:
            raise RunError(
                f"У облачной модели {plan.model.key} не задан est_usd_per_request в models.yaml: "
                "без оценки стоимости прогон не начнётся."
            )
        return
    if est > max_usd:
        raise RunError(
            f"Оценка ${est:.2f} больше лимита ${max_usd:.2f} за запуск. "
            f"Если подтверждаешь, добавь --max-usd {math.ceil(est)}."
        )


_KEY_LIKE = re.compile(r"\b(?:sk|pk|rk|key)[-_][A-Za-z0-9_\-*]{6,}")


def redact(message: str, secrets: Iterable[str] = ()) -> str:
    """Убирает из текста ошибки значения ключей и похожие на ключи строки."""
    for s in secrets:
        if s:
            message = message.replace(s, "***")
    return _KEY_LIKE.sub("***", message)


def _now() -> datetime:
    return datetime.now(LOCAL_TZ)


def _record(
    plan: RunPlan,
    job: Job,
    completion: Completion | None,
    error: str | None,
    latency_s: float,
    now: Callable[[], datetime],
) -> RunRecord:
    return RunRecord(
        image_id=job.annotation.image_id,
        template_id=job.annotation.template_id,
        question_lang=job.lang,
        model_key=plan.model.key,
        model_id=plan.model_id,
        model_id_reported=completion.model_id_reported if completion else None,
        provider=completion.provider if completion else None,
        prompt_version=plan.prompt.version,
        prompt_status=plan.prompt.status,
        params=plan.params.model_dump(),
        raw_response=completion.text if completion else None,
        error=error,
        finish_reason=completion.finish_reason if completion else None,
        latency_s=round(latency_s, 3),
        usage=dict(completion.usage) if completion else {},
        created_at=now(),
    )


def execute(
    plan: RunPlan,
    adapter: Adapter,
    *,
    max_usd: float = MAX_USD_WITHOUT_CONFIRMATION,
    max_consecutive_errors: int = MAX_CONSECUTIVE_ERRORS,
    secrets: Iterable[str] = (),
    on_record: Callable[[RunRecord], None] | None = None,
    now: Callable[[], datetime] = _now,
) -> RunStats:
    """Отправляет todo по одному и дописывает каждую строку сразу после ответа."""
    if plan.missing_images:
        raise RunError(
            f"Нет {len(plan.missing_images)} фото в data/work/ "
            f"(например {plan.missing_images[0]}). "
            "Модели получают только кадры после kab privacy (1.6)."
        )
    if plan.unreviewed_images:
        raise RunError(
            f"Размытие не проверено у {len(plan.unreviewed_images)} фото "
            f"(например {plan.unreviewed_images[0]}): сначала kab privacy-review."
        )
    check_budget(plan, max_usd)
    with RunLock(lock_path(plan.out_path), now) as lock:
        return _send(plan, adapter, lock, max_usd, max_consecutive_errors, secrets, on_record, now)


def lock_path(out_path: Path) -> Path:
    return out_path.with_name(out_path.name + ".lock")


class RunLock:
    """Один прогон на файл результатов. Замок обновляется после каждого ответа."""

    def __init__(self, path: Path, now: Callable[[], datetime] = _now) -> None:
        self.path, self.now = path, now

    def _payload(self, started: str) -> str:
        return json.dumps(
            {"pid": os.getpid(), "started_at": started, "beat_at": self.now().isoformat()}
        )

    def __enter__(self) -> RunLock:
        path = paths.ensure_writable(self.path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            age = time.time() - path.stat().st_mtime
            if age < LOCK_STALE_S:
                try:
                    info = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    info = {}
                raise RunError(
                    f"Этот файл уже пишет другой прогон (pid {info.get('pid', '?')}, начат "
                    f"{info.get('started_at', '?')}, последний ответ {age / 60:.0f} мин назад): "
                    f"{path}. Дождись его конца или убедись, что процесса нет, и удали замок."
                )
            path.unlink()  # брошенный замок: процесс умер, не убрав его
        self.started = self.now().isoformat()
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)  # гонка двух запусков
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(self._payload(self.started))
        return self

    def beat(self) -> None:
        self.path.write_text(self._payload(self.started), encoding="utf-8")

    def __exit__(self, *exc: object) -> None:
        self.path.unlink(missing_ok=True)


def _send(
    plan: RunPlan,
    adapter: Adapter,
    lock: RunLock,
    max_usd: float,
    max_consecutive_errors: int,
    secrets: Iterable[str],
    on_record: Callable[[RunRecord], None] | None,
    now: Callable[[], datetime],
) -> RunStats:
    secrets = tuple(secrets)
    stats = RunStats()
    streak = 0
    for job in plan.todo:
        request = VisionRequest(
            image_path=job.image_path,
            system_prompt=plan.prompt.system[job.lang],
            question=job.annotation.question(job.lang),
            params=plan.params,
        )
        t0 = time.perf_counter()
        try:
            completion = adapter.complete(request)
        except NotImplementedError:
            raise  # адаптер не написан: это не ошибка модели, строку не пишем
        except Exception as e:  # ошибка провайдера пишется в строку и не роняет прогон
            msg = redact(f"{type(e).__name__}: {e}", secrets)[:ERROR_MAX_CHARS]
            rec = _record(plan, job, None, msg, time.perf_counter() - t0, now)
        else:
            rec = _record(plan, job, completion, None, completion.latency_s, now)
        append_jsonl(plan.out_path, [rec])
        lock.beat()
        stats.sent += 1
        if on_record is not None:
            on_record(rec)
        stats.spent_usd += float(rec.usage.get("cost") or 0.0)
        if stats.spent_usd > max_usd:
            stats.stopped = f"потрачено ${stats.spent_usd:.2f}, больше лимита ${max_usd:.2f}"
            break
        if rec.error is None:
            stats.ok += 1
            streak = 0
            continue
        stats.errors += 1
        streak += 1
        if len(stats.error_samples) < 3:
            stats.error_samples.append(rec.error)
        if streak >= max_consecutive_errors:
            stats.stopped = f"{streak} ошибок подряд, последняя: {rec.error}"
            break
    return stats


def run_model(
    model_key: str,
    prompt_version: str,
    question_langs: Sequence[QuestionLang] = DEFAULT_LANGS,
    limit: int | None = None,
    dry_run: bool = True,
    max_usd: float = MAX_USD_WITHOUT_CONFIRMATION,
    echo: Callable[[str], None] = lambda _: None,
) -> RunStats | None:
    """Команда `kab run`: план, а с dry_run=False ещё и прогон."""
    plan = plan_run(model_key, prompt_version, question_langs, limit)
    echo(format_plan(plan))
    if dry_run:
        echo("Это план. Отправить: добавь --execute.")
        return None
    if not plan.todo:
        echo("Всё уже готово, ничего не отправлено.")
        return RunStats()

    from kab.adapters import build_adapter
    from kab.settings import KNOWN_SECRETS, get_settings

    settings = get_settings()
    cfg = plan.model
    if cfg.group is ModelGroup.CLOUD and cfg.api_key_env and not settings.get(cfg.api_key_env):
        raise RunError(f"В .env не задан {cfg.api_key_env}")
    check_budget(plan, max_usd)  # до создания адаптера: без лимита не тратим ни запроса
    adapter = build_adapter(cfg)
    secrets = [v for name in KNOWN_SECRETS if (v := settings.get(name))]
    total = len(plan.todo)
    sent = [0]

    def progress(rec: RunRecord) -> None:
        sent[0] += 1
        if sent[0] % 10 == 0 or sent[0] == total or rec.error:
            status = "ошибка" if rec.error else "ок"
            echo(f"  {sent[0]}/{total} {rec.image_id} {rec.question_lang.value}: {status}")

    stats = execute(plan, adapter, max_usd=max_usd, secrets=secrets, on_record=progress)
    echo(
        f"Отправлено {stats.sent}: ответов {stats.ok}, ошибок {stats.errors}, "
        f"потрачено ${stats.spent_usd:.4f} (по данным провайдера)."
    )
    if stats.stopped:
        echo(f"Остановлено: {stats.stopped}")
    return stats
