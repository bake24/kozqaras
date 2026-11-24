"""Контракты данных: манифест, разметка, разбиение, ответы моделей.

Все файлы в data/manifests/ и results/ читаются и пишутся только через эти модели.
Ошибка формата ловится в момент записи, а не при подсчёте метрик.
Поля разметки соответствуют таблице «Поля разметки» в docs/PLAN.md, этап 2.
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

IMAGE_ID_PATTERN = r"^kab_\d{6}$"
SHA256_PATTERN = r"^[0-9a-f]{64}$"
PHASH_PATTERN = r"^[0-9a-f]{16}$"  # ловит порчу в Excel: 1.23457E+15
TEMPLATE_ID_PATTERN = r"^[a-z]+\.[a-z0-9_]+$"  # <категория>.<имя>: signs.read_kk


def make_image_id(n: int) -> str:
    """Стабильный ID фото: kab_000123."""
    if not 0 <= n <= 999_999:
        raise ValueError(f"Номер фото вне диапазона: {n}")
    return f"kab_{n:06d}"


# ---------------------------------------------------------------- перечисления


class Category(StrEnum):
    SIGNS = "signs"
    PRICES = "prices"
    MONEY = "money"
    PACKAGES = "packages"
    TRANSPORT = "transport"
    PAYMENT = "payment"  # 16 ноября: экраны терминалов, Kaspi QR, постаматы
    ACCESS = "access"  # 16 ноября: пандусы, ступени, тактильные дорожки, переходы
    DEVICES = "devices"  # 16 ноября: экраны и наклейки устройств, автоматы, техника


class TaskType(StrEnum):
    READ_TEXT = "read_text"
    EXTRACT_VALUE = "extract_value"
    IDENTIFY = "identify"
    YES_NO = "yes_no"  # 16 ноября, для access: на фото без текста; ответ yes или no
    UNANSWERABLE = "unanswerable"


# Ответ на вопрос yes_no не зависит от языка вопроса; иә/да/yes сводит к нему метрика (3.5).
YES_NO_ANSWERS = ("yes", "no")


class TargetLang(StrEnum):
    """Язык целевого текста на фото. Главный срез: kk против ru.

    cyr добавлен в задаче 2.1 сверх таблицы плана: кириллическое слово, одинаковое
    в казахском и русском (Парацетамол, Орбита). Без него такие ответы пришлось бы
    записывать в kk или ru и размывать главный срез. Слить cyr с ru позже можно, разделить нет.
    none — у примеров «определить невозможно», когда шаблон не называет язык,
    и у вопросов yes_no: текста на фото нет, языкового среза у них нет.
    """

    KK = "kk"
    RU = "ru"
    CYR = "cyr"
    LATIN = "latin"
    DIGITS = "digits"
    NONE = "none"


class QuestionLang(StrEnum):
    """Язык, на котором задаётся вопрос модели."""

    KK = "kk"
    RU = "ru"
    EN = "en"


class Condition(StrEnum):
    BLUR = "blur"
    GLARE = "glare"
    TILT = "tilt"
    CROPPED = "cropped"
    LOW_LIGHT = "low_light"
    FAR = "far"
    OCCLUDED = "occluded"


class Capture(StrEnum):
    CLEAN = "clean"
    BLIND_LIKE = "blind_like"
    REAL_USER = "real_user"


class Transfer(StrEnum):
    """Как фото попало к нам. Сжатые пересылкой фото — отдельный срез отчёта."""

    ORIGINAL = "original"  # оригинал с камеры, EXIF на месте
    WHATSAPP = "whatsapp"  # переслано как фото: сжато до 1600 px, EXIF вырезан
    UNKNOWN = "unknown"  # EXIF нет, источник неизвестен (Canva, Telegram-фото и т. п.)


class BoxKind(StrEnum):
    """Откуда рамка размытия (задача 1.6)."""

    FACE = "face"  # детектор лиц
    PLATE = "plate"  # детектор автономеров
    MANUAL = "manual"  # дорисовал человек на странице проверки


class PromptStatus(StrEnum):
    """Статус версии промпта (configs/prompts/*.yaml, задача 3.4).

    draft — промпт подбирается: раннер не отправляет фото из split=test,
    а фото, на которых его гоняли, разбиение 4.6 отправляет в train.
    frozen — текст больше не меняется, им считаются итоговые цифры.
    """

    DRAFT = "draft"
    FROZEN = "frozen"


class Split(StrEnum):
    TEST = "test"
    TRAIN = "train"
    DEV = "dev"


# ---------------------------------------------------------------- модели


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)


class ManifestRow(_Record):
    """Строка data/manifests/manifest.csv (задачи 1.1, 1.2).

    width/height даны с учётом поворота из EXIF (как фото видит человек).
    photographer и city берутся из intake_log.csv, для старых файлов из sources.csv.
    taken_at — время съёмки (EXIF), received_at — время получения (из имени WhatsApp).
    Все времена с часовым поясом Алматы (+05:00).

    Ручные колонки (сортировка 1.3), аудит их сохраняет: category, capture,
    same_object_as, excluded, exclude_reason. same_object_as — image_id другого кадра
    того же объекта: аудит сводит такие кадры в один group_id, чего phash для разных
    ракурсов не умеет. capture у новых партий приходит из kab intake --capture.
    """

    image_id: str = Field(pattern=IMAGE_ID_PATTERN)
    source_path: str = Field(min_length=1)  # путь внутри data/raw/, через «/»
    sha256: str = Field(pattern=SHA256_PATTERN)
    size_bytes: int = Field(gt=0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    taken_at: datetime | None = None
    received_at: datetime | None = None
    phone_model: str | None = None
    has_gps: bool
    transfer: Transfer
    photographer: str | None = None
    city: str | None = None
    group_id: str | None = None
    phash: str | None = Field(default=None, pattern=PHASH_PATTERN)
    category: Category | None = None
    capture: Capture | None = None
    same_object_as: str | None = Field(default=None, pattern=IMAGE_ID_PATTERN)
    excluded: bool = False
    exclude_reason: str | None = None

    @model_validator(mode="after")
    def _exclude_reason_required(self) -> ManifestRow:
        if self.excluded and not self.exclude_reason:
            raise ValueError("excluded=True требует exclude_reason")
        if self.same_object_as == self.image_id:
            raise ValueError("same_object_as не может указывать на само фото")
        return self


class TimeSource(StrEnum):
    EXIF = "exif"  # время съёмки из камеры
    WHATSAPP_NAME = "whatsapp_name"  # время получения из имени «WhatsApp Image …»
    TELEGRAM_NAME = "telegram_name"  # время получения из имени «photo_YYYY-MM-DD_…»


class IntakeRecord(_Record):
    """Строка data/manifests/intake_log.csv: как файл попал в data/raw/ (kab intake)."""

    sha256: str = Field(pattern=SHA256_PATTERN)
    raw_path: str = Field(min_length=1)  # новое имя внутри data/raw/
    original_name: str = Field(min_length=1)
    photographer: str = Field(pattern=r"^F\d{2}$")
    city: str = Field(min_length=1)
    transfer: Transfer
    time_source: TimeSource
    name_tz: str | None = None  # пояс времени в исходном имени (телефон получателя)
    capture: Capture | None = None  # одно значение на партию; пусто у старых партий
    local_time: datetime  # время в поясе Алматы
    ingested_at: datetime

    @model_validator(mode="after")
    def _tz_aware(self) -> IntakeRecord:
        if self.local_time.utcoffset() is None:
            raise ValueError("local_time должно быть с часовым поясом")
        return self


class Annotation(_Record):
    """Строка data/manifests/annotations.jsonl (задачи 2.1, 2.9).

    Одна строка = одно фото и один вопрос из configs/question_templates.yaml.
    У фото одна строка; две только для двуязычной надписи (read_kk + read_ru).
    template_id добавлен в задаче 2.1 сверх таблицы плана: по нему проверяется правило
    «вопросы только из шаблонов» и восстанавливается тип вопроса у unanswerable.

    Инварианты:
    - answerable=False  <=>  task_type=unanswerable  <=>  answers пуст;
    - все ответы непустые и без повторов;
    - answers[0] — основной ответ, как на фото; остальные — допустимые варианты.
    Связи с шаблонами и манифестом проверяет validate.py.
    """

    image_id: str = Field(pattern=IMAGE_ID_PATTERN)
    group_id: str = Field(min_length=1)
    category: Category
    task_type: TaskType
    template_id: str = Field(pattern=TEMPLATE_ID_PATTERN)
    question_kk: str = Field(min_length=1)
    question_ru: str = Field(min_length=1)
    question_en: str = Field(min_length=1)
    target_lang: TargetLang
    answers: tuple[str, ...] = ()
    answerable: bool
    conditions: tuple[Condition, ...] = ()
    capture: Capture
    city: str = Field(min_length=1)
    photographer: str = Field(min_length=1)
    annotator: str = Field(min_length=1)

    @model_validator(mode="after")
    def _consistency(self) -> Annotation:
        is_unanswerable = self.task_type is TaskType.UNANSWERABLE
        if self.answerable == is_unanswerable:
            raise ValueError("answerable=False должно совпадать с task_type=unanswerable")
        if self.answerable and not self.answers:
            raise ValueError("У отвечаемого примера должен быть хотя бы один допустимый ответ")
        if not self.answerable and self.answers:
            raise ValueError("У примера «определить невозможно» не может быть ответов")
        if any(not a for a in self.answers):
            raise ValueError("Пустая строка в answers")
        if len(set(self.answers)) != len(self.answers):
            raise ValueError("Повторы в answers")
        if len(set(self.conditions)) != len(self.conditions):
            raise ValueError("Повторы в conditions")
        return self

    def question(self, lang: QuestionLang) -> str:
        return {
            QuestionLang.KK: self.question_kk,
            QuestionLang.RU: self.question_ru,
            QuestionLang.EN: self.question_en,
        }[lang]


class SplitManifest(_Record):
    """data/manifests/splits.json (задача 4.6). После заморозки не меняется никогда."""

    version: str = Field(min_length=1)
    seed: int
    created_at: datetime
    ratios: dict[Split, float]
    groups: dict[str, Split]
    # Часть каждого фото на момент назначения (4.7): после заморозки группы могут слиться
    # (same_object_as), и без этой записи фото из test тихо уехало бы в train.
    images: dict[str, Split] = Field(default_factory=dict)
    # Группы, чья часть задана правилом, а не жребием: group_id -> причина (pilot, real_user).
    pinned: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _ratios_sum_to_one(self) -> SplitManifest:
        if abs(sum(self.ratios.values()) - 1.0) > 1e-6:
            raise ValueError("Сумма долей разбиения должна быть 1")
        return self

    def split_of(self, group_id: str) -> Split:
        return self.groups[group_id]


class PrivacyBox(_Record):
    """Прямоугольник на кадре в пикселях полного размера, уже повёрнутого по EXIF."""

    kind: BoxKind
    x1: int = Field(ge=0)
    y1: int = Field(ge=0)
    x2: int
    y2: int
    score: float | None = None  # уверенность детектора; у ручной рамки нет
    blur: bool = True  # False — человек решил, что это не лицо и не номер

    @model_validator(mode="after")
    def _non_empty(self) -> PrivacyBox:
        if self.x2 <= self.x1 or self.y2 <= self.y1:
            raise ValueError("Пустая рамка: x2 > x1 и y2 > y1")
        return self


class PrivacyRow(_Record):
    """Строка data/manifests/privacy.jsonl (задача 1.6): что размыто на копии в data/work/.

    boxes и reviewed правит человек на странице `kab privacy-review`; повторный
    `kab privacy` их сохраняет. Детектор перезапускается, только если сменилась его
    версия или оригинал: тогда ручные рамки остаются, автоматические ищутся заново,
    а reviewed сбрасывается. Исключение фото живёт в manifest.csv (excluded), не здесь.
    """

    image_id: str = Field(pattern=IMAGE_ID_PATTERN)
    raw_sha256: str = Field(pattern=SHA256_PATTERN)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    detector: str = Field(min_length=1)
    boxes: tuple[PrivacyBox, ...] = ()
    reviewed: bool = False
    render_key: str | None = None  # sha256 входа рендера: оригинал + рамки + версия
    work_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    processed_at: datetime

    @model_validator(mode="after")
    def _boxes_inside(self) -> PrivacyRow:
        for b in self.boxes:
            if b.x2 > self.width or b.y2 > self.height:
                raise ValueError(f"Рамка {b.x1},{b.y1},{b.x2},{b.y2} выходит за кадр")
        return self


class RunRecord(_Record):
    """Одна строка results/<модель>/<промпт>.jsonl (задача 3.1).

    Хранится сырой ответ: метрики пересчитываются без повторной оплаты API.
    Строка с error — неудачная попытка; раннер отправит этот ключ снова и допишет
    новую строку, поэтому ключ в файле может повторяться (runner.latest_by_key).
    prompt_status=draft отмечает фото, на которых подбирался промпт: они идут в train (4.6).
    """

    image_id: str = Field(pattern=IMAGE_ID_PATTERN)
    template_id: str = Field(pattern=TEMPLATE_ID_PATTERN)
    question_lang: QuestionLang
    model_key: str
    model_id: str = Field(min_length=1)  # точный ID модели в день прогона
    model_id_reported: str | None = None  # что вернул провайдер (ловим тихую подмену)
    provider: str | None = None  # кто реально ответил (OpenRouter выбирает провайдера)
    prompt_version: str
    prompt_status: PromptStatus
    params: dict[str, float | int | str | None]
    raw_response: str | None
    error: str | None = None
    finish_reason: str | None = None  # length = ответ обрезан max_tokens
    latency_s: float | None = None
    usage: dict[str, Any] = Field(default_factory=dict)  # токены, как их вернул провайдер
    created_at: datetime

    @model_validator(mode="after")
    def _response_or_error(self) -> RunRecord:
        if (self.raw_response is None) == (self.error is None):
            raise ValueError("В строке результата должен быть либо raw_response, либо error")
        if self.created_at.utcoffset() is None:
            raise ValueError("created_at должно быть с часовым поясом")
        return self

    @property
    def key(self) -> tuple[str, str, str]:
        """Ключ идемпотентности: повторный запуск пропускает готовые строки.

        template_id входит в ключ: у фото с двуязычной надписью два вопроса.
        """
        return (self.image_id, self.template_id, self.question_lang.value)


class ScoreRecord(_Record):
    """Одна строка results/<модель>/<промпт>.scores.jsonl (задача 3.5), вход для stats.py (3.6).

    Пересчитывается целиком из сырых ответов и разметки, бесплатно. None в метрике =
    метрика к строке не относится и в среднее не входит (scoring.ItemScore).
    matched_answer: номер засчитанного ответа в answers, 0 = основной, >0 = вариант
    (строки с вариантом человек проверяет глазами).
    """

    image_id: str = Field(pattern=IMAGE_ID_PATTERN)
    group_id: str = Field(min_length=1)
    template_id: str = Field(pattern=TEMPLATE_ID_PATTERN)
    question_lang: QuestionLang
    model_key: str
    model_id: str = Field(min_length=1)
    prompt_version: str
    prompt_status: PromptStatus
    scoring_version: str
    annotations_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    category: Category
    task_type: TaskType
    target_lang: TargetLang
    answerable: bool
    answers: tuple[str, ...]
    prediction: str
    refused: bool
    correct: bool | None
    matched_answer: int | None = Field(default=None, ge=0)
    hallucinated: bool | None
    anls: float | None = None
    cer: float | None = None
    kazakh_ok: int | None = Field(default=None, ge=0)
    kazakh_total: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _consistent(self) -> ScoreRecord:
        if (self.matched_answer is not None) and not self.correct:
            raise ValueError("matched_answer есть только у верного ответа")
        if self.matched_answer is not None and self.matched_answer >= len(self.answers):
            raise ValueError("matched_answer вне списка answers")
        if (self.kazakh_ok is None) != (self.kazakh_total is None):
            raise ValueError("kazakh_ok и kazakh_total задаются вместе")
        if self.kazakh_ok is not None and self.kazakh_ok > (self.kazakh_total or 0):
            raise ValueError("kazakh_ok больше kazakh_total")
        return self

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.image_id, self.template_id, self.question_lang.value)


# ---------------------------------------------------------------- разбор ошибок (3.9)


class ErrorType(StrEnum):
    """Тип ошибки модели (задача 3.9). У одной ошибки может быть несколько типов.

    Первые пять — из плана. Остальные добавлены 24 ноября, чтобы не сваливать в «другое»
    частые случаи; annotation — спорная разметка: test по ответам моделей не правим.
    """

    KAZAKH_LETTER = "kazakh_letter"  # подмена казахской буквы: ә->а, қ->к, і->и …
    WRONG_LANGUAGE = "wrong_language"  # ответ на другом языке, перевод надписи
    HALLUCINATION = "hallucination"  # уверенно назвала то, чего на фото нет
    WRONG_NUMBER = "wrong_number"  # неверное число, цена, сумма, номер
    REFUSAL_READABLE = "refusal_readable"  # отказ, хотя ответ на фото читается
    WRONG_TEXT = "wrong_text"  # прочитала другую надпись или другой предмет
    PARTIAL = "partial"  # часть ответа или ответ с лишним текстом
    FORMAT = "format"  # по смыслу верно, правила подсчёта не засчитали
    ANNOTATION = "annotation"  # спорная разметка
    OTHER = "other"


class ErrorSample(_Record):
    """Одна ошибка из выборки 3.9: results/errors/<модель>_<промпт>_<часть>.sample.jsonl."""

    image_id: str = Field(pattern=IMAGE_ID_PATTERN)
    template_id: str = Field(pattern=TEMPLATE_ID_PATTERN)
    question_lang: QuestionLang
    model_key: str
    model_id: str = Field(min_length=1)
    prompt_version: str
    split: Split
    seed: int
    scoring_version: str
    annotations_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    category: Category
    target_lang: TargetLang
    answerable: bool
    question: str
    answers: tuple[str, ...]
    prediction: str
    refused: bool
    hallucinated: bool | None

    @property
    def key(self) -> tuple[str, str, str, str]:
        return (self.model_key, self.image_id, self.template_id, self.question_lang.value)


class ErrorLabel(_Record):
    """Решение человека по одной ошибке: results/errors/<модель>_<промпт>_<часть>.labels.jsonl."""

    image_id: str = Field(pattern=IMAGE_ID_PATTERN)
    template_id: str = Field(pattern=TEMPLATE_ID_PATTERN)
    question_lang: QuestionLang
    model_key: str
    types: tuple[ErrorType, ...] = Field(min_length=1)
    note: str | None = None
    labeler: str = Field(min_length=1)
    labeled_at: datetime

    @model_validator(mode="after")
    def _types_unique(self) -> ErrorLabel:
        if len(set(self.types)) != len(self.types):
            raise ValueError("Тип ошибки указан дважды")
        return self

    @property
    def key(self) -> tuple[str, str, str, str]:
        return (self.model_key, self.image_id, self.template_id, self.question_lang.value)
