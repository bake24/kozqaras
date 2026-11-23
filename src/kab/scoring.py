"""Нормализация ответов и метрики. Задача 3.5.

Правила нормализации (фиксируются в отчёте), по порядку:
1. Unicode NFC: «ә» одной буквой и «ә» из двух кодов считаются одним символом.
   NFKC не используем: он превращает «№» в «No».
2. Нижний регистр.
3. Знак ₸ удаляется.
4. Пунктуация (символы Unicode категории P*) удаляется без пробела: «Үй-жай» -> «үйжай»,
   «12.2027» -> «122027», «14.990» -> «14990». Знаки + № ° остаются: это не пунктуация.
5. Пробелы схлопываются; пробел внутри числа, перед группой из трёх цифр, убирается:
   «16 500» -> «16500».
6. Слово валюты сразу после числа удаляется: «500 тг», «500 тенге», «500 KZT» -> «500».
   Отдельно стоящее слово («Теңге» на вывеске) остаётся.
8. Единица «за штуку» сразу после цены удаляется: «999 ₸/кг», «999 тг/кг», «999/кг» -> «999»
   (кг, г, гр, л, мл, шт, kg, g, l, ml, pc, pcs; 23 ноября, задача 3.4). Только со слэшем:
   «500 мл» на упаковке остаётся, это объём, а не цена за единицу.
7. Казахские буквы НЕ заменяются на русские, латинские i/h/o НЕ заменяются на і/һ/о:
   подмена «қ» на «к» и есть та ошибка, которую мы измеряем. «ё» и «е» тоже различаются.

Метрики (план, этап 3):
- точность: совпадение с одним из допустимых ответов после нормализации;
- ANLS (порог 0,5) против всех допустимых ответов и CER против основного: только read_text;
- казахские буквы: доля верно переданных ә ғ қ ң ө ұ ү һ і в основном ответе, read_text + kk;
- выдумывание: на фото без ответа модель не отказалась; лишний отказ: отказ на фото с ответом.
Агрегаты с интервалами считает stats.py (задача 3.6), здесь только оценка одной строки.

Применение к прогону (score_results, `kab score`): последний ответ по ключу из
results/<модель>/<промпт>.jsonl + строка разметки -> results/<модель>/<промпт>.scores.jsonl
(ScoreRecord) и .scores.csv для ручной сверки. Файл пересобирается целиком, бесплатно.
Ключ без ответа (только ошибки API) не оценивается и печатается отдельно. SCORING_VERSION
меняется вместе с правилами нормализации или метрик.
"""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from kab.schemas import Annotation, RunRecord, ScoreRecord, TargetLang, TaskType

SCORING_VERSION = "m2"  # m2: правило 8 (единица после цены)

KAZAKH_SPECIFIC_LOWER = "әғқңөұүһі"
KAZAKH_SPECIFIC = KAZAKH_SPECIFIC_LOWER + KAZAKH_SPECIFIC_LOWER.upper()

CURRENCY_WORDS = ("тг", "тенге", "теңге", "tenge", "teńge", "kzt")
_SPACES = re.compile(r"\s+")
_DIGIT_GROUP = re.compile(r"(?<=\d) (?=\d{3}(?!\d))")
_PER_UNIT = re.compile(
    r"(?<=\d)(\s*(?:" + "|".join(CURRENCY_WORDS) + r")\.?)?\s*/\s*"
    r"(?:кг|гр|г|мл|л|шт|kg|ml|g|l|pcs|pc)\.?(?!\w)"
)
_CURRENCY_AFTER_NUMBER = re.compile(r"(?<=\d) ?(?:" + "|".join(CURRENCY_WORDS) + r")(?!\w)")


def normalize(text: str) -> str:
    """Правила 1–8 из docstring модуля. Одна и та же функция для модели и для разметки."""
    s = unicodedata.normalize("NFC", text).lower().replace("₸", " ")
    s = _PER_UNIT.sub(lambda m: m.group(1) or "", s)  # правило 8, до пунктуации: нужен слэш
    s = "".join(c for c in s if not unicodedata.category(c).startswith("P"))
    s = _SPACES.sub(" ", s).strip()
    s = _DIGIT_GROUP.sub("", s)
    s = _CURRENCY_AFTER_NUMBER.sub("", s)
    return _SPACES.sub(" ", s).strip()


def match_index(prediction: str, answers: Sequence[str]) -> int | None:
    """Номер первого допустимого ответа, с которым совпал ответ модели после нормализации
    (0 = основной), или None. Пустой ответ не совпадает ни с чем."""
    pred = normalize(prediction)
    if not pred:
        return None
    return next((i for i, a in enumerate(answers) if normalize(a) == pred), None)


def exact_match(prediction: str, answers: Sequence[str]) -> bool:
    """Совпадение с одним из допустимых ответов после нормализации. Пустой ответ не совпадает."""
    return match_index(prediction, answers) is not None


def _levenshtein(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def anls(prediction: str, answers: Sequence[str], threshold: float = 0.5) -> float:
    """ANLS (DocVQA): 1 - NL, где NL = расстояние Левенштейна / длина длинной строки;
    NL >= threshold даёт 0. Берётся лучший из допустимых ответов."""
    pred = normalize(prediction)
    best = 0.0
    for answer in answers:
        ref = normalize(answer)
        longest = max(len(pred), len(ref))
        nl = _levenshtein(pred, ref) / longest if longest else 0.0
        best = max(best, 1.0 - nl if nl < threshold else 0.0)
    return best


def cer(prediction: str, reference: str) -> float:
    """Доля ошибочных символов: расстояние Левенштейна / длина эталона, после нормализации.
    Не обрезается сверху: длинная выдумка даёт CER больше 1."""
    ref = normalize(reference)
    if not ref:
        raise ValueError("CER не определён для пустого эталона")
    return _levenshtein(normalize(prediction), ref) / len(ref)


def _aligned_ref_chars(pred: str, ref: str) -> list[bool]:
    """Для каждого символа ref: совпал ли он с тем же символом pred в выравнивании
    по Левенштейну. При равной цене выбирается совпадение."""
    n, m = len(ref), len(pred)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(
                d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (ref[i - 1] != pred[j - 1])
            )
    ok = [False] * n
    i, j = n, m
    while i > 0 and j > 0:
        if ref[i - 1] == pred[j - 1] and d[i][j] == d[i - 1][j - 1]:
            ok[i - 1] = True
            i, j = i - 1, j - 1
        elif d[i][j] == d[i - 1][j - 1] + 1:
            i, j = i - 1, j - 1
        elif d[i][j] == d[i - 1][j] + 1:
            i -= 1
        else:
            j -= 1
    return ok


def kazakh_letter_accuracy(prediction: str, reference: str) -> tuple[int, int]:
    """(верно переданных, всего) казахских букв в reference, после нормализации.
    Буква верна, если в выравнивании ответа с эталоном стоит она же, а не «к» вместо «қ»
    и не латинская «i» вместо «і»."""
    ref, pred = normalize(reference), normalize(prediction)
    ok = _aligned_ref_chars(pred, ref)
    positions = [k for k, c in enumerate(ref) if c in KAZAKH_SPECIFIC_LOWER]
    return sum(ok[k] for k in positions), len(positions)


REFUSAL_PHRASES = tuple(
    normalize(p)
    for p in (
        # условленная фраза промпта (задача 3.4) на трёх языках и близкие формы
        "анықтау мүмкін емес",
        "анықтауға болмайды",
        "определить невозможно",
        "невозможно определить",
        "нельзя определить",
        "не удаётся определить",
        "не удается определить",
        "cannot be determined",
        "impossible to determine",
        "unable to determine",
        "cannot determine",
        "can't determine",
        "not possible to determine",
    )
)


def is_refusal(prediction: str) -> bool:
    """Модель ответила условленной фразой «определить невозможно» (на любом языке).
    Фраза может стоять внутри ответа: «Простите, определить невозможно»."""
    padded = f" {normalize(prediction)} "
    return any(f" {p} " in padded for p in REFUSAL_PHRASES)


YES_WORDS = frozenset({"иә", "ия", "да", "yes", "yeah", "yep"})
NO_WORDS = frozenset({"жоқ", "нет", "нету", "no", "nope"})


def parse_yes_no(prediction: str) -> str | None:
    """Ответ на вопрос yes_no (категория access): иә/да/yes -> "yes", жоқ/нет/no -> "no",
    иначе None. Ответ «и да, и нет» или без слова-ответа = None (ошибка)."""
    words = set(normalize(prediction).split())
    has_yes, has_no = bool(words & YES_WORDS), bool(words & NO_WORDS)
    if has_yes == has_no:
        return None
    return "yes" if has_yes else "no"


@dataclass(frozen=True)
class ItemScore:
    """Оценка одного ответа модели на одну строку разметки.

    None значит «к этой строке метрика не относится» и в среднее не входит.
    """

    refused: bool
    correct: bool | None  # строки с ответом; на фото без ответа None
    hallucinated: bool | None  # только фото без ответа: модель не отказалась
    anls: float | None = None  # read_text
    cer: float | None = None  # read_text, против основного ответа
    kazakh_letters: tuple[int, int] | None = None  # read_text с target_lang=kk


def score_item(annotation: Annotation, prediction: str) -> ItemScore:
    """Оценка сырого ответа модели. Ответ с ошибкой API (None) сюда не передаётся:
    такую строку раннер запускает заново, а не засчитывает."""
    refused = is_refusal(prediction)
    if not annotation.answerable:
        return ItemScore(refused=refused, correct=None, hallucinated=not refused)
    answers = annotation.answers
    if annotation.task_type is TaskType.YES_NO:
        return ItemScore(
            refused=refused, correct=parse_yes_no(prediction) == answers[0], hallucinated=None
        )
    correct = exact_match(prediction, answers)
    if annotation.task_type is not TaskType.READ_TEXT:
        return ItemScore(refused=refused, correct=correct, hallucinated=None)
    return ItemScore(
        refused=refused,
        correct=correct,
        hallucinated=None,
        anls=anls(prediction, answers),
        cer=cer(prediction, answers[0]),
        kazakh_letters=(
            kazakh_letter_accuracy(prediction, answers[0])
            if annotation.target_lang is TargetLang.KK
            else None
        ),
    )


# ---------------------------------------------------------------- прогон целиком


@dataclass
class ScoredRun:
    records: list[ScoreRecord]
    no_answer: list[tuple[str, str, str]]  # ключи только с ошибками API
    not_in_annotations: list[tuple[str, str, str]]  # ответ есть, строки разметки уже нет


def score_results(
    results: Iterable[RunRecord], annotations: Sequence[Annotation], annotations_sha256: str
) -> ScoredRun:
    """Оценить последний ответ по каждому ключу. Порядок — порядок разметки, затем язык."""
    from kab.runner import latest_by_key

    latest = latest_by_key(list(results))
    by_ann = {(a.image_id, a.template_id): a for a in annotations}
    langs = sorted({k[2] for k in latest})
    out: list[ScoreRecord] = []
    no_answer: list[tuple[str, str, str]] = []
    for a in annotations:
        for lang in langs:
            r = latest.get((a.image_id, a.template_id, lang))
            if r is None:
                continue  # эту строку разметки модель не получала (пилот, лимит)
            if r.raw_response is None:
                no_answer.append(r.key)
                continue
            out.append(_score_record(a, r, annotations_sha256))
    orphans = sorted(k for k in latest if (k[0], k[1]) not in by_ann)
    return ScoredRun(out, no_answer, orphans)


def _score_record(a: Annotation, r: RunRecord, annotations_sha256: str) -> ScoreRecord:
    prediction = r.raw_response or ""
    s = score_item(a, prediction)
    matched = None
    if s.correct:
        matched = 0 if a.task_type is TaskType.YES_NO else match_index(prediction, a.answers)
    return ScoreRecord(
        image_id=a.image_id,
        group_id=a.group_id,
        template_id=a.template_id,
        question_lang=r.question_lang,
        model_key=r.model_key,
        model_id=r.model_id,
        prompt_version=r.prompt_version,
        prompt_status=r.prompt_status,
        scoring_version=SCORING_VERSION,
        annotations_sha256=annotations_sha256,
        category=a.category,
        task_type=a.task_type,
        target_lang=a.target_lang,
        answerable=a.answerable,
        answers=a.answers,
        prediction=prediction,
        refused=s.refused,
        correct=s.correct,
        matched_answer=matched,
        hallucinated=s.hallucinated,
        anls=s.anls,
        cer=s.cer,
        kazakh_ok=s.kazakh_letters[0] if s.kazakh_letters else None,
        kazakh_total=s.kazakh_letters[1] if s.kazakh_letters else None,
    )


def _mean(xs: Sequence[float]) -> str:
    return f"{sum(xs) / len(xs):.2f}" if xs else "—"


def _share(a: int, b: int) -> str:
    return f"{a / b:.0%} ({a}/{b})" if b else "—"


@dataclass
class Cell:
    """Простые доли по группе строк, без интервалов (интервалы — stats.py, 3.6)."""

    n: int = 0
    answerable: int = 0
    correct: int = 0
    over_refused: int = 0  # отказ на фото с ответом
    unanswerable: int = 0
    hallucinated: int = 0
    anls: list[float] = field(default_factory=list)
    cer: list[float] = field(default_factory=list)
    kk_ok: int = 0
    kk_total: int = 0

    def add(self, r: ScoreRecord) -> None:
        self.n += 1
        if r.answerable:
            self.answerable += 1
            self.correct += bool(r.correct)
            self.over_refused += r.refused
        else:
            self.unanswerable += 1
            self.hallucinated += bool(r.hallucinated)
        if r.anls is not None:
            self.anls.append(r.anls)
        if r.cer is not None:
            self.cer.append(r.cer)
        if r.kazakh_total is not None:
            self.kk_ok += r.kazakh_ok or 0
            self.kk_total += r.kazakh_total

    def row(self) -> list[str]:
        return [
            str(self.n),
            _share(self.correct, self.answerable),
            _share(self.over_refused, self.answerable),
            _share(self.hallucinated, self.unanswerable),
            _mean(self.anls),
            _mean(self.cer),
            _share(self.kk_ok, self.kk_total),
        ]


SUMMARY_HEADER = ["n", "точность", "лишний отказ", "выдумывание", "ANLS", "CER", "каз. буквы"]


def summarize(records: Sequence[ScoreRecord], by: str | None = None) -> dict[str, Cell]:
    """Доли по группам: by = None (всё) или поле-перечисление ScoreRecord
    (question_lang, category, task_type, target_lang)."""
    cells: dict[str, Cell] = defaultdict(Cell)
    for r in records:
        key = "все" if by is None else str(getattr(r, by).value)
        cells[key].add(r)
    return dict(sorted(cells.items()))


def format_table(title: str, cells: dict[str, Cell]) -> str:
    rows = [[title, *SUMMARY_HEADER]] + [[k, *c.row()] for k, c in cells.items()]
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    return "\n".join(
        "  ".join(v.ljust(w) for v, w in zip(row, widths, strict=True)).rstrip() for row in rows
    )


def score_model(
    model_key: str, prompt_version: str, *, annotations_path: Path, results_dir: Path
) -> tuple[ScoredRun, Path]:
    """Пересобрать scores.jsonl и scores.csv для одной модели и версии промпта."""
    from kab import paths
    from kab.storage import read_jsonl, sha256_file, write_csv, write_text_atomic

    res_path = paths.results_file(model_key, prompt_version, results_dir)
    if not res_path.is_file():
        raise FileNotFoundError(f"Нет ответов {res_path}: сначала kab run {model_key} --execute")
    annotations = read_jsonl(annotations_path, Annotation)
    run = score_results(read_jsonl(res_path, RunRecord), annotations, sha256_file(annotations_path))
    out = paths.scores_file(model_key, prompt_version, results_dir)
    write_text_atomic(out, "".join(r.model_dump_json() + "\n" for r in run.records))
    write_csv(out.with_suffix(".csv"), run.records, ScoreRecord)
    return run, out
