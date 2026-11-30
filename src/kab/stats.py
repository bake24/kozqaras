"""Доверительные интервалы. Задача 3.6.

Бутстреп 95% (1000 повторов) для каждой цифры, парный бутстреп для сравнения
двух моделей на одних и тех же строках. Ресэмплинг по group_id, а не по строкам:
кадры одной сцены и два языка вопроса к одному фото не независимы. Без интервала
цифра в отчёт не идёт.

Как считается:
- выборка: группы (group_id) с возвращением, столько же, сколько их в данных;
  в выборку идут все строки выбранной группы, столько раз, сколько группа выпала;
- доля = сумма числителей / сумма знаменателей по выбранным строкам (для точности
  знаменатель 1 на строку, для казахских букв — число букв в эталоне);
- интервал — перцентильный: 2.5% и 97.5% бутстреп-распределения; точка — доля
  на исходных данных (совпадает с ручным подсчётом);
- разрыв kk−ru считается внутри каждой бутстреп-выборки, поэтому у него свой интервал;
- парное сравнение: одни и те же ключи у обеих моделей, разница долей в каждой
  выборке; p — двусторонний: 2·min(доля выборок с разницей ≤ 0, с разницей ≥ 0), не больше 1;
- язык вопроса (таблица 5 статьи): у одной модели пары строк с одним (image_id, template_id),
  заданные на kk и на ru; в пару идут только вопросы, где метрика определена на обоих языках
  (для точности — вопросы с ответом); разница kk−ru — тот же парный бутстреп по group_id;
- генератор numpy PCG64 с заданным сидом: повторный запуск даёт те же интервалы.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from kab.schemas import QuestionLang, ScoreRecord, TargetLang

N_BOOT = 1000
ALPHA = 0.05
SEED = 0


@dataclass(frozen=True)
class Estimate:
    """Доля с интервалом. n — строк в знаменателе (для букв — букв)."""

    value: float | None
    lo: float | None
    hi: float | None
    n: int

    def text(self, percent: bool = True) -> str:
        if self.value is None or self.lo is None or self.hi is None:
            return "—"
        if percent:
            return f"{self.value:.0%} [{self.lo:.0%}, {self.hi:.0%}]"
        return f"{self.value:.2f} [{self.lo:.2f}, {self.hi:.2f}]"


@dataclass(frozen=True)
class Paired:
    """Разница a−b на общих строках, интервал разницы и двусторонний p."""

    diff: float
    lo: float
    hi: float
    p: float
    n: int


def _group_index(groups: Sequence[str]) -> tuple[np.ndarray, int]:
    _, idx = np.unique(np.asarray(groups, dtype=object).astype(str), return_inverse=True)
    return idx, int(idx.max()) + 1 if len(idx) else 0


def _resample_counts(n_groups: int, n_boot: int, seed: int) -> np.ndarray:
    """Матрица (n_boot, n_groups): сколько раз каждая группа попала в выборку."""
    rng = np.random.Generator(np.random.PCG64(seed))
    draws = rng.integers(0, n_groups, size=(n_boot, n_groups))
    counts = np.zeros((n_boot, n_groups), dtype=np.int64)
    np.add.at(counts, (np.arange(n_boot)[:, None], draws), 1)
    return counts


def _per_group(values: np.ndarray, idx: np.ndarray, n_groups: int) -> np.ndarray:
    return np.bincount(idx, weights=values, minlength=n_groups)


def bootstrap_ratio(
    num: Sequence[float],
    den: Sequence[float],
    groups: Sequence[str],
    n_boot: int = N_BOOT,
    alpha: float = ALPHA,
    seed: int = SEED,
) -> Estimate:
    """Доля sum(num)/sum(den) с интервалом, ресэмплинг по группам."""
    num_a, den_a = np.asarray(num, dtype=float), np.asarray(den, dtype=float)
    if not (len(num_a) == len(den_a) == len(groups)):
        raise ValueError("num, den и groups разной длины")
    total = den_a.sum()
    if total == 0:
        return Estimate(None, None, None, 0)
    idx, k = _group_index(groups)
    counts = _resample_counts(k, n_boot, seed)
    b_num = counts @ _per_group(num_a, idx, k)
    b_den = counts @ _per_group(den_a, idx, k)
    with np.errstate(invalid="ignore", divide="ignore"):
        boot = b_num / b_den
    boot = boot[np.isfinite(boot)]
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    return Estimate(float(num_a.sum() / total), float(lo), float(hi), int(total))


def bootstrap_ci(
    values: Sequence[float],
    groups: Sequence[str] | None = None,
    n_boot: int = N_BOOT,
    alpha: float = ALPHA,
    seed: int = SEED,
) -> tuple[float, float, float]:
    """(среднее, нижняя граница, верхняя граница). groups=None — каждая строка своя группа."""
    groups = groups if groups is not None else [str(i) for i in range(len(values))]
    e = bootstrap_ratio(values, [1.0] * len(values), groups, n_boot, alpha, seed)
    if e.value is None or e.lo is None or e.hi is None:
        raise ValueError("Пустая выборка: интервал не определён")
    return e.value, e.lo, e.hi


def bootstrap_gap(
    num_a: Sequence[float],
    den_a: Sequence[float],
    num_b: Sequence[float],
    den_b: Sequence[float],
    groups: Sequence[str],
    n_boot: int = N_BOOT,
    alpha: float = ALPHA,
    seed: int = SEED,
) -> Estimate:
    """Разница двух долей на одних строках: sum(num_a)/sum(den_a) − sum(num_b)/sum(den_b).

    Нужна для разрыва kk−ru: строки kk и ru — разные строки одного набора, у строки
    вне подмножества числитель и знаменатель 0. Группы ресэмплируются один раз для обеих долей.
    """
    arrs = [np.asarray(x, dtype=float) for x in (num_a, den_a, num_b, den_b)]
    if arrs[1].sum() == 0 or arrs[3].sum() == 0:
        return Estimate(None, None, None, 0)
    idx, k = _group_index(groups)
    counts = _resample_counts(k, n_boot, seed)
    s = [counts @ _per_group(a, idx, k) for a in arrs]
    with np.errstate(invalid="ignore", divide="ignore"):
        boot = s[0] / s[1] - s[2] / s[3]
    boot = boot[np.isfinite(boot)]
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    point = arrs[0].sum() / arrs[1].sum() - arrs[2].sum() / arrs[3].sum()
    return Estimate(float(point), float(lo), float(hi), int(arrs[1].sum() + arrs[3].sum()))


def paired_bootstrap(
    a: Sequence[float],
    b: Sequence[float],
    groups: Sequence[str] | None = None,
    n_boot: int = N_BOOT,
    seed: int = SEED,
    alpha: float = ALPHA,
) -> Paired:
    """Средняя разница a−b на одних и тех же строках, интервал и двусторонний p."""
    a_arr, b_arr = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if len(a_arr) != len(b_arr) or len(a_arr) == 0:
        raise ValueError("a и b должны быть одной ненулевой длины: это одни и те же строки")
    groups = groups if groups is not None else [str(i) for i in range(len(a_arr))]
    idx, k = _group_index(groups)
    counts = _resample_counts(k, n_boot, seed)
    n_per = counts @ np.bincount(idx, minlength=k)
    boot = (counts @ _per_group(a_arr - b_arr, idx, k)) / n_per
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    p = min(1.0, 2 * min(float(np.mean(boot <= 0)), float(np.mean(boot >= 0))))
    return Paired(float((a_arr - b_arr).mean()), float(lo), float(hi), p, len(a_arr))


# ---------------------------------------------------------------- метрики из ScoreRecord

Metric = Callable[[ScoreRecord], tuple[float, float]]  # (числитель, знаменатель) строки


def accuracy(r: ScoreRecord) -> tuple[float, float]:
    return (float(bool(r.correct)), 1.0) if r.answerable else (0.0, 0.0)


def hallucination(r: ScoreRecord) -> tuple[float, float]:
    return (float(bool(r.hallucinated)), 1.0) if not r.answerable else (0.0, 0.0)


def over_refusal(r: ScoreRecord) -> tuple[float, float]:
    return (float(r.refused), 1.0) if r.answerable else (0.0, 0.0)


def kazakh_letters(r: ScoreRecord) -> tuple[float, float]:
    if r.kazakh_total is None:
        return 0.0, 0.0
    return float(r.kazakh_ok or 0), float(r.kazakh_total)


def anls(r: ScoreRecord) -> tuple[float, float]:
    return (r.anls, 1.0) if r.anls is not None else (0.0, 0.0)


def only(metric: Metric, target: TargetLang) -> Metric:
    """Та же метрика только на строках с языком текста target (остальные дают 0/0)."""

    def m(r: ScoreRecord) -> tuple[float, float]:
        return metric(r) if r.target_lang is target else (0.0, 0.0)

    return m


def estimate(records: Sequence[ScoreRecord], metric: Metric, **kw: int) -> Estimate:
    pairs = [metric(r) for r in records]
    return bootstrap_ratio(
        [p[0] for p in pairs], [p[1] for p in pairs], [r.group_id for r in records], **kw
    )


def gap(records: Sequence[ScoreRecord], a: Metric, b: Metric, **kw: int) -> Estimate:
    pa, pb = [a(r) for r in records], [b(r) for r in records]
    return bootstrap_gap(
        [p[0] for p in pa],
        [p[1] for p in pa],
        [p[0] for p in pb],
        [p[1] for p in pb],
        [r.group_id for r in records],
        **kw,
    )


@dataclass(frozen=True)
class ModelRow:
    """Строка главной таблицы отчёта (план, этап 3)."""

    model_key: str
    total: Estimate
    kk: Estimate
    ru: Estimate
    gap_kk_ru: Estimate
    hallucination: Estimate
    over_refusal: Estimate
    kazakh_letters: Estimate


def model_row(model_key: str, records: Sequence[ScoreRecord], **kw: int) -> ModelRow:
    return ModelRow(
        model_key=model_key,
        total=estimate(records, accuracy, **kw),
        kk=estimate(records, only(accuracy, TargetLang.KK), **kw),
        ru=estimate(records, only(accuracy, TargetLang.RU), **kw),
        gap_kk_ru=gap(records, only(accuracy, TargetLang.KK), only(accuracy, TargetLang.RU), **kw),
        hallucination=estimate(records, hallucination, **kw),
        over_refusal=estimate(records, over_refusal, **kw),
        kazakh_letters=estimate(records, kazakh_letters, **kw),
    )


def compare(
    a: Sequence[ScoreRecord], b: Sequence[ScoreRecord], metric: Metric = accuracy, **kw: int
) -> Paired:
    """Парное сравнение двух моделей на общих строках, где метрика определена."""
    rb = {r.key: r for r in b}
    keys = [r.key for r in a if r.key in rb and metric(r)[1] > 0 and metric(rb[r.key])[1] > 0]
    ra = {r.key: r for r in a}
    return paired_bootstrap(
        [metric(ra[k])[0] / metric(ra[k])[1] for k in keys],
        [metric(rb[k])[0] / metric(rb[k])[1] for k in keys],
        [ra[k].group_id for k in keys],
        **kw,
    )


@dataclass(frozen=True)
class QuestionLangGap:
    """Одни и те же вопросы одной модели, заданные на казахском и на русском.

    kk и ru — доли на общих парах, diff — парная разница kk−ru (None, если пар нет).
    """

    model_key: str
    kk: Estimate
    ru: Estimate
    diff: Paired | None


def question_lang_gap(
    model_key: str, records: Sequence[ScoreRecord], metric: Metric = accuracy, **kw: int
) -> QuestionLangGap:
    """Разница kk−ru по языку вопроса на парах (image_id, template_id) с обоими языками."""
    by_lang: dict[QuestionLang, dict[tuple[str, str], ScoreRecord]] = {
        QuestionLang.KK: {},
        QuestionLang.RU: {},
    }
    for r in records:
        if metric(r)[1] > 0:
            by_lang[r.question_lang][(r.image_id, r.template_id)] = r
    kk, ru = by_lang[QuestionLang.KK], by_lang[QuestionLang.RU]
    keys = sorted(kk.keys() & ru.keys())
    if not keys:
        empty = Estimate(None, None, None, 0)
        return QuestionLangGap(model_key, empty, empty, None)
    groups = [kk[k].group_id for k in keys]
    if any(kk[k].group_id != ru[k].group_id for k in keys):
        raise ValueError("У одного вопроса на kk и ru разные group_id: оценки с разной разметки")
    m_kk, m_ru = [metric(kk[k]) for k in keys], [metric(ru[k]) for k in keys]
    return QuestionLangGap(
        model_key=model_key,
        kk=bootstrap_ratio([m[0] for m in m_kk], [m[1] for m in m_kk], groups, **kw),
        ru=bootstrap_ratio([m[0] for m in m_ru], [m[1] for m in m_ru], groups, **kw),
        diff=paired_bootstrap([n / d for n, d in m_kk], [n / d for n, d in m_ru], groups, **kw),
    )
