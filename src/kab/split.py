"""Разбиение и заморозка (4.6), проверка утечек (4.7).

Правила разбиения:
- делятся группы (group_id), а не фото: снимки одного объекта всегда в одной части;
- доли test 60% / train 30% / dev 10% выдерживаются внутри каждого слоя
  «категория × язык текста» (kk, если в группе есть строка с kk; иначе ru; иначе other);
- внутри слоя порядок групп задаёт sha256("<seed>:<group_id>"), каждая следующая группа
  идёт в часть с наибольшим недобором до нужной доли (при равенстве: test, train, dev);
- закреплённые группы (pinned) жребий не проходят:
  pilot     — фото, которое хоть раз гонялось с черновым промптом (prompt_status=draft
              в results/): на нём подбирали промпт и правила, поэтому только train;
  real_user — фото от незрячих пользователей: целиком в test (план 4.6);
  фото или группа, где есть и то и другое, — ошибка, решает человек; его решение
  записывается в REAL_USER_TO_TRAIN (закрепление pilot+real_user, часть train);
- в разбиение попадают только группы с разметкой: фото без разметки ждут следующего запуска.

Заморозка. Записанная часть группы и фото не меняется никогда. Повторный запуск
добавляет только новые группы (версия s1 -> s2 …) и ничего не пишет, если новых нет.
sha256 файла после каждой версии записывается в журнал.

check_leaks() запускается перед КАЖДЫМ обучением; пустой список = можно обучать:
- размеченная группа не в разбиении (сначала kab split);
- фото сменило часть: группы слились после заморозки (same_object_as, phash);
- почти одинаковые кадры (phash, расстояние <= LEAK_PHASH_DISTANCE) в разных частях;
- пилотное фото в test; фото real_user не в test.
"""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from kab import paths
from kab.audit import is_retired
from kab.schemas import Annotation, Capture, ManifestRow, Split, SplitManifest
from kab.storage import iter_jsonl_raw, read_csv, read_jsonl, write_json_atomic

RATIOS: dict[Split, float] = {Split.TEST: 0.6, Split.TRAIN: 0.3, Split.DEV: 0.1}
# Недобор считается в целых долях из 10: в дробях 0.3 * 45 = 13.4999…, и ничья
# train/dev решалась бы ошибкой округления, а не порядком _ORDER.
_WEIGHTS: dict[Split, int] = {Split.TEST: 6, Split.TRAIN: 3, Split.DEV: 1}
_ORDER = (Split.TEST, Split.TRAIN, Split.DEV)  # порядок при равном недоборе
# Порог утечки строже порога группировки аудита (8): на 24 ноября между разными группами
# ближайшие пары на 12 и 14, это разные сцены и монеты на одном столе (проверено глазами).
LEAK_PHASH_DISTANCE = 10
PIN_PILOT = "pilot"
PIN_REAL_USER = "real_user"
PIN_PILOT_REAL_USER = "pilot+real_user"
# Фото real_user, которые были в пилоте: решение человека, а не правило. В test им нельзя
# (на них подбирали промпт), поэтому train. 24 ноября: kab_000184 (вывеска SHOPCHIK),
# в test остаются 3 фото real_user из 4. Новый такой случай останавливает kab split.
REAL_USER_TO_TRAIN: frozenset[str] = frozenset({"kab_000184"})


class SplitError(ValueError):
    pass


# ---------------------------------------------------------------- входы


@dataclass
class Inputs:
    """Активные фото с разметкой и то, что нужно для слоёв и закреплений."""

    group_of: dict[str, str]  # image_id -> group_id (по манифесту)
    stratum: dict[str, tuple[str, str]]  # group_id -> (категория, язык)
    pins: dict[str, str]  # group_id -> причина
    phash: dict[str, str] = field(default_factory=dict)  # image_id -> phash
    pilot_images: set[str] = field(default_factory=set)
    real_user_images: set[str] = field(default_factory=set)


def pilot_images(results_dir: Path) -> set[str]:
    """Фото, которые хоть раз отправлялись с черновым промптом (results/<модель>/<промпт>.jsonl)."""
    found: set[str] = set()
    for path in sorted(results_dir.glob("*/*.jsonl")):
        if path.name.endswith(".scores.jsonl"):
            continue
        for _, row in iter_jsonl_raw(path):
            if row.get("prompt_status") == "draft" and row.get("image_id"):
                found.add(str(row["image_id"]))
    return found


def _lang_bucket(langs: set[str]) -> str:
    if "kk" in langs:
        return "kk"
    if "ru" in langs:
        return "ru"
    return "other"


def collect(
    manifest_rows: list[ManifestRow],
    annotations: list[Annotation],
    pilot: set[str],
    real_user_to_train: frozenset[str] = frozenset(),
) -> Inputs:
    active = {
        r.image_id: r
        for r in manifest_rows
        if not r.excluded and not is_retired(r) and r.group_id is not None
    }
    annotated = {a.image_id for a in annotations if a.image_id in active}
    group_of = {i: str(active[i].group_id) for i in annotated}

    cats: dict[str, Counter[str]] = defaultdict(Counter)
    langs: dict[str, set[str]] = defaultdict(set)
    for i, g in group_of.items():
        cat = active[i].category
        cats[g][cat.value if cat else "none"] += 1
    for a in annotations:
        if a.image_id in group_of:
            langs[group_of[a.image_id]].add(a.target_lang.value)
    stratum = {
        g: (min(c, key=lambda k: (-c[k], k)), _lang_bucket(langs[g])) for g, c in cats.items()
    }

    real_user = {i for i in group_of if active[i].capture is Capture.REAL_USER}
    pilot_here = {i for i in group_of if i in pilot}
    pins: dict[str, str] = {}
    decided = pilot_here & real_user & real_user_to_train
    real_user -= decided
    both = sorted(pilot_here & real_user)
    if both:
        raise SplitError(
            f"{', '.join(both)}: фото real_user (только test) было в пилоте (только train). "
            "Решает человек: в train с пометкой или исключить фото."
        )
    reasons: dict[str, set[str]] = defaultdict(set)
    for i in pilot_here | real_user:
        if i in decided:
            reasons[group_of[i]].add(PIN_PILOT_REAL_USER)
        else:
            reasons[group_of[i]].add(PIN_PILOT if i in pilot_here else PIN_REAL_USER)
    for g, rs in sorted(reasons.items()):
        if PIN_REAL_USER in rs and len(rs) > 1:  # test и train в одной группе
            raise SplitError(
                f"Группа {g}: в ней и пилотное фото (только train), и real_user (только test). "
                "Решает человек: разделить группу или исключить фото."
            )
        pins[g] = PIN_PILOT_REAL_USER if PIN_PILOT_REAL_USER in rs else rs.pop()
    return Inputs(
        group_of=group_of,
        stratum=stratum,
        pins=pins,
        phash={i: active[i].phash for i in group_of if active[i].phash},
        pilot_images=pilot_here,
        real_user_images=real_user,
    )


def load_inputs(
    manifest: Path = paths.MANIFEST_CSV,
    annotations: Path = paths.ANNOTATIONS_JSONL,
    results_dir: Path = paths.RESULTS,
) -> Inputs:
    return collect(
        read_csv(manifest, ManifestRow),
        read_jsonl(annotations, Annotation),
        pilot_images(results_dir),
        REAL_USER_TO_TRAIN,
    )


# ---------------------------------------------------------------- разбиение


def _rank(seed: int, group_id: str) -> str:
    return hashlib.sha256(f"{seed}:{group_id}".encode()).hexdigest()


def assign(inputs: Inputs, existing: dict[str, Split], seed: int) -> dict[str, Split]:
    """Части для групп, которых ещё нет в existing. Существующие не трогает."""
    pinned_split = {
        PIN_PILOT: Split.TRAIN,
        PIN_PILOT_REAL_USER: Split.TRAIN,
        PIN_REAL_USER: Split.TEST,
    }
    counts: dict[tuple[str, str], Counter[Split]] = defaultdict(Counter)
    for g, s in existing.items():
        if g in inputs.stratum:
            counts[inputs.stratum[g]][s] += 1
    new: dict[str, Split] = {}
    fresh = sorted(g for g in inputs.stratum if g not in existing)
    for g in fresh:
        if g in inputs.pins:
            new[g] = pinned_split[inputs.pins[g]]
            counts[inputs.stratum[g]][new[g]] += 1
    free = sorted(
        (g for g in fresh if g not in inputs.pins),
        key=lambda g: (inputs.stratum[g], _rank(seed, g)),
    )
    for g in free:
        c = counts[inputs.stratum[g]]
        total = sum(c.values()) + 1
        new[g] = max(_ORDER, key=lambda s: (_WEIGHTS[s] * total - 10 * c[s], -_ORDER.index(s)))
        c[new[g]] += 1
    return new


def freeze_split(
    out: Path = paths.SPLITS_JSON,
    seed: int = 0,
    inputs: Inputs | None = None,
    now: datetime | None = None,
) -> tuple[SplitManifest, bool]:
    """(разбиение, записан ли файл). Новых групп нет — файл не трогается."""
    inputs = inputs or load_inputs()
    old = (
        SplitManifest.model_validate_json(out.read_text(encoding="utf-8"))
        if out.is_file()
        else None
    )
    if old is not None and old.seed != seed:
        raise SplitError(f"Разбиение заморожено с сидом {old.seed}, сид менять нельзя")
    existing = dict(old.groups) if old else {}
    new = assign(inputs, existing, seed)
    groups = {**existing, **new}
    images = dict(old.images) if old else {}
    # новое фото уже замороженной группы получает её часть; записанные фото не трогаем
    added = {i: groups[g] for i, g in inputs.group_of.items() if i not in images}
    if old is not None and not new and not added:
        return old, False
    images.update(added)
    pinned = dict(old.pinned) if old else {}
    pinned.update({g: r for g, r in inputs.pins.items() if g in new})
    n = int(old.version.removeprefix("s")) + 1 if old else 1
    manifest = SplitManifest(
        version=f"s{n}",
        seed=seed,
        created_at=now or datetime.now(UTC),
        ratios=RATIOS,
        groups=dict(sorted(groups.items())),
        images=dict(sorted(images.items())),
        pinned=dict(sorted(pinned.items())),
    )
    write_json_atomic(out, manifest)
    return manifest, True


# ---------------------------------------------------------------- утечки


def _hamming(a: str, b: str) -> int:
    return (int(a, 16) ^ int(b, 16)).bit_count()


def find_leaks(split: SplitManifest, inputs: Inputs) -> list[str]:
    leaks: list[str] = []
    part: dict[str, Split] = {}
    for i, g in sorted(inputs.group_of.items()):
        if g not in split.groups:
            leaks.append(f"{i}: группа {g} не в разбиении (сначала kab split)")
            continue
        part[i] = split.groups[g]
        was = split.images.get(i)
        if was is not None and was != part[i]:
            leaks.append(f"{i}: было в {was.value}, теперь его группа {g} в {part[i].value}")
    ids = sorted(i for i in part if i in inputs.phash)
    for n, a in enumerate(ids):
        for b in ids[n + 1 :]:
            if part[a] != part[b]:
                d = _hamming(inputs.phash[a], inputs.phash[b])
                if d <= LEAK_PHASH_DISTANCE:
                    leaks.append(
                        f"{a} ({part[a].value}) и {b} ({part[b].value}): phash {d} "
                        f"<= {LEAK_PHASH_DISTANCE}, почти одинаковые кадры в разных частях"
                    )
    for i in sorted(inputs.pilot_images):
        if part.get(i) is Split.TEST:
            leaks.append(f"{i}: пилотное фото (черновой промпт) в test")
    for i in sorted(inputs.real_user_images):
        if i in part and part[i] is not Split.TEST:
            leaks.append(f"{i}: фото real_user в {part[i].value}, а должно быть в test")
    return leaks


def check_leaks(splits: Path = paths.SPLITS_JSON, inputs: Inputs | None = None) -> list[str]:
    """Список найденных утечек; пустой список = можно обучать."""
    if not splits.is_file():
        return [f"Нет {splits}: сначала kab split (4.6)"]
    split = SplitManifest.model_validate_json(splits.read_text(encoding="utf-8"))
    return find_leaks(split, inputs or load_inputs())


def load_split(path: Path = paths.SPLITS_JSON) -> SplitManifest:
    if not path.is_file():
        raise SplitError(f"Нет {path}: сначала kab split (4.6)")
    return SplitManifest.model_validate_json(path.read_text(encoding="utf-8"))


def part_of_image(split: SplitManifest, image_id: str) -> Split | None:
    """Часть фото, записанная при заморозке; None — фото размечено после неё (kab split)."""
    return split.images.get(image_id)


def summary(split: SplitManifest, inputs: Inputs) -> list[str]:
    """Строки отчёта: доли по группам, фото и строкам разметки — по частям и слоям."""
    total = Counter(split.groups[g] for g in inputs.stratum if g in split.groups)
    photos = Counter(split.groups[g] for g in inputs.group_of.values() if g in split.groups)
    n = sum(total.values()) or 1
    lines = [
        "часть   группы        фото",
        *(f"{s.value:6}  {total[s]:4} ({total[s] / n:.0%})  {photos[s]:4}" for s in _ORDER),
        "закреплены: "
        + ", ".join(f"{r} {c}" for r, c in sorted(Counter(split.pinned.values()).items())),
        "слой (категория, язык): test/train/dev",
    ]
    by: dict[tuple[str, str], Counter[Split]] = defaultdict(Counter)
    for g, st in inputs.stratum.items():
        if g in split.groups:
            by[st][split.groups[g]] += 1
    for st in sorted(by):
        c = by[st]
        lines.append(f"  {st[0]:10} {st[1]:5}  {c[Split.TEST]}/{c[Split.TRAIN]}/{c[Split.DEV]}")
    return lines
