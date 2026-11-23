"""Инвентаризация фото. Задачи 1.1 и 1.2.

Проходит по data/raw/ (только чтение) и пишет data/manifests/manifest.csv:
стабильный image_id, путь, sha256, размер, разрешение, дата съёмки, телефон,
есть ли GPS, способ передачи, фотограф, город, перцептивный хеш и group_id.

Решения:
- Фотограф, город и способ передачи берутся из data/manifests/sources.csv
  (шаблон пути -> значения). Файлы в data/raw/ не переименовываются и не двигаются.
  Если sources.csv нет, аудит создаёт черновик с найденными партиями.
- ID стабильны: уже известный файл (по sha256) сохраняет свой image_id,
  новые получают следующие номера. Номера не переиспользуются никогда:
  пропавший из data/raw/ файл остаётся в манифесте как исключённый.
- Точная копия (тот же sha256) исключается со ссылкой на оригинал.
- Почти одинаковые кадры (phash, расстояние <= PHASH_MAX_DISTANCE) получают общий
  group_id = g_<номер наименьшего image_id в группе>. Разные ракурсы одного объекта
  phash не ловит: их объединяет человек при сортировке (задача 1.3).
- Перевод HEIC в JPEG здесь не делается: в data/work/ пишет только privacy.py (1.6),
  чтобы там никогда не оказалось файла с EXIF.
- Ручные колонки manifest.csv при повторном запуске сохраняются: excluded,
  exclude_reason, category, capture, same_object_as (сортировка 1.3). capture новых
  партий берётся из журнала приёма, пока не задан вручную.
- same_object_as = image_id другого кадра того же объекта. Такие кадры попадают в одну
  группу вместе с почти одинаковыми по phash. Объединять нужно до разметки и до
  заморозки разбиения: при объединении group_id меняется.
"""

from __future__ import annotations

import fnmatch
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import imagehash
import pillow_heif
from PIL import Image, ImageOps
from PIL.ExifTags import IFD
from pydantic import BaseModel, ConfigDict

from kab.paths import IMAGE_SUFFIXES, INTAKE_LOG, MANIFEST_CSV, RAW, SOURCES_CSV, ensure_writable
from kab.schemas import IntakeRecord, ManifestRow, TimeSource, Transfer, make_image_id
from kab.storage import read_csv, sha256_file, write_csv

pillow_heif.register_heif_opener()

PHASH_MAX_DISTANCE = 8  # из 64 бит; пересжатие даёт 0-4, разные сцены обычно > 20
WHATSAPP_NAME = re.compile(r"^WhatsApp Image (\d{4}-\d{2}-\d{2})", re.IGNORECASE)
MISSING_REASON = "файл пропал из data/raw"
DUPLICATE_PREFIX = "точная копия "
# Сняты с учёта: файл остаётся в data/raw (удалять нельзя), но в работе не участвует.
REPLACED_PREFIX = "заменено оригиналом "  # + image_id оригинала того же кадра
DROPPED_REASON = "нет в новой выгрузке"


def is_retired(row: ManifestRow) -> bool:
    """Файла нет или он снят с учёта: в группы и на страницу сортировки не попадает."""
    reason = row.exclude_reason or ""
    return reason in (MISSING_REASON, DROPPED_REASON) or reason.startswith(REPLACED_PREFIX)


# EXIF-теги
_MAKE, _MODEL, _DATETIME, _ORIENTATION = 0x010F, 0x0110, 0x0132, 0x0112
_DATETIME_ORIGINAL, _OFFSET_ORIGINAL = 0x9003, 0x9011
_GPS_LATITUDE = 0x0002


# ---------------------------------------------------------------- sources.csv


class SourceRule(BaseModel):
    """Строка sources.csv. Первое совпавшее правило побеждает."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    pattern: str  # шаблон пути внутри data/raw/, например "F1/*" или "WhatsApp Image 2026-11-09*"
    photographer: str | None = None
    city: str | None = None
    transfer: Transfer | None = None  # пусто = определить автоматически
    note: str | None = None


def match_rule(source_path: str, rules: list[SourceRule]) -> SourceRule | None:
    p = source_path.lower()
    for rule in rules:
        if fnmatch.fnmatchcase(p, rule.pattern.lower()):
            return rule
    return None


def draft_rules(source_paths: list[str]) -> list[SourceRule]:
    """Черновик sources.csv: по правилу на подпапку и на день пересылки WhatsApp."""
    patterns: dict[str, str] = {}
    for sp in sorted(source_paths):
        if "/" in sp:
            top = sp.split("/", 1)[0]
            patterns.setdefault(f"{top}/*", f"подпапка {top}")
        elif m := WHATSAPP_NAME.match(sp):
            patterns.setdefault(
                f"WhatsApp Image {m.group(1)}*", f"WhatsApp, отправлено {m.group(1)}"
            )
        else:
            patterns.setdefault("*", "остальные файлы в корне data/raw")
    # «*» должен идти последним, иначе перехватит всё
    ordered = sorted(patterns.items(), key=lambda kv: kv[0] == "*")
    return [SourceRule(pattern=p, note=n) for p, n in ordered]


# ---------------------------------------------------------------- чтение фото


@dataclass(frozen=True, slots=True)
class ImageFacts:
    width: int
    height: int
    taken_at: datetime | None
    phone_model: str | None
    has_gps: bool
    phash: str


def _parse_exif_datetime(value: object, offset: object) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        dt = datetime.strptime(value.strip().rstrip("\x00"), "%Y:%m:%d %H:%M:%S")
    except ValueError:
        return None
    if isinstance(offset, str) and re.fullmatch(r"[+-]\d{2}:\d{2}", offset.strip()):
        return datetime.fromisoformat(dt.isoformat() + offset.strip())
    return dt


def _phone_model(make: object, model: object) -> str | None:
    make_s = make.strip().rstrip("\x00") if isinstance(make, str) else ""
    model_s = model.strip().rstrip("\x00") if isinstance(model, str) else ""
    if model_s.lower().startswith(make_s.lower()):
        make_s = ""
    return " ".join(x for x in (make_s, model_s) if x) or None


def read_image_facts(path: Path) -> ImageFacts:
    with Image.open(path) as im:
        exif = im.getexif()
        sub = exif.get_ifd(IFD.Exif)
        gps = exif.get_ifd(IFD.GPSInfo)
        w, h = im.size
        if exif.get(_ORIENTATION) in (5, 6, 7, 8):  # поворот на 90°: ширина и высота меняются
            w, h = h, w
        taken_at = _parse_exif_datetime(
            sub.get(_DATETIME_ORIGINAL) or exif.get(_DATETIME), sub.get(_OFFSET_ORIGINAL)
        )
        phone = _phone_model(exif.get(_MAKE), exif.get(_MODEL))
        im.draft("L", (512, 512))  # JPEG декодируется в уменьшенном виде: быстрее
        small = ImageOps.exif_transpose(im).convert("L")
        phash = str(imagehash.phash(small))
    return ImageFacts(w, h, taken_at, phone, bool(gps.get(_GPS_LATITUDE)), phash)


def detect_transfer(source_path: str, has_exif: bool) -> Transfer:
    if has_exif:
        return Transfer.ORIGINAL
    if WHATSAPP_NAME.match(Path(source_path).name):
        return Transfer.WHATSAPP
    return Transfer.UNKNOWN


# ---------------------------------------------------------------- группы


def _hamming(a: str, b: str) -> int:
    return (int(a, 16) ^ int(b, 16)).bit_count()


def assign_groups(
    rows: list[ManifestRow], max_distance: int = PHASH_MAX_DISTANCE
) -> dict[str, str]:
    """image_id -> group_id. Union-find: близкий phash и ручные same_object_as."""
    ids = [r.image_id for r in rows if r.phash]
    hashes = {r.image_id: r.phash for r in rows if r.phash}
    parent = {r.image_id: r.image_id for r in rows}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, a in enumerate(ids):
        for b in ids[i + 1 :]:
            if _hamming(hashes[a], hashes[b]) <= max_distance:
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)  # корень = наименьший ID
    for r in rows:
        if r.same_object_as is None:
            continue
        if r.same_object_as not in parent:
            raise ValueError(
                f"{r.image_id}: same_object_as={r.same_object_as}, такого фото в манифесте нет"
            )
        ra, rb = find(r.image_id), find(r.same_object_as)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    return {i: "g_" + find(i).removeprefix("kab_") for i in parent}


# ---------------------------------------------------------------- аудит


@dataclass
class AuditSummary:
    total: int = 0
    new: int = 0
    excluded: int = 0
    missing: int = 0
    with_gps: int = 0
    multi_groups: int = 0
    by_photographer: Counter[str] = field(default_factory=Counter)
    by_transfer: Counter[str] = field(default_factory=Counter)
    by_day: Counter[str] = field(default_factory=Counter)
    by_category: Counter[str] = field(default_factory=Counter)
    by_capture: Counter[str] = field(default_factory=Counter)
    sources_draft_created: bool = False
    unassigned: int = 0

    def text(self) -> str:
        def block(title: str, c: Counter[str]) -> list[str]:
            return [f"  {title}:"] + [f"    {k:<24} {v}" for k, v in sorted(c.items())]

        lines = [
            f"Фото в манифесте: {self.total} (новых: {self.new}, исключено: {self.excluded}, "
            f"пропало из raw: {self.missing})",
            f"Групп почти одинаковых кадров (2+ фото): {self.multi_groups}",
            f"С координатами GPS: {self.with_gps} (будут вырезаны в задаче 1.6)",
            *block("По фотографам", self.by_photographer),
            *block("По способу передачи", self.by_transfer),
            *block("По дням", self.by_day),
            *block("По категориям (сортировка 1.3)", self.by_category),
            *block("По типу съёмки", self.by_capture),
        ]
        if self.unassigned:
            lines.append(
                f"! У {self.unassigned} фото не указан фотограф: заполни data/manifests/sources.csv"
                + (" (черновик создан)" if self.sources_draft_created else "")
                + " и запусти аудит ещё раз."
            )
        return "\n".join(lines)


def _list_images(raw_dir: Path) -> list[Path]:
    files = [p for p in raw_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES]
    return sorted(files, key=lambda p: p.relative_to(raw_dir).as_posix().lower())


def run_audit(
    raw_dir: Path = RAW,
    out_csv: Path = MANIFEST_CSV,
    sources_csv: Path = SOURCES_CSV,
    intake_log: Path = INTAKE_LOG,
) -> AuditSummary:
    # Проверка против той папки, которую реально читаем, а не только против paths.RAW.
    for target in (out_csv, sources_csv):
        ensure_writable(target, raw=raw_dir)
    summary = AuditSummary()
    previous = read_csv(out_csv, ManifestRow) if out_csv.is_file() else []
    by_sha = {r.sha256: r for r in previous if r.exclude_reason != MISSING_REASON}
    next_n = max((int(r.image_id[4:]) for r in previous), default=0) + 1

    files = _list_images(raw_dir)
    source_paths = [p.relative_to(raw_dir).as_posix() for p in files]
    shas = [sha256_file(p) for p in files]

    # Принятые через kab intake: фотограф, город, время — из журнала. Остальные — sources.csv.
    intake = (
        {r.sha256: r for r in read_csv(intake_log, IntakeRecord)} if intake_log.is_file() else {}
    )
    legacy = [sp for sp, sha in zip(source_paths, shas, strict=True) if sha not in intake]
    if sources_csv.is_file():
        rules = read_csv(sources_csv, SourceRule)
    elif legacy:
        rules = draft_rules(legacy)
        write_csv(sources_csv, rules, SourceRule)
        summary.sources_draft_created = True
    else:
        rules = []

    prev_by_path = {r.source_path: r for r in previous}
    prev_by_id = {r.image_id: r for r in previous}
    used_ids: set[str] = set()
    rows: list[ManifestRow] = []
    seen_sha: dict[str, str] = {}  # sha256 -> image_id первого вхождения в этом запуске
    for path, sp, sha in zip(files, source_paths, shas, strict=True):
        # ID: тот же путь и те же байты -> прежний ID; файл переименован -> ID по sha256;
        # иначе новый номер.
        same_path = prev_by_path.get(sp)
        moved = by_sha.get(sha)
        if same_path is not None and same_path.sha256 == sha:
            image_id = same_path.image_id
        elif moved is not None and moved.image_id not in used_ids and sha not in seen_sha:
            image_id = moved.image_id
        else:
            image_id = make_image_id(next_n)
            next_n += 1
            summary.new += 1
        used_ids.add(image_id)

        cached = by_sha.get(sha)  # одинаковые байты = одинаковые факты, файл не декодируем
        facts = (
            ImageFacts(
                cached.width,
                cached.height,
                cached.taken_at,
                cached.phone_model,
                cached.has_gps,
                cached.phash or "",
            )
            if cached is not None and cached.phash
            else read_image_facts(path)
        )

        rec = intake.get(sha)
        rule = None if rec else match_rule(sp, rules)
        has_exif = facts.taken_at is not None or facts.phone_model is not None
        if rec:
            transfer, photographer, city = rec.transfer, rec.photographer, rec.city
            received_at = None if rec.time_source is TimeSource.EXIF else rec.local_time
        else:
            transfer = (rule.transfer if rule and rule.transfer else None) or detect_transfer(
                sp, has_exif
            )
            photographer = rule.photographer if rule else None
            city = rule.city if rule else None
            received_at = None

        excluded, reason = False, None
        prev_row = prev_by_id.get(image_id)
        if (
            prev_row
            and prev_row.excluded
            and prev_row.exclude_reason != MISSING_REASON
            and not (prev_row.exclude_reason or "").startswith(DUPLICATE_PREFIX)
        ):
            excluded, reason = True, prev_row.exclude_reason  # ручное решение сохраняем
        # Ручные колонки сортировки сохраняем; capture партии — из журнала приёма.
        category = prev_row.category if prev_row else None
        same_object_as = prev_row.same_object_as if prev_row else None
        capture = (prev_row.capture if prev_row else None) or (rec.capture if rec else None)
        if sha in seen_sha:
            excluded, reason = True, DUPLICATE_PREFIX + seen_sha[sha]
        else:
            seen_sha[sha] = image_id

        rows.append(
            ManifestRow(
                image_id=image_id,
                source_path=sp,
                sha256=sha,
                size_bytes=path.stat().st_size,
                width=facts.width,
                height=facts.height,
                taken_at=facts.taken_at,
                received_at=received_at,
                phone_model=facts.phone_model,
                has_gps=facts.has_gps,
                transfer=transfer,
                photographer=photographer,
                city=city,
                phash=facts.phash or None,
                category=category,
                capture=capture,
                same_object_as=same_object_as,
                excluded=excluded,
                exclude_reason=reason,
            )
        )

    present = {r.image_id for r in rows}
    for old in previous:
        if old.image_id not in present:
            rows.append(old.model_copy(update={"excluded": True, "exclude_reason": MISSING_REASON}))
            summary.missing += 1

    live = [r for r in rows if not is_retired(r)]
    groups = assign_groups(live)
    rows = [
        r.model_copy(update={"group_id": groups.get(r.image_id, r.group_id)})
        for r in sorted(rows, key=lambda r: r.image_id)
    ]
    write_csv(out_csv, rows, ManifestRow)

    summary.total = len(rows)
    summary.excluded = sum(r.excluded for r in rows)
    usable = [r for r in rows if not r.excluded]  # сводка только по пригодным фото
    summary.with_gps = sum(r.has_gps for r in usable)
    sizes = Counter(r.group_id for r in usable)
    summary.multi_groups = sum(1 for n in sizes.values() if n > 1)
    for r in usable:
        summary.by_photographer[r.photographer or "не указан"] += 1
        summary.by_transfer[r.transfer.value] += 1
        summary.by_day[_day_label(r)] += 1
        summary.by_category[r.category.value if r.category else "не указана"] += 1
        summary.by_capture[r.capture.value if r.capture else "не указан"] += 1
    summary.unassigned = summary.by_photographer.get("не указан", 0)
    return summary


def _day_label(r: ManifestRow) -> str:
    if r.taken_at:
        return r.taken_at.date().isoformat() + " (съёмка)"
    if r.received_at:
        return r.received_at.date().isoformat() + " (получено)"
    return "нет даты"
