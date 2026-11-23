"""Приём фото в data/raw/ под единым именем. Единственный модуль, который пишет в data/raw/.

Правила:
- В data/raw/ только добавляем: существующий файл никогда не перезаписывается.
- Файл копируется, затем sha256 копии сверяется с исходником; исходник не удаляется
  (по желанию переносится в data/archive/).
- Повторный приём того же файла (тот же sha256) пропускается: журнал intake_log.csv
  отвечает на вопрос «откуда взялся этот файл» для каждого фото.

Имя: <фотограф>_<ГГГГММДД>_<ЧЧММСС>_<nn>_<источник>.<расширение>, например
    F01/F01_20261112_001020_01_wa.jpg
- время всегда в поясе Алматы (+05:00);
- источник времени: cam = время съёмки из EXIF, wa = время получения из имени WhatsApp,
  tg = время получения из имени Telegram. У wa/tg это НЕ время съёмки;
- nn — порядковый номер внутри одной секунды (WhatsApp: «(1)», «(2)» …).
"""

from __future__ import annotations

import re
import shutil
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pillow_heif
from PIL import Image
from PIL.ExifTags import IFD

from kab.paths import INTAKE_LOG, RAW, ensure_writable, is_inside
from kab.schemas import Capture, IntakeRecord, TimeSource, Transfer
from kab.storage import read_csv, sha256_file, write_csv

pillow_heif.register_heif_opener()

LOCAL_TZ = ZoneInfo("Asia/Almaty")  # с 1 марта 2024 весь Казахстан UTC+5
PHOTOGRAPHER_CODE = re.compile(r"^F\d{2}$")

_WHATSAPP = re.compile(
    r"^WhatsApp Image (\d{4}-\d{2}-\d{2}) at (\d{2})\.(\d{2})\.(\d{2})(?: \((\d+)\))?$", re.I
)
_TELEGRAM = re.compile(r"^photo_(\d{4}-\d{2}-\d{2})_(\d{2})-(\d{2})-(\d{2})(?: \((\d+)\))?$", re.I)
_EXT = {".jpeg": ".jpg", ".jpg": ".jpg", ".heic": ".heic", ".heif": ".heic", ".png": ".png"}
_TAG = {TimeSource.EXIF: "cam", TimeSource.WHATSAPP_NAME: "wa", TimeSource.TELEGRAM_NAME: "tg"}


class IntakeError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class Plan:
    """Что сделать с одним файлом. Сначала строим планы для всех, потом копируем."""

    source: Path
    sha256: str
    local_time: datetime
    time_source: TimeSource
    transfer: Transfer
    order: int  # порядок внутри одной секунды


# ---------------------------------------------------------------- время


def _exif_time(path: Path) -> datetime | None:
    try:
        with Image.open(path) as im:
            exif = im.getexif()
            sub = exif.get_ifd(IFD.Exif)
            value = sub.get(0x9003) or exif.get(0x0132)
            offset = sub.get(0x9011)
    except OSError:
        return None
    if not isinstance(value, str):
        return None
    try:
        dt = datetime.strptime(value.strip().rstrip("\x00"), "%Y:%m:%d %H:%M:%S")
    except ValueError:
        return None
    if isinstance(offset, str) and re.fullmatch(r"[+-]\d{2}:\d{2}", offset.strip()):
        return datetime.fromisoformat(dt.isoformat() + offset.strip()).astimezone(LOCAL_TZ)
    # Без пояса в EXIF считаем, что камера стояла на местном времени (съёмка в Казахстане).
    return dt.replace(tzinfo=LOCAL_TZ)


def resolve_time(path: Path, name_tz: ZoneInfo) -> tuple[datetime, TimeSource, Transfer, int]:
    """(время по Алматы, источник времени, способ передачи, номер «(n)» из имени)."""
    if (t := _exif_time(path)) is not None:
        return t, TimeSource.EXIF, Transfer.ORIGINAL, 0
    for regex, source in (
        (_WHATSAPP, TimeSource.WHATSAPP_NAME),
        (_TELEGRAM, TimeSource.TELEGRAM_NAME),
    ):
        if m := regex.match(path.stem):
            date, hh, mm, ss, n = m.groups()
            naive = datetime.fromisoformat(f"{date}T{hh}:{mm}:{ss}")
            local = naive.replace(tzinfo=name_tz).astimezone(LOCAL_TZ)
            transfer = Transfer.WHATSAPP if source is TimeSource.WHATSAPP_NAME else Transfer.UNKNOWN
            return local, source, transfer, int(n or 0)
    raise IntakeError(
        f"{path.name}: нет EXIF и имя не похоже на WhatsApp/Telegram — время взять неоткуда"
    )


def canonical_name(photographer: str, plan: Plan, seq: int, ext: str) -> str:
    t = plan.local_time.astimezone(LOCAL_TZ)
    return f"{photographer}_{t:%Y%m%d_%H%M%S}_{seq:02d}_{_TAG[plan.time_source]}{ext}"


# ---------------------------------------------------------------- приём


@dataclass
class IntakeResult:
    added: list[IntakeRecord]
    skipped_known: list[str]  # такой файл уже принят раньше

    def text(self) -> str:
        lines = [f"Принято: {len(self.added)}, уже были: {len(self.skipped_known)}"]
        lines += [f"  {r.original_name}  ->  {r.raw_path}" for r in self.added[:5]]
        if len(self.added) > 5:
            lines.append(f"  … ещё {len(self.added) - 5} (полный список в intake_log.csv)")
        return "\n".join(lines)


def intake(
    files: list[Path],
    photographer: str,
    city: str,
    name_tz: str = "America/New_York",
    raw_dir: Path = RAW,
    log_path: Path = INTAKE_LOG,
    archive_dir: Path | None = None,
    capture: Capture | None = None,
) -> IntakeResult:
    """Копирует файлы в raw_dir/<фотограф>/ под единым именем.

    capture — как снята вся партия (clean, blind_like, real_user); аудит переносит
    значение в манифест.

    name_tz — часовой пояс телефона, на который пришли файлы (время в именах WhatsApp
    записано по нему). archive_dir — куда перенести исходники после проверки; None = оставить.
    """
    if not PHOTOGRAPHER_CODE.match(photographer):
        raise IntakeError(f"Код фотографа должен быть вида F01, а не {photographer!r}")
    ensure_writable(log_path, raw=raw_dir)
    tz = ZoneInfo(name_tz)
    log = read_csv(log_path, IntakeRecord) if log_path.is_file() else []
    known = {r.sha256 for r in log}

    plans: list[Plan] = []
    skipped: list[str] = []
    seen: set[str] = set()
    for f in sorted(files, key=lambda p: p.name.lower()):
        if f.suffix.lower() not in _EXT:
            raise IntakeError(f"{f.name}: неизвестный формат {f.suffix}")
        sha = sha256_file(f)
        if sha in known or sha in seen:
            skipped.append(f.name)
            continue
        seen.add(sha)
        local, source, transfer, order = resolve_time(f, tz)
        plans.append(Plan(f, sha, local, source, transfer, order))

    # Номер внутри секунды: исходный порядок «(n)», затем имя файла.
    plans.sort(key=lambda p: (p.local_time, p.time_source.value, p.order, p.source.name.lower()))
    dest_dir = raw_dir / photographer
    added: list[IntakeRecord] = []
    counters: dict[str, int] = {}
    for p in plans:
        ext = _EXT[p.source.suffix.lower()]
        stem_key = canonical_name(photographer, p, 0, "")
        seq = counters.get(stem_key, 0)
        while True:  # пропускаем номера, занятые прошлыми приёмами
            seq += 1
            dest = dest_dir / canonical_name(photographer, p, seq, ext)
            if not dest.exists():
                break
        counters[stem_key] = seq

        _copy_new_file(p.source, dest, p.sha256, raw_dir)
        rec = IntakeRecord(
            sha256=p.sha256,
            raw_path=dest.relative_to(raw_dir).as_posix(),
            original_name=p.source.name,
            photographer=photographer,
            city=city,
            transfer=p.transfer,
            time_source=p.time_source,
            name_tz=None if p.time_source is TimeSource.EXIF else name_tz,
            local_time=p.local_time,
            capture=capture,
            ingested_at=datetime.now(UTC).replace(microsecond=0),
        )
        added.append(rec)
        log.append(rec)
        write_csv(log_path, log, IntakeRecord)  # после каждого файла: обрыв не теряет журнал

        if archive_dir is not None:
            _archive(p.source, archive_dir)

    return IntakeResult(added, skipped)


def _copy_new_file(src: Path, dest: Path, sha: str, raw_dir: Path) -> None:
    """Создаёт НОВЫЙ файл в raw_dir. Перезапись существующего невозможна."""
    if not is_inside(dest, raw_dir):
        raise IntakeError(f"{dest} вне {raw_dir}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    shutil.copy2(src, tmp)
    if sha256_file(tmp) != sha:
        tmp.unlink()
        raise IntakeError(f"{src.name}: копия не совпала с оригиналом по sha256")
    try:
        tmp.rename(dest)  # на Windows rename не перезаписывает существующий файл
    except FileExistsError:
        tmp.unlink()
        raise IntakeError(f"{dest} уже существует") from None


def _archive(src: Path, archive_dir: Path) -> None:
    archive_dir.mkdir(parents=True, exist_ok=True)
    target = archive_dir / src.name
    if target.exists():
        raise IntakeError(f"В архиве уже есть {target.name}, исходник не перенесён")
    shutil.move(src, target)
