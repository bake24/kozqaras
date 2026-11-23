"""kab intake: единое имя, перевод времени в Алматы, только добавление в data/raw/."""

from __future__ import annotations

import hashlib
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from PIL.ExifTags import IFD

from kab.audit import run_audit
from kab.intake import IntakeError, intake
from kab.schemas import Capture, IntakeRecord, ManifestRow, TimeSource, Transfer
from kab.storage import read_csv, write_csv

NY = "America/New_York"


def _img(path: Path, seed: int, exif: Image.Exif | None = None) -> Path:
    rng = np.random.default_rng(seed)
    im = Image.fromarray(rng.integers(0, 255, (8, 6, 3), dtype=np.uint8)).resize((120, 160))
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path, quality=90, **({"exif": exif} if exif else {}))
    return path


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


@pytest.fixture
def dirs(tmp_path: Path) -> dict[str, Path]:
    return {
        "inbox": tmp_path / "inbox",
        "raw": tmp_path / "data" / "raw",
        "log": tmp_path / "data" / "manifests" / "intake_log.csv",
        "archive": tmp_path / "data" / "archive",
    }


def _run(dirs, files, **kw):
    return intake(files, kw.pop("p", "F01"), "Almaty", NY, dirs["raw"], dirs["log"], **kw)


def test_whatsapp_names_converted_to_almaty_and_numbered(dirs) -> None:
    inbox = dirs["inbox"]
    files = [
        _img(inbox / "WhatsApp Image 2026-11-11 at 14.10.20 (2).jpeg", 3),
        _img(inbox / "WhatsApp Image 2026-11-11 at 14.10.20.jpeg", 1),
        _img(inbox / "WhatsApp Image 2026-11-11 at 14.10.20 (1).jpeg", 2),
        _img(inbox / "WhatsApp Image 2026-11-09 at 06.10.26.jpeg", 4),
    ]
    _run(dirs, files)
    log = {r.original_name: r for r in read_csv(dirs["log"], IntakeRecord)}
    # 14:10 по Нью-Йорку (UTC-5) = 00:10 следующего дня по Алматы (UTC+5)
    assert log["WhatsApp Image 2026-11-11 at 14.10.20.jpeg"].raw_path == (
        "F01/F01_20261112_001020_01_wa.jpg"
    )
    assert log["WhatsApp Image 2026-11-11 at 14.10.20 (1).jpeg"].raw_path.endswith("_02_wa.jpg")
    assert log["WhatsApp Image 2026-11-11 at 14.10.20 (2).jpeg"].raw_path.endswith("_03_wa.jpg")
    first = log["WhatsApp Image 2026-11-09 at 06.10.26.jpeg"]
    assert first.raw_path == "F01/F01_20261109_161026_01_wa.jpg"
    assert first.local_time.utcoffset() == timedelta(hours=5)
    assert first.time_source is TimeSource.WHATSAPP_NAME and first.name_tz == NY
    assert first.transfer is Transfer.WHATSAPP
    # копия побайтово равна исходнику
    for f in files:
        assert _sha(dirs["raw"] / log[f.name].raw_path) == _sha(f)


def test_exif_time_wins_and_gets_cam_tag(dirs) -> None:
    exif = Image.Exif()
    exif[0x010F] = "Apple"  # без основного блока Pillow не пишет вложенный EXIF
    sub = exif.get_ifd(IFD.Exif)
    sub[0x9003] = "2026:03:01 16:42:09"
    sub[0x9011] = "+05:00"
    f = _img(dirs["inbox"] / "IMG_0412.jpg", 5, exif)
    _run(dirs, [f])
    rec = read_csv(dirs["log"], IntakeRecord)[0]
    assert rec.raw_path == "F01/F01_20260301_164209_01_cam.jpg"
    assert rec.time_source is TimeSource.EXIF and rec.name_tz is None
    assert rec.transfer is Transfer.ORIGINAL


def test_rerun_skips_known_files_and_never_overwrites(dirs) -> None:
    f = _img(dirs["inbox"] / "WhatsApp Image 2026-11-09 at 08.52.38.jpeg", 6)
    _run(dirs, [f])
    result = _run(dirs, [f])
    assert result.added == [] and result.skipped_known == [f.name]

    # чужой файл на месте будущего имени: новый получает следующий номер, чужой не тронут
    occupied = dirs["raw"] / "F01" / "F01_20261109_185239_01_wa.jpg"
    occupied.write_bytes(b"not ours")
    g = _img(dirs["inbox"] / "WhatsApp Image 2026-11-09 at 08.52.39.jpeg", 7)
    rec = _run(dirs, [g]).added[0]
    assert rec.raw_path.endswith("185239_02_wa.jpg")
    assert occupied.read_bytes() == b"not ours"


def test_archive_moves_sources_out(dirs) -> None:
    f = _img(dirs["inbox"] / "WhatsApp Image 2026-11-09 at 08.52.40.jpeg", 8)
    sha = _sha(f)
    _run(dirs, [f], archive_dir=dirs["archive"])
    assert not f.exists()
    assert _sha(dirs["archive"] / f.name) == sha


def test_unknown_name_without_exif_is_rejected(dirs) -> None:
    f = _img(dirs["inbox"] / "IMG_9999.jpg", 9)
    with pytest.raises(IntakeError, match="время взять неоткуда"):
        _run(dirs, [f])
    assert not dirs["raw"].exists()  # ничего не скопировано


def test_photographer_code_is_validated(dirs) -> None:
    f = _img(dirs["inbox"] / "WhatsApp Image 2026-11-09 at 08.52.41.jpeg", 10)
    with pytest.raises(IntakeError, match="F01"):
        _run(dirs, [f], p="Asel")


def test_audit_takes_photographer_and_time_from_intake_log(dirs, tmp_path) -> None:
    f = _img(dirs["inbox"] / "WhatsApp Image 2026-11-11 at 14.09.50.jpeg", 11)
    _run(dirs, [f], p="F02", capture=Capture.BLIND_LIKE)
    out = tmp_path / "data" / "manifests" / "manifest.csv"
    sources = tmp_path / "data" / "manifests" / "sources.csv"
    summary = run_audit(dirs["raw"], out, sources, dirs["log"])
    row = read_csv(out, ManifestRow)[0]
    assert row.photographer == "F02" and row.city == "Almaty"
    assert row.transfer is Transfer.WHATSAPP and row.taken_at is None
    assert row.received_at is not None and row.received_at.isoformat() == (
        "2026-11-12T00:09:50+05:00"
    )
    assert summary.unassigned == 0
    assert not sources.exists()  # все файлы из журнала: черновик sources.csv не нужен

    # Тип съёмки партии приходит из журнала; ручная правка в манифесте сильнее.
    assert row.capture is Capture.BLIND_LIKE
    write_csv(out, [row.model_copy(update={"capture": Capture.CLEAN})], ManifestRow)
    run_audit(dirs["raw"], out, sources, dirs["log"])
    assert read_csv(out, ManifestRow)[0].capture is Capture.CLEAN
