"""Задачи 1.1-1.2: аудит. Все тесты работают на временной папке, data/raw/ не трогают."""

from __future__ import annotations

import hashlib
import shutil
from datetime import timedelta
from pathlib import Path

import numpy as np
import pillow_heif
import pytest
from PIL import Image
from PIL.ExifTags import IFD

from kab.audit import (
    DROPPED_REASON,
    DUPLICATE_PREFIX,
    MISSING_REASON,
    REPLACED_PREFIX,
    SourceRule,
    assign_groups,
    draft_rules,
    is_retired,
    match_rule,
    run_audit,
)
from kab.paths import RawDataWriteError
from kab.schemas import ManifestRow, Transfer
from kab.storage import read_csv, write_csv

pillow_heif.register_heif_opener()


def _picture(seed: int, size: tuple[int, int] = (240, 320)) -> Image.Image:
    """Гладкая случайная картинка: у разных seed далёкий phash, пересжатие его не меняет."""
    rng = np.random.default_rng(seed)
    small = Image.fromarray(rng.integers(0, 255, (8, 6, 3), dtype=np.uint8))
    return small.resize(size, Image.Resampling.BICUBIC)


def _iphone_exif(gps: bool = True) -> Image.Exif:
    exif = Image.Exif()
    exif[0x010F] = "Apple"
    exif[0x0110] = "iPhone 14 Pro"
    sub = exif.get_ifd(IFD.Exif)
    sub[0x9003] = "2026:03:01 16:42:09"
    sub[0x9011] = "+05:00"
    if gps:
        g = exif.get_ifd(IFD.GPSInfo)
        g[1] = "N"
        g[2] = (43.0, 15.0, 0.0)
    return exif


def _snapshot(d: Path) -> dict[str, str]:
    return {
        p.relative_to(d).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(d.rglob("*"))
        if p.is_file()
    }


@pytest.fixture
def env(tmp_path: Path) -> dict[str, Path]:
    raw = tmp_path / "data" / "raw"
    (raw / "F1").mkdir(parents=True)
    _picture(1).save(raw / "F1" / "a.jpg", quality=95, exif=_iphone_exif())
    shutil.copy(raw / "F1" / "a.jpg", raw / "F1" / "a_copy.jpg")  # точная копия
    _picture(1).save(raw / "F1" / "a_recompressed.jpg", quality=60)  # почти дубль
    _picture(2).save(raw / "WhatsApp Image 2026-11-09 at 06.10.26.jpeg", quality=80)
    _picture(3).save(raw / "F1" / "c.heic", exif=_iphone_exif(gps=False).tobytes())
    out = tmp_path / "data" / "manifests" / "manifest.csv"
    sources = tmp_path / "data" / "manifests" / "sources.csv"
    intake_log = tmp_path / "data" / "manifests" / "intake_log.csv"
    return {"raw": raw, "out": out, "sources": sources, "intake": intake_log}


def _run(env: dict[str, Path]):
    return run_audit(env["raw"], env["out"], env["sources"], env["intake"])


def _rows(env: dict[str, Path]) -> dict[str, ManifestRow]:
    return {r.source_path: r for r in read_csv(env["out"], ManifestRow)}


def test_manifest_fields(env) -> None:
    summary = _run(env)
    rows = _rows(env)
    assert summary.total == summary.new == 5
    a = rows["F1/a.jpg"]
    assert a.phone_model == "Apple iPhone 14 Pro"
    assert a.taken_at is not None and a.taken_at.utcoffset() == timedelta(hours=5)
    assert a.has_gps and a.transfer is Transfer.ORIGINAL
    assert (a.width, a.height) == (240, 320)
    heic = rows["F1/c.heic"]
    assert heic.phone_model == "Apple iPhone 14 Pro" and not heic.has_gps
    wa = rows["WhatsApp Image 2026-11-09 at 06.10.26.jpeg"]
    assert wa.transfer is Transfer.WHATSAPP and wa.taken_at is None and not wa.has_gps


def test_ids_are_sequential_by_path(env) -> None:
    _run(env)
    ids = [r.image_id for r in read_csv(env["out"], ManifestRow)]
    assert ids == [f"kab_00000{i}" for i in range(1, 6)]
    assert _rows(env)["F1/a.jpg"].image_id == "kab_000001"


def test_exact_copy_excluded_and_near_duplicates_grouped(env) -> None:
    _run(env)
    rows = _rows(env)
    a, copy, recompressed = rows["F1/a.jpg"], rows["F1/a_copy.jpg"], rows["F1/a_recompressed.jpg"]
    assert copy.excluded and copy.exclude_reason == DUPLICATE_PREFIX + a.image_id
    assert a.group_id == copy.group_id == recompressed.group_id == "g_000001"
    others = {
        rows["F1/c.heic"].group_id,
        rows["WhatsApp Image 2026-11-09 at 06.10.26.jpeg"].group_id,
    }
    assert a.group_id not in others and len(others) == 2


def test_rerun_is_idempotent_and_raw_untouched(env) -> None:
    before = _snapshot(env["raw"])
    _run(env)
    first = env["out"].read_bytes()
    second_summary = _run(env)
    assert env["out"].read_bytes() == first
    assert second_summary.new == 0
    assert _snapshot(env["raw"]) == before


def test_new_files_get_next_ids_old_ids_stable(env) -> None:
    _run(env)
    old = {k: v.image_id for k, v in _rows(env).items()}
    _picture(4).save(env["raw"] / "F1" / "0_first_alphabetically.jpg")
    summary = _run(env)
    rows = _rows(env)
    assert summary.new == 1
    assert rows["F1/0_first_alphabetically.jpg"].image_id == "kab_000006"
    assert all(rows[k].image_id == v for k, v in old.items())


def test_missing_file_keeps_its_id_reserved(env) -> None:
    _run(env)
    (env["raw"] / "F1" / "c.heic").unlink()
    _run(env)
    gone = _rows(env)["F1/c.heic"]
    assert gone.excluded and gone.exclude_reason == MISSING_REASON
    _picture(5).save(env["raw"] / "F1" / "d.jpg")
    _run(env)
    assert _rows(env)["F1/d.jpg"].image_id == "kab_000006"  # номер 5 не переиспользован


def test_manual_exclusion_survives_rerun(env) -> None:
    _run(env)
    rows = read_csv(env["out"], ManifestRow)
    edited = [
        r.model_copy(update={"excluded": True, "exclude_reason": "лицо крупно"})
        if r.source_path == "F1/c.heic"
        else r
        for r in rows
    ]
    write_csv(env["out"], edited, ManifestRow)
    _run(env)
    assert _rows(env)["F1/c.heic"].exclude_reason == "лицо крупно"


def test_retired_rows_keep_reason_and_leave_groups(env) -> None:
    """Старая копия заменена оригиналом: файл в raw остаётся, но в группы не входит."""
    _run(env)
    rows = _rows(env)
    a, recompressed = rows["F1/a.jpg"], rows["F1/a_recompressed.jpg"]
    assert a.group_id == recompressed.group_id == "g_000001"
    reasons = {
        "F1/a.jpg": REPLACED_PREFIX + recompressed.image_id,
        "F1/c.heic": DROPPED_REASON,
    }
    edited = [
        r.model_copy(update={"excluded": True, "exclude_reason": reasons[r.source_path]})
        if r.source_path in reasons
        else r
        for r in read_csv(env["out"], ManifestRow)
    ]
    write_csv(env["out"], edited, ManifestRow)

    before = _snapshot(env["raw"])
    _run(env)
    after = _rows(env)
    assert {k: after[k].exclude_reason for k in reasons} == reasons
    assert all(is_retired(after[k]) for k in reasons)
    assert not is_retired(after["F1/a_copy.jpg"])  # точная копия — обычное исключение
    # группа теперь названа по наименьшему из оставшихся кадров
    assert after["F1/a_recompressed.jpg"].group_id == after["F1/a_copy.jpg"].group_id == "g_000002"
    assert _snapshot(env["raw"]) == before


def test_is_retired_reasons() -> None:
    base = {
        "image_id": "kab_000001",
        "source_path": "F1/a.jpg",
        "sha256": "a" * 64,
        "size_bytes": 1,
        "width": 240,
        "height": 320,
        "has_gps": False,
        "transfer": "original",
    }
    for reason, retired in (
        (MISSING_REASON, True),
        (DROPPED_REASON, True),
        (REPLACED_PREFIX + "kab_000002", True),
        ("лицо крупно", False),
        (DUPLICATE_PREFIX + "kab_000002", False),
    ):
        row = ManifestRow(**base, excluded=True, exclude_reason=reason)
        assert is_retired(row) is retired, reason
    assert not is_retired(ManifestRow(**base))


def test_sorting_columns_survive_rerun_and_merge_groups(env) -> None:
    """Задача 1.3: категория, тип съёмки и «тот же объект» ставятся руками."""
    _run(env)
    before = _rows(env)
    heic, wa = before["F1/c.heic"], before["WhatsApp Image 2026-11-09 at 06.10.26.jpeg"]
    assert heic.group_id != wa.group_id
    manual = {"category": "signs", "capture": "clean", "same_object_as": heic.image_id}
    edited = [
        r.model_copy(update=manual) if r.image_id == wa.image_id else r
        for r in read_csv(env["out"], ManifestRow)
    ]
    write_csv(env["out"], edited, ManifestRow)

    summary = _run(env)
    after = _rows(env)
    wa2 = after["WhatsApp Image 2026-11-09 at 06.10.26.jpeg"]
    assert (wa2.category, wa2.capture, wa2.same_object_as) == ("signs", "clean", heic.image_id)
    assert wa2.group_id == after["F1/c.heic"].group_id == min(heic.group_id, wa.group_id)
    assert after["F1/a.jpg"].group_id == before["F1/a.jpg"].group_id  # чужие группы целы
    assert summary.by_category == {"signs": 1, "не указана": 3}
    assert "По категориям" in summary.text()

    first = env["out"].read_bytes()
    _run(env)
    assert env["out"].read_bytes() == first


def test_same_object_as_must_point_to_known_photo(env) -> None:
    _run(env)
    rows = read_csv(env["out"], ManifestRow)
    rows[0] = rows[0].model_copy(update={"same_object_as": "kab_000999"})
    write_csv(env["out"], rows, ManifestRow)
    with pytest.raises(ValueError, match="kab_000999, такого фото в манифесте нет"):
        _run(env)


def test_sources_draft_then_rules_applied(env) -> None:
    summary = _run(env)
    assert summary.sources_draft_created and summary.unassigned == 4  # копия исключена
    draft = read_csv(env["sources"], SourceRule)
    assert [r.pattern for r in draft] == ["F1/*", "WhatsApp Image 2026-11-09*"]

    filled = [
        draft[0].model_copy(update={"photographer": "F1", "city": "ALA"}),
        draft[1].model_copy(update={"photographer": "F2", "city": "ALA"}),
    ]
    write_csv(env["sources"], filled, SourceRule)
    summary = _run(env)
    rows = _rows(env)
    assert rows["F1/a.jpg"].photographer == "F1" and rows["F1/a.jpg"].city == "ALA"
    assert rows["WhatsApp Image 2026-11-09 at 06.10.26.jpeg"].photographer == "F2"
    assert summary.unassigned == 0 and not summary.sources_draft_created


def test_rule_can_override_transfer() -> None:
    rules = [SourceRule(pattern="canva/*", transfer=Transfer.UNKNOWN), SourceRule(pattern="*")]
    assert match_rule("Canva/X.JPG", rules).transfer is Transfer.UNKNOWN  # без учёта регистра
    assert match_rule("other.jpg", rules).pattern == "*"


def test_draft_puts_catch_all_last() -> None:
    rules = draft_rules(["z.jpg", "F2/b.jpg", "WhatsApp Image 2026-11-11 at 1.jpeg"])
    assert [r.pattern for r in rules][-1] == "*"


def test_groups_use_smallest_id_and_are_transitive() -> None:
    base = {
        "sha256": "a" * 64,
        "size_bytes": 1,
        "width": 1,
        "height": 1,
        "has_gps": False,
        "transfer": "original",
    }
    rows = [
        ManifestRow(image_id="kab_000003", source_path="c", phash="0000000000000000", **base),
        ManifestRow(image_id="kab_000001", source_path="a", phash="000000000000001f", **base),
        ManifestRow(image_id="kab_000002", source_path="b", phash="00000000000003ff", **base),
        ManifestRow(image_id="kab_000004", source_path="d", phash="ffffffffffffffff", **base),
    ]
    g = assign_groups(rows, max_distance=5)
    # 3~1 (5 бит), 1~2 (5 бит), 3 и 2 далеки (10 бит), но связаны через 1
    assert g["kab_000001"] == g["kab_000002"] == g["kab_000003"] == "g_000001"
    assert g["kab_000004"] == "g_000004"


def test_manifest_cannot_be_written_into_raw(env) -> None:
    with pytest.raises(RawDataWriteError):
        run_audit(env["raw"], env["raw"] / "manifest.csv", env["sources"])
