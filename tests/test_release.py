"""Задача 4.10: локальная выгрузка для Hugging Face с проверками приватности и согласий."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from kab import release
from kab.schemas import PrivacyBox, PrivacyRow, Split
from kab.storage import sha256_file
from test_second import ann, mrow

NOW = datetime(2026, 11, 24, tzinfo=UTC)


def jpeg(path: Path, exif: bool = False) -> None:
    im = Image.new("RGB", (30, 20), "white")
    if exif:
        e = Image.Exif()
        e[0x010F] = "Apple"
        im.save(path, exif=e.tobytes())
    else:
        im.save(path)


def prow(n: int, work: Path, reviewed: bool = True) -> PrivacyRow:
    f = work / f"kab_{n:06d}.jpg"
    return PrivacyRow(
        image_id=f"kab_{n:06d}",
        raw_sha256=f"{n:064x}",
        width=30,
        height=20,
        detector="test",
        boxes=(PrivacyBox(kind="face", x1=0, y1=0, x2=5, y2=5),),
        reviewed=reviewed,
        work_sha256=sha256_file(f),
        processed_at=NOW,
    )


@pytest.fixture
def inp(tmp_path: Path) -> release.Inputs:
    work = tmp_path / "work"
    work.mkdir()
    for n in range(1, 8):
        jpeg(work / f"kab_{n:06d}.jpg", exif=n == 5)
    parts = {
        1: Split.TEST,
        2: Split.TEST,
        3: Split.TRAIN,
        4: Split.DEV,
        5: Split.TEST,
        7: Split.TEST,
    }
    anns = [ann(n) for n in range(1, 8)] + [
        ann(1, "signs.read_ru", target_lang="ru", answers=["АПТЕКА"])
    ]
    return release.Inputs(
        manifest=[mrow(n) for n in range(1, 8)],
        annotations=anns,
        privacy=[prow(n, work, reviewed=n != 7) for n in range(1, 8)],
        images={f"kab_{n:06d}": p for n, p in parts.items()},
        split_version="s1",
        consent={"F01": True},
        work=work,
        sha256={"annotations.jsonl": "0" * 64},
    )


def build(inp: release.Inputs, root: Path) -> dict[str, Any]:
    return release.build_release("v0", inp, root=root, now=NOW)


def test_only_checked_photos_go_out_with_reasons(inp: release.Inputs, tmp_path: Path) -> None:
    r = build(inp, tmp_path / "rel")
    assert r["counts"] == {
        "train": {"images": 1, "questions": 1},
        "validation": {"images": 1, "questions": 1},  # dev публикуется как validation
        "test": {"images": 2, "questions": 3},
    }
    assert set(r["skipped"]) == {"kab_000005", "kab_000006", "kab_000007"}
    assert "EXIF" in r["skipped"]["kab_000005"]
    assert "разбиении" in r["skipped"]["kab_000006"]
    assert "не проверено" in r["skipped"]["kab_000007"]
    assert r["ready"] is True and r["manual_checks"]


def test_metadata_is_one_row_per_photo_without_private_fields(
    inp: release.Inputs, tmp_path: Path
) -> None:
    build(inp, tmp_path / "rel")
    rows = [
        json.loads(x)
        for x in (tmp_path / "rel/v0/test/metadata.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    first = rows[0]
    assert first["file_name"] == "kab_000001.jpg" and first["blurred_regions"] == 1
    assert [q["template_id"] for q in first["questions"]] == ["signs.read_kk", "signs.read_ru"]
    text = json.dumps(rows, ensure_ascii=False)
    for private in ("source_path", "sha256", "taken_at", "phone_model", "has_gps", "F01_2026"):
        assert private not in text
    copied = tmp_path / "rel/v0/test/kab_000001.jpg"
    assert sha256_file(copied) == sha256_file(inp.work / "kab_000001.jpg")


def test_missing_consent_blocks_publication_but_not_build(
    inp: release.Inputs, tmp_path: Path
) -> None:
    inp.consent = {}
    r = build(inp, tmp_path / "rel")
    assert r["ready"] is False and "F01" in r["blockers"][0]
    assert (tmp_path / "rel/v0/README.md").is_file()


def test_rebuild_is_idempotent_and_drops_stale_photos(inp: release.Inputs, tmp_path: Path) -> None:
    root = tmp_path / "rel"
    first = build(inp, root)
    assert build(inp, root)["files_sha256"] == first["files_sha256"]
    inp.images.pop("kab_000002")
    r = build(inp, root)
    assert not (root / "v0/test/kab_000002.jpg").exists()
    assert "test/kab_000002.jpg" not in r["files_sha256"]


def test_card_has_hub_header_counts_and_placeholders(inp: release.Inputs, tmp_path: Path) -> None:
    build(inp, tmp_path / "rel")
    card = (tmp_path / "rel/v0/README.md").read_text(encoding="utf-8")
    assert card.startswith("---\nlicense: cc-by-4.0\n")
    assert "4 photos, 5 questions" in card
    assert "| photos | 1 | 1 | 2 | 4 |" in card
    assert "# Kozqaras" in card and "## Collection\n\nTwo sighted photographers" in card
    assert card.count("[YOUR TEXT") == 2  # кто снял real_user, имя в цитировании


def test_consent_reads_codes_only(tmp_path: Path) -> None:
    p = tmp_path / "photographers.csv"
    p.write_text(
        "﻿code,name,city,consent_cc_by,note\nF01,Имя,Almaty,yes,\nF02,Имя2,Almaty,,\n",
        encoding="utf-8",
    )
    assert release.read_consent(p) == {"F01": True, "F02": False}


@pytest.mark.parametrize("bad", ["", "../x", "a/b", ".hidden"])
def test_bad_version_name(inp: release.Inputs, tmp_path: Path, bad: str) -> None:
    with pytest.raises(release.ReleaseError):
        release.build_release(bad, inp, root=tmp_path)


def test_round_trip_restores_annotations_and_split_byte_for_byte(
    inp: release.Inputs, tmp_path: Path
) -> None:
    from kab.schemas import SplitManifest

    inp.annotations = [inp.annotations[-1], *inp.annotations[:-1]]  # порядок не по id
    inp.split = SplitManifest(
        version="s1",
        seed=0,
        created_at=NOW,
        ratios={Split.TEST: 0.6, Split.TRAIN: 0.3, Split.DEV: 0.1},
        groups={"g_000001": Split.TEST},
        images=dict(inp.images),
    )
    build(inp, tmp_path / "rel")
    out = tmp_path / "manifests"
    ann_path, split_path = release.import_release(tmp_path / "rel/v0", out)
    kept = {f"kab_{n:06d}" for n in (1, 2, 3, 4)}
    expected = "".join(a.model_dump_json() + chr(10) for a in inp.annotations if a.image_id in kept)
    assert ann_path.read_text(encoding="utf-8") == expected
    assert split_path is not None
    assert SplitManifest.model_validate_json(split_path.read_text(encoding="utf-8")) == inp.split
    with pytest.raises(release.ReleaseError, match="перезаписывать"):
        release.import_release(tmp_path / "rel/v0", out)
