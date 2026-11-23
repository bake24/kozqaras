"""Приватность (задача 1.6) на синтетических кадрах и фейковом детекторе: без сети и весов."""

from __future__ import annotations

import io
import json
import threading
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from kab import privacy, privacy_review
from kab.schemas import BoxKind, ManifestRow, PrivacyBox, PrivacyRow
from kab.storage import read_csv, sha256_file, write_csv


def jpeg_with_metadata(w: int = 64, h: int = 32, orientation: int = 1) -> bytes:
    """Цветной JPEG с EXIF: модель телефона, GPS, поворот."""
    arr = np.random.default_rng(w * h).integers(0, 255, (h, w, 3), dtype=np.uint8)
    im = Image.fromarray(arr)
    exif = Image.Exif()
    exif[0x0110] = "iPhone 17 Pro Max"
    exif[0x0112] = orientation
    exif[0x8825] = {1: "N", 2: (43.0, 14.0, 0.0), 3: "E", 4: (76.0, 53.0, 0.0)}  # GPS Алматы
    buf = io.BytesIO()
    im.save(buf, "JPEG", exif=exif, quality=95, comment=b"secret")
    return buf.getvalue()


class FakeDetector:
    version = "fake-1"

    def __init__(self, boxes: list[PrivacyBox] | None = None) -> None:
        self.calls = 0
        self.boxes = (
            boxes
            if boxes is not None
            else [PrivacyBox(kind=BoxKind.FACE, x1=2, y1=2, x2=12, y2=12, score=0.9)]
        )

    def detect(self, rgb: np.ndarray) -> list[PrivacyBox]:
        self.calls += 1
        return list(self.boxes)


def _manifest_row(image_id: str, raw: Path, rel: str, **kw: Any) -> ManifestRow:
    with Image.open(raw / rel) as im:
        w, h = im.size
    base = {
        "image_id": image_id,
        "source_path": rel,
        "sha256": sha256_file(raw / rel),
        "size_bytes": (raw / rel).stat().st_size,
        "width": w,
        "height": h,
        "has_gps": True,
        "transfer": "original",
        "photographer": "F01",
        "city": "Almaty",
        "category": "signs",
    }
    return ManifestRow.model_validate(base | kw)


@pytest.fixture
def env(tmp_path: Path) -> dict[str, Any]:
    raw = tmp_path / "raw"
    (raw / "F01").mkdir(parents=True)
    for i in (1, 2, 3):
        (raw / "F01" / f"p{i}.jpg").write_bytes(jpeg_with_metadata())
    rows = [
        _manifest_row("kab_000001", raw, "F01/p1.jpg"),
        _manifest_row("kab_000002", raw, "F01/p2.jpg"),
        _manifest_row("kab_000003", raw, "F01/p3.jpg", excluded=True, exclude_reason="не по теме"),
    ]
    manifest = tmp_path / "manifest.csv"
    write_csv(manifest, rows, ManifestRow)
    return {
        "manifest": manifest,
        "raw_dir": raw,
        "work_dir": tmp_path / "work",
        "privacy_path": tmp_path / "privacy.jsonl",
    }


def run(env: dict[str, Any], det: FakeDetector) -> privacy.PrivacySummary:
    return privacy.run_privacy(**env, detector_factory=lambda: det, detector_version=det.version)


# ---------------------------------------------------------------- метаданные


def test_metadata_found_in_camera_jpeg() -> None:
    problems = privacy.metadata_problems_bytes(jpeg_with_metadata())
    assert any("APP1 (Exif" in p for p in problems)
    assert any("COM" in p for p in problems)


def test_saved_jpeg_has_no_metadata(tmp_path: Path) -> None:
    out = tmp_path / "x.jpg"
    rgb = privacy.load_oriented(_write(tmp_path / "in.jpg", jpeg_with_metadata()))
    sha = privacy.save_clean_jpeg(rgb, out)
    assert sha == sha256_file(out)
    assert privacy.metadata_problems(out) == []
    with Image.open(out) as im:
        assert not im.getexif() and "icc_profile" not in im.info and "xmp" not in im.info


def test_not_jpeg_is_a_problem() -> None:
    assert privacy.metadata_problems_bytes(b"\x89PNG....") == ["не JPEG"]


def _write(path: Path, data: bytes) -> Path:
    path.write_bytes(data)
    return path


def test_load_oriented_applies_exif_rotation(tmp_path: Path) -> None:
    rgb = privacy.load_oriented(
        _write(tmp_path / "r.jpg", jpeg_with_metadata(64, 32, orientation=6))
    )
    assert rgb.shape == (64, 32, 3)  # поворот на 90°: ширина и высота меняются местами


# ---------------------------------------------------------------- размытие


def test_blur_changes_only_the_padded_box() -> None:
    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 255, (100, 100, 3), dtype=np.uint8)
    original = rgb.copy()
    box = PrivacyBox(kind=BoxKind.MANUAL, x1=20, y1=20, x2=60, y2=60)
    out = privacy.blur_regions(rgb, [box])
    assert not np.array_equal(out[20:60, 20:60], rgb[20:60, 20:60])
    mask = np.ones((100, 100), bool)
    mask[20:60, 20:60] = False
    assert np.array_equal(out[mask], rgb[mask])  # у ручной рамки запаса нет
    assert np.array_equal(rgb, original)  # вход не изменён


def test_blur_off_box_is_left_alone() -> None:
    rgb = np.random.default_rng(1).integers(0, 255, (50, 50, 3), dtype=np.uint8)
    box = PrivacyBox(kind=BoxKind.FACE, x1=5, y1=5, x2=30, y2=30, score=0.7, blur=False)
    assert np.array_equal(privacy.blur_regions(rgb, [box]), rgb)


def test_render_key_ignores_score_but_not_blur() -> None:
    a = PrivacyBox(kind=BoxKind.FACE, x1=1, y1=1, x2=5, y2=5, score=0.9)
    sha = "0" * 64
    assert privacy.render_key(sha, [a]) == privacy.render_key(
        sha, [a.model_copy(update={"score": 0.5})]
    )
    assert privacy.render_key(sha, [a]) != privacy.render_key(
        sha, [a.model_copy(update={"blur": False})]
    )
    assert privacy.render_key(sha, [a.model_copy(update={"blur": False})]) == privacy.render_key(
        sha, []
    )


def test_box_validation() -> None:
    with pytest.raises(ValueError, match="Пустая рамка"):
        PrivacyBox(kind=BoxKind.MANUAL, x1=5, y1=5, x2=5, y2=9)
    with pytest.raises(ValueError, match="за кадр"):
        PrivacyRow(
            image_id="kab_000001",
            raw_sha256="0" * 64,
            width=10,
            height=10,
            detector="d",
            boxes=[PrivacyBox(kind=BoxKind.MANUAL, x1=0, y1=0, x2=11, y2=5)],
            processed_at="2026-11-23T12:00:00+05:00",
        )


# ---------------------------------------------------------------- прогон


def test_run_writes_clean_copies_and_is_idempotent(env: dict[str, Any]) -> None:
    det = FakeDetector()
    s = run(env, det)
    assert (s.active, s.detected, s.rendered, s.faces) == (2, 2, 2, 2)
    assert s.problems == []
    assert s.excluded == [("kab_000003", "не по теме")]
    work = env["work_dir"]
    assert sorted(p.name for p in work.iterdir()) == ["kab_000001.jpg", "kab_000002.jpg"]
    rows = privacy.load_rows(env["privacy_path"])
    assert rows["kab_000001"].work_sha256 == sha256_file(work / "kab_000001.jpg")

    again = run(env, det)
    assert (again.detected, again.rendered, det.calls) == (0, 0, 2)  # ничего не переделано


def test_tampered_or_missing_copy_is_rewritten(env: dict[str, Any]) -> None:
    det = FakeDetector()
    run(env, det)
    (env["work_dir"] / "kab_000001.jpg").write_bytes(jpeg_with_metadata())
    (env["work_dir"] / "kab_000002.jpg").unlink()
    s = run(env, det)
    assert (s.detected, s.rendered, s.problems) == (0, 2, [])


def test_new_detector_keeps_manual_boxes_and_resets_review(env: dict[str, Any]) -> None:
    run(env, FakeDetector())
    privacy_review.apply_review(
        "kab_000001", blur_off=[0], manual=[[30, 5, 40, 20]], reviewed=True, **_review_kw(env)
    )
    newer = FakeDetector([])
    newer.version = "fake-2"
    s = run(env, newer)
    assert s.detected == 2
    r = privacy.load_rows(env["privacy_path"])["kab_000001"]
    assert [b.kind for b in r.boxes] == [BoxKind.MANUAL] and not r.reviewed


def test_excluded_photo_copy_is_removed(env: dict[str, Any]) -> None:
    run(env, FakeDetector())
    privacy_review.exclude_photo(
        "kab_000002", "лицо крупно", manifest=env["manifest"], work_dir=env["work_dir"]
    )
    m = {r.image_id: r for r in read_csv(env["manifest"], ManifestRow)}
    assert m["kab_000002"].excluded and m["kab_000002"].exclude_reason == "приватность: лицо крупно"
    assert not (env["work_dir"] / "kab_000002.jpg").exists()
    s = run(env, FakeDetector())
    assert s.active == 1 and ("kab_000002", "приватность: лицо крупно") in s.excluded


def test_stray_file_in_work_is_removed(env: dict[str, Any]) -> None:
    run(env, FakeDetector())
    (env["work_dir"] / "kab_000003.jpg").write_bytes(b"old")
    s = run(env, FakeDetector())
    assert s.removed == ["kab_000003"] and s.problems == []


def test_check_work_reports_problems(env: dict[str, Any]) -> None:
    run(env, FakeDetector())
    (env["work_dir"] / "kab_000001.jpg").write_bytes(jpeg_with_metadata())
    problems = privacy.check_work(env["work_dir"], ["kab_000001", "kab_000002", "kab_000009"])
    assert any("kab_000009: нет файла" in p for p in problems)
    assert any("kab_000001.jpg: APP1" in p for p in problems)


def test_size_mismatch_with_manifest_stops(env: dict[str, Any]) -> None:
    rows = read_csv(env["manifest"], ManifestRow)
    rows[0] = rows[0].model_copy(update={"width": 999})
    write_csv(env["manifest"], rows, ManifestRow)
    with pytest.raises(privacy.PrivacyError, match="поворот"):
        run(env, FakeDetector())


# ---------------------------------------------------------------- страница проверки


def _review_kw(env: dict[str, Any]) -> dict[str, Any]:
    return {k: env[k] for k in ("privacy_path", "manifest", "raw_dir", "work_dir")}


def test_review_toggle_and_manual_box_rerender(env: dict[str, Any]) -> None:
    run(env, FakeDetector())
    before = sha256_file(env["work_dir"] / "kab_000001.jpg")
    row = privacy_review.apply_review(
        "kab_000001", blur_off=[0], manual=[], reviewed=False, **_review_kw(env)
    )
    assert row.boxes[0].blur is False
    after = sha256_file(env["work_dir"] / "kab_000001.jpg")
    assert after != before and row.work_sha256 == after

    row = privacy_review.apply_review(
        "kab_000001", blur_off=[0], manual=[[40, 10, 60, 30]], reviewed=True, **_review_kw(env)
    )
    assert row.reviewed and row.boxes[-1].kind is BoxKind.MANUAL
    # только отметка «проверено»: файл не перерисовывается
    sha = row.work_sha256
    row = privacy_review.apply_review(
        "kab_000001", blur_off=[0], manual=[[40, 10, 60, 30]], reviewed=False, **_review_kw(env)
    )
    assert row.work_sha256 == sha and not row.reviewed


@pytest.mark.parametrize(
    ("blur_off", "manual", "match"),
    [
        ([5], [], "номер рамки"),
        ([], [[0, 0, 999, 5]], "Неверная рамка"),
        ([], [[5, 5, 2, 9]], "Неверная"),
    ],
)
def test_review_rejects_bad_input(
    env: dict[str, Any], blur_off: list[int], manual: list[list[int]], match: str
) -> None:
    run(env, FakeDetector())
    with pytest.raises(privacy_review.ReviewError, match=match):
        privacy_review.apply_review(
            "kab_000001", blur_off=blur_off, manual=manual, reviewed=False, **_review_kw(env)
        )


def test_exclude_needs_reason(env: dict[str, Any]) -> None:
    with pytest.raises(privacy_review.ReviewError, match="причина"):
        privacy_review.exclude_photo(
            "kab_000001", "  ", manifest=env["manifest"], work_dir=env["work_dir"]
        )


def test_review_server_state_and_token(env: dict[str, Any], tmp_path: Path) -> None:
    run(env, FakeDetector())
    server = privacy_review.make_server(
        manifest=env["manifest"],
        raw_dir=env["raw_dir"],
        work_dir=env["work_dir"],
        privacy_path=env["privacy_path"],
        annotations_path=tmp_path / "нет.jsonl",
        port=0,
    )
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        state = json.loads(urllib.request.urlopen(server.url + "api/state").read())
        assert [p["image_id"] for p in state] == ["kab_000001", "kab_000002"]
        assert state[0]["boxes"][0]["kind"] == "face"
        img = urllib.request.urlopen(server.url + "work/kab_000001?w=64").read()
        assert img[:2] == b"\xff\xd8"
        req = urllib.request.Request(
            server.url + "api/row", data=b'{"image_id": "kab_000001"}', method="POST"
        )
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(req)
        assert e.value.code == 403  # без токена страницы ничего не меняется
    finally:
        server.shutdown()
        server.server_close()


# ---------------------------------------------------------------- веса моделей


def test_ensure_model_checks_sha(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    good = b"weights"
    model = privacy.ModelFile("m.onnx", "https://example.invalid/m.onnx", sha256_bytes(good))
    monkeypatch.setattr(urllib.request, "urlretrieve", lambda url, dst: Path(dst).write_bytes(good))
    assert privacy.ensure_model(model, tmp_path).read_bytes() == good

    bad = privacy.ModelFile("b.onnx", "https://example.invalid/b.onnx", "0" * 64)
    with pytest.raises(privacy.PrivacyError, match="sha256"):
        privacy.ensure_model(bad, tmp_path)
    assert not (tmp_path / "b.onnx").exists()
    assert not list(tmp_path.glob("*.part"))


def sha256_bytes(data: bytes) -> str:
    import hashlib

    return hashlib.sha256(data).hexdigest()
