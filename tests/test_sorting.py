"""Задача 1.3: страница сортировки. Тесты работают на временной папке."""

from __future__ import annotations

import hashlib
import io
import json
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pillow_heif
import pytest
from PIL import Image

from kab.audit import DROPPED_REASON, MISSING_REASON
from kab.schemas import ManifestRow
from kab.sorting import SortingError, SortingServer, make_server, preview_jpeg, update_row
from kab.storage import read_csv, write_csv

pillow_heif.register_heif_opener()


@pytest.fixture
def env(tmp_path: Path) -> dict[str, Path]:
    raw = tmp_path / "data" / "raw"
    (raw / "F01").mkdir(parents=True)
    Image.new("RGB", (1200, 1600), "navy").save(raw / "F01" / "a.jpg")
    Image.new("RGB", (800, 600), "olive").save(raw / "F01" / "b.heic")
    manifest = tmp_path / "data" / "manifests" / "manifest.csv"
    rows = [
        _row(1, "F01/a.jpg"),
        _row(2, "F01/b.heic"),
        _row(3, "F01/gone.jpg", excluded=True, exclude_reason=MISSING_REASON),
        _row(4, "F01/a.jpg", excluded=True, exclude_reason=DROPPED_REASON),  # снято с учёта
    ]
    write_csv(manifest, rows, ManifestRow)
    return {"raw": raw, "manifest": manifest}


def _row(n: int, source_path: str, **overrides: Any) -> ManifestRow:
    base = {
        "image_id": f"kab_{n:06d}",
        "source_path": source_path,
        "sha256": f"{n:064x}",
        "size_bytes": 1000,
        "width": 1200,
        "height": 1600,
        "has_gps": False,
        "transfer": "whatsapp",
        "photographer": "F01",
        "city": "Almaty",
        "group_id": f"g_{n:06d}",
        "phash": f"{n:016x}",
    }
    return ManifestRow(**{**base, **overrides})


def _saved(env: dict[str, Path], image_id: str) -> ManifestRow:
    return next(r for r in read_csv(env["manifest"], ManifestRow) if r.image_id == image_id)


# ---------------------------------------------------------------- запись в манифест


def test_update_row_changes_only_manual_columns(env) -> None:
    before = _saved(env, "kab_000001")
    update_row(env["manifest"], "kab_000001", {"category": "signs", "capture": "blind_like"})
    update_row(env["manifest"], "kab_000002", {"same_object_as": "kab_000001"})
    a, b = _saved(env, "kab_000001"), _saved(env, "kab_000002")
    assert (a.category, a.capture, b.same_object_as) == ("signs", "blind_like", "kab_000001")
    untouched = {"category", "capture"}
    assert a.model_dump(exclude=untouched) == before.model_dump(exclude=untouched)
    assert b.group_id == "g_000002"  # группы пересчитывает аудит, не страница


def test_empty_value_clears_and_restore_drops_reason(env) -> None:
    update_row(env["manifest"], "kab_000001", {"category": "money"})
    update_row(env["manifest"], "kab_000001", {"category": ""})
    assert _saved(env, "kab_000001").category is None

    update_row(env["manifest"], "kab_000001", {"excluded": True, "exclude_reason": "лицо крупно"})
    assert _saved(env, "kab_000001").exclude_reason == "лицо крупно"
    update_row(env["manifest"], "kab_000001", {"excluded": False})
    restored = _saved(env, "kab_000001")
    assert not restored.excluded and restored.exclude_reason is None


@pytest.mark.parametrize(
    ("image_id", "changes", "expected"),
    [
        ("kab_000001", {"sha256": "b" * 64}, "руками не меняются: sha256"),
        ("kab_000001", {"group_id": "g_000002"}, "руками не меняются: group_id"),
        ("kab_000099", {"category": "signs"}, "kab_000099 нет в манифесте"),
        ("kab_000001", {"same_object_as": "kab_000099"}, "kab_000099 нет в манифесте"),
        ("kab_000001", {"same_object_as": "kab_000001"}, "само фото"),
        ("kab_000001", {"category": "food"}, "Input should be"),
        ("kab_000001", {"excluded": True}, "exclude_reason"),
    ],
)
def test_update_row_rejects_bad_changes(env, image_id: str, changes: dict, expected: str) -> None:
    before = env["manifest"].read_bytes()
    with pytest.raises(SortingError, match=expected):
        update_row(env["manifest"], image_id, changes)
    assert env["manifest"].read_bytes() == before


# ---------------------------------------------------------------- показ фото


def test_preview_is_small_jpeg_and_raw_is_untouched(env) -> None:
    files = sorted(p for p in env["raw"].rglob("*") if p.is_file())
    before = [hashlib.sha256(p.read_bytes()).hexdigest() for p in files]
    for path, size in ((env["raw"] / "F01" / "a.jpg", 240), (env["raw"] / "F01" / "b.heic", 400)):
        with Image.open(io.BytesIO(preview_jpeg(path, size))) as im:
            assert im.format == "JPEG"  # HEIC браузер не покажет, отдаём JPEG
            assert max(im.size) == size
    assert [hashlib.sha256(p.read_bytes()).hexdigest() for p in files] == before
    assert sorted(p for p in env["raw"].rglob("*") if p.is_file()) == files  # копий на диске нет


# ---------------------------------------------------------------- сервер


@pytest.fixture
def server(env) -> Iterator[SortingServer]:
    srv = make_server(env["manifest"], env["raw"], port=0)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    yield srv
    srv.shutdown()
    srv.server_close()


def _get(server: SortingServer, path: str) -> tuple[int, str, bytes]:
    try:
        with urllib.request.urlopen(server.url.rstrip("/") + path, timeout=10) as r:
            return r.status, r.headers["Content-Type"], r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers["Content-Type"], e.read()


def _post(server: SortingServer, body: dict, token: str | None) -> tuple[int, dict]:
    headers = {"Content-Type": "application/json"} | ({"X-Kab-Token": token} if token else {})
    request = urllib.request.Request(
        server.url + "api/row", data=json.dumps(body).encode(), headers=headers, method="POST"
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_server_listens_only_on_this_computer(server) -> None:
    assert server.server_address[0] == "127.0.0.1"


def test_page_and_rows(server) -> None:
    status, content_type, body = _get(server, "/")
    page = body.decode("utf-8")
    assert status == 200 and content_type.startswith("text/html")
    assert server.token in page and "__TOKEN__" not in page
    assert "http://" not in page and "https://" not in page  # ничего не грузит из интернета

    status, _, body = _get(server, "/api/rows")
    rows = json.loads(body)
    # пропавшее и снятое с учёта не показано
    assert [r["image_id"] for r in rows] == ["kab_000001", "kab_000002"]
    assert "sha256" not in rows[0] and rows[0]["category"] is None


def test_images_are_served_by_id_only(server) -> None:
    status, content_type, body = _get(server, "/img/kab_000002?w=200")
    assert status == 200 and content_type == "image/jpeg"
    with Image.open(io.BytesIO(body)) as im:
        assert max(im.size) == 200
    assert _get(server, "/img/kab_000003")[0] == 404  # файла нет
    assert _get(server, "/img/..%2F..%2Fmanifests%2Fmanifest.csv")[0] == 404


def test_post_needs_token_and_saves(server, env) -> None:
    change = {"image_id": "kab_000001", "changes": {"category": "prices", "capture": "clean"}}
    assert _post(server, change, token=None)[0] == 403
    assert _post(server, change, token="wrong-token")[0] == 403
    assert _saved(env, "kab_000001").category is None

    status, row = _post(server, change, token=server.token)
    assert status == 200 and row["category"] == "prices"
    assert _saved(env, "kab_000001").capture == "clean"

    status, error = _post(
        server, {"image_id": "kab_000001", "changes": {"category": "food"}}, token=server.token
    )
    assert status == 400 and "Input should be" in error["error"]
    assert _post(server, {"image_id": "kab_000001"}, token=server.token)[0] == 400
