"""Задача 2.3: локальная страница разметки. Тесты работают на временной папке."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from kab.annotating import (
    AnnotationRejected,
    AnnotationServer,
    delete_annotation,
    load_rows,
    make_server,
    save_annotation,
)
from kab.config import load_templates
from kab.schemas import ManifestRow, TargetLang, TaskType
from kab.storage import write_csv
from kab.validate import validate_annotations

TEMPLATES = load_templates()
SIGNS_KK = TEMPLATES.get("signs.read_kk")


def _row(n: int, **overrides: Any) -> ManifestRow:
    base = {
        "image_id": f"kab_{n:06d}",
        "source_path": f"F01/p{n}.jpg",
        "sha256": f"{n:064x}",
        "size_bytes": 1000,
        "width": 120,
        "height": 160,
        "has_gps": False,
        "transfer": "original",
        "photographer": "F01",
        "city": "Almaty",
        "group_id": f"g_{n:06d}",
        "phash": f"{n:016x}",
        "capture": "blind_like",
    }
    return ManifestRow(**{**base, **overrides})


@pytest.fixture
def env(tmp_path: Path) -> dict[str, Path]:
    raw = tmp_path / "data" / "raw"
    (raw / "F01").mkdir(parents=True)
    for n in range(1, 6):
        Image.new("RGB", (120, 160), "navy").save(raw / "F01" / f"p{n}.jpg")
    manifest = tmp_path / "data" / "manifests" / "manifest.csv"
    rows = [
        _row(1, category="signs"),
        _row(2, category="access"),
        _row(3, category="signs", excluded=True, exclude_reason="лицо крупно"),
        _row(4),  # не отсортировано
        _row(5, category="packages"),
    ]
    write_csv(manifest, rows, ManifestRow)
    return {
        "raw": raw,
        "manifest": manifest,
        "out": manifest.with_name("annotations.jsonl"),
        "second": manifest.with_name("annotations_second.jsonl"),
    }


def _save(env: dict[str, Path], annotator: str = "A01", **payload: Any):
    body = {"image_id": "kab_000001", "template_id": "signs.read_kk", "answers": ["Дәріхана"]}
    return save_annotation(env["out"], env["manifest"], TEMPLATES, body | payload, annotator)


def test_saved_row_takes_texts_from_template_and_fields_from_manifest(env) -> None:
    item = _save(env, conditions=["glare"])
    assert load_rows(env["out"]) == [item]
    assert (item.question_kk, item.question_ru, item.question_en) == (
        SIGNS_KK.kk,
        SIGNS_KK.ru,
        SIGNS_KK.en,
    )
    assert item.task_type is TaskType.READ_TEXT and item.target_lang is TargetLang.KK
    assert (item.group_id, item.photographer, item.city) == ("g_000001", "F01", "Almaty")
    assert item.capture.value == "blind_like" and item.annotator == "A01"
    report = validate_annotations(env["out"], env["manifest"])
    assert report.ok, report.errors


def test_resave_replaces_row_in_place(env) -> None:
    _save(env)
    _save(env, image_id="kab_000005", template_id="packages.dosage", answers=["500 мг"])
    _save(env, answers=["Дәріхана", "ДӘРІХАНА"])
    rows = load_rows(env["out"])
    assert [r.image_id for r in rows] == ["kab_000001", "kab_000005"]
    assert rows[0].answers == ("Дәріхана", "ДӘРІХАНА")


def test_bilingual_pair_allowed_third_question_rejected(env) -> None:
    _save(env)
    _save(env, template_id="signs.read_ru", answers=["Аптека"])
    with pytest.raises(AnnotationRejected, match="двуязычной"):
        _save(env, template_id="signs.number", answers=["12"])
    assert len(load_rows(env["out"])) == 2


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        ({"answers": ["Дәрiхана"]}, "смешаны кириллица и латиница"),  # латинская i
        ({"image_id": "kab_000003"}, "исключено"),
        ({"image_id": "kab_000099"}, "нет в манифесте"),
        ({"template_id": "нет.такого"}, "Выбери вопрос"),
        ({"template_id": "prices.price", "answers": ["100"]}, "category"),
        ({"answers": []}, "хотя бы один"),
        (
            {"image_id": "kab_000005", "template_id": "packages.name", "answers": ["Нан"]},
            "язык ответа",
        ),
        ({"image_id": "kab_000004"}, "не отсортировано"),
    ],
)
def test_bad_rows_are_rejected_and_file_untouched(env, payload: dict, expected: str) -> None:
    _save(env, image_id="kab_000005", template_id="packages.dosage", answers=["500 мг"])
    before = env["out"].read_bytes()
    with pytest.raises(AnnotationRejected) as e:
        _save(env, **payload)
    assert any(expected.lower() in msg.lower() for msg in e.value.errors), e.value.errors
    assert env["out"].read_bytes() == before


def test_unanswerable_fills_type_language_and_drops_answers(env) -> None:
    item = _save(
        env,
        image_id="kab_000005",
        template_id="packages.name",
        answerable=False,
        answers=["что-то"],
        conditions=["cropped"],
    )
    assert item.task_type is TaskType.UNANSWERABLE and item.answers == ()
    assert item.target_lang is TargetLang.NONE  # у вопроса несколько языков ответа


def test_yes_no_question(env) -> None:
    item = _save(env, image_id="kab_000002", template_id="access.ramp", answers=["no"])
    assert item.target_lang is TargetLang.NONE and item.answers == ("no",)
    with pytest.raises(AnnotationRejected, match="yes или no"):
        _save(env, image_id="kab_000002", template_id="access.steps", answers=["да"])


def test_delete(env) -> None:
    _save(env)
    assert delete_annotation(env["out"], "kab_000001", "signs.read_kk")
    assert not delete_annotation(env["out"], "kab_000001", "signs.read_kk")
    assert load_rows(env["out"]) == []


def test_second_annotation_needs_same_question_and_other_annotator(env) -> None:
    _save(env)  # основная разметка: A01

    def second(annotator: str, **payload: Any):
        body = {"image_id": "kab_000001", "template_id": "signs.read_kk", "answers": ["Дәріхана"]}
        return save_annotation(
            env["second"], env["manifest"], TEMPLATES, body | payload, annotator, main=env["out"]
        )

    with pytest.raises(AnnotationRejected, match="другой"):
        second("A01")
    with pytest.raises(AnnotationRejected, match="которые есть в основной"):
        second("A02", template_id="signs.read_ru", answers=["Аптека"])
    second("A02")
    report = validate_annotations(env["out"], env["manifest"], second=env["second"])
    assert report.ok and report.second_rows == 1, report.errors


def test_make_server_checks_annotator_code(env) -> None:
    with pytest.raises(ValueError, match="A01"):
        make_server("Аскар", manifest=env["manifest"], raw_dir=env["raw"], port=0)


# ---------------------------------------------------------------- сервер


@pytest.fixture
def server(env) -> Iterator[AnnotationServer]:
    srv = make_server("A01", manifest=env["manifest"], raw_dir=env["raw"], port=0, out=env["out"])
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    yield srv
    srv.shutdown()
    srv.server_close()


def _request(server: AnnotationServer, path: str, body: dict | None = None, token: str = ""):
    data = None if body is None else json.dumps(body).encode()
    headers = {"Content-Type": "application/json"} | ({"X-Kab-Token": token} if token else {})
    request = urllib.request.Request(server.url.rstrip("/") + path, data=data, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=10) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def test_server_page_state_and_save(server, env) -> None:
    assert server.server_address[0] == "127.0.0.1"
    status, page = _request(server, "/")
    assert status == 200 and server.token.encode() in page and b"https://" not in page

    status, body = _request(server, "/api/state")
    state = json.loads(body)
    assert [p["image_id"] for p in state["photos"]] == ["kab_000001", "kab_000002", "kab_000005"]
    assert state["rows"] == [] and state["annotator"] == "A01" and state["required"] is None

    payload = {"image_id": "kab_000001", "template_id": "signs.read_kk", "answers": ["Нан"]}
    assert _request(server, "/api/annotation", payload)[0] == 403
    status, body = _request(server, "/api/annotation", payload, token=server.token)
    assert status == 200 and json.loads(body)["answers"] == ["Нан"]

    bad = payload | {"answers": ["Nан"]}
    status, body = _request(server, "/api/annotation", bad, token=server.token)
    assert status == 400 and json.loads(body)["errors"]

    assert _request(server, "/img/kab_000001?w=100")[0] == 200
    status, body = _request(
        server,
        "/api/delete",
        {"image_id": "kab_000001", "template_id": "signs.read_kk"},
        token=server.token,
    )
    assert status == 200 and json.loads(body) == {"deleted": True}


def test_only_templates_shows_just_labeled_questions_of_those_templates(env) -> None:
    _save(env)
    body = {"image_id": "kab_000005", "template_id": "packages.name", "answers": ["Rakhat"]}
    save_annotation(env["out"], env["manifest"], TEMPLATES, body | {"target_lang": "latin"}, "A01")
    srv = make_server(
        "A01",
        manifest=env["manifest"],
        raw_dir=env["raw"],
        port=0,
        out=env["out"],
        only=["packages.name"],
    )
    try:
        state = srv.state()
        assert [p["image_id"] for p in state["photos"]] == ["kab_000005"]
        assert state["required"] == {"kab_000005": ["packages.name"]}
    finally:
        srv.server_close()
    with pytest.raises(ValueError):
        make_server(
            "A01", manifest=env["manifest"], raw_dir=env["raw"], port=0, only=["нет.такого"]
        )
