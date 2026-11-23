from __future__ import annotations

import json

import pytest

from kab import paths, storage
from kab.paths import RawDataWriteError, ensure_writable, is_inside
from kab.schemas import Annotation


def test_ensure_writable_blocks_raw(tmp_path) -> None:
    raw = tmp_path / "data" / "raw"
    with pytest.raises(RawDataWriteError):
        ensure_writable(raw / "sub" / "x.jpg", raw=raw)
    with pytest.raises(RawDataWriteError):
        ensure_writable(raw, raw=raw)
    assert ensure_writable(tmp_path / "data" / "work" / "x.jpg", raw=raw)


def test_is_inside_does_not_match_prefix_siblings(tmp_path) -> None:
    # data/raw_backup не лежит внутри data/raw
    assert not is_inside(tmp_path / "raw_backup" / "x", tmp_path / "raw")


def test_real_raw_dir_is_protected() -> None:
    with pytest.raises(RawDataWriteError):
        storage.write_text_atomic(paths.RAW / "never.txt", "x")
    assert not (paths.RAW / "never.txt").exists()


def test_jsonl_roundtrip_keeps_kazakh_readable(tmp_path, annotation_kwargs) -> None:
    f = tmp_path / "a.jsonl"
    rec = Annotation(**annotation_kwargs)
    assert storage.append_jsonl(f, [rec, rec]) == 2
    text = f.read_text(encoding="utf-8")
    assert "Дәріхана" in text  # без \\u-экранирования: файл читается глазами
    assert storage.read_jsonl(f, Annotation) == [rec, rec]


def test_read_jsonl_reports_line_number(tmp_path, annotation_kwargs) -> None:
    f = tmp_path / "a.jsonl"
    bad = {**annotation_kwargs, "category": "food"}
    f.write_text(
        json.dumps(annotation_kwargs, ensure_ascii=False) + "\n\n" + json.dumps(bad) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(storage.JsonlFormatError) as exc:
        storage.read_jsonl(f, Annotation)
    assert exc.value.line_no == 3


def test_atomic_write_replaces_and_leaves_no_tmp(tmp_path) -> None:
    f = tmp_path / "out" / "splits.json"
    storage.write_json_atomic(f, {"a": 1})
    storage.write_json_atomic(f, {"a": "қ"})
    assert json.loads(f.read_text(encoding="utf-8")) == {"a": "қ"}
    assert [p.name for p in f.parent.iterdir()] == ["splits.json"]


def test_sha256_file(tmp_path) -> None:
    f = tmp_path / "x.bin"
    f.write_bytes(b"abc")
    assert storage.sha256_file(f) == (
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )
