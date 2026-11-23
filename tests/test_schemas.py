from __future__ import annotations

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from kab.schemas import (
    Annotation,
    ManifestRow,
    QuestionLang,
    RunRecord,
    SplitManifest,
    TaskType,
    make_image_id,
)


def test_make_image_id() -> None:
    assert make_image_id(123) == "kab_000123"
    with pytest.raises(ValueError):
        make_image_id(1_000_000)


def test_valid_annotation(annotation_kwargs) -> None:
    a = Annotation(**annotation_kwargs)
    assert a.answers == ("Дәріхана",)
    assert a.question(QuestionLang.RU) == "Прочитай текст на казахском."


def test_unanswerable_must_have_no_answers(annotation_kwargs) -> None:
    annotation_kwargs.update(task_type="unanswerable", answerable=False)
    with pytest.raises(ValidationError, match="не может быть ответов"):
        Annotation(**annotation_kwargs)
    annotation_kwargs["answers"] = []
    assert Annotation(**annotation_kwargs).task_type is TaskType.UNANSWERABLE


def test_answerable_flag_matches_task_type(annotation_kwargs) -> None:
    annotation_kwargs["answerable"] = False
    with pytest.raises(ValidationError, match="answerable"):
        Annotation(**annotation_kwargs)


def test_answerable_requires_answers(annotation_kwargs) -> None:
    annotation_kwargs["answers"] = []
    with pytest.raises(ValidationError, match="хотя бы один"):
        Annotation(**annotation_kwargs)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("image_id", "photo_1"),
        ("category", "food"),
        ("target_lang", "kz"),
        ("conditions", ["blurry"]),
        ("answers", ["500", "500"]),
    ],
)
def test_rejects_bad_values(annotation_kwargs, field, value) -> None:
    annotation_kwargs[field] = value
    with pytest.raises(ValidationError):
        Annotation(**annotation_kwargs)


def test_rejects_unknown_field(annotation_kwargs) -> None:
    annotation_kwargs["comment"] = "лишнее поле"
    with pytest.raises(ValidationError):
        Annotation(**annotation_kwargs)


def test_manifest_excluded_needs_reason() -> None:
    base = {
        "image_id": "kab_000001",
        "source_path": "F1/IMG_0001.HEIC",
        "sha256": "a" * 64,
        "size_bytes": 10,
        "width": 4032,
        "height": 3024,
        "has_gps": True,
        "transfer": "original",
    }
    assert ManifestRow(**base).photographer is None  # фотограф может быть ещё не указан
    with pytest.raises(ValidationError):
        ManifestRow(**{**base, "transfer": "telegram"})
    with pytest.raises(ValidationError, match="exclude_reason"):
        ManifestRow(**base, excluded=True)


def test_manifest_sorting_columns() -> None:
    base = {
        "image_id": "kab_000002",
        "source_path": "F01/x.jpg",
        "sha256": "a" * 64,
        "size_bytes": 10,
        "width": 1200,
        "height": 1600,
        "has_gps": False,
        "transfer": "whatsapp",
    }
    row = ManifestRow(**base, category="signs", capture="clean", same_object_as="kab_000001")
    assert (row.category, row.capture) == ("signs", "clean")
    for bad in (
        {"category": "food"},
        {"capture": "blind"},
        {"same_object_as": "kab_000002"},  # само на себя
        {"same_object_as": "12"},
        {"phash": "1.23457E+15"},  # так Excel портит хеш из одних цифр
    ):
        with pytest.raises(ValidationError):
            ManifestRow(**base, **bad)


def test_split_ratios_must_sum_to_one() -> None:
    now = datetime.now(UTC)
    ok = {"test": 0.6, "train": 0.3, "dev": 0.1}
    SplitManifest(version="v1", seed=0, created_at=now, ratios=ok, groups={"g1": "test"})
    with pytest.raises(ValidationError):
        SplitManifest(version="v1", seed=0, created_at=now, ratios={"test": 0.6}, groups={})


def test_run_record_key() -> None:
    r = RunRecord(
        image_id="kab_000001",
        template_id="signs.read_kk",
        question_lang="kk",
        model_key="qwen3-vl-4b",
        model_id="Qwen/Qwen3-VL-4B-Instruct",
        prompt_version="p1",
        prompt_status="draft",
        params={"temperature": 0.0, "max_tokens": 128},
        raw_response="Дәріхана",
        created_at=datetime.now(UTC),
    )
    assert r.key == ("kab_000001", "signs.read_kk", "kk")  # два вопроса на фото не сливаются
