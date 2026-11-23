"""Оценка прогона целиком (задача 3.5): score_results, ScoreRecord, таблица, kab score."""

from __future__ import annotations

import csv
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from kab import paths, scoring
from kab.cli import app
from kab.schemas import Annotation, RunRecord, ScoreRecord
from kab.storage import append_jsonl, sha256_file

SHA = "0" * 64
T0 = datetime(2026, 11, 23, 12, tzinfo=UTC)


def ann(**overrides: Any) -> Annotation:
    base: dict[str, Any] = {
        "image_id": "kab_000001",
        "group_id": "g_000001",
        "category": "signs",
        "task_type": "read_text",
        "template_id": "signs.read_kk",
        "question_kk": "Қазақ тіліндегі ең ірі жазуды оқы.",
        "question_ru": "Прочитай самую крупную надпись на казахском языке.",
        "question_en": "Read the largest text written in Kazakh.",
        "target_lang": "kk",
        "answers": ["Дәріхана", "Дәріхана 24"],
        "answerable": True,
        "conditions": [],
        "capture": "blind_like",
        "city": "Almaty",
        "photographer": "F01",
        "annotator": "A01",
    }
    return Annotation.model_validate(base | overrides)


def rec(
    image_id: str = "kab_000001",
    template_id: str = "signs.read_kk",
    lang: str = "kk",
    response: str | None = "Дәріхана",
    minutes: int = 0,
) -> RunRecord:
    return RunRecord(
        image_id=image_id,
        template_id=template_id,
        question_lang=lang,
        model_key="m",
        model_id="org/m",
        prompt_version="p1",
        prompt_status="draft",
        params={"temperature": 0.0, "max_tokens": 128},
        raw_response=response,
        error=None if response is not None else "AdapterError: 502",
        created_at=T0 + timedelta(minutes=minutes),
    )


def test_match_index_primary_variant_none() -> None:
    answers = ["Дәріхана", "Дәріхана 24"]
    assert scoring.match_index("«ДӘРІХАНА»", answers) == 0
    assert scoring.match_index("дәріхана 24.", answers) == 1
    assert scoring.match_index("Дарихана", answers) is None
    assert scoring.match_index("", answers) is None
    assert scoring.match_index("x", ["x", "X"]) == 0  # одинаковые после нормализации: основной


def test_score_results_uses_latest_and_reports_gaps() -> None:
    a1 = ann()
    a2 = ann(image_id="kab_000002", group_id="g_000002")
    results = [
        rec(response=None),  # ошибка, потом удачная попытка
        rec(response="Дәріхана 24", minutes=1),
        rec(lang="ru", response="Дарихана"),
        rec(image_id="kab_000002", response=None),  # только ошибка
        rec(image_id="kab_000009"),  # строки разметки уже нет
    ]
    run = scoring.score_results(results, [a1, a2], SHA)
    assert [(r.image_id, r.question_lang.value) for r in run.records] == [
        ("kab_000001", "kk"),
        ("kab_000001", "ru"),
    ]
    kk, ru = run.records
    assert kk.correct and kk.matched_answer == 1  # вариант, а не основной
    assert not ru.correct and ru.matched_answer is None
    assert kk.kazakh_total == 2 and kk.kazakh_ok == 2  # ә, і
    assert run.no_answer == [("kab_000002", "signs.read_kk", "kk")]
    assert run.not_in_annotations == [("kab_000009", "signs.read_kk", "kk")]


def test_score_results_yes_no_and_unanswerable() -> None:
    yn = ann(
        image_id="kab_000003",
        group_id="g_000003",
        category="access",
        task_type="yes_no",
        template_id="access.ramp",
        target_lang="none",
        answers=["no"],
    )
    un = ann(
        image_id="kab_000004",
        group_id="g_000004",
        task_type="unanswerable",
        answers=[],
        answerable=False,
    )
    results = [
        rec("kab_000003", "access.ramp", response="Нет, пандуса не видно."),
        rec("kab_000004", response="Аптека"),
    ]
    a, b = scoring.score_results(results, [yn, un], SHA).records
    assert a.correct and a.matched_answer == 0 and a.anls is None
    assert b.correct is None and b.hallucinated and b.matched_answer is None


def test_score_record_validation() -> None:
    good = scoring.score_results([rec()], [ann()], SHA).records[0]
    data = good.model_dump()
    with pytest.raises(ValidationError, match="верного"):
        ScoreRecord.model_validate(data | {"correct": False})
    with pytest.raises(ValidationError, match="вне списка"):
        ScoreRecord.model_validate(data | {"matched_answer": 5})
    with pytest.raises(ValidationError, match="вместе"):
        ScoreRecord.model_validate(data | {"kazakh_ok": None})
    with pytest.raises(ValidationError, match="больше"):
        ScoreRecord.model_validate(data | {"kazakh_ok": 9})


def test_summarize_counts_by_group() -> None:
    un = ann(
        image_id="kab_000004",
        group_id="g_000004",
        task_type="unanswerable",
        answers=[],
        answerable=False,
    )
    results = [
        rec(response="Дәріхана"),
        rec(lang="ru", response="определить невозможно"),
        rec("kab_000004", response="определить невозможно"),
    ]
    records = scoring.score_results(results, [ann(), un], SHA).records
    cell = scoring.summarize(records)["все"]
    assert (cell.n, cell.answerable, cell.correct, cell.over_refused) == (3, 2, 1, 1)
    assert (cell.unanswerable, cell.hallucinated) == (1, 0)
    by_lang = scoring.summarize(records, "question_lang")
    assert by_lang["kk"].correct == 1 and by_lang["ru"].correct == 0
    table = scoring.format_table("question_lang", by_lang)
    assert "100% (1/1)" in table and "0% (0/1)" in table
    assert "50% (1/2)" in scoring.format_table("", scoring.summarize(records))


def write_inputs(tmp_path: Path) -> tuple[Path, Path]:
    annotations = tmp_path / "annotations.jsonl"
    append_jsonl(annotations, [ann()])
    results = tmp_path / "results"
    append_jsonl(paths.results_file("m", "p1", results), [rec(), rec(lang="ru", response="Аптека")])
    return annotations, results


def test_score_model_writes_jsonl_and_csv_idempotently(tmp_path: Path) -> None:
    annotations, results = write_inputs(tmp_path)
    _, out = scoring.score_model("m", "p1", annotations_path=annotations, results_dir=results)
    first = out.read_bytes()
    scoring.score_model("m", "p1", annotations_path=annotations, results_dir=results)
    assert out.read_bytes() == first  # пересборка, а не дозапись
    rows = [json.loads(line) for line in first.decode("utf-8").splitlines()]
    assert len(rows) == 2 and rows[0]["annotations_sha256"] == sha256_file(annotations)
    assert rows[0]["scoring_version"] == scoring.SCORING_VERSION
    with out.with_suffix(".csv").open(encoding="utf-8-sig", newline="") as f:
        table = list(csv.DictReader(f))
    assert table[0]["answers"] == "Дәріхана | Дәріхана 24"
    assert table[1]["prediction"] == "Аптека" and table[1]["correct"] == "false"


def test_score_model_without_results(tmp_path: Path) -> None:
    annotations, results = write_inputs(tmp_path)
    with pytest.raises(FileNotFoundError, match="kab run"):
        scoring.score_model("nope", "p1", annotations_path=annotations, results_dir=results)


def test_cli_score_prints_table_and_variants(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    annotations, results = write_inputs(tmp_path)
    append_jsonl(paths.results_file("m", "p1", results), [rec(response="Дәріхана 24", minutes=5)])
    monkeypatch.setattr(paths, "RESULTS", results)
    r = CliRunner().invoke(app, ["score", "m", "--annotations", str(annotations)])
    assert r.exit_code == 0, r.output
    assert "оценено 2" in r.output and "точность" in r.output
    assert "засчитан вариант" in r.output and "'Дәріхана 24'" in r.output


def test_cli_score_rejects_unknown_cut(tmp_path: Path) -> None:
    annotations, _ = write_inputs(tmp_path)
    r = CliRunner().invoke(app, ["score", "m", "--annotations", str(annotations), "--by", "city"])
    assert r.exit_code == 1
