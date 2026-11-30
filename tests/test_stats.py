"""Интервалы и парный бутстреп (задача 3.6): stats.py и kab stats."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from kab import paths, scoring, stats
from kab.cli import app
from kab.schemas import Annotation, RunRecord, ScoreRecord
from kab.storage import write_text_atomic


def test_point_is_plain_share_and_inside_interval() -> None:
    values = [1, 1, 1, 0, 1, 0, 1, 1, 0, 1]
    mean, lo, hi = stats.bootstrap_ci(values)
    assert mean == pytest.approx(0.7)  # совпадает с ручным подсчётом 7/10
    assert 0 <= lo <= mean <= hi <= 1


def test_same_seed_same_interval_other_seed_differs() -> None:
    values = [(i * 37 % 100) / 100 for i in range(40)]  # непрерывные значения, как ANLS
    assert stats.bootstrap_ci(values, seed=3) == stats.bootstrap_ci(values, seed=3)
    assert stats.bootstrap_ci(values, seed=3) != stats.bootstrap_ci(values, seed=4)


def test_resampling_by_group_widens_interval_for_clustered_rows() -> None:
    # 10 групп, в каждой 5 одинаковых строк: независимых наблюдений 10, а не 50
    values = [v for v in [1, 0, 1, 1, 0, 1, 0, 1, 1, 0] for _ in range(5)]
    groups = [f"g{i}" for i in range(10) for _ in range(5)]
    _, lo_rows, hi_rows = stats.bootstrap_ci(values)
    _, lo_grp, hi_grp = stats.bootstrap_ci(values, groups)
    assert (hi_grp - lo_grp) > 1.5 * (hi_rows - lo_rows)


def test_ratio_uses_sums_and_empty_is_none() -> None:
    e = stats.bootstrap_ratio([3, 1], [4, 1], ["a", "b"])  # буквы: 4 из 5
    assert e.value == pytest.approx(0.8) and e.n == 5
    assert stats.bootstrap_ratio([0, 0], [0, 0], ["a", "b"]).value is None
    assert stats.bootstrap_ratio([0, 0], [0, 0], ["a", "b"]).text() == "—"
    with pytest.raises(ValueError, match="разной длины"):
        stats.bootstrap_ratio([1], [1, 1], ["a"])


def test_gap_point_and_interval() -> None:
    # строки kk: 3 из 4 верны; строки ru: 1 из 4
    num_kk = [1, 1, 1, 0, 0, 0, 0, 0]
    den_kk = [1, 1, 1, 1, 0, 0, 0, 0]
    num_ru = [0, 0, 0, 0, 1, 0, 0, 0]
    den_ru = [0, 0, 0, 0, 1, 1, 1, 1]
    e = stats.bootstrap_gap(num_kk, den_kk, num_ru, den_ru, [f"g{i}" for i in range(8)])
    assert e.value == pytest.approx(0.5)
    assert e.lo is not None and e.hi is not None and e.lo <= 0.5 <= e.hi


def test_paired_identical_and_clearly_better() -> None:
    same = stats.paired_bootstrap([1, 0, 1, 0], [1, 0, 1, 0])
    assert same.diff == 0 and same.p == 1.0
    better = stats.paired_bootstrap([1] * 40, [1, 0] * 20)
    assert better.diff == pytest.approx(0.5) and better.lo > 0 and better.p < 0.05
    with pytest.raises(ValueError, match="одной"):
        stats.paired_bootstrap([1, 0], [1])


# ---------------------------------------------------------------- из ScoreRecord


def ann(image_id: str, **over: Any) -> Annotation:
    base: dict[str, Any] = {
        "image_id": image_id,
        "group_id": "g_" + image_id[-6:],
        "category": "signs",
        "task_type": "read_text",
        "template_id": "signs.read_kk",
        "question_kk": "Қазақ тіліндегі ең ірі жазуды оқы.",
        "question_ru": "Прочитай самую крупную надпись на казахском языке.",
        "question_en": "Read the largest text written in Kazakh.",
        "target_lang": "kk",
        "answers": ["Дәріхана"],
        "answerable": True,
        "conditions": [],
        "capture": "blind_like",
        "city": "Almaty",
        "photographer": "F01",
        "annotator": "A01",
    }
    return Annotation.model_validate(base | over)


def rec(image_id: str, response: str, model: str = "m", lang: str = "kk") -> RunRecord:
    return RunRecord(
        image_id=image_id,
        template_id="signs.read_kk",
        question_lang=lang,
        model_key=model,
        model_id=f"org/{model}",
        prompt_version="p1",
        prompt_status="draft",
        params={"temperature": 0.0, "max_tokens": 128},
        raw_response=response,
        created_at=datetime(2026, 11, 23, tzinfo=UTC),
    )


ANNS = [
    ann("kab_000001"),
    ann("kab_000002"),
    ann("kab_000003", target_lang="ru", answers=["Аптека"]),
    ann("kab_000004", target_lang="ru", answers=["Аптека"]),
    ann("kab_000005", task_type="unanswerable", answers=[], answerable=False, target_lang="none"),
]
ANSWERS = {
    "a": ["Дәріхана", "Дәріхана", "Аптека", "Аптека", "определить невозможно"],
    "b": ["Дарихана", "Дәріхана", "Аптека", "определить невозможно", "Аптека"],
}


def records(model: str) -> list[ScoreRecord]:
    results = [rec(a.image_id, x, model) for a, x in zip(ANNS, ANSWERS[model], strict=True)]
    return scoring.score_results(results, ANNS, "0" * 64).records


def test_model_row_matches_plain_counts() -> None:
    row = stats.model_row("b", records("b"), n_boot=200)
    cell = scoring.summarize(records("b"))["все"]
    assert row.total.value == pytest.approx(cell.correct / cell.answerable)  # 2 из 4
    assert row.kk.value == pytest.approx(0.5) and row.ru.value == pytest.approx(0.5)
    assert row.gap_kk_ru.value == pytest.approx(0.0)
    assert row.hallucination.value == pytest.approx(1.0)  # единственное фото без ответа
    assert row.over_refusal.value == pytest.approx(0.25)
    assert row.kazakh_letters.value == pytest.approx(2 / 4)  # «Дарихана»: потеряны ә и і


def test_compare_uses_common_rows_only() -> None:
    p = stats.compare(records("a"), records("b")[:3], n_boot=200)
    assert p.n == 3 and p.diff == pytest.approx(1 / 3)


def write_scores(results: Path, model: str, recs: list[ScoreRecord]) -> None:
    out = paths.scores_file(model, "p1", results)
    write_text_atomic(out, "".join(r.model_dump_json() + "\n" for r in recs))


def test_cli_stats_writes_table_with_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_scores(tmp_path, "a", records("a"))
    write_scores(tmp_path, "b", records("b"))
    monkeypatch.setattr(paths, "RESULTS", tmp_path)
    r = CliRunner().invoke(app, ["stats", "a", "b", "--n-boot", "200", "--seed", "7"])
    assert r.exit_code == 0, r.output
    assert "a − b:" in r.output and "100%" in r.output
    out = json.loads((tmp_path / "stats" / "p1_all__a+b.json").read_text(encoding="utf-8"))
    assert (out["seed"], out["n_boot"], out["resample_unit"]) == (7, 200, "group_id")
    assert out["model_ids"] == {"a": ["org/a"], "b": ["org/b"]}
    assert out["rows"][1]["total"]["value"] == pytest.approx(0.5)


def test_cli_stats_other_model_set_keeps_earlier_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 23 ноября таблица Q8 против F16 затёрла таблицу пилота на трёх моделях (mistakes 30)
    write_scores(tmp_path, "a", records("a"))
    write_scores(tmp_path, "b", records("b"))
    monkeypatch.setattr(paths, "RESULTS", tmp_path)
    assert CliRunner().invoke(app, ["stats", "a", "b", "--n-boot", "50"]).exit_code == 0
    assert CliRunner().invoke(app, ["stats", "b", "--n-boot", "50"]).exit_code == 0
    names = sorted(p.name for p in (tmp_path / "stats").iterdir())
    assert names == ["p1_all__a+b.json", "p1_all__b.json"]


def test_stats_file_needs_models() -> None:
    with pytest.raises(ValueError):
        paths.stats_file("p1", "all", [])


def test_cli_stats_refuses_mixed_annotation_versions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_scores(tmp_path, "a", records("a"))
    other = [r.model_copy(update={"annotations_sha256": "1" * 64}) for r in records("b")]
    write_scores(tmp_path, "b", other)
    monkeypatch.setattr(paths, "RESULTS", tmp_path)
    r = CliRunner().invoke(app, ["stats", "a", "b", "--n-boot", "50"])
    assert r.exit_code == 1 and "разной разметке" in r.output


def write_split(path: Path, images: dict[str, str]) -> None:
    from kab.schemas import SplitManifest

    m = SplitManifest(
        version="s1",
        seed=0,
        created_at=datetime(2026, 11, 24, tzinfo=UTC),
        ratios={"test": 0.6, "train": 0.3, "dev": 0.1},
        groups={f"g_{i[-6:]}": s for i, s in images.items()},
        images=images,
    )
    path.write_text(m.model_dump_json(), encoding="utf-8")


def test_cli_stats_test_split_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    write_scores(tmp_path, "a", records("a"))
    write_scores(tmp_path, "b", records("b"))
    splits = tmp_path / "splits.json"
    # kab_000005 размечено после заморозки: в таблицу не входит, но о нём сказано
    write_split(
        splits,
        {"kab_000001": "test", "kab_000002": "test", "kab_000003": "test", "kab_000004": "train"},
    )
    monkeypatch.setattr(paths, "RESULTS", tmp_path)
    monkeypatch.setattr(paths, "SPLITS_JSON", splits)
    r = CliRunner().invoke(app, ["stats", "a", "b", "--split", "test", "--n-boot", "50"])
    assert r.exit_code == 0, r.output
    assert "часть test (разбиение s1)" in r.output and "Не в разбиении 1 фото" in r.output
    out = json.loads((tmp_path / "stats" / "p1_all_test__a+b.json").read_text(encoding="utf-8"))
    assert (out["split"], out["split_version"], out["unsplit_images"]) == (
        "test",
        "s1",
        ["kab_000005"],
    )
    assert out["splits_sha256"] is not None
    assert out["rows"][0]["total"]["n"] == 3  # только три фото из test
    assert out["rows"][1]["total"]["value"] == pytest.approx(2 / 3)


def test_cli_stats_split_needs_frozen_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_scores(tmp_path, "a", records("a"))
    monkeypatch.setattr(paths, "RESULTS", tmp_path)
    monkeypatch.setattr(paths, "SPLITS_JSON", tmp_path / "нет.json")
    r = CliRunner().invoke(app, ["stats", "a", "--split", "test", "--n-boot", "50"])
    assert r.exit_code == 1 and "kab split" in r.output


def test_cli_stats_empty_part_is_an_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    write_scores(tmp_path, "a", records("a"))
    splits = tmp_path / "splits.json"
    write_split(splits, {"kab_000001": "test"})
    monkeypatch.setattr(paths, "RESULTS", tmp_path)
    monkeypatch.setattr(paths, "SPLITS_JSON", splits)
    r = CliRunner().invoke(app, ["stats", "a", "--split", "dev", "--n-boot", "50"])
    assert r.exit_code == 1 and "Нет строк" in r.output


def test_stats_file_name_includes_part_unless_all() -> None:
    assert paths.stats_file("p2", "all", ["a"]).name == "p2_all__a.json"
    assert paths.stats_file("p2", "kk", ["a", "b"], split="test").name == "p2_kk_test__a+b.json"


# ---------------------------------------------------------------- язык вопроса (таблица 5)

KK_ANSWERS = ["Дәріхана", "Дәріхана", "Аптека", "Аптека", "определить невозможно"]
RU_ANSWERS = ["Дәріхана", "не знаю", "не знаю", "Аптека", "Аптека"]


def records_both_langs(model: str = "m") -> list[ScoreRecord]:
    results = [rec(a.image_id, x, model, "kk") for a, x in zip(ANNS, KK_ANSWERS, strict=True)]
    results += [rec(a.image_id, x, model, "ru") for a, x in zip(ANNS, RU_ANSWERS, strict=True)]
    return scoring.score_results(results, ANNS, "0" * 64).records


def test_question_lang_gap_pairs_the_same_answerable_questions() -> None:
    g = stats.question_lang_gap("m", records_both_langs(), n_boot=200)
    assert g.diff is not None
    assert g.diff.n == 4  # фото без ответа в пару не идёт: точность на нём не определена
    assert g.kk.value == pytest.approx(1.0) and g.ru.value == pytest.approx(0.5)
    assert g.diff.diff == pytest.approx(0.5)
    assert g.diff.lo <= 0.5 <= g.diff.hi


def test_question_lang_gap_drops_question_asked_in_one_language() -> None:
    recs = [
        r
        for r in records_both_langs()
        if not (r.image_id == "kab_000002" and r.question_lang.value == "ru")
    ]
    g = stats.question_lang_gap("m", recs, n_boot=200)
    assert g.diff is not None and g.diff.n == 3
    assert g.ru.value == pytest.approx(2 / 3) and g.diff.diff == pytest.approx(1 / 3)


def test_question_lang_gap_without_pairs_is_empty() -> None:
    g = stats.question_lang_gap("a", records("a"), n_boot=50)  # только kk
    assert g.diff is None and g.kk.value is None and g.ru.text() == "—"


def test_cli_stats_writes_question_lang_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_scores(tmp_path, "m", records_both_langs())
    monkeypatch.setattr(paths, "RESULTS", tmp_path)
    r = CliRunner().invoke(app, ["stats", "m", "--n-boot", "200"])
    assert r.exit_code == 0, r.output
    assert "разница +50.0" in r.output and "пар 4" in r.output
    out = json.loads((tmp_path / "stats" / "p1_all__m.json").read_text(encoding="utf-8"))
    (row,) = out["question_lang_accuracy"]
    assert row["model_key"] == "m" and row["diff"]["diff"] == pytest.approx(0.5)
    r = CliRunner().invoke(app, ["stats", "m", "--n-boot", "50", "--question-lang", "kk"])
    assert r.exit_code == 0, r.output
    out = json.loads((tmp_path / "stats" / "p1_kk__m.json").read_text(encoding="utf-8"))
    assert out["question_lang_accuracy"] == []  # один язык вопроса: сравнивать нечего
