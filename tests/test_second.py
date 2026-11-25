"""Задача 2.6: выборка 15%, офлайн-пакет без ответов основной разметки, импорт с проверками."""

from __future__ import annotations

import json
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from kab import paths, second
from kab.config import load_templates
from kab.schemas import Annotation, ManifestRow
from kab.storage import write_csv

TEMPLATES = load_templates()


def mrow(n: int, category: str = "signs") -> ManifestRow:
    return ManifestRow(
        image_id=f"kab_{n:06d}",
        source_path=f"F01/F01_20261109_1610{n % 60:02d}_{n:02d}_cam.jpg",
        sha256=f"{n:064x}",
        size_bytes=1000,
        width=1200,
        height=1600,
        has_gps=False,
        transfer="original",
        photographer="F01",
        city="Almaty",
        group_id=f"g_{n:06d}",
        category=category,
        capture="blind_like",
    )


def ann(n: int, template_id: str = "signs.read_kk", **kw: Any) -> Annotation:
    t = TEMPLATES.get(template_id)
    assert t is not None
    base: dict[str, Any] = {
        "image_id": f"kab_{n:06d}",
        "group_id": f"g_{n:06d}",
        "category": t.category,
        "task_type": t.task_type,
        "template_id": t.id,
        "question_kk": t.kk,
        "question_ru": t.ru,
        "question_en": t.en,
        "target_lang": t.target_langs[0],
        "answers": ["ДӘРІХАНА-СЕКРЕТ"],
        "answerable": True,
        "conditions": [],
        "capture": "blind_like",
        "city": "Almaty",
        "photographer": "F01",
        "annotator": "A01",
    }
    return Annotation(**(base | kw))


def test_fifteen_percent_in_every_category_and_repeatable() -> None:
    anns = [ann(n) for n in range(1, 101)] + [
        ann(n, "prices.price", target_lang="digits", answers=["100"]) for n in range(101, 121)
    ]
    a = second.select_second(anns)
    assert a == second.select_second(anns)
    cats = Counter("prices" if int(i[-6:]) > 100 else "signs" for i in a)
    assert cats == {"signs": 15, "prices": 3}
    assert a != sorted(f"kab_{n:06d}" for n in range(1, 16))  # не первые по номеру
    assert second.select_second([ann(1)]) == ["kab_000001"]  # в маленькой категории хотя бы 1


@pytest.fixture
def env(tmp_path: Path) -> dict[str, Path]:
    work = tmp_path / "work"
    work.mkdir()
    rows = [mrow(n) for n in range(1, 21)]
    anns = [ann(n) for n in range(1, 21)]
    for n in range(1, 21):
        Image.new("RGB", (30, 20), "white").save(work / f"kab_{n:06d}.jpg")
    manifest = tmp_path / "manifest.csv"
    write_csv(manifest, rows, ManifestRow)
    main = tmp_path / "annotations.jsonl"
    main.write_text("".join(a.model_dump_json() + "\n" for a in anns), encoding="utf-8")
    return {
        "tmp": tmp_path,
        "work": work,
        "manifest": manifest,
        "main": main,
        "sample": tmp_path / "second_sample.json",
        "out": tmp_path / "second",
    }


def build(env: dict[str, Path], annotator: str = "A02") -> Path:
    return second.build_package(
        annotator,
        annotations_path=env["main"],
        work_dir=env["work"],
        out_root=env["out"],
        sample_path=env["sample"],
        today="20261124",
    )


def test_package_has_only_sampled_blurred_copies_and_no_main_answers(env: dict[str, Path]) -> None:
    archive = build(env)
    images = json.loads(env["sample"].read_text(encoding="utf-8"))["images"]
    assert len(images) == 3  # 15% от 20
    with zipfile.ZipFile(archive) as z:
        names = set(z.namelist())
        page = z.read("A02_20261124/index.html").decode("utf-8")
    assert {f"A02_20261124/photos/{i}.jpg" for i in images} <= names
    assert len([n for n in names if "/photos/" in n and n.endswith(".jpg")]) == 3
    assert {"A02_20261124/annotation_guide.md", "A02_20261124/README.txt"} <= names
    assert "ДӘРІХАНА-СЕКРЕТ" not in page  # вторая разметка независимая
    assert '"annotator": "A02"' in page and "/*__DATA__*/null" not in page


def test_sample_is_kept_between_packages(env: dict[str, Path]) -> None:
    build(env)
    first = env["sample"].read_text(encoding="utf-8")
    build(env, "A03")
    assert env["sample"].read_text(encoding="utf-8") == first


@pytest.mark.parametrize(("code", "message"), [("A01", "основную"), ("Иван", "Код")])
def test_package_refuses_main_annotator_and_names(
    env: dict[str, Path], code: str, message: str
) -> None:
    with pytest.raises(second.SecondError, match=message):
        build(env, code)


def answers_file(tmp: Path, annotator: str, items: list[dict[str, Any]]) -> Path:
    p = tmp / f"second_{annotator}.json"
    p.write_text(
        json.dumps({"format": second.FORMAT, "annotator": annotator, "items": items}),
        encoding="utf-8",
    )
    return p


def item(n: int, **kw: Any) -> dict[str, Any]:
    base = {
        "image_id": f"kab_{n:06d}",
        "template_id": "signs.read_kk",
        "answerable": True,
        "answers": ["Дәріхана"],
        "target_lang": None,
        "conditions": ["glare"],
    }
    return base | kw


def do_import(env: dict[str, Path], f: Path) -> tuple[int, list[str]]:
    return second.import_answers(
        f,
        manifest=env["manifest"],
        out=env["tmp"] / "annotations_second.jsonl",
        main=env["main"],
        templates_path=paths.QUESTION_TEMPLATES_YAML,
    )


def test_import_writes_checked_rows_and_is_idempotent(env: dict[str, Path]) -> None:
    f = answers_file(env["tmp"], "A02", [item(1), item(2, answerable=False, answers=[])])
    assert do_import(env, f) == (2, [])
    assert do_import(env, f) == (2, [])  # повтор заменяет, а не дублирует
    rows = (env["tmp"] / "annotations_second.jsonl").read_text(encoding="utf-8").splitlines()
    got = [json.loads(r) for r in rows]
    assert len(got) == 2 and {r["annotator"] for r in got} == {"A02"}
    assert next(r for r in got if r["image_id"] == "kab_000002")["task_type"] == "unanswerable"


def test_import_rejects_bad_rows_but_keeps_good_ones(env: dict[str, Path]) -> None:
    f = answers_file(
        env["tmp"],
        "A02",
        [item(1), item(3, template_id="signs.read_ru", answers=["Аптека"])],  # такого вопроса нет
    )
    saved, problems = do_import(env, f)
    assert saved == 1 and len(problems) == 1 and "kab_000003 signs.read_ru" in problems[0]


def test_import_refuses_main_annotator_and_foreign_files(env: dict[str, Path]) -> None:
    saved, problems = do_import(env, answers_file(env["tmp"], "A01", [item(1)]))
    assert saved == 0 and "другой" in problems[0]
    bad = env["tmp"] / "x.json"
    bad.write_text(json.dumps({"format": "что-то другое"}), encoding="utf-8")
    with pytest.raises(second.SecondError):
        do_import(env, bad)


# --- 2.6: подсчёт совпадений -----------------------------------------------------------


def nope(n: int, template_id: str = "signs.read_kk", annotator: str = "A01") -> Annotation:
    return ann(
        n, template_id, answerable=False, answers=[], task_type="unanswerable", annotator=annotator
    )


def yes_no(n: int, answer: str, annotator: str = "A01") -> Annotation:
    return ann(n, "access.steps", target_lang="none", answers=[answer], annotator=annotator)


def test_normalized_variant_overlap_counts_as_agreement() -> None:
    m = ann(1, answers=["ДӘРІХАНА", "Дәріхана №1"])
    assert second.disagreement(m, ann(1, answers=["дәріхана №1."], annotator="A02"), False) is None
    assert second.disagreement(m, ann(1, answers=["ДАРИХАНА"], annotator="A02"), False) == "answer"
    assert second.disagreement(m, nope(1, annotator="A02"), False) == "answerable"
    assert second.disagreement(nope(1), nope(1, annotator="A02"), False) is None
    assert second.disagreement(yes_no(2, "no"), yes_no(2, "no", "A02"), True) is None
    assert second.disagreement(yes_no(2, "no"), yes_no(2, "yes", "A02"), True) == "answer"


def test_wilson_and_kappa() -> None:
    lo, hi = second.wilson(12, 50)
    assert round(100 * lo) == 14 and round(100 * hi) == 37
    assert second.wilson(0, 0) == (0.0, 1.0)
    assert second.cohen_kappa([(True, True), (False, False)]) == 1.0
    assert second.cohen_kappa([(True, True), (True, True)]) is None  # все «да»: не определена
    k = second.cohen_kappa([(True, True), (True, False), (False, False), (False, False)])
    assert k is not None and abs(k - 0.5) < 1e-9


def test_agreement_by_task_type_flags_ambiguous_type_and_lists_missing() -> None:
    main = [ann(n) for n in range(1, 11)] + [yes_no(11, "no"), yes_no(12, "yes"), ann(99)]
    sec = [ann(n, answers=["ДӘРІХАНА-СЕКРЕТ"], annotator="A02") for n in range(1, 10)]
    sec += [yes_no(11, "yes", "A02"), yes_no(12, "yes", "A02"), ann(99, annotator="A03")]
    images = [f"kab_{n:06d}" for n in (*range(1, 13), 99)]
    out = second.compute_agreement(main, sec, images, TEMPLATES)
    r = out["A02"]
    assert r["pairs"] == 11 and r["missing"] == [
        "kab_000010 signs.read_kk",
        "kab_000099 signs.read_kk",
    ]
    assert r["total"]["agree"] == 10
    assert r["by_task_type"]["read_text"]["below_threshold"] is False  # 9 из 9
    assert r["by_task_type"]["yes_no"]["below_threshold"] is True  # 1 из 2
    assert [d["image_id"] for d in r["disagreements"]] == ["kab_000011"]
    assert out["A03"]["pairs"] == 1  # каждый второй разметчик считается отдельно


def test_report_written_with_hashes(tmp_path: Path) -> None:
    main, sec = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    main.write_text(ann(1).model_dump_json() + "\n", encoding="utf-8")
    sec.write_text(nope(1, annotator="A02").model_dump_json() + "\n", encoding="utf-8")
    sample = tmp_path / "s.json"
    sample.write_text(json.dumps({"images": ["kab_000001"]}), encoding="utf-8")
    written = second.agreement_report(main, sec, sample, results=tmp_path / "results")
    r = json.loads(written["A02"].read_text(encoding="utf-8"))
    assert written["A02"].name == "second_A02.json"
    assert r["total"]["share"] == 0.0 and r["reasons"] == {"answerable": 1}
    assert len(r["main_sha256"]) == 64 and r["scoring_version"]
    with pytest.raises(second.SecondError):
        second.agreement_report(main, tmp_path / "нет.jsonl", sample, results=tmp_path)
