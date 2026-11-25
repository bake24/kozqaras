"""Задача 3.9: выборка ошибок, отметки по типам, сводка, страница без имени модели."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from kab import errors
from kab.config import load_templates
from kab.schemas import Annotation, ErrorLabel, ScoreRecord, Split, SplitManifest
from kab.storage import write_text_atomic

TEMPLATES = load_templates()
SHA = "0" * 64
NOW = datetime(2026, 11, 24, tzinfo=UTC)


def score(n: int, lang: str = "kk", ok: bool = False, model: str = "m", **kw: Any) -> ScoreRecord:
    base: dict[str, Any] = {
        "image_id": f"kab_{n:06d}",
        "group_id": f"g_{n:06d}",
        "template_id": "signs.read_kk",
        "question_lang": lang,
        "model_key": model,
        "model_id": f"org/{model}",
        "prompt_version": "p2",
        "prompt_status": "frozen",
        "scoring_version": "m2",
        "annotations_sha256": SHA,
        "category": "signs",
        "task_type": "read_text",
        "target_lang": "kk",
        "answerable": True,
        "answers": ("Дәріхана",),
        "prediction": "Дәріхана" if ok else "Дарихана",
        "refused": False,
        "correct": ok,
        "matched_answer": 0 if ok else None,
        "hallucinated": None,
    }
    return ScoreRecord(**(base | kw))


def ann(n: int) -> Annotation:
    t = TEMPLATES.get("signs.read_kk")
    assert t is not None
    return Annotation(
        image_id=f"kab_{n:06d}",
        group_id=f"g_{n:06d}",
        category=t.category,
        task_type=t.task_type,
        template_id=t.id,
        question_kk=t.kk,
        question_ru=t.ru,
        question_en=t.en,
        target_lang="kk",
        answers=["Дәріхана"],
        answerable=True,
        conditions=[],
        capture="blind_like",
        city="Almaty",
        photographer="F01",
        annotator="A01",
    )


def split_of(parts: dict[int, str]) -> SplitManifest:
    return SplitManifest(
        version="s1",
        seed=0,
        created_at=NOW,
        ratios={"test": 0.6, "train": 0.3, "dev": 0.1},
        groups={f"g_{n:06d}": p for n, p in parts.items()},
        images={f"kab_{n:06d}": p for n, p in parts.items()},
    )


ANNS = {(f"kab_{n:06d}", "signs.read_kk"): ann(n) for n in range(1, 200)}


def test_only_errors_from_the_requested_part_one_per_question() -> None:
    scores = [
        score(1, "kk"),
        score(1, "ru"),  # тот же вопрос на другом языке: берётся один из двух
        score(2, ok=True),  # верный ответ — не ошибка
        score(3),  # train
        score(  # выдумка на фото без ответа
            4,
            task_type="unanswerable",
            target_lang="none",
            answerable=False,
            answers=(),
            prediction="Аптека",
            correct=None,
            hallucinated=True,
        ),
        score(  # верный отказ на фото без ответа — не ошибка
            5,
            task_type="unanswerable",
            target_lang="none",
            answerable=False,
            answers=(),
            prediction="анықтау мүмкін емес",
            refused=True,
            correct=None,
            hallucinated=False,
        ),
    ]
    parts = {1: "test", 2: "test", 3: "train", 4: "test", 5: "test"}
    got = errors.select_errors(scores, ANNS, split_of(parts), Split.TEST, n=50)
    assert sorted((s.image_id, s.question_lang.value) for s in got)[0][0] == "kab_000001"
    assert sorted(s.image_id for s in got) == ["kab_000001", "kab_000004"]
    one = next(s for s in got if s.image_id == "kab_000001")
    assert one.question == (
        ann(1).question_kk if one.question_lang.value == "kk" else ann(1).question_ru
    )


def test_sample_is_random_but_repeatable_and_limited() -> None:
    scores = [score(n) for n in range(1, 120)]
    split = split_of({n: "test" for n in range(1, 120)})
    a = errors.select_errors(scores, ANNS, split, Split.TEST, n=50, seed=0)
    b = errors.select_errors(scores, ANNS, split, Split.TEST, n=50, seed=0)
    c = errors.select_errors(scores, ANNS, split, Split.TEST, n=50, seed=1)
    assert len(a) == 50 and a == b and a != c
    assert [s.image_id for s in a] != sorted(s.image_id for s in a)  # не первые 50 по номеру


def setup_files(tmp: Path, scores: list[ScoreRecord], parts: dict[int, str]) -> dict[str, Path]:
    results = tmp / "results"
    sp = tmp / "splits.json"
    an = tmp / "annotations.jsonl"
    write_text_atomic(
        results / "m" / "p2.scores.jsonl", "".join(s.model_dump_json() + "\n" for s in scores)
    )
    sp.write_text(split_of(parts).model_dump_json(), encoding="utf-8")
    an.write_text("".join(a.model_dump_json() + "\n" for a in ANNS.values()), encoding="utf-8")
    return {"results": results, "splits_path": sp, "annotations_path": an}


def test_sample_is_written_once_and_never_rebuilt(tmp_path: Path) -> None:
    files = setup_files(
        tmp_path, [score(n) for n in range(1, 10)], {n: "test" for n in range(1, 10)}
    )
    first, created = errors.ensure_sample("m", "p2", n=5, **files)
    assert created and len(first) == 5
    # оценки пересчитали: выборка всё равно та же, человек не размечает движущуюся цель
    write_text_atomic(
        files["results"] / "m" / "p2.scores.jsonl",
        "".join(score(n, ok=True).model_dump_json() + "\n" for n in range(1, 10)),
    )
    again, created = errors.ensure_sample("m", "p2", n=5, **files)
    assert not created and again == first


def test_sample_needs_frozen_split(tmp_path: Path) -> None:
    files = setup_files(tmp_path, [score(1)], {1: "test"})
    files["splits_path"].unlink()
    with pytest.raises(errors.ErrorsError, match="kab split"):
        errors.ensure_sample("m", "p2", **files)


def test_labels_are_saved_replaced_and_cleared(tmp_path: Path) -> None:
    s = errors.select_errors([score(1)], ANNS, split_of({1: "test"}), Split.TEST)[0]
    path = tmp_path / "labels.jsonl"
    errors.save_label(s, ["kazakh_letter"], " ә -> а ", "A01", path, now=NOW)
    errors.save_label(s, ["kazakh_letter", "wrong_text"], None, "A01", path, now=NOW)
    labels = errors.load_labels(path)
    assert [lb.types for lb in labels.values()] == [("kazakh_letter", "wrong_text")]
    errors.save_label(s, [], None, "A01", path, now=NOW)
    assert errors.load_labels(path) == {}


@pytest.mark.parametrize("types", [["нет_такого"], ["partial", "partial"]])
def test_bad_label_is_rejected(tmp_path: Path, types: list[str]) -> None:
    s = errors.select_errors([score(1)], ANNS, split_of({1: "test"}), Split.TEST)[0]
    with pytest.raises(errors.ErrorsError):
        errors.save_label(s, types, None, "A01", tmp_path / "l.jsonl", now=NOW)


def test_summary_counts_every_type_of_a_multi_type_error() -> None:
    samples = errors.select_errors(
        [score(1), score(2), score(3)],
        ANNS,
        split_of({1: "test", 2: "test", 3: "test"}),
        Split.TEST,
    )
    labels = {
        samples[0].key: ErrorLabel(
            **{
                k: getattr(samples[0], k)
                for k in ("image_id", "template_id", "question_lang", "model_key")
            },
            types=("kazakh_letter", "partial"),
            labeler="A01",
            labeled_at=NOW,
        ),
        samples[1].key: ErrorLabel(
            **{
                k: getattr(samples[1], k)
                for k in ("image_id", "template_id", "question_lang", "model_key")
            },
            types=("kazakh_letter",),
            labeler="A01",
            labeled_at=NOW,
        ),
    }
    s = errors.summarize(samples, labels)
    assert (s["sampled"], s["labeled"]) == (3, 2)
    assert s["by_type"]["kazakh_letter"] == 2 and s["by_type"]["partial"] == 1
    assert s["by_type"]["other"] == 0
    assert s["by_target_lang"] == {"kk": {"kazakh_letter": 2, "partial": 1}}


def test_page_hides_the_model_and_saves_labels(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    Image.new("RGB", (40, 30), "white").save(work / "kab_000001.jpg")
    samples = {
        "secret-model-a": errors.select_errors(
            [score(1, model="secret-model-a")], ANNS, split_of({1: "test"}), Split.TEST
        ),
        "secret-model-b": errors.select_errors(
            [score(2, model="secret-model-b")], ANNS, split_of({2: "test"}), Split.TEST
        ),
    }
    lpaths = {k: tmp_path / f"{k}.labels.jsonl" for k in samples}
    server = errors.make_server(samples, lpaths, "A01", work_dir=work, port=0)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        raw = urllib.request.urlopen(server.url + "api/state").read().decode("utf-8")
        assert "secret-model" not in raw  # ни ключа, ни ID модели на странице
        state = json.loads(raw)
        assert len(state["items"]) == 2
        assert urllib.request.urlopen(server.url + "work/kab_000001?w=32").read()[:2] == b"\xff\xd8"
        item = next(x for x in state["items"] if x["image_id"] == "kab_000001")
        body = json.dumps({"id": item["id"], "types": ["kazakh_letter"]}).encode()
        req = urllib.request.Request(server.url + "api/label", data=body, method="POST")
        with pytest.raises(urllib.error.HTTPError):  # без токена страницы
            urllib.request.urlopen(req)
        req.add_header("X-Kab-Token", server.token)
        assert json.loads(urllib.request.urlopen(req).read())["types"] == ["kazakh_letter"]
        saved = errors.load_labels(lpaths["secret-model-a"])
        assert [lb.types for lb in saved.values()] == [("kazakh_letter",)]
        assert not lpaths["secret-model-b"].exists()
    finally:
        server.shutdown()
        server.server_close()


def test_import_review_writes_only_changed_rows_as_the_new_labeler(tmp_path: Path) -> None:
    samples = {
        "a": errors.select_errors([score(1, model="a")], ANNS, split_of({1: "test"}), Split.TEST),
        "b": errors.select_errors([score(2, model="b")], ANNS, split_of({2: "test"}), Split.TEST),
    }
    lpaths = {k: tmp_path / f"{k}.labels.jsonl" for k in samples}
    sa, sb = samples["a"][0], samples["b"][0]
    errors.save_label(sa, ["kazakh_letter"], "ә -> а", "A01", lpaths["a"], now=NOW)
    errors.save_label(sb, ["wrong_text"], None, "A01", lpaths["b"], now=NOW)
    export = tmp_path / "error_review.jsonl"
    rows = [
        {"id": errors._item_id(sa), "types": ["kazakh_letter"], "note": "ә -> а"},
        {"id": errors._item_id(sb), "types": ["annotation"], "note": "спорная разметка"},
    ]
    export.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8")
    later = datetime(2026, 11, 25, tzinfo=UTC)
    changed = errors.import_review(export, samples, lpaths, "A02", now=later)
    assert len(changed) == 1
    a = next(iter(errors.load_labels(lpaths["a"]).values()))
    b = next(iter(errors.load_labels(lpaths["b"]).values()))
    assert (a.labeler, a.labeled_at) == ("A01", NOW)
    assert (b.labeler, b.types, b.note) == ("A02", ("annotation",), "спорная разметка")
    assert errors.import_review(export, samples, lpaths, "A02", now=later) == []


def test_import_review_rejects_rows_from_another_sample(tmp_path: Path) -> None:
    samples = {
        "a": errors.select_errors([score(1, model="a")], ANNS, split_of({1: "test"}), Split.TEST)
    }
    lpaths = {"a": tmp_path / "a.labels.jsonl"}
    export = tmp_path / "x.jsonl"
    export.write_text(json.dumps({"id": "000000000000", "types": ["other"]}) + "\n", "utf-8")
    with pytest.raises(errors.ErrorsError):
        errors.import_review(export, samples, lpaths, "A02")
    assert not lpaths["a"].exists()
