"""Задачи 4.6 и 4.7: разбиение по группам, заморозка, проверка утечек."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from kab import split as sp
from kab.config import load_templates
from kab.schemas import Annotation, ManifestRow, Split, SplitManifest

TEMPLATES = load_templates()
NOW = datetime(2026, 11, 24, tzinfo=UTC)


def mrow(n: int, group: int | None = None, **kw: Any) -> ManifestRow:
    base = {
        "image_id": f"kab_{n:06d}",
        "source_path": f"F01/F01_20261109_1610{n % 60:02d}_{n:02d}_cam.jpg",
        "sha256": f"{n:064x}",
        "size_bytes": 1000,
        "width": 1200,
        "height": 1600,
        "has_gps": False,
        "transfer": "original",
        "photographer": "F01",
        "city": "Almaty",
        "group_id": f"g_{(group or n):06d}",
        "phash": hashlib.sha256(str(n).encode()).hexdigest()[:16],  # ~32 бита между фото
        "category": "signs",
        "capture": "blind_like",
    }
    return ManifestRow(**{**base, **kw})


def ann(n: int, group: int | None = None, template_id: str = "signs.read_kk") -> Annotation:
    t = TEMPLATES.get(template_id)
    assert t is not None
    return Annotation(
        image_id=f"kab_{n:06d}",
        group_id=f"g_{(group or n):06d}",
        category=t.category,
        task_type=t.task_type,
        template_id=t.id,
        question_kk=t.kk,
        question_ru=t.ru,
        question_en=t.en,
        target_lang=t.target_langs[0],
        answers=["Дәріхана"],
        answerable=True,
        conditions=[],
        capture="blind_like",
        city="Almaty",
        photographer="F01",
        annotator="A01",
    )


def inputs_one_stratum(n: int) -> sp.Inputs:
    group_of = {f"kab_{i:06d}": f"g_{i:06d}" for i in range(1, n + 1)}
    return sp.Inputs(
        group_of=group_of, stratum={g: ("signs", "kk") for g in group_of.values()}, pins={}
    )


def test_ratios_hold_inside_a_stratum() -> None:
    parts = sp.assign(inputs_one_stratum(100), {}, seed=0)
    assert Counter(parts.values()) == {Split.TEST: 60, Split.TRAIN: 30, Split.DEV: 10}


def test_ratios_hold_in_every_stratum() -> None:
    group_of = {f"kab_{i:06d}": f"g_{i:06d}" for i in range(1, 41)}
    stratum = {
        g: (("signs", "kk") if i % 2 else ("prices", "ru")) for i, g in enumerate(group_of.values())
    }
    parts = sp.assign(sp.Inputs(group_of=group_of, stratum=stratum, pins={}), {}, seed=0)
    for st in set(stratum.values()):
        c = Counter(parts[g] for g, s in stratum.items() if s == st)
        assert c == {Split.TEST: 12, Split.TRAIN: 6, Split.DEV: 2}


def test_assignment_is_stable_and_depends_on_seed() -> None:
    inp = inputs_one_stratum(50)
    assert sp.assign(inp, {}, seed=0) == sp.assign(inp, {}, seed=0)
    assert sp.assign(inp, {}, seed=0) != sp.assign(inp, {}, seed=1)


def test_collect_uses_groups_strata_and_pins() -> None:
    rows = [
        mrow(1),
        mrow(2, group=1),  # тот же объект, что kab_000001
        mrow(3, category="prices"),
        mrow(4, capture="real_user"),
        mrow(5, excluded=True, exclude_reason="не по теме"),
        mrow(6),  # без разметки: ждёт следующего запуска
    ]
    anns = [
        ann(1),
        ann(2, group=1, template_id="signs.read_ru"),
        ann(3, template_id="prices.price"),
        ann(4),
        ann(5),
    ]
    inp = sp.collect(rows, anns, pilot={"kab_000003"})
    assert inp.group_of == {
        "kab_000001": "g_000001",
        "kab_000002": "g_000001",
        "kab_000003": "g_000003",
        "kab_000004": "g_000004",
    }
    assert inp.stratum["g_000001"] == ("signs", "kk")  # kk есть хоть в одной строке
    assert inp.stratum["g_000003"] == ("prices", "other")
    assert inp.pins == {"g_000003": sp.PIN_PILOT, "g_000004": sp.PIN_REAL_USER}


def test_pilot_and_real_user_in_one_group_is_an_error() -> None:
    rows = [mrow(1), mrow(2, group=1, capture="real_user")]
    with pytest.raises(sp.SplitError, match="Решает человек"):
        sp.collect(rows, [ann(1), ann(2, group=1)], pilot={"kab_000001"})


def test_freeze_pins_and_keeps_groups_whole(tmp_path: Path) -> None:
    rows = [mrow(i) for i in range(1, 21)] + [mrow(21, group=1), mrow(22, capture="real_user")]
    anns = [ann(i) for i in range(1, 21)] + [ann(21, group=1), ann(22)]
    inp = sp.collect(rows, anns, pilot={"kab_000002"})
    out = tmp_path / "splits.json"
    m, written = sp.freeze_split(out, inputs=inp, now=NOW)
    assert written and m.version == "s1"
    assert m.groups["g_000002"] is Split.TRAIN and m.groups["g_000022"] is Split.TEST
    assert m.images["kab_000021"] == m.images["kab_000001"] == m.groups["g_000001"]
    assert m.pinned == {"g_000002": "pilot", "g_000022": "real_user"}
    assert sp.find_leaks(m, inp) == []


def test_rerun_adds_only_new_groups_and_never_moves_old(tmp_path: Path) -> None:
    out = tmp_path / "splits.json"
    first, _ = sp.freeze_split(out, inputs=inputs_one_stratum(30), now=NOW)
    same, written = sp.freeze_split(out, inputs=inputs_one_stratum(30), now=NOW)
    assert not written and same == first
    second, written = sp.freeze_split(out, inputs=inputs_one_stratum(45), now=NOW)
    assert written and second.version == "s2"
    assert {g: second.groups[g] for g in first.groups} == first.groups
    assert Counter(second.groups.values()) == {Split.TEST: 27, Split.TRAIN: 14, Split.DEV: 4}


def test_new_photo_of_a_frozen_group_takes_its_part(tmp_path: Path) -> None:
    out = tmp_path / "splits.json"
    inp = inputs_one_stratum(10)
    first, _ = sp.freeze_split(out, inputs=inp, now=NOW)
    inp.group_of["kab_000099"] = "g_000003"  # переснятый тот же объект
    second, written = sp.freeze_split(out, inputs=inp, now=NOW)
    assert written and second.groups == first.groups
    assert second.images["kab_000099"] == first.groups["g_000003"]


def test_seed_cannot_change_after_freeze(tmp_path: Path) -> None:
    out = tmp_path / "splits.json"
    sp.freeze_split(out, inputs=inputs_one_stratum(5), now=NOW)
    with pytest.raises(sp.SplitError, match="сид"):
        sp.freeze_split(out, seed=1, inputs=inputs_one_stratum(6), now=NOW)


def frozen(groups: dict[str, Split], images: dict[str, Split] | None = None) -> SplitManifest:
    return SplitManifest(
        version="s1", seed=0, created_at=NOW, ratios=sp.RATIOS, groups=groups, images=images or {}
    )


def test_leak_when_groups_merge_after_freeze() -> None:
    m = frozen(
        {"g_000001": Split.TRAIN, "g_000002": Split.TEST},
        {"kab_000001": Split.TRAIN, "kab_000002": Split.TEST},
    )
    # после заморозки человек объединил kab_000002 с kab_000001 (same_object_as)
    inp = sp.Inputs(
        group_of={"kab_000001": "g_000001", "kab_000002": "g_000001"},
        stratum={"g_000001": ("signs", "kk")},
        pins={},
    )
    leaks = sp.find_leaks(m, inp)
    assert len(leaks) == 1 and "kab_000002: было в test" in leaks[0]


def test_leak_for_near_duplicate_frames_in_different_parts() -> None:
    m = frozen({"g_000001": Split.TEST, "g_000002": Split.TRAIN, "g_000003": Split.TRAIN})
    inp = sp.Inputs(
        group_of={"kab_000001": "g_000001", "kab_000002": "g_000002", "kab_000003": "g_000003"},
        stratum={},
        pins={},
        phash={
            "kab_000001": "0" * 16,
            "kab_000002": "000000000000003f",  # 6 бит: почти тот же кадр
            "kab_000003": "00000000000007ff",  # 11 бит: уже другой кадр
        },
    )
    leaks = sp.find_leaks(m, inp)
    # 1–2: 6 бит в разных частях — утечка; 1–3: 11 бит — уже нет; 2–3: обе в train
    assert len(leaks) == 1 and "kab_000001 (test) и kab_000002 (train): phash 6" in leaks[0]


def test_leak_for_pilot_in_test_real_user_outside_test_and_unsplit_group() -> None:
    m = frozen({"g_000001": Split.TEST, "g_000002": Split.TRAIN})
    inp = sp.Inputs(
        group_of={"kab_000001": "g_000001", "kab_000002": "g_000002", "kab_000003": "g_000003"},
        stratum={},
        pins={},
        pilot_images={"kab_000001"},
        real_user_images={"kab_000002"},
    )
    leaks = sp.find_leaks(m, inp)
    assert any("kab_000001: пилотное фото" in s for s in leaks)
    assert any("kab_000002: фото real_user в train" in s for s in leaks)
    assert any("kab_000003: группа g_000003 не в разбиении" in s for s in leaks)


def test_check_leaks_without_splits_file(tmp_path: Path) -> None:
    leaks = sp.check_leaks(tmp_path / "splits.json", inputs=inputs_one_stratum(1))
    assert len(leaks) == 1 and "kab split" in leaks[0]


def test_pilot_images_are_draft_rows_of_raw_results_only(tmp_path: Path) -> None:
    (tmp_path / "m").mkdir()
    rows = [
        {"image_id": "kab_000001", "prompt_status": "draft"},
        {"image_id": "kab_000002", "prompt_status": "frozen"},
    ]
    (tmp_path / "m" / "p1.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )
    # оценки дублируют строки и в счёт не идут
    (tmp_path / "m" / "p1.scores.jsonl").write_text(
        json.dumps({"image_id": "kab_000009", "prompt_status": "draft"}) + "\n", encoding="utf-8"
    )
    assert sp.pilot_images(tmp_path) == {"kab_000001"}


def test_weights_match_ratios() -> None:
    assert {s: w / 10 for s, w in sp._WEIGHTS.items()} == sp.RATIOS


def test_real_user_photo_from_the_pilot_is_an_error() -> None:
    # 24 ноября: kab_000184 снято незрячим (real_user) и было в пилоте — молча выбирать нельзя
    rows = [mrow(1, capture="real_user")]
    with pytest.raises(sp.SplitError, match="kab_000001: фото real_user"):
        sp.collect(rows, [ann(1)], pilot={"kab_000001"})


def test_human_decision_sends_pilot_real_user_photo_to_train(tmp_path: Path) -> None:
    rows = [mrow(1, capture="real_user"), mrow(2, group=1), mrow(3, capture="real_user")]
    anns = [ann(1), ann(2, group=1), ann(3)]
    inp = sp.collect(rows, anns, pilot={"kab_000001"}, real_user_to_train=frozenset({"kab_000001"}))
    assert inp.pins == {"g_000001": sp.PIN_PILOT_REAL_USER, "g_000003": sp.PIN_REAL_USER}
    assert inp.real_user_images == {"kab_000003"}
    m, _ = sp.freeze_split(tmp_path / "splits.json", inputs=inp, now=NOW)
    assert m.groups["g_000001"] is Split.TRAIN and m.groups["g_000003"] is Split.TEST
    assert sp.find_leaks(m, inp) == []


def test_decision_for_kab_000184_is_recorded() -> None:
    assert frozenset({"kab_000184"}) == sp.REAL_USER_TO_TRAIN
