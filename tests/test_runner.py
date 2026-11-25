"""Раннер (задача 3.1) на фейковой модели: без сети и без расходов."""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
import yaml

from kab import paths, runner
from kab.adapters.base import Completion, VisionRequest
from kab.schemas import PrivacyRow, QuestionLang, RunRecord
from kab.storage import read_jsonl

LANGS = (QuestionLang.KK, QuestionLang.RU)


class FakeAdapter:
    """Отвечает именем файла; падает на фото из fail_on (или всегда, если fail_all)."""

    def __init__(self, fail_on: set[str] | None = None, fail_all: bool = False) -> None:
        self.calls: list[VisionRequest] = []
        self.fail_on = fail_on or set()
        self.fail_all = fail_all

    def complete(self, request: VisionRequest) -> Completion:
        self.calls.append(request)
        if self.fail_all or request.image_path.stem in self.fail_on:
            raise RuntimeError("Incorrect API key provided: sk-proj-abcdefgh12345678")
        return Completion(
            text=f"ответ {request.image_path.stem}",
            latency_s=0.1,
            model_id_reported="fake-1-2026",
            provider="FakeCloud",
            usage={"prompt_tokens": 10, "completion_tokens": 2},
        )


def _ann(image_id: str, category: str, template_id: str, group: str | None = None) -> dict:
    return {
        "image_id": image_id,
        "group_id": group or f"g_{image_id[-6:]}",
        "category": category,
        "task_type": "read_text",
        "template_id": template_id,
        "question_kk": f"Сұрақ {template_id}",
        "question_ru": f"Вопрос {template_id}",
        "question_en": f"Question {template_id}",
        "target_lang": "kk" if template_id.endswith("kk") else "ru",
        "answers": ["Дәріхана"],
        "answerable": True,
        "capture": "blind_like",
        "city": "Almaty",
        "photographer": "F01",
        "annotator": "A01",
    }


ANNOTATIONS = [
    _ann("kab_000001", "signs", "signs.read_kk"),
    _ann("kab_000001", "signs", "signs.read_ru"),  # двуязычная надпись: два вопроса
    _ann("kab_000002", "signs", "signs.read_kk"),
    _ann("kab_000003", "prices", "prices.read_ru"),
    _ann("kab_000004", "prices", "prices.read_ru"),
]


@pytest.fixture
def env(tmp_path: Path) -> dict[str, Any]:
    ann = tmp_path / "annotations.jsonl"
    ann.write_text(
        "".join(json.dumps(a, ensure_ascii=False) + "\n" for a in ANNOTATIONS), encoding="utf-8"
    )
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    shutil.copy(paths.PROMPTS / "p1.yaml", prompts / "p1.yaml")
    work = tmp_path / "work"
    work.mkdir()
    for a in ANNOTATIONS:
        (work / f"{a['image_id']}.jpg").write_bytes(b"jpeg")
    privacy = tmp_path / "privacy.jsonl"
    write_privacy(privacy, sorted({a["image_id"] for a in ANNOTATIONS}))
    e: dict[str, Any] = {
        "annotations_path": ann,
        "models_path": tmp_path / "models.yaml",
        "prompts_dir": prompts,
        "results_dir": tmp_path / "results",
        "work_dir": work,
        "splits_path": tmp_path / "splits.json",
        "privacy_path": privacy,
    }
    write_models(e)
    return e


def write_privacy(path: Path, reviewed: list[str], unreviewed: list[str] = ()) -> None:
    rows = [
        PrivacyRow(
            image_id=i,
            raw_sha256="0" * 64,
            width=10,
            height=10,
            detector="test",
            reviewed=i in reviewed,
            processed_at=datetime(2026, 11, 23, tzinfo=UTC),
        )
        for i in [*reviewed, *unreviewed]
    ]
    path.write_text("".join(r.model_dump_json() + "\n" for r in rows), encoding="utf-8")


def write_models(e: dict[str, Any], **override: Any) -> None:
    model = {
        "key": "fake-cloud",
        "group": "cloud",
        "adapter": "openai_compat",
        "model_id": "fake-1",
        "est_usd_per_request": 0.01,
    } | override
    local = {"key": "fake-local", "group": "small_open", "adapter": "openai_compat"}
    local["model_id"] = "local-1"
    data = {"defaults": {"temperature": 0, "max_tokens": 128, "seed": 0}, "models": [model, local]}
    e["models_path"].write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")


def set_prompt_status(e: dict[str, Any], status: str) -> None:
    p = e["prompts_dir"] / "p1.yaml"
    data = yaml.safe_load(p.read_text(encoding="utf-8")) | {"status": status}
    p.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")


def plan(e: dict[str, Any], limit: int | None = 30, model: str = "fake-cloud", **kw: Any):
    return runner.plan_run(model, "p1", kw.pop("langs", LANGS), limit, **e, **kw)


def fixed_now() -> datetime:
    return datetime(2026, 11, 23, 12, 0, tzinfo=runner.LOCAL_TZ)


def results(e: dict[str, Any], model: str = "fake-cloud") -> list[RunRecord]:
    return read_jsonl(e["results_dir"] / model / "p1.jsonl", RunRecord)


# ---------------------------------------------------------------- план


def test_plan_counts_rows_times_languages(env: dict[str, Any]) -> None:
    p = plan(env)
    assert len(p.image_ids) == 4 and p.n_rows == 5
    assert (p.total, p.done, len(p.todo)) == (10, 0, 10)
    assert p.est_usd == pytest.approx(0.10)
    assert p.out_path == env["results_dir"] / "fake-cloud" / "p1.jsonl"
    assert "отправить 10" in runner.format_plan(p)


def test_plan_writes_nothing(env: dict[str, Any]) -> None:
    plan(env)
    assert not env["results_dir"].exists()


def test_single_language(env: dict[str, Any]) -> None:
    p = plan(env, langs=(QuestionLang.RU,))
    assert len(p.todo) == 5 and {j.lang for j in p.todo} == {QuestionLang.RU}


def test_select_images_round_robin_and_stable() -> None:
    from kab.schemas import Annotation

    anns = [
        Annotation.model_validate(_ann(f"kab_{i:06d}", "signs", "signs.read_kk")) for i in range(10)
    ]
    anns += [
        Annotation.model_validate(_ann(f"kab_{i:06d}", "prices", "prices.read_ru"))
        for i in range(10, 13)
    ]
    first = runner.select_images(anns, 4)
    assert first == runner.select_images(list(reversed(anns)), 4)  # порядок строк не важен
    cats = ["prices" if int(i[-6:]) >= 10 else "signs" for i in first]
    assert cats.count("prices") == 2 and cats.count("signs") == 2  # по очереди из категорий
    assert len(runner.select_images(anns, 100)) == 13
    assert runner.select_images(anns, None) == sorted(a.image_id for a in anns)


def test_limit_keeps_both_questions_of_a_photo(env: dict[str, Any]) -> None:
    p = plan(env, limit=4)
    assert (
        sum(1 for j in p.todo if j.annotation.image_id == "kab_000001") == 4
    )  # 2 вопроса × 2 языка


def test_duplicate_annotation_rows_rejected(env: dict[str, Any]) -> None:
    with env["annotations_path"].open("a", encoding="utf-8") as f:
        f.write(json.dumps(ANNOTATIONS[0], ensure_ascii=False) + "\n")
    with pytest.raises(runner.RunError, match="повторяются"):
        plan(env)


def test_missing_model_id_blocks(env: dict[str, Any]) -> None:
    write_models(env, model_id=None)
    with pytest.raises(ValueError, match="model_id"):
        plan(env)


# ---------------------------------------------------------------- тестовая часть


def test_draft_prompt_without_split_only_pilot(env: dict[str, Any]) -> None:
    with pytest.raises(runner.RunError, match="черновик"):
        plan(env, limit=None)
    with pytest.raises(runner.RunError, match="черновик"):
        plan(env, limit=runner.PILOT_MAX_IMAGES + 1)
    assert plan(env, limit=runner.PILOT_MAX_IMAGES).todo


def _write_split(e: dict[str, Any], groups: dict[str, str]) -> None:
    e["splits_path"].write_text(
        json.dumps(
            {
                "version": "v1",
                "seed": 0,
                "created_at": "2026-11-23T00:00:00+05:00",
                "ratios": {"test": 0.6, "train": 0.3, "dev": 0.1},
                "groups": groups,
            }
        ),
        encoding="utf-8",
    )


def test_draft_prompt_never_sees_test_split(env: dict[str, Any]) -> None:
    # kab_000004 не попал в разбиение: тоже скрыт, вдруг это test
    _write_split(env, {"g_000001": "train", "g_000002": "test", "g_000003": "dev"})
    p = plan(env, limit=None)
    assert {j.annotation.image_id for j in p.todo} == {"kab_000001", "kab_000003"}
    assert p.excluded_test_images == 2


def test_frozen_prompt_runs_everything(env: dict[str, Any]) -> None:
    _write_split(env, {"g_000001": "train", "g_000002": "test"})
    set_prompt_status(env, "frozen")
    p = plan(env, limit=None)
    assert len(p.image_ids) == 4 and p.excluded_test_images == 0


# ---------------------------------------------------------------- выполнение


def test_execute_writes_records_and_rerun_sends_nothing(env: dict[str, Any]) -> None:
    fake = FakeAdapter()
    stats = runner.execute(plan(env), fake, now=fixed_now)
    assert (stats.sent, stats.ok, stats.errors, stats.stopped) == (10, 10, 0, None)

    recs = results(env)
    assert len(recs) == 10
    r = recs[0]
    assert r.model_id == "fake-1" and r.model_id_reported == "fake-1-2026"
    assert r.provider == "FakeCloud" and r.usage["completion_tokens"] == 2
    assert r.prompt_version == "p1" and r.prompt_status.value == "draft"
    assert r.params == {"temperature": 0.0, "max_tokens": 128, "seed": 0, "max_image_side": 2048}
    assert r.created_at == fixed_now()
    assert r.raw_response == f"ответ {r.image_id}"

    # запрос собран из промпта и вопроса на нужном языке
    kk = next(c for c in fake.calls if c.question.startswith("Сұрақ"))
    assert kk.system_prompt.startswith("Сен зағип")

    again = plan(env)
    assert (again.done, len(again.todo)) == (10, 0)
    fake2 = FakeAdapter()
    assert runner.execute(again, fake2).sent == 0 and not fake2.calls
    assert len(results(env)) == 10  # ничего не дописано


def test_errors_are_recorded_retried_and_latest_wins(env: dict[str, Any]) -> None:
    runner.execute(plan(env), FakeAdapter(fail_on={"kab_000003"}), now=fixed_now)
    recs = results(env)
    failed = [r for r in recs if r.error]
    assert len(failed) == 2 and all(r.raw_response is None for r in failed)

    p = plan(env)
    assert (len(p.todo), p.retry) == (2, 2)
    runner.execute(p, FakeAdapter(), now=fixed_now)
    assert len(results(env)) == 12  # попытки с ошибкой остаются в файле
    latest = runner.load_results(env["results_dir"] / "fake-cloud" / "p1.jsonl")
    assert len(latest) == 10 and all(r.error is None for r in latest.values())


def test_error_text_has_no_keys(env: dict[str, Any]) -> None:
    runner.execute(plan(env), FakeAdapter(fail_all=True), now=fixed_now)
    err = results(env)[0].error or ""
    assert "sk-proj" not in err and "***" in err
    assert runner.redact("bad token XYZsecret42 here", ["XYZsecret42"]) == "bad token *** here"


def test_stops_after_consecutive_errors(env: dict[str, Any]) -> None:
    stats = runner.execute(plan(env), FakeAdapter(fail_all=True), max_consecutive_errors=3)
    assert (stats.sent, stats.errors) == (3, 3) and stats.stopped
    assert len(results(env)) == 3


def test_not_implemented_adapter_writes_nothing(env: dict[str, Any]) -> None:
    class Todo:
        def complete(self, request: VisionRequest) -> Completion:
            raise NotImplementedError("Задача 3.2")

    with pytest.raises(NotImplementedError):
        runner.execute(plan(env), Todo())
    assert not (env["results_dir"] / "fake-cloud" / "p1.jsonl").exists()


def test_missing_work_image_blocks_execute(env: dict[str, Any]) -> None:
    (env["work_dir"] / "kab_000002.jpg").unlink()
    p = plan(env)
    assert p.missing_images == ("kab_000002",)
    fake = FakeAdapter()
    with pytest.raises(runner.RunError, match="privacy"):
        runner.execute(p, fake)
    assert not fake.calls


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (lambda e: write_models(e, model_id="fake-2"), "model_id|модели"),
        (lambda e: write_models(e, params={"max_tokens": 256}), "параметрами"),
    ],
)
def test_results_file_cannot_mix_models_or_params(
    env: dict[str, Any], change: Callable[[dict[str, Any]], None], match: str
) -> None:
    runner.execute(plan(env), FakeAdapter())
    change(env)
    with pytest.raises(runner.RunError, match=match):
        plan(env)


# ---------------------------------------------------------------- бюджет


def test_budget_over_limit_needs_confirmation(env: dict[str, Any]) -> None:
    write_models(env, est_usd_per_request=1.0)
    p = plan(env)  # 10 запросов × $1
    fake = FakeAdapter()
    with pytest.raises(runner.RunError, match="--max-usd 10"):
        runner.execute(p, fake)
    assert not fake.calls
    assert runner.execute(p, fake, max_usd=10).sent == 10


def test_cloud_model_without_estimate_blocked(env: dict[str, Any]) -> None:
    write_models(env, est_usd_per_request=None)
    with pytest.raises(runner.RunError, match="est_usd_per_request"):
        runner.execute(plan(env), FakeAdapter())


def test_local_model_without_estimate_runs(env: dict[str, Any]) -> None:
    stats = runner.execute(plan(env, model="fake-local"), FakeAdapter())
    assert stats.sent == 10


# ---------------------------------------------------------------- схема


def test_run_record_needs_response_or_error() -> None:
    base = {
        "image_id": "kab_000001",
        "template_id": "signs.read_kk",
        "question_lang": "kk",
        "model_key": "m",
        "model_id": "m-1",
        "prompt_version": "p1",
        "prompt_status": "draft",
        "params": {},
        "created_at": datetime.now(UTC),
    }
    RunRecord.model_validate(base | {"raw_response": "ok"})
    RunRecord.model_validate(base | {"raw_response": None, "error": "timeout"})
    with pytest.raises(ValueError, match="либо"):
        RunRecord.model_validate(base | {"raw_response": None})
    with pytest.raises(ValueError, match="либо"):
        RunRecord.model_validate(base | {"raw_response": "ok", "error": "timeout"})
    with pytest.raises(ValueError, match="часовым поясом"):
        RunRecord.model_validate(
            base | {"raw_response": "ok", "created_at": datetime(2026, 11, 23)}
        )


def test_cli_run_unknown_model_exits_1() -> None:
    from typer.testing import CliRunner

    from kab.cli import app

    r = CliRunner().invoke(app, ["run", "нет-такой-модели"])
    assert r.exit_code == 1


def test_real_cost_cap_stops_the_run(env: dict[str, Any]) -> None:
    class Pricey:
        def complete(self, request: VisionRequest) -> Completion:
            return Completion(text="ok", latency_s=0.1, usage={"cost": 0.02}, finish_reason="stop")

    write_models(env, est_usd_per_request=0.001)  # оценка занижена: $0.01 на весь прогон
    stats = runner.execute(plan(env), Pricey(), max_usd=0.05)
    assert stats.stopped and "потрачено" in stats.stopped  # защита по факту срабатывает
    assert stats.sent == 3 and stats.spent_usd == pytest.approx(0.06)
    assert results(env)[0].finish_reason == "stop"


# ---------------------------------------------------------------- приватность и замок


def test_unreviewed_photo_blocks_execute(env: dict[str, Any]) -> None:
    # mistakes 32: фото вернули из исключённых, размытие никто не проверял
    ids = sorted({a["image_id"] for a in ANNOTATIONS})
    write_privacy(env["privacy_path"], ids[1:], unreviewed=ids[:1])
    p = plan(env)
    assert p.unreviewed_images == (ids[0],)
    assert "Размытие не проверено: 1 фото" in runner.format_plan(p)
    fake = FakeAdapter()
    with pytest.raises(runner.RunError, match="privacy-review"):
        runner.execute(p, fake)
    assert not fake.calls


def test_no_privacy_file_means_nothing_is_reviewed(env: dict[str, Any]) -> None:
    env["privacy_path"].unlink()
    assert len(plan(env).unreviewed_images) == len({a["image_id"] for a in ANNOTATIONS})


def lock_of(env: dict[str, Any]) -> Path:
    return runner.lock_path(env["results_dir"] / "fake-cloud" / "p1.jsonl")


def test_second_run_on_the_same_file_is_refused(env: dict[str, Any]) -> None:
    # mistakes 36: два прогона gemini писали в один файл и дублировали ответы
    lock = lock_of(env)
    lock.parent.mkdir(parents=True)
    lock.write_text(json.dumps({"pid": 4242, "started_at": "2026-11-25T03:00"}), encoding="utf-8")
    fake = FakeAdapter()
    with pytest.raises(runner.RunError, match="pid 4242"):
        runner.execute(plan(env), fake)
    assert not fake.calls and lock.exists()  # чужой замок не трогаем


def test_stale_lock_is_taken_over(env: dict[str, Any]) -> None:
    lock = lock_of(env)
    lock.parent.mkdir(parents=True)
    lock.write_text("{}", encoding="utf-8")
    old = lock.stat().st_mtime - runner.LOCK_STALE_S - 60
    os.utime(lock, (old, old))
    assert runner.execute(plan(env), FakeAdapter(), now=fixed_now).sent == 10
    assert not lock.exists()


def test_lock_is_held_during_the_run_and_removed_after(env: dict[str, Any]) -> None:
    seen: list[bool] = []
    runner.execute(plan(env), FakeAdapter(), on_record=lambda _: seen.append(lock_of(env).exists()))
    assert seen and all(seen) and not lock_of(env).exists()


def test_lock_is_removed_when_the_run_fails(env: dict[str, Any]) -> None:
    class Todo:
        def complete(self, request: VisionRequest) -> Completion:
            raise NotImplementedError("Задача 3.2")

    with pytest.raises(NotImplementedError):
        runner.execute(plan(env), Todo())
    assert not lock_of(env).exists()
