"""Точка входа: `uv run kab <команда>`.

Каждая команда соответствует задаче плана. Пока задача не сделана,
команда честно сообщает об этом и выходит с кодом 2.
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any

import typer

from kab import paths
from kab.schemas import Capture, QuestionLang

app = typer.Typer(
    no_args_is_help=True,
    add_completion=False,
    help="kaz-assist-bench: бенчмарк VLM на казахских фото в условиях незрячего пользователя.",
)


@app.callback()
def _setup() -> None:
    # Windows при выводе в файл или пайп берёт cp1252, и кириллица роняет программу.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def _call(fn: Callable[[], object]) -> None:
    try:
        fn()
    except NotImplementedError as e:
        typer.echo(f"[todo] {e}", err=True)
        raise typer.Exit(2) from None


# ---------------------------------------------------------------- doctor


def _git_ignores(rel_path: str) -> bool | None:
    """True/False, или None, если это не git-репозиторий или git не найден."""
    try:
        r = subprocess.run(
            ["git", "check-ignore", "-q", "--no-index", rel_path],
            cwd=paths.ROOT,
            capture_output=True,
            check=False,
        )
    except FileNotFoundError:
        return None
    return {0: True, 1: False}.get(r.returncode)


@app.command()
def doctor() -> None:
    """Проверить окружение: Python, .env, ключи, data/, .gitignore, models.yaml."""
    from kab.config import load_models
    from kab.settings import KNOWN_SECRETS, get_settings

    failed = False

    def line(status: str, what: str, detail: str = "") -> None:
        typer.echo(f"  [{status}] {what}" + (f"  ({detail})" if detail else ""))

    typer.echo(f"kab doctor, корень проекта: {paths.ROOT}")

    ok = sys.version_info >= (3, 11)
    failed |= not ok
    line("ok" if ok else "!!", "Python >= 3.11", platform.python_version())

    env_exists = (paths.ROOT / ".env").is_file()
    line("ok" if env_exists else "--", ".env", "" if env_exists else "скопируй .env.example")
    s = get_settings()
    for name in KNOWN_SECRETS:
        line("ok" if s.get(name) else "--", name, "задан" if s.get(name) else "не задан")

    for d in (paths.RAW, paths.WORK, paths.MANIFESTS):
        line("ok" if d.is_dir() else "--", f"{d.relative_to(paths.ROOT).as_posix()}/")
    if paths.RAW.is_dir():
        n = sum(1 for p in paths.RAW.rglob("*") if p.suffix.lower() in paths.IMAGE_SUFFIXES)
        line("ok" if n else "--", "фото в data/raw/", str(n))

    for probe in ("data/raw/probe.jpg", ".env", "photo.HEIC"):
        ignored = _git_ignores(probe)
        if ignored is None:
            line("--", f"git игнорирует {probe}", "не git-репозиторий")
        else:
            failed |= not ignored
            line("ok" if ignored else "!!", f"git игнорирует {probe}")

    try:
        models = load_models()
        no_id = [m.key for m in models.models if not m.model_id]
        line("ok", "configs/models.yaml", f"{len(models.models)} моделей")
        if no_id:
            line("--", "model_id не записан", ", ".join(no_id))
    except Exception as e:
        failed = True
        line("!!", "configs/models.yaml", str(e).splitlines()[0])

    if failed:
        typer.echo("Есть ошибки [!!].")
        raise typer.Exit(1)
    typer.echo("Критичных проблем нет. [--] = ещё не настроено.")


# ---------------------------------------------------------------- этапы плана


@app.command()
def intake(
    source: Annotated[Path, typer.Argument(help="Папка с присланными фото")] = paths.INBOX,
    photographer: Annotated[str, typer.Option("--photographer", "-p", help="Код: F01, F02")] = "",
    city: Annotated[str, typer.Option(help="Город съёмки, например Almaty")] = "",
    name_tz: Annotated[
        str, typer.Option(help="Пояс телефона, на который пришли фото (время в именах WhatsApp)")
    ] = "America/New_York",
    capture: Annotated[
        Capture | None,
        typer.Option(help="Как снята партия: clean (глядя на экран), blind_like, real_user"),
    ] = None,
    keep: Annotated[bool, typer.Option("--keep", help="Не переносить исходники в архив")] = False,
) -> None:
    """Принять фото в data/raw/ под единым именем. Единственный способ добавить фото."""
    from kab.intake import intake as run_intake

    if not photographer or not city or capture is None:
        typer.echo("Нужны --photographer F01, --city Almaty, --capture blind_like", err=True)
        raise typer.Exit(2)
    files = sorted(
        p for p in source.iterdir() if p.is_file() and p.suffix.lower() in paths.IMAGE_SUFFIXES
    )
    archive = None if keep else paths.ARCHIVE / "inbox"
    result = run_intake(files, photographer, city, name_tz, archive_dir=archive, capture=capture)
    typer.echo(result.text())
    typer.echo("Дальше: uv run python -m kab audit")


@app.command()
def audit() -> None:
    """1.1-1.2: манифест, дубликаты, group_id. Повторный запуск безопасен."""
    from kab.audit import run_audit

    summary = run_audit()
    typer.echo(f"Записано: {paths.MANIFEST_CSV.relative_to(paths.ROOT).as_posix()}")
    typer.echo(summary.text())


@app.command()
def sort(
    port: Annotated[int, typer.Option(help="Порт страницы на этом компьютере")] = 8765,
    no_open: Annotated[bool, typer.Option("--no-open", help="Не открывать браузер")] = False,
) -> None:
    """1.3: страница для сортировки фото. Работает только на этом компьютере."""
    import webbrowser

    from kab.sorting import make_server

    if not paths.MANIFEST_CSV.is_file():
        typer.echo("Манифеста нет: сначала uv run python -m kab audit", err=True)
        raise typer.Exit(1)
    server = make_server(port=port)
    typer.echo(f"Страница сортировки: {server.url}")
    typer.echo("Каждый выбор сразу пишется в manifest.csv. Остановить: Ctrl+C.")
    if not no_open:
        webbrowser.open(server.url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    typer.echo("Дальше: uv run python -m kab audit (пересчитает группы и покажет сводку)")


@app.command()
def annotate(
    annotator: Annotated[str, typer.Option("--annotator", "-a", help="Код разметчика: A01")] = "",
    second: Annotated[
        bool, typer.Option("--second", help="Вторая разметка 15% (annotations_second.jsonl)")
    ] = False,
    port: Annotated[int, typer.Option(help="Порт страницы на этом компьютере")] = 8766,
    no_open: Annotated[bool, typer.Option("--no-open", help="Не открывать браузер")] = False,
    template: Annotated[
        list[str] | None,
        typer.Option("--template", "-t", help="Только размеченные вопросы этого шаблона"),
    ] = None,
) -> None:
    """2.3: страница разметки. Работает только на этом компьютере."""
    import webbrowser

    from kab.annotating import make_server

    if not paths.MANIFEST_CSV.is_file():
        typer.echo("Манифеста нет: сначала uv run python -m kab audit", err=True)
        raise typer.Exit(1)
    try:
        server = make_server(annotator, second=second, port=port, only=template)
    except ValueError as e:
        typer.echo(f"{e}. Пример: uv run python -m kab annotate --annotator A01", err=True)
        raise typer.Exit(2) from None
    typer.echo(f"Страница разметки ({server.out.name}, {annotator}): {server.url}")
    typer.echo("Каждая строка проверяется и сразу пишется в файл. Остановить: Ctrl+C.")
    if not no_open:
        webbrowser.open(server.url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    typer.echo("Дальше: uv run python -m kab validate")


@app.command()
def privacy(
    check: Annotated[
        bool, typer.Option("--check", help="Только проверить data/work/, ничего не писать")
    ] = False,
) -> None:
    """1.6: data/raw -> data/work: без метаданных, лица и номера размыты."""
    from kab.privacy import active_rows, check_work, run_privacy

    if not paths.MANIFEST_CSV.is_file():
        typer.echo("Манифеста нет: сначала uv run python -m kab audit", err=True)
        raise typer.Exit(1)
    if check:
        problems = check_work(paths.WORK, [r.image_id for r in active_rows()])
        for line in problems:
            typer.echo(f"  {line}")
        typer.echo("Проблем нет." if not problems else f"Проблем: {len(problems)}")
        raise typer.Exit(1 if problems else 0)

    def progress(n: int, total: int, image_id: str) -> None:
        if n % 25 == 0 or n == total:
            typer.echo(f"  {n}/{total} {image_id}")

    summary = run_privacy(on_progress=progress)
    typer.echo(summary.text())
    typer.echo("Дальше: uv run python -m kab privacy-review (проверить каждое фото глазами)")
    if summary.problems:
        raise typer.Exit(1)


@app.command("second-pack")
def second_pack(
    annotator: Annotated[str, typer.Option("--annotator", "-a", help="Код второго: A02")],
) -> None:
    """2.6: офлайн-пакет второй разметки (15% фото, размытые копии) -> data/second/*.zip."""
    from kab import second

    try:
        archive = second.build_package(annotator)
        images, _ = second.ensure_sample()
    except second.SecondError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1) from None
    typer.echo(f"Фото в выборке: {len(images)} (data/manifests/second_sample.json)")
    typer.echo(f"Пакет: {archive}")
    typer.echo("Отправь архив второму разметчику лично, не в публичный сервис.")
    typer.echo(f"Его файл ответов: uv run python -m kab second-import second_{annotator}.json")


@app.command("second-import")
def second_import(
    answers_file: Annotated[Path, typer.Argument(help="Файл second_<код>.json от разметчика")],
) -> None:
    """2.6: проверить и записать ответы второго разметчика в annotations_second.jsonl."""
    from kab import second

    try:
        saved, problems = second.import_answers(answers_file)
    except (second.SecondError, ValueError, OSError) as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1) from None
    typer.echo(f"Записано строк: {saved}")
    for p in problems:
        typer.echo(f"  {p}")
    if problems:
        typer.echo(f"Не записано: {len(problems)} строк с ошибками", err=True)
        raise typer.Exit(1)


@app.command("from-release")
def from_release_cmd(
    release_dir: Annotated[Path, typer.Argument(help="Папка выгрузки (скачанный датасет)")],
    out: Annotated[Path, typer.Option(help="Куда писать")] = paths.MANIFESTS,
) -> None:
    """4.11: для воспроизведения: выгрузка -> annotations.jsonl и splits.json (без перезаписи)."""
    from kab import release
    from kab.storage import sha256_file

    try:
        written = release.import_release(release_dir, out)
    except (release.ReleaseError, OSError, ValueError, KeyError) as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1) from None
    for f in written:
        if f is not None:
            typer.echo(f"Записано: {f}  sha256 {sha256_file(f)}")


@app.command("leaderboard")
def leaderboard_cmd(
    stats_file: Annotated[Path, typer.Argument(help="results/stats/<p>_<lang>_test__….json")],
) -> None:
    """4.11: таблица лидеров results/leaderboard.md из файла kab stats --split test."""
    from kab import leaderboard

    try:
        out = leaderboard.build(stats_file)
    except (leaderboard.LeaderboardError, KeyError, ValueError) as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1) from None
    typer.echo(f"Записано: {out}")


@app.command("release")
def release_cmd(
    version: Annotated[str, typer.Argument(help="Имя выгрузки: v0")] = "v0",
) -> None:
    """4.10: собрать датасет для Hugging Face в data/release/<версия>/ (только локально)."""
    from kab import release

    try:
        report = release.build_release(version)
    except (release.ReleaseError, OSError, ValueError) as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1) from None
    for part, c in report["counts"].items():  # type: ignore[union-attr]
        typer.echo(f"  {part:10s} фото {c['images']:4d}  вопросов {c['questions']:4d}")
    skipped: dict[str, str] = report["skipped"]  # type: ignore[assignment]
    if skipped:
        typer.echo(f"Не вошло: {len(skipped)}")
        for image_id, why in sorted(skipped.items()):
            typer.echo(f"  {image_id}: {why}")
    typer.echo(f"Выгрузка: {release.RELEASE / version}")
    if report["ready"]:
        typer.echo("Данные готовы к публикации. Ещё вручную:")
    else:
        typer.echo("НЕ ГОТОВО к публикации:")
        for b in report["blockers"]:  # type: ignore[union-attr]
            typer.echo(f"  {b}")
        typer.echo("И вручную:")
    for m in report["manual_checks"]:  # type: ignore[union-attr]
        typer.echo(f"  {m}")
    typer.echo("Ничего не отправлено. Публикация только по явной команде после 4.9.")


@app.command("second-agree")
def second_agree() -> None:
    """2.6: доля совпадений основной и второй разметки -> results/agreement/second_<код>.json."""
    from kab import second

    try:
        written = second.agreement_report()
    except second.SecondError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1) from None
    for annotator, path in written.items():
        r = json.loads(path.read_text(encoding="utf-8"))

        def line(name: str, s: dict[str, Any]) -> str:
            if not s["n"]:
                return f"  {name:16s} нет пар"
            flag = "  НИЖЕ ПОРОГА" if s["below_threshold"] else ""
            return (
                f"  {name:16s} {s['agree']:3d}/{s['n']:<3d} {100 * s['share']:5.1f}% "
                f"[{100 * s['lo']:.0f}, {100 * s['hi']:.0f}]{flag}"
            )

        typer.echo(f"{annotator}: пар {r['pairs']}, порог {100 * r['threshold']:.0f}%")
        typer.echo(line("всего", r["total"]))
        typer.echo(line("строго (1-й)", r["strict_primary"]))
        kappa = r["answerable_kappa"]
        typer.echo(f"  каппа «есть ответ»: {'—' if kappa is None else f'{kappa:.2f}'}")
        typer.echo("По типу вопроса:")
        for k, s in r["by_task_type"].items():
            typer.echo(line(k, s))
        typer.echo("По категории:")
        for k, s in r["by_category"].items():
            typer.echo(line(k, s))
        typer.echo(line("язык ответа", r["target_lang"]))
        typer.echo(line("условия", r["conditions_exact"]))
        if r["missing"]:
            typer.echo(f"Не размечено вторым: {len(r['missing'])}")
        typer.echo(f"Расхождения: {len(r['disagreements'])}, файл {path}")


@app.command("errors")
def errors_cmd(
    models: Annotated[list[str], typer.Argument(help="Ключи моделей (после kab score)")],
    prompt: Annotated[str, typer.Option(help="Версия промпта")] = "p2",
    split: Annotated[str, typer.Option(help="Часть разбиения")] = "test",
    n: Annotated[int, typer.Option("-n", help="Ошибок на модель")] = 50,
    labeler: Annotated[str, typer.Option("--labeler", help="Код размечающего: A01")] = "A01",
    port: Annotated[int, typer.Option(help="Порт страницы на этом компьютере")] = 8768,
    no_open: Annotated[bool, typer.Option("--no-open", help="Не открывать браузер")] = False,
    summary_only: Annotated[
        bool, typer.Option("--summary", help="Только сводка по типам, без страницы")
    ] = False,
    import_file: Annotated[
        Path | None,
        typer.Option("--import", help="Выгрузка страницы (jsonl): записать отличия от --labeler"),
    ] = None,
) -> None:
    """3.9: выборка ошибок из test и страница разметки по типам (модель на странице скрыта)."""
    import webbrowser

    from kab import errors
    from kab.schemas import Split
    from kab.storage import write_json_atomic

    try:
        part = Split(split)
        samples = {}
        for key in models:
            samples[key], created = errors.ensure_sample(key, prompt, part, n)
            state = "выбрано сейчас" if created else "выборка из файла"
            typer.echo(f"{key}: {len(samples[key])} ошибок ({state})")
    except (errors.ErrorsError, ValueError) as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1) from None
    lpaths = {k: errors.labels_file(k, prompt, split) for k in models}
    if import_file is not None:
        try:
            changed = errors.import_review(import_file, samples, lpaths, labeler)
        except (errors.ErrorsError, ValueError, OSError) as e:
            typer.echo(str(e), err=True)
            raise typer.Exit(1) from None
        typer.echo(f"Изменено отметок: {len(changed)} (автор {labeler}); остальные не тронуты")
        return
    if summary_only:
        report = {k: errors.summarize(samples[k], errors.load_labels(lpaths[k])) for k in models}
        for k, s in report.items():
            typer.echo(f"{k}: размечено {s['labeled']} из {s['sampled']}")
            for t, c in s["by_type"].items():  # type: ignore[union-attr]
                if c:
                    typer.echo(f"  {t:18} {c}")
        out = paths.RESULTS / "errors" / f"summary_{prompt}_{split}__{'+'.join(models)}.json"
        write_json_atomic(out, {"prompt_version": prompt, "split": split, "models": report})
        typer.echo(f"Записано: {out}")
        return
    server = errors.make_server(samples, lpaths, labeler, port=port)
    typer.echo(f"Страница разбора ошибок: {server.url}")
    typer.echo("Каждая отметка сразу пишется в results/errors/. Остановить: Ctrl+C.")
    if not no_open:
        webbrowser.open(server.url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


@app.command("privacy-review")
def privacy_review(
    port: Annotated[int, typer.Option(help="Порт страницы на этом компьютере")] = 8767,
    no_open: Annotated[bool, typer.Option("--no-open", help="Не открывать браузер")] = False,
) -> None:
    """1.6: страница ручной проверки размытия. Работает только на этом компьютере."""
    import webbrowser

    from kab.privacy_review import make_server

    if not paths.PRIVACY_JSONL.is_file():
        typer.echo("Рамок ещё нет: сначала uv run python -m kab privacy", err=True)
        raise typer.Exit(1)
    server = make_server(port=port)
    typer.echo(f"Страница проверки: {server.url}")
    typer.echo("Каждое изменение сразу пишется в privacy.jsonl и data/work/. Остановить: Ctrl+C.")
    if not no_open:
        webbrowser.open(server.url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


@app.command()
def validate(
    annotations: Annotated[Path, typer.Option(help="Файл разметки")] = paths.ANNOTATIONS_JSONL,
    second: Annotated[
        Path, typer.Option(help="Вторая разметка 15% фото; если файла нет, пропускается")
    ] = paths.ANNOTATIONS_SECOND_JSONL,
    manifest: Annotated[Path, typer.Option(help="Манифест фото")] = paths.MANIFEST_CSV,
) -> None:
    """2.9: проверить annotations.jsonl. Код выхода 1, если есть ошибки."""
    from kab.validate import validate_annotations

    for path, hint in ((annotations, "разметка ещё не начата"), (manifest, "сначала kab audit")):
        if not path.is_file():
            typer.echo(f"Файл не найден: {path} ({hint})", err=True)
            raise typer.Exit(1)
    report = validate_annotations(annotations, manifest, second=second)
    for error in report.errors:
        typer.echo(error)
    typer.echo(report.text())
    if not report.ok:
        typer.echo(f"Ошибок: {len(report.errors)}. Файл не годен.")
        raise typer.Exit(1)
    typer.echo("Ошибок нет.")


@app.command()
def score(
    models: Annotated[list[str], typer.Argument(help="Ключи моделей из configs/models.yaml")],
    prompt: Annotated[str, typer.Option(help="Версия промпта")] = "p1",
    annotations: Annotated[Path, typer.Option(help="Файл разметки")] = paths.ANNOTATIONS_JSONL,
    by: Annotated[
        list[str] | None,
        typer.Option(
            "--by", help="Разрез таблицы: question_lang, category, task_type, target_lang"
        ),
    ] = None,
) -> None:
    """3.5: оценить ответы моделей -> results/<модель>/<промпт>.scores.jsonl и .csv.

    Пересчёт бесплатный: только сырые ответы и разметка. Доли без интервалов (интервалы — 3.6).
    """
    from kab.scoring import format_table, score_model, summarize

    cuts = by or ["question_lang", "category"]
    bad = sorted(set(cuts) - {"question_lang", "category", "task_type", "target_lang"})
    if bad:
        typer.echo(f"Неизвестный разрез: {bad}", err=True)
        raise typer.Exit(1)
    for key in models:
        try:
            run, out = score_model(
                key, prompt, annotations_path=annotations, results_dir=paths.RESULTS
            )
        except FileNotFoundError as e:
            typer.echo(str(e), err=True)
            raise typer.Exit(1) from None
        typer.echo(f"\n== {key} / {prompt}: оценено {len(run.records)} -> {out}")
        if run.no_answer:
            typer.echo(
                f"   без ответа (только ошибки API): {len(run.no_answer)}, "
                f"например {run.no_answer[0]}"
            )
        if run.not_in_annotations:
            typer.echo(
                f"   ответы на строки, которых нет в разметке: {len(run.not_in_annotations)}, "
                f"например {run.not_in_annotations[0]}"
            )
        typer.echo(format_table("", summarize(run.records)))
        for cut in cuts:
            typer.echo("")
            typer.echo(format_table(cut, summarize(run.records, cut)))
        variants = [r for r in run.records if r.matched_answer]
        if variants:
            typer.echo(
                f"\n   засчитан вариант, а не основной ответ ({len(variants)}), проверить глазами:"
            )
            for r in variants:
                typer.echo(
                    f"   {r.image_id} {r.template_id} {r.question_lang.value}: "
                    f"{r.prediction!r} = вариант {r.matched_answer} "
                    f"{r.answers[r.matched_answer]!r}, "
                    f"основной {r.answers[0]!r}"
                )


@app.command("stats")
def stats_cmd(
    models: Annotated[list[str], typer.Argument(help="Ключи моделей (после kab score)")],
    prompt: Annotated[str, typer.Option(help="Версия промпта")] = "p1",
    question_lang: Annotated[
        str, typer.Option("--question-lang", help="Язык вопроса: kk, ru или all")
    ] = "all",
    n_boot: Annotated[int, typer.Option("--n-boot", help="Повторов бутстрепа")] = 1000,
    seed: Annotated[int, typer.Option(help="Сид бутстрепа")] = 0,
    split: Annotated[
        str, typer.Option(help="Часть разбиения: test (главная таблица), train, dev или all")
    ] = "all",
) -> None:
    """3.6: главная таблица с интервалами 95% и парные сравнения -> results/stats/."""
    from datetime import datetime

    from kab import split as sp
    from kab import stats
    from kab.schemas import ScoreRecord
    from kab.storage import read_jsonl, sha256_file, write_json_atomic

    if question_lang not in ("kk", "ru", "all"):
        typer.echo("--question-lang: kk, ru или all", err=True)
        raise typer.Exit(1)
    if split not in ("test", "train", "dev", "all"):
        typer.echo("--split: test, train, dev или all", err=True)
        raise typer.Exit(1)
    frozen = None
    if split != "all":
        try:
            frozen = sp.load_split(paths.SPLITS_JSON)
        except sp.SplitError as e:
            typer.echo(str(e), err=True)
            raise typer.Exit(1) from None
    unsplit: set[str] = set()
    data: dict[str, list[ScoreRecord]] = {}
    for key in models:
        path = paths.scores_file(key, prompt, paths.RESULTS)
        if not path.is_file():
            typer.echo(f"Нет {path}: сначала kab score {key} --prompt {prompt}", err=True)
            raise typer.Exit(1)
        recs = read_jsonl(path, ScoreRecord)
        recs = [r for r in recs if question_lang in ("all", r.question_lang.value)]
        if frozen is not None:
            unsplit |= {r.image_id for r in recs if sp.part_of_image(frozen, r.image_id) is None}
            recs = [r for r in recs if sp.part_of_image(frozen, r.image_id) == split]
        data[key] = recs
    if any(not v for v in data.values()):
        typer.echo(f"Нет строк для таблицы (часть {split}, язык {question_lang})", err=True)
        raise typer.Exit(1)
    versions = {(r.annotations_sha256, r.scoring_version) for v in data.values() for r in v}
    if len(versions) != 1:
        typer.echo(
            "Оценки сделаны на разной разметке или разных правилах подсчёта: "
            f"{sorted(versions)}. Пересчитай: kab score {' '.join(models)} --prompt {prompt}",
            err=True,
        )
        raise typer.Exit(1)
    kw = {"n_boot": n_boot, "seed": seed}
    rows = [stats.model_row(k, v, **kw) for k, v in data.items()]
    header = ["модель", "всего", "kk", "ru", "разрыв kk−ru", "выдумывание", "лишний отказ"]
    table = [header] + [
        [
            r.model_key,
            r.total.text(),
            r.kk.text(),
            r.ru.text(),
            r.gap_kk_ru.text(),
            r.hallucination.text(),
            r.over_refusal.text(),
        ]
        for r in rows
    ]
    widths = [max(len(t[i]) for t in table) for i in range(len(header))]
    where = "все фото" if frozen is None else f"часть {split} (разбиение {frozen.version})"
    typer.echo(
        f"Промпт {prompt}, язык вопроса {question_lang}, {where}, "
        "интервалы 95%, бутстреп по группам"
    )
    if unsplit:
        typer.echo(
            f"Не в разбиении {len(unsplit)} фото (размечены после заморозки): в таблицу не "
            "вошли, сначала kab split",
            err=True,
        )
    for t in table:
        typer.echo("  ".join(v.ljust(w) for v, w in zip(t, widths, strict=True)).rstrip())
    pairs = []
    keys = list(data)
    for i, a in enumerate(keys):
        for b in keys[i + 1 :]:
            p = stats.compare(data[a], data[b], **kw)
            pairs.append({"a": a, "b": b, **p.__dict__})
            typer.echo(
                f"{a} − {b}: {p.diff:+.0%} [{p.lo:+.0%}, {p.hi:+.0%}], p = {p.p:.3f}, строк {p.n}"
            )
    qlang = []
    if question_lang == "all":
        typer.echo("Язык вопроса, одни и те же вопросы с ответом (kk − ru, пункты):")
        for k, v in data.items():
            g = stats.question_lang_gap(k, v, **kw)
            qlang.append(
                {
                    "model_key": k,
                    "kk": g.kk.__dict__,
                    "ru": g.ru.__dict__,
                    "diff": g.diff.__dict__ if g.diff else None,
                }
            )
            if g.diff is None:
                typer.echo(f"  {k}: нет вопросов на обоих языках")
                continue
            d = g.diff
            typer.echo(
                f"  {k}: kk {g.kk.text()}, ru {g.ru.text()}, "
                f"разница {d.diff * 100:+.1f} [{d.lo * 100:+.1f}, {d.hi * 100:+.1f}], "
                f"p = {d.p:.3f}, пар {d.n}"
            )
    (annotations_sha, scoring_version) = versions.pop()
    out = paths.stats_file(prompt, question_lang, list(models), paths.RESULTS, split)
    write_json_atomic(
        out,
        {
            "created_at": datetime.now().astimezone().isoformat(),
            "prompt_version": prompt,
            "question_lang": question_lang,
            "split": split,
            "split_version": frozen.version if frozen else None,
            "splits_sha256": sha256_file(paths.SPLITS_JSON) if frozen else None,
            "unsplit_images": sorted(unsplit),
            "n_boot": n_boot,
            "seed": seed,
            "alpha": stats.ALPHA,
            "resample_unit": "group_id",
            "annotations_sha256": annotations_sha,
            "scoring_version": scoring_version,
            "model_ids": {k: sorted({r.model_id for r in v}) for k, v in data.items()},
            "rows": [
                {"model_key": r.model_key}
                | {f: getattr(r, f).__dict__ for f in r.__dataclass_fields__ if f != "model_key"}
                for r in rows
            ],
            "paired_accuracy": pairs,
            "question_lang_accuracy": qlang,
        },
    )
    typer.echo(f"Записано: {out}")


@app.command()
def split() -> None:
    """4.6: разбиение и заморозка splits.json; повторный запуск добавляет только новые группы."""
    from kab import split as sp
    from kab.storage import sha256_file

    try:
        inputs = sp.load_inputs()
        manifest, written = sp.freeze_split(paths.SPLITS_JSON, inputs=inputs)
    except sp.SplitError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1) from None
    for line in sp.summary(manifest, inputs):
        typer.echo(line)
    sha = sha256_file(paths.SPLITS_JSON)
    if written:
        typer.echo(f"Записано: {paths.SPLITS_JSON}, версия {manifest.version}")
        typer.echo(f"sha256 {sha} — записать в журнал")
    else:
        typer.echo(f"Новых групп нет, файл не менялся (версия {manifest.version}, sha256 {sha})")
    leaks = sp.find_leaks(manifest, inputs)
    if leaks:
        typer.echo(f"Утечки: {len(leaks)} (kab check-leaks)", err=True)
        raise typer.Exit(1)


@app.command("check-leaks")
def check_leaks() -> None:
    """4.7: проверка утечек между test, train и dev. Код выхода 1, если есть."""
    from kab.split import check_leaks as _check

    leaks = _check(paths.SPLITS_JSON)
    for line in leaks:
        typer.echo(line)
    if leaks:
        typer.echo(f"Утечек: {len(leaks)}. Обучение не запускать.", err=True)
        raise typer.Exit(1)
    typer.echo("Утечек нет.")


@app.command()
def run(
    model: Annotated[str, typer.Argument(help="Ключ модели из configs/models.yaml")],
    prompt: Annotated[str, typer.Option(help="Версия промпта")] = "p1",
    lang: Annotated[
        list[QuestionLang] | None,
        typer.Option("--lang", help="Язык вопроса, можно несколько раз (по умолчанию kk и ru)"),
    ] = None,
    limit: Annotated[
        int | None, typer.Option(help="N фото, поровну из категорий (пилот: 30)")
    ] = None,
    execute: Annotated[bool, typer.Option("--execute", help="Реально отправить запросы")] = False,
    max_usd: Annotated[
        float, typer.Option("--max-usd", help="Лимит оценки стоимости запуска, $")
    ] = 5.0,
) -> None:
    """3.1: прогнать модель. Без --execute только показывает, что будет отправлено."""
    from kab.runner import DEFAULT_LANGS, RunError, run_model

    langs = tuple(lang) if lang else DEFAULT_LANGS

    def go() -> None:
        stats = run_model(
            model, prompt, langs, limit, dry_run=not execute, max_usd=max_usd, echo=typer.echo
        )
        if stats is not None and stats.stopped:
            raise typer.Exit(1)

    try:
        _call(go)
    except (RunError, KeyError, ValueError, FileNotFoundError) as e:
        typer.echo(f"[!!] {e.args[0] if isinstance(e, KeyError) else e}", err=True)
        raise typer.Exit(1) from None


if __name__ == "__main__":
    app()
