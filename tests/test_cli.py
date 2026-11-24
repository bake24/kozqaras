from __future__ import annotations

import pytest
from typer.testing import CliRunner

from kab.cli import app

runner = CliRunner()


def test_help_lists_commands() -> None:
    r = runner.invoke(app, ["--help"])
    assert r.exit_code == 0
    for cmd in ("doctor", "audit", "privacy", "validate", "split", "run"):
        assert cmd in r.output


def test_doctor_runs() -> None:
    r = runner.invoke(app, ["doctor"])
    assert r.exit_code in (0, 1), r.output
    assert "Python" in r.output


def test_intake_requires_capture() -> None:
    # Проверка аргументов идёт до чтения data/inbox: ничего не трогает.
    r = runner.invoke(app, ["intake", "-p", "F01", "--city", "Almaty"])
    assert r.exit_code == 2
    assert "--capture" in r.output


def test_unimplemented_task_exits_2() -> None:
    # Незаконченная задача (NotImplementedError с номером) даёт код 2. Через _call, а не
    # через команду: все команды уже настоящие и трогали бы data/ (split сделан 24 ноября).
    import typer

    from kab.cli import _call

    def todo() -> None:
        raise NotImplementedError("Задача 9.9: пример")

    with pytest.raises(typer.Exit) as e:
        _call(todo)
    assert e.value.exit_code == 2
