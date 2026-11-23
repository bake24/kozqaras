"""Критерий задачи 0.2: git не видит ни одного фото и ни одного секрета."""

from __future__ import annotations

import shutil
import subprocess

import pytest

from kab.paths import ROOT

pytestmark = pytest.mark.skipif(
    shutil.which("git") is None or not (ROOT / ".git").exists(), reason="не git-репозиторий"
)


@pytest.mark.parametrize(
    "path",
    [
        "data/raw/IMG_0001.HEIC",
        "data/work/kab_000001.jpg",
        "data/manifests/annotations.jsonl",
        "somewhere/else/photo.JPG",
        "photo.jpeg",
        ".env",
        "mobile/model-q4_k_m.gguf",
        "train/adapter.safetensors",
        "CLAUDE.md",  # личные и служебные заметки не публикуются (решение 23 ноября)
        ".claude/settings.json",
        "docs/PLAN.md",
        "docs/handoff.md",
        "docs/journal.md",
        "docs/mistakes.md",
    ],
)
def test_sensitive_paths_are_ignored(path: str) -> None:
    r = subprocess.run(["git", "check-ignore", "-q", "--no-index", path], cwd=ROOT, check=False)
    assert r.returncode == 0, f"{path} НЕ в .gitignore"


@pytest.mark.parametrize("path", [".env.example", "configs/models.yaml", "results/x/p1.jsonl"])
def test_project_files_are_not_ignored(path: str) -> None:
    r = subprocess.run(["git", "check-ignore", "-q", "--no-index", path], cwd=ROOT, check=False)
    assert r.returncode == 1, f"{path} ошибочно игнорируется"
