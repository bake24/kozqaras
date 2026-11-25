"""Задача 4.11: таблица лидеров переносит цифры из stats без пересчёта, только по test."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from kab import leaderboard


def est(v: float, lo: float, hi: float, n: int = 10) -> dict[str, Any]:
    return {"value": v, "lo": lo, "hi": hi, "n": n}


def stats(split: str = "test") -> dict[str, Any]:
    return {
        "created_at": "2026-11-24T19:35:48-05:00",
        "prompt_version": "p2",
        "question_lang": "all",
        "split": split,
        "split_version": "s1",
        "splits_sha256": "a" * 64,
        "annotations_sha256": "b" * 64,
        "scoring_version": "m2",
        "n_boot": 1000,
        "seed": 0,
        "resample_unit": "group_id",
        "model_ids": {"qwen3-vl-4b-q8": ["Qwen/x@1"], "gpt-6.2-sol": ["openai/gpt-6.2-sol"]},
        "rows": [
            {"model_key": "qwen3-vl-4b-q8", "total": est(0.55, 0.48, 0.61, 376), "kk": None},
            {
                "model_key": "gpt-6.2-sol",
                "total": est(0.846, 0.785, 0.896, 376),
                "kk": est(0.77, 0.64, 0.89),
                "hallucination": est(0.43, 0.25, 0.6),
            },
        ],
        "paired_accuracy": [
            {
                "a": "gpt-6.2-sol",
                "b": "qwen3-vl-4b-q8",
                "diff": 0.3,
                "lo": 0.23,
                "hi": 0.37,
                "p": 0.0,
            }
        ],
    }


def test_sorted_by_accuracy_with_ids_and_intervals() -> None:
    md = leaderboard.render(stats())
    lines = [x for x in md.splitlines() if x.startswith("| 1 ") or x.startswith("| 2 ")]
    assert (
        "gpt-6.2-sol" in lines[0] and "85% [78, 90]" in lines[0] and "API, OpenRouter" in lines[0]
    )
    assert "qwen3-vl-4b-q8" in lines[1] and "local, llama.cpp" in lines[1] and "| – |" in lines[1]
    assert "+30.0 [+23.0, +37.0] | < 0.001" in md
    assert "376 items per model" in md and "`m2`" in md


def test_only_test_split(tmp_path: Path) -> None:
    with pytest.raises(leaderboard.LeaderboardError, match="test"):
        leaderboard.render(stats("all"))
    f = tmp_path / "s.json"
    f.write_text(json.dumps(stats()), encoding="utf-8")
    out = leaderboard.build(f, tmp_path / "leaderboard.md")
    assert out.read_text(encoding="utf-8").startswith("# Leaderboard")
