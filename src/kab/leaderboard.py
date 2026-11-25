"""Таблица лидеров для репозитория. Задача 4.11.

Источник один: файл results/stats/<p>_<lang>_test__<модели>.json от `kab stats --split test`.
Цифры не пересчитываются, только переносятся: таблица в README совпадает со stats.
Строится только по test: по правилам проекта главная таблица считается на тестовой части.
Пишется results/leaderboard.md (повторный запуск перезаписывает его теми же цифрами).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from kab import paths
from kab.config import load_models
from kab.storage import write_text_atomic


class LeaderboardError(ValueError):
    pass


def _pct(e: dict[str, Any] | None, ci: bool = True) -> str:
    if not e or e.get("value") is None:
        return "–"
    v = f"{100 * e['value']:.0f}%"
    return f"{v} [{100 * e['lo']:.0f}, {100 * e['hi']:.0f}]" if ci else v


def _how(model_key: str) -> str:
    cfg = {m.key: m for m in load_models().models}.get(model_key)
    if cfg is None:
        return "–"
    if cfg.base_url and "127.0.0.1" in cfg.base_url:
        return "local, llama.cpp"
    return "API, OpenRouter" if "openrouter" in (cfg.base_url or "") else cfg.adapter.value


def render(stats: dict[str, Any]) -> str:
    if stats.get("split") != "test":
        raise LeaderboardError("Таблица лидеров строится только по test: kab stats --split test")
    rows = sorted(stats["rows"], key=lambda r: -r["total"]["value"])
    ids = stats.get("model_ids", {})
    lines = [
        "| # | Model | Exact model ID | Run | Accuracy [95% CI] | Kazakh text | Russian text"
        " | Kazakh letters | Hallucination ↓ | Over-refusal ↓ |",
        "| ---: | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for i, r in enumerate(rows, 1):
        k = r["model_key"]
        lines.append(
            f"| {i} | {k} | `{', '.join(ids.get(k, ['–']))}` | {_how(k)} | {_pct(r['total'])}"
            f" | {_pct(r.get('kk'))} | {_pct(r.get('ru'))} | {_pct(r.get('kazakh_letters'))}"
            f" | {_pct(r.get('hallucination'))} | {_pct(r.get('over_refusal'))} |"
        )
    n = rows[0]["total"]["n"] if rows else 0
    pairs = []
    for p in stats.get("paired_accuracy", []):
        pval = "< 0.001" if p["p"] < 0.001 else f"{p['p']:.3f}"
        pairs.append(
            f"| {p['a']} − {p['b']} | {100 * p['diff']:+.1f}"
            f" [{100 * p['lo']:+.1f}, {100 * p['hi']:+.1f}] | {pval} |"
        )
    date = str(stats.get("created_at", ""))[:10]
    out = [
        "# Leaderboard",
        "",
        f"Test split `{stats.get('split_version')}`, prompt `{stats['prompt_version']}`,"
        f" question language `{stats['question_lang']}`: {n} items per model"
        + (
            " (answerable questions, each asked in Kazakh and in Russian)."
            if stats["question_lang"] == "all"
            else " (answerable questions)."
        )
        + f" Computed {date}.",
        "",
        *lines,
        "",
        "Accuracy: exact match with one of the accepted answers after normalization, on"
        " answerable questions. Kazakh text / Russian text: accuracy where the expected answer"
        " is Kazakh / Russian text. Kazakh letters: share of Kazakh-specific letters"
        " (ә ғ қ ң ө ұ ү һ і) reproduced correctly. Hallucination: answered a question that"
        " has no answer in the photo. Over-refusal: refused although the answer is in the photo.",
        "",
        f"95% intervals: bootstrap over `{stats.get('resample_unit')}`,"
        f" {stats.get('n_boot')} resamples, seed {stats.get('seed')}.",
        "",
    ]
    if pairs:
        out += [
            "Paired difference in accuracy, percentage points:",
            "",
            "| Pair | Difference [95% CI] | p |",
            "| --- | --- | --- |",
            *pairs,
            "",
        ]
    out += [
        f"Scoring `{stats.get('scoring_version')}`, annotations sha256"
        f" `{str(stats.get('annotations_sha256', ''))[:12]}`, split sha256"
        f" `{str(stats.get('splits_sha256', ''))[:12]}`.",
        "",
    ]
    return "\n".join(out)


def build(stats_path: Path, out: Path = paths.RESULTS / "leaderboard.md") -> Path:
    if not stats_path.is_file():
        raise LeaderboardError(f"Нет файла {stats_path}")
    write_text_atomic(out, render(json.loads(stats_path.read_text(encoding="utf-8"))))
    return out
