# How to reproduce

The repository includes every raw model answer (`results/<model>/<prompt>.jsonl`).
You can rebuild every score and table from those answers and the public dataset
without calling any model. This costs nothing and takes about a minute.

## Requirements

- Python 3.11+ and [uv](https://docs.astral.sh/uv/)
- The dataset release `v0`: [Bake24/kozqaras](https://huggingface.co/datasets/Bake24/kozqaras)

```bash
git clone https://github.com/bake24/kozqaras.git
cd kozqaras
uv sync
```

On Windows, call the CLI as `uv run python -m kab …` (shown below). It works the
same on Linux and macOS.

## 1. Restore annotations and the frozen split from the dataset

Download the dataset folder (README.md, release.json, train/, validation/, test/) to
`data/release/v0/`, for example:

```bash
uv run --with huggingface_hub hf download Bake24/kozqaras --repo-type dataset --local-dir data/release/v0
```

Then:

```bash
uv run python -m kab from-release data/release/v0
```

This writes `data/manifests/annotations.jsonl` and `data/manifests/splits.json` and
prints their sha256. They should be:

| File | sha256 |
| --- | --- |
| annotations.jsonl | `5ad4da292433e87a1dcba2fb9a70eadf1d707612589cb119fabe71cf55be17a6` |
| splits.json | `7ffe87b170dce0024cf2a73c155f74bd711f7a20f48fea97cb8de683f9df2621` |

These are the same hashes recorded in every score and table file in `results/`.
The command never overwrites existing files.

## 2. Re-score the raw answers

```bash
uv run python -m kab score gpt-6.2-sol gemini-4-carbon qwen3-vl-4b-q8 qolda-4b-q8 --prompt p2
```

This rebuilds `results/<model>/p2.scores.jsonl` and `.scores.csv`. `git diff` should
show no changes. The normalization rules are listed in the docstring of
`src/kab/scoring.py` (scoring version `m2`), and each rule has a test in
`tests/test_scoring.py`.

## 3. Main table with 95% intervals (test split only)

```bash
uv run python -m kab stats gpt-6.2-sol gemini-4-carbon qwen3-vl-4b-q8 qolda-4b-q8 --prompt p2 --split test
uv run python -m kab leaderboard results/stats/p2_all_test__gpt-6.2-sol+gemini-4-carbon+qwen3-vl-4b-q8+qolda-4b-q8.json
```

The bootstrap resamples photo groups (`group_id`), 1000 times with seed 0, so the
intervals are identical on every run. Only `created_at` in the stats file changes.
The same command also prints accuracy by the language of the question: the same answerable
questions asked in Kazakh and in Russian, with the paired difference (`question_lang_accuracy`
in the stats file).

## 4. Tests

```bash
uv run pytest
```

Tests that need the network or a GPU are marked and skipped by default.

## Exact models

`configs/models.yaml` lists every model with its exact ID and how it was run:

- Cloud models were called through OpenRouter with a pinned provider and no fallbacks,
  at temperature 0 where the model accepts it. Any deviation is noted in the config.
- Open models ran locally in llama.cpp (Docker image pinned by digest), using GGUF
  Q8_0 weights at a pinned Hugging Face revision.

Every raw answer in `results/` stores the exact model ID, the provider that answered,
the prompt version, the request parameters (including the seed), token usage and a
timestamp.

## What is not reproducible from public data in v0

- Re-running the models needs the prompt-ready images and the privacy records the
  runner checks. In v0 those inputs come from the authors' private pipeline, so
  re-running from the public release is not supported yet. It is planned for v1.
- Cloud model answers can change over time even with the same model ID. The answers
  used in the paper are the ones stored in `results/`.
