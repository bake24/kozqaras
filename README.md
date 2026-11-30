# Kozqaras

How well do vision-language models read everyday Kazakh text in photos taken the way a
blind person takes them? And can a small model that runs offline on a phone close the gap?

Kozqaras v0 is 328 photos from Almaty with 380 questions in Kazakh and Russian: signs,
price tags, packages, coins, transport, payment screens, accessibility and devices. The
photographers followed a protocol: one shot, no retakes, without looking at the screen. Each question has the answer
written exactly as it appears in the photo, or no answer when the photo does not show it.

- Paper: [docs/report/paper/main.pdf](docs/report/paper/main.pdf) (source: `main.tex`, builds with pdflatex)
- Dataset: [Bake24/kozqaras](https://huggingface.co/datasets/Bake24/kozqaras) on Hugging Face (CC BY 4.0)
- Results: [results/leaderboard.md](results/leaderboard.md)
- Reproduce every number without calling a model: [docs/reproduce.md](docs/reproduce.md)

Status: v0, November 2026. The fine-tuned small model and phone tests come later.

## Results (v0, test split)

Test split: 187 photos, 215 questions. Each answerable question is asked in Kazakh and in
Russian, 380 items per model. Prompt `p2`, frozen before the test run.

| Model | Run | Accuracy [95% CI] | Kazakh text | Russian text | Hallucination ↓ |
| --- | --- | --- | --- | --- | --- |
| gpt-6.2-sol | API, OpenRouter | 85% [79, 90] | 79% [65, 90] | 84% [73, 93] | 38% [20, 56] |
| gemini-4-carbon | API, OpenRouter | 78% [72, 84] | 73% [59, 86] | 71% [57, 83] | 30% [13, 50] |
| qwen3-vl-4b-q8 | local, llama.cpp | 55% [49, 62] | 36% [24, 49] | 37% [25, 49] | 84% [70, 96] |
| qolda-4b-q8 | local, llama.cpp | 39% [32, 46] | 11% [2, 20] | 23% [12, 34] | 92% [85, 98] |

- **Accuracy** is exact match with one of the accepted answers after normalization, on answerable questions.
- **Kazakh text** and **Russian text** are accuracy where the expected answer is text in that language.
- **Hallucination** is the share of questions with no answer in the photo that the model answered anyway.

Intervals come from a bootstrap over photo groups. The full table lists exact model IDs,
Kazakh letter accuracy, over-refusal and paired differences:
[results/leaderboard.md](results/leaderboard.md).

## How it works

1. **Intake.** Photos enter `data/raw/` only through `kab intake`, which copies them and
   checks their sha256. Then `kab audit` builds the manifest: ids, EXIF, groups of
   near-duplicate photos.
2. **Privacy.** `kab privacy` re-encodes each photo without metadata and blurs faces
   (YuNet) and licence plates (YOLOv9). A person checks every photo with `kab privacy-review`.
3. **Annotation.** `kab annotate` asks one question per photo from fixed templates
   ([configs/question_templates.yaml](configs/question_templates.yaml)), following the
   [annotation guide](docs/annotation_guide.md). `kab validate` checks every row. A second
   annotator labels 15% of photos (`kab second-pack`, `kab second-agree`).
4. **Split.** `kab split` freezes train/dev/test by photo group, so photos of one object
   never end up in two parts. `kab check-leaks` is run before any training.
5. **Runs.** `kab run` sends photos to a model through an adapter and stores every raw
   answer with the exact model ID, provider, prompt version, parameters and seed. It
   shows a plan first and stops above $5 without confirmation.
6. **Scoring.** `kab score`, `kab stats` and `kab leaderboard` recompute everything from
   raw answers for free. Every normalization rule is listed in
   [src/kab/scoring.py](src/kab/scoring.py) and has a test.
7. **Release.** `kab release` builds the Hugging Face dataset; `kab from-release`
   restores the annotations and split from it byte for byte.

## Quick start

Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/bake24/kozqaras.git
cd kozqaras
uv sync
uv run python -m kab doctor   # check the environment
uv run pytest                 # tests; network and GPU tests are skipped by default
```

On Windows, call the CLI as `uv run python -m kab …`; this also works on Linux and macOS.
To run cloud models you need an OpenRouter key in `.env` (see `.env.example`). To
re-score the stored answers you need nothing but the dataset: see
[docs/reproduce.md](docs/reproduce.md).

## Repository

| Path | Contents |
| --- | --- |
| `src/kab/` | the `kab` CLI: intake, audit, privacy, annotation, split, runs, scoring, release |
| `configs/` | `models.yaml` (exact model IDs and how they ran), question templates, prompts |
| `results/` | raw model answers, scores, stats, error labels, annotation agreement |
| `docs/` | annotation guide, capture protocol, reproduction guide, journal |
| `tests/` | tests for every normalization and metric rule |
| `data/` | photos and manifests, local only, never committed |

## Limitations

- One city, two photographers, two iPhones. 324 of 328 photos were taken by sighted
  people imitating how a blind person shoots, not by blind users.
- Small: on the test split, a single model's accuracy has a 95% interval of about ±6
  points, and subgroups are much wider.
- One main annotator. Agreement on a 15% sample is 98% [91, 100] after a rule change that
  came out of the first round (88% [77, 94]). See the dataset card.
- Exact match counts some correct answers in an unusual format as wrong.
- Cloud model answers can change over time under the same model ID. The answers behind
  these results are stored in `results/`.

## License

Code: [MIT](LICENSE). Photos and annotations: CC BY 4.0 (see the dataset card).
