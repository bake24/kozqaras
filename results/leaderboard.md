# Leaderboard

Test split `s1`, prompt `p2`, question language `all`: 380 items per model (answerable questions, each asked in Kazakh and in Russian). Computed 2026-11-25.

| # | Model | Exact model ID | Run | Accuracy [95% CI] | Kazakh text | Russian text | Kazakh letters | Hallucination ↓ | Over-refusal ↓ |
| ---: | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | gpt-6.2-sol | `openai/gpt-6.2-sol` | API, OpenRouter | 85% [79, 90] | 79% [65, 90] | 84% [73, 93] | 75% [57, 89] | 38% [20, 56] | 1% [0, 2] |
| 2 | gemini-4-carbon | `google/gemini-4-carbon` | API, OpenRouter | 78% [72, 84] | 73% [59, 86] | 71% [57, 83] | 73% [53, 88] | 30% [13, 50] | 7% [4, 10] |
| 3 | qwen3-vl-4b-q8 | `Qwen/Qwen3-VL-4B-Instruct-GGUF@1cd86af/Qwen3VL-4B-Instruct-Q8_0.gguf` | local, llama.cpp | 55% [49, 62] | 36% [24, 49] | 37% [25, 49] | 64% [46, 78] | 84% [70, 96] | 0% [0, 1] |
| 4 | qolda-4b-q8 | `issai/Qolda_GGUF@d59a178/Qolda-Q8_0.gguf` | local, llama.cpp | 39% [32, 46] | 11% [2, 20] | 23% [12, 34] | 38% [24, 54] | 92% [85, 98] | 1% [0, 3] |

Accuracy: exact match with one of the accepted answers after normalization, on answerable questions. Kazakh text / Russian text: accuracy where the expected answer is Kazakh / Russian text. Kazakh letters: share of Kazakh-specific letters (ә ғ қ ң ө ұ ү һ і) reproduced correctly. Hallucination: answered a question that has no answer in the photo. Over-refusal: refused although the answer is in the photo.

95% intervals: bootstrap over `group_id`, 1000 resamples, seed 0.

Paired difference in accuracy, percentage points:

| Pair | Difference [95% CI] | p |
| --- | --- | --- |
| gpt-6.2-sol − gemini-4-carbon | +6.6 [+2.6, +10.6] | 0.002 |
| gpt-6.2-sol − qwen3-vl-4b-q8 | +30.0 [+23.0, +36.4] | < 0.001 |
| gpt-6.2-sol − qolda-4b-q8 | +45.5 [+37.9, +52.8] | < 0.001 |
| gemini-4-carbon − qwen3-vl-4b-q8 | +23.4 [+16.0, +30.6] | < 0.001 |
| gemini-4-carbon − qolda-4b-q8 | +38.9 [+31.1, +46.2] | < 0.001 |
| qwen3-vl-4b-q8 − qolda-4b-q8 | +15.5 [+9.4, +22.1] | < 0.001 |

Scoring `m2`, annotations sha256 `5ad4da292433`, split sha256 `7ffe87b170dc`.
