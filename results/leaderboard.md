# Leaderboard

Test split `s1`, prompt `p2`, question language `all`: 376 items per model (answerable questions, each asked in Kazakh and in Russian). Computed 2026-11-24.

| # | Model | Exact model ID | Run | Accuracy [95% CI] | Kazakh text | Russian text | Kazakh letters | Hallucination ↓ | Over-refusal ↓ |
| ---: | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | gpt-6.2-sol | `openai/gpt-6.2-sol` | API, OpenRouter | 85% [78, 90] | 77% [64, 89] | 82% [69, 93] | 75% [57, 89] | 43% [25, 60] | 1% [0, 2] |
| 2 | gemini-4-carbon | `google/gemini-4-carbon` | API, OpenRouter | 77% [71, 84] | 71% [58, 85] | 68% [54, 82] | 73% [53, 88] | 30% [13, 48] | 6% [3, 9] |
| 3 | qwen3-vl-4b-q8 | `Qwen/Qwen3-VL-4B-Instruct-GGUF@1cd86af/Qwen3VL-4B-Instruct-Q8_0.gguf` | local, llama.cpp | 55% [48, 61] | 36% [24, 49] | 36% [24, 48] | 64% [46, 78] | 85% [72, 96] | 0% [0, 1] |
| 4 | qolda-4b-q8 | `issai/Qolda_GGUF@d59a178/Qolda-Q8_0.gguf` | local, llama.cpp | 38% [31, 45] | 11% [2, 20] | 22% [11, 33] | 38% [24, 54] | 89% [81, 96] | 1% [0, 2] |

Accuracy: exact match with one of the accepted answers after normalization, on answerable questions. Kazakh text / Russian text: accuracy where the expected answer is Kazakh / Russian text. Kazakh letters: share of Kazakh-specific letters (ә ғ қ ң ө ұ ү һ і) reproduced correctly. Hallucination: answered a question that has no answer in the photo. Over-refusal: refused although the answer is in the photo.

95% intervals: bootstrap over `group_id`, 1000 resamples, seed 0.

Paired difference in accuracy, percentage points:

| Pair | Difference [95% CI] | p |
| --- | --- | --- |
| gpt-6.2-sol − gemini-4-carbon | +7.2 [+3.3, +11.2] | < 0.001 |
| gpt-6.2-sol − qwen3-vl-4b-q8 | +30.1 [+22.8, +37.2] | < 0.001 |
| gpt-6.2-sol − qolda-4b-q8 | +46.3 [+38.6, +54.2] | < 0.001 |
| gemini-4-carbon − qwen3-vl-4b-q8 | +22.9 [+15.1, +30.7] | < 0.001 |
| gemini-4-carbon − qolda-4b-q8 | +39.1 [+30.8, +47.1] | < 0.001 |
| qwen3-vl-4b-q8 − qolda-4b-q8 | +16.2 [+9.2, +23.1] | < 0.001 |

Scoring `m2`, annotations sha256 `e5f2396e3a98`, split sha256 `7ffe87b170dc`.
