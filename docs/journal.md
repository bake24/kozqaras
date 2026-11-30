# Journal

A few lines after each session: date, what I did, what I decided and why, the numbers I got,
what comes next. The report, the SOP and my interview answers will be written from this file.
Code is written with Claude Code; where Claude did a piece of work, the entry says so.
Mistakes and inaccuracies are logged separately, in a private file.
The entries from 2026-11-10 to 2026-11-23 were drafted by Claude from the session history at my request.

Template:

```
## YYYY-MM-DD · task N.N
Did:
Decided and why:
Numbers:
Next:
```

---

## 2026-11-10 · plan check, tasks 0.2 and 0.3
Did: wrote the project plan (benchmark v0 by Nov 29, v1 by Dec 13, fine-tuned model by Jan 10, phone tests by Jan 19). Checked it against sources and made six changes. Set up the repo skeleton with uv, ruff, pytest, pre-commit, CI and a `kab doctor` command.
Decided and why: I can't call this "the first Kazakh benchmark", because ISSAI released Qolda and OCRBench-Kazakh in March 2026. The angle is real photos from Kazakhstan taken the way a blind person would take them, everyday tasks, small offline models. Model list updated to Qwen3-VL, Gemma 4 and Qolda, plus plain OCR as a baseline. The test split gets frozen before any fine-tuning. Main publishing path is GitHub, HuggingFace and a Zenodo DOI, since arXiv now needs a personal endorsement. Claude writes code, I write the report text and conclusions.
Numbers: 41 tests passing on an empty project.
Next: look at the photos we already have.

## 2026-11-11 · tasks 1.1, 1.2 and photo intake
Did: built `kab audit` (manifest with stable IDs, sha256, EXIF, perceptual hash groups, transfer method) and `kab intake`, which is now the only way a photo gets into data/raw. Renamed the first 92 photos into the standard name format. Moved the repo out of OneDrive to C:\dev\kaz-assist-bench.
Decided and why: all 92 photos came through WhatsApp as 1200x1600 JPEGs with no EXIF at all, and a test photo that went through Canva also lost its EXIF. So photos have to be sent as originals only (WhatsApp "Document", Telegram "File"). Times in WhatsApp file names are when the photo arrived on my phone in New York, not when it was taken, so they're stored as received time with a `wa` tag. Claude goes into the benchmark only through a Console API key, a Claude subscription doesn't count. My RTX 5060 8 GB is for debugging and 2B models; final numbers run in the cloud. Everything gets published by Dec 1, including the dataset. Smart App Control blocks .exe wrappers, so all commands run as `uv run python -m kab`.
Numbers: 92 photos, F01 44 and F02 48, no near-duplicates at a phash threshold of 8 bits out of 64.
Next: question templates and the annotation format.

## 2026-11-12 · tasks 2.1 and 2.9, sorting page for 1.3
Did: Claude wrote 18 question templates in kk/ru/en, the annotation guide and `kab validate`. Then a local sorting page (`kab sort`, 127.0.0.1:8765) so I can set category, capture type, "same object as" and exclusions with the keyboard. Checked that the OneDrive copy of the 92 photos matches data/raw by sha256.
Decided and why: one annotation row is one photo and one question. A bilingual sign gets two rows (read_kk and read_ru), so the kk and ru quotas are counted in questions, not photos. Added `template_id` to the schema so "questions only from templates" can actually be checked, and `target_lang=cyr` for words that are identical in Kazakh and Russian (Парацетамол, Орбита), so they don't blur the kk vs ru comparison. Capture type is set per batch at intake and fixed by hand. Food in packaging goes to packages, a sign with a readable floor or flat number goes to signs. I wanted an "infrastructure" category for stairs, ramps and doors; we held off for now and marked those photos with a separate exclusion reason so they're easy to bring back.
Numbers: 112 tests, then 126 after the sorting page. The validator caught all 6 planted errors in a broken test file (Latin i instead of Kazakh і, price in words, unknown photo, rewritten question, target_lang=kz, broken JSON).
Next: get originals from the photographers.

## 2026-11-16 · new originals, sorting 1.3, tool 2.3
Did: took in the originals with EXIF. First 120 photos (kab_000093 to 212), then the full set of 370 from two iPhones. The old 92 WhatsApp copies stayed in data/raw but were retired in the manifest. Claude made a draft sort from 400 px previews, I went through all of it on the sorting page. Claude built the annotation page (`kab annotate`, 127.0.0.1:8766) that checks each row with the validator before saving.
Decided and why: added three categories, `payment` (terminal screens, Kaspi QR, parcel lockers), `access` (ramps, steps, tactile paving, crossings) and `devices` (screens and labels on appliances, vending machines), each with 4 templates. Added a `yes_no` question type for access; it has to be asked where the answer is "no" too, otherwise a model that always says yes scores 100%. In the report this is recognizing accessibility features, not navigation. 15 pictures of banknotes and terminals turned out to be images downloaded from the internet (small, no EXIF, one from a Redmi in 2020), so they stay out: we don't own the rights, and models have probably seen them already. 2 photos with no EXIF were also left out.
Numbers: 370 originals (F01 iPhone 17 Pro Max 192, F02 iPhone 16 Pro 178). After sorting 256 photos in use in 237 groups: signs 70, access 44, packages 42, prices 31, devices 30, payment 23, transport 16, money 0. Of the 92 old copies, 45 were replaced by an original and 47 weren't in the new set. 152 tests.
Next: annotate all 256 photos, then find a second annotator.

## 2026-11-17 · task 2.5, first pass
Did: annotated all 256 photos myself as A01. Validation passes.
Decided and why: the plan still needs a second annotator on 15% of the photos (task 2.6). Agreement between two people is the only way to show the answers are unambiguous. The second person works blind to my answers and writes to a separate file. The banknotes I remembered adding were the internet images from Nov 16, so money had to be shot again for real.
Numbers: 289 rows on 256 photos, 0 validation errors.
Next: reshoot money and payment, find the second annotator.

## 2026-11-21 · new batch and finishing annotation v0
Did: took in 41 new originals (F01 24, F02 17): coins, banknotes, metro and street. Sorted them (7 excluded, 34 kept) and annotated them. Fixed the coin rows myself.
Decided and why: 18 photos taken on an iPhone Air today were photos of a monitor showing those same internet images (file names were visible on screen). Not taken: the rights are still not ours, and there's no real object in the frame. The heads side of a coin (coat of arms, year, no value) is marked "cannot be determined"; the value was coming from the other photo of the same coin, which breaks the rule of not adding anything that isn't visible.
Numbers: 290 photos in use, 330 annotation rows. Questions with a Kazakh target 74, Russian 67 (goal is at least 120 each). "Cannot be determined" 12%. money went from 0 to 16 photos.
Next: metrics, since nothing can be scored without them.

## 2026-11-21 · task 3.5, metrics
Did: Claude wrote scoring.py: 7 normalization rules, each with a test, and scoring for a single row (accuracy, ANLS, CER, Kazakh letter accuracy, refusal, hallucination). Then we cleaned up the answer variants in the annotation file.
Decided and why: normalization ignores case, punctuation and spacing, and "16 500 тг", "16500 тенге", "16 500 ₸" all count as one answer. "к" instead of "қ" and a Latin i instead of "і" stay errors, because that's exactly what the benchmark measures. Claude first wanted to cut all variants that were a different sign or price on the same photo. I pushed back because those signs really are on the photo and some are the same size. The rule we settled on: a variant is either another spelling of the same answer or another text of the same size when there is no single largest one. A fragment of the main answer, or a spelling with a swapped Kazakh letter, is never a variant.
Numbers: 233 tests. All 330 main answers score as correct against themselves. Removed 24 fragment variants and 1 letter swap (Момышулы) from 21 rows, with a backup of the file saved first. 70 rows left for me to check by eye.
Next: decide how to pay for model runs.

## 2026-11-22 · budget and API keys
Did: worked out what model runs will cost and where to get credits.
Decided and why: I'll cover $20 to 30 myself. Free credit programs won't come through before v0. The free Gemini tier is out for our photos because under its terms the data can be used to improve Google's products.
Numbers: none yet.
Next: keys and the runner.

## 2026-11-23 · task 3.1, runner (code)
Did: Claude wrote `kab run`. Without `--execute` it only prints a plan; with it, it sends requests and appends one line per answer. Rerunning skips finished rows, failed rows get sent again.
Decided and why: models come from OpenRouter, since I already have an account and a balance there. Paid endpoints only, with the provider pinned, `data_collection: deny` and `zdr: true`. `:free` models are never used for our photos because they train on what you send. DeepSeek V3/R1 can't take images, so they're out. A draft prompt never sees the test split; without a frozen split only a pilot of up to 30 photos is allowed, and those photos go to train later. There's a $5 cap per run on both the estimate and the real cost reported by the provider. I don't need to check all 70 variant rows, only the ones where a model actually gets credit for a variant.
Numbers: pilot plan of 30 photos, 33 rows, 66 requests (kk and ru questions).
Next: privacy, because models only get to see the cleaned photos.

## 2026-11-23 · task 1.6, privacy
Did: Claude wrote `kab privacy`: data/raw to data/work, all metadata stripped, HEIC converted to sRGB JPEG, faces (YuNet) and license plates (YOLOv9) blurred. Plus a review page (`kab privacy-review`, 127.0.0.1:8767). I went through all 290 photos on it.
Decided and why: the models and the published dataset see exactly the same frames. The face threshold is set low on purpose: missing a real face is worse than an extra blur, and I remove false boxes by hand. If a box covers text the question needs, I turn it off.
Numbers: 290 photos written, 0 with metadata, 121 exclusions listed with a reason. Detectors found 543 faces and 130 plates on 197 photos. After my review 185 faces and 30 plates are still blurred, 358 faces and 100 plates were turned off, and I added 1 box by hand.
Next: adapters.

## 2026-11-23 · task 3.2, adapters
Did: Claude wrote one adapter for OpenAI-compatible APIs (OpenRouter, vLLM, llama-server), tested against a fake HTTP server. Five models in models.yaml. Sent one test photo (kab_000255, a door) to each of them.
Decided and why: v0 uses gpt-6.2-sol and gemini-4-carbon. gpt-6.2-astra is about four times more expensive, so it stays out for now. Reasoning can't be turned off for GPT-6.2 or Gemini 4, so it's set to low with a max_tokens of 4096, and GPT-6.2 takes no temperature. That breaks the "temperature 0 for everyone" rule and has to go in the report. OpenRouter wouldn't route to the direct OpenAI and Google AI Studio providers under our data rules, so GPT goes through Azure and Gemini through Google Vertex, at the same price. ChatGPT Plus and Claude Max don't help here: they're chat subscriptions, not API access.
Numbers: the first try failed with 401 because the key wasn't loading from .env; after I fixed it all 5 models answered. GPT-6.2 used about 28.8k input tokens on a 4284x5712 photo ($0.072 for sol, $0.29 for astra), Gemini about 1.1k ($0.0024), Qwen3-VL 16.2k, Gemma 336. The test calls before task 3.3 cost about $0.47 in total.
Next: image size, because at this price GPT alone would eat the budget.

## 2026-11-23 · task 3.3, parameters
Did: every model now gets the photo scaled down to 2048 px on the long side. Smaller photos are sent byte for byte. data/work still keeps the full frames. The size is in models.yaml and saved in the parameters of every result line.
Decided and why: the plan said to send the image as is. At full size GPT-6.2 would cost about $48 for one pass, which is more than my whole budget. 2048 px means every model gets the same input, it's close to what blind-assistance apps send, and small text is still readable. The report has to say that models saw a downscaled photo.
Numbers: gpt-6.2-sol went from 28.8k to 3.7k tokens per photo ($0.072 to $0.0095), Qwen3-VL from 16.2k to 3.1k, Gemini stayed at about 1.1k. 302 tests.
Next: the pilot run.

## 2026-11-23 · task 3.1, pilot run
Did: ran the pilot on gpt-6.2-sol and gemini-4-carbon, 30 photos and 66 requests each, then ran it again to check that nothing gets sent twice.
Decided and why: the pilot uses the draft prompt p1 and there's no split yet, so these 30 photos have to go into train when the split is frozen.
Numbers: 0 errors out of 132. sol cost $0.62 ($0.0094 per request, about 3.76k input tokens, no reasoning tokens). gemini cost $0.18 ($0.0027 per request, about 1.18k tokens, one answer took 52 s). The rerun reported "done 66, to send 0" for both. One full pass of 660 requests comes to about $6.2 for sol and $1.8 for gemini.
Next: score the pilot.

## 2026-11-23 · task 3.5, scoring the pilot
Did: Claude added `kab score`. It reads the raw answers and the annotations and writes results/<model>/p1.scores.jsonl and a .csv I can open in Excel, then prints a table by language and category. Recomputing costs nothing. Started a separate log of every mistake and inaccuracy, ours and Claude's.
Decided and why: the table shows plain shares with no confidence intervals; intervals are task 3.6. Each scored line stores the annotation file hash and a scoring version, so it's always clear which annotations a number came from.
Numbers: exact match on answerable rows, sol 74% (43/58) and gemini 53% (31/58). Kazakh letters 94% (30/32) for both. Gemini refused 4 answerable questions, sol 0. sol made up 1 answer out of 8 photos with no answer, gemini 0. A variant got credit in only one row (kab_000160). 311 tests.
Next: check the table by hand against the CSV, check 6 suspicious annotation rows (kab_000283, 000135, 000380, 000391, 000353, 000465), then the prompt (3.4). About 60 more photos are needed, mostly with Kazakh and Russian text.

## 2026-11-23 · task 3.4, prompt p2
Did: wrote prompt p2 and ran it on the same 30 pilot photos as p1 for gpt-6.2-sol and gemini-4-carbon. Rescored p1 on the current annotations so both versions are compared on the same file.
Decided and why: p2 asks for one short answer, the text exactly as written with no translation, one item when several fit, digits for numbers, and only yes/no for "is there" questions. These were the failure types in the p1 pilot: Gemini listed every sign and price, and both models translated a Kazakh product name when the question was in Russian. p1 stays as it was, any change of wording is a new version.
Numbers: on the same annotations sol went from 72% to 83% (6 rows fixed, 1 broken), gemini from 53% to 79% (15 fixed, 0 broken). Cost $0.64 and $0.18, no API errors.
Next: look at the rows that are still wrong.

## 2026-11-23 · scoring rule 8 and pilot annotation fixes
Did: added normalization rule 8, so "999 ₸/кг", "999 тг/кг" and "999/кг" count as "999". Fixed two pilot annotation rows, deleted three, added three cases to the annotation guide, rescored p1 and p2. Committed and pushed to a private GitHub repo.
Decided and why: rule 8 only fires with a slash, so "500 мл" on a package stays a volume. kab_000353 asks about text on the screen, and "ПРИЕМ ПЛАТЕЖЕЙ" is on the terminal housing, so the answer now comes from the screen. Field labels like "Наименование:" are not part of a product name (kab_000135). A "name on the package" question doesn't fit a shelf full of different products, so I deleted those rows (kab_000283, 000373, 000401); the photos stay and can get another question.
Numbers: 330 to 327 annotation rows, Kazakh rows 74 to 72. Pilot after the fixes, p1 to p2: sol 81% to 100%, gemini 57% to 91%. These numbers are inflated because I fixed the annotations after seeing the model answers. The pilot photos go to train, only test numbers go into the report.
Next: native speaker checks the Kazakh text of p2, then freeze it. Check the other 40 packages.name rows against the new rule. Reshoot about 60 photos with Kazakh and Russian text.

## 2026-11-23 · task 3.6, confidence intervals
Did: Claude wrote stats.py and `kab stats`. It prints the main report table (overall, Kazakh, Russian, the Kazakh minus Russian gap, hallucination, over-refusal) with 95% intervals, plus a paired comparison between models, and saves it with the seed and versions to results/stats/. Also went through the 40 "name on the package" rows to find shelf photos, without changing anything.
Decided and why: resampling is by group_id, not by row, because shots of the same scene and the two question languages for one photo aren't independent. The gap and the paired difference are computed inside the same resample so they get their own interval. The command refuses to compare models scored on different annotation versions. A share of exactly 0% or 100% gets a zero width interval with this method, which has to be said in the report.
Numbers: 1000 resamples, seed 0. Pilot p1: sol 81% [67%, 94%], gemini 57% [41%, 76%], sol minus gemini +24% [+10%, +38%]. The pilot numbers are inflated for the reasons in the previous entry. 19 of the 40 packages.name rows look like shelves with no main product. 335 tests.
Next: I decide which shelf rows to delete. Then Qolda and the Claude adapter, so v0 has 4 models.

## 2026-11-23 · ISSAI data and Qolda running locally
Did: checked what ISSAI (Nazarbayev University) has published: 80 datasets and 40 models on HuggingFace. Ran Qolda locally through llama.cpp in Docker, on the same 30 pilot photos with p1 and p2, and on ISSAI's own OCRBench-Kazakh.
Decided and why: the training data behind Qolda is not public, so there is nothing to pull in for training. OCRBench-Kazakh stays an external check only, never training data. ISSAI published a GGUF build of Qolda with the vision part, so it runs in llama.cpp. Windows blocks the llama.cpp .exe, so the server runs in Docker. I use Q8_0, which is close to full precision; BF16 doesn't fit in 8 GB. The server needs one slot and no RAM prompt cache: with the defaults it ran out of memory and 4 of 66 answers changed on a repeat. With the fix a repeat matched 66 of 66.
Numbers: Qolda on the pilot, p2: 33% (20/60), it made up an answer on 5 of 6 photos with no answer. On OCRBench-Kazakh: 37.4% by the OCRBench rule against 49.89 published by ISSAI. Word reading alone 47.2%, charts 16.9%. ISSAI hasn't said how they scored the charts, so I can't confirm the setup matches theirs.
Next: decide if qolda-4b-q8 replaces the BF16 Qolda in v0. Check the IEEE Access paper for their scoring rule.

## 2026-11-24 · Full-precision Qolda on the laptop
Did: downloaded ISSAI's F16 build of Qolda (8 GB) and ran it locally with 22 of 36 layers on the GPU and the rest in RAM. Ran it on the same 30 pilot photos with p1 and p2, and on all of OCRBench-Kazakh.
Decided and why: I had said the full model needs the cloud. That was wrong: it only doesn't fit in VRAM as a whole, and llama.cpp can split it. F16 is about 3 times slower (8 s a request), so it's a reference, not the working model. Since the Q8 and F16 numbers match, Q8 stands in for the full Qolda.
Numbers: pilot answers identical word for word in 124 of 132. Accuracy p1 28% vs 28%, p2 35% vs 33%, p = 0.72. OCRBench-Kazakh 37.2% F16 vs 37.4% Q8, so quantization doesn't explain the gap to ISSAI's 49.89. Also fixed kab stats: a new model set overwrote the old table; the file name now includes the models.
Next: decide whether qolda-4b-q8 goes into v0 in place of qolda-4b. Find ISSAI's OCRBench scoring rule.

## 2026-11-24 · p2 frozen, Qwen3-VL-4B running locally (task 3.7)
Did: froze p2 after a native speaker checked the Kazakh text. Ran Qwen3-VL-4B on the laptop the same way as Qolda: Qwen's own Q8_0 GGUF in llama.cpp in Docker. Checked 5 photos by eye, then the pilot with p1 and p2, then a repeat. Then ran both small models on all 327 annotation rows with p2.
Decided and why: the plan had Qwen on a rented GPU with vLLM. Running it locally is free, and both small models now share the engine and the quantization, so Qolda vs Qwen is a cleaner comparison. Cloud models wait until annotation is finished, since sol is estimated at $5.88 and that's over the $5 limit.
Numbers: pilot p2: Qwen 63%, Qolda 33%, gemini 85%, sol 100% (sol and gemini inflated: the pilot annotations were corrected after seeing their answers). Repeat matched 66 of 66. Full run, preliminary, no split yet: Qwen 57% [51, 63], Qolda 38% [33, 44], paired gap 19 points, p < 0.001. Both make up an answer on most unanswerable photos (72% and 81%).
Next: finish annotation, top up the small models, run sol and gemini on the full set once the cost is approved, then freeze the split (4.6, 4.7).

## 2026-11-24 · Split frozen (tasks 4.6, 4.7)
Did: wrote the split and the leak check. Groups, not photos, go to test 60%, train 30% and dev 10%, balanced inside each category and text language. Photos that were in the pilot always go to train, and photos from blind users go to test. Ran it on a scratch file first, then froze it.
Decided and why: the dry run caught kab_000184. A blind user took it, but it was in the pilot I tuned the prompt on, so it can't be in test. I put it in train and wrote the decision down in the code; 3 of the 4 blind-user photos stay in test. Running the split again only adds new groups, so tomorrow's photos can join without moving anything.
Numbers: version s1, 298 groups: test 178, train 93, dev 27 (187, 114 and 27 photos). Test has 51 Kazakh and 47 Russian text rows. No leaks. sha256 7ffe87b170dce0024cf2a73c155f74bd711f7a20f48fea97cb8de683f9df2621.
Next: after the cloud run, the main table on the test part only. New photos: annotate, then kab split again.

## 2026-11-25 · All four v0 models on the test part
Did: ran GPT-6.2 sol and Gemini 4 carbon on all 380 annotation rows with the frozen p2, scored all four models and built the main table on the test part only. Picked 50 random test errors from the best model and from the best small one for the error analysis, and built an offline package for the second annotator.
Decided and why: the table only uses test photos, so nothing it reports was used to tune the prompt or the scoring rules. The error page hides which model gave the answer, so the error type doesn't depend on the name. The second annotator works remotely, so they get blurred copies and a page that runs without internet, and never see the first answers.
Numbers: test, 376 rows per model: sol 85% [78, 90], gemini 77% [71, 84], Qwen3-VL-4B 55% [48, 61], Qolda 38% [31, 45]; every pair differs at p < 0.001. Cost: sol $6.68, gemini $3.17. About $1.10 of the gemini cost was a duplicate run: the previous session's run was still alive when I resumed it.
Next: label the 97 errors by type, get the second annotation back, top up tomorrow's photos with kab split.

## 2026-11-25 · Error labels and second annotation (tasks 3.9, 2.6, 2.7)
Did: labeled all 47 test errors of sol and 50 sampled errors of Qwen3-VL-4B by type (A01). A02 reviewed these labels and changed 8. A02 did the second annotation of a 15% sample, 50 photos and 57 questions, without seeing my answers. Most round-1 disagreements were packages with several fitting names on one photo, so we added a rule: for package names, prices, item names and device brands every fitting readable answer is a variant. I re-checked 108 questions under it, A02 re-annotated the sample, and all scores were recomputed for free from the stored answers.
Decided and why: the rule only covers packages, prices and brands; for read questions the largest text stays the answer, because there "read the largest text" has one answer. kab_000382 (a variant added under the rule) and kab_000201 (re-read: the label says Алель, not Асель) changed after I had seen model answers during error labeling; I kept them because the photos support them, and the report says so. A02 had seen model answers for 4 of the 50 sample photos.
Numbers: agreement round 1 88% [77, 94], kappa 0.57; round 2 98% [91, 100], kappa 1.00. Test: sol 85% [79, 90], gemini 78% [72, 84], Qwen 55% [49, 62], Qolda 39% [32, 46]; sol − gemini +6.6 [+2.6, +10.6], p = 0.002.
Next: privacy review, consents, publication.

## 2026-11-25 · Ready to publish v0 (tasks 1.9, 4.9, 4.10, 4.11)
Did: a second person checked privacy on all 328 published photos. Both photographers gave consent for CC BY 4.0. Added the MIT license for the code and rewrote the author email in git history to the GitHub noreply address before the repo goes public. Created the dataset repo Bake24/kozqaras on Hugging Face. At my request Claude drafted the README, the dataset card texts and the interpretation part of the error analysis (4.2); I review them before publishing.
Decided and why: banknotes and coins stay in the dataset: Art. 8(2) of the Kazakhstan copyright law says money is not a copyright object (I read the WIPO Lex text; the counterfeiting article of the Criminal Code was not checked). MIT over Apache 2.0, since a patent clause does nothing for a benchmark.
Numbers: release v0: 328 photos, 380 questions (train 114/131, validation 27/34, test 187/215).
Next: upload to the private HF repo, look at it, then make both public.

## 2026-11-25 · task 4.4, numbers for the essay (preliminary, 328 photos)
1. On 328 everyday photos from Almaty taken the way a blind person takes them, the best cloud model (GPT-6.2 sol) answers 85% [79, 90] of test questions correctly, and the best small open model (Qwen3-VL-4B) 55% [49, 62].
2. The Kazakh model Qolda (4B) gets 39% [32, 46] and reads Kazakh text correctly in 11% [2, 20] of cases, against 79% [65, 90] for GPT-6.2 sol.
3. When there is nothing to read in the photo, small models still give an answer 84–92% of the time, and the best cloud model 38% [20, 56]: for a blind user this is the most dangerous error, because there is no way to check it.

## 2026-11-30 · Question-language table in kab stats
kab stats now prints accuracy on the same answerable questions asked in Kazakh and in Russian, with a paired bootstrap difference over group_id (question_lang_accuracy in the stats file).
Test, p2: sol −1.6 [−4.8, +1.6], gemini 0.0 [−4.2, +4.1], qwen −13.2 [−19.5, −6.7], qolda −3.2 [−8.0, +1.1]; 190 pairs per model.
Points match the earlier one-off script; interval bounds moved by 0.1–0.4 points (mistakes 40). The paper's Table 5 and the 4.2 draft now use the kab numbers.
Tests: 4 new, 410 pass.
