# Brain MRI: dementia

**Question.** Does classical image enhancement help a frozen VLM recognise dementia on brain MRI?
**Answer.** Not shown. What looked better on the 66 people used to choose gave no gain on 100 other people, in any of four models.

The [later nine-slice comparisons](mri-screen.md) tested 26 techniques against the original MRI on small development subsets.
The results below describe the earlier 66-person selection and 100-person internal check.

## Data

[OASIS-1](https://doi.org/10.1162/jocn.2007.19.9.1498), people aged 60 or older with a dementia rating (CDR) and slices in the Kaggle release:
166 people, 85 without dementia (CDR 0) and 81 with (CDR 0.5 or more; 58 of them very mild).

| Group | People | Without / with dementia | Used for |
|---|---|---|---|
| Choose | 66 | 34 / 32 | compare techniques |
| Test | 100 | 51 / 49 | the final comparison |

The split is by person, so no one is in both groups. MedGemma 1.5 4B gets one slice at a time and this question:

> Does this brain MRI show signs of dementia? Answer only: Demented or Non-demented

## 1. First test: the slices as they are stored

Three slices per person; the majority of the three answers decides. 12 techniques were compared on the 66 people, and the best of each family
(plus the brain mask alone) went to the 100 test people.

| 100 test people | Balanced accuracy | Dementia found | No dementia, correct |
|---|---|---|---|
| Original | 50.0 % | 0 of 49 | 51 of 51 |
| Histogram equalization | 50.0 % | 0 of 49 | 51 of 51 |
| Brain mask | 50.0 % | 0 of 49 | 51 of 51 |
| Brain mask + histogram equalization | 50.0 % | 0 of 49 | 51 of 51 |
| Median filter | 51.0 % | 1 of 49 | 51 of 51 |

MedGemma said "Non-demented" to almost everyone, with or without enhancement. 50 % is guessing.
Tables: [66 people](../results/dementia/first_test/dev/summary.md), [100 people](../results/dementia/first_test/test/summary.md).

## 2. Cleaned images and a score instead of a word

Maybe the slices were the problem: they are stored lying on their side and squeezed. So we cleaned them ([dementia/prepare.py](../dementia/prepare.py)):

1. **Correct:** stretch to the right shape (× 1.25) and turn upright.
2. **Prepare:** choose the same three brain levels in everyone, keep only the brain, same brightness, same crop. This is the prepared baseline for the filter comparisons.
3. **Enhance:** one of the versions below.

| Version | Enhancement |
|---|---|
| A | prepared baseline, no extra filter |
| B | bilateral filter (σ = 1.5 pixels, 0.10 grey level) |
| C | brightness window (2nd percentile → 0, 90th → 0.85) |
| **D** | bilateral + window: **the main test, fixed beforehand** |
| E | histogram equalization inside the brain |
| F | bilateral + CLAHE (8 × 8 tiles, clip limit 2) |
| G | bilateral + window + small dark details made darker (black-hat) |

Because the word is almost always "Non-demented", we read the model's **score**: how likely "Demented" is compared with "Non-demented", averaged
over both orders of the two labels and over the three slices. AUROC asks: do people with dementia get higher scores?

**On the 66 people**, the prepared baseline scored 0.551.

| Version | Change in AUROC [95 %] | Corrected p |
|---|---|---|
| F, bilateral + CLAHE | +0.078 [−0.01, +0.18] | 0.18 |
| G, bilateral + window + darker details | +0.065 [−0.01, +0.14] | 0.18 |
| B, bilateral | +0.037 [−0.04, +0.11] | 0.86 |
| C, window | +0.004 [−0.07, +0.07] | 0.92 |
| **D, main test** | −0.006 [−0.08, +0.07] | 0.86 |
| E, histogram equalization | −0.020 [−0.10, +0.06] | 0.58 |

**On the 100 test people** the gains were gone:

![AUROC on the 66 people and on the 100 test people](img/dementia_choose_test.png)

In every group the enhanced versions scored below the prepared baseline, but all 95 % ranges of the change include zero, so this can be chance. The "MRI prompt"
gives MedGemma the role of a specialist and names the enhancement. We had tried 27 setups on the same 66 people; the best of many always looks
better than it is.

**Three more frozen models**, each with the technique that was best for it on the 66 people:

| Model | Technique | AUROC, 100 people | Change [95 %] |
|---|---|---|---|
| MedGemma 1.5 4B | bilateral + CLAHE | 0.564 → 0.539 | −0.025 [−0.08, +0.03] |
| Qwen2.5-VL 3B | bilateral | 0.609 → 0.610 | +0.001 [−0.09, +0.09] |
| OpenCLIP ViT-B/32 | bilateral | 0.527 → 0.537 | +0.010 [−0.04, +0.06] |
| BiomedCLIP | bilateral + window + darker details | 0.521 → 0.557 | +0.036 [−0.03, +0.10] |

The main test, bilateral + window, helped none of them either. Tables: [66 people](../results/dementia/choose_66.csv),
[models](../results/dementia/test_100_models.csv), [prompts and nine slices](../results/dementia/test_100_setups.csv).

## 3. Is there anything to see in the scans?

**The images did get clearer.** The bilateral filter raised contrast-to-noise from 12.5 to 17.4 ([table](../results/dementia/image_quality.csv)). The models did not use it.

**The scans hold a signal.** Two pixel counts without any AI ([dementia/measure.py](../dementia/measure.py), [table](../results/dementia/measurements.csv)):

| AUROC | 66 people, used to choose | 100 test people | Corrected p |
|---|---|---|---|
| Dark fraction: dark pixels in the brain | 0.788 | **0.665** [0.55, 0.77] | 0.007 |
| Ventricular ratio: dark areas in the centre | 0.785 | **0.643** [0.53, 0.75] | 0.013 |

MedGemma's score in the first test was 0.580 on the same 100 people. The lead of the dark fraction (+0.085 [−0.06, +0.23]) is not proven.

**It grows over time.** On [OASIS-2](https://doi.org/10.1162/jocn.2009.21407) (150 people, 373 visits) we compared 64 people with dementia and 72 without; 14 whose status changed were left out:

| Growth per year, points of the brain area | Without dementia | With dementia | AUROC | Corrected p |
|---|---|---|---|---|
| Dark fraction | +0.35 | +0.75 | 0.638 | 0.013 |
| Ventricular ratio | +0.20 | +0.83 | 0.630 | 0.013 |

This is a link, not a diagnosis. People with dementia were followed for a shorter time, and follow-up time alone separates the groups better (0.74). Many
OASIS-2 people are also in OASIS-1, so this is not an independent group. [Table](../results/dementia/oasis2_change_over_time.csv).

## Other attempts

All on the 66 people (classifier: 166 people, cross-validated). None gave a proven gain. [Table](../results/dementia/other_attempts.csv).

| Attempt | AUROC before → after |
|---|---|
| 9 slices in one question | 0.551 → 0.656 (p = 0.14; 0.594 on the 100 test people) |
| 9 slices, bilateral + CLAHE | 0.656 → 0.667 (0.520 on the 100 test people) |
| Trained classifier on MedGemma's image features, with enhancement | 0.679 → 0.679 |
| Brain measurements written in the prompt | 0.551 → 0.487 |
| 7 slices in one question | 0.623 → 0.550 |
| 3 slices in one question | 0.623 → 0.517 |
| MRI specialist prompt | 0.551 → 0.420 |

The code for the classifier, the measurements in the prompt and the 3 and 7 slices is only in our private development repository.

## Limits

- 100 people are few: a small effect is still possible. "Not shown" does not mean "no effect".
- The 100 test people were also in the first test, so everything after it is an internal check, not a fresh test.
- Most cases are very mild, and a few 2D slices show less than the whole scan. Why enhancement did not help was not tested.
- The two measurements count dark pixels. They are not a medical measurement of fluid.

## Run it

You need the data and, for the scores, a Linux computer with an NVIDIA card (4 GB or more). Everything per person stays in `cache/` and `data/`, which git ignores.
**Please do not commit participant IDs, per-person results or participant images.**

```bash
./scripts/download_oasis.sh    # OASIS-1 table and slices (Kaggle), about 1.2 GB
```

**First test**, with Ollama as in the README:

```bash
uv run python -m scripts.run_dementia --split dev
uv run python -m scripts.run_dementia --split test --conditions original hist_eq median_smooth brain_mask_only brain_hist_eq
```

We ran it with `--backend llama_server`, which is faster on a small card (start the server as below).

**Cleaned images.** Ollama does not give word probabilities in the way we need them, so the score comes from the llama-server that Ollama installs:

```bash
uv run python -m scripts.run_dementia_cleaned prepare                # images and measurements, no graphics card needed
./scripts/start_llama_server.sh                                      # in a second terminal; needs `ollama pull medgemma1.5:4b`
uv run python -m scripts.run_dementia_cleaned score medgemma short   # 66 people, then the chosen versions on the 100
uv run python -m scripts.run_dementia_cleaned score medgemma mri     # MRI prompt, three slices
uv run python -m scripts.run_dementia_cleaned evaluate               # tables in results/dementia/
```

- **Nine slices:** restart the server with `LLAMA_CTX=2816 ./scripts/start_llama_server.sh`, then `score medgemma mri9`.
- **Qwen2.5-VL 3B:** download `Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf` and `mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf` from `ggml-org/Qwen2.5-VL-3B-Instruct-GGUF`
  (version 5037fcf163dd), start llama-server with the same options as in the script on port 11436, then `score qwen`.
- **OpenCLIP and BiomedCLIP:** `uv run --with torch==2.16.0 --with open_clip_torch --with transformers python -m scripts.run_dementia_cleaned score openclip` (or `biomedclip`).
- **OASIS-2:** register on the [OASIS website](https://sites.wustl.edu/oasisbrains/), put the two raw archives and the table where [scripts/run_oasis2.py](../scripts/run_oasis2.py) says,
  then `uv run python -m scripts.run_oasis2 measure 1`, `measure 2` and `evaluate`.

Before we tidied the code for this repository, the results above were made with the longer version in our private development repository. On artificial scans, with a stand-in for the
model, both versions give identical images, questions, choices and tables. The tidied version was not run again on the real scans.
