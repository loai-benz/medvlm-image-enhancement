# Does image enhancement help MedGemma read nine brain MRI slices?

**The formal Ollama study stopped before clinical scoring.** We separately completed
[exploratory runs with three and ten people](mri-screen.md). These runs did not pass or replace the checks below.

In the latest formal Ollama check, the model returned image tags before “No” on the empty-image control.
The runner rejected the reply and stopped before the clinical pilot. This tells us about response formatting.
It says nothing about dementia classification.

A separate local check reproduced that failure with MedGemma 1.5 4B Q4_K_M, Ollama 0.30.10 and
an RTX 3050 Laptop GPU. The rendered request contained all nine ordered image positions in an
8,192-token context. The square control returned “Yes”. The empty control returned
`<start_of_image>` and `<end_of_image>` before “No”. Both generations stopped normally.
This Ollama check stopped before positional testing. The three-person run used a separate llama-server backend.

The [earlier MRI results](dementia.md) used different inputs and scoring. Their AUROC values belong to that study.

## What changes between comparisons?

We ask a frozen MedGemma 1.5 4B one question per person and image condition.

> Does this brain MRI show signs of dementia? Answer only: Demented or Non-demented

One request contains nine axial T1 slices in order. The reference label comes from the Clinical Dementia Rating
(CDR) at the first visit. We compare CDR 0 with CDR 0.5 or higher in people aged 60 or older.
The model receives no clinical label, file name or patient history.

We match anatomy using a template built without labels from the 66 development scans. Its nine positions
run from 118 to 150 in steps of four. We shift the block for each person and keep it within the available range
of 100–160. The [matching code](../dementia/nine/matching.py) uses upright copies to find positions.
For OASIS-1 the model receives the original decoded JPEG pixels at those positions, including their stored orientation.
Every comparison uses the same nine positions for that person.

| Family | Count | What changes |
|---|---:|---|
| Intensity and contrast | 6 | Contrast stretch, histogram equalization, two gamma values, CLAHE and brain windowing |
| Spatial filters | 4 | Gaussian smoothing, median filtering, unsharp masking and bilateral filtering |
| Brain region | 9 | Apply filters inside the brain, mask the background or dim it |
| Crop | 4 | Crop around the brain alone or combine the crop with a filter |
| MRI preparation | 3 | Correct geometry, then add normalization, then add masking and a 200 mm crop |

The [condition registry](../dementia/nine/conditions.py) fixes the order and settings of all 26 alternatives.
The first 23 adapt the chest X-ray methods to MRI. Each alternative starts from the original.
For the three cumulative preparation steps, we also report the extra change from each preceding step.

## How we would decide whether a change helped

| Group | People | Comparison |
|---|---:|---|
| OASIS-1 development | 66 | Original and 26 alternatives. Select one per family only if the baseline permits it. |
| OASIS-1 internal check | 100 | Original and the five selected techniques. Retain the top two. |
| OASIS-2 follow-up | 33 expected | Original and both finalists, after removing people who may also appear in OASIS-1. |

The primary measure is the paired change in balanced accuracy, in percentage points. An unreadable answer
counts as wrong. We count corrected and lost answers separately and show how many changes came from
readability. A comparison restricted to people with two readable answers is descriptive.

We use 10,000 paired bootstrap samples stratified by label. For each stage we report 95% intervals and
intervals adjusted for the number of techniques compared. Report support for a gain only when the adjusted lower bound exceeds zero.
McNemar tests with Holm adjustment concern ordinary accuracy. The [report code](../dementia/nine/report.py)
keeps these separate from balanced accuracy.

If both initial label tokens are distinct, available and repeatable, we also rank people by the difference
between their two first-token log probabilities and report AUROC. Missing alternatives receive no score.
The [runner](../dementia/nine/run.py) uses the following rules on the 66 originals.

- Pause if seven or more replies are unreadable.
- If neither available 95% lower confidence bound exceeds 0.50, describe the 26 comparisons and stop.
- Rank by balanced accuracy unless either predicted class occurs fewer than five times. In that case use AUROC.
  If the required AUROC is unavailable, stop after the descriptive screen. Keep the ranking measure fixed through selection.
- Break ties in the order of the registry. Keep development, internal and follow-up results separate.

OASIS-2 uses first visits and a single intensity mapping per native volume. Its scans come from the same center
and have different pixel spacing. We treat this as a follow-up. Earlier work examined these cohorts, so the
study is exploratory.

## Reproduce the checks

The following checks use generated test inputs and mocked replies. They need no model or participant files.

```sh
uv sync --frozen
uv run --frozen pytest -q tests/test_nine*.py tests/test_mri_panel.py
uv run --frozen python -m dementia.nine.run --help
```

For the GPU study, use a private Colab runtime and storage covered by your OASIS access.
Keep scans, previews, matching records, individual answers and credentials out of Git.
Transfer just the committed study files from this branch with the following command.

```sh
git archive --format=tar.gz -o /tmp/mri-nine.tar.gz HEAD -- \
  README.md .python-version pyproject.toml uv.lock core dementia medvlm scripts/__init__.py \
  scripts/download_oasis.sh scripts/mri_download.py scripts/oasis_followup.json \
  'tests/test_nine*.py' tests/test_mri_panel.py docs/mri-nine.md
```

Extract the archive into a clean directory on the VM. Install uv and Ollama. Set `MRI_WORK` to a new private,
persistent directory outside the repository. A different source hash needs a fresh run. Use one A100, L4 or T4. The [optional Colab CLI helper](../dementia/nine/gpu.py) tries them in that order. The runner checks the
GPU, driver, model digest, template and prompt. Keep these fixed. Do not reuse replies from older runs.

```sh
umask 077
uv sync --frozen
run_mri_stage() {
    uv run --frozen python -m dementia.nine.run "$1" --work "${MRI_WORK:?Set a private checkpoint directory}"
}
run_mri_stage benchmark
./scripts/download_oasis.sh
run_mri_stage check
```

The benchmark compares CPU worker counts and checks pixel equality. Review all 22 development sheets under
`$MRI_WORK/private/dev_preview/` for anatomy, slice order and masks before running the controls.
Use one dedicated Ollama server with the settings below. Wait for it to start before pulling the model.

```sh
export OLLAMA_CONTEXT_LENGTH=8192 OLLAMA_KEEP_ALIVE=-1
ollama serve > "$MRI_WORK/ollama.log" 2>&1 &
```

```sh
ollama pull medgemma1.5:4b
run_mri_stage marker
```

The [Ollama adapter](../dementia/nine/ollama.py) restores the newline after the user role for the tested
template. It checks the full rendered turn, uses temperature zero, caps generation at 32 tokens and rejects
truncation. The single-image controls must both pass. The square then moves through all nine positions.
Nine correct answers pass. Eight require a documented review of the one miss with verified delivery using
`review-marker --review-note`. Stop for any other failure. Inspect the saved responses under
`$MRI_WORK/private/marker_attempt/`. The first request reserves the trial directory. After a failure or
interruption, preserve the evidence and investigate before starting a documented new trial in a fresh directory.

## Later stages

Run each stage separately only after its prerequisite passes. Use `run_mri_stage` with the stage name.

1. **pilot** checks 12 different originals. Stop if more than one reply is unreadable.
2. Restart the dedicated server with the same settings. **repeat** checks the first three replies again.
3. **freeze** records the protocol. **baseline** scores the 66 originals. Read `aggregate/baseline_gate.json`.
4. **dev** compares all 26 techniques if readability permits. Continue to **internal** only for a valid shortlist.
5. For an eligible follow-up, run the download and overlap audit below. Inspect the 11 native-image sheets
   before running **followup**. Review aggregate tables before sharing any results.

```sh
uv run --frozen python -m scripts.mri_download --followup scripts/oasis_followup.json
uv run --frozen --with SimpleITK python -m dementia.nine.run audit --work "$MRI_WORK"
run_mri_stage check-followup
```

## Transfer to other models

Only after the full study, the [transfer runner](../dementia/nine/panel.py) can export the original and
one locked MedGemma choice for a separate GPU session. Use `python -m dementia.nine.panel --help` for the
private export, pilot, repeat, test and comparison commands. Qwen2.5-VL uses two answer orders through
Ollama (`qwen2.5vl:7b`). MedSigLIP averages nine slice scores. It requires authorized model access, PyTorch, torchvision, Transformers and huggingface_hub.
Report changes for each cohort separately. The optional ItemizedCLIP check repeats slices to fill 48 positions
and cannot establish performance on a full MRI volume.

Set `MRI_TRANSFER` to a fresh private directory. Export on the primary VM, then use the same code revision
in the separate session. The handoff contains images and labels. Never include it in a release.

```sh
uv run --frozen python -m dementia.nine.panel export --work "$MRI_WORK" --transfer "$MRI_TRANSFER"
```

In the second session run these stages for `qwen`, then for `medsiglip`, in the corresponding environment.
Restart the dedicated Ollama server between the Qwen pilot and repeat. Compare only after both tests finish.

```sh
model=qwen
python -m dementia.nine.panel "$model" pilot --transfer "$MRI_TRANSFER"
python -m dementia.nine.panel "$model" repeat --transfer "$MRI_TRANSFER"
python -m dementia.nine.panel "$model" test --transfer "$MRI_TRANSFER"
```

```sh
python -m dementia.nine.panel compare --transfer "$MRI_TRANSFER"
```
