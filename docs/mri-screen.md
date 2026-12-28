# What changed when we processed the original MRI?

We compared each of [26 techniques](mri-nine.md#what-changes-between-comparisons) with the same nine
anatomically matched OASIS-1 slices. The baseline retains the decoded JPEG pixels, including their orientation.
The first 23 techniques adapt the X-ray methods to the brain. Three more test preparation in stages.

These are **exploratory results from the development group**. The three MedGemma examples are included in
the ten CLIP examples. We did not test these 26 techniques on the [earlier 100-person group](dementia.md)
or on OASIS-2. The [formal Ollama study](mri-nine.md) stopped when a control response contained image tags.

## Two contrastive models, ten people

We kept the first three desktop examples and sampled seven more from the remaining development participants
without replacement, using seed 42. Five people had a Clinical Dementia Rating (CDR) of 0 and five had a
CDR of 0.5 or higher. Both models saw the same 2,430 images each, with nine slices per person and 27 conditions.

For each slice we subtracted mean similarity to four non-dementia descriptions from mean similarity to four
dementia descriptions. The [descriptions and frozen model revisions](../dementia/other_models.py) stayed fixed.
We averaged the nine differences per person. A positive mean gave the dementia label. We used the continuous
mean for AUROC and the labels for balanced accuracy.

| Processing | OpenCLIP AUROC | Balanced accuracy | BiomedCLIP AUROC | Balanced accuracy |
|---|---:|---:|---:|---:|
| Original MRI | 0.60 | 60% | 0.44 | 40% |
| Correct geometry | 0.32 | 30% | 0.36 | 40% |
| Also normalize brightness | 0.16 | 30% | 0.48 | 70% |
| Also mask the brain and crop to 200 mm | 0.16 | 20% | 0.92 | 60% |
| Histogram equalization inside the brain | 0.72 | 60% | 0.56 | 60% |
| Crop and apply a brain intensity window | 0.72 | 70% | 0.36 | 60% |

The last two techniques each start from the original MRI. OpenCLIP ranked people better with 5 techniques,
the same with 1 and worse with 20. BiomedCLIP improved with 6, tied with 2 and declined with 18.

**Why can AUROC reach 0.92 with only 60% balanced accuracy?** After full preparation BiomedCLIP ordered
23 of the 25 cross-class pairs correctly. At the fixed zero threshold it identified only one of five
participants with dementia and all five without. Each person changes balanced accuracy by ten percentage points.

For each AUROC difference we used 10,000 paired bootstrap samples stratified by class. The 95% intervals
are pointwise and do not account for choosing the best result. We also swapped original and processed
scores within each person in all 1,024 possible ways for a two-sided test. For BiomedCLIP with full
preparation the change was +0.48 (95% interval +0.12 to +0.84, exact p = 0.078). No gain passed the Holm
correction across 26 comparisons within either model. These data cannot establish a general benefit.

[All 54 rows](../results/dementia/nine/clip_10.csv) include the counts of corrected and lost classifications,
changes in balanced accuracy in percentage points, and a sensitivity check using majority vote across slices.

## MedGemma 1.5 4B, three people

We sent all nine slices together to a local llama-server with Q4_K_M weights. Each request used the same
[question and image order](../dementia/nine/ollama.py). We skipped the positional test for this demonstration.
We cannot tell whether the model used every slice.

MedGemma answered “Non-demented” on all 81 requests. One of three participants had CDR 0, so ordinary
accuracy was 1/3 and balanced accuracy was 50% for every technique. We subsequently inspected the difference
between the first-token log probabilities for `D` and `Non`. Original AUROC was 0.50. Six techniques raised
it to 1.00, 17 left it unchanged and three lowered it to 0.00. There were only two cross-class pairs.

[All 27 rows](../results/dementia/nine/medgemma_3.csv) include the mean change in that log-probability
difference, signed so that a positive change points toward the reference class. No predicted label changed.

## Reproduce the comparisons

Use an authorized local copy of [OASIS-1](dementia.md#run-it). Keep the scans and example pack private.
From the project root, run the two CPU models with the packages used for the screen.

```sh
mkdir -p cache
uv run --frozen --with torch==2.16.0 --with torchvision==0.29.2 --with open-clip-torch==4.3.0 \
  --with transformers==5.27.1 python -m scripts.run_mri_screen clip > cache/clip_10.csv
```

For MedGemma, [build the private example pack](../DEMO_SETUP.md#build-the-private-examples-from-oasis-1)
and pull `medgemma1.5:4b` with Ollama. We used the bundled Linux NVIDIA llama-server build
`b1-74ade5274`, 8,192 tokens, one slot, temperature zero and a 32-token answer limit.
The [runner](../scripts/run_mri_screen.py) checks the model, template and context before inference.
Start the local server in one terminal and use the second command in another.

```sh
MRI_SCREEN=1 ./scripts/start_llama_server.sh
uv run --frozen python -m scripts.run_mri_screen medgemma > cache/medgemma_3.csv
```

The desktop demo uses Ollama directly. Its live answers may differ. The tests use no clinical inputs or live inference.

```sh
uv run --frozen python -m pytest -q tests/test_mri_screen.py
```
