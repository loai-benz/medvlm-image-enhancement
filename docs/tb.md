# Chest X-rays: tuberculosis

**Question.** Does classical image enhancement change how well a frozen VLM recognises TB?
**Answer.** Yes for MedGemma 1.5 (75.2 % → 79.3 %) and Qwen2.5-VL (0.674 → 0.728), each with its own technique. Not for three other models.

## Method

Every X-ray goes through one technique, or none ("original"). MedGemma 1.5 4B then gets the image and always the same question:

> Does this chest X-ray show signs of tuberculosis? Answer only: TB or Normal

- **Score:** balanced accuracy, the average of TB found (sensitivity) and healthy people recognised (specificity).
- **Reading the answer:** it must start with one of the two labels. Anything else counts as wrong, also when the model only repeats
  "TB or Normal".
- **Comparison:** the same X-rays with and without enhancement; exact McNemar test, 95 % bootstrap intervals.

| Set | X-rays | Used for |
|---|---|---|
| Montgomery, first half | 69 (40 healthy, 29 TB) | compare all 23 techniques |
| Montgomery, second half | 69 (40 healthy, 29 TB) | second look at the best of each family |
| Shenzhen | 662 (326 healthy, 336 TB) | the final test, new hospital |

Montgomery comes with lung masks drawn by experts. Shenzhen has none, so [tb/lungs.py](../tb/lungs.py) finds the lungs automatically
(watershed). Its settings were tuned on 10 Montgomery X-rays; on the other 128 it reaches a Dice overlap of 0.84 with the experts.

## The 23 techniques

All are written from scratch in [core/](../core) and defined in [tb/conditions.py](../tb/conditions.py).

| Family | Techniques |
|---|---|
| Grey levels (6) | contrast stretch, histogram equalization, gamma 0.7, gamma 1.5, CLAHE, lung windowing |
| Filters (4) | Gaussian, median, bilateral, unsharp masking |
| Inside the lungs (9) | histogram equalization, CLAHE (four strengths), smoothing + mild CLAHE, unsharp masking, dim or black out the rest |
| Lung crop (4) | crop alone, with smoothing, with mild CLAHE, with windowing |

![Change in balanced accuracy for all 23 techniques](img/tb_techniques.png)

11 techniques were better than the original image, 6 the same, 6 worse. No single difference is significant on 69 X-rays, so this step
only chooses. The best of each family went on to the second half:

| Technique | First 69 | Other 69 |
|---|---|---|
| Original | 82.8 % | 93.1 % |
| Lung windowing | 86.7 % | **98.3 %** |
| Smoothing + mild lung CLAHE | 87.9 % | **96.6 %** |
| Crop + smoothing | 88.4 % | 93.6 % |
| Gaussian smoothing | 86.2 % | 93.1 % |

Crop + smoothing was one X-ray ahead on the first half but gained almost nothing on the second. The top two of the second half went to
Shenzhen. The techniques were built in two rounds and the second half had already been looked at after round one, so only Shenzhen
counts as confirmation. Tables: [first half](../results/tb/dev/summary.md), [second half](../results/tb/test/summary.md).

## The best technique

![Original, smoothing, CLAHE, lung mask and blend](img/tb_pipeline.png)

`result = smoothed + 0.5 × lung mask × (CLAHE − smoothed)`

1. Gaussian filter, σ = 1.5, removes fine noise.
2. CLAHE with 4 × 4 tiles and a low clip limit of 1.25.
3. Lung mask, with an edge softened by a Gaussian (σ = 8) so that no seam shows.
4. Half of the new contrast is added, only inside the lungs.

## Confirming on Shenzhen

Written down before the first Shenzhen image was sent to the model: two comparisons, settings unchanged, no X-ray left out, and a
technique counts as confirmed only if it is better with p < 0.025.

| | Balanced accuracy [95 %] | Difference | TB found | Healthy recognised | Fixed / broken | p |
|---|---|---|---|---|---|---|
| Original | 75.2 % [72.3, 78.0] | | 55 % | 95 % | | |
| **Smoothing + mild lung CLAHE** | **79.3 %** [76.0, 82.2] | **+4.1** [+1.6, +6.5] | 69 % | 90 % | 52 / 24 | **0.002** |
| Lung windowing | 63.0 % [59.4, 66.6] | −12.2 [−15.6, −8.8] | 51 % | 75 % | 31 / 111 | < 0.001, worse |

Full table: [results/tb/shenzhen/summary.md](../results/tb/shenzhen/summary.md).

**Where the gain comes from** (checked afterwards, [unparsed.md](../results/tb/shenzhen/unparsed.md)): mostly from clearer answers. For 38 of
the 52 fixed X-rays the model had only repeated "TB or Normal" for the original image. On the 589 X-rays that got a readable
answer both times there is no gain (82.3 % and 82.0 %). So the enhancement makes the model answer; it does not make it see more.

**Why lung windowing failed:** it needs exact masks. On Montgomery it falls from 92.5 % with expert masks to 83.9 % with automatic ones,
while smoothing + mild lung CLAHE stays at 92.2 % ([check](../results/tb/montgomery_auto_masks/summary.md)). On 5 of the 662 Shenzhen X-rays no lungs were
found; there the technique used the whole image. The mask finder first failed on 298, so we added a second attempt for dark
backgrounds before any Shenzhen X-ray was sent to the model, looking only at masks, not at labels.

## Four other models

The same images, the same rule: choose on Montgomery (138 X-rays, all 23 techniques), then test two techniques on Shenzhen, MedGemma's
best and the model's own best. A gain is confirmed only if the 97.5 % interval of the difference is above zero. These models give a score
for each image, so the measure is AUROC.

| Model | Original | Its own best technique | MedGemma's best technique | Result |
|---|---|---|---|---|
| Qwen2.5-VL 7B | 0.674 | histogram eq. in the lungs: **0.728**, +0.053 [+0.005, +0.100] | 0.633, worse | **confirmed gain** |
| OpenCLIP ViT-B/32 | 0.617 | CLAHE in the lungs: 0.582, −0.035 [−0.055, −0.014] | 0.615 | worse |
| CheXficient | 0.949 | sharpening: 0.931, −0.018 [−0.030, −0.007] | 0.930, worse | worse |
| MedSigLIP | 0.907 | sharpening: 0.903, −0.003 [−0.009, +0.002] | 0.908 | no difference |

- **The setup is right:** with original images our AUROC is within 0.01 of the published one for the three models that have one
  ([arXiv 2609.21763](https://arxiv.org/abs/2609.21763)). Their prompts and thresholds come from the same paper.
- **Qwen2.5-VL** answers "A" or "B" ([arXiv 2611.01631](https://arxiv.org/abs/2611.01631)); the score is the probability of the TB letter, averaged over
  both orders of the options.
- Tables: [CheXficient, MedSigLIP, OpenCLIP](../results/tb/top_vlm_summary.md), [Qwen](../results/tb/general_vlm/qwen2.5vl-7b_shenzhen.md).

## Limits

- The gain is small and most of it is the model answering more clearly.
- Both sets compare TB with healthy people. Other lung diseases would make the task harder.
- 69 % of TB cases found is far from the 90 % that the WHO asks of a screening test. Research only.
- The specialist TB models that lead the literature have no public weights that we could find, so we could not test our images on them.

## Run it

Setup is in the [README](../README.md#try-it). Every run writes to `results/tb/`; answers are saved in `cache/`.

| Command (`uv run python -m …`) | What it does | Time on a laptop |
|---|---|---|
| `scripts.run_tb` | all techniques, first 69 X-rays | 1–2 h |
| `scripts.run_tb --split test --conditions original lung_window smooth smooth_clahe_mild_lungs crop_smooth` | best of each family, other 69 | 20 min |
| `scripts.run_external` | final test on Shenzhen | 2.5 h |
| `scripts.run_external --set montgomery` | the same techniques with automatic masks | 30 min |
| `scripts.check_unparsed results/tb/shenzhen` | effect of unreadable answers | seconds |
| `scripts.tune_lungs --evaluate` | quality of the automatic lung masks | minutes |
| `scripts.make_figures` | the figures of these pages | seconds |

**Qwen2.5-VL:** `ollama pull qwen2.5vl:7b`, then `scripts.run_general_vlm --model qwen2.5vl:7b --set montgomery` (or `shenzhen`).

**CheXficient, MedSigLIP, OpenCLIP** need PyTorch and the model files from Hugging Face in `cache/<name>/`:

| Name | Hugging Face model | Version |
|---|---|---|
| `chexficient` | `StanfordAIMI/CheXficient` | 34bb5ea |
| `medsiglip` | `google/medsiglip-448` (accept its terms first) | 9cea28a |
| `openclip` | `laion/CLIP-ViT-B-32-laion2B-s34B-b79K` | 1a25a446 |

```bash
uv run --with torch==2.15.0 --with timm==1.0.31 --with transformers==5.22.2 --with sentencepiece --with protobuf python -m scripts.run_top_vlm --model chexficient --set montgomery
uv run python -m scripts.compare_top_vlm    # applies the rule above to all saved scores
```
