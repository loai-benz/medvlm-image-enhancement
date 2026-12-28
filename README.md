# Can a clearer image help a medical AI model that we never train?

Term project, BBL 588. Loai Benzaghta (chest X-rays) and Obada Alsehli (brain MRI).

Signs of tuberculosis (TB) and early dementia can be faint. We apply the image enhancement methods from the course and test
whether they change the answers of a **frozen** vision-language model (VLM), [MedGemma 1.5 4B](https://arxiv.org/abs/2604.05081).
The model is never trained and the question never changes. **Only the image changes.**

```
image ──> one enhancement from the course (or none) ──> MedGemma 1.5, frozen ──> "TB" or "Normal" ──> compared with the diagnosis
```

## Results in short

**It can help, but not in general: confirmed on chest X-rays for 2 of 5 models, not shown on brain MRI for any of 4 models.**

| | Chest X-rays (TB) | Brain MRI (dementia) |
|---|---|---|
| Choose the technique on | Montgomery, 138 X-rays | OASIS-1, 66 people |
| Test it on | Shenzhen, 662 new X-rays | OASIS-1, 100 other people |
| MedGemma, baseline | 75.2 % balanced accuracy | 0.564 AUROC on prepared images |
| MedGemma, best enhancement | **79.3 %**, p = 0.002: confirmed gain | 0.539: no gain shown |

Balanced accuracy is the average of "sick people found" and "healthy people recognised" (50 % = guessing). AUROC asks how often a
sick person gets a higher score than a healthy one (0.5 = guessing). This is research only, not a medical tool.

### Chest X-rays

We wrote 23 techniques from scratch and compared them on Montgomery. The one that won in the end smooths the image and adds mild contrast only
inside the lungs:

![The best technique, step by step](docs/img/tb_pipeline.png)

Then we tested on Shenzhen, with rules fixed beforehand. The best technique depends on the model:

| Model | Type | Technique | Original → enhanced | Result |
|---|---|---|---|---|
| **MedGemma 1.5 4B** | medical, answers in words | smoothing + mild lung CLAHE | 75.2 % → 79.3 % | **confirmed gain** |
| **Qwen2.5-VL 7B** | general, answers in words | histogram equalization in the lungs | 0.674 → 0.728 | **confirmed gain** |
| OpenCLIP | general, scores the image | CLAHE in the lungs | 0.617 → 0.582 | worse |
| CheXficient | medical, scores the image | sharpening | 0.949 → 0.931 | worse |
| MedSigLIP | medical, scores the image | sharpening | 0.907 → 0.903 | no difference |

MedGemma: balanced accuracy. The others: AUROC. The MedGemma gain comes mostly from **clearer answers**: with the original image it
more often repeats "TB or Normal", which counts as wrong. It finds 69 % of the TB cases; a screening test should find at least
90 % (WHO target). Details: [docs/tb.md](docs/tb.md).

### Brain MRI

![The best technique, step by step](docs/img/mri.jpeg)

In the first test MedGemma said "Non-demented" to almost everyone, with or without enhancement. We then cleaned the images (correct
shape, upright, brain only) and used the model's score instead of its word. Several techniques looked better on the 66 people used to
choose, but **not on the 100 test people**:

![MedGemma's AUROC on the 66 people and on the 100 test people](docs/img/dementia_choose_test.png)

Three more models (Qwen2.5-VL 3B, OpenCLIP, BiomedCLIP) showed no gain either. The scans do hold a signal: counting dark pixels in the
brain, without any AI, reaches 0.665 on the same 100 people. These people were also in our first test, so this is an internal check.
Details: [docs/dementia.md](docs/dementia.md).

#### Nine slices and the original MRI as the baseline

We also tested **26 techniques**, counting preparation itself as an enhancement. These small comparisons reuse
people from the development group. The earlier 100-person test did not evaluate these 26 techniques.

| Frozen model | People | Original → full preparation, AUROC | Balanced accuracy |
|---|---:|---:|---:|
| OpenCLIP | 10 | 0.60 → 0.16 | 60% → 20% |
| BiomedCLIP | 10 | 0.44 → 0.92 | 40% → 60% |

Full preparation corrected geometry, normalized brightness, masked the brain and cropped the image.
**Neither model showed a statistically reliable AUROC gain** after correction for 26 comparisons per model.
In a separate local run, MedGemma answered “Non-demented” on all 81 requests across three of those people.
The formal Ollama study stopped at a technical control.

[Methods and limits](docs/mri-screen.md) · [All CLIP comparisons](results/dementia/nine/clip_10.csv) ·
[MedGemma demonstration](results/dementia/nine/medgemma_3.csv)

The [two-tab desktop demo](DEMO_SETUP.md) shows the original and enhanced MRI slices side by side.
The MRI tab needs a separate private example pack. The example pack is not distributed with the code.

### Compared with the literature

| TB, accuracy on Shenzhen | | Dementia, AUROC | |
|---|---|---|---|
| Specialist trained on Shenzhen (Taşçı 2021) | 97.7 % | GPT-6.3 Astra, frozen, 3D scan (Xu 2026) | 0.884 |
| Specialist trained elsewhere (Hwang 2019) | 92.9 % | BiomedCLIP + classifier (Diana-Albelda 2026) | 0.858 |
| CheXficient, medical VLM (Akhtar 2026) | 84.9 % | MedGemma 1.5, "atrophy?" (Yun 2026) | 0.626 |
| **MedGemma, enhanced (ours)** | **79.2 %** | **MedGemma, prepared baseline (ours)** | **0.564** |
| **MedGemma, original (ours)** | **74.9 %** | **MedGemma, enhanced (ours)** | **0.539** |
| OpenCLIP, general VLM (Akhtar 2026) | 51.7 % | MedGemma 1.5, "Alzheimer's?" (Yun 2026) | 0.522 |

Models trained for the task lead, as expected. The dementia studies use different people, so that column is context, not a ranking.
All papers, image counts and references: [docs/literature_comparison.md](docs/literature_comparison.md).

## Try it

You need [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com). One question takes 2–4 seconds on an Apple M-series laptop.

```bash
git clone https://github.com/loai-benz/medvlm-image-enhancement.git && cd medvlm-image-enhancement
uv sync                       # Python 3.11 and all packages
ollama pull medgemma1.5:4b    # MedGemma 1.5, about 3.3 GB (Ollama must be running)
uv run python app.py          # demo at http://127.0.0.1:7860: press Submit for the sample X-ray, or upload your own
```

Repeat the main X-ray experiment:

```bash
./scripts/download_tb.sh                    # Montgomery, about 600 MB
uv run python -m scripts.run_tb --limit 5 --out cache/try   # quick check on 5 X-rays -> cache/try/summary.md
uv run python -m scripts.run_tb             # all 23 techniques on the first 69 X-rays, about 1 to 2 hours
./scripts/download_shenzhen.sh              # Shenzhen, 662 X-rays (large)
uv run python -m scripts.run_external       # the final test, about 2.5 hours
```

Run everything from the repository root. Model answers are saved in `cache/`, so an interrupted run continues where it stopped.
The other models and the brain MRI part need more setup: see [docs/tb.md](docs/tb.md#run-it) and [docs/dementia.md](docs/dementia.md#run-it).

```bash
uv run pytest            # tests that need no data
uv run pytest -m slow    # tests that need the downloaded images
```

## What is where

```
core/        the course techniques, written from scratch with NumPy: histogram equalization, CLAHE, gamma, Gaussian / median /
             bilateral filters, unsharp masking, Otsu, morphology, distance transform, connected components, watershed
medvlm/      shared by both parts: asking the model, reading its answer, scores and statistics, result tables
tb/          chest X-rays: data, the 23 techniques (conditions.py), automatic lung masks (lungs.py)
dementia/    brain MRI: data, first test, cleaned images, model scores, brain measurements, OASIS-2
scripts/     one script per experiment, plus the downloads and the figures
results/     every number shown here, as tables
docs/        guides for both parts, literature comparison
tests/       our operations are checked against SciPy and scikit-image, which are used only here
app.py       the demo (sample_tb.png is its sample X-ray)
```

**Add your own technique:** write a function in [tb/conditions.py](tb/conditions.py) that takes a case and returns an image, and add it
to `CONDITIONS` and `FAMILIES`. The experiment and the demo pick it up.

## Rules we followed

- No training. The settings of every technique were fixed before the test.
- For the main comparisons we chose techniques on one group and tested them on another. The small nine-slice screens are exploratory.
- An answer that is not clearly one of the two labels counts as wrong.
- No participant pictures, IDs or per-person results of OASIS are in this repository.

The full study, with every intermediate experiment, plan and check, is kept in our private development repository.

## Data and thanks

- **Montgomery and Shenzhen chest X-rays:** Jaeger et al. 2014, U.S. National Library of Medicine.
- **OASIS-1** (Marcus et al. 2007): data were provided in part by OASIS-1: Cross-Sectional. Principal investigators: D. Marcus,
  R. Buckner, J. Csernansky, J. Morris; P50 AG05681, P01 AG03991, P01 AG026276, R01 AG021910, P20 MH071616, U24 RR021382. We used the
  slices published by N. Aithal on Kaggle (`ninadaithal/imagesoasis`).
- **OASIS-2** (Marcus et al. 2010): longitudinal scans, same funding.
