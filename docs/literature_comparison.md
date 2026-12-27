# Our results compared with the literature

[TB on chest X-rays](#tb-on-chest-x-rays) · [Dementia on brain MRI](#dementia-on-brain-mri) · [References](#references)

# TB on chest X-rays

Searched from 23 to 25 December 2026. Our numbers come from `results/tb/*/answers.csv`.

## Short answer

Three levels on Shenzhen (662 X-rays, our external test):

| Level | Range in the literature | Best | Us |
|---|---|---|---|
| 1. Specialist TB models, trained for this task | 58.8–97.7 % | 97.7 % trained on Shenzhen [11]; 92.9 % trained elsewhere [4] | – |
| 2. Vision-language models (VLMs), used as they are | 50.8–84.9 % | 84.9 % CheXficient [1] | MedGemma 1.5 4B, original images: **74.9 %** |
| 3. VLM + classical image enhancement | none found | – | MedGemma 1.5 4B, enhanced: **79.2 %** |

- **Specialists are on top**, as expected. We are 18.5 points below the best one trained on Shenzhen, and 13.7 below the best one
  trained in other hospitals. Not every specialist is above us: 3 of the 8 in our table score lower than our enhanced result.
- **Among VLMs we move up one step.** The gap to the best VLM shrinks from 10.0 to 5.8 points. We score above CLIP, CLIP + ChatGPT
  descriptions, OpenCLIP and BioMedCLIP, about level with MedSigLIP on accuracy, and below CheXficient.
- **Does enhancement help other models?** Sometimes, and usually a little. Strong whole-image CLAHE is mixed. Our +4.2 points fits.
- **We found no paper that does what we do** (classical enhancement for a frozen VLM on TB), and no published MedGemma result on these
  two sets. That means "not found", not "does not exist".

## How papers were chosen

1. The paper's **own text** must say it tested on Montgomery or Shenzhen. Papers on other data are background only (last section).
2. Image counts and the split are written down, because the same dataset name can hide different images.
3. Only numbers read in the paper's text or tables are in the main tables. Second-hand numbers are marked.
4. **Accuracy is the common scale.** Our model answers "TB" or "Normal" without a score, so we have no AUC and never place our
   accuracy next to someone's AUC. Where a paper gives sensitivity and specificity, we computed accuracy from them and its image counts (marked †).

Our sets: Shenzhen 662 X-rays (326 normal, 336 TB); Montgomery 138 (80 normal, 58 TB).

## Dataset check

| Paper | Kind of model | Shenzhen normal / TB | Montgomery normal / TB | Same as ours? |
|---|---|---|---|---|
| Akhtar 2026 [1] | VLMs: CheXficient, MedSigLIP, BioMedCLIP, OpenCLIP | 326 / 336 | 80 / 58 | yes, all images |
| Med-PaLM M 2023 [2] | VLM | not used | 80 / 58 | yes, all images |
| Liu 2023 [3] | VLMs: CLIP, CLIP + ChatGPT, OpenFlamingo | 326 / 336 | 138 in total | yes, all images |
| Tong 2025 [8] | VLM (BiomedCLIP) and a small CNN | 326 / 336, tested on 30 % | not used | same set, about 199 test images |
| Hwang 2019 [4] | specialist | 326 / **320** | 80 / **52** | nearly: 22 TB X-rays with only pleural effusion removed |
| Wang 2024 [5] | specialist | 662 in total | 138 in total | yes, all images |
| Kim 2020 [6] | specialist | 326 / 336 | 80 / 58 | yes, all images |
| Al Mamun 2026 [7] | specialist | 326 / 336, trained on 463 | 80 / 58, test only | yes on Montgomery |
| Munadi 2020 [9] | specialist | 326 / 336, tested on 40 % | not used | same set, about 265 images |
| Meraj 2026 [10] | specialist | 326 / 336, tested on 15 % | 80 / 58, tested on 15 % | same sets, about 99 and 21 images |
| Taşçı 2021 [11] | specialist | **279 / 287**, tested on 20 % | 80 / 58, tested on 20 % | Shenzhen: only the 566 images with lung masks |
| Kurniawan 2025 [12] | specialist | 326 / 336, doubled by flipping | not used | same images plus flipped copies |
| Jaeger 2014 [13] | specialist (hand-made features) | **340 / 275** | 80 / 58 | Montgomery yes; Shenzhen is an **earlier version** (615 images) |

CheXficient, MedSigLIP, BioMedCLIP, OpenCLIP and CLIP score how well an image matches a sentence. Med-PaLM M, OpenFlamingo and MedGemma answer in
words. All are VLMs. The first kind gives a score, so its threshold can be moved; we only use the word MedGemma answers.

## 1. Shenzhen (our external test)

| Level | Model | Accuracy | Sens. | Spec. | Tested on |
|---|---|---|---|---|---|
| **Specialist, trained on part of Shenzhen** | Ensemble of 3 CNNs [11] | 97.7 % | – | – | 20 % of 566, 10 splits |
| | EfficientNet ensemble + BO-CLAHE [10] | 90 % | – | – | 15 % |
| | EfficientNet-B4 + unsharp masking [9] | 89.9 % | – | – | 40 %, validation set |
| | Hand-made features + classical classifier [13] | 84 % | – | – | within the 615-image version |
| | Small CNN [8] | 76.4 % | – | – | ≈199 |
| | DenseNet-169 + sharpening + CLAHE + flips [12] | 71 % | – | – | split of 1 324 |
| **Specialist, trained in other hospitals** | Lunit detector, 60 089 Korean X-rays [4] | 92.9 % † | 0.947 | 0.911 | 646 |
| | Taiwan emergency-department model [5] | 58.8 % † | 0.188 | 1.000 | 662 |
| **VLM, used as is** | CheXficient [1] ᵃ | 84.9 % † | 0.932 | 0.764 | 662 |
| | MedSigLIP [1] ᵃ | 80.9 % † | 0.872 | 0.745 | 662 |
| | **MedGemma 1.5 4B, original images (ours)** | **74.9 %** [71.5, 78.1] | 0.551 | 0.954 | 662 |
| | BioMedCLIP [1] ᵃ | 69.6 % † | 0.854 | 0.534 | 662 |
| | CLIP + ChatGPT descriptions [3] | 68.1 % | – | – | 662 |
| | BiomedCLIP, default decision [8] | 65.3 % | – | – | ≈199 |
| | OpenCLIP [1] ᵃ | 51.7 % † | 0.976 | 0.043 | 662 |
| | CLIP [3] | 50.8 % | – | – | 662 |
| **VLM, adjusted without training** | **MedGemma 1.5 4B + smoothing + mild lung CLAHE (ours)** | **79.2 %** [75.9, 82.1] | 0.690 | 0.896 | 662 |
| | BiomedCLIP, threshold tuned on Shenzhen labels [8] | 77.9 % | – | – | ≈199 |

† computed by us from the paper's sensitivity and specificity. Brackets: 95 % Wilson interval.
ᵃ The threshold was chosen on TB labels from a third dataset (TBX11K, target 95 % sensitivity). Our model used no TB labels at
all: it only answers a fixed question.

Reading it:

- **Enhancement moved us one step.** With original images we are clearly below MedSigLIP (80.9 % is outside our interval). With
  enhancement the accuracies are about level (inside our interval). CheXficient stays above.
- **Accuracy hides a difference in style.** Our model is cautious: few false alarms, many missed TB cases. The others were set to
  catch TB. At the same false-alarm rate (5 %) they compare like this (paper's Table 5; the other models' thresholds were
  picked on Shenzhen itself, which flatters them a little):

  | At about 95 % specificity | TB found |
  |---|---|
  | CheXficient | 83.9 % |
  | MedSigLIP | 67.0 % |
  | **Ours, original images** (specificity 95.4 %) | **55.1 %** |
  | BioMedCLIP | 47.3 % |
  | OpenCLIP | 7.4 % |

  Enhanced, ours finds 69.0 % but at 89.6 % specificity, so it does not belong in that list.
- **Training on Shenzhen makes it an easier exam.** Those models saw labelled X-rays from the same hospital and scanner and were
  tested on about 99–265 held-out ones. Being 5 to 18 points below the better ones is expected.
- **Not ready for screening.** The WHO target for a triage test, as quoted in [5], is at least 90 % sensitivity and 70 %
  specificity. Ours is 69 % and 90 %.
- **The Taiwan model is better than its accuracy suggests.** It ranks X-rays fairly well (AUC 0.806), but its threshold did not carry over to
  Shenzhen, so it called almost everything normal.
- One result is left out: OpenFlamingo reaches 100 % on Shenzhen in [3], and the authors suspect that the set was in its
  training data.

## 2. Montgomery

138 X-rays unless noted. Our enhanced result uses automatic lung masks and **includes the 69 X-rays used to choose the technique**,
so it is optimistic. The original-image result involved no choice of technique and is the fair one.

| Level | Model | Accuracy | Sens. | Spec. |
|---|---|---|---|---|
| **Specialist, trained on part of Montgomery** | Ensemble of 3 CNNs [11] (28 test X-rays, 10 splits) | 97.5 % | – | – |
| | Hand-made features + SVM [13] (leave-one-out) | 78.3 % | 0.741 | 0.813 |
| **Specialist, trained in other hospitals** | Lunit detector [4] (132 X-rays) | 96.2 % † | 1.000 | 0.938 |
| | Taiwan emergency-department model [5] | 60.1 % † | 0.948 | 0.350 |
| **VLM, used as is** | MedSigLIP [1] ᵃ | 92.8 % † | 0.914 | 0.938 |
| | CheXficient [1] ᵃ | 90.6 % † | 0.966 | 0.863 |
| | **MedGemma 1.5 4B, original images (ours)** | **89.9 %** [83.7, 93.9] | 0.759 | 1.000 |
| | Med-PaLM M, 562 billion parameters [2] | 87.7 % | – | – |
| | BioMedCLIP [1] ᵃ | 79.7 % † | 0.879 | 0.738 |
| | CLIP + ChatGPT descriptions [3] | 63.8 % | – | – |
| | CLIP [3] | 60.1 % | – | – |
| | OpenFlamingo [3] | 58.0 % | – | – |
| | OpenCLIP [1] ᵃ | 43.5 % † | 0.931 | 0.075 |
| **VLM + enhancement** | **MedGemma 1.5 4B + smoothing + mild lung CLAHE (ours, optimistic)** | **93.5 %** [88.1, 96.5] | 0.845 | 1.000 |

- MedSigLIP, CheXficient, Med-PaLM M and both of our results are within 8 X-rays of each other (one X-ray is 0.7 points). **We do not claim to beat Med-PaLM M**: the
  difference to our original-image result is 3 X-rays.
- **We do not claim to beat radiologists.** Two radiologists agreed with the ground truth on 81.9 % of these X-rays [13], but they were reading so as not to
  miss any TB and found all of it (sensitivity 1.00, specificity 0.69).
- **Trained models lose a lot in a new hospital.** Six networks trained on Shenzhen and tested on these same 138 X-rays reach a weighted F1
  of 0.45 to 0.75 [7]. Our frozen model gets 0.90 with the original images (0.93 enhanced). In [1], a ResNet-50 trained on another TB
  set falls from an AUC of 0.999 to 0.629 on both of our sets.
- For AUC readers: Kim 2020 [6] reports 0.91 on these two sets, but chose its final model with them. Meraj 2026 [10] reports 0.907 on
  Montgomery.

## 3. Does image enhancement help other TB models?

| Paper | What was compared | Effect | Reading |
|---|---|---|---|
| **Ours** | Frozen MedGemma 1.5, Shenzhen, 662 images, parameters fixed beforehand | **+4.2 points** accuracy (74.9 → 79.2), p = 0.002 | Confirmed, small; comes from clearer answers |
| Taşçı 2021 [11] | CLAHE vs. none, 20 matched pairs of trained CNNs (our average of its Table 3) | Shenzhen **+0.9** (13 up, 4 equal, 3 down); Montgomery +3.4 (14 up, 1 equal, 5 down) | About one test image each |
| Munadi 2020 [9] | Unsharp masking, high-frequency emphasis, CLAHE | Unsharp best (89.9 %); **CLAHE "very poor"** | The unenhanced baseline is only in a figure, so the gain cannot be quoted |
| Chokchaithanakul 2022 [14] | Contrast set from the **lung region only**; trained on our two sets + a Thai hospital | Best on two unseen hospitals (AUC 0.62 and 0.80); no gain on its own hospitals (0.925 vs. 0.929 for gamma) | Closest to our idea |
| Kurniawan 2025 [12] | Sharpening + CLAHE + flipped copies | 51 → 71 % | Baseline at chance level, and extra images added at the same time: not evidence for enhancement alone |
| Meraj 2026 [10] | CLAHE tuned by Bayesian optimisation | 90 % | No unenhanced baseline in the parts we read |

Frozen vision-language models, where the input or decision is changed without training:

- Drawing arrows or circles on the X-ray raised zero-shot AUC by up to 0.185 on four other chest X-ray sets [15]. This needs the
  location of the disease, which we do not have.
- Only moving the decision threshold took BiomedCLIP from 65.3 % to 77.9 % on Shenzhen [8]. **This matches our own finding**: most of our gain is the
  model giving a clear answer, not seeing more.

So the literature supports "mild, lung-based contrast can help a little, strong whole-image contrast is risky". It does not support
"enhancement makes a weak model strong", and neither do our results.

### Our images on the two best published VLMs

We ran CheXficient and MedSigLIP [1] ourselves, frozen, with all 23 techniques. AUROC on Shenzhen, original images: 0.949 and 0.907 (published
0.950 and 0.907). With smoothing + mild lung CLAHE: 0.930 (worse) and 0.908 (no difference). With sharpening, the best technique on
Montgomery: 0.931 (worse) and 0.903 (no difference). So the gain we see on MedGemma does not carry over, and we do not beat the
published numbers. Details: [top_vlm_summary.md](../results/tb/top_vlm_summary.md).

### General VLMs (no medical training) in the literature

All without training on TB:

| General model | Tested on | Published result | Medical model in the same paper |
|---|---|---|---|
| OpenCLIP ViT-B/32 [1] | **Montgomery, Shenzhen** | AUROC 0.610, 0.623 | CheXficient 0.969, 0.950 |
| CLIP [3] | **Montgomery, Shenzhen** | accuracy 60.1 %, 50.8 % | – |
| OpenFlamingo [3] | **Montgomery** | accuracy 58.0 % (Shenzhen: 100 %, suspected leakage) | – |
| PaliGemma 3B [19] | TB, Ugandan X-rays (3 classes) | accuracy 67.7 %, macro recall 33.3 % | PaliGemma-CXR 90.3 % (trained) |
| Qwen2.5-VL 7B [16] | lung opacity, not TB | AUROC 0.656 | MedGemma 1.5 4B 0.857 |
| Gemma 3 4B [16] | lung opacity, not TB | AUROC 0.655 | MedGemma 1.5 4B 0.857 |

A macro recall of 33.3 % with three classes is what a model gets by always giving the same answer. We found no paper that tests Qwen, Gemma 3, LLaVA,
InternVL or GPT without training on Shenzhen or Montgomery; that does not prove that none exists.

Our own runs of the two general models on Shenzhen: OpenCLIP 0.617 (published 0.623 [1]) with no gain from enhancement, and Qwen2.5-VL 7B 0.674 (none published), which
rises to 0.728 with histogram equalization inside the lungs. That is above the published general model and far below the medical ones (MedSigLIP 0.907,
CheXficient 0.950). The single-letter answer format we use for Qwen comes from [20].

## Limits of this comparison

- The specialist TB models that lead the tables could not be tested with our images: a quick search found no public weights for them.
- Published models gave us no per-image answers, so no paired test between them and ours is possible. "Above", "level" and "below"
  only mean outside or inside our 95 % interval.
- Both sets compare TB with **healthy** people. Replacing healthy controls with patients who have other diseases lowers AUC by 0.075 to 0.306 in [1]. That would
  probably hurt us too.
- MedGemma's reports list neither set as training data, but they also list internal data, so earlier exposure cannot be fully ruled out.
- Unclear answers ("TB or Normal") count as wrong for us. The other models always give a score.
- [1], [2], [3], [7] and [8] were read as arXiv versions; [1] and [7] are recent preprints without peer review as far as we know.

## Background, not comparable

- **Same model, other diseases.** In a benchmark that does not test TB, MedGemma 1.5 4B had the best AUC for lung opacity (0.857, 400 X-rays) among the open models tested [16]. MedGemma 4B (version 1)
  finds 47 % of collapsed lungs with 5 % false alarms [17]: the same cautious style we see for TB.
- **Other TB data.** PaliGemma-CXR [19] is a VLM fine-tuned on Ugandan X-rays (90.3 %; 67.7 % without training). Susilo & Wahyono 2023 [18]: CLAHE 94.1 → 98.7 % on a mixed set of 7 000 images.
- **Not used because we could not read the full text:** Pasa 2019 (access page), DG-UCTB 2026, TB-CARE 2026. Pasa is quoted second-hand in [11] with 84.4 % on Shenzhen and 79.0 % on
  Montgomery.

# Dementia on brain MRI

Searched in December 2026. The measure is AUROC (0.5 = guessing, 1 = perfect).

| Model | Trained for the task? | Data | AUROC |
|---|---|---|---|
| GPT-6.3 Astra, 3D scan, writes its own image-processing code [21] | no | OASIS-1, 235 people | 0.884 |
| BiomedCLIP features + small classifier [22] | classifier only | OASIS-1, 416 people, cross-validated | 0.858 |
| MARS, 3D scan [21] | yes, fine-tuned | OASIS-1, 235 people | 0.819 |
| MobileNetV2, 7 slices [24] | last layer only | OASIS-1, 214 people | 0.642 |
| MedGemma 1.5, "Is there cerebral atrophy?" [23] | no | ADNI, 244 scans | 0.626 |
| CNN, 7 slices [24] | yes, from zero | OASIS-1, 214 people | 0.590 |
| **MedGemma 1.5 4B, no enhancement (ours)** | no | OASIS-1, 100 test people | **0.564** [0.45, 0.68] |
| **MedGemma 1.5 4B, bilateral + CLAHE (ours)** | no | OASIS-1, 100 test people | **0.539** [0.43, 0.65] |
| MedGemma 1.5, "Is there Alzheimer's disease?" [23] | no | ADNI, 244 scans | 0.522 |

- **This is context, not a ranking.** The people, the labels and the number of slices differ. OASIS-1 with 416 people includes young healthy adults, which probably makes the
  task easier; our people are all 60 or older and most cases are very mild.
- **Our baseline is in the expected range for this model.** The only published result we found for MedGemma 1.5 without training on this task is 0.522 to
  0.626 on another data set, depending on the question [23]. Ours is 0.564.
- **Whole 3D scans or training help more than anything we did to the slices.**
- We found no paper that tests classical enhancement with a frozen VLM on dementia. That means "not found", not "does not exist".

## References

1. Akhtar, Tanveer, Arshad. *Beyond Benchmark Scores: Auditing Medical Vision-Language Models for Chest X-Ray Tuberculosis Screening.* [arXiv 2609.21763](https://arxiv.org/abs/2609.21763), 2026. Preprint. Tables 5, 15, 18.
2. Tu et al. *Towards Generalist Biomedical AI* (Med-PaLM M). [arXiv 2307.14334](https://arxiv.org/abs/2307.14334), 2023. Table 4.
3. Liu et al. *A ChatGPT Aided Explainable Framework for Zero-Shot Medical Image Diagnosis.* [arXiv 2307.01981](https://arxiv.org/abs/2307.01981), 2023.
4. Hwang et al. *Development and Validation of a Deep Learning–based Automatic Detection Algorithm for Active Pulmonary Tuberculosis on Chest Radiographs.* Clin Infect Dis 69(5):739–747, 2019. [doi:10.1093/cid/ciy967](https://doi.org/10.1093/cid/ciy967). Table 2, high-sensitivity cutoff. AUC 0.977 (Shenzhen), 0.996 (Montgomery).
5. Wang et al. *Deep Learning–based Diagnosis of Pulmonary Tuberculosis on Chest X-ray in the Emergency Department.* J Imaging Inform Med, 2024. [doi:10.1007/s10278-023-00952-4](https://doi.org/10.1007/s10278-023-00952-4). AUC 0.806 (Shenzhen), 0.838 (Montgomery).
6. Kim et al. *Refining dataset curation methods for deep learning-based automated tuberculosis screening.* J Thorac Dis, 2020. [doi:10.21037/jtd.2019.08.34](https://doi.org/10.21037/jtd.2019.08.34).
7. Al Mamun et al. *Beyond Accuracy: Quantifying Pulmonary Attribution in Anatomy-Guided Chest X-Ray Classification Under Domain Shift.* [arXiv 2608.30467](https://arxiv.org/abs/2608.30467), 2026. Preprint. Table 6.
8. Tong et al. *Does Bigger Mean Better? Comparative Analysis of CNNs and Biomedical Vision-Language Models in Medical Diagnosis.* [arXiv 2510.00411](https://arxiv.org/abs/2510.00411), 2025. Table II.
9. Munadi et al. *Image Enhancement for Tuberculosis Detection Using Deep Learning.* IEEE Access, 2020. [doi:10.1109/access.2020.3041867](https://doi.org/10.1109/access.2020.3041867).
10. Meraj et al. *BO-CLAHE-Based Contrast Optimization for Tuberculosis Classification Using EfficientNet Variants and Their Ensembles.* IEEE Access, 2026. [doi:10.1109/access.2026.3686486](https://doi.org/10.1109/access.2026.3686486).
11. Taşçı, Uluturk, Uğur. *A voting-based ensemble deep learning method focusing on image augmentation and preprocessing variations for tuberculosis detection.* Neural Comput Appl, 2021. [doi:10.1007/s00521-021-06177-2](https://doi.org/10.1007/s00521-021-06177-2). Tables 3–5.
12. Kurniawan et al. *The Impact of Image Pre-processing for Tuberculosis Prediction System Based on Chest X-ray Images.* J. Informatika: J. Pengembangan IT, 2025. [doi:10.30591/jpit.v10i4.9086](https://doi.org/10.30591/jpit.v10i4.9086).
13. Jaeger et al. *Automatic Tuberculosis Screening Using Chest Radiographs.* IEEE Trans Med Imaging 33(2):233–245, 2014. [doi:10.1109/tmi.2013.2284099](https://doi.org/10.1109/tmi.2013.2284099).
14. Chokchaithanakul, Punyabukkana, Chuangsuwanich. *Adaptive Image Preprocessing and Augmentation for Tuberculosis Screening on Out-of-Domain Chest X-Ray Dataset.* IEEE Access, 2022. [doi:10.1109/access.2022.3229591](https://doi.org/10.1109/access.2022.3229591).
15. Denner et al. *Visual Prompt Engineering for Vision Language Models in Radiology.* MIDL. [arXiv 2408.15802](https://arxiv.org/abs/2408.15802).
16. Zhou, Hoefler, Helgason. *Frontier vision-language models match specialised models on chest X-rays and locate findings better.* [arXiv 2612.33094](https://arxiv.org/abs/2612.33094), 2026. Preprint. Tables 3, 7.
17. Kale, Bajwa. *Aggregate Accuracy Hides Diagnosis-Specific Failure in Medical Vision–Language Models.* [arXiv 2611.14975](https://arxiv.org/abs/2611.14975), 2026. Workshop paper. Table 3.
18. Susilo, Wahyono. *An Analysis of Image Enhancement Effects on Convolutional Neural Network-based Pulmonary Tuberculosis Detection.* E3S Web Conf, 2023. [doi:10.1051/e3sconf/202346502054](https://doi.org/10.1051/e3sconf/202346502054).
19. Musinguzi, Murindanyi, Katumba. *PaliGemma-CXR: A Multi-task Multimodal Model for TB Chest X-ray Interpretation.* [arXiv 2503.00171](https://arxiv.org/abs/2503.00171), 2025.
20. Erickson, Salehi. *Zero-shot evaluation of open vision-language models as System 1 decision models on radiology tasks.* [arXiv 2611.01631](https://arxiv.org/abs/2611.01631), 2026. Preprint.
21. Xu et al. *Solving 3D Brain MRI Tasks Out of the Box with a Frozen Multimodal Language Model.* [arXiv 2612.30321](https://arxiv.org/abs/2612.30321), 2026. Preprint.
22. Diana-Albelda et al. *Convergent Performance, Divergent Mechanisms in LoRA-Adapted Vision Foundation Models for Brain MRI.* [arXiv 2610.28255](https://arxiv.org/abs/2610.28255), 2026. Preprint.
23. Yun et al. *STAVL-MR: Statement Verification Pretraining for Brain MRI Vision-Language Models.* [arXiv 2612.15988](https://arxiv.org/abs/2612.15988), 2026. Preprint. Table 1.
24. Li et al., 2026. Quoted from our presentation; the full reference still has to be added.
