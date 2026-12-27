# Dementia classification on OASIS-1 (dev split)

Question: *Does this brain MRI show signs of dementia? Answer only: Demented or Non-demented*

66 participants (32 demented, 34 non-demented); fixed axial slices `[125, 138, 148]`; aggregation = majority vote (ties/unparsed count as wrong). Balanced accuracy = mean of sensitivity and specificity; CI = 95% bootstrap over participants; p_vs_original = exact McNemar test against original images.

| model | condition | family | n | balanced_accuracy | delta_vs_original | ci | sensitivity | specificity | accuracy | p_vs_original | parsed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| medgemma1.5:4b | clahe | point | 66 | 0.485 | -0.015 | [0.452, 0.500] | 0.000 | 0.971 | 0.500 | 1.000 | 1.000 |
| medgemma1.5:4b | contrast_stretch | point | 66 | 0.485 | -0.015 | [0.452, 0.500] | 0.000 | 0.971 | 0.500 | 1.000 | 1.000 |
| medgemma1.5:4b | gamma_bright | point | 66 | 0.500 | 0.000 | [0.500, 0.500] | 0.000 | 1.000 | 0.515 | 1.000 | 1.000 |
| medgemma1.5:4b | gamma_dark | point | 66 | 0.500 | 0.000 | [0.500, 0.500] | 0.000 | 1.000 | 0.515 | 1.000 | 1.000 |
| medgemma1.5:4b | hist_eq | point | 66 | 0.485 | -0.015 | [0.452, 0.500] | 0.000 | 0.971 | 0.500 | 1.000 | 1.000 |
| medgemma1.5:4b | original | baseline | 66 | 0.500 |  | [0.500, 0.500] | 0.000 | 1.000 | 0.515 |  | 1.000 |
| medgemma1.5:4b | gaussian_smooth | spatial | 66 | 0.500 | 0.000 | [0.500, 0.500] | 0.000 | 1.000 | 0.515 | 1.000 | 1.000 |
| medgemma1.5:4b | median_smooth | spatial | 66 | 0.500 | 0.000 | [0.500, 0.500] | 0.000 | 1.000 | 0.515 | 1.000 | 1.000 |
| medgemma1.5:4b | unsharp_mask | spatial | 66 | 0.501 | 0.001 | [0.459, 0.543] | 0.031 | 0.971 | 0.515 | 1.000 | 1.000 |
| medgemma1.5:4b | brain_clahe | binary | 66 | 0.516 | 0.016 | [0.500, 0.548] | 0.031 | 1.000 | 0.530 | 1.000 | 1.000 |
| medgemma1.5:4b | brain_hist_eq | binary | 66 | 0.516 | 0.016 | [0.500, 0.554] | 0.031 | 1.000 | 0.530 | 1.000 | 1.000 |
| medgemma1.5:4b | brain_mask_only | binary | 66 | 0.500 | 0.000 | [0.500, 0.500] | 0.000 | 1.000 | 0.515 | 1.000 | 1.000 |
| medgemma1.5:4b | brain_stretch | binary | 66 | 0.516 | 0.016 | [0.500, 0.548] | 0.031 | 1.000 | 0.530 | 1.000 | 1.000 |
