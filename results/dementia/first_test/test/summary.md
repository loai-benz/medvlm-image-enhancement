# Dementia classification on OASIS-1 (test split)

Question: *Does this brain MRI show signs of dementia? Answer only: Demented or Non-demented*

100 participants (49 demented, 51 non-demented); fixed axial slices `[125, 138, 148]`; aggregation = majority vote (ties/unparsed count as wrong). Balanced accuracy = mean of sensitivity and specificity; CI = 95% bootstrap over participants; p_vs_original = exact McNemar test against original images.

| model | condition | family | n | balanced_accuracy | delta_vs_original | ci | sensitivity | specificity | accuracy | p_vs_original | parsed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| medgemma1.5:4b | brain_hist_eq | binary | 100 | 0.500 | 0.000 | [0.500, 0.500] | 0.000 | 1.000 | 0.510 | 1.000 | 0.990 |
| medgemma1.5:4b | brain_mask_only | binary | 100 | 0.500 | 0.000 | [0.500, 0.500] | 0.000 | 1.000 | 0.510 | 1.000 | 1.000 |
| medgemma1.5:4b | hist_eq | point | 100 | 0.500 | 0.000 | [0.500, 0.500] | 0.000 | 1.000 | 0.510 | 1.000 | 1.000 |
| medgemma1.5:4b | median_smooth | spatial | 100 | 0.510 | 0.010 | [0.500, 0.533] | 0.020 | 1.000 | 0.520 | 1.000 | 1.000 |
| medgemma1.5:4b | original | baseline | 100 | 0.500 |  | [0.500, 0.500] | 0.000 | 1.000 | 0.510 |  | 1.000 |

![balanced accuracy](balanced_accuracy.png)
