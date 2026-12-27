# TB screening, automatic lung masks (montgomery)

Question: *Does this chest X-ray show signs of tuberculosis? Answer only: TB or Normal*

138 X-rays (58 TB, 80 normal). Balanced accuracy = mean of sensitivity and specificity; CI = 95% bootstrap over X-rays; p_vs_original = exact McNemar test against the original images (same model, same X-rays). Unparsed answers count as wrong.

Automatic lung masks (`tb/lungs.py`); segmentation failed on 2 X-rays (whole image used).

- `lung_window` minus `original`: balanced accuracy -0.041, 95% paired bootstrap CI [-0.092, +0.018]
- `smooth_clahe_mild_lungs` minus `original`: balanced accuracy +0.043, 95% paired bootstrap CI [+0.014, +0.083]

| model | condition | n | balanced_accuracy | ci | sensitivity | specificity | accuracy | p_vs_original | parsed |
|---|---|---|---|---|---|---|---|---|---|
| medgemma1.5:4b | original | 138 | 0.879 | [0.821, 0.932] | 0.759 | 1.000 | 0.899 |  | 0.971 |
| medgemma1.5:4b | lung_window | 138 | 0.839 | [0.773, 0.904] | 0.828 | 0.850 | 0.841 | 0.096 | 0.877 |
| medgemma1.5:4b | smooth_clahe_mild_lungs | 138 | 0.922 | [0.875, 0.968] | 0.845 | 1.000 | 0.935 | 0.062 | 1.000 |

![balanced accuracy](balanced_accuracy.png)
