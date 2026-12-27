# TB screening, automatic lung masks (shenzhen)

Question: *Does this chest X-ray show signs of tuberculosis? Answer only: TB or Normal*

662 X-rays (336 TB, 326 normal). Balanced accuracy = mean of sensitivity and specificity; CI = 95% bootstrap over X-rays; p_vs_original = exact McNemar test against the original images (same model, same X-rays). Unparsed answers count as wrong.

Automatic lung masks (`tb/lungs.py`); segmentation failed on 5 X-rays (whole image used).

- `lung_window` minus `original`: balanced accuracy -0.122, 95% paired bootstrap CI [-0.156, -0.088]
- `smooth_clahe_mild_lungs` minus `original`: balanced accuracy +0.041, 95% paired bootstrap CI [+0.016, +0.065]

| model | condition | n | balanced_accuracy | ci | sensitivity | specificity | accuracy | p_vs_original | parsed |
|---|---|---|---|---|---|---|---|---|---|
| medgemma1.5:4b | original | 662 | 0.752 | [0.723, 0.780] | 0.551 | 0.954 | 0.749 |  | 0.914 |
| medgemma1.5:4b | lung_window | 662 | 0.630 | [0.594, 0.666] | 0.512 | 0.748 | 0.628 | 0.000 | 0.804 |
| medgemma1.5:4b | smooth_clahe_mild_lungs | 662 | 0.793 | [0.760, 0.822] | 0.690 | 0.896 | 0.792 | 0.002 | 0.962 |

![balanced accuracy](balanced_accuracy.png)
