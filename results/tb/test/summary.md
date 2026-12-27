# TB screening on chest X-rays (test split)

Question: *Does this chest X-ray show signs of tuberculosis? Answer only: TB or Normal*

69 X-rays (29 TB, 40 normal). Balanced accuracy = mean of sensitivity and specificity; CI = 95% bootstrap over X-rays; p_vs_original = exact McNemar test against the original images (same model, same X-rays). Unparsed answers count as wrong.

| model | condition | n | balanced_accuracy | ci | sensitivity | specificity | accuracy | p_vs_original | parsed |
|---|---|---|---|---|---|---|---|---|---|
| medgemma1.5:4b | original | 69 | 0.931 | [0.865, 0.984] | 0.862 | 1.000 | 0.942 |  | 0.971 |
| medgemma1.5:4b | lung_window | 69 | 0.983 | [0.944, 1.000] | 0.966 | 1.000 | 0.986 | 0.250 | 1.000 |
| medgemma1.5:4b | smooth | 69 | 0.931 | [0.867, 0.984] | 0.862 | 1.000 | 0.942 | 1.000 | 0.986 |
| medgemma1.5:4b | smooth_clahe_mild_lungs | 69 | 0.966 | [0.914, 1.000] | 0.931 | 1.000 | 0.971 | 0.500 | 1.000 |
| medgemma1.5:4b | crop_smooth | 69 | 0.936 | [0.870, 0.989] | 0.897 | 0.975 | 0.942 | 1.000 | 0.986 |

![balanced accuracy](balanced_accuracy.png)
