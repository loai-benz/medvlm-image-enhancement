# TB screening on chest X-rays (dev split)

Question: *Does this chest X-ray show signs of tuberculosis? Answer only: TB or Normal*

69 X-rays (29 TB, 40 normal). Balanced accuracy = mean of sensitivity and specificity; CI = 95% bootstrap over X-rays; p_vs_original = exact McNemar test against the original images (same model, same X-rays). Unparsed answers count as wrong.

| model | condition | n | balanced_accuracy | ci | sensitivity | specificity | accuracy | p_vs_original | parsed |
|---|---|---|---|---|---|---|---|---|---|
| medgemma1.5:4b | original | 69 | 0.828 | [0.741, 0.911] | 0.655 | 1.000 | 0.855 |  | 0.971 |
| medgemma1.5:4b | stretch | 69 | 0.828 | [0.741, 0.911] | 0.655 | 1.000 | 0.855 | 1.000 | 0.971 |
| medgemma1.5:4b | hist_eq | 69 | 0.815 | [0.721, 0.912] | 0.655 | 0.975 | 0.841 | 1.000 | 0.942 |
| medgemma1.5:4b | gamma_0.7 | 69 | 0.828 | [0.741, 0.911] | 0.655 | 1.000 | 0.855 | 1.000 | 0.971 |
| medgemma1.5:4b | gamma_1.5 | 69 | 0.828 | [0.741, 0.911] | 0.655 | 1.000 | 0.855 | 1.000 | 0.971 |
| medgemma1.5:4b | clahe | 69 | 0.804 | [0.704, 0.897] | 0.759 | 0.850 | 0.812 | 0.508 | 0.884 |
| medgemma1.5:4b | smooth | 69 | 0.862 | [0.780, 0.941] | 0.724 | 1.000 | 0.884 | 0.500 | 1.000 |
| medgemma1.5:4b | median3 | 69 | 0.828 | [0.741, 0.911] | 0.655 | 1.000 | 0.855 | 1.000 | 0.971 |
| medgemma1.5:4b | unsharp | 69 | 0.828 | [0.741, 0.911] | 0.655 | 1.000 | 0.855 | 1.000 | 0.971 |
| medgemma1.5:4b | hist_eq_lungs | 69 | 0.819 | [0.724, 0.905] | 0.862 | 0.775 | 0.812 | 0.607 | 0.942 |
| medgemma1.5:4b | clahe_lungs | 69 | 0.836 | [0.741, 0.918] | 0.897 | 0.775 | 0.826 | 0.804 | 0.928 |
| medgemma1.5:4b | unsharp_lungs | 69 | 0.828 | [0.741, 0.911] | 0.655 | 1.000 | 0.855 | 1.000 | 0.971 |
| medgemma1.5:4b | clahe_lungs_blend | 69 | 0.850 | [0.761, 0.932] | 0.724 | 0.975 | 0.870 | 1.000 | 0.957 |
| medgemma1.5:4b | clahe_mild_lungs | 69 | 0.845 | [0.759, 0.926] | 0.690 | 1.000 | 0.870 | 1.000 | 0.957 |
| medgemma1.5:4b | smooth_clahe_mild_lungs | 69 | 0.879 | [0.800, 0.950] | 0.759 | 1.000 | 0.899 | 0.250 | 1.000 |
| medgemma1.5:4b | dim_outside | 69 | 0.872 | [0.789, 0.946] | 0.793 | 0.950 | 0.884 | 0.688 | 0.971 |
| medgemma1.5:4b | crop_clahe_mild | 69 | 0.845 | [0.759, 0.926] | 0.690 | 1.000 | 0.870 | 1.000 | 0.957 |
| medgemma1.5:4b | crop_lungs | 69 | 0.845 | [0.759, 0.926] | 0.690 | 1.000 | 0.870 | 1.000 | 0.957 |
| medgemma1.5:4b | crop_smooth | 69 | 0.884 | [0.803, 0.950] | 0.793 | 0.975 | 0.899 | 0.375 | 0.971 |
| medgemma1.5:4b | crop_lung_window | 69 | 0.809 | [0.706, 0.896] | 0.793 | 0.825 | 0.812 | 0.549 | 0.826 |
| medgemma1.5:4b | lung_window | 69 | 0.867 | [0.785, 0.941] | 0.759 | 0.975 | 0.884 | 0.625 | 0.957 |
| medgemma1.5:4b | lungs_only | 69 | 0.793 | [0.708, 0.883] | 0.586 | 1.000 | 0.826 | 0.500 | 1.000 |
| medgemma1.5:4b | bilateral | 69 | 0.845 | [0.759, 0.923] | 0.690 | 1.000 | 0.870 | 1.000 | 0.986 |
| medgemma1.5:4b | clahe_soft_lungs | 69 | 0.807 | [0.706, 0.897] | 0.690 | 0.925 | 0.826 | 0.625 | 0.913 |

![balanced accuracy](balanced_accuracy.png)
