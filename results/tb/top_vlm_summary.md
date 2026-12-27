# Our enhanced images on the best published VLMs, and on a general one (OpenCLIP)

## chexficient

Shenzhen, original images: AUROC 0.949 (published 0.950). Montgomery pick: `unsharp`.

| Primary comparison | AUROC | Difference to original [97.5% CI] | Confirmed gain |
|---|---|---|---|
| smooth_clahe_mild_lungs | 0.930 | -0.019 [-0.036, -0.003] | no |
| unsharp | 0.931 | -0.018 [-0.030, -0.007] | no |

Exploratory: 3 of the other 21 techniques have a higher AUROC than the original images.

## medsiglip

Shenzhen, original images: AUROC 0.907 (published 0.907). Montgomery pick: `unsharp`.

| Primary comparison | AUROC | Difference to original [97.5% CI] | Confirmed gain |
|---|---|---|---|
| smooth_clahe_mild_lungs | 0.908 | +0.001 [-0.010, +0.011] | no |
| unsharp | 0.903 | -0.003 [-0.009, +0.002] | no |

Exploratory: 8 of the other 21 techniques have a higher AUROC than the original images.

## openclip

Shenzhen, original images: AUROC 0.617 (published 0.623). Montgomery pick: `clahe_lungs`.

| Primary comparison | AUROC | Difference to original [97.5% CI] | Confirmed gain |
|---|---|---|---|
| smooth_clahe_mild_lungs | 0.615 | -0.002 [-0.018, +0.014] | no |
| clahe_lungs | 0.582 | -0.035 [-0.055, -0.014] | no |

Exploratory: 7 of the other 21 techniques have a higher AUROC than the original images.
