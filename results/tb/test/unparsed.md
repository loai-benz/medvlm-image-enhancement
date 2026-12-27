# Effect of unparsed answers (post-hoc check)

| condition | unparsed scored as | n | original BA | condition BA | fixed | broken | McNemar p |
|---|---|---|---|---|---|---|---|
| lung_window | wrong (protocol) | 69 | 0.931 | 0.983 | 3 | 0 | 0.250 |
| lung_window | TB | 69 | 0.966 | 0.983 | 1 | 0 | 1.000 |
| lung_window | Normal | 69 | 0.931 | 0.983 | 3 | 0 | 0.250 |
| lung_window | left out | 67 | 0.963 | 0.981 | 1 | 0 | 1.000 |
| smooth | wrong (protocol) | 69 | 0.931 | 0.931 | 1 | 1 | 1.000 |
| smooth | TB | 69 | 0.966 | 0.948 | 0 | 1 | 1.000 |
| smooth | Normal | 69 | 0.931 | 0.931 | 1 | 1 | 1.000 |
| smooth | left out | 67 | 0.963 | 0.944 | 0 | 1 | 1.000 |
| smooth_clahe_mild_lungs | wrong (protocol) | 69 | 0.931 | 0.966 | 2 | 0 | 0.500 |
| smooth_clahe_mild_lungs | TB | 69 | 0.966 | 0.966 | 0 | 0 | 1.000 |
| smooth_clahe_mild_lungs | Normal | 69 | 0.931 | 0.966 | 2 | 0 | 0.500 |
| smooth_clahe_mild_lungs | left out | 67 | 0.963 | 0.963 | 0 | 0 | 1.000 |
| crop_smooth | wrong (protocol) | 69 | 0.931 | 0.936 | 2 | 2 | 1.000 |
| crop_smooth | TB | 69 | 0.966 | 0.936 | 0 | 2 | 0.500 |
| crop_smooth | Normal | 69 | 0.931 | 0.948 | 2 | 1 | 1.000 |
| crop_smooth | left out | 66 | 0.963 | 0.944 | 0 | 1 | 1.000 |
