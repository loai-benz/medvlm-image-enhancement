# Effect of unparsed answers (post-hoc check)

| condition | unparsed scored as | n | original BA | condition BA | fixed | broken | McNemar p |
|---|---|---|---|---|---|---|---|
| lung_window | wrong (protocol) | 662 | 0.752 | 0.630 | 31 | 111 | 0.000 |
| lung_window | TB | 662 | 0.822 | 0.716 | 32 | 101 | 0.000 |
| lung_window | Normal | 662 | 0.768 | 0.741 | 31 | 49 | 0.057 |
| lung_window | left out | 494 | 0.828 | 0.791 | 7 | 25 | 0.002 |
| smooth_clahe_mild_lungs | wrong (protocol) | 662 | 0.752 | 0.793 | 52 | 24 | 0.002 |
| smooth_clahe_mild_lungs | TB | 662 | 0.822 | 0.815 | 24 | 28 | 0.678 |
| smooth_clahe_mild_lungs | Normal | 662 | 0.768 | 0.808 | 51 | 23 | 0.002 |
| smooth_clahe_mild_lungs | left out | 589 | 0.823 | 0.820 | 14 | 17 | 0.720 |
