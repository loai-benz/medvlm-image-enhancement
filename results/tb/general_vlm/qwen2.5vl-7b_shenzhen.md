# qwen2.5vl:7b on shenzhen, 662 X-rays

Rules: docs/tb.md, "Four other models".

| Condition | AUROC | Difference to original [95% CI] | Forced choice: BA | sens. | spec. | Free answer: BA | unparsed |
|---|---|---|---|---|---|---|---|
| original | 0.674 | – | 0.558 | 0.131 | 0.985 | 0.595 | 0 |
| hist_eq_lungs | 0.728 | +0.053 [+0.010, +0.093] | 0.668 | 0.616 | 0.721 | – | – |
| smooth_clahe_mild_lungs | 0.633 | -0.041 [-0.072, -0.011] | 0.541 | 0.107 | 0.975 | 0.575 | 0 |
