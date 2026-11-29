# MindCheck Evaluation Metrics

### MindCheck History ResNet (8-ply)

| Metric | Value |
|--------|-------|
| Accuracy       | 0.2520 |
| Macro F1       | 0.1970 |
| Macro Precision | 0.3950 |
| Macro Recall   | 0.2618 |

| Class | P | R | F1 | Support |
|-------|---|---|----|---------|
| K_STORM | 0.107 | 0.214 | 0.143 | 14 |
| Q_EXP | 0.211 | 0.556 | 0.306 | 27 |
| OUTPOST | 0.333 | 0.077 | 0.125 | 13 |
| ROOK_FILE | 1.000 | 0.053 | 0.101 | 75 |
| CHAIN_UNDERMINE | 0.455 | 0.085 | 0.143 | 59 |
| NO_PLAN | 0.264 | 0.586 | 0.364 | 58 |

### Single-Board ResNet Baseline (1-ply)

| Metric | Value |
|--------|-------|
| Accuracy       | 0.1626 |
| Macro F1       | 0.0663 |
| Macro Precision | 0.0517 |
| Macro Recall   | 0.1133 |

| Class | P | R | F1 | Support |
|-------|---|---|----|---------|
| K_STORM | 0.000 | 0.000 | 0.000 | 14 |
| Q_EXP | 0.000 | 0.000 | 0.000 | 27 |
| OUTPOST | 0.000 | 0.000 | 0.000 | 13 |
| ROOK_FILE | 0.000 | 0.000 | 0.000 | 75 |
| CHAIN_UNDERMINE | 0.180 | 0.559 | 0.273 | 59 |
| NO_PLAN | 0.130 | 0.121 | 0.125 | 58 |

### Rule-Only Symbolic Detector

| Metric | Value |
|--------|-------|
| Accuracy       | 0.2561 |
| Macro F1       | 0.1715 |
| Macro Precision | 0.2455 |
| Macro Recall   | 0.2533 |

| Class | P | R | F1 | Support |
|-------|---|---|----|---------|
| K_STORM | 0.000 | 0.000 | 0.000 | 14 |
| Q_EXP | 0.348 | 0.296 | 0.320 | 27 |
| OUTPOST | 0.116 | 0.385 | 0.179 | 13 |
| ROOK_FILE | 0.750 | 0.080 | 0.145 | 75 |
| CHAIN_UNDERMINE | 0.000 | 0.000 | 0.000 | 59 |
| NO_PLAN | 0.259 | 0.759 | 0.386 | 58 |

### Neural-Rule Hybrid (α=0.70)

| Metric | Value |
|--------|-------|
| Accuracy       | 0.2276 |
| Macro F1       | 0.1643 |
| Macro Precision | 0.2877 |
| Macro Recall   | 0.2422 |

| Class | P | R | F1 | Support |
|-------|---|---|----|---------|
| K_STORM | 0.125 | 0.214 | 0.158 | 14 |
| Q_EXP | 0.219 | 0.518 | 0.308 | 27 |
| OUTPOST | 0.143 | 0.077 | 0.100 | 13 |
| ROOK_FILE | 1.000 | 0.040 | 0.077 | 75 |
| CHAIN_UNDERMINE | 0.000 | 0.000 | 0.000 | 59 |
| NO_PLAN | 0.240 | 0.603 | 0.343 | 58 |
