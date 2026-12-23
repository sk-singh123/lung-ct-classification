# Measured results

**Exploratory image-level experiment. No claim of unseen-patient performance or clinical readiness.**

All classification metrics below are per deduplicated test slice. The test set was used only after the validation selection was locked.

Preferred model: **densenet121**. Rule: Highest validation macro F1; exact ties resolved by smaller parameter count. No test metrics used.

| Model | Best validation macro F1 | Test accuracy | Test macro precision | Test macro recall | Test macro F1 |
|---|---:|---:|---:|---:|---:|
| cnn | 0.5649 | 0.5448 | 0.3639 | 0.4046 | 0.3762 |
| resnet18 | 0.5889 | 0.7724 | 0.7639 | 0.7708 | 0.6676 |
| densenet121 | 0.6631 | 0.8345 | 0.7634 | 0.7569 | 0.7502 |

| Model | Training seconds | Model median ms | Model p95 ms | Preprocessing median ms | Parameters | Checkpoint MB |
|---|---:|---:|---:|---:|---:|---:|
| cnn | 90.07 | 5.86 | 6.26 | 4.68 | 23,779 | 0.099 |
| resnet18 | 406.26 | 31.94 | 35.82 | 4.94 | 11,178,051 | 44.784 |
| densenet121 | 950.29 | 90.49 | 103.91 | 4.66 | 6,956,931 | 28.383 |

Timing uses batch one in FP32. Model time excludes preprocessing and host-to-device transfer. Hardware and timing settings are recorded in each metrics.json; compare models only when these match.

## cnn

| Class | Precision | Recall | F1 | Support | OVR AUC |
|---|---:|---:|---:|---:|---:|
| normal | 0.3973 | 0.6042 | 0.4793 | 48 | 0.7869 |
| benign | 0.0000 | 0.0000 | 0.0000 | 15 | 0.5949 |
| malignant | 0.6944 | 0.6098 | 0.6494 | 82 | 0.5997 |

Confusion matrix (rows true, columns predicted; order normal, benign, malignant):

```text
[29, 0, 19]
[12, 0, 3]
[32, 0, 50]
```

Confidence interval status: Unavailable: reliable patient IDs are missing; no independent-slice confidence interval substituted.

## resnet18

| Class | Precision | Recall | F1 | Support | OVR AUC |
|---|---:|---:|---:|---:|---:|
| normal | 1.0000 | 0.3125 | 0.4762 | 48 | 0.8969 |
| benign | 0.4286 | 1.0000 | 0.6000 | 15 | 0.9774 |
| malignant | 0.8632 | 1.0000 | 0.9266 | 82 | 0.9654 |

Confusion matrix (rows true, columns predicted; order normal, benign, malignant):

```text
[15, 20, 13]
[0, 15, 0]
[0, 0, 82]
```

Confidence interval status: Unavailable: reliable patient IDs are missing; no independent-slice confidence interval substituted.

## densenet121

| Class | Precision | Recall | F1 | Support | OVR AUC |
|---|---:|---:|---:|---:|---:|
| normal | 0.8529 | 0.6042 | 0.7073 | 48 | 0.8991 |
| benign | 0.5556 | 0.6667 | 0.6061 | 15 | 0.9190 |
| malignant | 0.8817 | 1.0000 | 0.9371 | 82 | 0.9727 |

Confusion matrix (rows true, columns predicted; order normal, benign, malignant):

```text
[29, 8, 11]
[5, 10, 0]
[0, 0, 82]
```

Confidence interval status: Unavailable: reliable patient IDs are missing; no independent-slice confidence interval substituted.

## Interpretation limits

Predeclared epoch budgets: {'cnn': 5, 'resnet18': 5, 'densenet121': 5}.

This is an initial, limited-budget comparison, not proof that any architecture has reached its best performance. Unknown patient overlap, source-specific shortcuts, a small benign test class, and a single seeded split limit interpretation. Test results must not be reused to tune this experiment. Grad-CAM provides attribution, not lesion validation.
