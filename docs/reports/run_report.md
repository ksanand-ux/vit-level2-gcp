# ViT Training Run Report

- generated_at_utc: `2025-12-21T15:35:42+00:00`
- metrics_path: `outputs/vit/metrics.json`
- confusion_matrix_path: `outputs/vit/confusion_matrix.png`

## Summary
- accuracy: **0.966667**
- macro_f1: **0.967033**
- weighted_f1: **0.967033**

## Per-class metrics
```
airplane: prec=0.9091, rec=1.0000, f1=0.9524, support=20
cat: prec=1.0000, rec=0.9500, f1=0.9744, support=20
dog: prec=1.0000, rec=0.9500, f1=0.9744, support=20
macro avg: prec=0.9697, rec=0.9667, f1=0.9670, support=60
weighted avg: prec=0.9697, rec=0.9667, f1=0.9670, support=60
```

## Confusion Matrix
![confusion_matrix](outputs/vit/confusion_matrix.png)

## Report Image
![run_report](reports/run_report.png)
