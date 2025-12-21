# ViT Model Card (Demo)

## Model
- Type: Image classification (Vision Transformer)
- Backbone: google/vit-base-patch16-224
- Fine-tuned weights: models/vit_model.pt
- Classes: airplane, cat, dog

## Data
- Source dataset folder: vit-data/
- Pipeline flow:
  - Ingest: vit-data/* -> data/raw/*
  - Validate + triage: data/raw/* -> data/validated/* (bad -> data/failed/*)
- This repo uses a small demo dataset for reproducible local runs.

## Training
- Config: configs/train_vit.yaml
- Output artifacts:
  - Metrics JSON: outputs/vit/metrics.json
  - Confusion matrix PNG: outputs/vit/confusion_matrix.png
  - Weights: models/vit_model.pt

## Evaluation (latest run)
- Accuracy: see outputs/vit/metrics.json
- Macro F1 / Weighted F1: see outputs/vit/metrics.json

## Serving
- API config: configs/serve_api.yaml
- Endpoints:
  - GET /health
  - POST /predict_vit
  - GET /metrics

## Monitoring
- Prometheus scrapes FastAPI /metrics (infra/prometheus.yml)
- Grafana can plot:
  - vit_last_accuracy
  - vit_macro_f1, vit_weighted_f1
  - vit_class_precision{class_name="..."} etc.

## Governance + Logs
- Ingest:
  - logs/governance/ingest_log.jsonl
  - logs/governance/ingest_summary.json
- Validation:
  - logs/validation/validate_vit_detailed_<run_id>.jsonl
  - logs/validation/validate_vit_summary_<run_id>.json
- Predictions:
  - logs/predictions/predictions.jsonl

## YOLO hooks (placeholder)
- /health exposes yolo.enabled=false
- Prediction schema includes model_type
- Airflow DAG + Kubeflow pipeline include a YOLO placeholder step
