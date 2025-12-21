# ViT Level 2++ (GCP VM) — ViT-only (YOLO hooks kept)

This repo implements a config-driven MLOps pipeline for a ViT image classifier:
- Ingest -> Validate/Triage -> Train -> Serve (FastAPI) -> Monitor (Prometheus + Grafana) -> Report
- CI gate blocks training if the pipeline fails
- Airflow DAG artifact + Kubeflow compiled YAML artifact included
- YOLO is intentionally skipped for speed, but hooks are kept for later integration

---

## 1) Environment Setup

```bash
python -m venv vit-env
source vit-env/bin/activate
pip install -r requirements.txt
pip install -e .

source vit-env/bin/activate
python scripts/ingest_data.py --config configs/ingest_data.yaml
python scripts/validate_vit_data.py --config configs/validate_vit.yaml
python scripts/train_vit.py --config configs/train_vit.yaml
python scripts/generate_run_report.py

