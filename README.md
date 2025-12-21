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


## 2) Run the pipeline (local)
source vit-env/bin/activate
python scripts/ingest_data.py --config configs/ingest_data.yaml
python scripts/validate_vit_data.py --config configs/validate_vit.yaml
python scripts/train_vit.py --config configs/train_vit.yaml
python scripts/generate_run_report.py

Outputs (generated locally):

Training metrics: outputs/vit/metrics.json

Confusion matrix: outputs/vit/confusion_matrix.png

Model weights: models/vit_model.pt

Run report:

reports/run_report.md

reports/run_report.png


## 3) Serve the model (FastAPI)
Run manually
source vit-env/bin/activate
python scripts/serve_api.py --config configs/serve_api.yaml


API will be available at:

http://127.0.0.1:8000

Health check
curl -s http://127.0.0.1:8000/health | python -m json.tool

Prediction
SAMPLE=$(find data/validated/val -type f | head -n 1)

curl -s -X POST "http://127.0.0.1:8000/predict_vit" \
  -H "X-UPLOADER-ID: manual_local" \
  -F "file=@${SAMPLE}" | python -m json.tool


Prediction logs:

logs/predictions/predictions.jsonl

## 4) Run the API as a service (systemd)

A systemd unit can be used so the API survives SSH disconnects / reboots.

Example service name:

vit-api.service

Useful commands:

sudo systemctl enable --now vit-api
sudo systemctl status vit-api --no-pager -l
sudo systemctl restart vit-api

## 5) Monitoring (Prometheus + Grafana)
Start monitoring stack
sudo docker-compose -f infra/docker-compose.yml up -d
sudo docker ps --format "table {{.Names}}\t{{.Status}}\t{{.Ports}}"


Prometheus:

http://127.0.0.1:9090

Grafana:

http://127.0.0.1:3000

FastAPI metrics endpoint:

http://127.0.0.1:8000/metrics

Example metrics exposed (training metrics exported as Prometheus gauges):

vit_last_accuracy

vit_macro_f1

vit_weighted_f1

vit_class_precision{class_name="..."}

vit_class_recall{class_name="..."}

vit_class_f1{class_name="..."}

vit_class_support{class_name="..."}

Quick Prometheus query test:

curl -s "http://127.0.0.1:9090/api/v1/query?query=vit_last_accuracy" | python -m json.tool

## 6) CI gate (GitHub Actions)

CI workflow:

.github/workflows/vit_ci.yml

What CI does:

Runs ingest -> validate -> train

Fails the workflow if pipeline fails (example: missing data, validation failure, training gate failure)

## 7) Orchestration artifacts
Airflow DAG (artifact)

DAG file:

orchestration/airflow/dags/vit_pipeline_dag.py

DAG flow:

ingest -> validate -> train -> report -> YOLO placeholder

This repo includes the DAG artifact for portfolio/demo purposes.

Kubeflow (KFP) compiled YAML artifact

Pipeline source:

pipelines/kfp_pipeline.py

Compiled pipeline artifact:

pipelines/pipeline.yaml

To regenerate the compiled YAML:

source vit-env/bin/activate
python pipelines/kfp_pipeline.py

## 8) YOLO hooks (placeholder only)

YOLO is intentionally skipped in this repo to finish the ViT pipeline end-to-end faster.

Hooks kept for future YOLO integration:

/health includes: "yolo": {"enabled": false}

prediction schema logs include model_type (today: "vit", later: "yolo")

Airflow DAG includes a YOLO placeholder task

Kubeflow pipeline includes a YOLO placeholder component

## 9) Docs

Model card:

docs/model_card_vit.md


## 10) Artifacts

-  **Latest Run Report (PNG):** `docs/reports/run_report.png`
-  **Latest Run Report (Markdown):** `docs/reports/run_report.md`
-  **Model Card:** `docs/model_card_vit.md`
-  **Airflow DAG (pipeline representation):** `orchestration/airflow/dags/vit_pipeline_dag.py`
-  **Kubeflow Pipeline YAML (compiled artifact):** `pipelines/pipeline.yaml`
-  **Kubeflow Pipeline Source:** `pipelines/kfp_pipeline.py`
