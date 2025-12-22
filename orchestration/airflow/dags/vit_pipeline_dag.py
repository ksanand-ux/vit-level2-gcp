from datetime import datetime

from airflow import DAG
from airflow.operators.bash import BashOperator

REPO = "/home/helloksanand86/projects/vit-level2-gcp"
VENV_PY = "/opt/airflow/venvs/vitpipe/bin/python"
EXPORT_PYTHONPATH = f'export PYTHONPATH="{REPO}/src:$PYTHONPATH"'

with DAG(
    dag_id="vit_pipeline_retrain_v1",
    description="ViT pipeline: ingest -> validate -> train -> report (YOLO placeholder)",
    start_date=datetime(2025, 12, 21),
    schedule="@daily",
    catchup=False,
    tags=["vit", "mlops", "retrain", "yolo_placeholder"],
) as dag:
    ingest = BashOperator(
        task_id="ingest_data",
        bash_command=(
            f'cd {REPO} && {EXPORT_PYTHONPATH} && '
            f'{VENV_PY} scripts/ingest_data.py --config configs/ingest_data.yaml'
        ),
    )

    validate = BashOperator(
        task_id="validate_vit_data",
        bash_command=(
            f'cd {REPO} && {EXPORT_PYTHONPATH} && '
            f'{VENV_PY} scripts/validate_vit_data.py --config configs/validate_vit.yaml'
        ),
    )

    train_vit = BashOperator(
        task_id="train_vit",
        bash_command=(
            f'cd {REPO} && {EXPORT_PYTHONPATH} && '
            f'{VENV_PY} scripts/train_vit.py --config configs/train_vit.yaml'
        ),
    )

    report = BashOperator(
        task_id="generate_run_report",
        bash_command=(
            f'cd {REPO} && {EXPORT_PYTHONPATH} && '
            f'{VENV_PY} scripts/generate_run_report.py'
        ),
    )

    yolo_placeholder = BashOperator(
        task_id="yolo_placeholder",
        bash_command='echo "YOLO skipped for now (hooks exist in config/log schema)."',
    )

    ingest >> validate >> train_vit >> report >> yolo_placeholder
