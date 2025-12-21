from datetime import datetime

from airflow import DAG
from airflow.operators.bash import BashOperator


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
            "cd /home/helloksanand86/projects/vit-level2-gcp && "
            "source vit-env/bin/activate && "
            "python scripts/ingest_data.py --config configs/ingest_data.yaml"
        ),
    )

    validate = BashOperator(
        task_id="validate_vit_data",
        bash_command=(
            "cd /home/helloksanand86/projects/vit-level2-gcp && "
            "source vit-env/bin/activate && "
            "python scripts/validate_vit_data.py --config configs/validate_vit.yaml"
        ),
    )

    train_vit = BashOperator(
        task_id="train_vit",
        bash_command=(
            "cd /home/helloksanand86/projects/vit-level2-gcp && "
            "source vit-env/bin/activate && "
            "python scripts/train_vit.py --config configs/train_vit.yaml"
        ),
    )

    generate_report = BashOperator(
        task_id="generate_run_report",
        bash_command=(
            "cd /home/helloksanand86/projects/vit-level2-gcp && "
            "source vit-env/bin/activate && "
            "python scripts/generate_run_report.py"
        ),
    )

    yolo_placeholder = BashOperator(
        task_id="yolo_placeholder",
        bash_command='echo "YOLO skipped for now (hooks exist in config/log schema)."',
    )

    ingest >> validate >> train_vit >> generate_report >> yolo_placeholder
