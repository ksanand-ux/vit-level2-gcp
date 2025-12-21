from kfp import dsl
from kfp.compiler import Compiler


@dsl.component
def ingest_op() -> str:
    return "ingest: use scripts/ingest_data.py --config configs/ingest_data.yaml"


@dsl.component
def validate_op() -> str:
    return "validate: use scripts/validate_vit_data.py --config configs/validate_vit.yaml"


@dsl.component
def train_vit_op() -> str:
    return "train_vit: use scripts/train_vit.py --config configs/train_vit.yaml"


@dsl.component
def report_op() -> str:
    return "report: use scripts/generate_run_report.py"


@dsl.component
def yolo_placeholder_op() -> str:
    return "yolo: skipped (hook placeholder)"


@dsl.pipeline(
    name="vit-level2-pipeline",
    description="ViT pipeline (ingest->validate->train->report) with YOLO placeholder",
)
def vit_pipeline():
    a = ingest_op()
    b = validate_op().after(a)
    c = train_vit_op().after(b)
    d = report_op().after(c)
    _ = yolo_placeholder_op().after(d)


if __name__ == "__main__":
    Compiler().compile(
        pipeline_func=vit_pipeline,
        package_path="pipelines/pipeline.yaml",
    )
