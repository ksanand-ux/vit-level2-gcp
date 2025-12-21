import argparse
import json

from vit_pipeline.config_loader import load_config
from vit_pipeline.ingest_data_core import run_data_ingest


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/ingest_data.yaml")
    args = p.parse_args()

    cfg = load_config(args.config)
    ok, summary = run_data_ingest(cfg)

    print(json.dumps(summary, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
