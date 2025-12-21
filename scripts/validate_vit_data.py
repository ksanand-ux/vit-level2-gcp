import argparse  # CLI args
import json  # pretty print
import sys  # exit codes

from vit_pipeline.config_loader import load_config  # YAML -> dict
from vit_pipeline.validate_vit_core import validate_and_triage  # core logic


def main() -> int:  # entry
    p = argparse.ArgumentParser()  # parser
    p.add_argument("--config", default="configs/validate_vit.yaml")  # config path
    args = p.parse_args()  # parse args

    cfg = load_config(args.config)  # load cfg
    ok, summary = validate_and_triage(cfg)  # run validator

    print(json.dumps(summary, indent=2))  # show summary
    return 0 if ok else 1  # CI-friendly exit


if __name__ == "__main__":  # run only when executed as a script
    raise SystemExit(main())  # exit with proper code
