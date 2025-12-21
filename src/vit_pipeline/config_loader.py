import yaml
from typing import Dict, Any

def load_config(path: str) -> Dict[str, Any]:
    with open(path,"r") as f:
        cfg = yaml.safe_load(f)
    training = cfg.get("training", {})
    if "learning_rate" in training:
        training["learning_rate"] = float(training["learning_rate"])
    return cfg
