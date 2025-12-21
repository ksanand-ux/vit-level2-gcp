import json
import time
from pathlib import Path
from typing import Any, Dict

from prometheus_client import Gauge

vit_training_metrics_loaded = Gauge("vit_training_metrics_loaded", "1 if vit training metrics loaded from JSON, else 0")
vit_training_metrics_last_loaded_ts = Gauge("vit_training_metrics_last_loaded_ts", "Unix timestamp when vit metrics were last loaded")

vit_last_accuracy = Gauge("vit_last_accuracy", "Last validation accuracy from outputs/vit/metrics.json")
vit_macro_f1 = Gauge("vit_macro_f1", "Macro average f1-score from outputs/vit/metrics.json")
vit_weighted_f1 = Gauge("vit_weighted_f1", "Weighted average f1-score from outputs/vit/metrics.json")

vit_class_precision = Gauge("vit_class_precision", "Per-class precision from outputs/vit/metrics.json", ["class_name"])
vit_class_recall = Gauge("vit_class_recall", "Per-class recall from outputs/vit/metrics.json", ["class_name"])
vit_class_f1 = Gauge("vit_class_f1", "Per-class f1-score from outputs/vit/metrics.json", ["class_name"])
vit_class_support = Gauge("vit_class_support", "Per-class support from outputs/vit/metrics.json", ["class_name"])


def refresh_vit_training_metrics(metrics_json_path: str) -> bool:
    p = Path(metrics_json_path)
    if not p.exists():
        vit_training_metrics_loaded.set(0)
        return False

    try:
        m: Dict[str, Any] = json.loads(p.read_text(encoding="utf-8"))
        acc = float(m.get("accuracy", 0.0))
        vit_last_accuracy.set(acc)

        macro = m.get("macro avg", {}) or {}
        weighted = m.get("weighted avg", {}) or {}
        vit_macro_f1.set(float(macro.get("f1-score", 0.0)))
        vit_weighted_f1.set(float(weighted.get("f1-score", 0.0)))

        for k, v in m.items():
            if k in {"accuracy", "macro avg", "weighted avg"}:
                continue
            if not isinstance(v, dict):
                continue
            vit_class_precision.labels(class_name=k).set(float(v.get("precision", 0.0)))
            vit_class_recall.labels(class_name=k).set(float(v.get("recall", 0.0)))
            vit_class_f1.labels(class_name=k).set(float(v.get("f1-score", 0.0)))
            vit_class_support.labels(class_name=k).set(float(v.get("support", 0.0)))

        vit_training_metrics_loaded.set(1)
        vit_training_metrics_last_loaded_ts.set(float(time.time()))
        return True
    except Exception:
        vit_training_metrics_loaded.set(0)
        return False
