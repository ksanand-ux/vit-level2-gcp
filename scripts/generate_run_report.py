import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image
import matplotlib.pyplot as plt


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _safe_mkdir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _get(d: dict, *keys, default=None):
    cur = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", default="outputs/vit/metrics.json")
    ap.add_argument("--confusion", default="outputs/vit/confusion_matrix.png")
    ap.add_argument("--out_dir", default="reports")
    args = ap.parse_args()

    metrics_path = Path(args.metrics)
    cm_path = Path(args.confusion)
    out_dir = Path(args.out_dir)
    _safe_mkdir(out_dir)

    m = json.loads(metrics_path.read_text(encoding="utf-8"))
    accuracy = float(m.get("accuracy", 0.0))
    macro_f1 = float(_get(m, "macro avg", "f1-score", default=0.0))
    weighted_f1 = float(_get(m, "weighted avg", "f1-score", default=0.0))

    per_class_lines = []
    for k, v in m.items():
        if isinstance(v, dict) and "f1-score" in v and "precision" in v and "recall" in v:
            per_class_lines.append(
                f"{k}: prec={float(v['precision']):.4f}, rec={float(v['recall']):.4f}, f1={float(v['f1-score']):.4f}, support={int(v.get('support', 0))}"
            )

    ts = _utc_now()
    report_png = out_dir / "run_report.png"
    report_md = out_dir / "run_report.md"

    cm_img = Image.open(cm_path).convert("RGB")

    fig = plt.figure(figsize=(12, 10), dpi=160)
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 2])

    ax0 = fig.add_subplot(gs[0])
    ax0.axis("off")

    header = [
        "ViT Training Run Report",
        f"generated_at_utc: {ts}",
        f"metrics_path: {metrics_path.as_posix()}",
        f"confusion_matrix_path: {cm_path.as_posix()}",
        "",
        f"accuracy: {accuracy:.6f}",
        f"macro_f1: {macro_f1:.6f}",
        f"weighted_f1: {weighted_f1:.6f}",
        "",
        "per_class:",
        *per_class_lines,
    ]
    ax0.text(0.01, 0.98, "\n".join(header), va="top", ha="left", family="monospace")

    ax1 = fig.add_subplot(gs[1])
    ax1.axis("off")
    ax1.imshow(cm_img)

    fig.tight_layout()
    fig.savefig(report_png, bbox_inches="tight")
    plt.close(fig)

    md = []
    md.append("# ViT Training Run Report")
    md.append("")
    md.append(f"- generated_at_utc: `{ts}`")
    md.append(f"- metrics_path: `{metrics_path.as_posix()}`")
    md.append(f"- confusion_matrix_path: `{cm_path.as_posix()}`")
    md.append("")
    md.append("## Summary")
    md.append(f"- accuracy: **{accuracy:.6f}**")
    md.append(f"- macro_f1: **{macro_f1:.6f}**")
    md.append(f"- weighted_f1: **{weighted_f1:.6f}**")
    md.append("")
    md.append("## Per-class metrics")
    md.append("```")
    md.extend(per_class_lines)
    md.append("```")
    md.append("")
    md.append("## Confusion Matrix")
    md.append(f"![confusion_matrix]({cm_path.as_posix()})")
    md.append("")
    md.append("## Report Image")
    md.append(f"![run_report]({report_png.as_posix()})")
    md.append("")

    report_md.write_text("\n".join(md), encoding="utf-8")

    print(json.dumps(
        {
            "ok": True,
            "report_png": str(report_png),
            "report_md": str(report_md),
            "generated_at_utc": ts,
            "accuracy": accuracy,
            "macro_f1": macro_f1,
            "weighted_f1": weighted_f1,
        },
        indent=2
    ))


if __name__ == "__main__":
    main()
