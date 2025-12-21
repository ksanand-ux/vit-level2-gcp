from __future__ import annotations

import hashlib
import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Tuple


def _now_run_id() -> str:
    return time.strftime("%Y%m%d_%H%M%S")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _safe_mkdir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _norm_exts(exts: list[str]) -> set[str]:
    return {e.lower().strip() for e in exts}


def _is_allowed_ext(p: Path, allowed: set[str]) -> bool:
    return p.suffix.lower() in allowed


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _copy_or_move(src: Path, dst: Path, action: str, on_conflict: str) -> Tuple[str, str | None]:
    _safe_mkdir(dst.parent)
    if dst.exists():
        if on_conflict == "skip":
            return "skipped", "destination_exists"
        if on_conflict == "overwrite":
            dst.unlink()
        else:
            return "skipped", f"unknown_on_conflict={on_conflict}"
    if action == "move":
        shutil.move(str(src), str(dst))
        return "moved", None
    shutil.copy2(str(src), str(dst))
    return "copied", None


def run_data_ingest(cfg: Dict[str, Any]) -> Tuple[bool, Dict[str, Any]]:
    run_id = _now_run_id()
    started_at = _utc_now_iso()

    dataset_version = str(cfg.get("run", {}).get("dataset_version", "unknown"))
    uploader_id = str(cfg.get("run", {}).get("uploader_id", "unknown"))

    source_base = Path(cfg["data"]["source_base_dir"])
    target_raw_base = Path(cfg["data"]["target_raw_base_dir"])

    allowed_ext = _norm_exts(list(cfg.get("policy", {}).get("allowed_ext", [".png", ".jpg", ".jpeg"])))
    action = str(cfg.get("policy", {}).get("action", "copy")).lower()
    on_conflict = str(cfg.get("policy", {}).get("on_conflict", "overwrite")).lower()
    compute_sha256 = bool(cfg.get("policy", {}).get("compute_sha256", False))
    fail_if_no_files = bool(cfg.get("policy", {}).get("fail_if_no_files", True))

    governance_dir = Path(cfg.get("logs", {}).get("governance_dir", "logs/governance"))
    ingest_log_file = str(cfg.get("logs", {}).get("ingest_log_file", "ingest_log.jsonl"))
    ingest_summary_file = str(cfg.get("logs", {}).get("ingest_summary_file", "ingest_summary.json"))

    _safe_mkdir(governance_dir)
    log_jsonl_path = governance_dir / ingest_log_file
    summary_path = governance_dir / ingest_summary_file

    problems: list[str] = []
    src_train = source_base / "train"
    src_val = source_base / "val"
    if not src_train.exists():
        problems.append(f"missing source dir: {src_train}")
    if not src_val.exists():
        problems.append(f"missing source dir: {src_val}")

    total_seen = 0
    total_written = 0
    total_skipped = 0
    total_disallowed = 0

    written_by_split: Dict[str, int] = {"train": 0, "val": 0}
    written_by_class: Dict[str, Dict[str, int]] = {"train": {}, "val": {}}

    if problems:
        summary = {
            "run_id": run_id,
            "started_at_utc": started_at,
            "finished_at_utc": _utc_now_iso(),
            "passed": False,
            "dataset_version": dataset_version,
            "uploader_id": uploader_id,
            "source_base_dir": str(source_base),
            "target_raw_base_dir": str(target_raw_base),
            "problems": problems,
            "log_jsonl_path": str(log_jsonl_path),
            "summary_path": str(summary_path),
        }
        with summary_path.open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        return False, summary

    classes = sorted([d.name for d in src_train.iterdir() if d.is_dir()])
    if not classes:
        problems.append("no class folders found under source train dir")

    for c in classes:
        if not (src_val / c).exists():
            problems.append(f"missing class folder in source val: {src_val / c}")

    with log_jsonl_path.open("a", encoding="utf-8") as f_log:
        for split, src_root in [("train", src_train), ("val", src_val)]:
            for cls in classes:
                src_cls = src_root / cls
                if not src_cls.exists():
                    continue
                dst_cls = target_raw_base / split / cls
                _safe_mkdir(dst_cls)

                written_by_class[split].setdefault(cls, 0)

                for src in sorted(src_cls.iterdir()):
                    if not src.is_file():
                        continue

                    if not _is_allowed_ext(src, allowed_ext):
                        total_disallowed += 1
                        record = {
                            "run_id": run_id,
                            "event": "ingest_file",
                            "at_utc": _utc_now_iso(),
                            "dataset_version": dataset_version,
                            "uploader_id": uploader_id,
                            "split": split,
                            "class": cls,
                            "src": str(src),
                            "dst": None,
                            "status": "skipped",
                            "reason": "disallowed_ext",
                            "ext": src.suffix.lower(),
                        }
                        f_log.write(json.dumps(record, ensure_ascii=False) + "\n")
                        continue

                    total_seen += 1

                    dst = dst_cls / src.name
                    op, op_reason = _copy_or_move(src, dst, action, on_conflict)

                    sha256 = _sha256_file(dst) if (compute_sha256 and op != "skipped") else None
                    size_bytes = int(dst.stat().st_size) if (op != "skipped" and dst.exists()) else None

                    if op == "skipped":
                        total_skipped += 1
                    else:
                        total_written += 1
                        written_by_split[split] += 1
                        written_by_class[split][cls] += 1

                    record = {
                        "run_id": run_id,
                        "event": "ingest_file",
                        "at_utc": _utc_now_iso(),
                        "dataset_version": dataset_version,
                        "uploader_id": uploader_id,
                        "split": split,
                        "class": cls,
                        "src": str(src),
                        "dst": str(dst) if op != "skipped" else None,
                        "status": op,
                        "reason": op_reason,
                        "ext": src.suffix.lower(),
                        "size_bytes": size_bytes,
                        "sha256": sha256,
                    }
                    f_log.write(json.dumps(record, ensure_ascii=False) + "\n")

    finished_at = _utc_now_iso()

    passed = True
    if fail_if_no_files and total_written == 0:
        passed = False
        problems.append("no files were ingested into data/raw (total_written == 0)")

    if problems and "missing source dir" in " ".join(problems):
        passed = False

    summary = {
        "run_id": run_id,
        "started_at_utc": started_at,
        "finished_at_utc": finished_at,
        "passed": passed,
        "dataset_version": dataset_version,
        "uploader_id": uploader_id,
        "source_base_dir": str(source_base),
        "target_raw_base_dir": str(target_raw_base),
        "policy": {
            "allowed_ext": sorted(list(allowed_ext)),
            "action": action,
            "on_conflict": on_conflict,
            "compute_sha256": compute_sha256,
            "fail_if_no_files": fail_if_no_files,
        },
        "classes": classes,
        "total_seen_allowed_ext": total_seen,
        "total_written": total_written,
        "total_skipped": total_skipped,
        "total_disallowed_ext_skipped": total_disallowed,
        "written_by_split": written_by_split,
        "written_by_class": written_by_class,
        "problems": problems,
        "log_jsonl_path": str(log_jsonl_path),
        "summary_path": str(summary_path),
    }

    with summary_path.open("w", encoding="utf-8") as f_sum:
        json.dump(summary, f_sum, indent=2, ensure_ascii=False)

    return bool(passed), summary
