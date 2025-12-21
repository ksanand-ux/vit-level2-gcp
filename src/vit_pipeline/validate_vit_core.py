import json  # write logs
import shutil  # copy/move files
import time  # run_id timestamps
from pathlib import Path  # path handling

from PIL import Image  # image verify


def _now_run_id() -> str:  # make a simple run id
    return time.strftime("%Y%m%d_%H%M%S")  # e.g. 20251218_231500


def _safe_mkdir(p: Path) -> None:  # ensure folder exists
    p.mkdir(parents=True, exist_ok=True)  # create parents too


def _is_allowed_ext(p: Path, allowed_ext: list[str]) -> bool:  # ext filter
    return p.suffix.lower() in {e.lower() for e in allowed_ext}  # normalize + check


def _pil_ok(p: Path) -> tuple[bool, str]:  # verify image is readable
    try:  # protect against corrupt files
        with Image.open(p) as im:  # open image
            im.verify()  # quick integrity check (can raise)
        with Image.open(p) as im2:  # reopen after verify()
            im2.load()  # force decode (catches truncation)
        return True, ""  # valid
    except Exception as e:  # any failure means invalid
        return False, f"{type(e).__name__}: {e}"  # return reason


def _copy_or_move(src: Path, dst: Path, action: str, on_conflict: str) -> tuple[str, str | None]:  # triage op
    _safe_mkdir(dst.parent)  # ensure destination folder exists
    if dst.exists():  # conflict handling
        if on_conflict == "skip":  # skip if already exists
            return "skipped", "destination_exists"  # record skip
        if on_conflict == "overwrite":  # overwrite existing
            dst.unlink()  # delete existing
        else:  # unknown policy
            return "skipped", f"unknown_on_conflict={on_conflict}"  # record skip
    if action == "move":  # move raw file (not recommended usually)
        shutil.move(str(src), str(dst))  # move file
        return "moved", None  # ok
    shutil.copy2(str(src), str(dst))  # copy file (keeps raw immutable)
    return "copied", None  # ok


def validate_and_triage(cfg: dict) -> tuple[bool, dict]:  # main entry (called by thin script)
    run_id = _now_run_id()  # unique-ish id for logs

    raw_base = Path(cfg["data"]["raw_base_dir"])  # data/raw
    validated_base = Path(cfg["data"]["validated_base_dir"])  # data/validated
    failed_base = Path(cfg["data"]["failed_base_dir"])  # data/failed

    raw_train = raw_base / "train"  # data/raw/train
    raw_val = raw_base / "val"  # data/raw/val

    validated_train = validated_base / "train"  # data/validated/train
    validated_val = validated_base / "val"  # data/validated/val

    failed_train = failed_base / "train"  # data/failed/train
    failed_val = failed_base / "val"  # data/failed/val

    allowed_ext = list(cfg["policy"].get("allowed_ext", [".png", ".jpg", ".jpeg"]))  # extensions
    triage_action = str(cfg["policy"].get("triage_action", "copy")).lower()  # copy|move
    on_conflict = str(cfg["policy"].get("on_conflict", "skip")).lower()  # skip|overwrite
    fail_on_any_invalid = bool(cfg["policy"].get("fail_on_any_invalid", True))  # strict gate

    mins = dict(cfg["policy"].get("min_images_per_class", {"train": 1, "val": 1}))  # min per class
    min_train = int(mins.get("train", 1))  # min valid train per class
    min_val = int(mins.get("val", 1))  # min valid val per class

    logs_dir = Path(cfg["logs"].get("validation_dir", "logs/validation"))  # logs folder
    _safe_mkdir(logs_dir)  # ensure logs dir exists

    detailed_path = logs_dir / f"validate_vit_detailed_{run_id}.jsonl"  # per-file log
    summary_path = logs_dir / f"validate_vit_summary_{run_id}.json"  # summary log

    problems: list[str] = []  # structural problems (missing dirs/classes)
    if not raw_train.exists():  # train root missing
        problems.append(f"missing: {raw_train}")  # record
    if not raw_val.exists():  # val root missing
        problems.append(f"missing: {raw_val}")  # record

    if problems:  # can't proceed without roots
        summary = {"run_id": run_id, "passed": False, "errors": problems, "detailed_path": str(detailed_path), "summary_path": str(summary_path)}  # summary
        with summary_path.open("w", encoding="utf-8") as f:  # write summary
            json.dump(summary, f, indent=2)  # dump json
        return False, summary  # fail early

    classes = sorted([p.name for p in raw_train.iterdir() if p.is_dir()])  # infer classes from raw/train
    if not classes:  # no class folders found
        problems.append("no class folders found under data/raw/train")  # record

    for c in classes:  # ensure val has same class folders
        if not (raw_val / c).exists():  # missing in val
            problems.append(f"missing class folder in val: {raw_val / c}")  # record

    total_seen = 0  # files considered (allowed ext only)
    total_valid = 0  # valid images
    total_invalid = 0  # invalid images

    valid_counts = {"train": {}, "val": {}}  # per split per class
    invalid_reasons: dict[str, int] = {}  # histogram

    def bump(reason: str) -> None:  # reason counter helper
        invalid_reasons[reason] = invalid_reasons.get(reason, 0) + 1  # increment

    with detailed_path.open("w", encoding="utf-8") as fout:  # open JSONL writer
        for split, raw_root, ok_root, bad_root in [  # process both splits
            ("train", raw_train, validated_train, failed_train),  # train mapping
            ("val", raw_val, validated_val, failed_val),  # val mapping
        ]:
            for cls in classes:  # per class
                raw_cls_dir = raw_root / cls  # class dir
                valid_counts[split].setdefault(cls, 0)  # init count

                if not raw_cls_dir.exists():  # missing class folder (shouldn't happen after checks, but guard)
                    problems.append(f"missing class folder: {raw_cls_dir}")  # record
                    continue  # next class

                for src in sorted(raw_cls_dir.iterdir()):  # only direct files
                    if not src.is_file():  # skip subfolders
                        continue  # next item
                    if not _is_allowed_ext(src, allowed_ext):  # ignore disallowed ext
                        continue  # not counted at all

                    total_seen += 1  # count as considered

                    ok, err = _pil_ok(src)  # verify image
                    rel = Path(cls) / src.name  # relative path under split (class/file)

                    if ok:  # valid image path
                        dst = ok_root / rel  # destination in validated
                        action, aerr = _copy_or_move(src, dst, triage_action, on_conflict)  # triage
                        if action != "skipped":  # only count if we actually placed it
                            total_valid += 1  # increment
                            valid_counts[split][cls] += 1  # per class
                        record = {"split": split, "class": cls, "src": str(src), "ok": True, "action": action, "dst": str(dst) if action != "skipped" else None, "reason": aerr}  # log line
                    else:  # invalid image path
                        reason = "unreadable_image"  # bucket name
                        bump(reason)  # count reason
                        dst = bad_root / cls / reason / src.name  # destination in failed (bucketed)
                        action, aerr = _copy_or_move(src, dst, triage_action, on_conflict)  # triage
                        if action != "skipped":  # only count if we actually placed it
                            total_invalid += 1  # increment
                        record = {"split": split, "class": cls, "src": str(src), "ok": False, "action": action, "dst": str(dst) if action != "skipped" else None, "reason": err or aerr or reason}  # log line

                    fout.write(json.dumps(record) + "\n")  # write one JSONL line

    # gate: min valid per class  # ----
    min_fail: list[str] = []  # collect violations
    for cls in classes:  # check each class
        if int(valid_counts["train"].get(cls, 0)) < min_train:  # train gate
            min_fail.append(f"min train not met for {cls}: have={valid_counts['train'].get(cls, 0)} need={min_train}")  # record
        if int(valid_counts["val"].get(cls, 0)) < min_val:  # val gate
            min_fail.append(f"min val not met for {cls}: have={valid_counts['val'].get(cls, 0)} need={min_val}")  # record

    passed = True  # assume pass first
    if problems:  # structural issues
        passed = False  # fail
    if min_fail:  # min count failures
        passed = False  # fail
    if fail_on_any_invalid and total_invalid > 0:  # strict invalid gate
        passed = False  # fail

    summary = {  # summary JSON
        "run_id": run_id,  # id
        "passed": passed,  # pass/fail
        "raw_train": str(raw_train),  # paths
        "raw_val": str(raw_val),  # paths
        "validated_train": str(validated_train),  # paths
        "validated_val": str(validated_val),  # paths
        "failed_train": str(failed_train),  # paths
        "failed_val": str(failed_val),  # paths
        "classes": classes,  # inferred classes
        "allowed_ext": allowed_ext,  # allowlist
        "total_seen": total_seen,  # considered
        "total_valid": total_valid,  # valid
        "total_invalid": total_invalid,  # invalid
        "valid_counts": valid_counts,  # counts
        "invalid_reasons": invalid_reasons,  # histogram
        "problems": problems,  # structural problems
        "min_fail": min_fail,  # min-gate failures
        "policy": {"triage_action": triage_action, "on_conflict": on_conflict, "fail_on_any_invalid": fail_on_any_invalid, "min_images_per_class": {"train": min_train, "val": min_val}},  # policy snapshot
        "detailed_path": str(detailed_path),  # where jsonl log is
        "summary_path": str(summary_path),  # where summary json is
    }

    with summary_path.open("w", encoding="utf-8") as f:  # write summary
        json.dump(summary, f, indent=2)  # dump json

    return passed, summary  # return result + summary
