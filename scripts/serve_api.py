import argparse
import json
import time
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, File, Request, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image
from prometheus_fastapi_instrumentator import Instrumentator

from vit_pipeline.config_loader import load_config
from vit_pipeline.vit_infer_core import VitPredictor
from vit_pipeline.vit_training_metrics_exporter import refresh_vit_training_metrics



def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _safe_mkdir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _get_ext(filename: str) -> str:
    name = filename or ""
    dot = name.rfind(".")
    return name[dot:].lower() if dot != -1 else ""


def create_app(cfg: dict) -> FastAPI:
    app = FastAPI(title="ViT Inference API", version="v1")
    @app.on_event("startup")
    def _load_vit_training_metrics():
        refresh_vit_training_metrics("outputs/vit/metrics.json")


    vit_cfg = cfg["models"]["vit"]
    if not bool(vit_cfg.get("enabled", True)):
        raise RuntimeError("ViT model is disabled in configs/serve_api.yaml")

    vit_weights_path = str(vit_cfg["weights_path"])
    class_names = list(vit_cfg["class_names"])
    device = str(vit_cfg.get("device", "auto"))

    predictor = VitPredictor(vit_weights_path, class_names, device=device)

    sec = cfg.get("security", {})
    allowed_ext = set([e.lower() for e in sec.get("allowed_ext", [".png", ".jpg", ".jpeg"])])
    max_file_bytes = int(sec.get("max_file_bytes", 5_000_000))
    uploader_id_header = str(sec.get("uploader_id_header", "X-UPLOADER-ID"))
    uploader_id_allowlist = set([str(x) for x in sec.get("uploader_id_allowlist", [])])

    log_cfg = cfg.get("logging", {})
    predictions_dir = Path(log_cfg.get("predictions_dir", "logs/predictions"))
    predictions_file = str(log_cfg.get("predictions_file", "predictions.jsonl"))
    _safe_mkdir(predictions_dir)
    log_path = predictions_dir / predictions_file

    Instrumentator().instrument(app).expose(app, endpoint="/metrics")

    @app.get("/health")
    def health():
        return {
            "ok": True,
            "at_utc": _utc_now_iso(),
            "models": {
                "vit": {"enabled": True, "weights_path": vit_weights_path},
                "yolo": {"enabled": bool(cfg.get("models", {}).get("yolo", {}).get("enabled", False))},
            },
        }

    @app.post("/predict_vit")
    async def predict_vit(
        request: Request,
        file: UploadFile = File(...),
    ):
        uploader_id = str(request.headers.get(uploader_id_header, "")).strip()

        if uploader_id_allowlist and uploader_id not in uploader_id_allowlist:
            raise HTTPException(status_code=403, detail=f"uploader not allowed (header {uploader_id_header})")

        filename = file.filename or "upload"
        ext = _get_ext(filename)

        if ext not in allowed_ext:
            raise HTTPException(status_code=400, detail=f"disallowed extension: {ext}")

        if file.content_type not in ("image/jpeg", "image/png"):
            raise HTTPException(status_code=400, detail=f"disallowed content_type: {file.content_type}")

        data = await file.read()
        if len(data) > max_file_bytes:
            raise HTTPException(status_code=413, detail=f"file too large: {len(data)} bytes")

        try:
            img = Image.open(BytesIO(data))
            img = img.convert("RGB")
        except Exception:
            raise HTTPException(status_code=400, detail="invalid image data")

        request_id = str(uuid4())
        t0 = time.perf_counter()
        pred = predictor.predict_pil(img)
        latency_ms = int((time.perf_counter() - t0) * 1000)

        record = {
            "request_id": request_id,
            "at_utc": _utc_now_iso(),
            "endpoint": "/predict_vit",
            "model_type": "vit",
            "uploader_id": uploader_id,
            "filename": filename,
            "content_type": file.content_type,
            "size_bytes": len(data),
            "latency_ms": latency_ms,
            "prediction": pred,
        }

        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

        return JSONResponse(
            {
                "request_id": request_id,
                "model_type": "vit",
                "predicted_class": pred["predicted_class"],
                "confidence": pred["confidence"],
                "probs": pred["probs"],
                "latency_ms": latency_ms,
            }
        )

    return app


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/serve_api.yaml")
    args = p.parse_args()

    cfg = load_config(args.config)

    host = str(cfg.get("server", {}).get("host", "0.0.0.0"))
    port = int(cfg.get("server", {}).get("port", 8000))

    app = create_app(cfg)

    import uvicorn

    uvicorn.run(app, host=host, port=port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
