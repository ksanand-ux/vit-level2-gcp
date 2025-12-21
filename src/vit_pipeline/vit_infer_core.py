import os
from pathlib import Path

import torch
from PIL import Image
from transformers import ViTForImageClassification, ViTImageProcessor

DEFAULT_MODEL_NAME = "google/vit-base-patch16-224"


def _resolve_device(device_str: str) -> torch.device:
    device_str = str(device_str).lower().strip()
    if device_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)


def _clean_state_dict(state_dict: dict) -> dict:
    cleaned = {}
    for k, v in state_dict.items():
        if not torch.is_tensor(v):
            continue
        nk = str(k)
        if nk.startswith("module."):
            nk = nk.replace("module.", "", 1)
        if nk.startswith("model."):
            nk = nk.replace("model.", "", 1)
        cleaned[nk] = v
    return cleaned


class VitPredictor:
    def __init__(
        self,
        weights_path: str,
        class_names: list[str],
        device: str = "auto",
        model_name: str | None = None,
    ):
        self.weights_path = str(weights_path)
        self.class_names = list(class_names)
        self.model_name = str(model_name or os.environ.get("VIT_MODEL_NAME", DEFAULT_MODEL_NAME))
        self.device = _resolve_device(device)

        self.processor = ViTImageProcessor.from_pretrained(self.model_name)
        self.model = ViTForImageClassification.from_pretrained(
            self.model_name,
            num_labels=len(self.class_names),
            id2label={i: self.class_names[i] for i in range(len(self.class_names))},
            label2id={self.class_names[i]: i for i in range(len(self.class_names))},
            ignore_mismatched_sizes=True,
        )

        self._load_weights(Path(self.weights_path))
        self.model.to(self.device)
        self.model.eval()

    def _load_weights(self, p: Path) -> None:
        if not p.exists():
            raise FileNotFoundError(f"ViT weights not found: {p}")

        obj = torch.load(str(p), map_location="cpu")

        if isinstance(obj, dict):
            if "state_dict" in obj and isinstance(obj["state_dict"], dict):
                state = obj["state_dict"]
            elif "model_state_dict" in obj and isinstance(obj["model_state_dict"], dict):
                state = obj["model_state_dict"]
            else:
                state = obj

            state = _clean_state_dict(state)
            self.model.load_state_dict(state, strict=False)
            return

        if hasattr(obj, "state_dict"):
            self.model = obj
            return

        raise TypeError(f"Unsupported checkpoint type at {p}: {type(obj)}")

    def predict_pil(self, img: Image.Image) -> dict:
        if img.mode != "RGB":
            img = img.convert("RGB")

        inputs = self.processor(images=img, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            out = self.model(**inputs)
            logits = out.logits

        probs = torch.softmax(logits, dim=-1)[0].detach().cpu().tolist()
        top_idx = int(torch.argmax(logits, dim=-1).item())

        return {
            "model_type": "vit",
            "predicted_class": self.class_names[top_idx],
            "confidence": float(probs[top_idx]),
            "probs": {self.class_names[i]: float(probs[i]) for i in range(len(self.class_names))},
            "model_name": self.model_name,
            "weights_path": self.weights_path,
            "device": str(self.device),
        }
