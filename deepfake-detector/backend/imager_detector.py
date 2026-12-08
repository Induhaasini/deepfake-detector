from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image, ImageOps
from torchvision import models, transforms

from backend.gradcam import generate_gradcam

log = logging.getLogger("forensic-app.imager")


class ImagerUnavailableError(RuntimeError):
    pass


class Imager1ProDetector:
    """Offline-only adapter for the locally supplied Imager-1-Pro ConvNeXt-Base checkpoint."""

    def __init__(self, checkpoint_path, device_preference="auto"):
        self.checkpoint_path = Path(checkpoint_path)
        self.device_preference = device_preference
        self.model_id = "Imagers/imager-1-pro"
        self.threshold = None
        self.real_idx = None
        self.ai_idx = None
        self.image_size = None
        self.model = None
        self.preprocess = None
        self.device = None
        self.device_name = None
        self.ready = False
        self.checkpoint_sha256 = None
        self.architecture = "ConvNeXt-Base (Imager-1-Pro)"

    def _resolve_device(self):
        if self.device_preference == "cpu":
            return torch.device("cpu")
        if self.device_preference == "cuda":
            if not torch.cuda.is_available():
                raise ImagerUnavailableError("CUDA was requested but is not available.")
            return torch.device("cuda")
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @staticmethod
    def _label_indices(label_map):
        real_idx = ai_idx = None
        for raw_idx, name in label_map.items():
            idx = int(raw_idx)
            label = str(name).strip().lower()
            if any(token in label for token in ("real", "authentic", "human")):
                real_idx = idx
            if any(token in label for token in ("ai", "fake", "generated", "synthetic")):
                ai_idx = idx
        if real_idx is None or ai_idx is None or real_idx == ai_idx:
            raise ImagerUnavailableError(f"Unsupported checkpoint label map: {label_map}")
        return real_idx, ai_idx

    def load(self):
        if not self.checkpoint_path.is_file():
            raise ImagerUnavailableError(
                f"Local Imager-1-Pro checkpoint not found: {self.checkpoint_path}"
            )
        try:
            # Safe unpickling only; this loader never accesses the network.
            checkpoint = torch.load(self.checkpoint_path, map_location="cpu", weights_only=True)
            if not isinstance(checkpoint, dict) or not isinstance(
                checkpoint.get("state_dict"), dict
            ):
                raise ImagerUnavailableError("Checkpoint must contain a state_dict dictionary.")
            arch = str(checkpoint.get("arch", "")).lower().replace("-", "_")
            if arch != "convnext_base":
                raise ImagerUnavailableError(
                    f"Expected convnext_base checkpoint, got {checkpoint.get('arch')!r}."
                )
            num_classes = int(checkpoint.get("num_classes", 0))
            if num_classes != 2:
                raise ImagerUnavailableError(
                    f"Expected exactly two output classes, got {num_classes}."
                )
            label_map = checkpoint.get("label_map")
            if not isinstance(label_map, dict):
                raise ImagerUnavailableError("Checkpoint is missing its two-class label_map.")
            self.real_idx, self.ai_idx = self._label_indices(label_map)
            if {self.real_idx, self.ai_idx} != {0, 1}:
                raise ImagerUnavailableError(f"Expected class indices 0 and 1, got {label_map}.")
            self.image_size = int(checkpoint.get("image_size", 0))
            if self.image_size != 224:
                raise ImagerUnavailableError(
                    f"Unsupported checkpoint input size: {self.image_size}."
                )
            norm = checkpoint.get("normalize")
            if (
                not isinstance(norm, dict)
                or len(norm.get("mean", [])) != 3
                or len(norm.get("std", [])) != 3
            ):
                raise ImagerUnavailableError("Checkpoint normalization metadata is invalid.")
            mean, std = tuple(norm["mean"]), tuple(norm["std"])
            if any(float(v) <= 0 for v in std):
                raise ImagerUnavailableError(
                    "Checkpoint normalization standard deviations must be positive."
                )
            threshold = float(checkpoint.get("threshold", -1))
            if not 0.0 <= threshold <= 1.0:
                raise ImagerUnavailableError(f"Invalid checkpoint decision threshold: {threshold}.")

            model = models.convnext_base(weights=None)
            model.classifier[2] = nn.Linear(model.classifier[2].in_features, num_classes)
            # Strict match is intentional: architecture errors must fail startup.
            model.load_state_dict(checkpoint["state_dict"], strict=True)
            self.device = self._resolve_device()
            self.model = model.to(self.device).eval()
            self.device_name = str(self.device)
            self.threshold = threshold
            self.preprocess = transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(self.image_size),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ])
            digest = hashlib.sha256()
            with self.checkpoint_path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            self.checkpoint_sha256 = digest.hexdigest()
            self.ready = True
            log.info(
                "Loaded local Imager-1-Pro | sha256=%s | threshold=%.3f | device=%s",
                self.checkpoint_sha256,
                self.threshold,
                self.device_name,
            )
            return self
        except ImagerUnavailableError:
            self.model = None
            self.ready = False
            raise
        except Exception as exc:
            self.model = None
            self.ready = False
            raise ImagerUnavailableError(
                f"Could not load local Imager-1-Pro checkpoint: {exc}"
            ) from exc

    def _prepare(self, image_path):
        if not self.ready or self.model is None or self.preprocess is None:
            raise ImagerUnavailableError("Imager-1-Pro is not loaded.")
        with Image.open(image_path) as src:
            image = ImageOps.exif_transpose(src).convert("RGB")
        tensor = self.preprocess(image).unsqueeze(0).to(self.device)
        return image, tensor

    def _scores(self, logits):
        if logits.ndim != 2 or logits.shape != (1, 2):
            raise ImagerUnavailableError(
                f"Expected logits with shape (1, 2), got {tuple(logits.shape)}."
            )
        probs = torch.softmax(logits, dim=1)[0]
        ai_score = float(probs[self.ai_idx].item())
        real_score = float(probs[self.real_idx].item())
        label = "FAKE" if ai_score >= self.threshold else "REAL"
        return {
            "prediction": label,
            "fake_score": ai_score,
            "real_score": real_score,
            "threshold": self.threshold,
            "model_id": self.model_id,
            "architecture": self.architecture,
            "device": self.device_name,
        }

    def predict(self, image_path):
        image, tensor = self._prepare(image_path)
        with torch.inference_mode():
            logits = self.model(tensor)
        result = self._scores(logits)
        result["input_size"] = f"{self.image_size} x {self.image_size} RGB"
        result["normalization"] = "Checkpoint-configured mean/std"
        result["checkpoint_sha256"] = self.checkpoint_sha256
        return result

    def predict_and_explain(self, image_path, output_dir, unique_id):
        image, tensor = self._prepare(image_path)
        with torch.inference_mode():
            logits = self.model(tensor)
        result = self._scores(logits)
        target_class = self.ai_idx if result["prediction"] == "FAKE" else self.real_idx
        heatmap_path, overlay_path = generate_gradcam(
            self.model, tensor, image, output_dir, unique_id, target_class_idx=target_class
        )
        result.update({
            "input_size": f"{self.image_size} x {self.image_size} RGB",
            "normalization": "Checkpoint-configured mean/std",
            "checkpoint_sha256": self.checkpoint_sha256,
            "heatmap_path": str(heatmap_path),
            "overlay_path": str(overlay_path),
            "explanation_target": "AI-generated" if target_class == self.ai_idx else "Real",
        })
        return result
