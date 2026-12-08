from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


class GradCAMError(RuntimeError):
    pass


def convnext_target_layer(model):
    """Return the final spatial ConvNeXt stage before global pooling/classification."""
    try:
        layer = model.features[7]
    except (AttributeError, IndexError, TypeError) as exc:
        raise GradCAMError(
            "Loaded model does not expose torchvision ConvNeXt-Base features[7]."
        ) from exc
    if not isinstance(layer, torch.nn.Module):
        raise GradCAMError("ConvNeXt features[7] is not a module.")
    return "features.7", layer


def generate_gradcam(model, input_tensor, original_rgb, output_dir, unique_id, target_class_idx):
    if target_class_idx not in (0, 1):
        raise GradCAMError(f"Invalid target class index: {target_class_idx}.")
    name, target_layer = convnext_target_layer(model)
    activations, gradients = {}, {}

    def forward_hook(_module, _inputs, output):
        if not isinstance(output, torch.Tensor) or output.ndim != 4:
            raise GradCAMError(f"{name} did not return a spatial NCHW tensor.")
        activations["value"] = output
        output.register_hook(lambda grad: gradients.__setitem__("value", grad))

    handle = target_layer.register_forward_hook(forward_hook)
    output_paths = []
    try:
        model.eval()
        model.zero_grad(set_to_none=True)
        # inference_mode(False) is required even if the caller was in inference mode.
        with torch.inference_mode(False), torch.enable_grad():
            grad_input = input_tensor.detach().clone().requires_grad_(True)
            logits = model(grad_input)
            if logits.ndim != 2 or logits.shape != (1, 2):
                raise GradCAMError(
                    f"Expected two class logits with shape (1, 2), got {tuple(logits.shape)}."
                )
            logits[0, target_class_idx].backward()
        if "value" not in activations or "value" not in gradients:
            raise GradCAMError("Could not capture ConvNeXt activations and gradients.")
        acts = activations["value"].detach()
        grads = gradients["value"].detach()
        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * acts).sum(dim=1, keepdim=True))
        cam = F.interpolate(
            cam,
            size=(original_rgb.height, original_rgb.width),
            mode="bilinear",
            align_corners=False,
        )[0, 0]
        cam = cam.cpu().numpy()
        low, high = float(cam.min()), float(cam.max())
        if not np.isfinite(cam).all() or high - low < 1e-12:
            raise GradCAMError("Grad-CAM is non-finite or has no spatial contrast.")
        heat = np.uint8(np.clip((cam - low) / (high - low) * 255.0, 0, 255))
        color = cv2.cvtColor(cv2.applyColorMap(heat, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
        base = np.asarray(original_rgb.convert("RGB"), dtype=np.uint8)
        overlay = cv2.addWeighted(base, 0.55, color, 0.45, 0)
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        heat_path, overlay_path = out / f"{unique_id}_gradcam.png", out / f"{unique_id}_overlay.png"
        output_paths = [heat_path, overlay_path]
        Image.fromarray(heat, mode="L").save(heat_path)
        Image.fromarray(overlay, mode="RGB").save(overlay_path)
        return heat_path, overlay_path
    except GradCAMError:
        for path in output_paths:
            path.unlink(missing_ok=True)
        raise
    except Exception as exc:
        for path in output_paths:
            path.unlink(missing_ok=True)
        raise GradCAMError(f"Grad-CAM failed: {exc}") from exc
    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)
