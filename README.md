# Deepfake and AI-Generated Image Screening

## What this project does

This repository contains a private Flask web application for screening images with **Imager-1-Pro**, a two-class ConvNeXt-Base classifier. **Grad-CAM** is the application's only explanation visualization. The application reports real and AI-generated scores; a score is not proof of authenticity, provenance, or manipulation.

The canonical application is [`deepfake-detector/`](deepfake-detector/README.md). The legacy `release/` folder, verified backups, and evaluation archive are retained as project evidence and recovery material.

## Features

- Registration, login, logout, password hashing, signed sessions, and CSRF checks.
- Private user-specific analysis history and owner-checked access to uploaded images, Grad-CAM artifacts, and PDF reports.
- Imager-1-Pro prediction, real and AI-generated scores, Grad-CAM heatmap and overlay, and PDF report generation.
- White, responsive Flask/Jinja pages with CSS and JavaScript interactions.

## Technology stack

Python 3.12, Flask, SQLite, PyTorch, torchvision, Pillow, OpenCV, NumPy, and ReportLab. The frontend uses Jinja templates, CSS, and JavaScript.

## Project structure

- `deepfake-detector/` ? canonical app, backend, frontend, tests, local model cache, database, uploads, and generated outputs.
- `archive/accuracy_testing/` ? retained evaluation samples, manifests, source metadata, reports, and scripts; not required at runtime.
- `backups/` ? preserved recovery snapshots, including the verified and maintenance backups.
- `release/` ? retained legacy release snapshot; not used by the canonical app.

## Installation and startup

From PowerShell:

```powershell
cd E:\deepfake-detector-complete\deepfake-detector
.\setup.bat
$env:FLASK_SECRET_KEY = [guid]::NewGuid().ToString('N') + [guid]::NewGuid().ToString('N')
.\run.bat
```

Open <http://127.0.0.1:5000> and register an account. Keep the Flask secret private. The app loads the local checkpoint and does not download or substitute weights.

## Model checkpoint

The active checkpoint is `deepfake-detector/model/imager_1_pro_cache/models--Imagers--imager-1-pro/snapshots/7da4f313afc5cb691feb41a31156a7477ffa5781/pytorch_model.bin`. It must load strictly as ConvNeXt-Base. See the [application README](deepfake-detector/README.md#model-and-image-preprocessing) for its SHA-256 and restore instructions.

## Image uploads and preprocessing

The maximum image file size is **7 MB (7,340,032 bytes)**. Supported formats are JPG/JPEG, PNG, and WEBP, checked from both the extension and decoded content. Images may have different resolutions and aspect ratios up to the **25,000,000-pixel safety limit**. The original upload is retained unchanged. Inference applies EXIF orientation, converts a working copy to RGB, resizes the shorter edge to 256 pixels while preserving aspect ratio, then center-crops to the checkpoint's 224 ? 224 input and applies its ImageNet normalization. Details are in the [application README](deepfake-detector/README.md#model-and-image-preprocessing).

## Tests

From `deepfake-detector/`:

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m pip check
```

## Limitations

Imager-1-Pro screens for AI-generated imagery. It does not identify the generator or establish provenance, and it does not reliably detect every edit or face swap. Model scores are not calibrated guarantees. Grad-CAM is an explanation aid, not evidence that a region was manipulated. The evaluation archive is descriptive, not an independently validated benchmark.
