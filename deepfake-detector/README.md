# Imager Image Analysis

A private Flask application for screening images with **Imager-1-Pro**, a two-class ConvNeXt-Base classifier. It uses **Grad-CAM as its only explanation visualization**. It does not identify every face swap, edit, or other manipulation, and it does not present model scores as calibrated guarantees.

## Technology and features

- Python 3.12, Flask 3.1, Jinja templates, SQLite, PyTorch, torchvision, Pillow, OpenCV, NumPy, and ReportLab.
- Account registration, login/logout, Werkzeug password hashing, signed sessions, and CSRF validation.
- Imager-1-Pro prediction with `0 = real`, `1 = ai_generated`; the checkpoint's 0.64 AI-score threshold determines the REAL / AI-generated presentation label.
- Original image, real and AI-generated scores, Grad-CAM heatmap and overlay, private history, and PDF reports.
- Responsive white/light glassmorphism pages for dashboard, upload, result, history, reports, login, registration, and about.

## Project structure

- `app.py` ? Flask routes, upload validation, authentication hooks, and analysis orchestration.
- `backend/imager_detector.py` ? offline checkpoint loading, strict state-dictionary validation, preprocessing, and inference.
- `backend/gradcam.py` ? Grad-CAM for ConvNeXt-Base `features[7]`.
- `backend/database.py` ? SQLite users and per-user analysis records.
- `backend/presentation.py` ? display-only timestamps and labels.
- `backend/report_generator.py` ? PDF report creation.
- `frontend/templates/`, `frontend/static/` ? Jinja pages, CSS, and browser interactions.
- `tests/` ? automated tests; fixtures are in `../archive/accuracy_testing/`.
- `model/imager_1_pro_cache/` ? local checkpoint and required model metadata.
- `database/`, `uploads/`, `outputs/` ? private SQLite data and generated per-user artifacts.

## Requirements and setup

Use Windows 10/11 or a compatible Python 3.12 environment with a CPU or CUDA-compatible PyTorch runtime. From this directory:

```powershell
.\setup.bat
$env:FLASK_SECRET_KEY = [guid]::NewGuid().ToString('N') + [guid]::NewGuid().ToString('N')
.
un.bat
```

The application listens at <http://127.0.0.1:5000>. Set a persistent, protected `FLASK_SECRET_KEY` for repeated use and configure secure cookies when deployed behind HTTPS. `setup.bat` does not download model weights.

## Model and image preprocessing

The required local checkpoint is `model/imager_1_pro_cache/models--Imagers--imager-1-pro/snapshots/7da4f313afc5cb691feb41a31156a7477ffa5781/pytorch_model.bin`. Expected SHA-256:

`2f21c83c5d1e8e60f23a242dcb3a2007e00c4ad73cbb2f412a3f02c32cba82e7`

The adapter validates checkpoint metadata and loads the ConvNeXt-Base state dictionary with `strict=True`. It uses class indices `0 = real` and `1 = ai_generated`; it does not substitute another detector. Restore the checkpoint at the exact path and verify the hash before starting on another machine.

Uploads are limited to **7 MB (7,340,032 bytes)** and JPG/JPEG, PNG, or WEBP content. Decoded images are limited to **25,000,000 pixels** as a safety cap; users do not need to upload square or 224 ? 224 images. The application checks dimensions before full pixel decoding. It retains the original upload unchanged, applies EXIF orientation for inference, converts a working copy to RGB, resizes the shorter edge to 256 pixels while preserving aspect ratio, center-crops to 224 ? 224, and applies the checkpoint's ImageNet mean and standard deviation. The crop may omit outer image regions; the image is not stretched.

New analysis timestamps are stored as UTC ISO-8601 values. Web pages and PDF reports convert them once to Asia/Kolkata for display using `dd MMM yyyy, hh:mm AM/PM`. Historical values are not rewritten. EXIF camera timestamps may not contain a timezone; those are presented as camera-clock values without guessing a zone.

## Database, privacy, and retained files

The SQLite database is `database/analyses.sqlite3`. Startup preserves legacy anonymous rows and does not assign them to accounts. Uploaded images and generated heatmaps, overlays, and PDFs are stored outside the static directory and are returned only after owner checks. The database, uploads, output files, and model cache are local application data; back them up before manual maintenance.

`../archive/accuracy_testing/` contains evaluation samples and historical evidence. It is not required at runtime. `../release/` and root `backups/` are retained copies and are not used by the active app.

## Tests

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m pip check
```

## Limitations

The detector screens for AI-generated imagery. It does not identify a generator, prove image provenance, or reliably detect all image edits and face swaps. Compression, transformations, and unfamiliar sources may affect its outputs. Scores are not calibrated guarantees. Grad-CAM visualizes features contributing to a selected class score; it does not prove that a highlighted region was edited. The retained evaluation evidence is descriptive, not an independently validated benchmark.
