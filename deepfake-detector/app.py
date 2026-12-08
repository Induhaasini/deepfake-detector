from __future__ import annotations

import hmac
import logging
import os
import re
import secrets
import time
import uuid
import warnings
from datetime import datetime, timedelta, timezone
from functools import wraps
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")

from flask import (
    Flask,
    abort,
    flash,
    g,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    session,
    url_for,
)
from PIL import Image, UnidentifiedImageError
from werkzeug.security import check_password_hash, generate_password_hash
from werkzeug.utils import secure_filename

from backend.database import Database
from backend.gradcam import GradCAMError
from backend.imager_detector import Imager1ProDetector, ImagerUnavailableError
from backend.metadata import extract_metadata
from backend.presentation import display_prediction, format_exif_datetime, format_timestamp
from backend.report_generator import create_report
from config_web import Settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
log = logging.getLogger("forensic-app")
settings = Settings()
if not settings.secret_key:
    raise RuntimeError("FLASK_SECRET_KEY must be configured before starting the application.")

app = Flask(__name__, template_folder="frontend/templates", static_folder="frontend/static")
app.config.update(
    SECRET_KEY=settings.secret_key,
    # Allow multipart framing while enforcing the exact per-image limit below.
    MAX_CONTENT_LENGTH=settings.max_upload_bytes + settings.max_request_overhead_bytes,
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SECURE=settings.cookie_secure,
    SESSION_COOKIE_SAMESITE="Lax",
    PERMANENT_SESSION_LIFETIME=timedelta(hours=settings.session_lifetime_hours),
)
db = Database(settings.database_path)
db.initialize()
imager_detector = Imager1ProDetector(settings.imager_checkpoint, settings.device_preference)
IMAGER_ERROR = None
try:
    imager_detector.load()
except Exception as exc:
    IMAGER_ERROR = str(exc)
    log.error("Local Imager-1-Pro unavailable; analysis is disabled: %s", exc)

IST = timezone(timedelta(hours=5, minutes=30), name="IST")
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
EXTENSION_FORMATS = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG", ".webp": "WEBP"}
PUBLIC_ENDPOINTS = {"login", "register", "about", "health", "static"}
EMAIL_RE = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$")


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def csrf_token():
    return session.get("_csrf_token", "")


@app.template_filter("display_datetime")
def display_datetime(value):
    return format_timestamp(value)


@app.template_filter("display_exif_datetime")
def display_exif_datetime(value):
    return format_exif_datetime(value)


@app.template_filter("display_prediction")
def display_prediction_filter(value):
    return display_prediction(value)


@app.context_processor
def inject_globals():
    user = getattr(g, "user", None)
    return {
        "app_title": settings.app_title,
        "stats": db.stats(user["id"]) if user else {"total": 0, "real": 0, "fake": 0},
        "model_ready": imager_detector.ready,
        "model_error": IMAGER_ERROR,
        "current_year": datetime.now(IST).year,
        "csrf_token": csrf_token,
        "current_user": user,
    }


@app.before_request
def enforce_csrf_and_load_user():
    session.setdefault("_csrf_token", secrets.token_urlsafe(32))
    if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
        supplied = request.form.get("csrf_token") or request.headers.get("X-CSRF-Token", "")
        if not supplied or not hmac.compare_digest(supplied, session.get("_csrf_token", "")):
            if request.path.startswith("/api/"):
                return jsonify({"error": "CSRF token missing or invalid."}), 400
            abort(400, description="CSRF token missing or invalid.")
    user_id = session.get("user_id")
    g.user = db.user_by_id(user_id) if user_id is not None else None
    if user_id is not None and g.user is None:
        session.clear()


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if not getattr(g, "user", None):
            if request.path.startswith("/api/"):
                return jsonify({"error": "Authentication required."}), 401
            return redirect(url_for("login", next=request.full_path))
        return view(*args, **kwargs)
    return wrapped


def _check_image_dimensions(image):
    pixel_count = image.width * image.height
    if image.width < 1 or image.height < 1 or pixel_count > settings.max_pixels:
        limit = f"{settings.max_pixels:,}"
        raise ValueError(f"Image exceeds the {limit}-pixel resolution safety limit.")


def valid_image(path: Path):
    """Validate the actual image content and size before fully decoding it."""
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError("The uploaded file is empty.")

    expected_format = EXTENSION_FORMATS.get(path.suffix.lower())
    if expected_format is None:
        raise ValueError("Upload a JPG, JPEG, PNG or WEBP image.")

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with path.open("rb") as source:
                with Image.open(source) as image:
                    image_format = image.format
                    _check_image_dimensions(image)
                    if image_format not in {"JPEG", "PNG", "WEBP"}:
                        raise ValueError(
                            "Only JPG, JPEG, PNG and WEBP image content is supported."
                        )
                    if image_format != expected_format:
                        raise ValueError(
                            "The image content does not match its file extension."
                        )
                    image.verify()

            # Reopen after verify(), and check dimensions before pixel decoding.
            with path.open("rb") as source:
                with Image.open(source) as image:
                    _check_image_dimensions(image)
                    image.load()
        return image_format
    except ValueError:
        raise
    except (Image.DecompressionBombWarning, Image.DecompressionBombError) as exc:
        limit = f"{settings.max_pixels:,}"
        raise ValueError(f"Image exceeds the {limit}-pixel resolution safety limit.") from exc
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("The uploaded file is not a valid, readable image.") from exc


def validate_upload_size(file_storage):
    """Return the exact uploaded file size and reject anything over the limit."""
    stream = file_storage.stream
    try:
        original_position = stream.tell()
        stream.seek(0, os.SEEK_END)
        size = stream.tell()
        stream.seek(original_position)
    except (AttributeError, OSError, ValueError) as exc:
        raise ValueError("The uploaded image could not be safely validated.") from exc

    if size <= 0:
        raise ValueError("The uploaded file is empty.")
    if size > settings.max_upload_bytes:
        limit_mb = settings.max_upload_bytes // (1024 * 1024)
        raise ValueError(
            f"Image exceeds the {limit_mb} MB upload limit "
            f"({settings.max_upload_bytes:,} bytes)."
        )
    return size


def _run_analysis(file_storage, user_id):
    if not file_storage or not file_storage.filename:
        raise ValueError("Choose an image first.")
    original_name = secure_filename(Path(file_storage.filename).name) or "upload"
    ext = Path(original_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError("Upload a JPG, JPEG, PNG or WEBP image.")

    validate_upload_size(file_storage)
    if not imager_detector.ready:
        raise ImagerUnavailableError(
            IMAGER_ERROR or "Local Imager-1-Pro checkpoint is unavailable."
        )

    upload_id = uuid.uuid4().hex
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    stored = settings.upload_dir / f"{upload_id}{ext}"
    heat_path = overlay_path = report_path = None
    try:
        file_storage.save(stored)
        valid_image(stored)
        metadata = extract_metadata(stored, original_name)
        started = time.perf_counter()
        result = imager_detector.predict_and_explain(stored, settings.heatmap_dir, upload_id)
        elapsed = round(time.perf_counter() - started, 3)
        heat_path, overlay_path = Path(result["heatmap_path"]), Path(result["overlay_path"])
        metadata.update(
            {
                "threshold": result["threshold"],
                "explanation_target": result["explanation_target"],
                "model_id": result["model_id"],
            }
        )
        result.update(metadata)
        result["processing_seconds"] = elapsed
        result["timestamp"] = utc_now()
        result["filename"] = original_name
        result["image_path"] = str(stored.relative_to(settings.root))
        result["heatmap_path"] = str(heat_path.relative_to(settings.root))
        result["overlay_path"] = str(overlay_path.relative_to(settings.root))
        result["report_id"] = f"DF-{datetime.now(IST).strftime('%Y%m%d')}-{upload_id[:8].upper()}"
        report_path = settings.report_dir / f"{result['report_id']}.pdf"
        create_report(result, stored, heat_path, overlay_path, report_path, settings.app_title)
        result["pdf_path"] = str(report_path.relative_to(settings.root))
        result["metadata_json"] = metadata
        db.insert_analysis(result, user_id)
        return result
    except Exception:
        for artifact in (stored, heat_path, overlay_path, report_path):
            if artifact:
                try:
                    Path(artifact).unlink(missing_ok=True)
                except OSError:
                    log.exception("Could not remove incomplete analysis artifact")
        raise


def _serialize_item(item):
    report_id = item["report_id"]
    return {
        "report_id": report_id,
        "filename": item["filename"],
        "prediction": item["prediction"],
        "fake_score": item["fake_score"],
        "real_score": item["real_score"],
        "threshold": item.get("threshold", item.get("metadata", {}).get("threshold")),
        "timestamp": item["timestamp"],
        "processing_seconds": item["processing_seconds"],
        "architecture": item["architecture"],
        "device": item["device"],
        "metadata": item.get("metadata", {}),
        "urls": {
            "result": url_for("result", report_id=report_id),
            "pdf": url_for("download_report", report_id=report_id),
            "original": url_for("artifact", report_id=report_id, kind="original"),
            "heatmap": url_for("artifact", report_id=report_id, kind="heatmap"),
            "overlay": url_for("artifact", report_id=report_id, kind="overlay"),
        },
    }


def _owned_artifact(item, key):
    root = settings.root.resolve()
    path = (settings.root / item[key]).resolve()
    if root not in path.parents or not path.is_file():
        abort(404)
    return path


def _delete_record_and_artifacts(report_id, user_id):
    item = db.get(report_id, user_id)
    if not item:
        return False
    if not db.delete(report_id, user_id):
        return False
    for key in ("image_path", "heatmap_path", "overlay_path", "pdf_path"):
        path = (settings.root / item[key]).resolve()
        if settings.root.resolve() in path.parents:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                log.exception("Could not delete owned analysis artifact")
    return True


@app.errorhandler(413)
def too_large(_error):
    message = "Image exceeds the 7 MB upload limit (7,340,032 bytes)."
    if request.path.startswith("/api/"):
        return jsonify({"error": message}), 413
    flash(message, "error")
    return redirect(url_for("analyze"))


@app.get("/register")
def register():
    return render_template("register.html")


@app.post("/register")
def register_post():
    username = request.form.get("username", "").strip()
    email = request.form.get("email", "").strip().lower()
    password = request.form.get("password", "")
    if not 3 <= len(username) <= 40 or not re.fullmatch(r"[A-Za-z0-9_.-]+", username):
        flash("Use a username of 3–40 letters, numbers, dots, underscores, or hyphens.", "error")
        return render_template("register.html"), 400
    if len(email) > 254 or not EMAIL_RE.fullmatch(email):
        flash("Enter a valid email address.", "error")
        return render_template("register.html"), 400
    if len(password) < 12:
        flash("Use a password with at least 12 characters.", "error")
        return render_template("register.html"), 400
    if db.username_exists(username) or db.user_by_email(email):
        flash("That username or email is already registered.", "error")
        return render_template("register.html"), 409
    try:
        user = db.create_user(username, email, generate_password_hash(password), utc_now())
    except Exception as exc:
        if "UNIQUE constraint failed" in str(exc):
            flash("That username or email is already registered.", "error")
            return render_template("register.html"), 409
        raise
    session.clear()
    session.permanent = True
    session["user_id"] = user["id"]
    session["_csrf_token"] = secrets.token_urlsafe(32)
    return redirect(url_for("dashboard"))


@app.get("/login")
def login():
    return render_template("login.html")


@app.post("/login")
def login_post():
    email = request.form.get("email", "").strip().lower()
    password = request.form.get("password", "")
    user = db.user_by_email(email)
    if not user or not check_password_hash(user["password_hash"], password):
        flash("Email or password is incorrect.", "error")
        return render_template("login.html"), 401
    session.clear()
    session.permanent = True
    session["user_id"] = user["id"]
    session["_csrf_token"] = secrets.token_urlsafe(32)
    next_url = request.args.get("next", "")
    if next_url.startswith("/") and not next_url.startswith("//"):
        return redirect(next_url)
    return redirect(url_for("dashboard"))


@app.post("/logout")
@login_required
def logout():
    session.clear()
    flash("You have been signed out.", "success")
    return redirect(url_for("login"))


@app.get("/")
@login_required
def dashboard():
    return render_template("dashboard.html", recent=db.recent(g.user["id"], 6))


@app.route("/analyze", methods=["GET", "POST"])
@login_required
def analyze():
    if request.method == "GET":
        return render_template("analyze.html")
    if "image" not in request.files:
        flash("Choose an image first.", "error")
        return redirect(url_for("analyze"))
    try:
        result = _run_analysis(request.files["image"], g.user["id"])
        return redirect(url_for("result", report_id=result["report_id"]))
    except (ValueError, ImagerUnavailableError, GradCAMError) as exc:
        flash(str(exc), "error")
        return redirect(url_for("analyze"))
    except Exception:
        log.exception("Analysis failed")
        flash("Analysis could not be completed. No prediction was saved.", "error")
        return redirect(url_for("analyze"))


@app.get("/result/<report_id>")
@login_required
def result(report_id):
    item = db.get(report_id, g.user["id"])
    if not item:
        abort(404)
    return render_template("result.html", item=item)


@app.get("/history")
@login_required
def history():
    q = request.args.get("q", "").strip()
    label = request.args.get("label", "").strip().upper()
    return render_template("history.html", rows=db.search(g.user["id"], q, label), q=q, label=label)


@app.post("/history/<report_id>/delete")
@login_required
def delete_history(report_id):
    if _delete_record_and_artifacts(report_id, g.user["id"]):
        flash("Analysis and generated artifacts deleted.", "success")
    else:
        abort(404)
    return redirect(url_for("history"))


@app.get("/reports")
@login_required
def reports():
    return render_template("reports.html", rows=db.search(g.user["id"], "", ""))


@app.get("/reports/<report_id>.pdf")
@login_required
def download_report(report_id):
    item = db.get(report_id, g.user["id"])
    if not item:
        abort(404)
    path = _owned_artifact(item, "pdf_path")
    return send_file(
        path,
        as_attachment=True,
        download_name=f"{report_id}.pdf",
        mimetype="application/pdf",
    )


@app.get("/artifacts/<report_id>/<kind>")
@login_required
def artifact(report_id, kind):
    item = db.get(report_id, g.user["id"])
    if not item:
        abort(404)
    key = {"original": "image_path", "heatmap": "heatmap_path", "overlay": "overlay_path"}.get(kind)
    if not key:
        abort(404)
    return send_file(_owned_artifact(item, key))


@app.get("/about")
def about():
    return render_template("about.html")


@app.get("/health")
@app.get("/api/health")
def health():
    ready = imager_detector.ready
    return jsonify({"status": "ok" if ready else "degraded", "model_ready": ready,
                    "model": "Imager-1-Pro", "model_error": IMAGER_ERROR,
                    "device": imager_detector.device_name if ready else None})


@app.post("/api/analyze")
@login_required
def api_analyze():
    if "image" not in request.files:
        return jsonify({"error": "No image file provided under field 'image'."}), 400
    try:
        item = _run_analysis(request.files["image"], g.user["id"])
        return jsonify(_serialize_item(item)), 201
    except ImagerUnavailableError as exc:
        return jsonify({"error": str(exc)}), 503
    except (ValueError, GradCAMError) as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception:
        log.exception("API analysis failed")
        return jsonify({"error": "Analysis could not be completed; no prediction was saved."}), 500


@app.get("/api/history")
@login_required
def api_history():
    rows = [
        _serialize_item(row)
        for row in db.search(
            g.user["id"],
            request.args.get("q", "").strip(),
            request.args.get("label", "").strip().upper(),
        )
    ]
    return jsonify({"count": len(rows), "items": rows})


@app.get("/api/result/<report_id>")
@login_required
def api_result(report_id):
    item = db.get(report_id, g.user["id"])
    if not item:
        return jsonify({"error": "Report not found."}), 404
    return jsonify(_serialize_item(item))


@app.delete("/api/history/<report_id>")
@login_required
def api_delete_history(report_id):
    if not _delete_record_and_artifacts(report_id, g.user["id"]):
        return jsonify({"error": "Report not found."}), 404
    return jsonify({"deleted": report_id})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", "5000")), debug=False)
