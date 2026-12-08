import os
from pathlib import Path


class Settings:
    """Application settings sourced from the process environment."""

    def __init__(self):
        self.root = Path(__file__).resolve().parent
        self.app_title = os.getenv("APP_TITLE", "Imager Image Analysis")
        self.secret_key = os.getenv("FLASK_SECRET_KEY", "")
        secure_cookie = os.getenv("SESSION_COOKIE_SECURE", "0").strip().lower()
        self.cookie_secure = secure_cookie in {"1", "true", "yes"}
        self.max_upload_bytes = 7 * 1024 * 1024
        self.max_request_overhead_bytes = 64 * 1024
        # Enforced before pixel decoding to limit memory use for hostile images.
        self.max_pixels = 25_000_000
        self.upload_dir = Path(os.getenv("UPLOAD_DIR", str(self.root / "uploads")))
        self.heatmap_dir = Path(
            os.getenv("HEATMAP_DIR", str(self.root / "outputs" / "heatmaps"))
        )
        self.report_dir = Path(
            os.getenv("REPORT_DIR", str(self.root / "outputs" / "reports"))
        )
        self.database_path = Path(
            os.getenv("DATABASE_PATH", str(self.root / "database" / "analyses.sqlite3"))
        )
        cache_root = (
            self.root
            / "model"
            / "imager_1_pro_cache"
            / "models--Imagers--imager-1-pro"
            / "snapshots"
            / "7da4f313afc5cb691feb41a31156a7477ffa5781"
        )
        self.imager_checkpoint = Path(
            os.getenv("IMAGER_CHECKPOINT", str(cache_root / "pytorch_model.bin"))
        )
        self.device_preference = os.getenv("MODEL_DEVICE", "auto")
        self.session_lifetime_hours = int(os.getenv("SESSION_LIFETIME_HOURS", "12"))
        self.app_title = self.app_title.strip() or "Imager Image Analysis"
