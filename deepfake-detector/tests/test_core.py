import base64
import io
import re
import os
import struct
import zlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("FLASK_SECRET_KEY", "test-only-secret-key-not-for-production")

from PIL import Image
import numpy as np

import app as web_app
from backend.database import Database
from backend.gradcam import GradCAMError
from backend.presentation import display_prediction, format_exif_datetime, format_timestamp
from backend.report_generator import create_report

class ProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.web = web_app
        cls.web.app.config.update(TESTING=True, WTF_CSRF_ENABLED=False)
        if not cls.web.imager_detector.ready:
            raise RuntimeError(cls.web.IMAGER_ERROR or "Local Imager checkpoint did not load")

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.db = Database(self.root / "test.sqlite3")
        self.db.initialize()
        self.old_db = self.web.db
        self.old_root = self.web.settings.root
        self.old_upload = self.web.settings.upload_dir
        self.old_heat = self.web.settings.heatmap_dir
        self.old_reports = self.web.settings.report_dir
        self.web.db = self.db
        self.web.settings.root = self.root
        self.web.settings.upload_dir = self.root / "uploads"
        self.web.settings.heatmap_dir = self.root / "outputs" / "heatmaps"
        self.web.settings.report_dir = self.root / "outputs" / "reports"
        self.client = self.web.app.test_client()

    def tearDown(self):
        self.web.db = self.old_db
        self.web.settings.root = self.old_root
        self.web.settings.upload_dir = self.old_upload
        self.web.settings.heatmap_dir = self.old_heat
        self.web.settings.report_dir = self.old_reports
        self.temp.cleanup()

    @staticmethod
    def token(client):
        with client.session_transaction() as sess:
            return sess["_csrf_token"]

    def register(self, client, username, email):
        client.get("/register")
        return client.post("/register", data={
            "csrf_token": self.token(client), "username": username,
            "email": email, "password": "a-long-test-password-123",
        }, follow_redirects=False)

    def test_actual_checkpoint_load_and_class_mapping(self):
        detector = self.web.imager_detector
        self.assertTrue(detector.ready)
        self.assertEqual(detector.architecture, "ConvNeXt-Base (Imager-1-Pro)")
        self.assertEqual(detector.real_idx, 0)
        self.assertEqual(detector.ai_idx, 1)
        self.assertAlmostEqual(detector.threshold, 0.64, places=6)
        self.assertEqual(len(detector.checkpoint_sha256), 64)

    def test_real_image_inference_uses_checkpoint_scores(self):
        path = (
            Path(__file__).resolve().parents[2]
            / "archive"
            / "accuracy_testing"
            / "real_camera_photos"
            / "ffhq_train_00000.jpg"
        )
        result = self.web.imager_detector.predict(path)
        self.assertEqual(result["prediction"], "REAL")
        self.assertLess(result["fake_score"], result["threshold"])
        self.assertAlmostEqual(result["fake_score"] + result["real_score"], 1.0, places=5)

    def test_ai_labelled_face_synthetics_sample_inference(self):
        path = (
            Path(__file__).resolve().parents[2]
            / "archive"
            / "accuracy_testing"
            / "ai_generated"
            / "000001.png"
        )
        result = self.web.imager_detector.predict(path)
        self.assertEqual(result["prediction"], "FAKE")
        self.assertGreaterEqual(result["fake_score"], result["threshold"])
        self.assertAlmostEqual(result["fake_score"] + result["real_score"], 1.0, places=5)

    def test_gradcam_real_model_writes_nonempty_images_at_original_dimensions(self):
        path = (
            Path(__file__).resolve().parents[2]
            / "archive"
            / "accuracy_testing"
            / "real_camera_photos"
            / "ffhq_train_00000.jpg"
        )
        with Image.open(path) as im:
            expected_size = im.size
        result = self.web.imager_detector.predict_and_explain(
            path, self.web.settings.heatmap_dir, "gradcam-test"
        )
        with Image.open(result["heatmap_path"]) as heat:
            self.assertEqual(heat.size, expected_size)
            self.assertGreater(np.asarray(heat).std(), 0.0)
        with Image.open(result["overlay_path"]) as overlay:
            self.assertEqual(overlay.size, expected_size)
            self.assertGreater(np.asarray(overlay).std(), 0.0)

    def test_image_validation_and_extension_rejection(self):
        path = self.root / "ok.png"
        Image.new("RGB", (16, 12), "white").save(path)
        self.assertEqual(self.web.valid_image(path), "PNG")
        self.client.get("/login")
        response = self.client.post("/api/analyze", data={
            "csrf_token": self.token(self.client),
            "image": (io.BytesIO(b"not image"), "not.txt"),
        }, content_type="multipart/form-data")
        self.assertEqual(response.status_code, 401)
        self.register(self.client, "valid_user", "valid@example.test")
        response = self.client.post("/api/analyze", data={
            "csrf_token": self.token(self.client),
            "image": (io.BytesIO(b"not image"), "not.txt"),
        }, content_type="multipart/form-data")
        self.assertEqual(response.status_code, 400)

    def test_auth_routes_hash_password_and_require_csrf(self):
        self.assertEqual(self.client.get("/").status_code, 302)
        self.assertEqual(self.client.get("/api/history").status_code, 401)
        self.assertEqual(self.client.get("/about").status_code, 200)
        self.client.get("/register")
        bad_csrf = self.client.post(
            "/register",
            data={
                "username": "no",
                "email": "no@example.test",
                "password": "123456789012",
            },
        )
        self.assertEqual(bad_csrf.status_code, 400)
        response = self.register(self.client, "alice", "ALICE@example.test")
        self.assertEqual(response.status_code, 302)
        user = self.db.user_by_email("alice@example.test")
        self.assertIsNotNone(user)
        self.assertNotEqual(user["password_hash"], "a-long-test-password-123")
        self.assertTrue(user["password_hash"].startswith("scrypt:"))
        for route in ("/", "/analyze", "/history", "/reports"):
            self.assertEqual(self.client.get(route).status_code, 200, route)
        response = self.client.post("/logout", data={"csrf_token": self.token(self.client)})
        self.assertEqual(response.status_code, 302)
        self.assertEqual(self.client.get("/api/history").status_code, 401)
        self.client.get("/login")
        login_response = self.client.post("/login", data={
            "csrf_token": self.token(self.client),
            "email": "alice@example.test",
            "password": "a-long-test-password-123",
        })
        self.assertEqual(login_response.status_code, 302)
        self.assertEqual(self.client.get("/").status_code, 200)
    def test_registration_normalizes_unique_email_and_username(self):
        self.assertEqual(self.register(self.client, "Alice", "Alice@Example.test").status_code, 302)
        second = self.web.app.test_client()
        response = self.register(second, "alice", "different@example.test")
        self.assertEqual(response.status_code, 409)
        third = self.web.app.test_client()
        response = self.register(third, "bob", "ALICE@example.test")
        self.assertEqual(response.status_code, 409)

    def test_legacy_anonymous_analyses_are_preserved_by_migration(self):
        legacy_path = self.root / "legacy.sqlite3"
        import sqlite3
        con = sqlite3.connect(legacy_path)
        con.execute("""CREATE TABLE analyses (
            report_id TEXT PRIMARY KEY, filename TEXT NOT NULL, prediction TEXT NOT NULL,
            fake_score REAL NOT NULL, real_score REAL NOT NULL, timestamp TEXT NOT NULL,
            processing_seconds REAL NOT NULL, image_path TEXT NOT NULL, heatmap_path TEXT NOT NULL,
            overlay_path TEXT NOT NULL, pdf_path TEXT NOT NULL, metadata_json TEXT NOT NULL,
            architecture TEXT NOT NULL, device TEXT NOT NULL)""")
        con.execute("INSERT INTO analyses VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (
            "old", "old.png", "REAL", 0.1, 0.9, "2020", 0.1,
            "i", "h", "o", "p", "{}", "legacy", "cpu",
        ))
        con.commit(); con.close()
        migrated = Database(legacy_path)
        migrated.initialize()
        self.assertEqual(migrated.get("old")["filename"], "old.png")
        self.assertIsNone(migrated.get("old")["user_id"])

    def test_users_cannot_read_another_users_analysis_artifacts_or_delete_it(self):
        self.register(self.client, "owner", "owner@example.test")
        owner = self.db.user_by_email("owner@example.test")
        csrf = self.token(self.client)
        image_data = io.BytesIO()
        Image.new("RGB", (32, 24), "teal").save(image_data, format="PNG")
        image_data.seek(0)

        def fake_explain(_path, outdir, uid):
            outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
            heat, overlay = outdir / f"{uid}_gradcam.png", outdir / f"{uid}_overlay.png"
            Image.new("L", (32, 24), 128).save(heat)
            Image.new("RGB", (32, 24), "orange").save(overlay)
            return {"prediction": "REAL", "fake_score": .1, "real_score": .9, "threshold": .64,
                    "model_id": "Imagers/imager-1-pro",
                    "architecture": "ConvNeXt-Base (Imager-1-Pro)",
                    "device": "cpu", "input_size": "224 x 224 RGB", "normalization": "ImageNet",
                    "checkpoint_sha256": "a" * 64, "explanation_target": "Real",
                    "heatmap_path": str(heat), "overlay_path": str(overlay)}

        with patch.object(
            self.web.imager_detector,
            "predict_and_explain",
            side_effect=fake_explain,
        ):
            response = self.client.post(
                "/api/analyze",
                data={"csrf_token": csrf, "image": (image_data, "sample.png")},
                content_type="multipart/form-data",
            )
        self.assertEqual(response.status_code, 201, response.get_data(as_text=True))
        item = response.get_json(); report_id = item["report_id"]
        expected_display_time = format_timestamp(item["timestamp"])
        for page in ("/", "/history", "/reports", item["urls"]["result"]):
            page_response = self.client.get(page)
            self.assertEqual(page_response.status_code, 200, page)
            self.assertIn(expected_display_time, page_response.get_data(as_text=True))

        pdf_owner = self.client.get(item["urls"]["pdf"])
        self.assertEqual(pdf_owner.status_code, 200)
        pdf_owner.close()
        for key in ("original", "heatmap", "overlay"):
            owned_artifact = self.client.get(item["urls"][key])
            self.assertEqual(owned_artifact.status_code, 200)
            owned_artifact.close()
        self.assertEqual(self.client.get("/api/history").get_json()["count"], 1)
        self.assertEqual(self.db.get(report_id, owner["id"])["filename"], "sample.png")
        self.assertEqual(len(self.db.search(owner["id"])), 1)

        logout_response = self.client.post(
            "/logout", data={"csrf_token": self.token(self.client)}
        )
        self.assertEqual(logout_response.status_code, 302)
        other = self.web.app.test_client()
        self.register(other, "visitor", "visitor@example.test")
        self.assertEqual(other.get(f"/result/{report_id}").status_code, 404)
        self.assertEqual(other.get(f"/api/result/{report_id}").status_code, 404)
        self.assertEqual(other.get(f"/reports/{report_id}.pdf").status_code, 404)
        for url in item["urls"].values():
            if url.endswith("/original") or url.endswith("/heatmap") or url.endswith("/overlay"):
                self.assertEqual(other.get(url).status_code, 404)
        response = other.delete(
            f"/api/history/{report_id}",
            headers={"X-CSRF-Token": self.token(other)},
        )
        self.assertEqual(response.status_code, 404)
        self.assertIsNotNone(self.db.get(report_id, owner["id"]))
        visitor = self.db.user_by_email("visitor@example.test")
        self.assertEqual(len(self.db.search(visitor["id"])), 0)

    def test_model_unavailable_returns_503_without_prediction(self):
        self.register(self.client, "offline_user", "offline@example.test")
        payload = io.BytesIO()
        Image.new("RGB", (24, 24), "white").save(payload, format="PNG")
        payload.seek(0)
        with patch.object(self.web.imager_detector, "ready", False):
            response = self.client.post("/api/analyze", data={
                "csrf_token": self.token(self.client), "image": (payload, "sample.png")
            }, content_type="multipart/form-data")
        self.assertEqual(response.status_code, 503)
        self.assertIn("checkpoint", response.get_json()["error"].lower())
        offline_user = self.db.user_by_email("offline@example.test")
        self.assertEqual(self.db.stats(offline_user["id"])["total"], 0)

    def test_gradcam_error_is_returned_and_not_saved_as_a_prediction(self):
        self.register(self.client, "cam_user", "cam@example.test")
        payload = io.BytesIO()
        Image.new("RGB", (24, 24), "white").save(payload, format="PNG")
        payload.seek(0)
        with patch.object(
            self.web.imager_detector,
            "predict_and_explain",
            side_effect=GradCAMError("selected layer failure"),
        ):
            response = self.client.post("/api/analyze", data={
                "csrf_token": self.token(self.client), "image": (payload, "sample.png")
            }, content_type="multipart/form-data")
        self.assertEqual(response.status_code, 400)
        self.assertIn("selected layer failure", response.get_json()["error"])
        self.assertEqual(self.db.stats(self.db.user_by_email("cam@example.test")["id"])["total"], 0)
    def test_health_and_public_pages_report_only_imager(self):
        response = self.client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        body = response.get_json()
        self.assertEqual(body["model"], "Imager-1-Pro")
        self.assertTrue(body["model_ready"])
        self.assertNotIn("community_forensics", body)
        self.assertNotIn("xception", body)

    def test_upload_limit_accepts_exact_size_and_rejects_one_byte_over(self):
        self.register(self.client, "size_user", "size@example.test")
        limit = self.web.settings.max_upload_bytes

        exact_response = self.client.post(
            "/api/analyze",
            data={
                "csrf_token": self.token(self.client),
                "image": (io.BytesIO(b"x" * limit), "exact.png"),
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(exact_response.status_code, 400)
        self.assertIn("not a valid, readable image", exact_response.get_json()["error"])

        oversized_response = self.client.post(
            "/api/analyze",
            data={
                "csrf_token": self.token(self.client),
                "image": (io.BytesIO(b"x" * (limit + 1)), "oversized.png"),
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(oversized_response.status_code, 400)
        self.assertIn("7 MB", oversized_response.get_json()["error"])
        user = self.db.user_by_email("size@example.test")
        self.assertEqual(self.db.stats(user["id"])["total"], 0)

    def test_actual_content_type_and_pixel_safety_validation(self):
        mismatched_path = self.root / "wrong-extension.jpg"
        Image.new("RGB", (8, 6), "navy").save(mismatched_path, format="PNG")
        with self.assertRaisesRegex(ValueError, "does not match"):
            self.web.valid_image(mismatched_path)

        image_buffer = io.BytesIO()
        Image.new("RGB", (1, 1), "red").save(image_buffer, format="PNG")
        oversized_header = bytearray(image_buffer.getvalue())
        ihdr = bytearray(oversized_header[16:29])
        ihdr[0:4] = struct.pack(">I", 5001)
        ihdr[4:8] = struct.pack(">I", 5000)
        oversized_header[16:29] = ihdr
        crc = zlib.crc32(b"IHDR" + ihdr) & 0xFFFFFFFF
        oversized_header[29:33] = struct.pack(">I", crc)
        pixel_bomb_path = self.root / "too-many-pixels.png"
        pixel_bomb_path.write_bytes(oversized_header)
        with self.assertRaisesRegex(ValueError, "25,000,000-pixel"):
            self.web.valid_image(pixel_bomb_path)

    def test_non_square_image_uses_model_preprocessing_without_changing_original(self):
        path = self.root / "wide-image.png"
        Image.new("RGB", (320, 180), "slateblue").save(path, format="PNG")
        before = path.read_bytes()
        result = self.web.imager_detector.predict(path)
        self.assertEqual(result["input_size"], "224 x 224 RGB")
        self.assertAlmostEqual(result["fake_score"] + result["real_score"], 1.0, places=5)
        self.assertEqual(path.read_bytes(), before)

    def test_pdf_uses_ist_datetime_and_clear_ai_generated_label(self):
        original = self.root / "original.png"
        heatmap = self.root / "heatmap.png"
        overlay = self.root / "overlay.png"
        report = self.root / "result.pdf"
        Image.new("RGB", (24, 16), "white").save(original)
        Image.new("L", (24, 16), 128).save(heatmap)
        Image.new("RGB", (24, 16), "red").save(overlay)
        data = {
            "report_id": "DF-20261204-TEST",
            "timestamp": "2026-12-04T03:46:00+00:00",
            "prediction": "FAKE",
            "fake_score": 0.8,
            "real_score": 0.2,
            "threshold": 0.64,
            "processing_seconds": 0.1,
            "architecture": "ConvNeXt-Base (Imager-1-Pro)",
            "device": "cpu",
            "filename": "example.png",
            "format": "PNG",
            "dimensions": "24 ? 16",
            "file_size_human": "1.0 KB",
            "color_mode": "RGB",
            "exif_datetime": "2026:12:04 03:46:00",
            "metadata_note": "Metadata may be absent or inaccurate.",
        }
        create_report(data, original, heatmap, overlay, report, "Imager Image Analysis")
        pdf_bytes = report.read_bytes()
        streams = re.findall(
            rb"stream\r?\n(.*?)endstream",
            pdf_bytes,
            flags=re.DOTALL,
        )
        page_text = []
        for stream in streams:
            encoded = stream.strip()
            if encoded.endswith(b"~>"):
                encoded = encoded[:-2]
            try:
                compressed = base64.a85decode(encoded)
                page_text.append(zlib.decompress(compressed))
            except (ValueError, zlib.error):
                continue
        readable_pdf_text = b"\n".join(page_text)
        self.assertIn(b"04 Dec 2026, 09:16 AM", readable_pdf_text)
        self.assertIn(b"AI-generated", readable_pdf_text)

    def test_user_facing_datetime_and_prediction_formatting(self):
        self.assertEqual(
            format_timestamp("2026-12-04T03:46:00+00:00"),
            "04 Dec 2026, 09:16 AM",
        )
        self.assertEqual(
            format_timestamp("2026-12-04T03:46:00+05:30"),
            "04 Dec 2026, 03:46 AM",
        )
        self.assertEqual(
            format_exif_datetime("2026:12:04 03:46:00"),
            "04 Dec 2026, 03:46 AM",
        )
        self.assertEqual(display_prediction("FAKE"), "AI-generated")
        self.assertEqual(display_prediction("REAL"), "REAL")

if __name__ == "__main__":
    unittest.main()
