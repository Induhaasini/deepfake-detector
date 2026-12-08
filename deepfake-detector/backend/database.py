from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path


class Database:
    """Small SQLite repository with non-destructive legacy analysis migration."""

    def __init__(self, path):
        self.path = Path(path)

    def connect(self):
        con = sqlite3.connect(self.path, timeout=15.0)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA foreign_keys = ON")
        return con

    @contextmanager
    def _session(self):
        con = self.connect()
        try:
            with con:
                yield con
        finally:
            con.close()

    def initialize(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._session() as c:
            c.execute("""CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL COLLATE NOCASE UNIQUE,
                email TEXT NOT NULL COLLATE NOCASE UNIQUE,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            )""")
            c.execute("""CREATE TABLE IF NOT EXISTS analyses (
                report_id TEXT PRIMARY KEY, filename TEXT NOT NULL, prediction TEXT NOT NULL,
                fake_score REAL NOT NULL, real_score REAL NOT NULL, timestamp TEXT NOT NULL,
                processing_seconds REAL NOT NULL, image_path TEXT NOT NULL,
                heatmap_path TEXT NOT NULL,
                overlay_path TEXT NOT NULL, pdf_path TEXT NOT NULL, metadata_json TEXT NOT NULL,
                architecture TEXT NOT NULL, device TEXT NOT NULL,
                user_id INTEGER REFERENCES users(id) ON DELETE SET NULL
            )""")
            columns = {row[1] for row in c.execute("PRAGMA table_info(analyses)")}
            if "user_id" not in columns:
                # Preserve pre-existing anonymous history; do not assign or delete it.
                c.execute(
                    "ALTER TABLE analyses ADD COLUMN user_id INTEGER "
                    "REFERENCES users(id) ON DELETE SET NULL"
                )
            c.execute(
                "CREATE INDEX IF NOT EXISTS idx_analyses_user_time "
                "ON analyses(user_id, timestamp DESC)"
            )

    def create_user(self, username, email, password_hash, created_at):
        with self._session() as c:
            cur = c.execute(
                "INSERT INTO users(username,email,password_hash,created_at) VALUES(?,?,?,?)",
                (username.strip(), email.strip().lower(), password_hash, created_at),
            )
            row = c.execute(
                "SELECT id, username, email, created_at FROM users WHERE id=?",
                (cur.lastrowid,),
            ).fetchone()
        return dict(row)

    def user_by_email(self, email):
        with self._session() as c:
            row = c.execute(
                "SELECT * FROM users WHERE email=? COLLATE NOCASE",
                (email.strip().lower(),),
            ).fetchone()
        return dict(row) if row else None

    def user_by_id(self, user_id):
        with self._session() as c:
            row = c.execute(
                "SELECT id, username, email, created_at FROM users WHERE id=?",
                (user_id,),
            ).fetchone()
        return dict(row) if row else None

    def username_exists(self, username):
        with self._session() as c:
            row = c.execute(
                "SELECT 1 FROM users WHERE username=? COLLATE NOCASE",
                (username.strip(),),
            ).fetchone()
            return row is not None

    def insert_analysis(self, r, user_id):
        with self._session() as c:
            c.execute("""INSERT INTO analyses (
                report_id,filename,prediction,fake_score,real_score,timestamp,processing_seconds,
                image_path, heatmap_path, overlay_path, pdf_path, metadata_json,
                architecture, device, user_id
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""", (
                r["report_id"], r["filename"], r["prediction"], r["fake_score"], r["real_score"],
                r["timestamp"], r["processing_seconds"], r["image_path"], r["heatmap_path"],
                r["overlay_path"], r["pdf_path"], json.dumps(r["metadata_json"]),
                r["architecture"], r["device"], user_id,
            ))

    def _dict(self, row):
        if not row:
            return None
        d = dict(row)
        d["metadata"] = json.loads(d.pop("metadata_json"))
        d["threshold"] = d["metadata"].get("threshold")
        d["explanation_target"] = d["metadata"].get("explanation_target")
        return d

    def get(self, report_id, user_id=None):
        with self._session() as c:
            if user_id is None:
                row = c.execute("SELECT * FROM analyses WHERE report_id=?", (report_id,)).fetchone()
            else:
                row = c.execute(
                    "SELECT * FROM analyses WHERE report_id=? AND user_id=?",
                    (report_id, user_id),
                ).fetchone()
        return self._dict(row)

    def recent(self, user_id, limit=10):
        with self._session() as c:
            rows = c.execute(
                "SELECT * FROM analyses WHERE user_id=? "
                "ORDER BY timestamp DESC LIMIT ?",
                (user_id, limit),
            )
            return [self._dict(row) for row in rows]

    def search(self, user_id, q="", label=""):
        escaped = q.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        sql = (
            "SELECT * FROM analyses WHERE user_id=? "
            "AND (filename LIKE ? ESCAPE '\\' "
            "OR report_id LIKE ? ESCAPE '\\')"
        )
        args = [user_id, f"%{escaped}%", f"%{escaped}%"]
        if label in ("REAL", "FAKE"):
            sql += " AND prediction=?"
            args.append(label)
        sql += " ORDER BY timestamp DESC"
        with self._session() as c:
            return [self._dict(row) for row in c.execute(sql, args)]

    def stats(self, user_id):
        with self._session() as c:
            row = c.execute(
                "SELECT COUNT(*) total, SUM(prediction='REAL') real, "
                "SUM(prediction='FAKE') fake FROM analyses WHERE user_id=?",
                (user_id,),
            ).fetchone()
        return {"total": row["total"] or 0, "real": row["real"] or 0, "fake": row["fake"] or 0}

    def delete(self, report_id, user_id):
        with self._session() as c:
            cur = c.execute(
                "DELETE FROM analyses WHERE report_id=? AND user_id=?",
                (report_id, user_id),
            )
            return cur.rowcount > 0
