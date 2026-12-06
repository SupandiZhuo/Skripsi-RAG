"""Persist analyst decisions and split groups for an exact scanner report."""

import hashlib
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

REVIEW_PATH = Path("data/scanner_reviews.sqlite3")


def review_key(group):
    scope = sorted((group.get("service_scope") or {}).get("asset_ids", []))
    identity = (group["group_id"], group.get("asset_id"), scope)
    return "decision:" + json.dumps(identity, separators=(",", ":"))


def load_report_reviews(report_id, path=REVIEW_PATH):
    path = Path(path)
    if not path.exists():
        return {}
    with closing(sqlite3.connect(path)) as db:
        rows = db.execute("SELECT record_key, record FROM reviews WHERE report_id = ?", (report_id,))
        return {key: json.loads(record) for key, record in rows}


def save_report_review(report_id, key, record, path=REVIEW_PATH):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {**record, "saved_at": datetime.now(timezone.utc).isoformat()}
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS reviews (
            report_id TEXT NOT NULL, record_key TEXT NOT NULL, record TEXT NOT NULL,
            PRIMARY KEY (report_id, record_key)
        )""")
        db.execute("""INSERT INTO reviews VALUES (?, ?, ?)
            ON CONFLICT (report_id, record_key) DO UPDATE SET record = excluded.record""",
                   (report_id, key, json.dumps(record, ensure_ascii=False)))
    return record


def evidence_reference(excerpt):
    metadata = excerpt.get("metadata") or {}
    return {
        "evidence_id": excerpt["evidence_id"],
        "asset_id": metadata.get("asset_id"),
        "source_id": metadata.get("source_id"),
        "document_id": metadata.get("document_id"),
        "title": metadata.get("title"),
        "source_reference": metadata.get("source_reference"),
        "content_sha256": hashlib.sha256(excerpt["content"].encode("utf-8")).hexdigest(),
    }


def verified_evidence_ids(group):
    selected = (group.get("analyst_review") or {}).get("evidence") or []
    current = {item["evidence_id"]: evidence_reference(item)
               for item in (group.get("retrieval") or {}).get("accepted", [])}
    if not selected or any(current.get(item["evidence_id"]) != item for item in selected):
        return []
    return [item["evidence_id"] for item in selected]
