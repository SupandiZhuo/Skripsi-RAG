"""Persist scanner results and scoped analyst decisions."""

import gzip
import hashlib
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from zlib import error as ZlibError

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
        if "reviews" not in _history_tables(db):
            return {}
        rows = db.execute("SELECT record_key, record FROM reviews WHERE report_id = ? AND record_key GLOB 'decision:*'",
                          (report_id,))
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


def _history_tables(db):
    return {name for name, in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}


def save_scan_run(batch, path=REVIEW_PATH):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    report = batch["report"]
    summary = {
        "timestamp": batch["created_at"], "filename": report["filename"],
        "detections": len(report["findings"]), "groups": len(batch["groups"]),
        "provider": batch["requested_provider"], "model": batch["requested_model"],
        "model_assessments": batch["scanner_model_accepted"] + len({
            case["assessment"]["run_id"] for case in batch["cases"]
            if (case.get("assessment") or {}).get("model_output")
        }),
    }
    result = gzip.compress(json.dumps(batch, ensure_ascii=False, allow_nan=False).encode("utf-8"))
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS scan_runs (
            batch_id TEXT PRIMARY KEY, summary TEXT NOT NULL
        )""")
        db.execute("""CREATE TABLE IF NOT EXISTS scan_results (
            batch_id TEXT PRIMARY KEY, result BLOB NOT NULL
        )""")
        db.execute("INSERT OR IGNORE INTO scan_runs VALUES (?, ?)",
                   (batch["batch_id"], json.dumps(summary, ensure_ascii=False)))
        db.execute("INSERT OR IGNORE INTO scan_results VALUES (?, ?)",
                   (batch["batch_id"], result))


def load_scan_result(batch_id, path=REVIEW_PATH):
    path = Path(path)
    if not path.exists():
        return None
    with closing(sqlite3.connect(path)) as db:
        if "scan_results" not in _history_tables(db):
            return None
        row = db.execute("SELECT result FROM scan_results WHERE batch_id = ?", (batch_id,)).fetchone()
    if row is None:
        return None
    try:
        result = json.loads(gzip.decompress(row[0]))
    except (EOFError, TypeError, ValueError, OSError, ZlibError) as exc:
        raise ValueError("Invalid saved scanner result.") from exc
    if not isinstance(result, dict) or result.get("batch_id") != batch_id:
        raise ValueError("Saved scanner result does not match this run.")
    return result


def load_scanner_history(path=REVIEW_PATH):
    path = Path(path)
    if not path.exists():
        return [], []
    runs, reviews = [], []
    with closing(sqlite3.connect(path)) as db:
        tables = _history_tables(db)
        if "scan_runs" in tables:
            result_ids = {key for key, in db.execute("SELECT batch_id FROM scan_results")} if "scan_results" in tables else set()
            runs = [
                {**json.loads(summary), "batch_id": key, "result_available": key in result_ids}
                for key, summary in db.execute("SELECT batch_id, summary FROM scan_runs ORDER BY rowid DESC")
            ]
        if "reviews" in tables:
            rows = db.execute("SELECT report_id, record_key, record FROM reviews WHERE record_key GLOB 'decision:*'")
            for report_id, key, raw in rows:
                group_id, asset_id, service_assets = json.loads(key.removeprefix("decision:"))
                record = json.loads(raw)
                reviews.append({
                    "timestamp": record.get("saved_at", ""), "report": record.get("filename") or report_id[:12],
                    "finding": record.get("finding") or group_id, "assets": ", ".join(service_assets or ([asset_id] if asset_id else [])),
                    "decision": "Confirmed with verified evidence" if record.get("context_confirmed") else record["outcome"],
                    "note": record.get("note", ""),
                })
    return runs, sorted(reviews, key=lambda review: review["timestamp"], reverse=True)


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
