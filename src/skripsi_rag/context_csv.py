"""Validate evidence uploads and import confirmed documents by inventory asset ID."""

import csv
import hashlib
import io
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date

from skripsi_rag.ingest_assets import CHROMA_PERSIST_DIR, build_context_documents, ingest_context_records


_REQUIRED_COLUMNS = ("asset_id", "source_reference", "last_updated", "is_synthetic", "content")
_COLUMNS = ("asset_id", "title", *_REQUIRED_COLUMNS[1:])
_MAX_UPLOAD_BYTES = 10 * 1024 * 1024


@dataclass
class EvidenceImportPreview:
    rows: list[dict]
    records: list[dict]
    file_errors: list[tuple[str, str]] = field(default_factory=list)


def _document_key(record):
    return (record["asset_id"], record["source_id"], record["document_id"])


def evidence_csv_template() -> bytes:
    output = io.StringIO(newline="")
    csv.writer(output).writerow(_COLUMNS)
    return output.getvalue().encode("utf-8")


def _evidence_record(row, asset_ids):
    asset_id = row["asset_id"].strip()
    if asset_id not in asset_ids:
        raise ValueError("Asset ID must match an existing inventory asset.")
    reference = row["source_reference"].strip()
    if not reference:
        raise ValueError("Source reference is required.")
    last_updated = row["last_updated"].strip()
    try:
        canonical_date = date.fromisoformat(last_updated).isoformat()
    except ValueError:
        canonical_date = ""
    if not canonical_date or canonical_date != last_updated:
        raise ValueError("Last updated must use YYYY-MM-DD.")
    synthetic = row["is_synthetic"].strip().casefold()
    if synthetic not in {"true", "false"}:
        raise ValueError("Is synthetic must be true or false.")
    title = row.get("title", "").strip()
    record = {
        "asset_id": asset_id,
        "source_id": "evidence-csv",
        "document_id": hashlib.sha256(reference.encode("utf-8")).hexdigest(),
        "source": title or reference,
        "source_reference": reference,
        "last_updated": last_updated,
        "is_synthetic": synthetic == "true",
        "content": row["content"],
    }
    if title:
        record["title"] = title
    build_context_documents(record)
    return record


def preview_evidence_csv(content: bytes, asset_ids) -> EvidenceImportPreview:
    """Validate CSV records without opening ChromaDB or loading embeddings."""
    if not content or len(content) > _MAX_UPLOAD_BYTES:
        raise ValueError("Upload a non-empty evidence CSV up to 10 MB.")
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("Evidence CSV must use UTF-8 encoding.") from exc
    reader = csv.reader(io.StringIO(text, newline=""), strict=True)
    try:
        headers = [field.strip().casefold() for field in next(reader, [])]
        if len(headers) != len(set(headers)):
            raise ValueError("Evidence CSV column names must be unique.")
        missing = set(_REQUIRED_COLUMNS) - set(headers)
        if missing:
            raise ValueError("Missing evidence CSV columns: " + ", ".join(sorted(missing)) + ".")
        if set(headers) - set(_COLUMNS):
            raise ValueError("Unsupported evidence CSV columns. Use the evidence template.")
        submitted = [(number, values) for number, values in enumerate(reader, start=2)
                     if any(value.strip() for value in values)]
    except csv.Error as exc:
        raise ValueError(f"Evidence CSV could not be parsed near line {reader.line_num}: {exc}") from exc
    if not submitted:
        raise ValueError("Evidence CSV contains no document records.")

    rows = [(number, len(values), dict(zip(headers, values))) for number, values in submitted]
    identities = [(row.get("asset_id", "").strip(), row.get("source_reference", "").strip())
                  for _, _, row in rows]
    counts = Counter(identities)
    existing_asset_ids = set(asset_ids)
    preview = EvidenceImportPreview(rows=[], records=[])
    for (number, width, row), (asset_id, reference) in zip(rows, identities):
        detail = ""
        try:
            if width != len(headers):
                raise ValueError(f"Expected {len(headers)} columns; read {width}. Check CSV quoting.")
            if asset_id and reference and counts[(asset_id, reference)] > 1:
                raise ValueError("Duplicate source reference for this asset in the same upload.")
            preview.records.append(_evidence_record(row, existing_asset_ids))
        except ValueError as exc:
            detail = str(exc)
        preview.rows.append({
            "Row": number,
            "Asset ID": asset_id,
            "Title": row.get("title", "").strip(),
            "Source reference": reference,
            "Status": "Invalid" if detail else "Ready",
            "Detail": detail,
        })
    return preview


def import_evidence_records(records, asset_ids, *, persist_directory=CHROMA_PERSIST_DIR, embeddings=None):
    """Recheck asset identity before writing the accepted records to ChromaDB."""
    records = list(records)
    existing_asset_ids = set(asset_ids)
    if any(record["asset_id"] not in existing_asset_ids for record in records):
        raise ValueError("An asset no longer exists. Refresh the evidence preview before importing.")
    return ingest_context_records(records, persist_directory, embeddings)



def preview_evidence_jsonl(content: bytes, asset_ids) -> EvidenceImportPreview:
    """Preview original attributed JSONL without rewriting source/document IDs."""
    if not content or len(content) > _MAX_UPLOAD_BYTES:
        raise ValueError("Upload a non-empty evidence JSONL up to 10 MB.")
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("Evidence JSONL must use UTF-8 encoding.") from exc
    submitted = []
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError("Expected a JSON object.")
            build_context_documents(record)
            identity = _document_key(record)
            submitted.append((number, record, identity, ""))
        except (ValueError, TypeError, KeyError) as exc:
            submitted.append((number, {}, None, str(exc)))
    if not submitted:
        raise ValueError("Evidence JSONL contains no document records.")
    counts = Counter(identity for _, _, identity, _ in submitted if identity is not None)
    asset_ids = set(asset_ids)
    preview = EvidenceImportPreview(rows=[], records=[])
    for number, record, identity, detail in submitted:
        if not detail:
            if counts[identity] > 1:
                detail = "Duplicate asset/source/document key in this upload."
            elif record["asset_id"] not in asset_ids:
                detail = "Asset ID must match an existing inventory asset."
            else:
                preview.records.append(record)
        preview.rows.append({"Row": number, "Asset ID": record.get("asset_id", ""),
                             "Title": record.get("title", record.get("source", "")),
                             "Source reference": record.get("source_reference", ""),
                             "Status": "Invalid" if detail else "Ready", "Detail": detail})
    return preview


def preview_evidence_files(files, asset_ids) -> EvidenceImportPreview:
    """Preview a mixed selection and exclude conflicting documents before indexing."""
    asset_ids = set(asset_ids)
    preview = EvidenceImportPreview(rows=[], records=[])
    ready = []
    keys = Counter()
    formats_by_reference = defaultdict(set)
    for filename, content in files:
        extension = filename.rpartition(".")[2].casefold()
        try:
            if extension == "jsonl":
                parsed = preview_evidence_jsonl(content, asset_ids)
            elif extension == "csv":
                parsed = preview_evidence_csv(content, asset_ids)
            else:
                raise ValueError("Evidence files must use the .csv or .jsonl extension.")
        except ValueError as exc:
            preview.file_errors.append((filename, str(exc)))
            continue

        records = iter(parsed.records)
        for row in parsed.rows:
            attributed_row = {"Source file": filename, **row}
            preview.rows.append(attributed_row)
            if row["Status"] == "Ready":
                record = next(records)
                key = _document_key(record)
                reference = (record["asset_id"], record["source_reference"])
                keys[key] += 1
                formats_by_reference[reference].add(extension)
                ready.append((attributed_row, record, key, reference))

    for row, record, key, reference in ready:
        if keys[key] > 1:
            row.update(Status="Invalid", Detail="Duplicate asset/source/document key across selected files.")
        elif len(formats_by_reference[reference]) > 1:
            row.update(Status="Invalid", Detail="This asset and source reference appear in both CSV and JSONL. Use one format.")
        else:
            preview.records.append(record)
    return preview
