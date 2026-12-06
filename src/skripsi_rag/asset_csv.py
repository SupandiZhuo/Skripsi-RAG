"""Preview and apply bulk inventory updates using stable asset IDs."""
import csv
import io
from collections import Counter
from datetime import date

from skripsi_rag.asset_inventory import is_valid_cpe
from skripsi_rag.asset_schema_v2 import ALLOWED_VALUES, SCHEMA_VERSION, UNKNOWN, V2_COLUMNS
from skripsi_rag.ingest_assets import build_v2_document, document_id

MAX_ASSET_CSV_BYTES = 5 * 1024 * 1024
MAX_ASSET_ROWS = 2000
_REQUIRED = {"asset_id", "asset_name"}
_COLUMNS = {*V2_COLUMNS, "scan_target"}
_TEMPLATE_COLUMNS = (
    "asset_id", "asset_name", "scan_target", "environment", "business_criticality",
    "internet_exposed", "data_sensitivity", "is_synthetic",
)
_SOFTWARE_FIELDS = {"software_name", "software_version", "cpe", "vendor"}


def asset_csv_template() -> bytes:
    return (",".join(_TEMPLATE_COLUMNS) + "\r\n").encode("utf-8-sig")


def _read_csv(content):
    if not content or len(content) > MAX_ASSET_CSV_BYTES:
        raise ValueError("Upload a non-empty asset CSV up to 5 MB.")
    try:
        stream = io.StringIO(content.decode("utf-8-sig"), newline="")
        reader = csv.reader(stream, strict=True)
        headers = ["_".join(field.strip().casefold().split()) for field in next(reader)]
        if len(set(headers)) != len(headers) or not _REQUIRED <= set(headers):
            raise ValueError("Use unique columns including asset_id and asset_name.")
        unexpected = set(headers) - _COLUMNS
        if unexpected:
            raise ValueError("Unsupported asset columns: " + ", ".join(sorted(unexpected)))
        rows = []
        for row_number, values in enumerate(reader, start=2):
            if any(value.strip() for value in values):
                if len(rows) >= MAX_ASSET_ROWS:
                    raise ValueError("An asset CSV may contain up to 2,000 rows.")
                rows.append((row_number, dict(zip(headers, values)), len(values) == len(headers)))
        if not rows:
            raise ValueError("The asset CSV contains no asset rows.")
        return rows
    except UnicodeDecodeError as exc:
        raise ValueError("The asset CSV must be encoded as UTF-8.") from exc
    except StopIteration as exc:
        raise ValueError("The asset CSV has no header.") from exc
    except csv.Error as exc:
        raise ValueError(f"Could not parse the asset CSV: {exc}") from exc


def _defaults():
    values = dict.fromkeys(V2_COLUMNS, UNKNOWN)
    for key in ("confidentiality_requirement", "integrity_requirement", "availability_requirement"):
        values[key] = "X"
    values["schema_version"] = SCHEMA_VERSION
    return values


def _row_changes(row):
    changes = {key: value.strip() for key, value in row.items() if value.strip()}
    errors = []
    for key, value in changes.items():
        if key in ALLOWED_VALUES:
            options = {option.casefold(): option for option in ALLOWED_VALUES[key]}
            if key != "schema_version":
                options[UNKNOWN] = "X" if key.endswith("_requirement") else UNKNOWN
            canonical = options.get(value.casefold())
            if canonical is None:
                errors.append(f"{key} must be one of {', '.join(options.values())}.")
            else:
                changes[key] = canonical
        elif key in {"cpe", "last_updated"} and value.casefold() == UNKNOWN:
            changes[key] = UNKNOWN
        elif key == "cpe" and not is_valid_cpe(value):
            errors.append("cpe must be a complete CPE 2.3 string or unknown.")
        elif key == "last_updated":
            try:
                if date.fromisoformat(value).isoformat() != value:
                    raise ValueError
            except ValueError:
                errors.append("last_updated must be YYYY-MM-DD or unknown.")
    return changes, errors


def preview_asset_import(content: bytes, assets) -> list[dict]:
    """Validate uploads row by row. Empty optional cells do not overwrite inventory."""
    rows = _read_csv(content)
    existing = {record["asset_id"]: dict(record) for record in assets}
    counts = Counter(row.get("asset_id", "").strip() for _, row, _ in rows)
    previews = []
    for row_number, row, width_matches in rows:
        changes, errors = _row_changes(row)
        asset_id = changes.get("asset_id", "")
        asset_name = changes.get("asset_name", "")
        if not width_matches:
            errors.append("The row field count does not match the header.")
        if not asset_id or not asset_name:
            errors.append("asset_id and asset_name are required.")
        if asset_id and counts[asset_id] > 1:
            errors.append("asset_id appears more than once in this file.")
        previous = existing.get(asset_id)
        changed = {key for key, value in changes.items() if previous is None or previous.get(key) != value}
        if previous and changed & _SOFTWARE_FIELDS and "inventory_verified" in previous:
            # A changed software identifier needs a fresh inventory verification.
            changes["inventory_verified"] = False
        fields = {**_defaults(), **(previous or {}), **changes} if not errors else {}
        action = "add" if previous is None else "update" if changed else "unchanged"
        previews.append({
            "row_number": row_number, "asset_id": asset_id, "asset_name": asset_name,
            "action": "invalid" if errors else action, "errors": errors, "fields": fields,
        })
    return previews


def apply_asset_import(content: bytes, vector_store, *, expected_preview=None) -> list[dict]:
    """Recheck against exact inventory records, then upsert the accepted changes."""
    snapshot = vector_store.get(include=["metadatas"])
    ids = snapshot["ids"]
    assets = snapshot["metadatas"]
    if len(ids) != len(assets) or any(
        not isinstance(record, dict) or not record.get("asset_id") or doc_id != document_id(record["asset_id"])
        for doc_id, record in zip(ids, assets)
    ):
        raise RuntimeError("Inventory snapshot is invalid. Refresh before retrying.")
    preview = preview_asset_import(content, assets)
    if expected_preview is not None and preview != expected_preview:
        raise ValueError("Inventory changed since preview. Review the updated rows before importing.")
    changes = [row for row in preview if row["action"] in {"add", "update"}]
    if not changes:
        return preview

    documents = []
    for row in changes:
        doc = build_v2_document(row["fields"])
        doc.metadata.update(row["fields"])
        documents.append(doc)
    ids = [document_id(row["asset_id"]) for row in changes]
    vector_store.add_documents(documents=documents, ids=ids)
    persisted = vector_store.get(ids=ids, include=["metadatas", "documents"])
    by_id = {
        doc_id: (metadata, content)
        for doc_id, metadata, content in zip(persisted["ids"], persisted["metadatas"], persisted["documents"])
    }
    if any(by_id.get(doc_id) != (doc.metadata, doc.page_content) for doc_id, doc in zip(ids, documents)):
        raise RuntimeError("Asset import could not be verified. Refresh inventory before retrying.")
    return preview


def suggest_asset_id(target: str, assets) -> str:
    """Suggest a unique exact registered target. Unknown and duplicate matches need user input."""
    target = target.strip()
    if not target or target.casefold() == UNKNOWN:
        return ""
    matches = {
        record["asset_id"] for record in assets
        if record.get("asset_id") and isinstance(record.get("scan_target"), str)
        and record["scan_target"].strip() == target
    }
    return next(iter(matches)) if len(matches) == 1 else ""
