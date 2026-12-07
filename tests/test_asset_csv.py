import csv
import io

import pytest

from skripsi_rag.asset_csv import (
    apply_asset_files,
    apply_asset_import,
    asset_csv_template,
    preview_asset_files,
    preview_asset_import,
    suggest_asset_id,
)
from skripsi_rag.ingest_assets import build_v2_document, document_id


def asset_csv(*rows):
    stream = io.StringIO(newline="")
    csv.writer(stream).writerows(rows)
    return stream.getvalue().encode("utf-8-sig")


class InventoryStore:
    def __init__(self, records=()):
        self.documents = {
            document_id(row["asset_id"]): build_v2_document(row) for row in records
        }
        self.writes = []

    def get(self, ids=None, include=None):
        selected = list(self.documents) if ids is None else [doc_id for doc_id in ids if doc_id in self.documents]
        return {
            "ids": selected,
            "metadatas": [dict(self.documents[doc_id].metadata) for doc_id in selected],
            "documents": [self.documents[doc_id].page_content for doc_id in selected],
        }

    def add_documents(self, documents, ids):
        self.documents.update(zip(ids, documents))
        self.writes.append(ids)


def test_template_has_bulk_fields_and_minimal_new_asset_sets_explicit_unknowns():
    template = next(csv.reader(io.StringIO(asset_csv_template().decode("utf-8-sig"))))
    assert template[:3] == ["asset_id", "asset_name", "scan_target"]
    content = asset_csv(("asset_id", "asset_name"), ("WEB-01", "Portal"))
    preview, = preview_asset_import(content, [])
    assert preview["action"] == "add"
    assert preview["fields"]["business_criticality"] == "unknown"
    assert preview["fields"]["source"] == "unknown"
    assert preview["fields"]["is_synthetic"] == "unknown"
    assert preview["fields"]["confidentiality_requirement"] == "X"
    assert preview["errors"] == []


def test_apply_updates_by_asset_id_and_preserves_blank_optional_and_extension_fields():
    store = InventoryStore([{
        "asset_id": "WEB-01", "asset_name": "Previous name", "business_criticality": "High",
        "software_inventory_json": '[{"name": "httpd"}]', "inventory_verified": True,
        "source": "CMDB", "is_synthetic": "true",
    }])
    current = store.documents["asset:WEB-01"]
    current.metadata["scan_target"] = "https://portal.example.test"
    current.metadata["source_type"] = "inventory_export"
    content = asset_csv(
        ("asset_id", "asset_name", "business_criticality", "scan_target"),
        ("WEB-01", "Portal", "", ""),
    )
    preview = preview_asset_import(content, [current.metadata])
    result, = apply_asset_import(content, store, expected_preview=preview)
    assert result["action"] == "update"
    assert store.writes == [["asset:WEB-01"]]
    updated = store.documents["asset:WEB-01"]
    assert updated.metadata["asset_name"] == "Portal"
    assert updated.metadata["business_criticality"] == "High"
    assert updated.metadata["inventory_verified"] is True
    assert updated.metadata["software_inventory_json"] == '[{"name": "httpd"}]'
    assert updated.metadata["source"] == "CMDB"
    assert updated.metadata["source_type"] == "inventory_export"
    assert updated.metadata["is_synthetic"] == "true"
    assert updated.metadata["scan_target"] == "https://portal.example.test"
    assert "Asset identity: Portal" in updated.page_content

    repeated, = apply_asset_import(content, store)
    assert repeated["action"] == "unchanged"
    assert len(store.writes) == 1


def test_invalid_and_duplicate_rows_are_explained_and_only_valid_assets_written():
    content = asset_csv(
        ("asset_id", "asset_name", "environment"),
        ("WEB-01", "", "production"),
        ("WEB-02", "Unknown environment", "invented"),
        ("WEB-03", "Duplicate one", "production"),
        ("WEB-03", "Duplicate two", ""),
        ("WEB-04", "Portal", "DEVELOPMENT"),
        ("WEB-05", "Bad width"),
    )
    store = InventoryStore()
    results = apply_asset_import(content, store)
    assert [result["action"] for result in results] == [
        "invalid", "invalid", "invalid", "invalid", "add", "invalid",
    ]
    assert all(result["errors"] for result in results if result["action"] == "invalid")
    assert store.writes == [["asset:WEB-04"]]
    assert store.documents["asset:WEB-04"].metadata["environment"] == "development"


def test_apply_requires_a_current_preview_when_updates_were_confirmed():
    content = asset_csv(("asset_id", "asset_name"), ("WEB-01", "Portal"))
    preview = preview_asset_import(content, [])
    store = InventoryStore([{"asset_id": "WEB-01", "asset_name": "New external record"}])
    with pytest.raises(ValueError, match="Inventory changed since preview"):
        apply_asset_import(content, store, expected_preview=preview)
    assert store.writes == []


def test_asset_batch_previews_source_files_and_writes_valid_unique_rows():
    header = ("asset_id", "asset_name")
    files = [
        ("web.csv", asset_csv(header, ("WEB-01", "Portal"), ("SHARED", "First version"))),
        ("database.csv", asset_csv(header, ("DB-01", "Database"), ("SHARED", "Second version"))),
        ("malformed.csv", asset_csv(("wrong_header",), ("unknown",))),
    ]
    store = InventoryStore([{"asset_id": "SHARED", "asset_name": "Existing asset"}])
    preview = preview_asset_files(files, store.get()["metadatas"])
    rows, errors = preview
    assert [(row["source_file"], row["row_number"], row["action"]) for row in rows] == [
        ("web.csv", 2, "add"), ("web.csv", 3, "invalid"),
        ("database.csv", 2, "add"), ("database.csv", 3, "invalid"),
    ]
    assert all("more than one selected file" in row["errors"][0] for row in rows if row["asset_id"] == "SHARED")
    assert errors[0][0] == "malformed.csv"
    assert "unique columns" in errors[0][1]
    assert store.writes == []
    assert apply_asset_files(files, store, expected_preview=preview) == preview
    assert store.writes == [["asset:WEB-01", "asset:DB-01"]]
    assert store.documents["asset:SHARED"].metadata["asset_name"] == "Existing asset"


def test_asset_batch_rechecks_every_file_before_writing():
    header = ("asset_id", "asset_name")
    files = [
        ("web.csv", asset_csv(header, ("WEB-01", "Portal"))),
        ("database.csv", asset_csv(header, ("DB-01", "Database"))),
    ]
    preview = preview_asset_files(files, [])
    store = InventoryStore([{"asset_id": "DB-01", "asset_name": "New external record"}])
    with pytest.raises(ValueError, match="Inventory changed since preview"):
        apply_asset_files(files, store, expected_preview=preview)
    assert store.writes == []


def test_target_suggestions_require_unique_exact_registered_scan_target():
    records = [
        {"asset_id": "A-1", "scan_target": "https://example.test", "ip_address": "192.0.2.1"},
        {"asset_id": "A-2", "scan_target": "https://other.example.test"},
        {"asset_id": "A-3", "scan_target": "https://other.example.test"},
    ]
    assert suggest_asset_id(" https://example.test ", records) == "A-1"
    assert suggest_asset_id("https://example.test/path", records) == ""
    assert suggest_asset_id("https://other.example.test", records) == ""
    assert suggest_asset_id("192.0.2.1", records) == ""
    assert suggest_asset_id("", records) == ""


def test_duplicate_normalized_headers_rejected_before_import():
    content = asset_csv(("Asset ID", "asset_id", "asset_name"), ("A-1", "A-1", "Portal"))
    with pytest.raises(ValueError, match="unique columns"):
        preview_asset_import(content, [])
