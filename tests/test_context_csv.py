import csv
import io
from unittest.mock import patch

import pytest

from skripsi_rag.context_csv import evidence_csv_template, import_evidence_records, preview_evidence_csv
from skripsi_rag.rag_retrieval import CONTEXT_COLLECTION_NAME


def _csv(*rows):
    output = io.StringIO(newline="")
    columns = next(csv.reader(io.StringIO(evidence_csv_template().decode("utf-8"))))
    writer = csv.DictWriter(output, fieldnames=columns)
    writer.writeheader()
    for row in rows:
        writer.writerow({
            "asset_id": "ASSET-A",
            "title": "Service notes",
            "source_reference": "operations/service-notes.md",
            "last_updated": "2026-01-15",
            "is_synthetic": "false",
            "content": "The service handles customer records.",
            **row,
        })
    return output.getvalue().encode("utf-8-sig")


def test_preview_checks_exact_asset_id_and_preserves_multiline_content():
    body = "Business function and scope.\nCustomer records are handled by this service."
    with patch("skripsi_rag.ingest_assets.Chroma") as chroma:
        preview = preview_evidence_csv(_csv({"content": body}, {"asset_id": "asset-a"}), {"ASSET-A"})
    chroma.assert_not_called()
    assert [row["Status"] for row in preview.rows] == ["Ready", "Invalid"]
    assert len(preview.records) == 1
    assert preview.records[0]["content"] == body
    assert preview.records[0]["is_synthetic"] is False
    assert "existing inventory asset" in preview.rows[1]["Detail"]


def test_preview_flags_all_duplicate_references_and_keeps_other_assets_independent():
    preview = preview_evidence_csv(
        _csv({}, {"content": "Competing revision"}, {"asset_id": "ASSET-B"}),
        {"ASSET-A", "ASSET-B"},
    )
    assert [row["Status"] for row in preview.rows] == ["Invalid", "Invalid", "Ready"]
    assert all("Duplicate source reference" in row["Detail"] for row in preview.rows[:2])
    assert preview.records[0]["asset_id"] == "ASSET-B"


@pytest.mark.parametrize(("change", "message"), [
    ({"last_updated": "2026-1-15"}, "YYYY-MM-DD"),
    ({"is_synthetic": ""}, "true or false"),
    ({"content": " "}, "non-empty text"),
])
def test_preview_reports_invalid_provenance_by_row(change, message):
    preview = preview_evidence_csv(_csv(change), {"ASSET-A"})
    assert not preview.records
    assert preview.rows[0]["Status"] == "Invalid"
    assert message in preview.rows[0]["Detail"]


def test_import_rechecks_asset_ids_before_opening_document_store():
    preview = preview_evidence_csv(_csv({}), {"ASSET-A"})
    with patch("skripsi_rag.context_csv.ingest_context_records") as ingest:
        with pytest.raises(ValueError, match="no longer exists"):
            import_evidence_records(preview.records, {"ASSET-B"})
    ingest.assert_not_called()


def test_reimport_replaces_document_chunks_without_touching_other_assets(tmp_path):
    class FixedEmbeddings:
        def embed_documents(self, texts):
            return [[1.0, 0.0] for _ in texts]

    ids = {"ASSET-A", "ASSET-B"}
    preview = preview_evidence_csv(_csv(
        {"content": "Long synthetic evidence. " * 180, "is_synthetic": "true"},
        {"asset_id": "ASSET-B"},
    ), ids)
    store = import_evidence_records(preview.records, ids, persist_directory=str(tmp_path), embeddings=FixedEmbeddings())
    assert store._collection.name == CONTEXT_COLLECTION_NAME
    initial = store.get(where={"asset_id": "ASSET-A"}, include=["documents"])
    other_asset = store.get(where={"asset_id": "ASSET-B"}, include=["documents"])
    assert len(initial["ids"]) > 1

    updated = preview_evidence_csv(_csv({"content": "Revised evidence"}), ids)
    store = import_evidence_records(updated.records, ids, persist_directory=str(tmp_path), embeddings=FixedEmbeddings())
    replaced = store.get(where={"asset_id": "ASSET-A"}, include=["documents"])
    assert replaced["ids"] == initial["ids"][:1]
    assert replaced["documents"] == ["Revised evidence"]
    assert store.get(where={"asset_id": "ASSET-B"}, include=["documents"]) == other_asset

