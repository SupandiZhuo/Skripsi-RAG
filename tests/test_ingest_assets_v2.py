"""Schema v2 ingestion and legacy-collection preservation checks.

Covers: successful ingestion of the seven v2 assets, deterministic
asset_id-based document IDs, no duplicates after repeated (upsert)
ingestion, full metadata preservation, safety of unknown/blank values,
rejection of invalid schema input before anything is written, and that
the original corporate_assets collection is never modified.

Uses a lightweight deterministic embedding stub so no model download is
needed and the production embedding model stays unchanged. Run:
python -m pytest tests/test_ingest_assets_v2.py -q
"""

import csv
import io
from contextlib import redirect_stdout

import pytest
from langchain_chroma import Chroma

from skripsi_rag import ingest_assets
from skripsi_rag.asset_schema_v2 import UNKNOWN, V2_COLUMNS, load_assets
from skripsi_rag.ingest_assets import (
    COLLECTION_NAME,
    COLLECTION_NAME_V2,
    build_v2_document,
    document_id,
    ingest_v2_to_chromadb,
)



class DummyEmbeddings:
    """Deterministic fixed-dimension embeddings (no network / no HF model)."""

    def embed_documents(self, texts):
        return [self._vector(text) for text in texts]

    def embed_query(self, text):
        return self._vector(text)

    @staticmethod
    def _vector(text):
        vector = [0.0] * 8
        for index, char in enumerate(text):
            vector[index % 8] += (ord(char) % 97) / 97.0
        return vector


def expected_ids(csv_file):
    return [document_id(row["asset_id"]) for row in load_assets(str(csv_file))]


def test_legacy_ingestion_logs_support_cp1252(monkeypatch, asset_csv_files):
    class Console(io.StringIO):
        def write(self, value):
            value.encode("cp1252")
            return super().write(value)

    store = object()
    monkeypatch.setattr(ingest_assets, "HuggingFaceEmbeddings", lambda **kwargs: DummyEmbeddings())
    monkeypatch.setattr(ingest_assets.Chroma, "from_documents", lambda **kwargs: store)
    console = Console()
    with redirect_stdout(console):
        assert ingest_assets.ingest_to_chromadb(str(asset_csv_files["v1"])) is store
    assert "Ingestion selesai" in console.getvalue()


def ingest(tmp_path, csv_file, collection=COLLECTION_NAME_V2):
    return ingest_v2_to_chromadb(
        csv_file=str(csv_file),
        collection_name=collection,
        persist_directory=str(tmp_path),
        embeddings=DummyEmbeddings(),
    )


def open_store(persist_directory, collection=COLLECTION_NAME_V2):
    return Chroma(
        collection_name=collection,
        embedding_function=DummyEmbeddings(),
        persist_directory=str(persist_directory),
    )


def snapshot(store):
    data = store.get(include=["metadatas", "documents"])
    return {
        doc_id: (document_text, metadata)
        for doc_id, document_text, metadata in zip(
            data["ids"], data["documents"], data["metadatas"]
        )
    }


def test_ingests_seven_assets(tmp_path, asset_csv_files):
    store = ingest(tmp_path, asset_csv_files["v2"])
    ids = store.get()["ids"]
    assert len(ids) == 7
    assert set(ids) == set(expected_ids(asset_csv_files["v2"]))

    reopened = open_store(tmp_path)
    assert set(reopened.get()["ids"]) == set(expected_ids(asset_csv_files["v2"]))


def test_document_content_covers_required_sections(tmp_path, asset_csv_files):
    store = ingest(tmp_path, asset_csv_files["v2"])
    rows = {row["asset_id"]: row for row in load_assets(str(asset_csv_files["v2"]))}
    doc_id = document_id("SRV-001")
    content = store.get(ids=[doc_id])["documents"][0]

    for marker in (
        "Asset identity:",
        "Business function:",
        "Software:",
        "Network exposure:",
        "Data classification:",
        "CIA requirements:",
        "Source provenance:",
        "Description:",
    ):
        assert marker in content, f"missing section marker: {marker}"
    row = rows["SRV-001"]
    assert row["asset_name"] in content
    assert row["ip_address"] in content
    assert row["business_criticality"] in content
    assert row["data_classification"] in content
    assert row["confidentiality_requirement"] in content
    assert row["source_reference"] in content
    assert row["description"] in content


def test_document_id_is_deterministic():
    assert document_id("SRV-001") == document_id("SRV-001")
    assert document_id("SRV-001") != document_id("SRV-002")
    assert document_id(" SRV-001 ") == document_id("SRV-001")


@pytest.mark.parametrize("flag", [True, False, "true", "false", "unknown"])
def test_document_preserves_explicit_inventory_verification(flag, asset_csv_files):
    row = dict(load_assets(str(asset_csv_files["v2"]))[0], inventory_verified=flag)
    document = build_v2_document(row)
    assert document.metadata["inventory_verified"] == flag
    assert "Inventory completeness verified:" in document.page_content


def test_csv_ingestion_preserves_inventory_verification_extension(tmp_path, asset_csv_files):
    row = dict(load_assets(str(asset_csv_files["v2"]))[0], software_inventory_json="[]", inventory_verified="true")
    csv_path = tmp_path / "inventory.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=V2_COLUMNS + ["software_inventory_json", "inventory_verified"])
        writer.writeheader()
        writer.writerow(row)
    store = ingest(tmp_path / "isolated-chroma", csv_file=csv_path)
    saved = store.get(ids=[document_id(row["asset_id"])], include=["metadatas"])
    assert saved["metadatas"][0]["inventory_verified"] == "true"


def test_ingested_ids_match_deterministic_ids(tmp_path, asset_csv_files):
    store = ingest(tmp_path, asset_csv_files["v2"])
    assert set(store.get()["ids"]) == set(expected_ids(asset_csv_files["v2"]))

    again = ingest(tmp_path, asset_csv_files["v2"])
    assert set(again.get()["ids"]) == set(expected_ids(asset_csv_files["v2"]))


def test_rerun_creates_no_duplicates(tmp_path, asset_csv_files):
    first = ingest(tmp_path, asset_csv_files["v2"])
    first_snapshot = snapshot(first)

    second = ingest(tmp_path, asset_csv_files["v2"])
    second_snapshot = snapshot(second)

    assert len(first_snapshot) == 7
    assert len(second_snapshot) == 7
    assert set(second_snapshot) == set(expected_ids(asset_csv_files["v2"]))
    assert second_snapshot == first_snapshot

    reopened = open_store(tmp_path)
    assert len(reopened.get()["ids"]) == 7


def test_metadata_preserves_all_schema_v2_fields(tmp_path, asset_csv_files):
    store = ingest(tmp_path, asset_csv_files["v2"])
    rows = {row["asset_id"]: row for row in load_assets(str(asset_csv_files["v2"]))}

    for asset_id, row in rows.items():
        data = store.get(ids=[document_id(asset_id)])
        assert data["metadatas"], f"no document stored for {asset_id}"
        metadata = data["metadatas"][0]
        assert set(metadata.keys()) == set(V2_COLUMNS)
        for field in V2_COLUMNS:
            expected = str(row[field]).strip() or UNKNOWN
            assert metadata[field] == expected, f"{asset_id}: {field} mismatch"


def test_metadata_contains_assessment_evidence(tmp_path, asset_csv_files):
    store = ingest(tmp_path, asset_csv_files["v2"])
    metadata = store.get(ids=[document_id("SRV-001")])["metadatas"][0]

    assert metadata["asset_id"] == "SRV-001"
    assert metadata["business_criticality"] == "Mission Critical"
    assert metadata["data_sensitivity"] == "Restricted"
    assert metadata["network_zone"] == "Restricted"
    assert metadata["environment"] == "unknown"
    assert metadata["internet_exposed"] == "no"
    assert metadata["asset_type"] == "database"
    assert metadata["data_classification"] == "PCI-DSS"
    assert metadata["confidentiality_requirement"] == "X"
    assert metadata["integrity_requirement"] == "X"
    assert metadata["availability_requirement"] == "X"
    assert metadata["source"] == "synthetic_sample"
    assert metadata["source_reference"] == "automated schema fixture"
    assert metadata["is_synthetic"] == "true"
    assert metadata["schema_version"] == "2.0"


def test_blank_optional_values_become_unknown(tmp_path, asset_csv_files):
    row = load_assets(str(asset_csv_files["v2"]))[0]
    row["owner"] = ""
    row["business_function"] = "   "
    row["data_classification"] = ""

    document = build_v2_document(row)
    assert document.metadata["owner"] == UNKNOWN
    assert document.metadata["business_function"] == UNKNOWN
    assert document.metadata["data_classification"] == UNKNOWN
    assert document.metadata["asset_id"] == row["asset_id"]
    assert f"owner {UNKNOWN}" in document.page_content


def test_original_collection_not_modified(tmp_path, monkeypatch, asset_csv_files):
    monkeypatch.setattr(ingest_assets, "CHROMA_PERSIST_DIR", str(tmp_path))
    monkeypatch.setattr(
        ingest_assets,
        "HuggingFaceEmbeddings",
        lambda model_name: DummyEmbeddings(),
    )

    original_store = ingest_assets.ingest_to_chromadb(str(asset_csv_files["v1"]))
    before = snapshot(original_store)
    assert len(before) == 7

    ingest(tmp_path, asset_csv_files["v2"])

    after = snapshot(open_store(tmp_path, collection=COLLECTION_NAME))
    assert after == before
    assert all(not doc_id.startswith("asset:") for doc_id in after)

    v2_ids = set(open_store(tmp_path, collection=COLLECTION_NAME_V2).get()["ids"])
    assert v2_ids == set(expected_ids(asset_csv_files["v2"]))
    assert set(before).isdisjoint(v2_ids)


def write_invalid_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for row in rows:
            writer.writerow([row[column] for column in header])


def test_invalid_schema_rejected_before_any_write(tmp_path, asset_csv_files):
    rows = load_assets(str(asset_csv_files["v2"]))
    bad_csv = tmp_path / "invalid.csv"
    write_invalid_csv(bad_csv, [c for c in V2_COLUMNS if c != "vendor"], rows)

    store_dir = tmp_path / "store"
    with pytest.raises(ValueError) as excinfo:
        ingest_v2_to_chromadb(
            csv_file=str(bad_csv),
            persist_directory=str(store_dir),
            embeddings=DummyEmbeddings(),
        )

    message = str(excinfo.value)
    assert "validation failed" in message
    assert "missing column(s): vendor" in message
    assert not store_dir.exists()


def test_missing_required_field_rejected(tmp_path, asset_csv_files):
    rows = load_assets(str(asset_csv_files["v2"]))
    rows[0] = dict(rows[0])
    rows[0]["asset_id"] = ""
    bad_csv = tmp_path / "missing_id.csv"
    write_invalid_csv(bad_csv, V2_COLUMNS, rows)

    with pytest.raises(ValueError) as excinfo:
        ingest(tmp_path, csv_file=bad_csv)
    assert "required field 'asset_id'" in str(excinfo.value)
    assert not (tmp_path / "chroma.sqlite3").exists()


def test_missing_file_rejected(tmp_path):
    with pytest.raises(ValueError) as excinfo:
        ingest_v2_to_chromadb(
            csv_file=str(tmp_path / "does_not_exist.csv"),
            persist_directory=str(tmp_path / "store"),
            embeddings=DummyEmbeddings(),
        )
    assert "file not found" in str(excinfo.value)
