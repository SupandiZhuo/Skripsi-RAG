"""Regression tests for the evidence import and scanner-query patch."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from skripsi_rag.context_csv import preview_evidence_jsonl, preview_evidence_csv
from skripsi_rag.rag_retrieval import build_scanner_document_query, document_coverage, retrieve_group_context
from skripsi_rag.ingest_assets import build_context_documents
from skripsi_rag.asset_csv import preview_asset_import


def record(**updates):
    return dict({"asset_id": "A", "source_id": "survey", "document_id": "D1", "source": "Survey",
                 "source_reference": "One survey response", "last_updated": "2026-12-01",
                 "is_synthetic": True, "content": "Browser sessions and authorized records."}, **updates)


def jsonl(*records):
    return "\n".join(json.dumps(r) for r in records).encode()


def test_jsonl_preserves_distinct_ids_with_shared_source_reference():
    one, two = record(), record(document_id="D2", verified_by_role="operator")
    preview = preview_evidence_jsonl(jsonl(one, two), {"A"})
    assert preview.records == [one, two]
    assert [row["Status"] for row in preview.rows] == ["Ready", "Ready"]
    assert build_context_documents(one)[0].metadata["chunk_id"] != build_context_documents(two)[0].metadata["chunk_id"]


def test_jsonl_rejects_duplicate_ids_wrong_asset_and_bad_json():
    preview = preview_evidence_jsonl(jsonl(record(), record(), record(asset_id="B"),
        record(document_id="D2", is_synthetic="true")) + b"\nnot json\n", {"A"})
    assert not preview.records
    assert [row["Status"] for row in preview.rows] == ["Invalid"] * 5
    assert "Duplicate" in preview.rows[0]["Detail"]
    assert "existing inventory asset" in preview.rows[2]["Detail"]


def test_query_has_finding_topics_and_no_raw_request_or_labels():
    query = build_scanner_document_query({"title": "Possible Cross-site Scripting", "cwe_ids": ["CWE-79", "secret"],
                                         "request": "secret"}, {"business_function": "Student reports", "expert_labels": "secret"})
    assert "CWE-79" in query and "browser sessions" in query and "Student reports" in query
    assert "secret" not in query


def test_coverage_counts_documents_not_chunks_and_reports_errors():
    docs = build_context_documents(record(content="abc " * 1500))
    class Store:
        def get(self, where, include):
            selected = [d for d in docs if d.metadata["asset_id"] == where["asset_id"]]
            return {"ids": [d.metadata["chunk_id"] for d in selected], "metadatas": [d.metadata for d in selected]}
    assert document_coverage(Store(), "A") == {"status": "indexed", "documents": 1, "chunks": len(docs)}
    assert document_coverage(Store(), "B")["status"] == "asset_has_no_documents"
    assert document_coverage(None, "A")["documents"] is None
    assert document_coverage(object(), "A")["status"] == "retrieval_failed"


def test_retrieval_keeps_threshold_and_exact_asset_checks():
    class Store:
        def similarity_search_with_relevance_scores(self, query, k, filter):
            assert filter == {"asset_id": "A"}
            return [(build_context_documents(record())[0], 0.8),
                    (build_context_documents(record(asset_id="B"))[0], 0.9),
                    (build_context_documents(record(document_id="D2"))[0], 0.1)]
    result = retrieve_group_context(Store(), "test", "A", top_k=3, relevance_threshold=0.15)
    assert result.status == "available" and len(result.accepted) == 1
    assert {d.rejection_reason for d in result.rejected} == {"asset_id_mismatch", "below_relevance_threshold"}
    assert all(not d.content and not d.metadata for d in result.rejected)


@pytest.mark.parametrize("inventory,evidence,count", [("01", "02", 10), ("03", "04", 10), ("05", "06", 2)])
def test_optional_private_csv_imports(inventory, evidence, count):
    root = Path(__file__).resolve().parents[1] / "data/private/manual-import"
    root /= "demo" if inventory == "01" else "orion"
    inventories = list(root.glob(inventory + "*.csv"))
    if not inventories:
        pytest.skip("Optional private import fixtures not installed")
    assets = preview_asset_import(inventories[0].read_bytes(), [])
    assert all(row["action"] == "add" for row in assets)
    ids = {row["asset_id"] for row in assets}
    preview = preview_evidence_csv(next(root.glob(evidence + "*.csv")).read_bytes(), ids)
    assert len(preview.records) == count == len(preview.rows)
    if inventory != "01":
        path = next(root.glob("*BASELINE.jsonl" if inventory == "03" else "*SCENARIOS.jsonl"))
        preview = preview_evidence_jsonl(path.read_bytes(), ids)
        assert len(preview.records) == count == len(preview.rows)
