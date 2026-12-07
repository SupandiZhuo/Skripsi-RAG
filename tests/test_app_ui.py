"""Headless regressions for the three-page Asset Intel workflow (offline fakes)."""

from dataclasses import asdict
import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest
from test_va_import import csv_bytes, finding


ASSETS = [
    {
        "asset_id": "SRV-001",
        "asset_name": "Payment Gateway Database",
        "ip_address": "10.0.0.10",
        "description": "Stores payment data.",
        "asset_type": "database",
        "business_criticality": "Mission Critical",
        "internet_exposed": "no",
        "network_zone": "Restricted",
        "data_sensitivity": "Restricted",
        "environment": "production",
        "confidentiality_requirement": "H",
        "integrity_requirement": "H",
        "availability_requirement": "H",
        "software_inventory_json": "[]",
    },
    {
        "asset_id": "SRV-002",
        "asset_name": "Corporate Web Portal",
        "ip_address": "10.0.0.20",
        "description": "Public-facing portal.",
        "asset_type": "web_server",
        "business_criticality": "High",
        "internet_exposed": "yes",
        "network_zone": "DMZ",
        "data_sensitivity": "Public",
        "environment": "production",
        "confidentiality_requirement": "L",
        "integrity_requirement": "L",
        "availability_requirement": "L",
        "software_name": "Apache HTTP Server",
        "software_version": "2.4.51",
        "cpe": "cpe:2.3:a:apache:http_server:2.4.51:*:*:*:*:*:*:*",
        "software_inventory_json": json.dumps([{
            "name": "Apache HTTP Server",
            "version": "2.4.51",
            "cpe": "cpe:2.3:a:apache:http_server:2.4.51:*:*:*:*:*:*:*",
        }]),
    },
]


class _FakeEmbeddings:
    def __init__(self, *args, **kwargs):
        pass

    def embed_documents(self, documents):
        return [[0.0, 1.0] for _ in documents]


class _FakeVectorStore:
    last_instance = None
    instances = {}

    def __init__(self, *args, **kwargs):
        self.name = kwargs.get("collection_name", "assets")
        self.metadata = kwargs.get("collection_metadata", {})
        self.embeddings = kwargs.get("embedding_function")
        self.records = {row["asset_id"]: dict(row) for row in ASSETS}
        self.document_texts = {}
        self._collection = self
        self.search_calls = []
        self.documents = [(_document_fixture("SRV-002"), 0.9), (_document_fixture("SRV-001"), 0.99)]
        self.instances[self.name] = self
        _FakeVectorStore.last_instance = self

    def get(self, ids=None, include=None, where=None, limit=None):
        if where is not None:
            docs = [doc for doc, _ in self.documents if doc.metadata.get("asset_id") == where.get("asset_id")]
            return {"ids": [doc.metadata["chunk_id"] for doc in docs[:limit]]}
        if ids is not None:
            found = [doc_id.removeprefix("asset:") for doc_id in ids if doc_id.removeprefix("asset:") in self.records]
            return {
                "ids": [f"asset:{asset_id}" for asset_id in found],
                "metadatas": [dict(self.records[asset_id]) for asset_id in found],
                "documents": [self.document_texts.get(asset_id, "") for asset_id in found],
            }
        ids = [f"asset:{asset_id}" for asset_id in self.records]
        return {"ids": ids, "metadatas": [dict(row) for row in self.records.values()]}

    def update(self, ids, metadatas):
        for doc_id, updates in zip(ids, metadatas):
            asset_id = doc_id.removeprefix("asset:")
            self.records[asset_id].update(updates)

    def add(self, ids, documents, metadatas, embeddings):
        for doc_id, document, metadata in zip(ids, documents, metadatas):
            asset_id = doc_id.removeprefix("asset:")
            if asset_id in self.records:
                raise ValueError("Duplicate ID")
            self.records[asset_id] = dict(metadata)
            self.document_texts[asset_id] = document

    def update_documents(self, ids, documents):
        for doc_id, document in zip(ids, documents):
            asset_id = doc_id.removeprefix("asset:")
            self.records[asset_id] = dict(document.metadata)
            self.document_texts[asset_id] = document.page_content

    def add_documents(self, documents, ids):
        self.update_documents(ids, documents)
        return ids

    def similarity_search_with_relevance_scores(self, query, k=3, filter=None):
        self.search_calls.append({"query": query, "k": k, "filter": filter})
        if self.name == "organizational_context":
            # Return an unrelated document too, testing the defensive post-filter.
            return self.documents[:k]
        docs = [
            (SimpleNamespace(metadata=dict(row), page_content=row.get("description", "")), 0.9 - i * 0.1)
            for i, row in enumerate(self.records.values())
        ]
        return docs[:k]


def _patch_streamlit_dependencies(monkeypatch):
    from skripsi_rag import assessment_history
    import langchain_chroma
    import langchain_huggingface
    import streamlit as st

    monkeypatch.setattr(langchain_chroma, "Chroma", _FakeVectorStore)
    monkeypatch.setattr(langchain_huggingface, "HuggingFaceEmbeddings", _FakeEmbeddings)
    history = []
    monkeypatch.setattr(assessment_history, "load_history", lambda **kwargs: list(history))
    monkeypatch.setattr(assessment_history, "save_assessment", history.append)
    monkeypatch.setattr(assessment_history, "delete_record", lambda record: history.remove(record))
    _FakeVectorStore.instances = {}
    st.cache_data.clear()
    st.cache_resource.clear()
    return history


def _app_test(monkeypatch, page="Vulnerability Analysis"):
    _patch_streamlit_dependencies(monkeypatch)
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=60)
    app.session_state["nav_page"] = page
    return app


def test_theme_is_native_and_both_theme_variants_are_configured(monkeypatch):
    import tomllib

    configuration = tomllib.loads(
        (Path(__file__).resolve().parents[1] / ".streamlit/config.toml").read_text()
    )
    assert configuration["theme"]["base"] == "light"
    assert configuration["theme"]["paddingTop"] == "0.5rem"
    assert configuration["client"]["toolbarMode"] == "viewer"
    for variant in ("light", "dark"):
        assert configuration["theme"][variant]["backgroundColor"]
        assert configuration["theme"][variant]["textColor"]
        assert configuration["theme"][variant]["secondaryBackgroundColor"]
        assert configuration["theme"][variant]["sidebar"]["backgroundColor"]
    app = _app_test(monkeypatch).run(timeout=60)
    assert not app.exception
    assert not any(button.key == "theme_toggle" for button in app.button)


def test_navigation_has_exactly_three_pages_and_defaults_to_analysis(monkeypatch):
    app = _app_test(monkeypatch).run(timeout=60)

    assert not app.exception
    assert app.radio(key="nav_page").options == [
        "Vulnerability Analysis",
        "Asset Inventory",
        "Analysis History",
    ]
    assert app.session_state["nav_page"] == "Vulnerability Analysis"
    assert app.get("file_uploader")
    assert not any(element.key == "cve_input" for element in app.text_input)
    assert app.text_input(key="gemini_model").value
    assert any("Settings" in expander.label for expander in app.expander)

def test_asset_list_selection_opens_matching_asset_details(monkeypatch):
    app = _app_test(monkeypatch, "Asset Inventory").run(timeout=60)
    assert not app.exception

    app.selectbox(key="inventory_asset_select").select("SRV-002").run(timeout=60)

    assert not app.exception
    assert app.session_state["inventory_selected_asset_id"] == "SRV-002"
    assert any("Corporate Web Portal" in str(element.value) for element in app.subheader)
    assert any("Business Criticality" in element.value.columns for element in app.dataframe)
    assert any(expander.label == "More fields" and not expander.proto.expanded for expander in app.expander)
    assert app.checkbox(key="sw_verified_SRV-002")


def test_asset_edit_persists_metadata_without_changing_stable_id(monkeypatch):
    app = _app_test(monkeypatch, "Asset Inventory").run(timeout=60)
    app.selectbox(key="inventory_asset_select").select("SRV-002").run(timeout=60)
    app.text_input(key="am_name_SRV-002").set_value("Edited Portal")

    save_button = next(button for button in app.button if button.label == "Save changes")
    save_button.click().run(timeout=60)

    assert not app.exception
    stored = _FakeVectorStore.last_instance.records["SRV-002"]
    assert stored["asset_name"] == "Edited Portal"
    assert stored["asset_id"] == "SRV-002"


@pytest.mark.parametrize("inventory", ['{"unreadable inventory":', '[{"cpe":"unknown"}]'])
def test_metadata_edit_preserves_inventory_that_cannot_be_edited(monkeypatch, inventory):
    monkeypatch.setitem(ASSETS[1], "software_inventory_json", inventory)
    monkeypatch.setitem(ASSETS[1], "cpe", "unknown")
    app = _app_test(monkeypatch, "Asset Inventory").run(timeout=60)
    app.selectbox(key="inventory_asset_select").select("SRV-002").run(timeout=60)
    assert any("Software inventory could not be loaded" in error.value for error in app.error)
    assert not any(button.key == "sw_save_SRV-002" for button in app.button)
    app.text_input(key="am_name_SRV-002").set_value("Edited without replacing inventory")
    next(button for button in app.button if button.label == "Save changes").click().run(timeout=60)
    assert not app.exception
    stored = _FakeVectorStore.instances["corporate_assets_v2"].records["SRV-002"]
    assert stored["asset_name"] == "Edited without replacing inventory"
    assert stored["software_inventory_json"] == inventory
    assert stored["cpe"] == "unknown"


def test_inventory_analysis_action_preselects_stable_asset_id(monkeypatch):
    app = _app_test(monkeypatch, "Asset Inventory").run(timeout=60)
    app.selectbox(key="inventory_asset_select").select("SRV-002").run(timeout=60)
    app.button(key="inventory_analyze_action").click().run(timeout=60)

    assert not app.exception
    assert app.session_state["nav_page"] == "Vulnerability Analysis"
    assert app.session_state["analysis_asset_select"] == "SRV-002"


def test_software_inventory_verification_is_explicit_and_persisted(monkeypatch):
    app = _app_test(monkeypatch, "Asset Inventory").run(timeout=60)
    app.selectbox(key="inventory_asset_select").select("SRV-002").run(timeout=60)
    assert app.checkbox(key="sw_verified_SRV-002").value is False
    app.checkbox(key="sw_verified_SRV-002").check().run(timeout=60)
    app.button(key="sw_save_SRV-002").click().run(timeout=60)
    assert not app.exception
    assert _FakeVectorStore.last_instance.records["SRV-002"]["inventory_verified"] == "true"


def test_unverified_unknown_cpe_can_be_saved_without_losing_source_metadata(monkeypatch):
    item = {"name": "PostgreSQL", "software_name": "PostgreSQL", "version": "16",
            "software_version": "16", "cpe": "unknown", "source_reference": "Test questionnaire"}
    monkeypatch.setitem(ASSETS[1], "software_inventory_json", json.dumps([item]))
    monkeypatch.setitem(ASSETS[1], "is_synthetic", "true")
    app = _app_test(monkeypatch, "Asset Inventory").run(timeout=60)
    app.selectbox(key="inventory_asset_select").select("SRV-002").run(timeout=60)
    assert any("demo data" in warning.value for warning in app.warning)
    app.button(key="sw_save_SRV-002").click().run(timeout=60)
    assert not app.exception
    metadata = _FakeVectorStore.instances["corporate_assets_v2"].records["SRV-002"]
    assert json.loads(metadata["software_inventory_json"]) == [item]
    assert metadata["inventory_verified"] == "false"


def test_unknown_cpe_does_not_allow_complete_inventory_verification(monkeypatch):
    monkeypatch.setitem(ASSETS[1], "software_inventory_json", json.dumps([
        {"name": "PostgreSQL", "version": "16", "cpe": "unknown"}]))
    app = _app_test(monkeypatch, "Asset Inventory").run(timeout=60)
    app.selectbox(key="inventory_asset_select").select("SRV-002").run(timeout=60)
    app.checkbox(key="sw_verified_SRV-002").check().run(timeout=60)
    app.button(key="sw_save_SRV-002").click().run(timeout=60)
    assert not app.exception
    assert any("valid CPE for each" in error.value for error in app.error)
    assert _FakeVectorStore.instances["corporate_assets_v2"].records["SRV-002"].get("inventory_verified") != "true"


def _document_fixture(asset_id):
    from skripsi_rag.rag_retrieval import context_chunk_id

    content = f"Operational note for {asset_id}: public portal availability supports business operations."
    metadata = {
        "asset_id": asset_id, "source_id": "ops", "document_id": "portal-note",
        "source": "Operations handbook", "source_reference": "ops/portal.md",
        "last_updated": "2026-10-01", "is_synthetic": "true", "chunk_index": 0,
        "chunk_id": context_chunk_id(asset_id, "ops", "portal-note", 0),
        "content_sha256": hashlib.sha256(content.encode()).hexdigest(),
    }
    return SimpleNamespace(page_content=content, metadata=metadata)


def _ready_analysis(monkeypatch, justification="Assessment uses selected asset evidence.", configurations=None):
    from skripsi_rag import llm_assessment
    from skripsi_rag import nvd_client
    from skripsi_rag.llm_assessment import ContextualAssessment

    history = _patch_streamlit_dependencies(monkeypatch)
    calls = {"nvd": [], "model": []}

    def fetch(cve_id):
        calls["nvd"].append(cve_id)
        return {
            "cve_id": cve_id, "description": "Test vulnerability description.",
            "base_score": 9.8, "vector_string": "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H",
            "configurations": configurations or [], "nvd_snapshot_id": "fixture-snapshot",
            "nvd_cvss_source": "nvd@nist.gov", "cvss_version": "3.1",
        }, "Fixture NVD snapshot"

    def analyze(api_key, cve_desc, original_vector, asset_context, model, provider="gemini"):
        description, vector, context = cve_desc, original_vector, asset_context
        calls["model"].append({"description": description, "vector": vector, "context": context, "model": model})
        evidence_id = context["retrieved_evidence"][0]["evidence_id"] if context["retrieved_evidence"] else context["asset_evidence_id"]
        return ContextualAssessment.model_validate({
            "confidentiality_requirement": "H", "integrity_requirement": "H", "availability_requirement": "H",
            "metric_reasons": {metric: {"reason": "Supported by supplied organizational evidence.", "evidence_ids": [evidence_id]}
                               for metric in ("CR", "IR", "AR")},
            "organizational_priority": "P1", "justification": justification,
            "remediation": "Apply the vendor patch.",
        })

    monkeypatch.setattr(nvd_client, "fetch_cve_from_nvd", fetch)
    monkeypatch.setattr(llm_assessment, "analyze_with_llm", analyze)
    from skripsi_rag import pipeline
    monkeypatch.setattr(pipeline, "analyze_with_llm", analyze)
    uploaded = io.BytesIO(csv_bytes([finding(CVEList="CVE-2021-44228")]))
    uploaded.name = "synthetic-va.csv"
    import streamlit as st
    monkeypatch.setattr(st, "file_uploader", lambda *args, **kwargs: uploaded)
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=60)
    app.session_state["analysis_asset_preselect"] = "SRV-002"
    app.run(timeout=60)
    app.text_input(key="gemini_api_key").set_value("test-key").run(timeout=60)
    return app, calls, history


def _submit_analysis(app):
    app.checkbox(key="cloud_consent").check()
    next(button for button in app.button if button.label == "Run Analysis").click().run(timeout=60)
    return app


def _upload_scanner_findings(app, monkeypatch, rows):
    import streamlit as st

    uploaded = io.BytesIO(csv_bytes(rows, headers=list(finding())
                                   + ["CWEList", "Parameter", "Description", "Impact", "Recommendation"]))
    uploaded.name = "grouping-fixture.csv"
    monkeypatch.setattr(st, "file_uploader", lambda *args, **kwargs: uploaded)
    app.run(timeout=60)
    app.selectbox(key="analysis_asset_select").select("SRV-002").run(timeout=60)


def _run_uploaded_report(app):
    next(button for button in app.button if button.label == "Run Analysis").click().run(timeout=60)
    assert not app.exception
    return app.session_state["va_batch"]


def _review_queue(app):
    return next(table.value for table in app.dataframe if "Next Action" in table.value.columns)


def test_analysis_uses_selected_asset_document_evidence_and_keeps_result_on_rerun(monkeypatch):
    app, calls, history = _ready_analysis(monkeypatch)
    _submit_analysis(app)
    assert not app.exception
    record = app.session_state["analysis_record"]
    assert record.asset_id == "SRV-002"
    assert record.base_score == 9.8
    assert record.applicability == "Unknown"
    assert record.priority is None
    assert record.investigation_priority in {"P1", "P2", "P3", "P4"}
    context = calls["model"][0]["context"]
    assert context["asset"]["asset_id"] == "SRV-002"
    assert "confidentiality_requirement" not in context["asset"]
    assert len(context["retrieved_evidence"]) == 1
    assert context["retrieved_evidence"][0]["metadata"]["asset_id"] == "SRV-002"
    assert record.evidence["model_context"] == context
    assert record.provenance["model_input"]["asset_context"] == context
    assert record.provenance["assessment"]["nvd_snapshot_id"] == "fixture-snapshot"
    assert record.provenance["source"] == "Acunetix CSV"
    assert record.evidence["scanner_finding"]["cve_ids"] == ["CVE-2021-44228"]
    assert record.model_output["metric_reasons"]["CR"]["evidence_ids"]
    rag = next(expander for expander in app.expander if expander.label == "Retrieved Context (RAG)")
    assert any(caption.value == "Cited in the CVE assessment for CVE-2021-44228." for caption in rag.caption)
    assert "test-key" not in json.dumps(asdict(record))
    store = _FakeVectorStore.instances["organizational_context"]
    assert store.search_calls[0]["filter"] == {"asset_id": "SRV-002"}
    assert record.evidence["document_retrieval"]["rejected"][0]["rejection_reason"] == "asset_id_mismatch"
    assert app.button(key="new_analysis")
    # Reruns must preserve results without making another model call.
    app.run(timeout=60)
    assert not app.exception
    assert app.session_state["analysis_result"]["cve_id"] == "CVE-2021-44228"
    assert len(calls["model"]) == 1
    assert {"Justification Details", "Retrieved Context (RAG)", "Technical Details (CVSS, CPE, etc.)"}.issubset(
        {expander.label for expander in app.expander}
    )
    app.button(key="save_analysis").click().run(timeout=60)
    assert not app.exception
    assert len(history) == 1
    assert app.session_state["analysis_result"] is not None
    app.button(key="new_analysis").click().run(timeout=60)
    assert not app.exception
    assert app.session_state["analysis_result"] is None
    assert not any(checkbox.key == "cloud_consent" for checkbox in app.checkbox)
    assert app.session_state["cloud_consent"] is False


def test_cloud_consent_is_explicit_and_blocks_external_calls(monkeypatch):
    app, calls, _ = _ready_analysis(monkeypatch)
    next(button for button in app.button if button.label == "Run Analysis").click().run(timeout=60)
    assert not app.exception
    assert not calls["nvd"] and not calls["model"]
    assert any("consent" in item.value.lower() for item in [*app.error, *app.warning])


def test_mixed_report_still_reviews_locally_without_gemini_consent(monkeypatch):
    import streamlit as st

    app, calls, _ = _ready_analysis(monkeypatch)
    uploaded = io.BytesIO(csv_bytes([
        finding(CVEList="CVE-2021-44228"),
        finding(CVEList='""', Name="Configuration finding"),
    ]))
    uploaded.name = "mixed-report.csv"
    monkeypatch.setattr(st, "file_uploader", lambda *args, **kwargs: uploaded)
    app.run(timeout=60)
    app.selectbox(key="analysis_asset_select").select("SRV-002")
    next(button for button in app.button if button.label == "Run Analysis").click().run(timeout=60)
    assert not app.exception
    assert not calls["nvd"] and not calls["model"]
    blocked, scanner_only = app.session_state["va_batch"]["cases"]
    assert blocked["status"] == "blocked"
    assert {"stage": "privacy", "error_type": "cloud_consent_required"} in blocked["failures"]
    assert blocked["assessment_source"] == scanner_only["assessment_source"] == "scanner"
    assert scanner_only["status"] == "no_cve"
    assert all(case["scanner_review"]["retrieval"]["accepted"] for case in (blocked, scanner_only))
    assert _review_queue(app)["Next Action"].tolist() == ["Review", "Review"]


def test_result_html_escapes_untrusted_model_summary(monkeypatch):
    app, _, _ = _ready_analysis(monkeypatch, justification='<img src=x onerror="alert(1)"> & evidence')
    _submit_analysis(app)
    assert not app.exception
    html = "\n".join(element.proto.body for element in app.get("html"))
    assert "&lt;img src=x onerror=&quot;alert(1)&quot;&gt; &amp; evidence" in html
    assert '<img src=x onerror="alert(1)">' not in html


def test_no_accepted_document_evidence_is_explicit_and_not_substituted(monkeypatch):
    app, calls, _ = _ready_analysis(monkeypatch)
    monkeypatch.setattr(_FakeVectorStore, "similarity_search_with_relevance_scores", lambda *args, **kwargs: [])
    _submit_analysis(app)
    assert not app.exception
    assert calls["model"][0]["context"]["retrieved_evidence"] == []
    assert calls["model"][0]["context"]["asset"]["asset_id"] == "SRV-002"
    assert any("No accepted document evidence" in warning.value for warning in app.warning)


def test_unmapped_target_is_retained_without_external_calls(monkeypatch):
    app, calls, _ = _ready_analysis(monkeypatch)
    app.selectbox(key="analysis_asset_select").select("")
    next(button for button in app.button if button.label == "Run Analysis").click().run(timeout=60)
    assert not app.exception
    assert not calls["nvd"] and not calls["model"]
    case = app.session_state["va_batch"]["cases"][0]
    assert case["status"] == "unmapped_asset"
    assert case["next_action"] == "Map asset"
    assert "organizational_context" not in _FakeVectorStore.instances


def test_upload_change_clears_results_and_requires_new_consent(monkeypatch):
    app, calls, _ = _ready_analysis(monkeypatch)
    _submit_analysis(app)
    import streamlit as st
    uploaded = io.BytesIO(csv_bytes([finding(CVEList='""')]))
    uploaded.name = "other-report.csv"
    monkeypatch.setattr(st, "file_uploader", lambda *args, **kwargs: uploaded)
    app.run(timeout=60)
    assert not app.exception
    assert app.session_state["va_batch"] is None
    assert not any(checkbox.key == "cloud_consent" for checkbox in app.checkbox)
    assert app.session_state["cloud_consent"] is False
    assert app.selectbox(key="analysis_asset_select").value == ""
    assert len(calls["model"]) == 1


def test_confirmed_applicability_produces_separate_deterministic_priority(monkeypatch):
    configs = [{"nodes": [{"operator": "OR", "cpeMatch": [{"vulnerable": True,
        "criteria": ASSETS[1]["cpe"]}]}]}]
    app, calls, _ = _ready_analysis(monkeypatch, configurations=configs)
    _submit_analysis(app)
    assert not app.exception
    case = app.session_state["va_batch"]["cases"][0]
    assert case["status"] == "complete"
    assert case["assessment"]["applicability"]["status"] == "Confirmed"
    assert case["assessment"]["deterministic_priority"] in {"P1", "P2", "P3", "P4"}
    assert case["assessment"]["technical_severity"] == "Critical"
    assert case["next_action"] == "Remediate"
    assert case["assessment_source"] == "nvd"
    assert len(calls["model"]) == 1


def test_locations_export_is_rejected_before_any_external_call(monkeypatch):
    app, calls, _ = _ready_analysis(monkeypatch)
    import streamlit as st
    uploaded = io.BytesIO(b"Name,URL,FullURL,Inputs (Name:Type)\na,b,c,d\n")
    uploaded.name = "locations.csv"
    monkeypatch.setattr(st, "file_uploader", lambda *args, **kwargs: uploaded)
    app.run(timeout=60)
    assert not app.exception
    assert any("Locations export" in error.value for error in app.error)
    assert not calls["nvd"] and not calls["model"]


def test_cveless_report_builds_review_queue_using_local_rag_without_cloud_calls(monkeypatch):
    app, calls, _ = _ready_analysis(monkeypatch)
    import streamlit as st
    from skripsi_rag import llm_assessment

    def unexpected_provider(*args, **kwargs):
        pytest.fail("CVE-less review must not call Gemini")

    monkeypatch.setattr(llm_assessment, "_build_llm", unexpected_provider)
    uploaded = io.BytesIO(csv_bytes([
        finding(CVEList='""', CWEList="CWE-200", Recommendation="Set a restrictive policy."),
        finding(CVEList='""', Name="Configuration finding"),
    ], headers=list(finding()) + ["CWEList", "Recommendation"]))
    uploaded.name = "no-cve.csv"
    monkeypatch.setattr(st, "file_uploader", lambda *args, **kwargs: uploaded)
    app.run(timeout=60)
    app.selectbox(key="analysis_asset_select").select("SRV-002")
    app.text_input(key="gemini_api_key").set_value("")
    next(button for button in app.button if button.label == "Run Analysis").click().run(timeout=60)
    assert not app.exception
    assert not calls["nvd"] and not calls["model"]
    cases = app.session_state["va_batch"]["cases"]
    assert len(cases) == 2
    assert all(case["status"] == "no_cve" and case["assessment_source"] == "scanner" for case in cases)
    assert all(case["assessment"] is None and case["scanner_review"]["model_output"] is None for case in cases)
    assert all(case["scanner_review"]["retrieval"]["accepted"] for case in cases)
    store = _FakeVectorStore.instances["organizational_context"]
    assert len(store.search_calls) == 2
    assert all(call["filter"] == {"asset_id": "SRV-002"} for call in store.search_calls)
    queue = _review_queue(app)
    assert queue["CWE"].tolist() == ["CWE-200", ""]
    assert queue["Next Action"].tolist() == ["Review", "Review"]
    rag = next(expander for expander in app.expander if expander.label == "Retrieved Context (RAG)")
    assert rag.proto.expanded
    assert any(element.value == "Operations handbook" for element in rag.text)
    assert any("Operational note for SRV-002" in element.value for element in rag.text)
    assert any(caption.value == "Decision evidence: Asset profile" for caption in rag.caption)
    assert not any("Cited for the scanner review decision" in caption.value for caption in rag.caption)
    assert any(element.value == "Set a restrictive policy." for element in app.markdown)
    assert len(app.get("download_button")) == 3


def test_missing_nvd_data_preserves_cve_in_scanner_review_queue(monkeypatch):
    from skripsi_rag import nvd_client

    app, calls, _ = _ready_analysis(monkeypatch)

    def unavailable(cve_id):
        calls["nvd"].append(cve_id)
        return None, "unavailable"

    monkeypatch.setattr(nvd_client, "fetch_cve_from_nvd", unavailable)
    _submit_analysis(app)
    assert not app.exception
    assert calls["nvd"] == ["CVE-2021-44228"] and not calls["model"]
    case = app.session_state["va_batch"]["cases"][0]
    assert case["status"] == "nvd_unavailable"
    assert case["assessment_source"] == "scanner"
    assert case["scanner_review"]["retrieval"]["accepted"]
    queue = _review_queue(app)
    assert queue.iloc[0]["CVE"] == "CVE-2021-44228"
    assert queue.iloc[0]["Next Action"] == "Review"


def _open_mapped_report(monkeypatch, tmp_path, rows):
    import streamlit as st
    from skripsi_rag.service_scope import save_service
    from skripsi_rag.va_import import parse_acunetix_csv

    monkeypatch.chdir(tmp_path)
    uploaded = io.BytesIO(csv_bytes(rows, headers=list(finding())
                                   + ["CWEList", "Parameter", "Description", "Recommendation"]))
    uploaded.name = "scanner-only.csv"
    report = parse_acunetix_csv(uploaded.getvalue(), uploaded.name)
    target = report["findings"][0]["target"]
    save_service(target, "Portal", ["SRV-002"], {asset["asset_id"]: asset for asset in ASSETS})
    monkeypatch.setattr(st, "file_uploader", lambda *args, **kwargs: uploaded)
    return _app_test(monkeypatch).run(timeout=60)


@pytest.mark.parametrize("consent", [True, False])
def test_scanner_uses_gemini_and_rag_with_explicit_consent(monkeypatch, tmp_path, consent):
    from skripsi_rag import llm_assessment

    review_inputs = []

    def analyze(*, model, api_key, scanner, asset_context):
        review_inputs.append((model, api_key, scanner, asset_context))
        evidence_id = asset_context["retrieved_evidence"][0]["evidence_id"]
        return {"impact": "material", "reason": "The portal supports business operations.",
                "evidence_ids": [evidence_id], "verification_needed": "Confirm which component was affected.",
                "evidence_details": [{"evidence_id": evidence_id, "role": "potential_consequence"}]}

    monkeypatch.setattr(llm_assessment, "_analyze_scanner_review", analyze)
    monkeypatch.setitem(ASSETS[1], "is_synthetic", "true")
    app = _open_mapped_report(monkeypatch, tmp_path, [
        finding(CVEList="", Name="Configuration finding", CWEList="CWE-200"),
    ])
    assert app.selectbox(key="ai_provider").value == "Gemini"
    assert not any(widget.key == "llm_provider" for widget in app.selectbox)
    assert not any(widget.key == "va_scanner_mode" for widget in app.radio)
    app.text_input(key="gemini_api_key").set_value("test-key").run(timeout=60)
    app.checkbox(key="cloud_consent").set_value(consent)
    batch = _run_uploaded_report(app)
    assert batch["scanner_mode"] == "full"
    assert batch["requested_provider"] == "gemini"
    review = batch["cases"][0]["scanner_review"]
    assert review["retrieval"]["accepted"]
    assert any("Organizational evidence (RAG)" in element.value for element in app.markdown)
    if consent:
        (_, api_key, scanner, context), = review_inputs
        assert api_key == "test-key"
        assert scanner["cwe_ids"] == ["CWE-200"]
        assert [entry["metadata"]["asset_id"] for entry in context["retrieved_evidence"]] == ["SRV-002"]
        assert review["model_review_status"] == "accepted"
        assert review["review_basis"] == "document_evidence"
        assert review["evidence_ids"] == [context["retrieved_evidence"][0]["evidence_id"]]
    else:
        assert not review_inputs
        assert review["model_skip_reason"] == "cloud_consent_required"


def test_custom_scanner_endpoint_and_history_show_scans_and_group_decisions(monkeypatch, tmp_path):
    from unittest.mock import Mock

    from skripsi_rag import llm_assessment

    requests_sent = []

    def post(url, **options):
        requests_sent.append((url, options))
        content = {"impact": "unknown", "reason": "More evidence is needed.",
                   "evidence_ids": [], "verification_needed": "Check the documented component scope."}
        return SimpleNamespace(status_code=200, json=lambda: {"choices": [{"message": {"content": json.dumps(content)}}]})

    monkeypatch.setattr(llm_assessment.requests, "post", post)
    monkeypatch.setitem(ASSETS[1], "is_synthetic", "true")
    app = _open_mapped_report(monkeypatch, tmp_path, [finding(CVEList="", Name="Configuration finding")])
    app.selectbox(key="ai_provider").select("Custom").run(timeout=60)
    app.text_input(key="custom_api_url").set_value("https://provider.example/v1")
    app.text_input(key="custom_api_key").set_value("test-key")
    app.text_input(key="custom_model").set_value("test-model").run(timeout=60)
    next(widget for widget in app.checkbox if widget.key.startswith("custom_consent_")).check()
    batch = _run_uploaded_report(app)
    assert batch["cases"][0]["scanner_review"]["model_review_status"] == "accepted"
    (url, options), = requests_sent
    assert url.endswith("/v1/chat/completions")
    assert options["json"]["model"] == "test-model"
    app.text_input(key="custom_api_url").set_value("https://other.example/v1").run(timeout=60)
    assert not next(widget for widget in app.checkbox if widget.key.startswith("custom_consent_")).value
    next(widget for widget in app.selectbox if widget.label == "Group decision").select("Needs more evidence")
    next(widget for widget in app.text_area if widget.label == "Review note").set_value("Confirm the scope for all detections.")
    next(button for button in app.button if button.label == "Save group decision").click().run(timeout=60)
    app.radio(key="nav_page").set_value("Analysis History").run(timeout=60)
    assert not app.exception
    runs = next(table.value for table in app.dataframe if "Accepted AI assessments" in table.value.columns)
    assert runs["Provider"].tolist() == ["Custom"]
    assert runs["Groups"].tolist() == [1]
    reviews = next(table.value for table in app.dataframe if "Decision" in table.value.columns)
    assert reviews["Decision"].tolist() == ["Needs more evidence"]
    assert reviews["Note"].tolist() == ["Confirm the scope for all detections."]
    assert runs["Result"].tolist() == ["Available"]

    def unexpected_upload(*args, **kwargs):
        raise AssertionError("A saved result should open without a report upload.")

    import streamlit as st
    import langchain_chroma
    monkeypatch.setattr(st, "file_uploader", unexpected_upload)
    reopened = _app_test(monkeypatch, "Analysis History")
    open_chroma = Mock(side_effect=AssertionError("A saved result should not open Chroma."))
    monkeypatch.setattr(langchain_chroma, "Chroma", open_chroma)
    reopened.run(timeout=60)
    reopened.button(key="history_open_result").click().run(timeout=60)
    assert not reopened.exception
    assert reopened.session_state.get("va_batch") is None
    assert any(item.value == "Finding review queue" for item in reopened.subheader)
    assert any("Organizational evidence (RAG)" in item.value for item in reopened.markdown)
    assert any("Operational note for SRV-002" in item.proto.body for item in reopened.get("html"))
    assert next(widget for widget in reopened.selectbox if widget.label == "Group decision").value == "Needs more evidence"
    note = next(widget for widget in reopened.text_area if widget.label == "Review note")
    assert note.value == "Confirm the scope for all detections."
    note.set_value("Recorded while revisiting the saved scan.")
    next(button for button in reopened.button if button.label == "Save group decision").click().run(timeout=60)
    next(button for button in reopened.button if button.label == "← Back to history").click().run(timeout=60)
    assert not reopened.exception
    reviews = next(table.value for table in reopened.dataframe if "Decision" in table.value.columns)
    assert reviews["Note"].tolist() == ["Recorded while revisiting the saved scan."]
    assert len(requests_sent) == 1
    open_chroma.assert_not_called()


def test_scanner_inventory_conflict_is_reviewable_without_model_inference(monkeypatch):
    configs = [{"nodes": [{"operator": "OR", "cpeMatch": [{"vulnerable": True,
        "criteria": "cpe:2.3:a:other:product:1.0:*:*:*:*:*:*:*"}]}]}]
    app, calls, _ = _ready_analysis(monkeypatch, configurations=configs)
    _FakeVectorStore.instances["corporate_assets_v2"].records["SRV-002"]["inventory_verified"] = True
    _submit_analysis(app)
    assert not app.exception
    case = app.session_state["va_batch"]["cases"][0]
    assert case["status"] == "scanner_inventory_conflict"
    assert case["assessment"]["deterministic_priority"] is None
    assert not calls["model"]
    assert app.session_state["analysis_record"].provenance["case_status"] == "scanner_inventory_conflict"
    assert any("conflict" in warning.value for warning in app.warning)
    assert any("CR/IR/AR have not been assigned" in info.value for info in app.info)


def test_multiple_targets_need_individual_mapping_and_show_import_diagnostics(monkeypatch):
    app, calls, _ = _ready_analysis(monkeypatch)
    import streamlit as st
    uploaded = io.BytesIO(csv_bytes([finding(), finding(Target="https://second.example.test"), ["bad", "row"]]))
    uploaded.name = "multi.csv"
    monkeypatch.setattr(st, "file_uploader", lambda *args, **kwargs: uploaded)
    app.run(timeout=60)
    assert not app.exception
    mapping = [select for select in app.selectbox if select.key.startswith("va_map_")]
    assert len(mapping) == 3
    assert all(select.value == "" for select in mapping)
    assert any("Import diagnostics" in exp.label for exp in app.expander)
    next(button for button in app.button if button.label == "Run Analysis").click().run(timeout=60)
    assert not app.exception
    assert not calls["nvd"] and not calls["model"]
    assert len(app.session_state["va_batch"]["cases"]) == 3


def test_repeat_detections_group_automatically_and_share_asset_retrieval(monkeypatch):
    app, calls, _ = _ready_analysis(monkeypatch)
    scanner_rows = [finding(CVEList="", CWEList="CWE-200", Affects=path, Parameter=parameter)
                    for path, parameter in [("/one", "first"), ("/two", "second")]]
    _upload_scanner_findings(app, monkeypatch, scanner_rows)

    assert not any(heading.value == "Suggested review groups" for heading in app.subheader)
    assert not any(button.key == "va_group_confirm" for button in app.button)
    assert not any(expander.label == "More actions" for expander in app.expander)
    batch = _run_uploaded_report(app)
    group, = batch["groups"]
    assert group["grouping_status"] == "grouped"
    assert [item["finding_id"] for item in batch["report"]["findings"]] == group["finding_ids"]
    assert [(item["affects"], item["parameter"]) for item in batch["report"]["findings"]] == [
        ("/one", "first"), ("/two", "second"),
    ]
    assert len(batch["cases"]) == 2
    assert _review_queue(app)["Next Action"].tolist() == ["Review"]
    store = _FakeVectorStore.instances["organizational_context"]
    assert [call["filter"] for call in store.search_calls] == [{"asset_id": "SRV-002"}]
    assert not calls["nvd"] and not calls["model"]


def test_group_shows_shared_scanner_details_and_collapses_locations(monkeypatch, tmp_path):
    app = _open_mapped_report(monkeypatch, tmp_path, [
        finding(CVEList="", Affects="/one", Parameter="first", Description="Shared description.",
                Recommendation="Shared recommendation."),
        finding(CVEList="", Affects="/one", Parameter="second", Description="Shared description.",
                Recommendation="Shared recommendation."),
        finding(CVEList="", Affects="/two", Parameter="third", Description="A different observation.",
                Recommendation="Shared recommendation."),
    ])
    batch = _run_uploaded_report(app)
    assert len(batch["cases"]) == 3
    assert not {"Finding details", "CVE assessment"} & {widget.label for widget in app.selectbox}
    details = next(expander for expander in app.expander if expander.label == "Finding details")
    descriptions = [element.proto.body for element in details.get("html")]
    assert sum("Shared recommendation." in value for value in descriptions) == 1
    assert sum("Shared description." in value for value in descriptions) == 1
    assert any("A different observation." in value for value in descriptions)
    assert {"Report rows 2, 3", "Report rows 4"} <= {caption.value for caption in details.caption}
    locations = details.dataframe[0].value
    assert locations.to_dict("records") == [
        {"Location": "/one", "Detections": 2, "Parameters": "first, second"},
        {"Location": "/two", "Detections": 1, "Parameters": "third"},
    ]
    assert len(next(expander for expander in app.expander if expander.label == "Export review data").get("download_button")) == 3


def test_group_selects_distinct_cve_assessments_instead_of_detections(monkeypatch, tmp_path):
    from skripsi_rag import nvd_client, pipeline

    fetched = []

    def fetch(cve_id):
        fetched.append(cve_id)
        return {
            "cve_id": cve_id, "description": "Test vulnerability description.",
            "base_score": 9.8, "vector_string": "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H",
            "configurations": [], "nvd_snapshot_id": "fixture-snapshot",
            "nvd_cvss_source": "nvd@nist.gov", "cvss_version": "3.1",
        }, "Fixture NVD snapshot"

    def offline_model(*args, **kwargs):
        raise RuntimeError("No network in UI test")

    monkeypatch.setattr(nvd_client, "fetch_cve_from_nvd", fetch)
    monkeypatch.setattr(pipeline, "analyze_with_llm", offline_model)
    app = _open_mapped_report(monkeypatch, tmp_path, [
        finding(CVEList="CVE-2021-44228", Affects="/one"),
        finding(CVEList="CVE-2021-44228", Affects="/two"),
        finding(CVEList="CVE-2024-1234", Affects="/three"),
    ])
    _run_uploaded_report(app)
    details = next(expander for expander in app.expander if expander.label == "Finding details")
    deferred = next(table.value for table in details.dataframe if "CVE" in table.value.columns)
    assert deferred["NVD Base CVSS"].tolist() == ["9.8 · v3.1", "9.8 · v3.1"]
    assert deferred["Applicability"].tolist() == ["Not assessed", "Not assessed"]
    assert deferred["Environmental CVSS"].isna().all()
    assert deferred["Next Action"].tolist() == ["Confirm CVE asset", "Confirm CVE asset"]
    assert fetched == ["CVE-2021-44228", "CVE-2024-1234"]
    fetched.clear()
    app.text_input(key="gemini_api_key").set_value("test-key").run(timeout=60)
    next(widget for widget in app.selectbox if widget.label.startswith("Verified software asset")).select("SRV-002").run(timeout=60)
    _submit_analysis(app)
    assert not app.exception
    assert app.selectbox(key="va_cve_select").options == ["CVE-2021-44228", "CVE-2024-1234"]
    details = next(expander for expander in app.expander if expander.label == "Finding details")
    cve_table = next(table.value for table in details.dataframe if "CVE" in table.value.columns)
    assert cve_table["CVE"].tolist() == ["CVE-2021-44228", "CVE-2024-1234"]
    assert cve_table["NVD Base CVSS"].tolist() == ["9.8 · v3.1", "9.8 · v3.1"]
    app.selectbox(key="va_cve_select").select("CVE-2024-1234").run(timeout=60)
    assert not app.exception
    assert app.session_state["analysis_record"].cve_id == "CVE-2024-1234"
    assert fetched == ["CVE-2021-44228", "CVE-2024-1234"]


def test_fixed_groups_keep_all_detections_and_distinct_checks(monkeypatch, tmp_path):
    app = _open_mapped_report(monkeypatch, tmp_path, [
        finding(CVEList="", CWEList="CWE-200", Affects="/same", Parameter="first"),
        finding(CVEList="", CWEList="CWE-200", Affects="/same", Parameter="second"),
        finding(CVEList="", CWEList="CWE-200", Affects="/different"),
        finding(CVEList="", CWEList="CWE-200", Affects="/same", ModuleName="different-check"),
    ])
    batch = _run_uploaded_report(app)
    ids = [item["finding_id"] for item in batch["report"]["findings"]]
    assert {tuple(group["finding_ids"]) for group in batch["groups"]} == {tuple(ids[:3]), (ids[3],)}
    app.selectbox(key="va_group_select").select(batch["groups"][0]["group_id"]).run(timeout=60)
    assert not app.exception
    assert not any(expander.label == "More actions" for expander in app.expander)
    assert not any(widget.label == "Choose additional information" for widget in app.selectbox)
    details = next(expander for expander in app.expander if expander.label == "Finding details")
    assert not details.proto.expanded
    assert details.dataframe[0].value.to_dict("records") == [
        {"Location": "/same", "Detections": 2, "Parameters": "first, second"},
        {"Location": "/different", "Detections": 1, "Parameters": ""},
    ]
    assert len(batch["cases"]) == len(ids)


@pytest.mark.parametrize(("status", "label"), [
    ("collection_missing", "Document collection missing"),
    ("asset_has_no_documents", "No documents for this asset"),
    ("no_relevant_documents", "No relevant documents"),
])
def test_group_queue_labels_document_evidence_limits(monkeypatch, status, label):
    from chromadb.errors import NotFoundError
    import langchain_chroma

    app, calls, _ = _ready_analysis(monkeypatch)
    _upload_scanner_findings(app, monkeypatch, [finding(CVEList="")])

    def build_store(*args, **kwargs):
        if kwargs.get("collection_name") == "organizational_context" and status == "collection_missing":
            raise NotFoundError("Organizational context fixture is missing")
        store = _FakeVectorStore(*args, **kwargs)
        if store.name == "organizational_context":
            if status == "asset_has_no_documents":
                store.documents = [(_document_fixture("SRV-001"), 0.99)]
            else:
                store.documents = [(_document_fixture("SRV-002"), 0.05)]
        return store

    monkeypatch.setattr(langchain_chroma, "Chroma", build_store)
    batch = _run_uploaded_report(app)
    case, = batch["cases"]
    assert case["scanner_review"]["retrieval"]["status"] == status
    assert batch["groups"][0]["evidence_status"] == status
    assert not case["scanner_review"]["retrieval"]["accepted"]
    assert not calls["nvd"] and not calls["model"]
    assert _review_queue(app)["Evidence Status"].tolist() == [label]


def test_inventory_search_filters_real_records(monkeypatch):
    app = _app_test(monkeypatch, "Asset Inventory").run(timeout=60)
    app.text_input(key="inv_search").set_value("10.0.0.20").run(timeout=60)
    assert not app.exception
    table = next(item.value for item in app.dataframe if "Asset ID" in item.value.columns)
    assert list(table["Asset ID"]) == ["SRV-002"]


def test_asset_csv_batch_previews_and_imports_only_valid_rows(monkeypatch):
    app = _app_test(monkeypatch, "Asset Inventory").run(timeout=60)
    records = _FakeVectorStore.instances["corporate_assets_v2"].records
    app.button(key="import_assets").click().run(timeout=60)
    uploader = app.get("file_uploader")[0]
    assert uploader.accept_multiple_files
    uploader.set_value([
        ("new.csv", b"asset_id,asset_name,environment\nSRV-003,New service,production\nSRV-004,,production\n",
         "text/csv"),
        ("updates.csv", b"asset_id,asset_name,environment,scan_target\n"
         b"SRV-002,Renamed portal,,https://portal.example.test\n", "text/csv"),
        ("invalid.csv", b"unexpected_column\nvalue\n", "text/csv"),
    ]).run(timeout=60)

    assert not app.exception
    assert "SRV-003" not in records and records["SRV-002"]["asset_name"] == "Corporate Web Portal"
    preview = next(item.value for item in app.dataframe if "Action" in item.value.columns)
    assert preview["Source file"].tolist() == ["new.csv", "new.csv", "updates.csv", "invalid.csv"]
    assert preview["Action"].tolist() == ["Add", "Invalid", "Update", "Invalid file"]
    app.button(key="confirm_asset_import").click().run(timeout=60)

    assert not app.exception
    assert records["SRV-003"]["asset_name"] == "New service"
    assert records["SRV-002"]["asset_name"] == "Renamed portal"
    assert records["SRV-002"]["environment"] == "production"
    assert records["SRV-002"]["scan_target"] == "https://portal.example.test"
    assert records["SRV-002"]["software_inventory_json"] == ASSETS[1]["software_inventory_json"]
    assert "SRV-004" not in records
    assert len(records) == 3


def test_mixed_evidence_files_import_linked_rows_after_confirmation(monkeypatch):
    from skripsi_rag import context_csv

    imported = []

    def capture_import(records, asset_ids, **kwargs):
        imported.append([(record["asset_id"], record["source_reference"]) for record in records])
        assert {"SRV-001", "SRV-002"} <= asset_ids

    monkeypatch.setattr(context_csv, "import_evidence_records", capture_import)
    app = _app_test(monkeypatch, "Asset Inventory").run(timeout=60)
    assert not app.exception
    assert not any(button.key == "confirm_evidence_import" for button in app.button)

    app.button(key="upload_evidence").click().run(timeout=60)
    uploader = app.get("file_uploader")[0]
    assert uploader.accept_multiple_files
    uploader.set_value([
        ("portal.csv", b"asset_id,source_reference,last_updated,is_synthetic,content,title\n"
         b"SRV-002,ops/portal,2026-10-01,true,Portal operates customer service.,Portal scope\n"
         b"OTHER,ops/unmapped,2026-10-01,true,This asset is missing.,Unknown scope\n", "text/csv"),
        ("database.jsonl", json.dumps({
            "asset_id": "SRV-001", "source_id": "ops", "document_id": "db-scope",
            "source": "Database operations", "source_reference": "ops/db", "last_updated": "2026-10-01",
            "is_synthetic": True, "content": "Records are retained for settlement.",
        }).encode(), "application/jsonl"),
    ]).run(timeout=60)
    assert not app.exception
    preview = next(item.value for item in app.dataframe if "Source reference" in item.value.columns)
    assert preview["Source file"].tolist() == ["portal.csv", "portal.csv", "database.jsonl"]
    assert preview["Status"].tolist() == ["Ready", "Invalid", "Ready"]
    assert not imported

    app.button(key="confirm_evidence_import").click().run(timeout=60)
    assert not app.exception
    assert imported == [[("SRV-002", "ops/portal"), ("SRV-001", "ops/db")]]


def test_scan_target_is_preselected_only_for_a_unique_exact_inventory_match(monkeypatch):
    import streamlit as st

    target = "https://portal.example.test"
    monkeypatch.setitem(ASSETS[1], "scan_target", target)
    app = _app_test(monkeypatch)
    uploaded = io.BytesIO(csv_bytes([finding(CVEList="", Target=target)]))
    uploaded.name = "exact-target.csv"
    monkeypatch.setattr(st, "file_uploader", lambda *args, **kwargs: uploaded)
    app.run(timeout=60)
    assert not app.exception
    assert app.selectbox(key="analysis_asset_select").value == "SRV-002"

    uploaded = io.BytesIO(csv_bytes([finding(CVEList="", Target=target + "/elsewhere")]))
    uploaded.name = "different-target.csv"
    monkeypatch.setattr(st, "file_uploader", lambda *args, **kwargs: uploaded)
    app.run(timeout=60)
    assert not app.exception
    assert app.selectbox(key="analysis_asset_select").value == ""


def test_history_table_separates_priority_applicability_and_supports_delete(monkeypatch):
    app, _, history = _ready_analysis(monkeypatch)
    _submit_analysis(app)
    app.button(key="save_analysis").click().run(timeout=60)
    app.radio(key="nav_page").set_value("Analysis History").run(timeout=60)
    assert not app.exception
    table = app.dataframe[0].value
    assert {"Priority", "Investigation Priority", "Applicability", "Base CVSS", "Env CVSS"}.issubset(table.columns)
    assert table.iloc[0]["Priority"] == "—"
    assert table.iloc[0]["Applicability"] == "Unknown"
    assert app.get("download_button")
    next(button for button in app.button if button.label == "Delete").click().run(timeout=60)
    assert not app.exception
    assert not history


def test_history_read_failure_is_visible_instead_of_an_empty_state(monkeypatch):
    from skripsi_rag import assessment_history

    app = _app_test(monkeypatch, "Analysis History")

    def fail_read(**kwargs):
        raise assessment_history.HistoryReadError("Synthetic invalid history")

    monkeypatch.setattr(assessment_history, "load_history", fail_read)
    app.run(timeout=60)
    assert not app.exception
    assert any("History could not be loaded" in error.value for error in app.error)
    assert not any("No assessments recorded" in info.value for info in app.info)


def test_history_delete_failure_keeps_the_record_and_shows_feedback(monkeypatch):
    from skripsi_rag import assessment_history

    app, _, history = _ready_analysis(monkeypatch)
    _submit_analysis(app)
    app.button(key="save_analysis").click().run(timeout=60)
    app.radio(key="nav_page").set_value("Analysis History").run(timeout=60)

    def fail_delete(record):
        raise OSError("Synthetic file write failure")

    monkeypatch.setattr(assessment_history, "delete_record", fail_delete)
    app.run(timeout=60)
    next(button for button in app.button if button.label == "Delete").click().run(timeout=60)
    assert not app.exception
    assert len(history) == 1
    assert any("History delete failed" in error.value for error in app.error)
