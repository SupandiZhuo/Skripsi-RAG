from copy import deepcopy
from unittest.mock import Mock

import pytest

from skripsi_rag.va_batch import run_va_batch, batch_rows, group_rows, occurrence_rows
from skripsi_rag.va_grouping import group_findings
from skripsi_rag.va_import import parse_acunetix_csv
from test_va_import import csv_bytes, finding

ASSETS = {"A": {"asset_id": "A"}, "B": {"asset_id": "B"}}
NVD = {"cve_id": "CVE-2024-1234", "vector_string": "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H"}


def test_dedup_retains_occurrences_and_keeps_targets_components_assets_separate():
    rows = [finding(), finding(Affects="/two"), finding(Target="https://other.test"),
            finding(ModuleName="other-component"), finding(CVEList='""'), finding(Target="unknown")]
    report = parse_acunetix_csv(csv_bytes(rows))
    fetcher = Mock(return_value=(NVD, "cached"))
    assessor = Mock(return_value={"status": "needs_verification", "applicability": {"status": "Unknown"},
                                 "base_score": 9.8, "investigation_priority": "P2"})
    batch = run_va_batch(report, {rows[0]["Target"]: "A", "https://other.test": "B"}, ASSETS,
                         cloud_consent=True, fetcher=fetcher, assessor=assessor)
    assert len(batch["cases"]) == 6
    assert fetcher.call_count == 1
    assert assessor.call_count == 3
    assert [c["status"] for c in batch["cases"]][-2:] == ["no_cve", "unmapped_asset"]
    assert "Name" not in str(assessor.call_args)
    assert all(row["Priority"] is None for row in batch_rows(batch))


def test_consent_blocks_contextual_assessment_but_keeps_nvd_baseline_and_scanner_review():
    fetcher, assessor = Mock(return_value=(NVD, "cached")), Mock()
    report = parse_acunetix_csv(csv_bytes([finding(), finding(CVEList='""')]))
    batch = run_va_batch(report, {finding()["Target"]: "A"}, ASSETS,
                         fetcher=fetcher, assessor=assessor)
    assert [case["status"] for case in batch["cases"]] == ["blocked", "no_cve"]
    assert batch["cases"][0]["failures"][0] == {"stage": "privacy", "error_type": "cloud_consent_required"}
    assert all(case["assessment_source"] == "scanner" and case["scanner_review"] for case in batch["cases"])
    assert batch_rows(batch)[0]["NVD Base CVSS"] == 9.8
    fetcher.assert_called_once_with(NVD["cve_id"])
    assessor.assert_not_called()


def test_no_cve_and_false_positive_can_be_processed_without_cloud_calls():
    fetcher = Mock()
    report = parse_acunetix_csv(csv_bytes([finding(CVEList='""'), finding(IsFalsePositive="true")]))
    batch = run_va_batch(report, {finding()["Target"]: "A"}, ASSETS, fetcher=fetcher)
    assert [c["status"] for c in batch["cases"]] == ["no_cve", "false_positive"]
    fetcher.assert_not_called()


def test_partial_failures_missing_nvd_and_conflicts_remain_visible():
    rows = [finding(), finding(CVEList="CVE-2024-9999"), finding(CVEList="CVE-2024-8888"),
            finding(CVEList="CVE-2024-7777"), finding(CVEList="CVE-2024-6666")]
    report = parse_acunetix_csv(csv_bytes(rows))
    def fetch(cve):
        if cve.endswith("9999"):
            return None, "missing"
        nvd = deepcopy(NVD)
        nvd["cve_id"] = cve
        if cve.endswith("8888"):
            nvd["vector_string"] = ""
        return nvd, "ok"
    def assess(nvd, asset, **kwargs):
        if nvd["cve_id"].endswith("7777"):
            raise RuntimeError("sensitive API error")
        return {"status": "not_applicable", "applicability": {"status": "Not Applicable"}}
    batch = run_va_batch(report, {finding()["Target"]: "A"}, ASSETS, cloud_consent=True,
                         fetcher=fetch, assessor=assess)
    assert [c["status"] for c in batch["cases"]] == ["scanner_inventory_conflict", "nvd_unavailable",
        "unsupported_or_missing_nvd_cvss", "failed", "scanner_inventory_conflict"]
    assert "sensitive API error" not in str(batch)


def test_one_finding_with_multiple_cves_keeps_each_assessment():
    report = parse_acunetix_csv(csv_bytes([finding(CVEList="CVE-2024-1234,CVE-2024-5678")]))
    batch = run_va_batch(report, {finding()["Target"]: "A"}, ASSETS, cloud_consent=True,
        fetcher=lambda cve: ({**NVD, "cve_id": cve}, "ok"),
        assessor=lambda *args, **kwargs: {"status": "failed", "applicability": None})
    assert len(batch["cases"]) == 2
    assert len({c["finding_id"] for c in batch["cases"]}) == 1


def test_shared_assessment_history_preserves_all_endpoint_occurrences():
    from skripsi_rag.va_batch import case_history_record
    report = parse_acunetix_csv(csv_bytes([finding(), finding(Affects="/two")]))
    assessment = {"status": "needs_verification", "run_id": "shared", "created_at": "2026-11-16T00:00:00+00:00",
        "base_score": 9.8, "base_vector": NVD["vector_string"], "inputs": {"description": "NVD fixture"},
        "applicability": {"status": "Unknown"}}
    batch = run_va_batch(report, {finding()["Target"]: "A"}, ASSETS, cloud_consent=True,
        fetcher=lambda cve: (NVD, "ok"), assessor=lambda *args, **kwargs: assessment)
    record = case_history_record(batch, batch["cases"][0], ASSETS["A"])
    assert len(record.evidence["scanner_occurrences"]) == 2
    assert record.provenance["report_sha256"] == report["report_id"]


@pytest.mark.parametrize("response", [None, {"secret": "audit-secret"}, ([], "ok"),
                                     ({**NVD, "cve_id": "CVE-2024-9999"}, "ok")])
def test_invalid_nvd_response_does_not_stop_later_findings(response):
    report = parse_acunetix_csv(csv_bytes([finding(), finding(CVEList="CVE-2024-5678")]))
    assessor = Mock(return_value={"status": "needs_verification"})
    batch = run_va_batch(report, {finding()["Target"]: "A"}, ASSETS, cloud_consent=True,
        fetcher=lambda cve: response if cve == NVD["cve_id"] else ({**NVD, "cve_id": cve}, "ok"),
        assessor=assessor)
    assert [case["status"] for case in batch["cases"]] == ["nvd_unavailable", "needs_verification"]
    assert batch["cases"][0]["failures"][0]["stage"] == "nvd"
    assert "nvd:" in batch_rows(batch)[0]["Issues"]
    assert "audit-secret" not in str(batch)
    assert assessor.call_count == 1


@pytest.mark.parametrize("response", [None, {}, {"status": []}, {"status": "pending"},
                                     {"status": "complete", "applicability": "Unknown"}])
def test_invalid_assessment_result_does_not_stop_later_findings(response):
    report = parse_acunetix_csv(csv_bytes([finding(), finding(CVEList="CVE-2024-5678")]))
    batch = run_va_batch(report, {finding()["Target"]: "A"}, ASSETS, cloud_consent=True,
        fetcher=lambda cve: ({**NVD, "cve_id": cve}, "ok"),
        assessor=lambda nvd, asset, **kwargs: response if nvd["cve_id"] == NVD["cve_id"] else {"status": "needs_verification"})
    assert [case["status"] for case in batch["cases"]] == ["failed", "needs_verification"]
    failure = batch["cases"][0]["failures"][0]
    assert failure == {"stage": "assessment", "error_type": "assessment_failure", "exception_class": "ValueError"}


def test_fetch_failure_is_cached_and_does_not_expose_exception_text():
    report = parse_acunetix_csv(csv_bytes([finding(), finding(Affects="/two")]))
    fetcher = Mock(side_effect=RuntimeError("api_key=do-not-export"))
    assessor = Mock()
    batch = run_va_batch(report, {finding()["Target"]: "A"}, ASSETS, cloud_consent=True,
                         fetcher=fetcher, assessor=assessor)
    assert fetcher.call_count == 1
    assessor.assert_not_called()
    assert all(case["status"] == "nvd_unavailable" for case in batch["cases"])
    assert all(case["failures"][0]["exception_class"] == "RuntimeError" for case in batch["cases"])
    assert "do-not-export" not in str(batch)


def test_unsupported_vector_uses_scanner_review_and_preserves_cve():
    report = parse_acunetix_csv(csv_bytes([finding()]))
    assessor = Mock()
    scanner_reviewer = Mock(return_value={
        "status": "review_ready", "review_priority": "normal",
        "review_reason": "The mapped asset profile supports normal review urgency.",
    })
    batch = run_va_batch(report, {finding()["Target"]: "A"}, ASSETS, cloud_consent=True,
                         fetcher=lambda cve: ({**NVD, "vector_string": "",
                                              "reference_cvss": {"version": "3.0", "base_score": 6.1}}, "ok"),
                         assessor=assessor, scanner_reviewer=scanner_reviewer)
    case, = batch["cases"]
    assert case["status"] == "unsupported_or_missing_nvd_cvss"
    assert case["cve_id"] == NVD["cve_id"]
    assert case["next_action"] == "Review"
    assert case["assessment_source"] == "scanner"
    assert case["assessment"] is None
    assessor.assert_not_called()
    scanner_reviewer.assert_called_once()
    row, = batch_rows(batch)
    assert row["Assessment Source"] == "Acunetix"
    assert row["Technical Severity"] is None
    assert row["NVD Status"] == "Reference only"
    assert row["NVD Base CVSS"] is None
    assert row["NVD Reference CVSS"] == 6.1
    assert row["Environmental CVSS"] is None
    assert row["Priority"] is None
    assert row["Review Priority"] == "normal"


def test_scanner_review_reuses_identical_inputs_and_retains_occurrences():
    report = parse_acunetix_csv(csv_bytes([finding(CVEList='""'), finding(CVEList='""', Affects="/two")]))
    scanner_reviewer = Mock(return_value={"status": "needs_evidence"})
    batch = run_va_batch(report, {finding()["Target"]: "A"}, ASSETS, scanner_reviewer=scanner_reviewer)
    assert len(batch["cases"]) == 2
    assert len({case["finding_id"] for case in batch["cases"]}) == 2
    assert all(case["next_action"] == "Collect evidence" for case in batch["cases"])
    scanner_reviewer.assert_called_once()


def test_missing_gemini_key_keeps_scanner_review_and_public_baseline():
    report = parse_acunetix_csv(csv_bytes([finding()]))
    fetcher = Mock(return_value=(NVD, "cached"))
    batch = run_va_batch(report, {finding()["Target"]: "A"}, ASSETS, cloud_consent=True, fetcher=fetcher)
    case, = batch["cases"]
    assert case["status"] == "blocked"
    assert case["failures"][0] == {"stage": "model", "error_type": "api_key_required"}
    assert case["scanner_review"]
    fetcher.assert_called_once_with(NVD["cve_id"])
    row, = batch_rows(batch)
    assert row["NVD Status"] == "Available"
    assert row["NVD Base CVSS"] == 9.8
    assert row["Environmental CVSS"] is None


def test_rejected_cve_remains_reported_but_has_no_score_or_contextual_assessment():
    report = parse_acunetix_csv(csv_bytes([finding()]))
    assessor, reviewer = Mock(), Mock()
    batch = run_va_batch(report, {finding()["Target"]: "A"}, ASSETS, grouped=True, cloud_consent=True,
                         fetcher=lambda _: ({**NVD, "vuln_status": "Rejected"}, "ok"),
                         assessor=assessor, scanner_reviewer=reviewer)
    row, = batch_rows(batch)
    assert row["CVE"] == NVD["cve_id"]
    assert row["NVD Status"] == "Rejected"
    assert row["NVD Base CVSS"] is None and row["Priority"] is None
    assert batch["groups"][0]["patch_priority"]["kind"] == "Excluded"
    assessor.assert_not_called()
    reviewer.assert_not_called()


def test_grouped_queue_assesses_repeats_once_and_retains_all_occurrences():
    report = parse_acunetix_csv(csv_bytes([finding(CVEList=""), finding(CVEList="", Affects="/two")]))
    reviewer = Mock(return_value={"status": "needs_evidence"})
    batch = run_va_batch(report, {finding()["Target"]: "A"}, ASSETS, grouped=True, scanner_reviewer=reviewer)

    row, = group_rows(batch)
    assert row["Grouping Status"] == "grouped"
    assert row["Next Action"] == "Collect evidence"
    assert row["Detections"] == 2
    assert [row["Location"] for row in occurrence_rows(batch)] == ["/one", "/two"]
    reviewer.assert_called_once()


def test_group_shares_retrieval_across_distinct_cves_and_scanner_fallback(monkeypatch):
    from skripsi_rag import rag_retrieval

    report = parse_acunetix_csv(csv_bytes([
        finding(CVEList="CVE-2024-1234,CVE-2024-5678"),
        finding(CVEList="", Affects="/two"),
    ]))
    mapping = {finding()["Target"]: "A"}
    group, = group_findings(report, mapping)
    retriever = Mock(wraps=rag_retrieval.retrieve_group_context)
    monkeypatch.setattr(rag_retrieval, "retrieve_group_context", retriever)
    assessor = Mock(return_value={"status": "needs_verification", "applicability": {"status": "Unknown"}})
    reviewer = Mock(return_value={"status": "review_ready", "review_priority": "normal", "review_reason": "Asset profile"})
    batch = run_va_batch(report, mapping, ASSETS, grouped=True,
                         context_status="collection_missing", api_key="test", cloud_consent=True, assessor=assessor,
                         scanner_reviewer=reviewer, fetcher=lambda cve: ({**NVD, "cve_id": cve}, "ok"))

    retriever.assert_called_once()
    retrieval = reviewer.call_args.kwargs["document_retrieval"]
    assert all(call.kwargs["document_retrieval"] is retrieval for call in assessor.call_args_list)
    assert [call.args[0]["cve_id"] for call in assessor.call_args_list] == ["CVE-2024-1234", "CVE-2024-5678"]
    assert [case["assessment_source"] for case in batch["cases"]] == ["nvd", "nvd", "scanner"]
    row, = group_rows(batch)
    assert row["Evidence Status"] == "collection_missing"
    assert row["Next Action"] == "Review assessments"
    assert len(occurrence_rows(batch)) == 2
    assert all(item["Group ID"] == group["group_id"] for item in occurrence_rows(batch))


def test_distinct_scanner_checks_retrieve_separately_and_retain_both_detections(monkeypatch):
    from skripsi_rag import rag_retrieval

    report = parse_acunetix_csv(csv_bytes([finding(CVEList=""), finding(CVEList="", ModuleName="other-check")]))
    mapping = {finding()["Target"]: "A"}
    retrieval = Mock(wraps=rag_retrieval.retrieve_group_context)
    monkeypatch.setattr(rag_retrieval, "retrieve_group_context", retrieval)
    result = run_va_batch(report, mapping, ASSETS, grouped=True)
    assert retrieval.call_count == 2
    assert [row["Detections"] for row in group_rows(result)] == [1, 1]
    assert len({row["Group ID"] for row in occurrence_rows(result)}) == 2
