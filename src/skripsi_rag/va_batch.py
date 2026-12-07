"""Operational VA batch triage, independent of Streamlit and experiment splits."""
from datetime import datetime, timezone
from collections.abc import Mapping
import uuid

_ASSESSMENT_STATUSES = {"complete", "failed", "blocked", "not_applicable", "needs_verification"}
_REVIEW_STATUSES = {"review_ready", "needs_evidence", "needs_model", "failed"}
_FAILURE_FIELDS = ("stage", "error_type", "exception_class")


def _record_failures(case, result):
    failures = result.get("failures")
    if isinstance(failures, list):
        case["failures"].extend(
            {key: failure[key] for key in _FAILURE_FIELDS if key in failure}
            for failure in failures if isinstance(failure, Mapping)
        )


def _fetch_baseline(cve, fetcher):
    from skripsi_rag.cvss_engine import calculate_cvss, validate_base_vector

    try:
        response = fetcher(cve)
        if not isinstance(response, (tuple, list)) or len(response) != 2:
            raise ValueError("NVD adapter must return a data/message pair.")
        nvd = response[0]
        if nvd is not None and (not isinstance(nvd, Mapping) or nvd.get("cve_id") != cve):
            raise ValueError("NVD response must match the requested CVE.")
    except Exception as exc:
        return None, {"status": "nvd_unavailable", "failure": {
            "stage": "nvd", "error_type": "lookup_failure", "exception_class": type(exc).__name__,
        }}
    if nvd is None:
        return None, {"status": "nvd_unavailable", "failure": {"stage": "nvd", "error_type": "not_available"}}
    baseline = {key: nvd.get(key) for key in (
        "vuln_status", "available_cvss_versions", "nvd_cvss_source", "nvd_snapshot_id",
    )}
    if str(nvd.get("vuln_status")).strip().lower() in {"reject", "rejected"}:
        return None, {**baseline, "status": "nvd_rejected"}
    try:
        vector = validate_base_vector(nvd.get("vector_string"))
        scores = calculate_cvss(vector)
    except (ValueError, TypeError):
        return None, {**baseline, "reference_cvss": nvd.get("reference_cvss"),
                      "status": "unsupported_or_missing_nvd_cvss", "failure": {
            "stage": "baseline", "error_type": "unsupported_or_missing_nvd_cvss",
        }}
    return nvd, {**baseline, "status": "available", "base_vector": vector,
                 "base_score": scores["base_score"], "technical_severity": scores["technical_severity"]}


def _set_nvd_action(case, assessment):
    applicability = (assessment.get("applicability") or {}).get("status")
    if applicability == "Not Applicable" or assessment["status"] == "not_applicable":
        case["status"] = "scanner_inventory_conflict"
        case["next_action"] = "Investigate"
        case["action_reason"] = "The scanner report conflicts with inventory applicability. Review both sources."
        case["issues"].append(case["action_reason"])
    elif applicability == "Unknown" or assessment["status"] == "needs_verification":
        case["next_action"] = "Investigate"
        case["action_reason"] = "Verify the installed software and affected version before prioritizing remediation."
    elif (assessment["status"] == "complete" and applicability == "Confirmed"
          and assessment.get("deterministic_priority")):
        case["next_action"] = "Remediate"
        case["action_reason"] = (assessment.get("priority_result") or {}).get("explanation") or (
            "Inventory confirms applicability and the organizational rubric provides a remediation priority."
        )
    else:
        case["action_reason"] = "Resolve the assessment warnings or missing evidence before assigning remediation."


def _init_group_queue(batch):
    from skripsi_rag.va_grouping import group_findings

    report = batch["report"]
    findings = {finding["finding_id"]: finding for finding in report["findings"]}
    groups = group_findings(report, batch["target_assets"], finding_assets=batch.get("finding_assets"))
    by_finding = {}
    for group in groups:
        members = [findings[finding_id] for finding_id in group["finding_ids"]]
        group.update(
            cve_ids=sorted({cve for finding in members for cve in finding["cve_ids"]}),
            cwe_ids=sorted({cwe for finding in members for cwe in finding.get("cwe_ids", [])}),
            detection_count=len(members),
            location_count=len({finding["affects"] for finding in members if finding["affects"]}),
            evidence_status="not_checked",
            retrieval=None,
            is_synthetic=False,
        )
        for finding in members:
            by_finding[finding["finding_id"]] = group
    batch["groups"] = groups
    return by_finding


def _finish_group_queue(batch):
    cases_by_group = {group["group_id"]: [] for group in batch["groups"]}
    for case in batch["cases"]:
        cases_by_group[case["group_id"]].append(case)
    for group in batch["groups"]:
        cases = cases_by_group[group["group_id"]]
        plans = [case["triage"] for case in cases if case.get("triage")]
        if plans:
            group["triage"] = dict(plans[0])
            if any(plan["urgency"] == "Prompt verification" for plan in plans):
                group["triage"]["urgency"] = "Prompt verification"
        actionable = [case for case in cases if case["status"] != "nvd_rejected"] or cases
        actions = sorted({case["next_action"] for case in actionable})
        reasons = {case["action_reason"] for case in actionable}
        if len(actions) == 1:
            group["next_action"] = actions[0]
            group["action_reason"] = actionable[0]["action_reason"] if len(reasons) == 1 else (
                "Open the item to review the reasons for each assessment."
            )
        else:
            group["next_action"] = "Review assessments"
            group["action_reason"] = "This item has several outcomes: " + ", ".join(actions) + "."


def run_va_batch(report, target_assets, assets, *, api_key="", model=None,
                 context_store=None, cloud_consent=False, provider="gemini",
                 relevance_threshold=0.15, top_k=3, fetcher=None, assessor=None,
                 scanner_reviewer=None, on_progress=None, grouped=False,
                 on_work_progress=None, scanner_mode="full",
                 context_status=None,
                 finding_assets=None, operational_triage=False, service_scopes=None, technical_asset_targets=(),
                 base_url=""):
    """Triage mapped scanner findings and retain every imported occurrence."""
    from skripsi_rag.scanner_triage import verification_plan
    from skripsi_rag.llm_assessment import (
        CUSTOM_PROVIDER, DEFAULT_MODEL, DEFAULT_PROVIDER, SUPPORTED_PROVIDERS, custom_chat_endpoint,
        build_scanner_context, run_scanner_review,
    )
    from skripsi_rag.nvd_client import fetch_cve_from_nvd
    from skripsi_rag.pipeline import run_assessment
    from skripsi_rag.rag_retrieval import build_document_query, build_scanner_document_query, retrieve_group_context

    provider = provider.strip().lower()
    if scanner_mode not in {"full", "evidence_first", "rag_only", "profile_only"}:
        raise ValueError("Invalid scanner review mode")
    if provider not in SUPPORTED_PROVIDERS:
        raise ValueError("Provider must be Gemini or Custom.")
    model = model or (DEFAULT_MODEL if provider == DEFAULT_PROVIDER else "")
    custom = {}
    if provider == CUSTOM_PROVIDER:
        if cloud_consent and api_key:
            if not model.strip():
                raise ValueError("Enter the custom provider model name in Settings.")
            base_url = custom_chat_endpoint(base_url)
        custom["base_url"] = base_url
    assessment_block = None
    if cloud_consent is not True:
        assessment_block = {"stage": "privacy", "error_type": "cloud_consent_required"}
    elif not api_key and assessor is None:
        assessment_block = {"stage": "model", "error_type": "api_key_required"}

    fetcher = fetcher or fetch_cve_from_nvd
    assessor = assessor or run_assessment
    scanner_reviewer = scanner_reviewer or run_scanner_review
    finding_assets = dict(finding_assets or {})
    if set(finding_assets) - {f["finding_id"] for f in report["findings"]}:
        raise ValueError("Component mapping refers to an unknown finding.")
    if any(aid and aid not in assets for aid in finding_assets.values()):
        raise ValueError("Component mapping refers to an unknown asset.")
    from skripsi_rag.service_scope import validate_service_scopes
    from skripsi_rag.service_retrieval import retrieve_service_context
    scopes = validate_service_scopes(service_scopes or {}, assets, target_assets)
    if scopes and (not grouped or finding_assets):
        raise ValueError("Service review requires grouped analysis without per-finding assignments.")
    batch = {"service_scopes": scopes, "technical_asset_targets": sorted(technical_asset_targets), "finding_assets": finding_assets, "operational_triage": operational_triage, "batch_id": str(uuid.uuid4()), "created_at": datetime.now(timezone.utc).isoformat(),
             "report": report, "target_assets": dict(target_assets), "cases": [],
             "requested_provider": provider, "requested_model": model, "scanner_mode": scanner_mode}
    group_by_finding = _init_group_queue(batch) if grouped else {}
    # Work units count distinct group/CVE pairs, rather than duplicate detection rows.
    # A mixed CVE group can require multiple assessments; duplicate fallback work may be cached.
    def work_key(finding, cve):
        group = group_by_finding.get(finding["finding_id"])
        return (group["group_id"] if group else finding["finding_id"], cve)
    work_total = len({work_key(finding, cve) for finding in report["findings"]
                      for cve in finding["cve_ids"] or [None]})
    work_done = set()
    if on_work_progress:
        on_work_progress(0, work_total, "Preparing review")
    group_contexts = {}
    nvd_cache = {}
    nvd_baselines = batch["nvd_baselines"] = {}
    assessment_cache = {}
    scanner_cache = {}
    for index, finding in enumerate(report["findings"]):
        target = finding["target"]
        asset_id = finding_assets.get(finding["finding_id"], target_assets.get(target, ""))
        asset = assets.get(asset_id)
        group = group_by_finding.get(finding["finding_id"])
        if group and asset and asset.get("asset_id") == asset_id:
            group["is_synthetic"] = str(asset.get("is_synthetic", "")).lower() == "true"
        for cve in finding["cve_ids"] or [None]:
            unit = work_key(finding, cve)
            if on_work_progress and unit not in work_done:
                on_work_progress(len(work_done), work_total, "Reviewing " + (finding.get("name") or "scanner observation")[:100] + (f" ({cve})" if cve else ""))
            try:
                case = {"finding_id": finding["finding_id"], "cve_id": cve, "asset_id": asset_id,
                        "status": None, "assessment": None, "scanner_review": None, "assessment_source": None,
                        "next_action": "Collect evidence", "action_reason": "",
                        "issues": list(finding["issues"]), "failures": []}
                if group:
                    case["group_id"] = group["group_id"]
                batch["cases"].append(case)
                if finding["import_status"] != "ready":
                    case["status"] = finding["import_status"]
                    if case["status"] == "false_positive":
                        case.update(next_action="Review", action_reason="The scanner marked this finding as a false positive.")
                    else:
                        case["action_reason"] = "Correct the import diagnostics in the source CSV."
                    continue
                nvd = None
                baseline = {}
                service = scopes.get(target)
                needs_component = bool(service and group and group["cve_ids"] and target not in technical_asset_targets)
                if needs_component:
                    # A service's grouping anchor does not identify the affected component.
                    case["asset_id"] = ""
                    group["asset_id"] = ""
                if cve:
                    if cve not in nvd_cache:
                        nvd_cache[cve], nvd_baselines[cve] = _fetch_baseline(cve, fetcher)
                    nvd, baseline = nvd_cache[cve], nvd_baselines[cve]
                    if baseline["status"] == "nvd_rejected":
                        case.update(status="nvd_rejected", next_action="Disregard rejected CVE",
                                    assessment_source="nvd", action_reason="The CVE record was rejected.")
                        continue
                if cve and assessment_block:
                    case["failures"].append(assessment_block)
                if baseline.get("failure"):
                    case["failures"].append(baseline["failure"])
                if not asset or asset.get("asset_id") != asset_id:
                    case.update(status="unmapped_asset", next_action="Map asset",
                                action_reason="Confirm the scan target’s inventory asset.")
                    continue

                if needs_component:
                    case.update(status="unmapped_asset", next_action="Confirm CVE asset",
                                action_reason="Select the verified software component for CVE assessment. Service membership does not confirm applicability.")
                    continue
                service_scanner = bool(service and group and not group["cve_ids"])
                if service_scanner:
                    group["service_scope"] = service
                    case["service_scope"] = service
                if cve and assessment_block:
                    nvd = None
                    case["status"] = "blocked"
                elif cve and nvd is None:
                    case["status"] = baseline["status"]
                elif not cve:
                    case["status"] = "no_cve"
                retrieval_args = {}
                withhold_documents = scanner_mode == "profile_only" and nvd is None
                if group and withhold_documents and not group["cve_ids"]:
                    group["evidence_status"] = "withheld"
                if service_scanner:
                    retrieval_args.update(service_scope=service, service_assets={aid: assets[aid] for aid in service["asset_ids"]})
                if group and not withhold_documents:
                    group_id = group["group_id"]
                    if group_id not in group_contexts:
                        query_data = nvd
                        if group["detection_count"] > 1 or nvd is None:
                            scanner_context = build_scanner_context(finding)
                            if nvd is None and not group["cve_ids"]:
                                query = build_scanner_document_query({**scanner_context, "cwe_ids": group["cwe_ids"]}, asset)
                            else:
                                query_data = {"cve_id": " ".join(group["cve_ids"][:3]),
                                              "description": " ".join([scanner_context["title"], *group["cwe_ids"][:5]])}
                                query = build_document_query(query_data, asset)
                        else:
                            query = build_document_query(query_data, asset)
                        if service_scanner:
                            query = build_scanner_document_query(build_scanner_context(finding), {"business_function": ""})
                            retrieval = retrieve_service_context(context_store, query, asset_id, service["asset_ids"], assets,
                                top_k=max(top_k, 5), relevance_threshold=relevance_threshold, context_status=context_status)
                        else:
                            retrieval = retrieve_group_context(context_store, query, asset_id, top_k=top_k,
                                relevance_threshold=relevance_threshold, context_status=context_status)
                        group_contexts[group_id] = retrieval
                        group["retrieval"] = retrieval.to_dict()
                        group["evidence_status"] = retrieval.status
                    retrieval_args["document_retrieval"] = group_contexts[group_id]

                if nvd is None:
                    case["assessment_source"] = "scanner"
                    # The sanitized scanner context defines each reusable review; occurrences stay in the report.
                    if group:
                        key = group["group_id"]
                    else:
                        scanner_context = build_scanner_context(finding)
                        key = (asset_id, scanner_context["title"], tuple(scanner_context["cwe_ids"]))
                    if key not in scanner_cache:
                        try:
                            review = scanner_reviewer(finding, asset, context_store=None if withhold_documents else context_store,
                                model=model, provider=provider, api_key=api_key,
                                cloud_consent=cloud_consent, scanner_mode=scanner_mode,
                                top_k=max(top_k, 5) if service_scanner else top_k, relevance_threshold=relevance_threshold,
                                **retrieval_args, **custom)
                            if (not isinstance(review, Mapping) or not isinstance(review.get("status"), str)
                                    or review["status"] not in _REVIEW_STATUSES):
                                raise ValueError("Scanner review returned an invalid result.")
                            scanner_cache[key] = review
                        except Exception as exc:
                            scanner_cache[key] = {"status": "failed", "failures": [
                                {"stage": "scanner_review", "error_type": "review_failure",
                                 "exception_class": type(exc).__name__}]}
                    review = scanner_cache[key]
                    case["scanner_review"] = review
                    _record_failures(case, review)
                    if review["status"] == "review_ready" and review.get("review_priority") in ("high", "normal"):
                        case["next_action"] = "Review"
                    case["action_reason"] = review.get("review_reason") or (
                        "Collect supporting asset evidence and verify the scanner finding."
                    )
                    if operational_triage:
                        plan = verification_plan(finding, review)
                        case["triage"] = plan
                        case["next_action"] = plan["action"]
                        case["action_reason"] = plan["reason"]
                    continue

                case["assessment_source"] = "nvd"
                # Reusing a CVE assessment across targets or scanner modules can mix asset context.
                key = (target, asset_id, finding["module"] or finding["name"], cve)
                if key not in assessment_cache:
                    try:
                        assessment = assessor(nvd, asset, api_key=api_key,
                            experiment_id="E3", context_store=context_store, model=model,
                            provider=provider, relevance_threshold=relevance_threshold, top_k=top_k,
                            cloud_consent=cloud_consent, **retrieval_args, **custom)
                        if (not isinstance(assessment, Mapping)
                                or not isinstance(assessment.get("status"), str)
                                or assessment["status"] not in _ASSESSMENT_STATUSES
                                or (assessment.get("applicability") is not None
                                    and not isinstance(assessment["applicability"], Mapping))):
                            raise ValueError("Assessment adapter returned an invalid terminal result.")
                        assessment_cache[key] = assessment
                    except Exception as exc:
                        assessment_cache[key] = {"status": "failed", "failures": [
                            {"stage": "assessment", "error_type": "assessment_failure",
                             "exception_class": type(exc).__name__}]}
                assessment = assessment_cache[key]
                case["assessment"] = assessment
                case["status"] = assessment["status"]
                _record_failures(case, assessment)
                _set_nvd_action(case, assessment)
            finally:
                if unit not in work_done:
                    work_done.add(unit)
                    if on_work_progress:
                        on_work_progress(len(work_done), work_total, "Review item assessed")
        if on_progress:
            on_progress(index + 1, len(report["findings"]))
    if grouped:
        _finish_group_queue(batch)
        from skripsi_rag.patch_priority import annotate_patch_priorities
        annotate_patch_priorities(batch)
    batch["work_units"] = work_total
    batch["scanner_review_count"] = len(scanner_cache)
    batch["scanner_model_attempts"] = sum(bool(r.get("llm_provider")) for r in scanner_cache.values())
    batch["scanner_model_accepted"] = sum(r.get("model_review_status") == "accepted" for r in scanner_cache.values())
    if on_work_progress:
        on_work_progress(work_total, work_total, "Finalizing review queue")
    return batch


def batch_rows(batch):
    findings = {finding["finding_id"]: finding for finding in batch["report"]["findings"]}
    rows = []
    for case in batch["cases"]:
        finding = findings[case["finding_id"]]
        assessment = case["assessment"] or {}
        baseline = batch.get("nvd_baselines", {}).get(case["cve_id"], {})
        review = case.get("scanner_review") or {}
        source = {"nvd": "NVD", "scanner": "Acunetix"}.get(case.get("assessment_source"), "")
        base_score = baseline.get("base_score", assessment.get("base_score"))
        reference = baseline.get("reference_cvss") or {}
        lookup_status = {
            "available": "Available", "nvd_rejected": "Rejected",
            "unsupported_or_missing_nvd_cvss": "No supported CVSS v3.1", "nvd_unavailable": "Unavailable",
        }.get(baseline.get("status"), "Available" if base_score is not None else "Not looked up")
        if reference:
            lookup_status = "Reference only"
        rows.append({"Group ID": case.get("group_id", ""), "Row": finding["row_number"], "Finding": finding["name"],
                     "Target": finding["target"], "Parameter": finding["parameter"],
                     "Location": finding["affects"], "Asset": "" if case.get("service_scope") else case["asset_id"],
                     "Service context": (case.get("service_scope") or {}).get("name", ""), "CVE": case["cve_id"] or "",
                     "CWE": ", ".join(finding.get("cwe_ids", [])),
                     "Next Action": case.get("next_action"), "Action Reason": case.get("action_reason"),
                     "Assessment Source": source, "Review Priority": review.get("review_priority"),
                     "Scanner Review Status": review.get("status"),
                     "Scanner Severity": finding["scanner_severity"], "Scanner CVSS": finding["scanner_cvss_score"],
                     "Scanner CVSS v4": finding.get("scanner_cvss4_score"),
                     "NVD Status": lookup_status if case["cve_id"] else "",
                     "NVD Base CVSS": base_score, "Technical Severity": baseline.get("technical_severity", assessment.get("technical_severity")),
                     "NVD Reference CVSS": reference.get("base_score"), "NVD Reference CVSS Version": reference.get("version"),
                     "Environmental CVSS": assessment.get("computed_environmental_score"),
                     "Environmental Severity": assessment.get("environmental_severity"),
                     "Contextual Score Status": assessment.get("contextual_score_status"),
                     "Priority": assessment.get("deterministic_priority"),
                     "Investigation Priority": assessment.get("investigation_priority"),
                     "Applicability": (assessment.get("applicability") or {}).get("status"),
                     "Status": case["status"],
                     "Issues": " ".join(case["issues"] + [
                         f"{failure.get('stage', 'assessment')}: {failure.get('error_type', 'failed')}"
                         + (f" ({failure['exception_class']})" if failure.get("exception_class") else "")
                         for failure in case.get("failures", [])])})
    return rows


def group_rows(batch):
    from skripsi_rag.review_workspace import review_next_action, scanner_summary

    findings = {finding["finding_id"]: finding for finding in batch["report"]["findings"]}
    return [
        {"Group ID": group["group_id"], "Finding": group["name"], "Asset": "" if group.get("service_scope") else group["asset_id"],
         "Service context": (group.get("service_scope") or {}).get("name", ""),
         "Context assets": ", ".join((group.get("service_scope") or {}).get("asset_ids", [])),
         "Target": group["target"], "Detections": group["detection_count"], "Locations": group["location_count"],
         "CVE": ", ".join(group["cve_ids"]), "CWE": ", ".join(group["cwe_ids"]),
         "Grouping Status": group["grouping_status"], "Evidence Status": group["evidence_status"],
         "Asset Data": "Synthetic/demo" if group["is_synthetic"] else "",
         "Acunetix reported": scanner_summary(findings[item] for item in group["finding_ids"]),
         "Next Action": review_next_action(group), "Action Reason": group["action_reason"],
         "Patch rank": group.get("patch_rank"),
         "Patch priority": (group.get("patch_priority") or {}).get("tier"),
         "Priority type": (group.get("patch_priority") or {}).get("kind", ""),
         "Scanner baseline priority": (group.get("patch_priority") or {}).get("baseline"),
         "Priority rationale": (group.get("patch_priority") or {}).get("reason", ""),
         "Priority policy": (group.get("patch_priority") or {}).get("policy", ""),
         "Priority evidence IDs": ", ".join((group.get("patch_priority") or {}).get("evidence_ids", [])),
         "RAG raised group priority": bool((group.get("patch_priority") or {}).get("rag_priority_change")),
         "Analyst outcome": (group.get("analyst_review") or {}).get("outcome", ""),
         "Analyst review note": (group.get("analyst_review") or {}).get("note", ""),
         "Analyst verified impact": (group.get("analyst_review") or {}).get("impact") or "",
         "Analyst evidence IDs": ", ".join(item["evidence_id"] for item in (group.get("analyst_review") or {}).get("evidence", [])),
         "Automated next action": group.get("next_action"),
         "Automated priority": (group.get("automated_priority") or {}).get("tier"),
         "Automated priority type": (group.get("automated_priority") or {}).get("kind", ""),
         "Verification urgency": (group.get("triage") or {}).get("urgency", ""),
         "Impact status": (group.get("triage") or {}).get("impact_status", ""),
         "Missing profile fields": ", ".join((group.get("triage") or {}).get("missing_profile_fields", []))}
        for group in batch.get("groups", [])
    ]


def occurrence_rows(batch):
    """Keep one export row per imported detection, including multi-CVE findings."""
    cases_by_finding = {}
    for case in batch["cases"]:
        cases_by_finding.setdefault(case["finding_id"], []).append(case)
    rows = []
    for finding in batch["report"]["findings"]:
        cases = cases_by_finding[finding["finding_id"]]
        outcomes = "; ".join(
            f"{case['cve_id']}: {case['status']}" if case["cve_id"] else case["status"] for case in cases
        )
        rows.append({
            "Group ID": cases[0].get("group_id", ""), "Row": finding["row_number"], "Finding": finding["name"],
            "Asset": "" if cases[0].get("service_scope") else cases[0]["asset_id"], "Service context": (cases[0].get("service_scope") or {}).get("name", ""), "Context assets": ", ".join((cases[0].get("service_scope") or {}).get("asset_ids", [])), "Target": finding["target"], "Module": finding["module"],
            "Location": finding["affects"], "Parameter": finding["parameter"], "CVE": ", ".join(finding["cve_ids"]),
            "CWE": ", ".join(finding.get("cwe_ids", [])), "Scanner Severity": finding["scanner_severity"],
            "Scanner CVSS": finding["scanner_cvss_score"], "Scanner CVSS v4": finding.get("scanner_cvss4_score"),
            "Import Status": finding["import_status"], "Assessment Status": outcomes,
            "Scanner Description": finding["description"], "Impact": finding["impact"],
            "Recommendation": finding["recommendation"], "References": finding["references"],
        })
    return rows


def case_history_record(batch, case, asset):
    """Reuse the existing history schema; include scanner/report provenance."""
    from skripsi_rag.assessment_history import AssessmentRecord
    assessment = case["assessment"]
    priority = assessment.get("priority_result") or {}
    applicability = assessment.get("applicability") or {}
    retrieval = assessment.get("retrieval") or {}
    finding = next(entry for entry in batch["report"]["findings"] if entry["finding_id"] == case["finding_id"])
    occurrence_ids = {candidate_case["finding_id"] for candidate_case in batch["cases"]
                      if candidate_case["assessment"] and candidate_case["assessment"].get("run_id") == assessment["run_id"]}
    occurrences = [entry for entry in batch["report"]["findings"] if entry["finding_id"] in occurrence_ids]
    return AssessmentRecord(
        id=f"{batch['batch_id']}:{assessment['run_id']}", timestamp=assessment["created_at"],
        cve_id=case["cve_id"], asset_id=case["asset_id"], asset_name=asset.get("asset_name", ""),
        base_score=assessment["base_score"], context_score=assessment.get("computed_environmental_score"),
        priority=assessment.get("deterministic_priority"), llm_priority=assessment.get("llm_priority"),
        vector_string=assessment["base_vector"], modified_vector=assessment.get("computed_environmental_vector") or "",
        retrieval_confidence=max(assessment.get("retrieval_scores") or [], default=None),
        evidence={"nvd": {"description": assessment["inputs"]["description"], "vector_string": assessment["base_vector"],
                          "nvd_snapshot_id": assessment.get("nvd_snapshot_id"), "nvd_cvss_source": assessment.get("nvd_cvss_source")},
                  "document_retrieval": retrieval, "model_context": (assessment.get("model_input") or {}).get("asset_context", {}),
                  "llm_justification": (assessment.get("model_output") or {}).get("justification", ""),
                  "scanner_finding": finding, "scanner_occurrences": occurrences},
        applicability=applicability.get("status"), applicability_explanation=applicability.get("explanation"),
        applicability_evidence=applicability.get("evidence", []),
        priority_status=priority.get("status"), priority_score=priority.get("score"),
        priority_explanation=priority.get("explanation"), priority_missing_evidence=priority.get("missing_evidence"),
        priority_unknown_factors=priority.get("unknown_factors"), priority_contributions=priority.get("rule_contributions"),
        investigation_priority=assessment.get("investigation_priority"), rubric_version=assessment.get("rubric_version"),
        model_output=assessment.get("model_output"),
        provenance={"batch_id": batch["batch_id"], "report_sha256": batch["report"]["report_id"],
                    "source": "Acunetix CSV", "finding_id": finding["finding_id"],
                    "case_status": case["status"], "case_issues": case["issues"],
                    "group_id": case.get("group_id"),
                    "next_action": case.get("next_action"), "action_reason": case.get("action_reason"),
                    "case_failures": case.get("failures", []),
                    "model_input": assessment.get("model_input"), "model": assessment.get("llm_model"),
                    "contextual_score_status": assessment.get("contextual_score_status"), "assessment": assessment})
