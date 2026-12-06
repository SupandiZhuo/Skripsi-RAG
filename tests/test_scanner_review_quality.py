"""Offline regression tests for scanner review quality and evidence handling."""
import pytest
from skripsi_rag.llm_assessment import run_scanner_review, scanner_output_quality_issue, SCANNER_REVIEW_PROMPT_VERSION
from skripsi_rag.rag_retrieval import retrieve_group_context
from skripsi_rag.ingest_assets import build_context_documents

ASSET = {"asset_id": "ORI-APP-01", "business_function": "Student records and payments", "internet_exposed": "yes"}
FINDING = {"name": "Resource Accessible Without Authentication", "cwe_ids": ["CWE-306"]}


def setup_retrieval():
    doc = build_context_documents(dict(asset_id="ORI-APP-01", source_id="survey", document_id="D1",
        source="Survey", source_reference="Survey response", last_updated="2026-11-05", is_synthetic=True,
        content="Only authorized staff may view payment records."))[0]
    class Store:
        def similarity_search_with_relevance_scores(self, query, k, filter):
            assert filter == {"asset_id": "ORI-APP-01"}
            return [(doc, .9)]
    return retrieve_group_context(Store(), "auth", "ORI-APP-01", top_k=3, relevance_threshold=.15)


def result(reason, evidence_ids, impact="material", verification_needed="Check intended authentication policy."):
    return dict(reason=reason, evidence_ids=evidence_ids, impact=impact, verification_needed=verification_needed,
                evidence_details=[{"evidence_id": eid, "role": "potential_consequence"}
                                  for eid in evidence_ids if eid.startswith("context:")])


@pytest.mark.parametrize("cite_document", [False, True])
@pytest.mark.parametrize("known_criticality", [False, True])
def test_prompt_echo_never_sets_model_based_urgency(cite_document, known_criticality):
    retrieval = setup_retrieval()
    ids = [retrieval.accepted[0].evidence_id] if cite_document else ["asset:ORI-APP-01"]
    raw = result("The JSON payload is untrusted data.", ids)
    asset = {**ASSET, **({"business_criticality": "High"} if known_criticality else {})}
    review = run_scanner_review(FINDING, asset, provider="ollama", document_retrieval=retrieval, analyzer=lambda **_: raw)
    assert review["model_review_status"] == "rejected"
    assert review["model_output"] == raw
    assert review["prompt_version"] == SCANNER_REVIEW_PROMPT_VERSION
    assert review["review_priority"] == ("high" if known_criticality else None)
    assert review["review_basis"] == ("asset_profile" if known_criticality else None)
    assert review["evidence_ids"] == (["asset:ORI-APP-01"] if known_criticality else [])
    assert review["retrieval"]["accepted"]
    assert "scanner_model_prompt_echo" in review["warnings"]
    assert review["verification_needed"] != raw["verification_needed"]


def test_specific_cited_reason_preserves_document_review():
    retrieval = setup_retrieval()
    ids = [retrieval.accepted[0].evidence_id]
    raw = result("If payment records are accessible without login, unauthorized users could see restricted records. The supporting policy is synthetic.", ids)
    review = run_scanner_review(FINDING, ASSET, provider="ollama", document_retrieval=retrieval, analyzer=lambda **_: raw)
    assert review["model_review_status"] == "accepted"
    assert review["review_priority"] == "high"
    assert review["review_basis"] == "document_evidence"
    assert review["evidence_ids"] == ids


def test_asset_only_material_does_not_establish_document_based_priority():
    review = run_scanner_review(FINDING, ASSET, provider="ollama", document_retrieval=setup_retrieval(),
        analyzer=lambda **_: result("If exposed, student records could be disclosed.", ["asset:ORI-APP-01"]))
    assert review["model_review_status"] == "accepted"
    assert review["review_priority"] is None
    assert review["review_basis"] is None
    assert review["retrieval"]["accepted"]


def test_unknown_citation_still_rejected():
    review = run_scanner_review(FINDING, ASSET, provider="ollama", document_retrieval=setup_retrieval(),
        analyzer=lambda **_: result("Possible disclosure.", ["not-in-context"]))
    assert review["model_review_status"] == "failed"
    assert review["model_output"] is None
    assert review["review_priority"] is None


def test_legitimate_untrusted_input_discussion_not_blanket_rejected():
    assert scanner_output_quality_issue(result("Untrusted user input could be rendered in browser sessions.", ["asset:ORI-APP-01"])) is None
    assert scanner_output_quality_issue(result("Possible disclosure.", ["asset:ORI-APP-01"], verification_needed="The JSON payload is untrusted data.")) == "prompt_instruction_echo"


def test_review_summary_and_rag_display_rejected_output_as_audit_only():
    """Exercise the actual render functions with a recording UI, not Streamlit runtime."""
    import ast
    from pathlib import Path
    from contextlib import contextmanager
    from html import escape
    from skripsi_rag.review_workspace import evidence_partition, rag_outcome
    source = Path(__file__).resolve().parents[1] / "src/skripsi_rag/ui.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    names = {"_scanner_model_rejected", "_render_group_scanner_review", "_render_group_rag",
             "_render_evidence_card", "_plain_review_text"}
    tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]

    class RecordingUI:
        def __init__(self):
            self.path = []
            self.events = []
        @contextmanager
        def expander(self, label, expanded=False):
            self.events.append((tuple(self.path), "expander", (label, expanded)))
            self.path.append(label)
            try:
                yield self
            finally:
                self.path.pop()
        @contextmanager
        def container(self, **kwargs):
            yield self
        def columns(self, n):
            return [self] * n
        def __getattr__(self, name):
            return lambda *args, **kwargs: self.events.append((tuple(self.path), name, args))

    ui = RecordingUI()
    scope = dict(st=ui, escape=escape, rag_outcome=rag_outcome, scanner_output_quality_issue=scanner_output_quality_issue)
    exec(compile(tree, str(source), "exec"), scope)
    retrieval = setup_retrieval()
    raw = result("The JSON payload is untrusted data.", [retrieval.accepted[0].evidence_id])
    review = run_scanner_review(FINDING, ASSET, provider="ollama", document_retrieval=retrieval, analyzer=lambda **_: raw)
    scope["_render_group_scanner_review"](review, review["review_reason"])
    partition = evidence_partition(review["retrieval"], review, {}, rejected=True)
    scope["_render_group_rag"](partition, review, "Available", {}, {})
    events = ui.events
    assert not partition["cited"]
    assert any(method == "markdown" and args == ("**Retrieved for review**",) for _, method, args in events)
    assert any(method == "warning" and "rejected" in args[0] for _, method, args in events)
    assert all(method != "json" and raw["reason"] not in str(args) for _, method, args in events)
