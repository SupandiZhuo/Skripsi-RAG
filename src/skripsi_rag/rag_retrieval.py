"""Asset lookup and separately scoped organizational document retrieval.

Only similarity_search_with_relevance_scores is used; failures never silently
switch to a different distance transformation. Scores are retrieval relevance,
not calibrated confidence or proof of asset identity. Organizational documents
use a dedicated cosine collection and must match the selected asset exactly.
"""

import hashlib
import json
import math
from datetime import date

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional


def build_document_query(nvd_data: Mapping[str, Any], asset: Mapping[str, Any]) -> str:
    """Search for organizational impact evidence, not CVE/asset identity.

    CIA baseline/expert labels are deliberately excluded. Stable asset-ID
    filtering still determines which documents may become evidence.
    """
    def text(source, key, limit):
        value = source.get(key)
        return value.strip()[:limit] if isinstance(value, str) else ""

    return "\n".join([
        f"Asset: {text(asset, 'asset_name', 120)}",
        f"Business function / fungsi bisnis: {text(asset, 'business_function', 400)}",
        "Dampak kehilangan kerahasiaan, perubahan data, gangguan layanan; kebutuhan integritas dan ketersediaan.",
        "Organizational confidentiality, integrity, availability and business impact.",
        f"Vulnerability: {text(nvd_data, 'cve_id', 40)} {text(nvd_data, 'description', 160)}",
    ])

# Query enrichment is restricted to scanner review. Keep the CVE experiment query unchanged.
_SCANNER_TOPIC_TERMS = (
    (("cross-site scripting", "cross site scripting", "xss"), "browser sessions, untrusted scripts, protected records; sesi pengguna, data sensitif"),
    (("mass assignment",), "authorized editable fields, record modification, access control; hak akses, perubahan data"),
    (("authentication", "authorization", "access control"), "public and protected resources, roles, login; autentikasi, otorisasi, hak akses"),
    (("tls", "ssl", "cipher", "hsts", "strict transport"), "HTTPS transport, credentials, encryption policy; enkripsi, kerahasiaan"),
    (("content security policy", "csp"), "browser policy, allowed sources, script execution; kebijakan keamanan browser"),
    (("disclosure", "sensitive data", "email address", "internal path"), "data classification, intended audience, diagnostic details; klasifikasi data, informasi internal"),
    (("reverse proxy", "firewall", "waf"), "architecture, defensive controls, informational observation; arsitektur, kontrol keamanan"),
)


def build_scanner_document_query(scanner: Mapping[str, Any], asset: Mapping[str, Any]) -> str:
    """Search organizational topics using sanitized scanner title and CWE IDs only."""
    title = scanner.get("title", "")
    title = title[:240] if isinstance(title, str) else ""
    import re
    identifiers = scanner.get("cwe_ids", [])
    if not isinstance(identifiers, (list, tuple)):
        identifiers = []
    cwes = [i for i in identifiers if isinstance(i, str) and re.fullmatch(r"CWE-[1-9][0-9]{0,9}", i, re.I)][:5]
    topics = [terms for names, terms in _SCANNER_TOPIC_TERMS if any(name in title.casefold() for name in names)]
    function = asset.get("business_function", "")
    function = function[:180] if isinstance(function, str) else ""
    return "\n".join([f"Finding: {title} {' '.join(cwes)}", *topics,
                      f"Business function: {function}",
                      "Organizational impact and security policy / dampak bisnis dan kontrol keamanan"])


def document_coverage(context_store, asset_id: str) -> dict:
    """Count indexed chunks and unique source documents, not accepted evidence."""
    if context_store is None:
        return {"status": "unavailable", "documents": None, "chunks": None}
    try:
        data = context_store.get(where={"asset_id": asset_id}, include=["metadatas"])
        ids, metadata = data["ids"], data["metadatas"]
        if len(ids) != len(metadata):
            raise ValueError("Incomplete metadata")
        identities = set()
        for item in metadata:
            if item.get("asset_id") != asset_id or not item.get("source_id") or not item.get("document_id"):
                raise ValueError("Invalid document identity")
            identities.add((item["source_id"], item["document_id"]))
        return {"status": "indexed" if ids else "asset_has_no_documents", "documents": len(identities), "chunks": len(ids)}
    except Exception:
        return {"status": "retrieval_failed", "documents": None, "chunks": None}


DEFAULT_TOP_K = 3
DEFAULT_CONFIDENCE_THRESHOLD = 0.15

SOFTWARE_INVENTORY_FIELD = "software_inventory_json"


@dataclass
class AssetCandidate:
    """One retrieved asset candidate with its retrieval confidence."""

    metadata: Dict[str, Any]
    confidence: float  # Similarity score, not a probability or an asset-identity check.
    distance: Optional[float] = None  # Raw vector-store distance; lower values are more similar.
    content: str = ""


@dataclass
class RetrievalResult:
    """Result of a RAG asset-context retrieval call."""

    query: str
    threshold: float
    candidates: List[AssetCandidate] = field(default_factory=list)

    @property
    def best(self) -> Optional[AssetCandidate]:
        return self.candidates[0] if self.candidates else None

    @property
    def passed_threshold(self) -> bool:
        return self.best is not None and self.best.confidence >= self.threshold


# Missing metadata stays omitted for legacy inventory records.
# CIA baselines stay available for policy/evaluation, not automatic model input.
CONTEXT_METADATA_FIELDS = [
    "asset_id",
    "asset_name",
    "description",
    "inventory_verified",
    "ip_address",
    "network_zone",
    "business_criticality",
    "data_sensitivity",
    "environment",
    "internet_exposed",
    "asset_type",
    "owner",
    "business_function",
    "vendor",
    "software_name",
    "software_version",
    "cpe",
    "data_classification",
    "confidentiality_requirement",
    "integrity_requirement",
    "availability_requirement",
    "software_inventory_json",
    "source",
    "source_reference",
    "source_id",
    "source_type",
    "source_version",
    "collected_at",
    "verified_by_role",
    "verified_at",
    "last_updated",
    "is_synthetic",
    "schema_version",
]


def retrieve_asset_context(
    vector_store,
    query: str,
    top_k: int = DEFAULT_TOP_K,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
) -> RetrievalResult:
    """Retrieve top-k asset candidates for `query` with confidence scores.

    Does not silently fall back to an unrelated asset: callers should check
    `RetrievalResult.passed_threshold` before using `.best` for downstream
    CVSS/LLM steps.
    """
    query = (query or "").strip()
    result = RetrievalResult(query=query, threshold=confidence_threshold)
    if not vector_store or not query:
        return result

    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    if not math.isfinite(confidence_threshold):
        raise ValueError("confidence_threshold must be finite")
    scored = vector_store.similarity_search_with_relevance_scores(query, k=top_k)
    for doc, confidence in scored:
        confidence = float(confidence)
        if not math.isfinite(confidence):
            raise ValueError("Vector store returned a non-finite relevance score")
        result.candidates.append(
            AssetCandidate(metadata=dict(doc.metadata), confidence=confidence,
                            content=doc.page_content)
        )
    result.candidates.sort(key=lambda c: c.confidence, reverse=True)
    return result


def filtered_metadata(metadata: Dict[str, Any]) -> Dict[str, Any]:
    """Return only the organizational-context fields relevant to CVSS/priority
    logic, in a stable order, keeping only fields actually present."""
    return {k: metadata[k] for k in CONTEXT_METADATA_FIELDS if k in metadata}


def list_all_assets(vector_store) -> List[Dict[str, Any]]:
    """Return all asset metadata records from the vector store.

    Tries the public `get()` API first, then falls back to the underlying
    Chroma collection for older langchain-chroma versions. Missing/None
    metadata entries are skipped.
    """
    if vector_store is None:
        return []
    try:
        data = vector_store.get()
    except Exception:
        try:
            data = vector_store._collection.get()
        except Exception:
            return []
    if not isinstance(data, dict):
        return []
    metadatas = data.get("metadatas") or []
    return [dict(m) for m in metadatas if m]


def _document_id(asset_id: str) -> str:
    return f"asset:{asset_id}"


def _collection(vector_store) -> Any:
    """Return the underlying Chroma collection object."""
    return getattr(vector_store, "_collection", vector_store)


def get_asset_by_id(vector_store, asset_id: str) -> Optional[Dict[str, Any]]:
    """Fetch a single asset's metadata by its asset_id."""
    if vector_store is None or not asset_id:
        return None
    collection = _collection(vector_store)
    doc_id = _document_id(asset_id)
    try:
        data = collection.get(ids=[doc_id], include=["metadatas"])
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    ids = data.get("ids") or []
    metadatas = data.get("metadatas") or []
    if ids and metadatas and ids[0] == doc_id and isinstance(metadatas[0], Mapping):
        metadata = dict(metadatas[0])
        return metadata if metadata.get("asset_id") == asset_id else None
    return None


def update_asset_metadata(
    vector_store,
    asset_id: str,
    metadata_updates: Mapping[str, Any],
) -> bool:
    """Merge metadata, regenerate searchable text, and re-embed atomically per ID.

    The public LangChain update API uses the same configured embedding function
    as ingestion. Never update only raw Chroma metadata and leave stale vectors.
    """
    if vector_store is None or not asset_id or not isinstance(metadata_updates, Mapping):
        return False
    if "asset_id" in metadata_updates and metadata_updates["asset_id"] != asset_id:
        return False
    existing = get_asset_by_id(vector_store, asset_id)
    if existing is None:
        return False
    merged = dict(existing)
    merged.update(metadata_updates)
    try:
        from skripsi_rag.ingest_assets import build_v2_document

        document = build_v2_document(merged)
        # Keep runtime extension fields, including the editable software inventory.
        document.metadata.update(merged)
        vector_store.update_documents(ids=[_document_id(asset_id)], documents=[document])
        saved = _collection(vector_store).get(
            ids=[_document_id(asset_id)], include=["metadatas", "documents"]
        )
        return (
            saved.get("ids") == [_document_id(asset_id)]
            and bool(saved.get("metadatas"))
            and saved["metadatas"][0] == document.metadata
            and saved.get("documents") == [document.page_content]
        )
    except Exception:
        return False


CONTEXT_COLLECTION_NAME = "organizational_context"
DOCUMENT_SCORING_METHOD = "chroma_cosine_relevance"
DOCUMENT_PROVENANCE_FIELDS = (
    "asset_id", "source_id", "document_id", "source", "source_reference",
    "last_updated", "is_synthetic", "chunk_id", "chunk_index", "content_sha256",
    "source_type", "source_version", "collected_at", "verified_by_role", "verified_at",
)


def context_chunk_id(asset_id: str, source_id: str, document_id: str, chunk_index: int) -> str:
    """Stable identity separate from the content hash (updates keep their ID)."""
    key = json.dumps([asset_id, source_id, document_id], ensure_ascii=False, separators=(",", ":"))
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
    return f"context:{digest}:{chunk_index}"


def document_provenance_error(metadata: Mapping[str, Any], content: str) -> Optional[str]:
    """Validate attribution/integrity, not authenticity of a source's claims."""
    if not isinstance(metadata, Mapping) or not isinstance(content, str) or not content.strip():
        return "invalid_provenance"
    for key in ("asset_id", "source_id", "document_id", "source", "source_reference", "last_updated"):
        value = metadata.get(key)
        if not isinstance(value, str) or not value.strip() or value != value.strip():
            return "invalid_provenance"
        if value.casefold() in {"unknown", "none", "null", "n/a"}:
            return "invalid_provenance"
    try:
        parsed_date = date.fromisoformat(metadata["last_updated"])
        if parsed_date.isoformat() != metadata["last_updated"]:
            return "invalid_provenance"
    except (ValueError, TypeError):
        return "invalid_provenance"
    if not (isinstance(metadata.get("is_synthetic"), bool) or metadata.get("is_synthetic") in ("true", "false")):
        return "invalid_provenance"
    index = metadata.get("chunk_index")
    if isinstance(index, bool) or not isinstance(index, int) or index < 0:
        return "invalid_provenance"
    expected_id = context_chunk_id(metadata["asset_id"], metadata["source_id"], metadata["document_id"], index)
    if metadata.get("chunk_id") != expected_id:
        return "invalid_provenance"
    if metadata.get("content_sha256") != hashlib.sha256(content.encode("utf-8")).hexdigest():
        return "content_hash_mismatch"
    return None


@dataclass
class DocumentEvidence:
    evidence_id: str
    content: str
    metadata: Dict[str, Any]
    relevance_score: Optional[float]
    accepted: bool = False
    rejection_reason: Optional[str] = None
    scoring_method: str = DOCUMENT_SCORING_METHOD

    def to_dict(self) -> Dict[str, Any]:
        from dataclasses import asdict

        return asdict(self)


@dataclass
class DocumentRetrievalResult:
    query: str
    asset_id: str
    threshold: float
    accepted: List[DocumentEvidence] = field(default_factory=list)
    rejected: List[DocumentEvidence] = field(default_factory=list)
    scoring_method: str = DOCUMENT_SCORING_METHOD
    error: Optional[str] = None
    status: Optional[str] = None
    scope_asset_ids: List[str] = field(default_factory=list)

    @property
    def candidates(self) -> List[DocumentEvidence]:
        return self.accepted + self.rejected

    def to_dict(self) -> Dict[str, Any]:
        from dataclasses import asdict

        result = asdict(self)
        if self.status is None:
            result.pop("status")
        if not self.scope_asset_ids:
            result.pop("scope_asset_ids")
        return result


def retrieve_document_context(
    vector_store,
    query: str,
    asset_id: str,
    top_k: int = 3,
    relevance_threshold: float = 0.15,
) -> DocumentRetrievalResult:
    """Retrieve scoped source chunks and retain acceptance/rejection evidence.

    No fallback to asset metadata or another score transformation. An empty
    accepted list means no usable document evidence; callers must show that
    explicitly. Storage failures are surfaced in ``error``, never hidden.
    """
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    if isinstance(relevance_threshold, bool) or not isinstance(relevance_threshold, (int, float)) or not math.isfinite(relevance_threshold) or not 0 <= relevance_threshold <= 1:
        raise ValueError("relevance_threshold must be finite and between 0 and 1")
    if not isinstance(query, str) or not isinstance(asset_id, str):
        raise ValueError("query and asset_id must be strings")
    if asset_id != asset_id.strip():
        raise ValueError("asset_id must not contain surrounding whitespace")
    result = DocumentRetrievalResult(query=query.strip(), asset_id=asset_id, threshold=relevance_threshold)
    if not query.strip() or not asset_id:
        result.error = "A non-empty query and selected asset_id are required"
        return result
    if vector_store is None:
        result.error = "Organizational document collection unavailable"
        return result
    try:
        collection = getattr(vector_store, "_collection", None)
        if collection is not None:
            if getattr(collection, "name", None) != CONTEXT_COLLECTION_NAME:
                raise ValueError("Wrong organizational document collection")
            if (getattr(collection, "metadata", None) or {}).get("hnsw:space") != "cosine":
                raise ValueError("Organizational document collection must use cosine relevance")
        scored = vector_store.similarity_search_with_relevance_scores(
            query.strip(), k=top_k, filter={"asset_id": asset_id}
        )
        seen = set()
        for doc, score in scored:
            metadata = dict(doc.metadata or {})
            content = doc.page_content
            try:
                relevance = float(score) if not isinstance(score, bool) else float("nan")
            except (ValueError, TypeError, OverflowError):
                relevance = float("nan")
            reason = None
            if not math.isfinite(relevance) or not -1 <= relevance <= 1:
                reason = "invalid_score"
            elif metadata.get("asset_id") != asset_id:
                reason = "asset_id_mismatch"
            else:
                reason = document_provenance_error(metadata, content)
            evidence_id = metadata.get("chunk_id", "")
            if not reason and evidence_id in seen:
                reason = "duplicate_evidence"
            if not reason and relevance < relevance_threshold:
                reason = "below_relevance_threshold"
            if not reason:
                seen.add(evidence_id)
            evidence = DocumentEvidence(
                evidence_id=evidence_id, content=content, metadata=metadata,
                relevance_score=relevance if math.isfinite(relevance) else None,
                accepted=reason is None, rejection_reason=reason,
            )
            (result.rejected if reason else result.accepted).append(evidence)
        result.accepted.sort(key=lambda item: item.relevance_score if item.relevance_score is not None else -math.inf, reverse=True)
    except Exception as exc:
        # Do not retain partial accepted evidence if retrieval/auditing failed.
        for evidence in result.accepted:
            evidence.accepted = False
            evidence.rejection_reason = "retrieval_failed"
            result.rejected.append(evidence)
        result.accepted = []
        result.error = f"Document retrieval failed ({type(exc).__name__}): {exc}"
    return result



def retrieve_group_context(
    context_store,
    query: str,
    asset_id: str,
    *,
    top_k: int,
    relevance_threshold: float,
    context_status: str | None = None,
) -> DocumentRetrievalResult:
    """Retrieve once for an operational review group and diagnose missing evidence."""
    result = retrieve_document_context(context_store, query, asset_id, top_k, relevance_threshold)
    has_scoped_candidate = any(item.metadata.get("asset_id") == asset_id for item in result.candidates)
    for item in result.rejected:
        item.content = ""
        item.metadata = {}
    if context_store is None:
        result.status = context_status if context_status in {"collection_missing", "retrieval_failed"} else "unavailable"
    elif result.error:
        result.status = "retrieval_failed"
        result.error = "Organizational document retrieval failed"
    elif result.accepted:
        result.status = "available"
    else:
        result.status = "no_relevant_documents"
        get = getattr(context_store, "get", None) or getattr(_collection(context_store), "get", None)
        if not has_scoped_candidate and callable(get):
            try:
                ids = get(where={"asset_id": asset_id}, limit=1, include=[])["ids"]
                if not isinstance(ids, list):
                    raise ValueError("Document lookup must return an ID list")
                if not ids:
                    result.status = "asset_has_no_documents"
            except Exception:
                result.status = "retrieval_failed"
                result.error = "Organizational document lookup failed"
    return result


def validate_group_retrieval(retrieval: DocumentRetrievalResult, asset_id: str, threshold: float) -> None:
    """Keep shared evidence tied to the selected asset and configured threshold."""
    if (not isinstance(retrieval, DocumentRetrievalResult) or retrieval.asset_id != asset_id
            or retrieval.threshold != threshold or retrieval.scope_asset_ids):
        raise ValueError("Shared document retrieval does not match the selected asset or threshold")
    expected_status = {"available"} if retrieval.accepted else {
        "collection_missing", "asset_has_no_documents", "no_relevant_documents",
        "retrieval_failed", "unavailable",
    }
    if retrieval.status not in expected_status or (retrieval.error and retrieval.accepted):
        raise ValueError("Shared document retrieval has inconsistent evidence status")
    for item in retrieval.accepted:
        if (not isinstance(item, DocumentEvidence) or not isinstance(item.metadata, Mapping)
                or not item.accepted or item.rejection_reason or item.metadata.get("asset_id") != asset_id
                or document_provenance_error(item.metadata, item.content)
                or item.evidence_id != item.metadata.get("chunk_id")
                or item.scoring_method != DOCUMENT_SCORING_METHOD
                or isinstance(item.relevance_score, bool)
                or not isinstance(item.relevance_score, (float, int))
                or not threshold <= item.relevance_score <= 1):
            raise ValueError("Shared document retrieval contains invalid evidence")
