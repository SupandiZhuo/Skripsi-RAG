"""Scanner-only multi-asset retrieval using the original exact-asset guardrails.
Use identical query and score method for each member; merge the best chunks.
"""
from skripsi_rag.rag_retrieval import (DocumentRetrievalResult, retrieve_group_context,
                                      validate_group_retrieval)
from skripsi_rag.service_scope import validate_members


def retrieve_service_context(store, query, anchor, members, assets, *, top_k, relevance_threshold, context_status=None):
    ids = validate_members(members, assets)
    if anchor not in ids:
        raise ValueError('Grouping anchor must belong to service.')
    # The existing retrieval helper handles unavailable collections and validates provenance.
    parts = [retrieve_group_context(store, query, aid, top_k=top_k,
             relevance_threshold=relevance_threshold, context_status=context_status) for aid in ids]
    result = DocumentRetrievalResult(query=query, asset_id=anchor, threshold=relevance_threshold)
    result.scope_asset_ids = ids
    accepted = []
    for part in parts:
        validate_group_retrieval(part, part.asset_id, relevance_threshold)
        result.rejected.extend(part.rejected)
        for item in part.accepted:
            if (str(item.metadata.get('is_synthetic', False)).lower() == 'true') != (str(assets[part.asset_id].get('is_synthetic', False)).lower() == 'true'):
                item.accepted = False
                item.rejection_reason = 'synthetic_scope_mismatch'
                item.content = ''
                item.metadata = {}
                result.rejected.append(item)
            else:
                accepted.append(item)
    # Fail closed if any member's retrieval failed. Never present partial scope as complete.
    if any(part.status == 'retrieval_failed' for part in parts):
        for item in accepted:
            item.accepted = False
            item.rejection_reason = 'service_retrieval_failed'
            item.content = ''
            item.metadata = {}
            result.rejected.append(item)
        result.status = 'retrieval_failed'
        result.error = 'Organizational service document retrieval failed'
        return result
    seen = set()
    for item in sorted(accepted, key=lambda x: (-x.relevance_score, x.evidence_id)):
        if item.evidence_id not in seen and len(result.accepted) < top_k:
            result.accepted.append(item)
            seen.add(item.evidence_id)
        else:
            item.accepted = False
            item.rejection_reason = 'duplicate_evidence' if item.evidence_id in seen else 'outside_service_top_k'
            item.content = ''
            item.metadata = {}
            result.rejected.append(item)
    if result.accepted:
        result.status = 'available'
    elif store is None:
        result.status = parts[0].status
        result.error = parts[0].error
    elif all(p.status == 'asset_has_no_documents' for p in parts):
        result.status = 'asset_has_no_documents'
    else:
        result.status = 'no_relevant_documents'
    return result


def validate_service_retrieval(retrieval, anchor, members, assets, threshold):
    ids = validate_members(members, assets)
    if (not isinstance(retrieval, DocumentRetrievalResult) or retrieval.asset_id != anchor
            or anchor not in ids or retrieval.scope_asset_ids != ids or retrieval.threshold != threshold):
        raise ValueError('Service retrieval does not match approved scope.')
    if retrieval.status not in ({'available'} if retrieval.accepted else {'collection_missing', 'asset_has_no_documents', 'no_relevant_documents', 'retrieval_failed', 'unavailable'}) or (retrieval.error and retrieval.accepted):
        raise ValueError('Invalid service retrieval status.')
    seen = set()
    for item in retrieval.accepted:
        aid = item.metadata.get('asset_id')
        if aid not in ids or item.evidence_id in seen:
            raise ValueError('Evidence outside approved scope or duplicate.')
        if (str(item.metadata.get('is_synthetic', False)).lower() == 'true') != (str(assets[aid].get('is_synthetic', False)).lower() == 'true'):
            raise ValueError('Synthetic evidence scope mismatch.')
        part = DocumentRetrievalResult(query=retrieval.query, asset_id=aid, threshold=threshold, accepted=[item], status='available')
        validate_group_retrieval(part, aid, threshold)
        seen.add(item.evidence_id)
