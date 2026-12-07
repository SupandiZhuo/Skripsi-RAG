"""Read-only local retrieval check. Run from the Skripsi-RAG project root.
Uses the project's actual retrieval and embedding configuration; no LLM or NVD calls.
The embedding model may download on first use if not already cached.
"""
import argparse
import json
from pathlib import Path

from skripsi_rag.ingest_assets import (
    CHROMA_PERSIST_DIR, COLLECTION_NAME_V2, EMBEDDING_MODEL_NAME,
)
from skripsi_rag.rag_retrieval import (
    CONTEXT_COLLECTION_NAME, get_asset_by_id, build_scanner_document_query, retrieve_group_context,
)
from skripsi_rag.va_import import parse_acunetix_csv
from skripsi_rag.va_grouping import group_findings
from skripsi_rag.llm_assessment import build_scanner_context
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from chromadb.errors import NotFoundError


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('report', type=Path)
    p.add_argument('--asset-id', required=True)
    p.add_argument('--target', help='Required if scanner report has several targets')
    p.add_argument('--persist', default=CHROMA_PERSIST_DIR)
    p.add_argument('--threshold', type=float, default=0.15)
    p.add_argument('--top-k', type=int, default=3)
    args = p.parse_args()
    if not 0 <= args.threshold <= 1 or args.top_k < 1:
        p.error('Threshold must be 0–1 and top-k positive.')
    report = parse_acunetix_csv(args.report.read_bytes(), args.report.name)
    targets = {f['target'] for f in report['findings'] if f['import_status'] == 'ready'}
    if args.target is None and len(targets) != 1:
        p.error('Specify --target for reports without exactly one ready target.')
    target = args.target or next(iter(targets))
    if target not in targets:
        p.error('Target is not present in ready scanner findings.')
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)
    try:
        inventory = Chroma(collection_name=COLLECTION_NAME_V2, persist_directory=args.persist,
                           embedding_function=embeddings, create_collection_if_not_exists=False)
        asset = get_asset_by_id(inventory, args.asset_id)
    except NotFoundError:
        p.exit(2, 'Inventory collection missing. Import the asset first.\n')
    if not asset:
        p.exit(2, 'Exact asset ID not found. Check the inventory.\n')
    try:
        context = Chroma(collection_name=CONTEXT_COLLECTION_NAME, persist_directory=args.persist,
                         embedding_function=embeddings, create_collection_if_not_exists=False)
    except NotFoundError:
        p.exit(2, 'Organizational document collection missing. Import evidence first.\n')
    findings = {f['finding_id']: f for f in report['findings']}
    groups = group_findings(report, {target: args.asset_id})
    results = []
    for group in groups:
        if group['asset_id'] != args.asset_id or group['grouping_status'] == 'excluded':
            continue
        members = [findings[i] for i in group['finding_ids']]
        cves = sorted({cve for f in members for cve in f['cve_ids']})
        cwes = sorted({cwe for f in members for cwe in f['cwe_ids']})
        summary = build_scanner_context(members[0])
        if cves:
            p.error('This diagnostic supports scanner-only groups; NVD queries require normal analysis.')
        query = build_scanner_document_query({**summary, 'cwe_ids': cwes}, asset)
        r = retrieve_group_context(context, query, args.asset_id, top_k=args.top_k,
                                   relevance_threshold=args.threshold)
        results.append({'finding': group['name'], 'detections': len(members), 'status': r.status,
                        'accepted': [{'document_id': d.metadata['document_id'],
                                      'relevance': d.relevance_score} for d in r.accepted],
                        'rejected': [{'relevance': d.relevance_score, 'reason': d.rejection_reason} for d in r.rejected]})
    print(json.dumps({'asset_id': args.asset_id, 'threshold': args.threshold,
                      'top_k': args.top_k, 'groups': results}, indent=2, ensure_ascii=False))
    return 0 if results and all(r['status'] == 'available' for r in results) else 1


if __name__ == '__main__':
    raise SystemExit(main())
