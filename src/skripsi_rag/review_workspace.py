"""Presentation-only helpers for the analyst review workspace."""

BLOCKERS = {'Collect evidence', 'Map asset', 'Confirm CVE asset'}
FILTERS = ('All findings', 'Prompt verification', 'Routine verification', 'Informational', 'Needs attention', 'CVE assessments')


def queue_status(group):
    action = group.get('next_action') or 'Review item'
    if action in BLOCKERS:
        return 'Needs attention'
    return (group.get('triage') or {}).get('urgency') or ('CVE assessment' if group.get('cve_ids') else 'Review')


def review_next_action(group):
    outcome = (group.get('analyst_review') or {}).get('outcome')
    plan = group.get('patch_priority') or {}
    if outcome == 'False positive':
        return 'Dismissed by reviewer'
    if outcome == 'Needs more evidence':
        return 'Collect evidence'
    if outcome == 'Confirmed' and not group.get('cve_ids'):
        if plan.get('kind') == 'Remediation':
            return 'Remediate confirmed finding'
        return 'Complete the priority assessment'
    if group.get('cve_ids') and plan.get('kind') == 'Needs input' and group.get('triage'):
        return 'Verify CVE applicability'
    return group.get('next_action') or 'Review finding'


def scanner_summary(findings):
    from skripsi_rag.patch_priority import scanner_band

    ratings = []
    for finding in findings:
        band = scanner_band({'scanner_severity': finding.get('scanner_severity')})[0]
        scores = [f"CVSS {version} {finding[field]}"
                  for version, field in (('v3', 'scanner_cvss_score'), ('v4', 'scanner_cvss4_score'))
                  if finding.get(field) not in (None, '')]
        parts = ([band] if band != 'Unrated' else []) + scores
        ratings.append(' · '.join(parts) or 'Unrated')
    return ' / '.join(dict.fromkeys(ratings)) or 'Unrated'


def rag_outcome(partition, priority, review):
    if partition['analyst']:
        return 'Analyst-verified evidence used for remediation'
    if partition['priority']:
        if priority.get('rag_priority_change'):
            return f"Raised group priority from {priority['baseline']} to {priority['tier']}"
        return 'Informed impact assessment · group priority unchanged'
    if partition['applied_cve']:
        return 'Supported Environmental CVSS metrics'
    if partition['decision']:
        return 'Supported scanner verification guidance'
    if partition['cited']:
        return 'Cited in the assessment explanation'
    if partition['all']:
        return 'Retrieved for review'
    if review.get('scanner_mode') == 'profile_only':
        return 'Documents withheld for comparison'
    if review.get('review_basis') == 'asset_profile':
        return 'Asset profile guided verification'
    return 'No accepted document evidence'


def filter_groups(groups, search='', selection='All findings'):
    rank = {'Needs attention': 0, 'Prompt verification': 1, 'CVE assessment': 2, 'Routine verification': 3, 'Review': 4, 'Informational': 5}
    query = search.strip().casefold()
    result = []
    for group in groups:
        status = queue_status(group)
        if selection == 'CVE assessments':
            if not group.get('cve_ids'):
                continue
        elif selection != 'All findings' and selection != status:
            continue
        scope = group.get('service_scope') or {}
        haystack = ' '.join(str(v or '') for v in (group.get('name'), group.get('next_action'), group.get('target'), group.get('asset_id'), scope.get('name'), ' '.join(group.get('cve_ids') or []), ' '.join(group.get('cwe_ids') or []))).casefold()
        if query and query not in haystack:
            continue
        result.append(group)
    from skripsi_rag.patch_priority import rank_key
    return sorted(result, key=lambda g: (rank_key(g['patch_priority']) if g.get('patch_priority') else (6, rank.get(queue_status(g), 4))))


def evidence_partition(retrieval, review, assessments, *, rejected=False, priority=None):
    """Never promote rejected model output, asset IDs or unaccepted excerpts."""
    excerpts = (retrieval or {}).get('accepted') or []
    valid = not rejected and review.get('model_review_status') in (None, 'accepted')
    cited = set((review.get('model_output') or {}).get('evidence_ids') or []) if valid else set()
    decision = set(review.get('evidence_ids') or []) if valid and review.get('review_basis') == 'document_evidence' else set()
    cve_citations = {}
    applied_cve = {}
    for cve, case in assessments.items():
        assessment = case['assessment']
        computed = assessment.get('computed_environmental_score') is not None
        model_output = assessment.get('model_output') or {}
        for metric, reason in (model_output.get('metric_reasons') or {}).items():
            for eid in reason.get('evidence_ids', []):
                cve_citations.setdefault(eid, set()).add(cve)
                requirement = {'CR': 'confidentiality_requirement', 'IR': 'integrity_requirement',
                               'AR': 'availability_requirement'}.get(metric)
                if computed and model_output.get(requirement) in {'L', 'M', 'H'}:
                    applied_cve.setdefault(eid, set()).add(f'{cve} {metric}')
    accepted = {e['evidence_id'] for e in excerpts}
    priority = priority or {}
    priority_ids = accepted & set(priority.get('evidence_ids') or [])
    analyst_ids = priority_ids if priority.get('evidence_origin') == 'analyst' else set()
    priority_ids = priority_ids - analyst_ids if valid else set()
    roles = {detail['evidence_id']: detail['role']
             for detail in (review.get('model_output') or {}).get('evidence_details', [])
             if valid and detail['evidence_id'] in cited & accepted}
    cited = accepted & (cited | set(cve_citations) | decision | priority_ids | analyst_ids)
    decision &= accepted
    applied_cve = {eid: metrics for eid, metrics in applied_cve.items() if eid in accepted}
    ordered = sorted(excerpts, key=lambda e: (e['evidence_id'] not in analyst_ids,
                                             e['evidence_id'] not in priority_ids,
                                             e['evidence_id'] not in applied_cve,
                                             e['evidence_id'] not in decision, e['evidence_id'] not in cited))
    # Uncited retrieval remains visible as a compact preview only when no cited evidence exists.
    featured = [e for e in ordered if e['evidence_id'] in cited] if cited else ordered[:2]
    featured_ids = {e['evidence_id'] for e in featured}
    return {'featured': featured, 'other': [e for e in ordered if e['evidence_id'] not in featured_ids],
            'all': ordered, 'cited': cited, 'decision': decision, 'cve': cve_citations,
            'priority': priority_ids, 'applied_cve': applied_cve, 'analyst': analyst_ids, 'roles': roles}
