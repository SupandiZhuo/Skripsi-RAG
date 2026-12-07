"""Operational patch planning for scanner-only findings; not the CVE research rubric.

The scanner band is the baseline. Accepted document-cited material impact may
raise the provisional band by one. Never manufacture a CVSS score or confirm a
finding. Missing context never lowers the baseline. No additional model calls.
"""
import math
from skripsi_rag.llm_assessment import scanner_output_quality_issue
from skripsi_rag.review_store import verified_evidence_ids
from skripsi_rag.scanner_triage import finding_category

POLICY_VERSION = 'scanner-patch-planning-v2.0'
IMPACT_ESCALATION = {'P2': 'P1', 'P3': 'P2', 'P4': 'P3'}
LABELS = {'P1':'Urgent','P2':'High','P3':'Normal','P4':'Low'}
FIX_GUIDANCE = {
    'access_control': 'If confirmed, enforce server-side authorization on protected resources and allow only explicitly permitted properties; regression-test affected roles.',
    'xss': 'If confirmed, apply context-appropriate output encoding and safe client rendering; regression-test affected routes.',
    'transport': 'If confirmed, correct the affected TLS or HSTS configuration according to the approved security baseline.',
    'headers': 'If confirmed, correct the effective security header or directive in the responsible component and test application compatibility.',
    'disclosure': 'If confirmed, restrict access or remove unintended sensitive information from responses, then retest.',
    'other': 'If confirmed, implement the scanner recommendation after identifying the responsible component and retest.',
}



def scanner_band(finding):
    # Prefer the reported score with version/source visible, not an invented CVSS.
    for field, source in [('scanner_cvss_score','Scanner CVSS v3'), ('scanner_cvss4_score','Scanner CVSS v4')]:
        try:
            value = float(finding.get(field))
        except (TypeError, ValueError):
            continue
        if math.isfinite(value) and 0 <= value <= 10:
            band = 'Critical' if value >= 9 else 'High' if value >= 7 else 'Medium' if value >= 4 else 'Low' if value > 0 else 'None'
            return band, f'{source}: {value:g}', value
    raw = str(finding.get('scanner_severity') or '').strip().lower()
    # Acunetix severity 0=informational, 1=low, 2=medium, 3=high.
    labels = {'0':'Informational','1':'Low','2':'Medium','3':'High','4':'Critical', 'informational':'Informational','low':'Low','medium':'Medium','high':'High','critical':'Critical'}
    return labels.get(raw,'Unrated'), f'Scanner severity: {raw}' if raw in labels else 'No scanner score or recognized severity', None


def scanner_patch_priority(finding, review, retrieval):
    band, source, score = scanner_band(finding)
    if finding_category(finding.get('name')) == 'observation':
        return dict(tier=None, baseline=None, kind='Informational', severity=band, severity_source=source, scanner_score=score, impact='Not applicable', evidence_ids=[], reason='Technology detection alone is not a patchable vulnerability.', policy=POLICY_VERSION)
    baseline = {'Critical':'P2','High':'P2','Medium':'P3','Low':'P4','None':'P4','Informational':'P3','Unrated':'P3'}[band]
    accepted = {e.get('evidence_id') for e in (retrieval or {}).get('accepted',[]) if e.get('evidence_id')}
    output = review.get('model_output') or {}
    cited = []
    if (review.get('model_review_status') == 'accepted' and not scanner_output_quality_issue(output)
            and (review.get('impact_basis') == 'conditional_document_evidence'
                 or review.get('review_basis') == 'document_evidence')):
        impact_ids = {detail["evidence_id"] for detail in output.get("evidence_details", [])
                      if detail["role"] in {"potential_consequence", "finding_specific"}}
        cited = sorted(accepted.intersection(output.get('evidence_ids') or [], impact_ids))
    impact = output.get('impact') if cited else None
    tier = baseline
    if impact == 'material':
        tier = IMPACT_ESCALATION[baseline]
        reason = f'{band} scanner baseline {baseline}. Cited evidence describes a potentially material consequence, raising verification priority to {tier}.'
    elif impact == 'limited':
        reason = f'{band} scanner baseline {baseline}; cited evidence suggests limited impact. Baseline retained; no downgrade for unconfirmed findings.'
    else:
        reason = f'{band} scanner baseline {baseline}; organizational impact is not established. Baseline retained rather than treating missing context as low risk.'
    if band in {'Unrated','Informational'}:
        reason += ' Default P3 is a verification planning convention for unrated/non-actionable scanner severity, not a technical severity claim.'
    return dict(tier=tier, baseline=baseline, kind='Provisional', severity=band, severity_source=source, scanner_score=score,
                impact={'material':'Potential material','limited':'Potential limited'}.get(impact,'Not established'),
                evidence_ids=cited if impact in {'material','limited'} else [], reason=reason, policy=POLICY_VERSION,
                fix=FIX_GUIDANCE[finding_category(finding.get('name'))])


def case_priority(case, finding, retrieval):
    if case.get('status') == 'nvd_rejected':
        return dict(tier=None, kind='Excluded', reason='The CVE record was rejected.', evidence_ids=[])
    if case.get('status') in {'false_positive','invalid_row','unmapped_asset'} or case.get('next_action') in {'Map asset','Confirm CVE asset'}:
        return dict(tier=None, kind='Excluded' if case.get('status')=='false_positive' else 'Needs input', reason=case.get('action_reason') or 'Resolve the review prerequisite.', evidence_ids=[])
    a = case.get('assessment') or {}
    applicability = (a.get('applicability') or {}).get('status')
    if a.get('status') == 'not_applicable' or applicability == 'Not Applicable' or case.get('status') == 'scanner_inventory_conflict':
        return dict(tier=None,kind='Inventory conflict',reason='Verify scanner and inventory disagreement; no remediation priority.', evidence_ids=[])
    if a.get('status') == 'complete' and applicability == 'Confirmed' and a.get('deterministic_priority') in LABELS:
        return dict(tier=a['deterministic_priority'],kind='Remediation', reason=(a.get('priority_result') or {}).get('explanation') or 'Existing CVE organizational priority rubric.', evidence_ids=[])
    if a.get('investigation_priority') in LABELS:
        return dict(tier=a['investigation_priority'],kind='Investigation',reason='Existing CVE investigation priority; confirm applicability first.', evidence_ids=[])
    if case.get('cve_id') and not a:
        return dict(tier=None, kind='Needs input', reason='Verify the reported CVE and obtain a usable NVD assessment before assigning priority.', evidence_ids=[])
    if case.get('assessment_source') == 'scanner' or case.get('scanner_review'):
        return scanner_patch_priority(finding,case.get('scanner_review') or {},retrieval)
    return dict(tier=None,kind='Needs input',reason=case.get('action_reason') or 'No supported assessment available.', evidence_ids=[])


def rank_key(plan):
    return (int(plan['tier'][1]) if plan.get('tier') in LABELS else 5,
            {'Remediation':0,'Provisional':1,'Investigation':2,'Needs input':3,'Inventory conflict':3,'Informational':4,'Excluded':5}.get(plan.get('kind'),3),
            -{'Critical':5,'High':4,'Medium':3,'Low':2,'None':1,'Informational':0,'Unrated':0}.get(plan.get('severity'),0),
            -(plan.get('scanner_score') or 0))


def priority_label(plan):
    tier=plan.get('tier')
    return f"{tier} {LABELS[tier]} · {plan['kind']}" if tier in LABELS else plan.get('kind','Needs input')


def _analyst_priority(group, best, plans):
    review = group.get('analyst_review') or {}
    decision = review.get('outcome')
    if decision not in {'Confirmed', 'False positive', 'Needs more evidence'}:
        return best
    if decision == 'False positive':
        return dict(best, tier=None, kind='Excluded', evidence_ids=[], reason='The analyst dismissed the grouped finding.')
    if decision == 'Needs more evidence':
        kind = 'Investigation' if best['kind'] == 'Remediation' else best['kind']
        return dict(best, kind=kind, reason='Resolve the evidence gap recorded by the analyst.')
    if not group.get('cve_ids') and all(plan['kind'] == 'Provisional' for plan in plans):
        if review.get('context_confirmed'):
            evidence_ids = verified_evidence_ids(group)
            rated = [plan for plan in plans if plan["severity"] not in {'Unrated', 'Informational', 'None'}]
            if evidence_ids and rated and review.get("impact") in {"material", "limited"}:
                baseline = min(rated, key=lambda plan: plan["baseline"])
                impact = review["impact"]
                tier = IMPACT_ESCALATION[baseline['baseline']] if impact == "material" else baseline["baseline"]
                return dict(baseline, tier=tier, kind='Remediation', evidence_ids=evidence_ids,
                            evidence_origin='analyst', impact=impact.capitalize(),
                            reason=f'Analyst verified {impact} impact for the affected scope. Remediation priority is {tier}.')
            if not evidence_ids:
                return dict(best, tier=None, kind='Needs input', evidence_ids=[],
                            reason='Review the verified passages again. The saved sources are unavailable or have changed in this run.')
        return dict(best, tier=None, kind='Needs input', evidence_ids=[],
                    reason='Finding confirmed. Confirm the reported severity and collect document-backed impact evidence to assign remediation priority.')
    return best


def annotate_patch_priorities(batch):
    findings={f['finding_id']:f for f in batch['report']['findings']}
    by_group={g['group_id']:[] for g in batch.get('groups',[])}
    for c in batch.get('cases',[]):
        if c.get('group_id') in by_group:
            by_group[c['group_id']].append(c)
    for g in batch.get('groups',[]):
        cases = by_group[g['group_id']]
        plans = [case_priority(c, findings[c['finding_id']], g.get('retrieval')) for c in cases]
        if not plans:
            continue
        best = min(plans, key=rank_key)
        scanner_plans = [p for p in plans if p.get('baseline')]
        group_baseline = None
        if scanner_plans and not g.get('cve_ids'):
            group_baseline = min(scanner_plans, key=lambda p: p['baseline'])['baseline']
        verdict = _analyst_priority(g, best, plans)
        g['automated_priority'] = best
        g['patch_priority'] = {
            **verdict, 'baseline': group_baseline, 'case_baseline': best.get('baseline'),
            'rag_priority_change': bool(group_baseline and verdict.get('tier') and verdict.get('evidence_ids')
                                        and verdict.get('evidence_origin') != 'analyst'
                                        and verdict['tier'] < group_baseline),
            'mixed_outcomes': len({(p.get('tier'), p.get('kind')) for p in plans}) > 1,
        }
    ranked=sorted(batch.get('groups',[]),key=lambda g:rank_key(g.get('patch_priority') or {}))
    for i,g in enumerate(ranked,1):
        g['patch_rank']=i if (g.get('patch_priority') or {}).get('tier') else None
    return batch
