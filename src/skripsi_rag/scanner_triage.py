"""Operational verification guidance, distinct from organizational impact/CVSS.
No inferred asset ownership, exploitation, or business classification.
"""
import re

POLICY_VERSION = 'scanner-verification-v1'


def finding_category(name):
    title = str(name or '').casefold()
    if title.strip() in {'reverse proxy detected', 'web application firewall detected'}:
        return 'observation'
    if any(x in title for x in ('mass assignment', 'object property level authorization', 'without required authentication', 'without authentication', 'broken access control')):
        return 'access_control'
    if any(x in title for x in ('cross site scripting', 'cross-site scripting', 'cross site script', 'xss')):
        return 'xss'
    if any(x in title for x in ('tls/ssl', 'cipher suite', 'strict transport security', 'hsts')):
        return 'transport'
    if any(x in title for x in ('content security policy', '(csp)')):
        return 'headers'
    if any(x in title for x in ('disclosure', 'information leak')):
        return 'disclosure'
    return 'other'


def component_role(name):
    category = finding_category(name)
    if category in {'access_control', 'xss'}:
        return 'application'
    if category in {'transport', 'observation'}:
        return 'edge'
    return 'ambiguous'


def scanner_signals(finding):
    """Only allowlisted, normalized facts leave the scanner parser; never raw HTTP/text."""
    category = finding_category(finding.get('name'))
    desc = str(finding.get('description') or '').casefold()
    severity = str(finding.get('scanner_severity') or '').strip().casefold()
    result = {'category': category}
    if severity in {'0','1','2','3','4','informational','low','medium','high','critical'}:
        result['reported_severity'] = severity
    if category == 'xss' and 'json' in desc and 'indirectly exploitable' in desc and 'manual confirmation' in desc:
        result['scanner_caveat'] = ('Scanner reports JSON response content type; direct exploitation is not established. '
                                    'Indirect exploitability depends on client-side HTML rendering; manual confirmation required.')
    return result


def verification_plan(finding, review):
    signals = scanner_signals(finding)
    category = signals['category']
    plans = {
        'observation': ('Informational', 'Record observation', 'Technology detection alone does not establish a vulnerability.', 'Confirm expected architecture or defensive control; no remediation solely for detection.'),
        'access_control': ('Prompt verification', 'Verify access control', 'A reported authorization or authentication weakness merits timely verification, even without a business-impact rating.', 'Compare affected resources or editable properties with the approved access policy and verify expected authorization.'),
        'xss': ('Routine verification', 'Verify finding', signals.get('scanner_caveat', 'The reported XSS weakness requires confirmation; exploitability is not established.'), 'Review response content type, client-side rendering and output encoding for affected routes.'),
        'transport': ('Routine verification', 'Review configuration', 'A reported transport configuration weakness requires comparison with the approved policy.', 'Check the affected TLS or HSTS configuration against the approved baseline.'),
        'headers': ('Routine verification', 'Review configuration', 'A scanner header observation does not establish exploitability or business impact.', 'Identify which component sets the header and compare effective directives with approved policy.'),
        'disclosure': ('Routine verification', 'Verify disclosure', 'The reported exposure needs verification of the information and intended audience.', 'Identify the disclosed information, its classification and the intended access policy.'),
        'other': ('Routine verification', 'Verify finding', 'The scanner observation requires technical verification before remediation.', 'Confirm the affected component and reported weakness against the scanner evidence.'),
    }
    urgency, action, reason, check = plans[category]
    if category != 'observation' and (review.get('review_priority') == 'high' or signals.get('reported_severity') in {'3','4','high','critical'}):
        urgency = 'Prompt verification'
        reason += ' Scanner severity or the existing contextual review policy calls for prompt attention.'
    profile = review.get('asset_evidence') or {}
    missing = [label for field, label in [('business_criticality','Business criticality'),('data_sensitivity','Data sensitivity'),('internet_exposed','Internet exposure')]
               if str(profile.get(field) or '').strip().lower() in {'','unknown','none','n/a'}]
    if review.get('service_scope'):
        missing = [f"{p['asset_id']}: {label}" for p in review.get('service_profiles', [])
                   for field, label in [('business_criticality','Business criticality'),('data_sensitivity','Data sensitivity'),('internet_exposed','Internet exposure')]
                   if str(p.get(field) or '').strip().lower() in {'','unknown','none','n/a'}]
    model = review.get('model_output') or {}
    impact = model.get('impact') if review.get('model_review_status') == 'accepted' else None
    return {'policy_version': POLICY_VERSION, 'category': category, 'urgency': urgency, 'action': action,
            'reason': reason, 'verification': check, 'missing_profile_fields': missing,
            'impact_status': 'Not applicable to observation' if category == 'observation' else
                (('Potential ' + impact + ' impact (conditional, document-cited)' if review.get('impact_basis') == 'conditional_document_evidence' else 'Model suggests ' + impact + ' impact (advisory)') if impact in {'material','limited'} else 'Not established — verify context'),
            'scanner_caveat': signals.get('scanner_caveat')}
