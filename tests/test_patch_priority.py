from skripsi_rag.patch_priority import scanner_patch_priority, case_priority, rank_key, annotate_patch_priorities
from test_review_workspace import sample_report, fixture_batch, render
from skripsi_rag.va_batch import group_rows, occurrence_rows
from skripsi_rag.va_import import parse_acunetix_csv
from skripsi_rag.review_store import evidence_reference, load_report_reviews, review_key, save_report_review

F={'name':'Mass Assignment','scanner_cvss_score':'9.1','scanner_severity':'3'}
R={'accepted':[{'evidence_id':'context:a'}]}
M={'model_review_status':'accepted','impact_basis':'conditional_document_evidence','model_output':{
    'impact':'material','evidence_ids':['context:a'],
    'evidence_details':[{'evidence_id':'context:a','role':'potential_consequence'}]}}


def test_priority_uplift_requires_accepted_citation():
    p=scanner_patch_priority(F,M,R)
    assert (p['baseline'],p['tier'],p['kind'])==('P2','P1','Provisional')
    assert p['evidence_ids']==['context:a'] and p['scanner_score']==9.1
    assert scanner_patch_priority(F,M,{'accepted':[]})['tier']=='P2'
    assert scanner_patch_priority(F,{**M,'model_review_status':'rejected'},R)['tier']=='P2'
    assert scanner_patch_priority(F,{**M,'model_output':{'impact':'limited','evidence_ids':['context:a']}},R)['tier']=='P2'
    assert scanner_patch_priority(F,{**M,'impact_basis':'not_established'},R)['tier']=='P2'
    exposure = {**M['model_output'], 'evidence_details': [{'evidence_id':'context:a','role':'exposure'}]}
    assert scanner_patch_priority(F,{**M,'model_output':exposure},R)['tier']=='P2'


def test_unrated_is_explicit_and_observations_unranked():
    p=scanner_patch_priority({'name':'CSP issue'}, {}, {})
    assert p['severity']=='Unrated' and p['tier']=='P3' and p['scanner_score'] is None
    assert scanner_patch_priority({'name':'Reverse Proxy Detected','scanner_cvss_score':'9.9'},M,R)['tier'] is None
    assert scanner_patch_priority({'name':'Web Application Firewall Detected'},M,R)['kind']=='Informational'


def test_cve_gate_preserved():
    a={'status':'complete','applicability':{'status':'Confirmed'},'deterministic_priority':'P2'}
    assert case_priority({'assessment':a},F,R)['kind']=='Remediation'
    assert case_priority({'assessment':{**a,'applicability':{'status':'Unknown'},'investigation_priority':'P3'}},F,R)['kind']=='Investigation'
    assert case_priority({'assessment':{**a,'applicability':{'status':'Not Applicable'}}},F,R)['tier'] is None
    assert case_priority({'status':'unmapped_asset','scanner_review':M},F,R)['tier'] is None
    assert case_priority({'status':'false_positive','scanner_review':M},F,R)['tier'] is None


def test_priority_dashboard_and_export():
    b=fixture_batch(sample_report())
    annotate_patch_priorities(b)
    assert b['groups'][0]['patch_priority']['tier']=='P1'
    row=group_rows(b)[0]
    assert row['Patch priority']=='P1' and row['Priority type']=='Provisional'
    assert row['Patch rank']==1
    events=render(b)
    text=str(events)
    assert text.index('Finding review queue') < text.index('Acunetix report → current verdict') < text.index('Organizational evidence (RAG)')
    assert 'Fix if confirmed' in text and 'Scanner-only P2 → current P1' in text
    assert 'Raised group priority from P2 to P1' in text
    assert not any(name=='json' for name,_ in events)


def test_same_band_order():
    a=scanner_patch_priority(F,{},R)
    b=scanner_patch_priority({'name':'Access control','scanner_cvss_score':'9.8'}, {},R)
    assert rank_key(b)<rank_key(a)
    assert rank_key({'tier':'P2','kind':'Remediation'})<rank_key(a)


def test_group_compares_against_highest_scanner_only_band():
    report = parse_acunetix_csv(
        b'Target,Name,ModuleName,CVEList,Severity,Affects\n'
        b'https://example.test/,Mass Assignment,Auth,,3,/high\n'
        b'https://example.test/,Mass Assignment,Auth,,2,/medium\n'
    )
    batch = fixture_batch(report)
    batch['cases'][0]['scanner_review'] = {}
    annotate_patch_priorities(batch)
    plan = batch['groups'][0]['patch_priority']
    assert (plan['baseline'], plan['tier']) == ('P2', 'P2')
    assert plan['rag_priority_change'] is False


def test_analyst_confirmation_requires_current_evidence_and_works_without_model(tmp_path):
    batch = fixture_batch(sample_report())
    group = batch['groups'][0]
    group['analyst_review'] = {'outcome': 'Confirmed', 'note': 'Checked group scope.'}
    annotate_patch_priorities(batch)
    assert group['patch_priority']['tier'] is None
    batch['cases'][0]['scanner_review'] = {'model_review_status': 'skipped'}
    path = tmp_path / 'reviews.sqlite3'
    evidence = group['retrieval']['accepted'][2]
    report_id = batch['report']['report_id']
    key = review_key(group)
    save_report_review(report_id, key, {
        **group['analyst_review'], 'context_confirmed': True, 'impact': 'material',
        'evidence': [evidence_reference(evidence)],
    }, path)
    save_report_review(report_id, 'split:example', {'partitions': [['a'], ['b']]}, path)
    records = load_report_reviews(report_id, path)
    assert records['split:example']['partitions'] == [['a'], ['b']]
    assert not load_report_reviews('other-report', path)
    assert key != review_key({**group, 'service_scope': {'asset_ids': ['WEB']}})
    group['analyst_review'] = records[key]
    annotate_patch_priorities(batch)
    assert group['patch_priority']['kind'] == 'Remediation'
    assert group['patch_priority']['tier'] == 'P1'
    assert group_rows(batch)[0]['Automated priority'] == 'P2'
    assert group_rows(batch)[0]['RAG raised group priority'] is False
    assert 'Analyst-verified evidence used for remediation' in str(render(batch))
    evidence['content'] = 'Source updated after analyst review'
    annotate_patch_priorities(batch)
    assert group['patch_priority']['tier'] is None
    group['analyst_review']['outcome'] = 'False positive'
    annotate_patch_priorities(batch)
    assert group['patch_priority']['tier'] is None
    assert group_rows(batch)[0]['Next Action'] == 'Dismissed by reviewer'
    assert group_rows(batch)[0]['RAG raised group priority'] is False


def test_unavailable_nvd_stays_an_applicability_review():
    case = {'cve_id': 'CVE-2024-12345', 'assessment_source': 'scanner', 'scanner_review': M}
    assert case_priority(case, F, R)['tier'] is None
