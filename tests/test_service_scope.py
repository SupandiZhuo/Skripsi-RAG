from unittest.mock import Mock
import pytest
from skripsi_rag.service_scope import save_service, load_services, validate_members
from skripsi_rag.service_retrieval import retrieve_service_context, validate_service_retrieval
from skripsi_rag.rag_retrieval import validate_group_retrieval
from skripsi_rag.ingest_assets import build_context_documents
from skripsi_rag.llm_assessment import run_scanner_review
from skripsi_rag.va_batch import run_va_batch, occurrence_rows
from skripsi_rag.va_import import parse_acunetix_csv
from test_va_import import finding, csv_bytes

ASSETS = {a: {'asset_id': a, 'is_synthetic': False, 'business_criticality': 'unknown'} for a in ('WEB', 'APP', 'DB', 'OTHER')}
SCOPE = {'name':'Demo service', 'asset_ids':['WEB','APP','DB']}
FINDING = {'name':'Mass Assignment','cwe_ids':['CWE-285']}


def doc(a, content=None, synthetic=False):
    return build_context_documents(dict(asset_id=a, source_id='survey', document_id='D'+a,
        source='Survey', source_reference='Survey '+a, last_updated='2026-11-05', is_synthetic=synthetic,
        content=content or 'Only authorized staff may modify protected records.'))[0]

class Store:
    def __init__(self):
        self.calls=[]
        self.docs={a:doc(a) for a in ASSETS}
    def similarity_search_with_relevance_scores(self, query,k,filter):
        aid=filter['asset_id']; self.calls.append((query,aid))
        return [(self.docs[aid], {'APP':.9,'WEB':.5,'DB':.8,'OTHER':.99}[aid])]


def retrieve(store=None):
    return retrieve_service_context(store or Store(),'auth','WEB',SCOPE['asset_ids'],ASSETS,top_k=5,relevance_threshold=.15)


def test_service_persistence_and_validation(tmp_path):
    path=tmp_path/'services.json'
    assert load_services(path)=={}
    save_service('https://example.test/','Demo',SCOPE['asset_ids'],ASSETS,path)
    assert load_services(path)['https://example.test/']['asset_ids']==SCOPE['asset_ids']
    with pytest.raises(ValueError): validate_members(['APP','missing'],ASSETS)
    with pytest.raises(ValueError): validate_members(['APP','OTHER'],{**ASSETS,'OTHER':{'asset_id':'OTHER','is_synthetic':True}})


def test_service_rank_and_exact_isolation():
    store=Store(); r=retrieve(store)
    assert [item.metadata['asset_id'] for item in r.accepted]==['APP','DB','WEB']
    assert [aid for _,aid in store.calls]==SCOPE['asset_ids']
    assert len({q for q,_ in store.calls})==1
    validate_service_retrieval(r,'WEB',SCOPE['asset_ids'],ASSETS,.15)
    with pytest.raises(ValueError): validate_group_retrieval(r,'WEB',.15)
    with pytest.raises(ValueError): validate_service_retrieval(r,'WEB',['WEB','APP'],ASSETS,.15)


def test_scope_fails_closed_and_excludes_synthetic():
    store=Store(); store.docs['APP']=doc('OTHER'); store.docs['DB']=doc('DB',synthetic=True)
    r=retrieve(store)
    assert [item.metadata['asset_id'] for item in r.accepted]==['WEB']
    assert {'asset_id_mismatch','synthetic_scope_mismatch'} <= {i.rejection_reason for i in r.rejected}
    store=Store(); del store.docs['APP']; r=retrieve(store)
    assert r.status=='retrieval_failed' and not r.accepted


def test_conditional_assessment_and_cloud_consent():
    r=retrieve(); aid=r.accepted[0].evidence_id
    analyzer=Mock(return_value={'reason':'If the reported weakness affects protected records, unauthorized modification could affect operations.', 'evidence_ids':[aid], 'impact':'material','verification_needed':'Verify which records and roles are affected.',
                                'evidence_details':[{'evidence_id':aid,'role':'potential_consequence'}]})
    kwargs=dict(provider='gemini',api_key='dummy',document_retrieval=r,service_scope=SCOPE,service_assets=ASSETS,analyzer=analyzer)
    blocked=run_scanner_review(FINDING,ASSETS['WEB'],**kwargs)
    analyzer.assert_not_called(); assert blocked['model_skip_reason']=='cloud_consent_required'
    accepted=run_scanner_review(FINDING,ASSETS['WEB'],cloud_consent=True,**kwargs)
    assert accepted['model_review_status']=='accepted' and accepted['impact_basis']=='conditional_document_evidence'
    ctx=analyzer.call_args.kwargs['asset_context']
    assert 'asset' not in ctx and len(ctx['component_profiles'])==3
    assert {d['metadata']['asset_id'] for d in ctx['retrieved_evidence']}=={'APP','WEB','DB'}
    analyzer.return_value={**analyzer.return_value,'evidence_ids':['asset:OTHER']}
    assert run_scanner_review(FINDING,ASSETS['WEB'],cloud_consent=True,**kwargs)['model_review_status']=='failed'


def test_grouped_service_and_cve_defer():
    rows=[finding(CVEList='',Name='Mass Assignment',ModuleName='auth',Affects='/a'), finding(CVEList='',Name='Mass Assignment',ModuleName='auth',Affects='/b'),finding(CVEList='CVE-2024-12345',Name='Component CVE',ModuleName='cve')]
    report=parse_acunetix_csv(csv_bytes(rows)); target=rows[0]['Target']
    store=Store(); fetcher=Mock(return_value=({"cve_id": "CVE-2024-12345",
        "vector_string": "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H"}, "cached"))
    batch=run_va_batch(report,{target:'WEB'},ASSETS,grouped=True,service_scopes={target:SCOPE},context_store=store,scanner_mode='rag_only',operational_triage=True,fetcher=fetcher)
    assert len(occurrence_rows(batch))==3 and batch['scanner_review_count']==1
    assert batch['groups'][0]['service_scope']==SCOPE
    assert batch['groups'][0]['next_action']=='Verify access control'
    assert batch['groups'][1]['next_action']=='Confirm CVE asset'
    assert occurrence_rows(batch)[0]['Asset']=='' and occurrence_rows(batch)[0]['Service context']=='Demo service'
    fetcher.assert_called_once_with("CVE-2024-12345")
    assert batch["nvd_baselines"]["CVE-2024-12345"]["base_score"] == 9.8
    assert batch["cases"][-1]["assessment"] is None


def test_profile_only_withholds_documents_from_grouped_scanner_model(monkeypatch):
    store = Store()
    analyze = Mock(return_value={
        "reason": "The affected route requires verification.",
        "verification_needed": "Check the intended access policy.",
        "evidence_ids": [],
        "impact": "unknown",
    })
    monkeypatch.setattr("skripsi_rag.llm_assessment._analyze_scanner_review", analyze)
    row = finding(CVEList='', Name='Mass Assignment', ModuleName='auth')
    target = row['Target']
    batch = run_va_batch(parse_acunetix_csv(csv_bytes([row])), {target: 'WEB'}, ASSETS,
                         api_key='test', cloud_consent=True, grouped=True, service_scopes={target: SCOPE},
                         context_store=store, scanner_mode='profile_only', operational_triage=True)
    assert not store.calls
    analyze.assert_called_once()
    context = analyze.call_args.kwargs['asset_context']
    assert len(context['component_profiles']) == 3 and context['retrieved_evidence'] == []
    assert batch['groups'][0]['evidence_status'] == 'withheld'
