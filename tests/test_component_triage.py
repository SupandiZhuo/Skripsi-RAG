from unittest.mock import Mock
from skripsi_rag.scanner_triage import scanner_signals, verification_plan, component_role
from skripsi_rag.va_grouping import suggest_groups
from skripsi_rag.va_batch import run_va_batch, occurrence_rows
from skripsi_rag.va_import import parse_acunetix_csv
from test_va_import import finding, csv_bytes
from test_scanner_review_quality import FINDING, ASSET, setup_retrieval
from skripsi_rag.llm_assessment import run_scanner_review


def test_unknown_impact_still_has_action():
    plan = verification_plan({'name':'(Possible) Cross site scripting','description':'JSON indirectly exploitable; Manual confirmation required.'}, {'asset_evidence':{'internet_exposed':'yes'}})
    assert plan['action']=='Verify finding'
    assert plan['impact_status']=='Not established — verify context'
    assert 'Data sensitivity' in plan['missing_profile_fields']
    assert 'JSON' in plan['scanner_caveat']


def test_informational_does_not_escalate():
    plan=verification_plan({'name':'Reverse Proxy Detected','scanner_severity':'3'}, {'review_priority':'high'})
    assert plan['urgency']=='Informational' and plan['action']=='Record observation'


def test_safe_scanner_signals():
    signals=scanner_signals({'name':'Possible Cross site scripting','description':'JSON indirectly exploitable manual confirmation; secret-token','request':'raw secret'})
    assert 'secret' not in str(signals)
    assert 'scanner_caveat' in signals
    assert component_role('Possible Cross site scripting')=='application'


def test_component_mapping_and_group_cache():
    rows=[finding(CVEList='', Name='Mass Assignment',ModuleName='auth',Affects='/a'), finding(CVEList='',Name='Mass Assignment',ModuleName='auth',Affects='/b'),finding(CVEList='',Name='TLS/SSL Weak Cipher Suites',ModuleName='tls')]
    report=parse_acunetix_csv(csv_bytes(rows)); mapping={rows[0]['Target']:'WEB'}
    ids=[f['finding_id'] for f in report['findings'][:2]]
    overrides={fid:'APP' for fid in ids}
    reviewer=Mock(return_value={'status':'needs_evidence','asset_evidence':{'internet_exposed':'yes'}})
    batch=run_va_batch(report,mapping,{x:{'asset_id':x} for x in ['APP','WEB']}, grouped=True, auto_group=True, finding_assets=overrides, operational_triage=True, scanner_reviewer=reviewer)
    assert [g['asset_id'] for g in batch['groups']]==['APP','WEB']
    assert reviewer.call_count==2
    assert [c.args[1]['asset_id'] for c in reviewer.call_args_list]==['APP','WEB']
    assert [r['Asset'] for r in occurrence_rows(batch)]==['APP','APP','WEB']
    assert [g['next_action'] for g in batch['groups']]==['Verify access control','Review configuration']
    assert batch['work_units']==2
    assert all(g['retrieval']['asset_id']==g['asset_id'] for g in batch['groups'])


def test_consent_and_model_inputs_preserved():
    analyzer=Mock()
    r=run_scanner_review(FINDING,ASSET,provider='gemini',api_key='dummy',cloud_consent=False,document_retrieval=setup_retrieval(),analyzer=analyzer)
    analyzer.assert_not_called()
    assert r['model_skip_reason']=='cloud_consent_required'
