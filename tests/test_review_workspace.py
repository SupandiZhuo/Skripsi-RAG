"""Presentation regressions; no Streamlit server or external API required."""
import ast
import json
from html import escape
from pathlib import Path
from types import SimpleNamespace
from skripsi_rag.review_workspace import (
    FILTERS, queue_status, filter_groups, evidence_partition, rag_outcome, review_next_action, scanner_summary,
)
from skripsi_rag.scanner_triage import verification_plan
from skripsi_rag.va_batch import _init_group_queue, _finish_group_queue, batch_rows, group_rows, occurrence_rows
from skripsi_rag.va_import import parse_acunetix_csv, results_csv
from skripsi_rag.processing_progress import format_duration

UI = Path(__file__).resolve().parents[1] / 'src' / 'skripsi_rag' / 'ui.py'


def group(name, action='Verify finding', urgency='Routine verification', **kwargs):
    return {'name':name,'next_action':action,'triage':{'urgency':urgency}, **kwargs}


def excerpt(i):
    return {'evidence_id':f'context:{i}', 'content':f'Original evidence {i}', 'metadata':{'title':f'Document {i}', 'asset_id':'APP', 'source_reference':f'Survey {i}'}, 'relevance_score':.4}


def test_queue_filters_and_blockers():
    groups=[group('Proxy', 'Record observation', 'Informational'),group('XSS'),group('Mass Assignment','Verify access control','Prompt verification'),group('CVE','Confirm CVE asset',cve_ids=['CVE-2024-12345'])]
    assert [g['name'] for g in filter_groups(groups)] == ['CVE','Mass Assignment','XSS','Proxy']
    assert filter_groups(groups,'cve-2024-12345','CVE assessments') == [groups[3]]
    assert filter_groups(groups,'','Prompt verification') == [groups[2]]
    assert filter_groups(groups,'nothing') == []
    assert queue_status(groups[3]) == 'Needs attention'


def test_cited_sources_first_without_duplicate_excerpts():
    retrieval={'accepted':[excerpt(i) for i in range(5)]}
    review={'model_review_status':'accepted','model_output':{'evidence_ids':['asset:APP','context:4','context:2','context:missing']}, 'review_basis':'document_evidence','evidence_ids':['context:4']}
    part=evidence_partition(retrieval,review,{})
    assert [e['evidence_id'] for e in part['featured']] == ['context:4','context:2']
    assert len(part['other']) == 3 and part['decision']=={'context:4'}
    assert len(part['featured'])+len(part['other']) == 5


def test_rejected_and_failed_output_never_promote_citations():
    retrieval={'accepted':[excerpt(i) for i in range(5)]}
    for status in ('rejected','failed','skipped','blocked'):
        part=evidence_partition(retrieval,{'model_review_status':status,'model_output':{'evidence_ids':['context:4']},'review_basis':'document_evidence','evidence_ids':['context:4']},{})
        assert not part['cited'] and not part['decision']
        assert part['featured']==retrieval['accepted'][:2]
    assert evidence_partition(None,{}, {})['all']==[]


def test_cve_citations_preserved():
    case={'assessment':{'model_output':{'metric_reasons':{'CR':{'evidence_ids':['context:1','context:missing']}}}}}
    part=evidence_partition({'accepted':[excerpt(0),excerpt(1)]},{},{'CVE-2024-12345':case})
    assert part['cited']=={'context:1'} and part['featured']==[excerpt(1)]
    assert part['cve']['context:1']=={'CVE-2024-12345'}


def test_cve_documents_distinguish_metrics_used_from_citations():
    case = {'assessment': {
        'computed_environmental_score': 8.1,
        'model_output': {'confidentiality_requirement': 'H', 'integrity_requirement': 'X',
                         'metric_reasons': {'CR': {'evidence_ids': ['context:1']},
                                            'IR': {'evidence_ids': ['context:0']}}}
    }}
    part = evidence_partition({'accepted': [excerpt(0), excerpt(1)]}, {}, {'CVE-2024-12345': case})
    assert part['applied_cve'] == {'context:1': {'CVE-2024-12345 CR'}}
    assert rag_outcome(part, {}, {}) == 'Supported Environmental CVSS metrics'


class State(dict):
    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__


class Recorder:
    """Record render calls instead of launching Streamlit."""
    def __init__(self, batch, selected_group=None):
        self.session_state=State(va_batch=batch, va_group_select=selected_group)
        self.events=[]
        self.column_config=SimpleNamespace(TextColumn=lambda **kwargs:kwargs)
    def __enter__(self): return self
    def __exit__(self,*args): return False
    def columns(self,n): return [self]*(len(n) if isinstance(n,list) else n)
    def container(self,**kwargs): return self
    def form(self,*args,**kwargs): return self
    def expander(self,*args,**kwargs): self.events.append(('expander',args)); return self
    def selectbox(self,label,options,**kwargs):
        self.events.append(('selectbox',(label,)))
        return self.session_state.get('va_group_select') if label=='Select a finding to review' else options[0]
    def text_input(self,*args,**kwargs): return ''
    def __getattr__(self,name):
        return lambda *args,**kwargs: self.events.append((name,args))


def fixture_batch(report):
    scope={'name':'Demo service','asset_ids':['WEB','APP','DB']}
    target_assets={f['target']:'WEB' for f in report['findings']}
    batch={'report':report,'target_assets':target_assets,'cases':[],'requested_provider':'gemini','requested_model':'test','scanner_model_attempts':1,'scanner_model_accepted':1,'elapsed_seconds':38}
    by_finding=_init_group_queue(batch)
    for f in report['findings']:
        g=by_finding[f['finding_id']]
        r={'model_review_status':'accepted','model_output':{'reason':'If confirmed, protected records could be modified.','impact':'material','evidence_ids':['context:4','context:2'],'verification_needed':'Verify allowed fields.',
           'evidence_details':[{'evidence_id':'context:4','role':'potential_consequence'}, {'evidence_id':'context:2','role':'exposure'}]},
           'review_basis':'document_evidence','evidence_ids':['context:4','context:2'],'impact_basis':'conditional_document_evidence','service_scope':scope,'service_profiles':[]}
        plan=verification_plan(f,r)
        g.update(service_scope=scope, evidence_status='available',retrieval={'accepted':[excerpt(i) for i in range(5)],'rejected':[],'status':'available'})
        batch['cases'].append({'finding_id':f['finding_id'],'group_id':g['group_id'],'cve_id':None,'asset_id':'WEB','service_scope':scope,'status':'review_ready','assessment':None,'scanner_review':r,'assessment_source':'scanner','next_action':plan['action'],'action_reason':plan['reason'],'issues':[],'failures':[],'triage':plan})
    _finish_group_queue(batch)
    return batch


def render(batch, selected_group=None):
    import pandas as pd
    st=Recorder(batch, selected_group)
    namespace=dict(st=st,pd=pd,escape=escape,json=json,format_duration=format_duration, FILTERS=FILTERS,queue_status=queue_status,filter_groups=filter_groups,evidence_partition=evidence_partition,rag_outcome=rag_outcome,review_next_action=review_next_action,scanner_summary=scanner_summary,batch_rows=batch_rows,group_rows=group_rows,occurrence_rows=occurrence_rows,results_csv=results_csv,scanner_output_quality_issue=lambda _:None,_DOCUMENT_STATUS_LABELS={'available':'Document evidence available'})
    tree=ast.parse(UI.read_text(encoding='utf-8'))
    names={'_plain_review_text','_scanner_model_rejected','_render_evidence_card','_render_group_rag','_render_va_batch_results','_render_review_exports','_render_group_detections','_render_group_scanner_notes','_render_analyst_review'}
    exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names],type_ignores=[]),str(UI),'exec'),namespace)
    namespace['_render_va_batch_results'](batch)
    return st.events


def sample_report():
    return parse_acunetix_csv(b'Target,Name,ModuleName,CVEList,Severity,Affects\nhttps://example.test/,Mass Assignment,Auth,,3,/api/demo\n')


def test_saved_scan_keeps_existing_summary_only_runs_and_round_trips_result(tmp_path):
    import sqlite3
    from contextlib import closing
    from skripsi_rag.review_store import load_scan_result, load_scanner_history, save_scan_run

    path = tmp_path / "scanner_reviews.sqlite3"
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE scan_runs (batch_id TEXT PRIMARY KEY, summary TEXT NOT NULL)")
        db.execute("INSERT INTO scan_runs VALUES (?, ?)", ("old", json.dumps({"filename": "old.csv"})))

    batch = fixture_batch(sample_report())
    batch.update(batch_id="new", created_at="2026-12-06T00:00:00+00:00")
    save_scan_run(batch, path)
    original = load_scan_result("new", path)
    assert original == batch
    save_scan_run(batch | {"elapsed_seconds": 100}, path)
    assert load_scan_result("new", path) == original
    assert load_scan_result("old", path) is None
    runs, _ = load_scanner_history(path)
    assert [(run["batch_id"], run["result_available"]) for run in runs] == [("new", True), ("old", False)]


def test_default_render_orders_summary_rag_then_details():
    batch=fixture_batch(sample_report())
    events=render(batch)
    text=str(events)
    assert text.index('NEXT ACTION') < text.index('Acunetix reported') < text.index('Organizational evidence (RAG)') < text.index('Finding details')
    assert 'Original evidence 4' in text and 'Original evidence 2' in text
    assert 'Potential consequence' in text and 'Exposure' in text
    assert 'Still to verify' in text and 'Verify allowed fields.' in text
    assert text.index('Finding details') < text.index('Original evidence 0')
    assert not any(n=='json' for n,_ in events)
    assert sum(n=='dataframe' for n,_ in events) == 2


def test_details_and_report_exports_use_two_collapsed_sections():
    batch=fixture_batch(sample_report())
    events=render(batch)
    sections = [args[0] for n, args in events if n == 'expander']
    assert sections == ['Ranked findings', 'Record group review', 'Finding details', 'Export review data']
    assert all(args[0] != 'Choose additional information' for n, args in events if n == 'selectbox')
    assert not any(n=='json' for n,_ in events)
    assert sum(n=='download_button' for n,_ in events)==3


def test_record_group_review_saves_one_decision_for_the_group(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    from skripsi_rag.review_store import load_report_reviews, review_key
    monkeypatch.chdir(tmp_path)

    def review_form():
        import ast
        import streamlit as st
        from test_review_workspace import UI, fixture_batch, sample_report
        from skripsi_rag.review_store import evidence_reference, review_key, save_report_review

        tree = ast.parse(UI.read_text(encoding='utf-8'))
        tree.body = [node for node in tree.body
                     if isinstance(node, ast.FunctionDef) and node.name == '_render_analyst_review']
        scope = {'st': st, 'evidence_reference': evidence_reference, 'review_key': review_key,
                 'save_report_review': save_report_review}
        exec(compile(tree, str(UI), 'exec'), scope)
        if 'review_group' not in st.session_state:
            st.session_state.va_batch = fixture_batch(sample_report())
            st.session_state.review_group = st.session_state.va_batch['groups'][0]
        scope['_render_analyst_review'](st.session_state.review_group, st.session_state.va_batch['report'])

    app = AppTest.from_function(review_form).run()
    app.selectbox[0].select('Needs more evidence')
    app.text_area[0].set_value('Confirm the affected component.')
    app.button[0].click().run()
    assert not app.exception
    assert app.session_state['review_group']['analyst_review']['outcome'] == 'Needs more evidence'
    assert app.text_area[0].value == 'Confirm the affected component.'
    key = review_key(app.session_state['review_group'])
    assert load_report_reviews(sample_report()['report_id'])[key]['note'] == 'Confirm the affected component.'


def test_setup_is_below_results_and_default_collapsed():
    text=UI.read_text(encoding='utf-8')
    body=text[text.index('def _render_vulnerability_analysis():'):text.index('def _render_analysis_history():')]
    assert body.index('results_area = st.container()') < body.index('setup_area = st.expander(') < body.index('st.file_uploader(')
    assert 'expanded=False) if st.session_state.get("va_batch")' in body
    assert 'with results_area:' in body and 'st.rerun()' in body
