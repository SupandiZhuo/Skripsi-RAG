"""Offline tests for cloud consent, scanner modes, grouping and elapsed display."""
from unittest.mock import Mock
import pytest
from skripsi_rag.processing_progress import format_duration, remaining_text
from skripsi_rag.llm_assessment import run_scanner_review
from skripsi_rag.va_batch import run_va_batch
from skripsi_rag.va_import import parse_acunetix_csv
from test_scanner_review_quality import FINDING, ASSET, setup_retrieval, result
from test_va_import import finding, csv_bytes

@pytest.mark.parametrize(('seconds', 'text'), [(0,'0s'), (59.9,'59s'), (60,'1m 00s'), (474,'7m 54s'), (1800,'30m 00s'), (3661,'1h 01m 01s')])
def test_duration(seconds, text):
    assert format_duration(seconds) == text

def test_eta():
    assert remaining_text(0,15,100,None) == 'Calculating…'
    assert remaining_text(1,15,100,90) == 'Calculating…'
    assert remaining_text(3,15,300,240) == '~15m 00s'
    assert remaining_text(3,15,1201,240) == 'Re-estimating…'
    assert remaining_text(15,15,100,None) == 'Finalizing'

@pytest.mark.parametrize(('consent','key','expected'), [(False,'test','cloud_consent_required'),(True,'','api_key_required')])
def test_cloud_gate(consent,key,expected):
    analyzer=Mock()
    review=run_scanner_review(FINDING,ASSET,provider='gemini',api_key=key,cloud_consent=consent,document_retrieval=setup_retrieval(),analyzer=analyzer)
    analyzer.assert_not_called()
    assert review['model_skip_reason']==expected
    assert review['model_review_status']=='blocked'
    assert review['retrieval']['accepted']
    assert review['llm_provider'] is None

def test_gemini_scanner_uses_validated_document_context():
    retrieval=setup_retrieval()
    evidence_id=retrieval.accepted[0].evidence_id
    analyzer=Mock(return_value=result('If payment records are exposed, unauthorized users may see sensitive records.',[evidence_id]))
    review=run_scanner_review({**FINDING,'request':'DO NOT SEND RAW REQUEST'},ASSET,provider='gemini',model='gemini-3.1-flash-lite',api_key='test-secret',cloud_consent=True,document_retrieval=retrieval,analyzer=analyzer)
    assert review['llm_provider']=='gemini' and review['model_review_status']=='accepted'
    assert review['review_basis']=='document_evidence'
    assert analyzer.call_args.kwargs['provider']=='gemini'
    assert analyzer.call_args.kwargs['api_key']=='test-secret'
    assert 'DO NOT SEND RAW REQUEST' not in str(analyzer.call_args)
    assert 'test-secret' not in str(review)

@pytest.mark.parametrize(('mode','retrieval','reason'), [('rag_only',True,'rag_only'),('evidence_first',False,'no_accepted_document_evidence')])
def test_fast_modes_skip_model(mode,retrieval,reason):
    analyzer=Mock()
    review=run_scanner_review(FINDING,ASSET,provider='ollama',scanner_mode=mode,document_retrieval=setup_retrieval() if retrieval else None,analyzer=analyzer)
    analyzer.assert_not_called()
    assert review['model_review_status']=='skipped'
    assert review['model_skip_reason']==reason
    if retrieval: assert review['retrieval']['accepted']

def test_evidence_first_keeps_ai_with_documents():
    retrieval=setup_retrieval()
    analyzer=Mock(return_value=result('Possible disclosure of payment records.',[retrieval.accepted[0].evidence_id]))
    review=run_scanner_review(FINDING,ASSET,provider='ollama',scanner_mode='evidence_first',document_retrieval=retrieval,analyzer=analyzer)
    analyzer.assert_called_once()
    assert review['model_review_status']=='accepted'

def test_actual_gemini_builder_routing(monkeypatch):
    from skripsi_rag import llm_assessment as llm
    retrieval=setup_retrieval()
    raw=result('Possible disclosure of payment records.',[retrieval.accepted[0].evidence_id])
    class Prompt:
        def __or__(self, structured): return structured
    prompt_factory=Mock(); prompt_factory.from_messages.return_value=Prompt()
    builder=Mock(); builder.return_value.with_structured_output.return_value.invoke.return_value=raw
    monkeypatch.setattr(llm,'ChatPromptTemplate',prompt_factory)
    monkeypatch.setattr(llm,'_build_llm',builder)
    review=run_scanner_review(FINDING,ASSET,provider='gemini',api_key='key',cloud_consent=True,model='gemini-3.1-flash-lite',document_retrieval=retrieval)
    builder.assert_called_once_with('key','gemini-3.1-flash-lite','gemini')
    assert review['model_review_status']=='accepted'

def test_group_units_and_provider_forwarding():
    rows=[finding(CVEList='',Affects=f'/{i}') for i in range(10)]+[finding(CVEList='',Name='Other',ModuleName='other')]
    report=parse_acunetix_csv(csv_bytes(rows)); progress=[]; occurrences=[]
    reviewer=Mock(return_value={'status':'review_ready','review_priority':'normal','llm_provider':'gemini','model_review_status':'accepted'})
    batch=run_va_batch(report,{rows[0]['Target']:'A'},{'A':{'asset_id':'A'}},provider='gemini',api_key='key',cloud_consent=True,grouped=True,auto_group=True,scanner_reviewer=reviewer,on_work_progress=lambda *e:progress.append(e),on_progress=lambda *e:occurrences.append(e))
    assert len(batch['cases'])==11 and batch['work_units']==2 and reviewer.call_count==2
    assert batch['scanner_model_attempts']==batch['scanner_model_accepted']==2
    assert all(c.kwargs['cloud_consent'] and c.kwargs['api_key']=='key' for c in reviewer.call_args_list)
    assert progress[0][:2]==(0,2) and progress[-1][:2]==(2,2)
    assert occurrences[-1]==(11,11)
    assert 'key' not in batch.keys()
