"""Exercise provider configuration and consent without invoking a live model."""
import json
from unittest.mock import Mock

import pytest

from skripsi_rag.llm_assessment import LlmAssessmentError, analyze_with_llm
from skripsi_rag.pipeline import run_assessment
from skripsi_rag.va_batch import run_va_batch
from skripsi_rag.va_import import parse_acunetix_csv
from test_va_import import csv_bytes, finding
from test_pipeline_runner import ASSET, NVD, prediction


def test_retired_provider_is_rejected_before_any_model_call():
    with pytest.raises(LlmAssessmentError, match="Gemini"):
        analyze_with_llm(api_key="", cve_desc="d", original_vector="CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H",
                         asset_context={}, provider="ollama")


def test_assessment_rejects_retired_provider():
    analyzer = Mock()
    with pytest.raises(ValueError, match="Gemini"):
        run_assessment(NVD, ASSET, experiment_id="E1", provider="ollama", analyzer=analyzer)
    analyzer.assert_not_called()


def test_gemini_assessment_still_blocks_without_consent():
    analyzer = Mock()
    result = run_assessment(NVD, ASSET, experiment_id="E1", provider="gemini",
                            cloud_consent=False, analyzer=analyzer)
    assert result["status"] == "blocked"
    assert result["failures"][0]["error_type"] == "cloud_consent_required"
    analyzer.assert_not_called()


def test_batch_rejects_retired_provider():
    report = parse_acunetix_csv(csv_bytes([finding()]))
    fetcher = Mock()
    with pytest.raises(ValueError, match="Gemini"):
        run_va_batch(report, {finding()["Target"]: "A"}, {"A": {"asset_id": "A"}},
                     provider="ollama", fetcher=fetcher)
    fetcher.assert_not_called()


def test_experiment_config_validates_provider():
    from evaluation.config import ExperimentConfig
    assert ExperimentConfig().provider == "gemini"
    with pytest.raises(ValueError, match="provider"):
        ExperimentConfig(provider="ollama")


def test_custom_cve_provider_uses_chat_completion_and_validates_response(monkeypatch):
    from skripsi_rag import llm_assessment

    response = Mock(status_code=200)
    response.json.return_value = {"choices": [{"message": {"content": prediction(no_context=True).model_dump_json()}}]}
    post = Mock(return_value=response)
    monkeypatch.setattr(llm_assessment.requests, "post", post)

    options = dict(experiment_id="E1", provider="custom", model="test-model",
                   base_url="https://provider.example/v1", api_key="test-key")
    assert run_assessment(NVD, ASSET, **options)["status"] == "blocked"
    post.assert_not_called()
    result = run_assessment(NVD, ASSET, cloud_consent=True, **options)
    assert result["status"] == "complete"
    assert result["llm_provider"] == "custom"
    args, kwargs = post.call_args
    assert args == ("https://provider.example/v1/chat/completions",)
    assert kwargs["headers"]["Authorization"] == "Bearer test-key"
    assert kwargs["json"]["model"] == "test-model"
    assert json.loads(kwargs["json"]["messages"][1]["content"])["organizational_context"] == {}
    assert kwargs["allow_redirects"] is False

    response.json.return_value = {"choices": [{"message": {"content": "{}"}}]}
    assert run_assessment(NVD, ASSET, cloud_consent=True, **options)["status"] == "failed"


@pytest.mark.parametrize("url", ["ftp://provider.example/v1", "https://key@provider.example", "https://provider.example?a=b"])
def test_custom_url_rejects_unsupported_or_credential_bearing_urls(url):
    from skripsi_rag.llm_assessment import custom_chat_endpoint

    with pytest.raises(ValueError, match="API URL"):
        custom_chat_endpoint(url)
