"""11-09·11-10 답변: 자체 점검은 승인 아님, 질문에 든 실제 값도 전송 데이터."""
from dataclasses import replace
from types import SimpleNamespace

import pandas as pd
import pytest

from jeju_agent import policy
from jeju_agent.agent import JejuAgent
from jeju_agent.llm import LLM, LLMConfig
from jeju_agent.semantic import DATASETS


@pytest.fixture()
def restricted_result():
    return SimpleNamespace(dataset=replace(DATASETS["bus"], source_class=policy.CENTER_RESTRICTED),
                           df=pd.DataFrame({"value": [100, 200]}), total=None)


def test_default_blocks_even_large_checked_aggregates(monkeypatch, restricted_result):
    monkeypatch.delenv("JEJU_RESTRICTED_TO_EXTERNAL_LLM", raising=False)
    monkeypatch.delenv("JEJU_CENTER_EXTERNAL_APPROVAL", raising=False)
    assert policy.restricted_policy() == "block"
    cfg = LLMConfig(backend="openai", base_url="https://api.example.com/v1")
    assert not policy.llm_gate(cfg, [restricted_result.dataset], [restricted_result])[0]


@pytest.mark.parametrize("mode", ["block", "checked", "allow"])
def test_configuration_alone_is_not_center_approval(monkeypatch, restricted_result, mode):
    monkeypatch.setenv("JEJU_RESTRICTED_TO_EXTERNAL_LLM", mode)
    monkeypatch.delenv("JEJU_CENTER_EXTERNAL_APPROVAL", raising=False)
    cfg = LLMConfig(backend="openai", base_url="https://api.example.com/v1")
    assert not policy.input_gate(cfg, [restricted_result.dataset])[0]
    assert not policy.llm_gate(cfg, [restricted_result.dataset], [restricted_result])[0]
    assert not policy.allowed_datasets(cfg, [restricted_result.dataset])


def test_raw_question_does_not_leave_session_even_when_query_uses_public_table(engine, monkeypatch):
    monkeypatch.delenv("JEJU_RESTRICTED_TO_EXTERNAL_LLM", raising=False)
    monkeypatch.delenv("JEJU_CENTER_EXTERNAL_APPROVAL", raising=False)
    monkeypatch.setitem(DATASETS, "card", replace(DATASETS["card"], source_class=policy.CENTER_RESTRICTED))

    class Spy(LLM):
        def __init__(self):
            super().__init__(LLMConfig(backend="openai", base_url="https://api.example.com/v1", api_key="test"))
            self.sent = []
        def available(self): return True, "fake"
        def chat(self, *args, **kwargs):
            self.sent.append(args)
            raise AssertionError("승인 전 외부 호출")

    spy = Spy()
    response = JejuAgent(engine, spy).ask("비공개식별문구 와이파이 방문 형태별 이용자 추이")
    assert response.steps and response.steps[0].result.dataset.key == "wifi"
    assert response.narration_source == "template(전송 차단)" and spy.sent == []
    assert any("질문" in entry and "승인" in entry for entry in response.trace)


def test_local_analysis_and_local_ai_do_not_require_external_approval(monkeypatch, restricted_result):
    monkeypatch.delenv("JEJU_CENTER_EXTERNAL_APPROVAL", raising=False)
    monkeypatch.setenv("JEJU_RESTRICTED_TO_EXTERNAL_LLM", "block")
    cfg = LLMConfig(backend="ollama", host="http://127.0.0.1:11434")
    assert policy.input_gate(cfg, [restricted_result.dataset]) == (True, "")
    assert policy.llm_gate(cfg, [restricted_result.dataset], [restricted_result]) == (True, "")
