"""공용 PC의 세션 간 호출 상한과 내보내기·AI 숫자 검증 경계를 검사한다."""
import ast
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from dataclasses import replace
import threading

import pandas as pd
import pytest
import requests

from jeju_agent import llm as llm_module, repro
from jeju_agent.agent import JejuAgent, StepOutput
from jeju_agent.llm import LLM, LLMConfig, LLMError
from jeju_agent.policy import CENTER_RESTRICTED
from jeju_agent.query import QuerySpec


class Response:
    status_code = 200
    def raise_for_status(self): pass
    def json(self):
        return {"choices": [{"message": {"content": "응답"}}], "usage": {"prompt_tokens": 10, "completion_tokens": 2}}


def client():
    return LLM(LLMConfig(backend="openai", api_key="test", daily_limit=1))


def test_preexisting_sessions_share_daily_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(llm_module, "USAGE_LOG", tmp_path / "usage.jsonl")
    monkeypatch.setattr(llm_module.requests, "post", lambda *a, **k: Response())
    a, b = client(), client()
    assert a.calls_today() == b.calls_today() == 0
    a.chat("system", "question")
    with pytest.raises(LLMError, match="한도"):
        b.chat("system", "question")


def test_concurrent_sessions_reserve_before_http(tmp_path, monkeypatch):
    monkeypatch.setattr(llm_module, "USAGE_LOG", tmp_path / "usage.jsonl")
    entered, release, start = threading.Event(), threading.Event(), threading.Barrier(2)
    sent = []
    def post(*a, **k):
        sent.append(1)
        entered.set()
        assert release.wait(3)
        return Response()
    monkeypatch.setattr(llm_module.requests, "post", post)
    def run():
        model = client()
        start.wait(3)
        try:
            model.chat("system", "question")
            return "sent"
        except LLMError:
            return "blocked"
    with ThreadPoolExecutor(2) as pool:
        futures = [pool.submit(run) for _ in range(2)]
        assert entered.wait(3)
        wait(futures, timeout=.15, return_when=FIRST_COMPLETED)
        release.set()
        assert sorted(f.result() for f in futures) == ["blocked", "sent"]
    assert len(sent) == 1


def test_failed_request_keeps_budget_reservation(tmp_path, monkeypatch):
    monkeypatch.setattr(llm_module, "USAGE_LOG", tmp_path / "usage.jsonl")
    def timeout(*a, **k): raise requests.Timeout("합성 timeout")
    monkeypatch.setattr(llm_module.requests, "post", timeout)
    with pytest.raises(LLMError): client().chat("system", "question")
    with pytest.raises(LLMError, match="한도"): client().chat("system", "question")


def test_blocked_repro_contains_no_original_metadata(engine):
    r = engine.run(QuerySpec("bus", "trend"))
    marker = "반출차단시험용비공개값"
    r = replace(r, dataset=replace(r.dataset, source_class=CENTER_RESTRICTED, title=marker),
                df=pd.DataFrame({"value": [3.0]}), params=[marker],
                spec=replace(r.spec, filters={"user_type": [marker]}))
    code = repro.script(r)
    assert marker not in code and "반출" in code
    assert "duckdb.connect" not in code


@pytest.mark.parametrize("field", ["title", "segment"])
def test_generated_repro_keeps_metadata_in_string_literals(engine, field):
    r = engine.run(QuerySpec("card", "trend"))
    payload = 'safe"""\nAUDIT_MARKER = "injected"\n"""'
    if field == "title":
        r = replace(r, dataset=replace(r.dataset, title=payload))
    else:
        r = engine.run(QuerySpec("card", "trend", segment_dim="user_type", segments={payload: ["내국인"]}))
    tree = ast.parse(repro.script(r))
    assert not any(isinstance(node, ast.Name) and node.id == "AUDIT_MARKER" for node in ast.walk(tree))


def test_user_question_is_not_evidence_for_narration_numbers(engine):
    class Fake(LLM):
        def __init__(self): super().__init__(LLMConfig(backend="ollama"))
        def available(self): return True, "fake"
        def chat(self, *a, **k): return "카드 이용금액은 999억 원이에요. 수치의 기준을 함께 확인하세요."
    result = engine.run(QuerySpec("card", "trend"))
    _, source, _ = JejuAgent(engine, Fake())._narrate(
        "카드 이용금액은 999억 원이야?", [StepOutput(result, ["카드 이용금액은 1.0억 원입니다."])], [], [])
    assert source == "template(검증 실패)"
