"""로컬 추론의 자원·응답 경계를 가짜 HTTP로 재현한다. 실제 모델·키를 쓰지 않는다."""
from concurrent.futures import ThreadPoolExecutor
import json
import threading

import pytest
import requests

from jeju_agent import llm as module
from jeju_agent.agent import AgentResponse, JejuAgent
from jeju_agent.llm import LLM, LLMConfig, LLMBusyError, LLMError, LLMFormatError


class Response:
    def __init__(self, content="응답", reason="stop", status=200, text="", **stats):
        self.status_code, self.text = status, text
        self.data = {"message": {"content": content}, "done": True, "done_reason": reason, **stats}
    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError("합성 HTTP 오류")
    def json(self): return self.data


@pytest.fixture(autouse=True)
def isolated_usage(tmp_path, monkeypatch):
    monkeypatch.setattr(module, "USAGE_LOG", tmp_path / "usage.jsonl")
    with module._OLLAMA_SLOTS_LOCK:
        module._OLLAMA_SLOTS.clear()


@pytest.mark.parametrize("json_mode,override,expected", [(True, 0, 512), (False, 0, 192), (True, 77, 77), (False, 77, 77)])
def test_output_caps_follow_task_and_explicit_override(monkeypatch, json_mode, override, expected):
    sent = []
    monkeypatch.setattr(module.requests, "post", lambda *a, **kw: sent.append(kw["json"]) or Response())
    model = LLM(LLMConfig(backend="ollama", max_tokens=override, seed=42))
    model.chat("system", "user", json_mode=json_mode)
    assert sent[0]["options"]["num_predict"] == expected
    assert sent[0]["options"]["seed"] == 42 and sent[0]["think"] is False


def test_valid_but_truncated_json_is_not_accepted_or_retried(engine, monkeypatch):
    sent = []
    monkeypatch.setattr(module.requests, "post", lambda *a, **kw: sent.append(1) or Response('{"out_of_scope":true,"steps":[]}', "length"))
    model = LLM(LLMConfig(backend="ollama"))
    monkeypatch.setattr(model, "available", lambda: (True, "fake"))
    with pytest.raises(LLMError, match="중간에 끊겼") as failure:
        JejuAgent(engine, model)._plan_with_correction("제주 날씨", None, [], AgentResponse("제주 날씨", ""))
    assert not isinstance(failure.value, LLMFormatError) and sent == [1]
    assert model.last_stats["outcome"] == "truncated"
    assert json.loads(module.USAGE_LOG.read_text(encoding="utf-8"))["outcome"] == "truncated"


def test_stats_separate_server_phases_without_prompt_logging(monkeypatch):
    monkeypatch.setattr(module.requests, "post", lambda *a, **kw: Response(
        prompt_eval_count=80, prompt_eval_cached_count=20, eval_count=10, load_duration=100_000_000,
        prompt_eval_duration=200_000_000, eval_duration=500_000_000, total_duration=900_000_000))
    model = LLM(LLMConfig(backend="ollama"))
    model.chat("비공개시스템표식", "비공개질문표식")
    assert model.last_stats["generation_tokens_per_s"] == 20
    assert model.last_stats["load_s"] == .1 and model.last_stats["prefill_s"] == .2
    assert model.last_stats["decode_s"] == .5 and model.last_stats["server_total_s"] == .9
    assert model.last_stats["prompt_eval_cached_count"] == 20
    log = module.USAGE_LOG.read_text(encoding="utf-8")
    assert "비공개" not in log and "http_attempts" in log


def test_zero_duration_and_failed_call_do_not_reuse_previous_stats(monkeypatch):
    model = LLM(LLMConfig(backend="ollama"))
    monkeypatch.setattr(module.requests, "post", lambda *a, **kw: Response(eval_count=10, eval_duration=0))
    model.chat("s", "q")
    assert model.last_stats["generation_tokens_per_s"] is None
    def fail(*a, **kw): raise requests.Timeout("합성 시간초과")
    monkeypatch.setattr(module.requests, "post", fail)
    with pytest.raises(LLMError): model.chat("s", "q")
    assert "eval_count" not in model.last_stats and model.last_stats["outcome"] == "error"
    monkeypatch.setattr(module.requests, "post", lambda *a, **kw: Response())
    assert LLM(LLMConfig(backend="ollama", queue_timeout=0)).chat("s", "q") == "응답"


def test_busy_localhost_alias_does_not_send_or_reserve(monkeypatch):
    entered, release = threading.Event(), threading.Event()
    calls = []
    def post(*a, **kw):
        calls.append(1)
        entered.set()
        assert release.wait(3)
        return Response()
    monkeypatch.setattr(module.requests, "post", post)
    first = LLM(LLMConfig(backend="ollama", host="http://127.0.0.1:11434"))
    second = LLM(LLMConfig(backend="ollama", host="http://localhost:11434/", queue_timeout=0))
    with ThreadPoolExecutor(1) as pool:
        task = pool.submit(first.chat, "s", "q")
        try:
            assert entered.wait(3)
            with pytest.raises(LLMBusyError): second.chat("s", "q")
            assert calls == [1] and second.calls_today() == 1
            assert second.last_stats["http_attempts"] == 0
        finally:
            release.set()
        assert task.result() == "응답"


@pytest.mark.parametrize("limit,expected_calls", [(1, 1), (2, 2)])
def test_think_compatibility_retry_reserves_each_http_attempt(monkeypatch, limit, expected_calls):
    calls = []
    def post(*a, **kw):
        calls.append(kw["json"].copy())
        return Response(status=400, text="model does not support thinking") if len(calls) == 1 else Response()
    monkeypatch.setattr(module.requests, "post", post)
    model = LLM(LLMConfig(backend="ollama", daily_limit=limit))
    if limit == 1:
        with pytest.raises(LLMError, match="한도"): model.chat("s", "q")
    else:
        assert model.chat("s", "q") == "응답"
        assert "think" not in calls[1]
    assert len(calls) == expected_calls and model.calls_today() == expected_calls


def test_incomplete_server_response_is_rejected_and_slot_released(monkeypatch):
    bad = Response()
    bad.data["done"] = False
    monkeypatch.setattr(module.requests, "post", lambda *a, **kw: bad)
    with pytest.raises(LLMError, match="완료하지 못했"): LLM(LLMConfig(backend="ollama")).chat("s", "q")
    monkeypatch.setattr(module.requests, "post", lambda *a, **kw: Response())
    assert LLM(LLMConfig(backend="ollama", queue_timeout=0)).chat("s", "q") == "응답"
