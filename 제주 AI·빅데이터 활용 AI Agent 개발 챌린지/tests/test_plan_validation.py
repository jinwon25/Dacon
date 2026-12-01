"""모델이 요청한 JSON 형식을 지키지 않을 때 분석 의미가 바뀌는 회귀 검사."""
from copy import deepcopy
from dataclasses import replace

import pytest

from jeju_agent.agent import AgentResponse, JejuAgent
from jeju_agent.llm import LLM, LLMConfig, LLMError, parse_json
from jeju_agent.semantic import DATASETS


def plan(**overrides):
    obj = {"out_of_scope": False, "note": "버스 추이", "steps": [
        {"dataset": "bus", "analysis": "trend", "group_by": [], "filters": {}}
    ]}
    obj.update(overrides)
    return obj


class ScriptedLLM(LLM):
    def __init__(self, *responses):
        super().__init__(LLMConfig(backend="ollama", host="http://127.0.0.1:11434"))
        self.responses = list(responses)
        self.sent = []
        self.last_latency = 0.01

    def available(self):
        return True, "테스트용 응답"

    def chat_json(self, system, user, **kwargs):
        self.sent.append(user)
        obj = self.responses.pop(0)
        if isinstance(obj, Exception):
            raise obj
        return deepcopy(obj)

    def chat(self, *args, **kwargs):
        return "테스트 설명입니다."


@pytest.mark.parametrize("malformed", [
    plan(out_of_scope="false"),
    plan(steps=[{"dataset": "bus", "analysis": "trend", "filters": {"user_type": "청소년"}}]),
    plan(steps=[{"dataset": "bus", "analysis": "trend", "filters": {"user_type": [123]}}]),
    plan(steps=[{"dataset": "bus", "analysis": "trend", "top_n": True}]),
    plan(steps=[{"dataset": "bus", "analysis": "trend", "top_n": 2.5}]),
    plan(steps=[{"dataset": "bus", "analysis": "trend", "sql": "SELECT 1"}]),
    plan(steps=[{"dataset": "bus", "analysis": "trend"}] * 3),
    plan(steps=[{"dataset": "bus", "analysis": "trend"}, {"dataset": "unknown_table", "analysis": "trend"}]),
    plan(out_of_scope=True),
    plan(steps=[]),
])
def test_malformed_plan_is_rejected_before_any_step_is_built(engine, malformed):
    agent = JejuAgent(engine, ScriptedLLM(malformed))
    with pytest.raises(LLMError):
        agent._plan_llm("버스 이용 추이")


def test_format_error_can_be_corrected_once(engine):
    llm = ScriptedLLM(plan(out_of_scope="false"), plan())
    agent = JejuAgent(engine, llm)
    resp = AgentResponse(question="버스 이용 추이", answer="")
    specs, _, out = agent._plan_with_correction(resp.question, None, [], resp)
    assert not out and specs[0].dataset == "bus"
    assert len(llm.sent) == 2 and "이전 시도 오류" in llm.sent[1]


def test_transport_error_is_not_retried(engine):
    llm = ScriptedLLM(LLMError("연결 실패"), plan())
    agent = JejuAgent(engine, llm)
    with pytest.raises(LLMError):
        agent._plan_with_correction("버스 이용 추이", None, [], AgentResponse(question="", answer=""))
    assert len(llm.sent) == 1


def test_two_invalid_plans_fall_back_to_rule_analysis(engine):
    llm = ScriptedLLM(plan(out_of_scope="false"), plan(out_of_scope="false"))
    response = JejuAgent(engine, llm).ask("버스 승차 추이 신기단어")
    assert len(llm.sent) == 2
    assert response.plan_source == "rules(fallback)" and not response.error
    assert response.steps and response.steps[0].result.dataset.key == "bus"


def test_schema_failure_does_not_repeat_payload_in_error(engine):
    marker = "실제값을오류문장에복사하지않기"
    malformed = plan(steps=[{"dataset": "bus", "analysis": "trend", "filters": {marker: [123]}}])
    agent = JejuAgent(engine, ScriptedLLM(malformed))
    with pytest.raises(LLMError) as exc:
        agent._plan_llm("버스 이용 추이")
    assert marker not in str(exc.value)


def test_current_session_upload_is_a_valid_candidate(engine, monkeypatch):
    monkeypatch.setitem(DATASETS, "u_extra", replace(DATASETS["bus"], key="u_extra"))
    obj = plan(steps=[{"dataset": "u_extra", "analysis": "trend"}])
    specs, _, _ = JejuAgent(engine, ScriptedLLM(obj))._plan_llm("내 자료 추이")
    assert specs[0].dataset == "u_extra"


@pytest.mark.parametrize("text", [
    '{"out_of_scope": false, "out_of_scope": true, "steps": [], "note": "중복"}',
    '{"steps": [{"top_n": NaN}]}',
    '{"steps": [{"top_n": Infinity}]}',
])
def test_ambiguous_json_is_rejected(text):
    with pytest.raises(LLMError):
        parse_json(text)
