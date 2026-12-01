"""공식 Q&A(2026-11-14 전체 대조) 반영: 승인 전 외부 전송 차단, 자가 점검, 비용 통제."""
import dataclasses
from types import SimpleNamespace

import pandas as pd
import pytest

from jeju_agent import llm as llm_mod
from jeju_agent import policy
from jeju_agent.agent import JejuAgent
from jeju_agent.export_check import check
from jeju_agent.llm import LLM, LLMConfig, LLMError
from jeju_agent.semantic import DATASETS


class FakeLLM(LLM):
    """호출 내용을 기록만 하고 고정 답을 돌려주는 LLM(외부 API 흉내)."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.sent: list[str] = []

    def available(self):
        return True, "fake"

    def chat(self, system, user, json_mode=False, schema=None):
        self.sent.append(system + "\n" + user)
        self.last_latency = 0.0
        return "카드 이용이 줄었어요. 특정 카드사 기준이라 전체를 대표하지 않을 수 있어요."


def _restricted(key):
    return dataclasses.replace(DATASETS[key], source_class=policy.CENTER_RESTRICTED)


def test_external_detection():
    assert not policy.is_external(LLMConfig(backend="ollama", host="http://127.0.0.1:11434"))
    assert policy.is_external(LLMConfig(backend="ollama", host="http://10.0.0.5:11434"))
    assert policy.is_external(LLMConfig(backend="openai", base_url="https://api.openai.com/v1"))
    assert not policy.is_external(LLMConfig(backend="openai", base_url="http://localhost:1234/v1"))
    assert not policy.is_external(LLMConfig(backend="none"))


def test_restricted_data_blocked_only_for_external(monkeypatch):
    monkeypatch.setenv("JEJU_RESTRICTED_TO_EXTERNAL_LLM", "block")
    ext = LLMConfig(backend="openai", base_url="https://api.openai.com/v1")
    local = LLMConfig(backend="ollama", host="http://127.0.0.1:11434")
    r = _restricted("card")
    assert policy.llm_gate(ext, [r])[0] is False
    assert policy.llm_gate(local, [r])[0] is True
    assert policy.llm_gate(ext, [DATASETS["card"]])[0] is True          # 공개 데이터는 허용
    assert r not in policy.allowed_datasets(ext, [r, DATASETS["wifi"]])
    monkeypatch.setenv("JEJU_RESTRICTED_TO_EXTERNAL_LLM", "allow")       # 센터가 따로 승인한 경우에만 쓰는 설정
    monkeypatch.setenv("JEJU_CENTER_EXTERNAL_APPROVAL", "TEST-APPROVAL")
    assert policy.llm_gate(ext, [r])[0] is True
    monkeypatch.setenv("JEJU_RESTRICTED_TO_EXTERNAL_LLM", "엉뚱한값")      # 모르는 값은 가장 엄격하게
    assert policy.restricted_policy() == "block"


def test_checked_policy_sends_only_results_passing_export_check(monkeypatch):
    monkeypatch.setenv("JEJU_RESTRICTED_TO_EXTERNAL_LLM", "checked")
    monkeypatch.setenv("JEJU_CENTER_EXTERNAL_APPROVAL", "TEST-APPROVAL")
    assert policy.restricted_policy() == "checked"
    ext = LLMConfig(backend="openai", base_url="https://api.openai.com/v1")
    rb = _restricted("bus_route")
    big = SimpleNamespace(dataset=rb, df=pd.DataFrame({"route": ["202", "300"], "value": [500.0, 40.0]}), total=None)
    small = SimpleNamespace(dataset=rb, df=pd.DataFrame({"route": ["202", "531"], "value": [500.0, 3.0]}), total=None)
    back = SimpleNamespace(dataset=rb, df=pd.DataFrame({"route": ["202", "300"], "value": [500.0, 40.0]}), total=544.0)
    amount = SimpleNamespace(dataset=_restricted("card"), df=pd.DataFrame({"user_type": ["일본"], "value": [300.0]}), total=None)
    assert policy.llm_gate(ext, [rb], [big]) == (True, "")
    ok, why = policy.llm_gate(ext, [rb], [small])
    assert not ok and "10 미만" in why
    assert policy.llm_gate(ext, [rb], [back])[0] is False                  # 합계 역산 위험
    assert policy.llm_gate(ext, [amount.dataset], [amount])[0] is False    # 금액은 10 기준 확인 불가 → 보내지 않음
    assert policy.llm_gate(ext, [rb])[0] is False                          # 점검할 결과가 없으면 보내지 않음
    assert rb in policy.allowed_datasets(ext, [rb])                        # 해석 단계의 데이터 사전(수치 없음)은 허용


def test_agent_does_not_send_restricted_results_to_external(engine, monkeypatch):
    monkeypatch.delenv("JEJU_RESTRICTED_TO_EXTERNAL_LLM", raising=False)  # 승인 전 기본 차단
    monkeypatch.setitem(DATASETS, "card", _restricted("card"))
    fake = FakeLLM(LLMConfig(backend="openai", base_url="https://api.example.com/v1", api_key="test"))
    agent = JejuAgent(engine, fake)
    resp = agent.ask("2025년 상반기 내국인 카드 소비는 작년보다 줄었어?")
    assert resp.steps and resp.steps[0].result.dataset.key == "card"
    assert resp.narration_source == "template(전송 차단)"
    assert not any("카드" in s and "[사실]" in s for s in fake.sent)


def test_external_plan_prompt_excludes_restricted_catalog(engine, monkeypatch):
    monkeypatch.setenv("JEJU_RESTRICTED_TO_EXTERNAL_LLM", "block")
    monkeypatch.setitem(DATASETS, "card", _restricted("card"))
    fake = FakeLLM(LLMConfig(backend="openai", base_url="https://api.example.com/v1", api_key="test"))
    fake.chat_json = lambda system, user, schema=None: (fake.sent.append(system + user) or {"steps": [], "out_of_scope": True})
    agent = JejuAgent(engine, fake)
    with pytest.raises(LLMError, match="승인"):
        agent._plan_llm("요즘 분위기 어때?")
    assert not fake.sent  # 사전뿐 아니라 질문 원문도 외부로 나가지 않는다.


def _res(df, key="bus_route", total=None, restricted=False):
    ds = _restricted(key) if restricted else DATASETS[key]
    return SimpleNamespace(dataset=ds, df=df, total=total)


def test_export_check_small_cells_and_back_calculation():
    ok = check(_res(pd.DataFrame({"route": ["202", "300"], "value": [500.0, 40.0]})))
    assert ok.status == "pass" and any("반출 승인이 아닙니다" in n for n in ok.notes)
    small = check(_res(pd.DataFrame({"route": ["202", "531"], "value": [500.0, 3.0]})))
    assert small.status == "warn" and small.small_cells == 1
    # 상위 2개만 보여도 전체 합계 - 표의 합 = 4명 → 숨은 값 역산
    back = check(_res(pd.DataFrame({"route": ["202", "300"], "value": [500.0, 40.0]}), total=544.0))
    assert back.status == "warn" and any("역산" in x for x in back.reasons)
    yoy = check(_res(pd.DataFrame({"route": ["202"], "cur": [500.0], "prev": [7.0], "diff": [493.0]})))
    assert yoy.small_cells == 1


def test_export_check_blocks_restricted_and_skips_amounts():
    blk = check(_res(pd.DataFrame({"route": ["531"], "value": [3.0]}), restricted=True))
    assert blk.status == "block" and not blk.ok
    amt = check(_res(pd.DataFrame({"user_type": ["일본"], "value": [3.0]}), key="card"))
    assert amt.status == "info"                       # 금액은 건수를 몰라 참고로만


def test_daily_call_limit_and_usage_log(tmp_path, monkeypatch):
    monkeypatch.setattr(llm_mod, "USAGE_LOG", tmp_path / "usage.jsonl")

    class Resp:
        status_code = 200

        def raise_for_status(self):
            pass

        def json(self):
            return {"choices": [{"message": {"content": "{}"}}], "usage": {"prompt_tokens": 10, "completion_tokens": 2}}

    monkeypatch.setattr(llm_mod.requests, "post", lambda *a, **k: Resp())
    m = LLM(LLMConfig(backend="openai", api_key="test", daily_limit=2))
    m.chat("s", "u")
    m.chat("s", "u")
    with pytest.raises(LLMError):
        m.chat("s", "u")
    lines = (tmp_path / "usage.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2 and '"prompt_tokens": 10' in lines[0] and '"u"' not in lines[0]   # 내용은 남기지 않음
    assert LLM(LLMConfig(backend="openai", api_key="test", daily_limit=2)).calls_today() == 2  # 재시작 후에도 이어짐


def test_missing_api_key_is_clear_error():
    m = LLM(LLMConfig(backend="openai", api_key=None))
    assert m.available() == (False, "OPENAI_API_KEY 환경변수가 없습니다")
    with pytest.raises(LLMError, match="OPENAI_API_KEY"):
        m.chat("s", "u")


def test_dotenv_loader_does_not_override(tmp_path, monkeypatch):
    import os
    from jeju_agent import _load_dotenv
    env = tmp_path / ".env"
    env.write_text("# 주석\nJEJU_T_A=1\nJEJU_T_B = \"two\"\nJEJU_T_C=new\n", encoding="utf-8")
    monkeypatch.delenv("JEJU_T_A", raising=False)
    monkeypatch.delenv("JEJU_T_B", raising=False)
    monkeypatch.setenv("JEJU_T_C", "old")
    _load_dotenv(env)
    assert os.environ["JEJU_T_A"] == "1" and os.environ["JEJU_T_B"] == "two" and os.environ["JEJU_T_C"] == "old"


def test_export_check_amounts_in_won_and_diff():
    """공식 답변(2026-11-15): 10 미만은 금액(원 단위)과 사칙연산 결과(차이)에도 적용."""
    small_won = SimpleNamespace(**{**vars(DATASETS["card"]), "unit": "원"})
    amt = check(SimpleNamespace(dataset=small_won, df=pd.DataFrame({"user_type": ["일본"], "value": [5.0]}), total=None))
    assert amt.status == "warn" and amt.small_cells == 1
    big = check(_res(pd.DataFrame({"user_type": ["일본"], "value": [0.5]}), key="card"))   # 0.5백만원 = 50만원
    assert big.status == "info" and not big.reasons
    diff = check(_res(pd.DataFrame({"route": ["202"], "cur": [500.0], "prev": [495.0], "diff": [5.0]})))
    assert diff.status == "warn" and diff.small_cells == 1
