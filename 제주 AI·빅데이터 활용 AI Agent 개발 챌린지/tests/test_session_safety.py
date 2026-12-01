"""세션 혼선·재업로드의 오래된 결과·보고서 우회 반출을 실제 계산으로 회귀 검증한다."""
from concurrent.futures import ThreadPoolExecutor
from contextvars import Context
from dataclasses import replace
from threading import Barrier
from types import SimpleNamespace

import pandas as pd
import pytest

from jeju_agent import importer, facts
from jeju_agent.agent import AgentResponse, JejuAgent, StepOutput
from jeju_agent.export_check import check, report_allowed
from jeju_agent.llm import LLM, LLMConfig
from jeju_agent.llm_plan import _vocab, plan_schema, value_hints
from jeju_agent.policy import CENTER_RESTRICTED
from jeju_agent.query import QuerySpec
from jeju_agent.report import build_report
from jeju_agent.semantic import DATASETS, catalog_text
from jeju_agent.workspace import Workspace, clear_user_state


def _upload(value, label="암호가나다"):
    frame = pd.DataFrame({"base_year_month": ["202501", "202502"],
                          "user_se": [label, label], "card_use_cnt": [value, value]})
    profile = importer.profile(frame, "utf-8")
    profile = replace(profile, columns=[replace(c, role="dim") if c.name == "user_se" else c for c in profile.columns])
    return importer.build(profile, "세션 시험 자료", "card_use_cnt", "건", key="u_same")


def test_parallel_sessions_keep_same_named_uploads_separate(db_path):
    barrier = Barrier(2)

    def visit(value, mine, other):
        workspace = Workspace()
        workspace.activate()
        workspace.put(_upload(value, mine))
        engine = workspace.engine(db_path)
        barrier.wait(timeout=10)
        try:
            assert mine in catalog_text() and other not in catalog_text()
            assert mine in _vocab() and other not in _vocab()
            assert not value_hints(other)
            result = engine.run(QuerySpec(dataset="u_same", start="2025-01", end="2025-02"))
            return result.df["value"].sum()
        finally:
            workspace.clear()

    with ThreadPoolExecutor(max_workers=2) as pool:
        a = pool.submit(visit, 120, "암호가나다", "암호라마바")
        b = pool.submit(visit, 350, "암호라마바", "암호가나다")
        assert a.result() == 240
        assert b.result() == 700
    assert "u_same" not in DATASETS


def test_replacing_same_upload_refreshes_engine_and_agent(db_path):
    def run():
        workspace = Workspace()
        workspace.activate()
        workspace.put(_upload(20))
        old_engine = workspace.engine(db_path)
        query = QuerySpec(dataset="u_same", start="2025-01", end="2025-02")
        assert old_engine.run(query).df["value"].sum() == 40
        revision = workspace.revision
        workspace.put(_upload(90))
        assert workspace.revision > revision
        fresh_engine = workspace.engine(db_path)
        assert fresh_engine is not old_engine
        assert fresh_engine.run(query).df["value"].sum() == 180
        with pytest.raises(Exception):
            old_engine.con.execute("SELECT 1")
        workspace.clear()
    Context().run(run)


def test_clear_removes_preview_upload_questions_and_only_current_user(db_path):
    def run():
        workspace = Workspace()
        workspace.activate()
        workspace.put(_upload(15))
        workspace.engine(db_path)
        state = {"workspace": workspace, "u_prof": object(), "u_file": object(), "u_files": ["secret.csv"],
                 "u_form": {}, "u_need": "비공개 질의", "pending_q": "비공개 질의", "chat_q": "비공개 질의",
                 "agent": object(), "agent_key": (1,), "fb-1-0": 0, "chats": [{"id": 1, "history": [object()]}],
                 "cur_chat": 1, "nav": "내 데이터 분석", "operator_preference": "none",
                 "_answer_figs": {1: (object(), object())}}
        clear_user_state(state)
        assert not workspace.imports and "u_same" not in DATASETS
        assert workspace._engine is None
        assert not any(k.startswith("u_") for k in state)
        assert not any(k in state for k in ("agent", "pending_q", "chat_q", "fb-1-0", "_answer_figs"))   # 지난 답 차트 캐시도
        assert state["chats"] == [{"id": 1, "history": []}] and state["nav"] == "질문하기"
        assert state["operator_preference"] == "none"
    Context().run(run)


def test_structured_plan_accepts_current_upload_without_changing_global_schema(db_path):
    from jeju_agent.llm_plan import PLAN_SCHEMA
    uploaded = _upload(20)
    schema = plan_schema([DATASETS["card"], uploaded.dataset])
    path = lambda s: s["properties"]["steps"]["items"]["properties"]["dataset"]["enum"]
    assert path(schema) == ["card", "u_same"]
    assert "u_same" not in path(PLAN_SCHEMA)
    def run():
        workspace = Workspace()
        workspace.activate()
        workspace.put(uploaded)
        sent = []
        def plan(system, user, schema=None):
            sent.append((system, schema))
            return {"out_of_scope": False, "note": "업로드 추이", "steps": [{"dataset": "u_same", "analysis": "trend"}]}
        fake = SimpleNamespace(cfg=LLMConfig(backend="none"), enabled=True, available=lambda: (True, "fake"),
                               chat_json=plan)
        agent = JejuAgent(workspace.engine(db_path), fake)
        try:
            specs, _, outside = agent._plan_llm("세션 시험 자료 월별 추이")
            assert not outside and specs[0].dataset == "u_same"
            assert '"dataset": "card|wifi|menu|bus|bus_route|u_same"' in sent[0][0]
            assert "u_same" in path(sent[0][1])
            assert "카드·와이파이·외식·버스 데이터로 답할 수 없는" not in sent[0][0]
        finally:
            workspace.clear()
    Context().run(run)


@pytest.mark.parametrize("values", [[float("nan")], [float("inf")], [-1], ["불명"], []])
def test_restricted_check_does_not_pass_unverifiable_counts(values):
    dataset = replace(DATASETS["bus"], source_class=CENTER_RESTRICTED)
    result = SimpleNamespace(dataset=dataset, df=pd.DataFrame({"value": values}), total=None)
    checked = check(result)
    assert checked.status == "block" and not checked.ok


def test_checked_gate_rejects_empty_or_unrelated_result_list(monkeypatch):
    from jeju_agent import policy
    monkeypatch.setenv("JEJU_RESTRICTED_TO_EXTERNAL_LLM", "checked")
    monkeypatch.setenv("JEJU_CENTER_EXTERNAL_APPROVAL", "TEST-APPROVAL")
    restricted = replace(DATASETS["bus"], source_class=CENTER_RESTRICTED)
    config = LLMConfig(backend="openai", base_url="https://api.example.com/v1")
    assert not policy.llm_gate(config, [restricted], [])[0]
    unrelated = SimpleNamespace(dataset=DATASETS["wifi"], df=pd.DataFrame({"value": [100]}), total=None)
    assert not policy.llm_gate(config, [restricted], [unrelated])[0]


def test_blocked_report_contains_no_question_headline_facts_or_ai_text(engine):
    result = engine.run(QuerySpec(dataset="bus", start="2025-01", end="2025-01"))
    result.dataset = replace(result.dataset, source_class=CENTER_RESTRICTED)
    result.df["value"] = 3.0
    response = AgentResponse(question="비공개질문표식", answer="비공개AI표식", narration_source="llm",
                             steps=[StepOutput(result, ["비공개사실표식 3명"])])
    assert not report_allowed(response)
    html = build_report(response, [], [])
    for secret in (response.question, response.answer, "비공개사실표식", facts.headline(result), result.sql):
        assert secret not in html
    assert "반출 승인이 아닙니다" in html


def test_public_report_still_contains_numbers_and_provenance(engine):
    response = JejuAgent(engine, LLM(LLMConfig(backend="none"))).ask("2025년 상반기 내국인 카드 소비 전년 대비")
    assert report_allowed(response)
    html = build_report(response, [], [])
    assert response.question in html and "SELECT" in html and "숫자로 보면" in html


def test_submission_scanner_reports_location_without_echoing_credentials(tmp_path, monkeypatch):
    from scripts import package_submission
    monkeypatch.setattr(package_submission, "ROOT", tmp_path)
    credential = "sk-" + "A" * 32
    candidate = tmp_path / "config.txt"
    candidate.write_text("# example\n" + credential, encoding="utf-8")
    hits = package_submission.scan([candidate])
    assert hits and "config.txt:2:" in hits[0]
    assert credential not in " ".join(hits) and "A" * 10 not in " ".join(hits)


def test_submission_excludes_env_variants_and_internal_review(tmp_path, monkeypatch):
    from scripts import package_submission
    monkeypatch.setattr(package_submission, "ROOT", tmp_path)
    for name in ("README.md", ".env", ".env.local", ".env.example", "data/feedback.jsonl",
                 "docs/research/official_review/review.md", "dist/backup.txt"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("example", encoding="utf-8")
    selected = {p.relative_to(tmp_path).as_posix() for p in package_submission.files()}
    assert selected == {"README.md", ".env.example"}
