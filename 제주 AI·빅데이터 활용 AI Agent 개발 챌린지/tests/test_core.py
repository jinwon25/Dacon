import pytest

from jeju_agent import facts as F
from jeju_agent.agent import JejuAgent
from jeju_agent.briefing import cross_checks, run_briefing
from jeju_agent.llm import LLM, LLMConfig, parse_json
from jeju_agent.query import QuerySpec
from jeju_agent.rules import parse
from jeju_agent.semantic import DATASETS, FOREIGN


# ---------- 규칙 기반 해석 ----------
def test_parse_segments_domestic_vs_foreign():
    p = parse("2025년 상반기 내국인 관광객과 외국인 카드 소비가 작년보다 얼마나 줄었어?")
    s = p.spec
    assert s.dataset == "card" and s.analysis == "compare_yoy"
    assert (s.start, s.end) == ("2025-01", "2025-06")
    assert s.segment_dim == "user_type"
    assert s.segments["내국인 관광객"] == ["내국인"] and s.segments["외국인"] == FOREIGN


@pytest.mark.parametrize("q,dataset,analysis", [
    ("2024년 메뉴별 외식업 매출 상위 5개", "menu", "breakdown"),
    ("와이파이 관광 방문 추이", "wifi", "trend"),
    ("2024년 연령대별 카드 소비 비중", "card", "share"),
    ("202번 버스 이용 추이", "bus_route", "trend"),
    ("버스 요일별 승차 인원", "bus", "breakdown"),
    ("노선별 버스 이용 순위 상위 10", "bus_route", "breakdown"),
])
def test_parse_dataset_and_analysis(q, dataset, analysis):
    s = parse(q).spec
    assert (s.dataset, s.analysis) == (dataset, analysis)


def test_parse_route_filter_and_topn():
    assert parse("202번 버스 이용 추이").spec.filters == {"route": ["202"]}
    assert parse("2024년 메뉴별 외식업 매출 상위 5개").spec.top_n == 5


def test_parse_relative_year_uses_latest_data_year():
    p = parse("올해 시간대별 카드 소비 전년 대비", latest_year=2025)
    assert p.spec.start == "2025-01"
    assert any("최신 연도" in r for r in p.reasons)


# ---------- 엔진 검증 ----------
def test_yoy_matches_same_months(engine):
    r = engine.run(QuerySpec("card", "compare_yoy", segment_dim="user_type",
                             segments={"내국인": ["내국인"], "외국인": FOREIGN}, start="2025-01", end="2025-12"))
    row = r.df.set_index("segment").loc["내국인"]
    assert row["change_pct"] == pytest.approx(-20.0)
    assert any("벗어나" in w for w in r.warnings)          # 2025-07 이후는 데이터 없음 → 자동 조정
    assert r.spec.end == "2025-06-30"


def test_missing_filter_value_raises_instead_of_silent_total(engine):
    with pytest.raises(ValueError):
        engine.run(QuerySpec("bus_route", "trend", filters={"route": ["999"]}))


def test_out_of_range_period_raises(engine):
    with pytest.raises(ValueError):
        engine.run(QuerySpec("card", "breakdown", start="2030-01", end="2030-12"))


def test_relative_period_and_partial_month_warning(engine):
    r = engine.run(QuerySpec("bus_route", "trend", start="-3m"))
    assert r.spec.start == "2025-08-01"
    assert any("19일까지만" in w for w in r.warnings)


def test_partial_month_excluded_from_summary(engine):
    r = engine.run(QuerySpec("bus", "trend", filters={"user_type": ["일반"]}))
    assert "2025-10" in r.partial_periods
    text = " ".join(F.extract(r))
    assert "최근 2025년 9월" in text            # 26일까지만 있는 10월은 '최근' 값에서 제외


def test_kpi_cards_follow_summary_partial_rule(engine):
    """화면의 핵심 숫자 카드도 설명 문장과 같이 일부 날짜만 든 달을 빼야 한다(카드·문장 수치 불일치 방지)."""
    from jeju_agent import ui
    r = engine.run(QuerySpec("bus", "trend", filters={"user_type": ["일반"]}))
    html = ui.kpi_cards(r).replace("\xa0", " ")  # 숫자·단위 사이 줄바꿈 없는 공백은 글자 비교에서 일반 공백으로
    assert "최근 · 2025년 9월" in html
    assert "최근 · 2025년 10월" not in html


def test_kpi_cards_compare_total_matches_facts(engine):
    from jeju_agent import ui
    r = engine.run(QuerySpec("card", "compare_yoy", group_by=["user_type"], start="2025-01", end="2025-06"))
    html = ui.kpi_cards(r).replace("\xa0", " ")  # 숫자·단위 사이 줄바꿈 없는 공백은 글자 비교에서 일반 공백으로
    total = F.fmt(r.df["cur"].sum(), r.dataset.unit)
    assert total in html and total in " ".join(F.extract(r))


def test_year_trend_flags_partial_year(engine):
    r = engine.run(QuerySpec("card", "trend", time_grain="year"))
    assert any("2025" in w and "일부 월" in w for w in r.warnings)


def test_topn_share_uses_full_total(engine):
    r = engine.run(QuerySpec("card", "breakdown", group_by=["user_type"], start="2024-01", end="2024-12", top_n=2))
    assert len(r.df) == 2
    assert r.total > r.df["value"].sum()
    assert r.df["share_pct"].sum() < 100


def test_run_sql_is_read_only(engine):
    assert len(engine.run_sql("SELECT * FROM card_spend")) > 0
    for bad in ["DROP TABLE card_spend", "SELECT 1; DROP TABLE card_spend",
                "SELECT * FROM read_csv('C:/secret.csv')", "COPY card_spend TO 'x.csv'"]:
        with pytest.raises(ValueError):
            engine.run_sql(bad)


# ---------- 사실·검증 ----------
def test_fact_wording_when_all_decrease(engine):
    r = engine.run(QuerySpec("card", "compare_yoy", group_by=["user_type"],
                             filters={"user_type": ["내국인"]}, start="2025-01", end="2025-06"))
    text = " ".join(F.extract(r))
    assert "-20.0%" in text


def test_unverified_numbers():
    facts = ["내국인: 1,926억 원 (전년 동기 2,480억 원, -22.3%)"]
    assert F.unverified_numbers("내국인 소비는 1,926억 원으로 22.3% 줄었습니다.", facts) == []
    assert F.unverified_numbers("내국인 소비는 35.7% 줄었습니다.", facts) == ["35.7"]


def test_structural_break_detected(engine):
    r = engine.run(QuerySpec("bus", "trend", segment_dim="user_type", segments={"청소년": ["청소년"]}))
    notes = F.structural_breaks(r)
    assert any("2025년 8월" in n for n in notes)


def test_parse_json_tolerates_wrapping():
    assert parse_json('설명\n```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json('<think>..</think>{"steps": []}') == {"steps": []}


# ---------- Agent (가짜 LLM) ----------
class FakeLLM(LLM):
    def __init__(self, plan: str, narration: str):
        super().__init__(LLMConfig(backend="ollama"))
        self.plan, self.narration = plan, narration

    def available(self):
        return True, "fake"

    def chat(self, system, user, json_mode=False, schema=None):
        self.last_latency = 0.0
        self.calls = getattr(self, "calls", 0) + (1 if json_mode else 0)
        return self.plan if json_mode else self.narration


GOOD_PLAN = ('{"steps":[{"dataset":"card","analysis":"compare_yoy","group_by":[],"filters":{},'
             '"segment_dim":"user_type","segments":{"내국인 관광객":["내국인"]},'
             '"start":"2025-01","end":"2025-06","time_grain":"month","top_n":null}],"out_of_scope":false,"note":"t"}')


def test_agent_rules_mode(engine):
    a = JejuAgent(engine, LLM(LLMConfig(backend="none")))
    r = a.ask("2025년 상반기 내국인 관광객 카드 소비 전년 대비")
    assert r.plan_source == "rules" and r.steps and "-20.0%" in r.answer


NO_CLUE_Q = "요새 분위기 좀 어때?"   # 규칙 해석기가 데이터 단서를 못 찾는 구어체 질문


def test_no_clue_question_is_detected():
    from jeju_agent.agent import needs_llm
    assert needs_llm(parse(NO_CLUE_Q))
    assert not needs_llm(parse("내국인 관광객 소비 줄었어?"))


def test_agent_rules_first_when_rules_find_clue(engine):
    """규칙이 데이터 단서를 찾으면 LLM 계획을 부르지 않는다(서술만 LLM)."""
    a = JejuAgent(engine, FakeLLM("이건 JSON이 아님", "내국인 관광객 카드 소비는 전년 동기보다 20.0% 줄었습니다."))
    r = a.ask("2025년 상반기 내국인 관광객 카드 소비 전년 대비")
    assert r.plan_source == "rules" and r.narration_source == "llm"


def test_agent_llm_plan_and_verified_narration(engine):
    a = JejuAgent(engine, FakeLLM(GOOD_PLAN, "내국인 관광객 카드 소비는 전년 동기보다 20.0% 줄었습니다."))
    r = a.ask(NO_CLUE_Q)
    assert r.plan_source == "llm" and r.narration_source == "llm"


def test_agent_rejects_hallucinated_numbers(engine):
    a = JejuAgent(engine, FakeLLM(GOOD_PLAN, "내국인 관광객 소비는 37.4% 급감했습니다."))
    r = a.ask(NO_CLUE_Q)
    assert r.narration_source.startswith("template")
    assert any("근거 없는 수치" in t for t in r.trace)


UNKNOWN_Q = "할머니 할아버지들 버스 이용 흐름"   # 규칙이 단서(버스)는 찾지만 이해하지 못한 단어가 남는 질문


def test_agent_falls_back_on_bad_plan(engine):
    """AI 계획이 깨지면 규칙 해석 초안으로 답한다."""
    a = JejuAgent(engine, FakeLLM("이건 JSON이 아님", ""))
    r = a.ask(UNKNOWN_Q)
    assert r.plan_source == "rules(fallback)" and r.steps and r.steps[0].result.dataset.key == "bus"


def test_agent_is_honest_when_nothing_understood(engine):
    """규칙도 AI도 이해하지 못하면 엉뚱한 기본 분석(카드) 대신 다시 묻는 방법을 안내한다."""
    for llm in (FakeLLM("이건 JSON이 아님", ""), LLM(LLMConfig(backend="none"))):
        r = JejuAgent(engine, llm).ask(NO_CLUE_Q)
        assert not r.steps and "연결하지 못했어요" in r.answer


def test_small_talk_gets_guide_without_analysis(engine):
    a = JejuAgent(engine, LLM(LLMConfig(backend="none")))
    for q in ("안녕하세요", "고마워요", "너는 뭐 할 수 있어?"):
        r = a.ask(q)
        assert r.plan_source == "talk" and not r.steps and "카드" in r.answer


def test_agent_self_corrects_once_then_falls_back(engine):
    """AI 계획이 실행 오류(없는 값)면 오류를 알려 한 번 다시 시키고, 그래도 틀리면 규칙 초안으로 답한다."""
    bad = GOOD_PLAN.replace('"내국인"]', '"화성인"]')
    llm = FakeLLM(bad, "")
    r = JejuAgent(engine, llm).ask(UNKNOWN_Q)
    assert llm.calls == 2                      # 1차 + 자기 수정 1회
    assert r.steps and r.plan_source == "rules(fallback)"
    assert any("실행 오류" in t for t in r.trace)


def test_llm_prompt_has_examples_hints_and_draft(engine):
    llm = RecordingLLM(GOOD_PLAN, "")
    JejuAgent(engine, llm).ask("어르신들 버스 이용 추이 할머니")
    plan_prompt = llm.plan_user
    assert "[비슷한 질문 예시]" in plan_prompt and "[규칙 해석 초안]" in plan_prompt
    assert "'어르신'→경로" in plan_prompt
    assert llm.plan_schema["properties"]["steps"]["items"]["properties"]["dataset"]["enum"]   # 구조화 출력 스키마 전달


def test_uncovered_terms_flags_unknown_words_only():
    from jeju_agent.llm_plan import uncovered_terms
    assert uncovered_terms("2025년 상반기 내국인 관광객 카드 소비 전년 대비") == []
    assert "할머니" in uncovered_terms(UNKNOWN_Q)
    assert "만두" in uncovered_terms("만두 매출 월별로 어떻게 돼")


def test_agent_attaches_policy_event(engine):
    a = JejuAgent(engine, LLM(LLMConfig(backend="none")))
    r = a.ask("청소년 버스 승차 추이")
    assert any("무료화" in ev.title for ev in r.events)
    assert any("2025년 8월" in b for b in r.breaks)


# ---------- 도민용 표현 ----------
def test_headline_answers_in_plain_words(engine):
    r = engine.run(QuerySpec("card", "compare_yoy", segment_dim="user_type",
                             segments={"내국인 관광객": ["내국인"], "외국인": FOREIGN}, start="2025-01", end="2025-06"))
    h = F.headline(r)
    assert h.startswith("내국인 관광객 카드 이용금액은 작년 같은 기간보다 20.0% 줄었고, 외국인 카드 이용금액은")
    assert "전년 동기" not in h and "전년 동기" not in " ".join(F.extract(r))


def test_headline_skips_unclassified_top_value():
    """원본의 미분류 값('알수없음')이 1위여도 결론에서는 의미 있는 1위를 말하고, 뺀 사실을 밝힌다."""
    from types import SimpleNamespace
    import pandas as pd
    df = pd.DataFrame({"age_range": ["알수없음", "50대", "40대"], "value": [300.0, 150.0, 120.0]})
    r = SimpleNamespace(df=df, total=570.0, partial_periods=set(), dataset=SimpleNamespace(unit="명"),
                        spec=QuerySpec("card", "share", group_by=["age_range"], start="2025-01", end="2025-06"))
    h = F.headline(r)
    assert "1위는 50대예요" in h
    assert "1위는 알수없음" not in h and "빼고 봤어요" in h


def test_josa_and_spacing():
    assert F.josa("외국인", "은는") == "외국인은" and F.josa("동남아", "은는") == "동남아는"
    assert F.josa("5.0만 명", "으로") == "5.0만 명으로" and F.josa("201번", "이에요") == "201번이에요"
    assert F.tidy("2025 년 상반기 1,926 억 원으로 22.3 % 줄었고 (주로 관광객) 를") == \
        "2025년 상반기 1,926억 원으로 22.3% 줄었고 (주로 관광객)를"
    assert F.tidy("특히 8 월부터 줄었고 전년 동기 대비 19% 줄었어요") == "특히 8월부터 줄었고 작년 같은 기간보다 19% 줄었어요"


def test_unit_mismatch_is_caught():
    facts = ["전체: 2,323억 원 (작년 같은 기간 2,869억 원, -19.0%)"]
    assert F.unit_mismatches("전체적으로 19억 원이 줄었어요.", facts) == ["19억 원"]       # 실제 오류 사례
    assert F.unit_mismatches("전체는 19.0% 줄어 2,323억 원이에요.", facts) == []


def test_narration_rejects_made_up_causes():
    assert F.narration_problems("날씨나 여행 계획 변화 때문일 수 있어요.", has_events=False)
    assert F.narration_problems("관련 사건이 없으므로 원인은 알 수 없어요.", has_events=False)
    assert not F.narration_problems("일부 카드사 결제만 모은 숫자라 전체와 다를 수 있어요.", has_events=False)


def test_narration_rejects_outside_events_not_in_input():
    """실제 사례: 2025년 데이터 설명에 입력에 없던 '코로나19'를 원인으로 붙였다."""
    text = "외국인 카드 소비가 작년보다 줄었어요. 코로나19 확산으로 인한 영향일 수 있어요."
    assert F.narration_problems(text, has_events=False)                       # '로 인한'·'영향일'도 원인 표현
    assert F.narration_problems(text, has_events=True, context="사건: 버스 무료화")  # 사건이 있어도 근거에 없는 이름
    assert not F.narration_problems(text, has_events=True, context="사건: 코로나19 확산과 사회적 거리두기")
    # 데이터 안내를 풀어 쓴 문장(집계 방식)은 원인 추측이 아님
    assert not F.narration_problems("집계 방식이 바뀐 영향일 수 있어요.", has_events=False)


def test_agent_hides_narration_with_wrong_unit(engine):
    a = JejuAgent(engine, FakeLLM(GOOD_PLAN, "내국인 관광객 카드 소비는 작년보다 20억 원 줄었어요."))
    r = a.ask("2025년 상반기 내국인 관광객 카드 소비 전년 대비")
    assert r.narration_source == "template(검증 실패)"


class RecordingLLM(FakeLLM):
    def chat(self, system, user, json_mode=False, schema=None):
        self.last_user = user
        if json_mode:
            self.plan_user, self.plan_schema = user, schema
        return super().chat(system, user, json_mode, schema)


def test_narration_ignores_events_after_analysis_period(engine):
    """2025년 상반기 분석에 2026년 사건을 원인 후보로 넘기지 않는다(시간 순서가 뒤바뀐 인과 방지)."""
    llm = RecordingLLM(GOOD_PLAN, "내국인 관광객 카드 소비는 작년 같은 기간보다 20.0% 줄었어요.")
    a = JejuAgent(engine, llm)
    r = a.ask("2025년 상반기 내국인 관광객 카드 소비 전년 대비")
    related = llm.last_user.split("[관련 사건]")[1].split("[알아 둘 점]")[0]
    assert all(ev.start[:4] != "2026" or ev.title not in related for ev in r.events)
    assert "- 없음" in related
    assert r.narration_source == "llm" and "작년 같은 기간 2,480억 원" not in r.answer   # 숫자 목록을 반복하지 않음


# ---------- 브리핑 ----------
def test_briefing_and_cross_check(engine):
    items = run_briefing(engine)
    assert len(items) >= 4
    notes = cross_checks(items)
    assert any("엇갈립니다" in n for n in notes)       # 카드 내국인 -20% vs 와이파이 관광 +30%


# ---------- 운영 안정성 ----------
def test_engine_is_safe_with_concurrent_sessions(engine):
    """Streamlit은 접속자마다 다른 스레드에서 실행된다. 동시에 질의해도 오류·결과 섞임이 없어야 한다."""
    from concurrent.futures import ThreadPoolExecutor
    spec = lambda: QuerySpec("card", "compare_yoy", group_by=["user_type"], start="2025-01", end="2025-06")
    base = engine.run(spec()).df["cur"].sum()
    with ThreadPoolExecutor(max_workers=8) as ex:
        sums = list(ex.map(lambda _: engine.run(spec()).df["cur"].sum(), range(32)))
    assert all(abs(s - base) < 1e-6 for s in sums)


def test_ollama_model_must_match_exactly(monkeypatch):
    """'qwen3.5:9b'만 설치돼 있으면 'qwen3.5:4b'는 미연결로 판단해야 한다."""
    import requests

    class R:
        def raise_for_status(self):
            pass

        def json(self):
            return {"models": [{"name": "qwen3.5:9b"}]}

    monkeypatch.setattr(requests, "get", lambda *a, **k: R())
    assert not LLM(LLMConfig(backend="ollama", model="qwen3.5:4b")).available()[0]
    assert LLM(LLMConfig(backend="ollama", model="qwen3.5:9b")).available()[0]


# ---------- 공개 데이터로 다듬은 해석 ----------
def test_ascending_ranking_from_public_cues(engine):
    """spider-ko에서 뽑은 '가장 적은' 표현: 적은 순 순위로 해석하고 결론도 가장 적은 것을 말한다."""
    s = parse("2024년 가장 적게 팔린 메뉴 3개").spec
    assert (s.analysis, s.order, s.top_n) == ("breakdown", "asc", 3)
    r = engine.run(QuerySpec("card", "breakdown", group_by=["user_type"], start="2024-01", end="2024-12", order="asc"))
    assert r.df["value"].is_monotonic_increasing
    assert "가장 적은 것은" in F.headline(r)


def test_group_forms_from_public_cues():
    """'각 연령대', '연령대마다', '요일에 따라'도 '~별'처럼 나눠 보기로 해석한다."""
    assert parse("각 연령대의 카드 소비 비중").spec.group_by == ["age_range"]
    assert parse("연령대마다 카드 소비 2025년 비교").spec.group_by == ["age_range"]
    assert "weekday" in parse("요일에 따라 버스 승차 인원").spec.group_by


def test_weak_clue_blocks_unrelated_questions():
    """공개 데이터의 무관한 질문: 우연히 겹친 단어('학생', '경기')로 분석하지 않는다."""
    from jeju_agent.agent import weak_clue
    from jeju_agent.llm_plan import uncovered_terms
    for q in ("고등학생은 몇 명인가요?", "경기 수를 세어보세요.", "어느 해에 가장 많은 경기가 있었습니까?"):
        p = parse(q)
        assert weak_clue(p, uncovered_terms(q)), q
    for q in ("청소년 버스 승차 추이", "2024년 메뉴별 외식업 매출 상위 10개", "요즘 제주 경기 어때?"):
        p = parse(q)
        assert not weak_clue(p, uncovered_terms(q)), q


def test_display_values():
    assert F.dim_value("route", "202") == "202번" and F.dim_value("route", "우도") == "우도"
    assert F.dim_value("weekday", "수") == "수요일"
    assert F.share_str(0.01) == "0.1% 미만" and F.share_str(12.34) == "12.3%"


# ---------- 보고서·운영 점검 ----------
def test_report_contains_answer_evidence(engine):
    from jeju_agent.report import build_report
    r = JejuAgent(engine, LLM(LLMConfig(backend="none"))).ask("2025년 상반기 내국인 관광객 카드 소비 전년 대비")
    h = build_report(r, [], [])
    assert h.startswith("<!doctype html>") and "-20.0%" in h and "SELECT" in h and "<script" not in h


def test_system_check_reports_each_dataset(engine, tmp_path):
    from jeju_agent import ui
    a = JejuAgent(engine, LLM(LLMConfig(backend="none")))
    html = ui.system_check(engine, a, tmp_path / "missing.duckdb", tmp_path)
    # 정상인 데이터는 'N종' 한 줄로 묶고, DB가 없으면 고칠 방법을 보여 준다
    assert "없음 → setup.bat 실행" in html and f"데이터 {len(DATASETS)}종" in html


def test_single_item_ranking_is_answered_as_one_value(engine):
    """실제 사례: '2019년 1월 외국인 카드 소비'가 '1위 · 전체의 100.0%'와 막대 하나짜리 차트로 나왔다."""
    from jeju_agent import ui
    from jeju_agent.charts import figure
    r = engine.run(QuerySpec("card", "breakdown", group_by=["user_type"], filters={"user_type": ["내국인"]},
                             start="2024-01", end="2024-01"))
    assert len(r.df) == 1
    h, cards = F.headline(r), ui.kpi_cards(r)
    assert "1위" not in h and "100.0%" not in h and "이에요" in h
    assert "1위" not in cards and "전체의" not in cards
    assert figure(r) is None


def test_tidy_turns_formal_endings_into_haeyo():
    """AI가 지침과 달리 '~합니다'로 끝낸 문장(실제 로컬 모델 출력)은 화면의 다른 문장과 같은 해요체로 맞춘다."""
    assert F.tidy("이는 2020년 코로나 확산으로 인한 기저효과를 고려해야 합니다.") == "이는 2020년 코로나 확산으로 인한 기저효과를 고려해야 해요."
    assert F.tidy("작게 잡혔을 가능성이 있습니다. 전체 소비가 아닙니다.") == "작게 잡혔을 가능성이 있어요. 전체 소비가 아니에요."
    assert F.tidy("대표하지는 않을 수 있다는 점입니다.") == "대표하지는 않을 수 있다는 점이에요."
    assert F.tidy("이 데이터는 표본입니다. 외국인(중국 등)입니다.") == "이 데이터는 표본이에요. 외국인(중국 등)이에요."
    assert F.tidy("이미 해요체예요. 19% 줄었어요.") == "이미 해요체예요. 19% 줄었어요."     # 해요체·숫자는 그대로


def test_rank_numbers_skip_unclassified_values_like_the_headline():
    """실제 사례: 결론은 "1위는 구이류"인데 숫자 카드는 "1위 · 기타", 차트는 "1. 기타"로 서로 달랐다.
    미분류 값은 크기순 자리에 두되 번호를 매기지 않아 결론·카드·차트가 같은 1위를 가리키게 한다."""
    from types import SimpleNamespace
    import pandas as pd
    from jeju_agent import ui
    from jeju_agent.charts import figure
    df = pd.DataFrame({"menu": ["기타", "구이류", "주류"], "value": [1154.0, 1083.0, 452.0], "share_pct": [22.1, 20.7, 8.6]})
    r = SimpleNamespace(df=df, total=5220.0, partial_periods=set(), dataset=SimpleNamespace(unit="백만원", key="menu"),
                        spec=QuerySpec("menu", "breakdown", group_by=["menu"], start="2024-01", end="2024-12", top_n=10))
    cards = ui.kpi_cards(r)
    assert "1위 · 구이류" in cards and "2위 · 주류" in cards and "1위 · 기타" not in cards and "구분 안 된 값 · 기타" in cards
    labels = list(figure(r).data[0].y)
    assert "1. 구이류" in labels and "2. 주류" in labels and "기타" in labels and "1. 기타" not in labels


def test_single_segment_comparison_draws_no_chart(engine):
    """실제 사례: '2025년 상반기 외국인 카드 소비 전년 대비'가 숫자 카드와 같은 막대 하나짜리 차트를 그렸다."""
    from jeju_agent.charts import figure
    r = engine.run(QuerySpec("card", "compare_yoy", segment_dim="user_type", segments={"외국인": FOREIGN},
                             start="2025-01", end="2025-06"))
    assert len(r.df) == 1 and figure(r) is None
    assert figure(r, fixed=True) is not None                      # 나란히 놓는 브리핑 카드는 차트 칸 유지


def test_trend_series_color_follows_entity_not_rank(engine):
    """색이 크기 순위로 매겨져 같은 항목이 답마다 다른 색이 되던 것: 항목이 빠져도 남은 항목의 색은 그대로."""
    from jeju_agent.charts import figure
    def colors(values):
        r = engine.run(QuerySpec("card", "trend", group_by=["user_type"], filters={"user_type": values},
                                 start="2024-01", end="2024-12"))
        return {tr.name: tr.line.color for tr in figure(r).data if tr.name}
    all_types = DATASETS["card"].dimensions["user_type"].values
    full, part = colors(all_types), colors(all_types[1:])
    assert part and all(full[n] == c for n, c in part.items())


def test_narration_rejects_ratio_words_not_in_facts():
    """실제 사례: 22.1%인 '기타'를 '전체 매출 중 약 2 분의 1'이라 썼는데 숫자 검증을 비켜 갔다."""
    ctx = "[사실]\n- 기타: 1,154억 원 (전체의 22.1%)"
    assert F.narration_problems("전체 매출 중 약 2 분의 1 을 '기타'가 차지해요.", has_events=True, context=ctx)
    assert F.narration_problems("대부분이 기타예요.", has_events=True, context=ctx)
    assert not F.narration_problems("'기타'가 가장 많아요.", has_events=True, context=ctx)


def test_unit_mismatch_catches_jo_and_cheon_eok():
    """실제 사례: 약 5,222억 원을 '약 5 조 2천억 원'이라 썼다. 5·2는 작은 정수라 숫자 검증을 비켜 갔다."""
    facts = ["기타: 1,154억 원 (전체의 22.1%)"]
    assert F.unit_mismatches("전체 매출은 약 5 조 2천억 원이에요.", facts)
    assert not F.unit_mismatches("기타는 1,154억 원이에요.", facts)
