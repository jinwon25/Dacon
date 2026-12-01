"""내 데이터 가져오기: 센터식 CSV(영문 컬럼·UTF-8·월 단위) → 자동 사전 → 기존 Agent 흐름으로 분석."""
import itertools

import pandas as pd
import pytest

from jeju_agent import importer, policy
from jeju_agent.agent import JejuAgent
from jeju_agent.export_check import check
from jeju_agent.llm import LLM, LLMConfig
from jeju_agent.query import Engine, QuerySpec
from jeju_agent.semantic import DATASETS


def _center_csv(encoding="utf-8") -> bytes:
    rows = []
    for ym, sgg, user, day in itertools.product(["202401", "202402", "202403", "202501", "202502", "202503"],
                                                ["제주시", "서귀포시"], ["제주도민", "내국인", "외국인"],
                                                ["월", "토", "공휴일"]):
        base = {"제주도민": 1000, "내국인": 600, "외국인": 50}[user] * (1.1 if ym.startswith("2025") else 1.0)
        cnt = 5 if (user == "외국인" and sgg == "서귀포시" and day == "공휴일") else int(base / 10)
        rows.append({"base_year_month": ym, "sgg_nm": sgg, "user_se": user, "day_se": day,
                     "card_use_amt": base, "card_use_cnt": cnt, "avg_use_amt": round(base / max(cnt, 1), 1)})
    return pd.DataFrame(rows).to_csv(index=False).encode(encoding)


@pytest.fixture()
def imported(db_path):
    df, enc = importer.read_csv(_center_csv())
    prof = importer.profile(df, enc)
    imp = importer.build(prof, "카드 이용 현황 v02", "card_use_cnt", "건", key="u_card_v02")
    importer.register(imp)
    yield imp, prof, Engine(db_path, {imp.dataset.table: imp.table})
    importer.unregister(imp.dataset.key)


def test_profile_detects_roles_and_korean_labels():
    df, enc = importer.read_csv(_center_csv())
    prof = importer.profile(df, enc)
    roles = {c.name: c.role for c in prof.columns}
    assert prof.time_col == "base_year_month" and prof.time_kind == "yyyymm"
    assert roles["card_use_amt"] == "measure" and roles["card_use_cnt"] == "measure"
    assert roles["avg_use_amt"] == "skip"                      # 평균은 더하면 틀리므로 제외
    assert roles["sgg_nm"] == roles["user_se"] == roles["day_se"] == "dim"
    labels = {c.name: c.label for c in prof.columns}
    assert labels["sgg_nm"] == "시군구" and labels["user_se"] == "이용자 구분" and labels["day_se"] == "요일 구분"
    assert importer.korean_label("base_year_month") == "기준 연월"


def test_cp949_csv_is_readable():
    df, enc = importer.read_csv(_center_csv("cp949"))
    assert enc == "cp949" and "제주시" in set(df["sgg_nm"])


def test_build_caveats_holiday_double_count_and_defaults(imported):
    imp, _, _ = imported
    ds = imp.dataset
    assert ds.source_class == policy.CENTER_RESTRICTED       # 가져온 데이터는 기본이 '센터 내 제한'
    assert ds.default_exclude == {"day_se": ["공휴일"]} and any("공휴일" in c for c in ds.caveats)
    assert any("빠진 달" in c for c in ds.caveats)              # 2024-04 ~ 2024-12 없음
    assert ds.time_grain == "month" and ds.unit == "건"


def test_engine_runs_on_imported_and_base_tables(imported):
    imp, _, eng = imported
    r = eng.run(QuerySpec(dataset="u_card_v02", analysis="compare_yoy", group_by=["user_se"], start="2025-01", end="2025-03"))
    cur = r.df.set_index("user_se")["cur"]
    assert cur["제주도민"] == pytest.approx(110 * 3 * 2 * 2)   # 연월 3 × 시군구 2 × 요일 2(공휴일은 이중 계산 방지로 제외)
    assert any("이중 계산" in w for w in r.warnings)
    hol = eng.run(QuerySpec(dataset="u_card_v02", analysis="breakdown", group_by=["day_se"], start="2025-01", end="2025-03"))
    assert "공휴일" in set(hol.df["day_se"]) and any("이중 계산" in w for w in hol.warnings)   # 나눠 볼 때는 보여 주되 경고
    assert eng.run(QuerySpec(dataset="card", analysis="trend", start="2025-01", end="2025-03")).df["value"].sum() > 0
    with pytest.raises(Exception):
        eng.run_sql("SELECT * FROM read_csv('README.md')")


def test_agent_answers_question_about_imported_data(imported):
    imp, _, eng = imported
    agent = JejuAgent(eng, LLM(LLMConfig(backend="none")))
    resp = agent.ask("2025년 카드 이용 현황 v02 이용자 구분별 비중")
    assert resp.steps and resp.steps[0].result.dataset.key == "u_card_v02"
    assert resp.steps[0].result.spec.group_by == ["user_se"]
    # 기존 데이터 질문은 가로채지 않는다
    assert agent.ask("청소년 버스 승차 추이").steps[0].result.dataset.key == "bus"


def test_imported_small_cells_block_export(imported):
    imp, _, eng = imported
    r = eng.run(QuerySpec(dataset="u_card_v02", analysis="breakdown", group_by=["user_se", "day_se"],
                          filters={"sgg_nm": ["서귀포시"]}, start="2025-01", end="2025-01"))
    chk = check(r)
    assert chk.status == "block" and chk.small_cells >= 1     # 제한 데이터 + 10 미만 → 내려받기 차단


def test_example_questions_are_parsed_to_imported_dataset(imported):
    imp, _, eng = imported
    agent = JejuAgent(eng, LLM(LLMConfig(backend="none")))
    for q in importer.example_questions(imp.dataset, 2025):
        resp = agent.ask(q)
        assert resp.steps, (q, resp.answer)
        assert resp.steps[0].result.dataset.key == "u_card_v02", q


def test_unregister_removes_dataset(db_path):
    df, enc = importer.read_csv(_center_csv())
    imp = importer.build(importer.profile(df, enc), "임시 데이터", None, "", key="u_tmp")
    importer.register(imp)
    assert "u_tmp" in DATASETS and imp.dataset.measure_label == "행 수"
    importer.unregister("u_tmp")
    assert "u_tmp" not in DATASETS


def test_imported_values_win_over_overlapping_public_keywords():
    """실제 사례: 가져온 CSV의 '애월읍 음식점 매출'을 물었는데 공개 외식 데이터가 골라졌다.
    공개 데이터의 '음식'·'음식점'이 두 번 세어졌고, 가져온 측정값 '매출금액'은 '매출'로 묻는 질문에 맞지 않았다."""
    from jeju_agent.rules import pick_dataset
    rows = [{"기준년월": ym, "읍면동": d, "업종": u, "매출금액": 1000, "건수": 10}
            for ym in ["202501", "202502"] for d in ["애월읍", "노형동"] for u in ["음식점", "숙박"]]
    df, enc = importer.read_csv(pd.DataFrame(rows).to_csv(index=False).encode("utf-8"))
    prof = importer.profile(df, enc)
    imp = importer.build(prof, "업종별 현황 v01", importer.default_measure(prof), "원", key="u_route")
    importer.register(imp)
    try:
        assert pick_dataset("애월읍 음식점 매출 추이")[0].key == "u_route"
        assert pick_dataset("카드 매출 추이")[0].key == "card"              # 측정값 줄기만으로 공개 데이터를 가로채지 않음
        assert pick_dataset("2024년 메뉴별 외식업 매출 상위 10개")[0].key == "menu"
    finally:
        importer.unregister("u_route")


def test_guess_unit_reads_korean_column_names():
    """공개 CSV처럼 한글 컬럼이면 단위가 비어 '1,250,000'처럼 단위 없는 답이 나왔다. '인원'의 '원'은 금액이 아님."""
    g = importer.guess_unit
    assert (g("매출금액"), g("건수"), g("이용자수"), g("승차인원"), g("이용금액(원)")) == ("원", "건", "명", "명", "원")
    assert g("평균기온") == "" and g("읍면동") == ""
