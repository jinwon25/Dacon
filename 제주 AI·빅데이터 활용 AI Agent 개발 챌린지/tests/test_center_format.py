"""센터 CSV 공통 형식 정정(공식 Q&A 2026-11-09)과 공개 명세서 연동 테스트.

형식: UTF-8 BOM 없음, 결측 NA, 파티션 컬럼 없음, 모든 값 따옴표, 1개월 단위 파일.
예시 파일은 scripts/make_center_samples.py 가 만든 합성 데이터(samples/center_format)다.
"""
from pathlib import Path

import pytest

from jeju_agent import ui, center_spec, importer
from jeju_agent.agent import JejuAgent
from jeju_agent.llm import LLM, LLMConfig
from jeju_agent.query import Engine

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = sorted((ROOT / "samples" / "center_format").glob("card_week_v02_*.csv"))


def _files():
    return [(f.name, f.read_bytes()) for f in SAMPLES]


@pytest.fixture()
def center(db_path):
    df, enc, notes = importer.read_many(_files())
    prof = importer.profile(df, enc, notes)
    imp = importer.build(prof, importer.default_title(prof, ""), importer.default_measure(prof),
                         importer.guess_unit(importer.default_measure(prof), prof), key="u_cardweek")
    importer.register(imp)
    eng = Engine(db_path, {imp.dataset.table: imp.table})
    yield prof, imp, JejuAgent(eng, LLM(LLMConfig(backend="none")))
    importer.unregister("u_cardweek")


def test_spec_json_built_from_public_spec():
    ds = {d["id"]: d for d in center_spec.datasets()}
    assert len(ds) >= 60 and center_spec.version().startswith("v")
    card = ds["1-08"]
    assert card["export"] == "불가능" and "비씨카드" in card["provider"]
    cols = {c["en"]: c for c in card["columns"]}
    assert cols["use_amt"]["ko"] == "이용금액" and cols["use_amt"]["unit"] == "원" and cols["user_cnt"]["unit"] == "명"


def test_spec_match_picks_the_right_table():
    m = center_spec.match(["base_year_month", "pt_year", "pt_month", "dstrct_se", "bjd", "biz_cd", "biz_nm", "user_type",
                           "tour_type", "week", "age", "sex", "user_cnt", "use_cnt", "use_amt"])
    assert m and m.spec["id"] == "1-12" and m.score == 1.0 and m.restricted
    # 이용자가 일부 컬럼만 골라 받아도 찾는다(명세서에만 있는 컬럼은 missing)
    part = center_spec.match(["base_year_month", "bjd", "biz_nm", "week", "use_cnt"])
    assert part and part.spec["id"] == "1-12"
    assert center_spec.match(["a", "b", "c"]) is None


def test_spec_match_uses_values_for_identical_headers():
    # 컬럼이 똑같은 데이터는 값으로 고른다
    amt = ["base_year_month", "province", "market_type", "user_type", "amount_per_person", "amount_per_case"]
    assert center_spec.match(amt, values="202501 제주도 숙박 내국인관광객").spec["id"] == "1-02"
    assert center_spec.match(amt, values="202501 제주도 숙박 중국인관광객").spec["id"] == "1-05"


def test_read_many_merges_months_and_drops_duplicate_upload():
    files = _files()
    df, enc, notes = importer.read_many(files + [files[0]])          # 같은 파일을 실수로 두 번
    one = importer.read_csv(files[0][1])[0]
    assert len(df) == len(one) * len(files)
    assert any("한 번만" in n for n in notes) and enc == "utf-8-sig"
    assert df["tour_type"].isna().any()                               # NA → 결측
    with pytest.raises(ValueError, match="컬럼 구성"):
        importer.read_many([files[0], ("other.csv", b"base_year_month,x,y\n202501,1,2\n")])


def test_profile_uses_spec_labels_and_skips_partition_and_code_columns(center):
    prof, imp, _ = center
    roles = {c.name: c.role for c in prof.columns}
    labels = {c.name: c.label for c in prof.columns}
    assert prof.time_col == "base_year_month" and prof.time_kind == "yyyymm"
    assert "pt_year" not in roles and "pt_month" not in roles
    assert roles["biz_cd"] == "skip" and roles["biz_nm"] == "dim"
    assert roles["age"] == "dim"                                      # '10','20'… 숫자처럼 보여도 명세서상 문자형 구분값
    assert {roles[m] for m in ("user_cnt", "use_cnt", "use_amt")} == {"measure"}
    assert labels["week"] == "요일구분" and labels["bjd"] == "법정동"
    assert importer.default_title(prof, "x.csv") == "카드 이용 현황(요일별)"
    assert importer.default_measure(prof) == "use_cnt" and importer.guess_unit("use_cnt", prof) == "건"
    assert any("1-12" in n for n in prof.notes)
    ds = imp.dataset
    assert ds.source_class == "center_restricted" and ds.default_exclude == {"week": ["공휴일"]}
    assert any("1-12" in c and "반출 불가" in c for c in ds.caveats)
    assert any("미상" in c for c in ds.caveats)


def test_current_download_format_and_actual_area_header():
    import csv
    raw = SAMPLES[0].read_bytes()
    assert not raw.startswith(bytes([239, 187, 191]))
    assert raw.splitlines()[0].startswith(b'"base_year_month"')
    assert raw.splitlines()[1].startswith(b'"202412",')
    frame, _ = importer.read_csv((ROOT / "samples/center_format/card_area_v02_202501.csv").read_bytes())
    assert list(frame.columns) == ["base_year_month", "dstrct_se", "city", "area_type", "bjd", "biz_cd", "biz_nm",
                                   "user_type", "tour_type", "age", "sex", "user_cnt", "use_cnt", "use_amt"]
    match = center_spec.match(list(frame.columns))
    assert match and match.spec["id"] == "1-08"
    assert len(next(csv.reader(raw.decode("utf-8").splitlines()))) == 13


def test_legacy_partition_columns_remain_tolerated():
    frame, encoding = importer.read_csv(SAMPLES[0].read_bytes())
    frame["pt_year"], frame["pt_month"] = "2024", "12"
    profile = importer.profile(frame, encoding)
    roles = {column.name: column.role for column in profile.columns}
    assert roles["pt_year"] == roles["pt_month"] == "skip"


def test_questions_route_to_imported_center_data(center):
    _, _, agent = center
    r = agent.ask("노형동 한식 음식점업 이용건수 추이")                 # 데이터 이름 없이 값만으로도 가져온 데이터를 고른다
    sp = r.steps[0].result.spec
    assert r.steps[0].result.dataset.key == "u_cardweek"
    assert sp.filters["bjd"] == ["노형동"] and sp.filters["biz_nm"] == ["한식 음식점업"]
    assert "공휴일 제외" in r.answer and "금요일/목요일" not in r.answer
    r = agent.ask("카드 이용 현황(요일별) 월별 추이")                   # 이름 속 '요일별'을 나눠 보기로 읽지 않는다
    assert r.steps[0].result.spec.group_by == []
    r = agent.ask("카드 이용 현황(요일별) 요일별 비중")                 # 명세서 한글명 '요일구분' ↔ '요일별'
    assert r.steps[0].result.spec.group_by == ["week"]
    assert "공휴일" not in set(r.steps[0].result.df["week"])          # 비중의 분모에 겹치는 공휴일을 넣지 않는다
    assert "이중 계산" in " ".join(r.warnings)
    r = agent.ask("카드 이용 현황(요일별) 요일별 순위")                 # 순위는 공휴일도 보여 주되 더하지 말라고 알림
    assert "공휴일" in set(r.steps[0].result.df["week"]) and "이중 계산" in " ".join(r.warnings)
    # 질문에 다른 측정값(금액)을 써도 고른 측정값으로 답하므로 '알아 두세요'에 알린다
    r = agent.ask("2025년 1월 요일별 이용금액 비중")
    assert r.steps[0].result.dataset.key == "u_cardweek"
    tip = " ".join(ui.tips(r.steps[0].result))
    assert "이용금액" in tip and "다시 준비" in tip


def test_recommend_center_dataset_for_plain_question():
    recs = center_spec.recommend("노형동 음식점 카드 매출이 궁금해")
    assert recs and any(r["id"] in ("1-08", "1-12", "1-14", "1-19") for r in recs)
    assert all("export" in r and r["columns"] for r in recs)
    bus = center_spec.recommend("버스 정류장 이용객")
    assert bus and bus[0]["category"] in ("교통", "교통 (10)") or "버스" in bus[0]["title"]
    assert center_spec.recommend("") == []


def test_llm_cannot_move_question_away_from_data_holding_its_values(center, monkeypatch):
    """AI 보정이 질문 속 값(노형동·한식 음식점업)이 없는 탑재 데이터로 바꾸면 규칙 해석(가져온 데이터)을 쓴다."""
    from jeju_agent import agent as agent_mod
    from jeju_agent.query import QuerySpec
    _, _, agent = center
    agent.llm_ok = True
    wrong = [QuerySpec(dataset="card", analysis="share", group_by=["user_type"], start="2018-01", end="2025-06")]
    monkeypatch.setattr(agent, "_plan_with_correction", lambda q, draft, unknown, resp: (wrong, "", False))
    monkeypatch.setattr(agent_mod, "uncovered_terms", lambda q: ["뭔가"])     # AI 보정 단계로 넘어가게
    monkeypatch.setattr(agent, "_narrate", lambda q, steps, notes, caveats: ("", "template", []))
    r = agent.ask("노형동 한식 음식점업 요일별 이용건수 비중")
    assert r.steps[0].result.dataset.key == "u_cardweek" and r.plan_source == "rules(fallback)"
    assert any("규칙 해석을 사용" in t for t in r.trace)
