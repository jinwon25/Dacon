"""합성 CSV로 SQL 경계와 가져오기 과정의 수치 보존을 확인한다."""
import pandas as pd
import pytest

from jeju_agent import importer
from jeju_agent.agent import JejuAgent
from jeju_agent.llm import LLM, LLMConfig
from jeju_agent.query import QuerySpec
from jeju_agent.rules import parse
from jeju_agent.semantic import DATASETS
from jeju_agent.workspace import Workspace


@pytest.fixture()
def workspace():
    current = Workspace()
    token = current.activate()
    try:
        yield current
    finally:
        current.clear()
        DATASETS.reset(token)


@pytest.mark.parametrize("column", [
    "user type", "group", 'user"type',
    "1; DROP TABLE u_safe; SELECT 99 AS value, ? AS a, ? AS b --",
])
def test_csv_dimension_names_are_data_in_every_query_path(db_path, workspace, column):
    frame = pd.DataFrame({"base_year_month": ["202401", "202402", "202501", "202502"],
                          column: ["A", "B", "A", "B"], "count": [10, 20, 30, 40]})
    imp = importer.build(importer.profile(frame), "안전 시험", "count", "건", key="u_safe")
    imp.dataset.dimensions[column].values = []  # 값이 많은 차원과 같은 distinct 조회 경로도 검사한다.
    workspace.put(imp)
    engine = workspace.engine(db_path)
    assert engine.distinct("u_safe", column) == ["A", "B"]

    trend = engine.run(QuerySpec("u_safe", group_by=[column], filters={column: ["A"]}, time_grain="year"))
    assert trend.df["value"].tolist() == [10, 30]
    for analysis in ("breakdown", "share"):
        result = engine.run(QuerySpec("u_safe", analysis, group_by=[column]))
        assert result.df.set_index(column)["value"].to_dict() == {"A": 40, "B": 60}
        assert result.total == 100
    yoy = engine.run(QuerySpec("u_safe", "compare_yoy", group_by=[column], start="2025", end="2025"))
    assert yoy.df.set_index(column)["change_pct"].to_dict() == {"A": 200, "B": 100}
    grouped = engine.run(QuerySpec("u_safe", segment_dim=column, segments={"묶음": ["A", "B"]}))
    assert grouped.df["value"].sum() == 100
    assert engine.con.execute("SELECT count(*) FROM memory.main.u_safe").fetchone()[0] == 4


@pytest.mark.parametrize("column", ["_period", "_PERIOD", "_value", "value", "period", "cur", "segment"])
def test_dimension_names_cannot_overwrite_internal_or_result_columns(column):
    frame = pd.DataFrame({"base_year_month": ["202501", "202502"], column: ["A", "B"], "count": [10, 20]})
    with pytest.raises(ValueError, match="내부 이름과 겹칩니다"):
        importer.build(importer.profile(frame), "충돌 시험", "count", "건")


@pytest.mark.parametrize("column,value,total", [("count", 100, 200), ("count", 0, 0), ("amount", 7.5, 15)])
def test_constant_measure_values_are_summed_instead_of_counting_rows(column, value, total):
    frame = pd.DataFrame({"base_year_month": ["202501", "202502"], column: [value, value]})
    profile = importer.profile(frame)
    assert importer.default_measure(profile) == column
    imp = importer.build(profile, "상수 시험", importer.default_measure(profile), "건")
    assert imp.table["_value"].sum() == total


def test_constant_ids_and_non_additive_values_are_still_excluded():
    frame = pd.DataFrame({"base_year_month": ["202501", "202502"], "store_id": [123, 123],
                          "avg_amount": [100, 100], "use_rate": [0.5, 0.5], "count": [100, 100]})
    roles = {col.name: col.role for col in importer.profile(frame).columns}
    assert {roles[key] for key in ("store_id", "avg_amount", "use_rate")} == {"skip"}
    assert roles["count"] == "measure"


def test_original_measure_named_value_is_allowed():
    frame = pd.DataFrame({"base_year_month": ["202501", "202502"], "value": [100, 200]})
    imp = importer.build(importer.profile(frame), "값 시험", "value", "건")
    assert imp.table["_value"].sum() == 300


def test_only_repeated_files_are_deduplicated_and_observations_are_preserved():
    january = b"base_year_month,event,count\n202501,A,10\n202501,A,10\n"
    february = b"base_year_month,event,count\n202502,A,10\n202502,A,10\n"
    frame, _, notes = importer.read_many([("January.csv", january), ("February.csv", february),
                                         ("January-copy.csv", january)])
    assert len(frame) == 4
    assert pd.to_numeric(frame["count"]).sum() == 40
    assert any("한 번만" in note for note in notes)


def test_all_invalid_calendar_dates_are_rejected_before_registration():
    frame = pd.DataFrame({"base_date": ["20250231", "20250230"], "count": [10, 20]})
    profile = importer.profile(frame)
    assert profile.time_kind == "yyyymmdd"
    with pytest.raises(ValueError, match="분석할 수 있는 날짜가 없습니다"):
        importer.build(profile, "날짜 시험", "count", "건")


def test_valid_rows_survive_invalid_dates_with_the_existing_warning():
    frame = pd.DataFrame({"base_date": ["20250101", "20250230"], "count": [10, 20]})
    imp = importer.build(importer.profile(frame), "날짜 시험", "count", "건")
    assert len(imp.table) == 1 and imp.table["_value"].sum() == 10
    assert imp.summary["excluded_rows"] == 1
    assert any("기간 값을 읽지 못한 1행" in note for note in imp.dataset.caveats)


def test_no_dimension_upload_examples_include_working_overall_year_comparison(db_path, workspace):
    frame = pd.DataFrame({"base_year_month": ["202401", "202501"], "count": [100, 120]})
    imp = importer.build(importer.profile(frame), "센터 집계 시험", "count", "건", key="u_overall")
    workspace.put(imp)
    agent = JejuAgent(workspace.engine(db_path), LLM(LLMConfig(backend="none")))
    for question in importer.example_questions(imp.dataset, 2025):
        assert parse(question).spec.group_by == []
        response = agent.ask(question)
        assert response.steps and not response.error
        result = response.steps[0].result
        assert result.dataset.key == "u_overall"
        if result.spec.analysis == "compare_yoy":
            assert result.df["cur"].tolist() == [120]
            assert result.df["prev"].tolist() == [100]
            assert result.df["change_pct"].tolist() == [20]


@pytest.mark.parametrize("analysis,question", [("breakdown", "센터 집계 시험 순위"), ("share", "센터 집계 시험 비중")])
def test_no_dimension_upload_ranking_and_share_return_an_explanation(db_path, workspace, analysis, question):
    frame = pd.DataFrame({"base_year_month": ["202401", "202501"], "count": [100, 120]})
    imp = importer.build(importer.profile(frame), "센터 집계 시험", "count", "건", key="u_overall")
    workspace.put(imp)
    engine = workspace.engine(db_path)
    with pytest.raises(ValueError, match="구분 컬럼이 없어"):
        engine.run(QuerySpec("u_overall", analysis))
    response = JejuAgent(engine, LLM(LLMConfig(backend="none"))).ask(question)
    assert not response.steps
    assert "구분 컬럼이 없어" in response.answer
    assert "월별 추이" in response.answer
