"""형식 통과를 정답으로 오인하지 않고, 평가 집계의 분모·순위를 보존한다."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

spec = importlib.util.spec_from_file_location("local_bench", Path(__file__).resolve().parents[1] / "scripts/bench_local_llm.py")
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


def test_schema_valid_wrong_filter_is_not_gold_match():
    actual = SimpleNamespace(filters={"menu": ["밥류"]})
    assert bench.gold_fields(actual, {"filters": {"menu": ["면류"]}}) == {"filters": False}


def test_extra_filter_is_not_silently_accepted():
    actual = SimpleNamespace(filters={"menu": ["면류"], "area": ["제주시"]})
    assert not bench.gold_fields(actual, {"filters": {"menu": ["면류"]}})["filters"]


def test_date_comparison_normalizes_day_but_not_month():
    actual = SimpleNamespace(start="2025-01-01", end="2025-06-30")
    assert bench.gold_fields(actual, {"start": "2025-01", "end": "2025-06"}) == {"start": True, "end": True}
    assert not bench.gold_fields(actual, {"end": "2025-07"})["end"]


def test_failure_stays_in_denominator_and_percentile_is_nearest_rank():
    rows = [{"format": "schema", "wall_s": time, "stats": {}, "json_valid": True, "schema_valid": True,
             "gold_match": False, "success": False} for time in (1., 2., 20., 3.)]
    rows.append({"format": "schema", "wall_s": 90., "stats": {"outcome": "error"}})
    result = bench.summarize(rows)["schema"]
    assert result["n"] == 5 and result["schema_valid"] == 4 and result["gold_match"] == 0
    assert result["wall_median_s"] == 3 and result["wall_p95_nearest_rank_s"] == 90


def test_empty_results_are_not_divided_by_zero():
    assert bench.summarize([]) == {}
