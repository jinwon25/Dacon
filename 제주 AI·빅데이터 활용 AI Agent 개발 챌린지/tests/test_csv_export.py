"""CSV를 열 때 문자값이 수식이 되는 문제와 수치·원본 보존을 검증한다."""
import csv
import io

import pandas as pd
import pytest

from jeju_agent.csv_export import for_spreadsheet


@pytest.mark.parametrize("payload", [
    '=HYPERLINK("https://example.invalid","열기")',
    "+1+1", "-1+1", "@SUM(1,2)", "\t=1+1", "\r=1+1", "\n=1+1",
    "   =1+1", "\ufeff=1+1", "＝1+1", "＋1+1", "－1+1", "＠SUM(1,2)",
])
def test_formula_like_text_is_exported_with_tab_in_quoted_cell(payload):
    result = for_spreadsheet(pd.DataFrame({"구분": [payload], "값": [12.0]}))
    raw = result.data.decode("utf-8-sig")
    rows = list(csv.reader(io.StringIO(raw)))
    assert rows[1] == ["\t" + payload, "12.0"]
    assert result.text_cells == 1 and '"\t' in raw


def test_numeric_changes_nulls_and_source_frame_are_preserved():
    frame = pd.DataFrame({"구분": ["제주시", '쉼표, 따옴표"와\n줄바꿈', "서귀포시"],
                          "증감률": [-22.3, 2.2, None]})
    original = frame.copy(deep=True)
    exported = for_spreadsheet(frame)
    restored = pd.read_csv(io.BytesIO(exported.data))
    pd.testing.assert_frame_equal(restored, original)
    pd.testing.assert_frame_equal(frame, original)
    assert exported.text_cells == 0


def test_column_headers_are_also_text_protected():
    result = for_spreadsheet(pd.DataFrame({"=1+1": [12], "안전": ["월요일"]}))
    rows = list(csv.reader(io.StringIO(result.data.decode("utf-8-sig"))))
    assert rows[0][0] == "\t=1+1" and result.text_cells == 1
