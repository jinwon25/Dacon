"""스프레드시트에서 열 결과표 CSV. 수식으로 오인할 문자열을 텍스트로 저장한다.

참고: OWASP CSV Injection의 Excel용 탭 접두어·따옴표 처리,
raphaelm/defusedcsv의 숫자와 문자열을 구분하는 설계. 외부 코드를 복사하지 않았다.
CSV를 다시 저장·변환하는 모든 프로그램에서의 안전을 보장하지는 않는다.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
import unicodedata

import pandas as pd


@dataclass(frozen=True)
class CSVExport:
    data: bytes
    text_cells: int


def for_spreadsheet(frame: pd.DataFrame) -> CSVExport:
    """문자열·헤더만 처리하고 분석 원본·실제 숫자·결측값은 유지한다."""
    count = 0

    def as_text(value):
        nonlocal count
        if not isinstance(value, str) or not value:
            return value
        # 원문을 바꾸지 않고 전각 문자·공백 뒤의 시작 문자만 검사한다.
        probe = unicodedata.normalize("NFKC", value).lstrip(" \t\r\n\v\f\ufeff")
        if value[0] in "\t\r\n" or (probe and probe[0] in "=+-@|%"):
            count += 1
            return "\t" + value
        return value

    safe = frame.map(as_text)
    safe.columns = [as_text(column) for column in frame.columns]
    data = safe.to_csv(index=False, quoting=csv.QUOTE_ALL).encode("utf-8-sig")
    return CSVExport(data, count)
