"""결과표 내보내기 전 점검: 10 미만 셀과 합계를 통한 역산 위험.

근거: 대회 공식 Q&A Q08(2026-11-02, 운영진 DACONIO)
- 모든 셀이 10 이상이 되도록 상위 범주로 다시 묶는 방식은 범주 처리로 인정된다.
- 합계 등으로 10 미만 값을 역산할 수 있으면 반출이 제한된다.
- 반출은 센터에 신청하고 승인되면 신청자 마이페이지에서 내려받는다. 영리 목적 이용은 제한된다.

이 점검은 '사전 자가 점검'일 뿐 반출 승인이 아니다. 화면과 보고서에 그 사실을 함께 적는다.
공식 답변(2026-11-15, DACON.PSH): 10 미만 기준은 금액에도 적용하고 원 단위 값으로 판단한다.
사칙연산으로 구한 값(차이 등)도 최종 결과값 기준이다. 그래서 금액은 원으로 환산해 점검하고 차이(diff)도 점검한다.
금액 셀은 원본 몇 행이 묶였는지 알 수 없으므로 통과해도 'info'로 두어 외부 AI 전송 기준(pass)에는 넣지 않는다.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from .policy import CENTER_RESTRICTED, PUBLIC_API, PUBLIC_FILE, SOURCE_LABEL, source_class

MIN_CELL = 10
COUNT_UNITS = {"명", "건", "개", "회"}
WON = {"원": 1, "천원": 1e3, "만원": 1e4, "백만원": 1e6, "억원": 1e8}   # 금액 → 원 환산 배수
VALUE_COLS = ("value", "cur", "prev")
DERIVED_COLS = ("share_pct", "change_pct")
NOT_APPROVAL = "이 점검은 반출 승인이 아닙니다. 센터 데이터의 반출은 이용신청·반출 신청과 센터 심사를 거쳐야 합니다."
REGROUP_TIP = ("상위 범주로 묶어 다시 보세요(예: 세부 노선 → 대표 노선, 세부 이용자 유형 → 묶음, 일 → 월). "
               "모든 셀이 10 이상이 되도록 묶는 방식은 범주 처리로 인정됩니다(공식 Q&A).")


@dataclass
class ExportCheck:
    status: str                       # pass | warn | block | info
    source: str                       # 출처 구분 라벨
    small_cells: int = 0
    reasons: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    restricted: bool = False

    @property
    def ok(self) -> bool:
        return self.status in ("pass", "info", "warn") if not self.restricted else self.status == "pass"

    def summary(self) -> str:
        head = {"pass": "반출 전 자가 점검: 10 미만 셀·역산 위험 없음",
                "info": "반출 전 자가 점검: 참고 사항 있음",
                "warn": "반출 전 자가 점검: 주의 필요",
                "block": "반출 전 자가 점검: 이 표는 내보낼 수 없습니다"}[self.status]
        return head


def check(result) -> ExportCheck:
    """QueryResult(또는 df·dataset·total 속성을 가진 객체)를 점검한다."""
    ds, df = result.dataset, result.df
    cls = source_class(ds)
    out = ExportCheck(status="pass", source=SOURCE_LABEL.get(cls, cls), restricted=cls == CENTER_RESTRICTED)
    cols = [c for c in VALUE_COLS if c in df.columns]
    mult = WON.get(ds.unit, 1)
    if ds.unit not in COUNT_UNITS and ds.unit not in WON:
        out.status = "info"
        out.notes.append(f"측정값 단위({ds.unit})가 인원·건수·금액이 아니라 10 미만 기준을 직접 적용하지 못했습니다. "
                         "센터 데이터라면 기준을 센터에 확인하세요.")
    else:
        vals = pd.concat([pd.to_numeric(df[c], errors="coerce") for c in cols]) * mult if cols else pd.Series(dtype=float)
        if not cols or df.empty or vals.empty:
            out.reasons.append("점검할 인원·건수 결과가 없어 기준 충족을 확인할 수 없습니다")
        elif vals.isna().any() or (~vals.between(0, float("inf"), inclusive="left")).any():
            out.reasons.append("인원·건수에 결측·숫자가 아닌 값·음수 또는 무한대가 있어 기준 충족을 확인할 수 없습니다")
        small = int(((vals >= 0) & (vals < MIN_CELL)).sum())
        if "diff" in df.columns:    # 차이도 최종 결과값이므로 절댓값 10 미만이면 해당(공식 답변 11-15)
            d = pd.to_numeric(df["diff"], errors="coerce").abs() * mult
            small += int((d < MIN_CELL).sum())
        if small:
            out.small_cells = small
            out.reasons.append(f"10 미만 셀 {small}개({'원' if ds.unit in WON else ds.unit} 기준, 차이 포함)")
        # 상위 N개만 보여 줄 때: 전체 합계 - 보이는 합 = 나머지. 나머지가 1~9면 숨긴 값이 역산된다.
        total = getattr(result, "total", None)
        if total is not None and "value" in df.columns:
            rest = float(total) - float(pd.to_numeric(df["value"], errors="coerce").sum())
            if 0 < rest * mult < MIN_CELL:
                out.reasons.append(f"전체 합계에서 표의 합을 빼면 나머지가 {rest:,.0f}{ds.unit}로, 숨은 항목 값이 역산됩니다")
        if out.reasons:
            out.status = "block" if cls == CENTER_RESTRICTED else "warn"
            out.notes.append(REGROUP_TIP)
        elif ds.unit in WON:
            out.status = "info"
            out.notes.append("금액은 원 단위로 환산해 10 미만 여부를 점검했습니다. 한 칸에 원본 한 행만 묶였는지는 "
                             "알 수 없어 센터 심사에서 판단됩니다(공식 답변 2026-11-15).")
    if cls == CENTER_RESTRICTED and any(c in df.columns for c in DERIVED_COLS):
        out.notes.append("비율·증감률도 원자료의 작은 값이 유추되지 않아야 합니다. 바탕 값이 모두 10 이상인지 함께 보세요.")
    if cls in (PUBLIC_API, PUBLIC_FILE):
        out.notes.append("제주데이터허브 공개 데이터 결과입니다. 각 데이터의 이용조건을 따르고 출처를 표기하세요.")
    else:
        out.notes.append("센터 데이터는 출처 표기 후 외부 활용이 가능하나 영리 목적 이용은 제한되며, "
                         "판매·출판은 센터와 사전 협의가 필요합니다(공식 Q&A).")
    out.notes.append(NOT_APPROVAL)
    return out


def report_allowed(response) -> bool:
    """보고서의 결론·카드·문장도 값이므로, 하나라도 제한 결과가 걸리면 전체 저장을 막는다."""
    return all(check(step.result).ok for step in response.steps)
