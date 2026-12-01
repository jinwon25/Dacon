"""데이터 해석에 영향을 주는 정책·사건 지식베이스.

각 항목에는 출처를 남긴다. 분석 기간과 겹치고 관련 데이터가 맞으면 답변의 '해석 참고'로 자동 표시된다.
새 사건은 이 목록에 추가하면 된다(센터 운영자가 코드 수정 없이 늘릴 수 있도록 단순 구조 유지).
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass


@dataclass(frozen=True)
class Event:
    start: str           # YYYY-MM
    end: str | None      # YYYY-MM, 진행 중이면 None
    datasets: tuple[str, ...]
    title: str
    impact: str
    source: str


EVENTS: list[Event] = [
    Event("2020-02", "2022-04", ("card", "wifi", "menu", "bus_route"),
          "코로나19 확산과 사회적 거리두기",
          "관광·외식·대중교통 이용이 크게 흔들린 기간이라, 이 기간을 포함한 비교는 기저효과에 주의해야 합니다.",
          "질병관리청 사회적 거리두기 해제 발표(2022-04-18)"),
    Event("2025-08", None, ("bus", "bus_route"),
          "제주 어린이·청소년 버스 전면 무료화",
          "무료 승차분이 본 집계에서 빠지거나 다른 유형으로 분류되면 청소년·어린이 승차 인원이 실제보다 적게 보일 수 있습니다.",
          "경향신문 2025-07-25, https://www.khan.co.kr/article/202507251353001"),
    Event("2026-05", None, ("card", "wifi"),
          "내국인 관광객 감소세(국내선 좌석 감소·유류할증료 인상 등)",
          "2026년 5월 이후 내국인 관광객이 전년 대비 감소세라는 보도가 있습니다. 본 데이터의 제공 기간 이후라 직접 검증되지는 않습니다.",
          "경향신문 2026-06-08, https://www.khan.co.kr/article/202606081558001/"),
]


def _ym(s: str) -> dt.date:
    y, m = s[:7].split("-")
    return dt.date(int(y), int(m), 1)


def related(dataset: str, start: str, end: str, coverage_end: str | None = None) -> list[Event]:
    """분석 기간과 겹치는 사건, 그리고 데이터 제공 기간 직후의 사건(맥락 정보)을 돌려준다."""
    s, e = _ym(start), _ym(end)
    out = []
    for ev in EVENTS:
        if dataset not in ev.datasets:
            continue
        es = _ym(ev.start)
        ee = _ym(ev.end) if ev.end else dt.date(2100, 1, 1)
        if es <= e and ee >= s:
            out.append(ev)
        elif coverage_end and es > _ym(coverage_end) and e >= _ym(coverage_end):
            out.append(ev)  # 최신 데이터 이후의 사건: '데이터 밖 맥락'으로 안내
    return out


def overlaps(ev: Event, start: str, end: str) -> bool:
    """사건 기간이 분석 기간과 겹치는가. 겹치지 않는 사건(예: 데이터 이후 소식)은 결과의 원인으로 볼 수 없다."""
    s, e = _ym(start), _ym(end)
    es = _ym(ev.start)
    ee = _ym(ev.end) if ev.end else dt.date(2100, 1, 1)
    return es <= e and ee >= s
