"""'제주 관광·생활 경기 브리핑': 여러 필수 데이터를 한 번에 진단하는 프리셋 분석.

비전문가가 질문을 떠올리지 않아도 버튼 하나로 최신 흐름을 볼 수 있게 한다.
각 데이터의 마지막 월을 기준으로 최근 6개월(버스·와이파이는 데이터 기간에 맞춤)을 전년 동기와 비교한다.
"""
from __future__ import annotations

from dataclasses import dataclass

from . import facts as F
from .query import Engine, QueryResult, QuerySpec
from .semantic import FOREIGN


@dataclass
class BriefItem:
    title: str
    question: str
    result: QueryResult
    facts: list[str]


BRIEF_SPECS = [
    ("누가 제주에서 덜 쓰고, 누가 더 쓰나?",
     "최근 6개월 이용자 유형별 카드 이용금액 전년 대비",
     QuerySpec("card", "compare_yoy", segment_dim="user_type", start="-6m",
               segments={"제주도민": ["제주도민"], "내국인 관광객": ["내국인"], "외국인": FOREIGN, "법인": ["법인"]})),
    ("국적별 외국인 카드 소비는 어떻게 달라졌나?",
     "최근 6개월 외국인 국적별 카드 이용금액 전년 대비",
     QuerySpec("card", "compare_yoy", group_by=["user_type"], filters={"user_type": FOREIGN}, start="-6m")),
    ("어느 시간대 소비가 줄었나?",
     "최근 6개월 시간대별 카드 이용금액 전년 대비",
     QuerySpec("card", "compare_yoy", group_by=["time_type"], start="-6m")),
    ("공공 와이파이로 본 방문 형태 변화",
     "최근 6개월 방문 형태별 와이파이 이용자 수 전년 대비",
     QuerySpec("wifi", "compare_yoy", group_by=["visit_type"], start="-6m",
               filters={"visit_type": ["관광", "거주", "업무", "국제회의 및 인센티브 투어"]})),
    ("도민의 발, 버스 이용 변화",
     "최근 6개월 이용자 유형별 버스 승차 인원 전년 대비",
     QuerySpec("bus", "compare_yoy", segment_dim="user_type", start="-6m",
               segments={"일반": ["일반"], "청소년·어린이": ["청소년", "어린이"], "경로": ["경로"]})),
    ("외식 메뉴별 매출 변화",
     "최근 6개월 메뉴별 외식업 매출 전년 대비(상위 8)",
     QuerySpec("menu", "compare_yoy", group_by=["menu"], start="-6m", top_n=8)),
]


def _change(item: BriefItem, label: str) -> float | None:
    df = item.result.df
    col = "segment" if "segment" in df.columns else next((c for c in df.columns if c not in
                                                           ("cur", "prev", "diff", "change_pct")), None)
    if col is None:
        return None
    row = df[df[col] == label]
    if row.empty or row["change_pct"].isna().all():
        return None
    return float(row["change_pct"].iloc[0])


def cross_check_cards(items: list[BriefItem]) -> list[dict]:
    """서로 다른 데이터의 지표 방향을 비교해, 엇갈리면 화면 카드용 정보를 만든다.
    반환: [{title, a:(이름, 증감률, 기간), b:(이름, 증감률, 기간), verdict, checks:[확인할 점]}]"""
    by = {it.result.dataset.key + ":" + it.title: it for it in items}
    card = next((v for k, v in by.items() if k.startswith("card:누가")), None)
    wifi = next((v for k, v in by.items() if k.startswith("wifi:")), None)
    bus = next((v for k, v in by.items() if k.startswith("bus:")), None)
    out = []
    if card and wifi:
        c, w = _change(card, "내국인 관광객"), _change(wifi, "관광")
        if c is not None and w is not None and (c < 0) != (w < 0):
            cp = F.period_ko(card.result.spec.start, card.result.spec.end)
            wp = F.period_ko(wifi.result.spec.start, wifi.result.spec.end)
            out.append({
                "title": "관광객, 늘었을까 줄었을까? 데이터마다 말이 달라요",
                "a": ("카드 데이터: 내국인 관광객 소비", c, cp),
                "b": ("공공 와이파이: '관광' 이용자", w, wp),
                "verdict": "한 지표만 보고 '관광객이 늘었다/줄었다'고 단정하기 어려워요.",
                "checks": [f"두 데이터의 비교 기간이 달라요(카드 {cp}, 와이파이 {wp}).",
                           "와이파이 기기(AP)가 늘거나 접속 방식이 바뀌면 이용자 수가 늘어 보일 수 있어요.",
                           "카드 데이터는 일부 카드사 결제만 모은 숫자예요."],
                "text": (f"지표 방향이 엇갈립니다: 카드 기준 내국인 관광객 소비는 {c:+.1f}%인데, 와이파이 '관광' 이용자는 {w:+.1f}%입니다. "
                         f"비교 기간도 다릅니다(카드 {card.result.spec.start[:7]}~{card.result.spec.end[:7]}, "
                         f"와이파이 {wifi.result.spec.start[:7]}~{wifi.result.spec.end[:7]}). "
                         "와이파이 AP 증설·접속 방식 변화, 카드 표본 변화 같은 측정 요인을 먼저 확인해야 하며, "
                         "한 지표만으로 '관광객이 늘었다/줄었다'고 단정하기 어렵습니다."),
            })
    if bus:
        y = _change(bus, "청소년·어린이")
        g = _change(bus, "일반")
        if y is not None and g is not None and y < -20 and y < g - 15:
            bp = F.period_ko(bus.result.spec.start, bus.result.spec.end)
            out.append({
                "title": "청소년·어린이 버스 승차만 유독 크게 줄었어요",
                "a": ("버스: 청소년·어린이 승차", y, bp),
                "b": ("버스: 일반 승차", g, bp),
                "verdict": "실제로 덜 탄 것인지, 집계 방식이 바뀐 것인지 함께 확인해야 해요.",
                "checks": ["요금 정책(무료화 등)으로 교통카드를 찍지 않거나 다른 유형으로 집계됐을 수 있어요.",
                           "같은 기간 일반 승차는 크게 줄지 않았어요."],
                "text": (f"버스 청소년·어린이 승차가 {y:+.1f}%로 일반({g:+.1f}%)보다 훨씬 크게 줄었습니다. "
                         "실제 이용 감소 외에 요금 정책(무료화 등)으로 교통카드 태그·집계 방식이 바뀌었을 가능성을 함께 확인해야 합니다."),
            })
    return out


def cross_checks(items: list[BriefItem]) -> list[str]:
    """교차 검증 결과를 문장으로(설명·기록용)."""
    return [c["text"] for c in cross_check_cards(items)]


def run_briefing(engine: Engine) -> list[BriefItem]:
    items = []
    for title, q, spec in BRIEF_SPECS:
        spec = QuerySpec(**spec.to_dict())  # 원본 보호
        try:
            r = engine.run(spec)
        except ValueError:
            continue
        items.append(BriefItem(title, q, r, F.extract(r)))
    return items
