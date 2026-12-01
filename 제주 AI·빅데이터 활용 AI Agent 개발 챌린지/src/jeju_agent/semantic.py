"""의미 계층(Semantic Layer): 데이터·컬럼·값의 뜻과 단위, 동의어, 해석 시 주의점을 정의한다.

소형 로컬 LLM은 자유 SQL 작성에 약하다. 그래서 LLM은 이 사전 안에서 '무엇을 볼지'만 고르고,
SQL은 코드가 결정적으로 만든다. 규칙 기반 모드도 같은 사전을 쓴다.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from collections.abc import MutableMapping, Iterator
from contextvars import ContextVar
from copy import deepcopy


@dataclass
class Dimension:
    column: str
    label: str
    values: list[str] = field(default_factory=list)
    synonyms: dict[str, list[str]] = field(default_factory=dict)  # 사용자 표현 -> 실제 값 목록


@dataclass
class Dataset:
    key: str
    table: str
    title: str
    hub_id: int
    description: str
    time_column: str
    time_grain: str  # "month" | "day"
    measure: str
    measure_label: str
    unit: str
    dimensions: dict[str, Dimension]
    keywords: list[str]
    caveats: list[str]
    provider: str = "제주빅데이터센터 (제주데이터허브 제공)"
    # 출처 구분(policy.py): public_api | public_file | center_restricted. 외부 LLM 전송·반출 점검 기준이 된다.
    source_class: str = "public_api"
    # 합계에서 기본으로 뺄 값 {차원 키: [값]}. 예: 공휴일 행이 요일 행과 겹치는 데이터(공식 Q&A Q07)
    default_exclude: dict[str, list[str]] = field(default_factory=dict)

    @property
    def source_url(self) -> str:
        return f"https://jejudatahub.net/data/view/data/{self.hub_id}"


FOREIGN = ["중국", "일본", "동남아", "기타외국"]

_BASE_DATASETS: dict[str, Dataset] = {
    "card": Dataset(
        key="card", table="card_spend", hub_id=502,
        title="시간대별 카드 이용금액 현황",
        description="제주 내 카드 이용금액을 월·시간대·이용자 유형·연령대별로 집계한 데이터",
        time_column="ym", time_grain="month",
        measure="amount", measure_label="카드 이용금액", unit="백만원",
        dimensions={
            "user_type": Dimension("user_type", "이용자 유형",
                                   ["제주도민", "내국인", "법인", "중국", "일본", "동남아", "기타외국"],
                                   {"외국인": FOREIGN, "외국인 관광객": FOREIGN, "해외": FOREIGN,
                                    "도민": ["제주도민"], "주민": ["제주도민"],
                                    "내국인 관광객": ["내국인"], "관광객": ["내국인"] + FOREIGN,
                                    "중국인": ["중국"], "일본인": ["일본"], "기업": ["법인"]}),
            "time_type": Dimension("time_type", "시간대", ["오전", "점심", "오후", "저녁", "밤"]),
            "age_range": Dimension("age_range", "연령대",
                                   ["10대", "20대", "30대", "40대", "50대", "60대", "70대 이상", "알수없음"],
                                   {"청년": ["20대", "30대"], "노년": ["60대", "70대 이상"],
                                    "고령": ["60대", "70대 이상"], "중장년": ["40대", "50대"]}),
        },
        # '경기' 단독은 스포츠 경기와 헷갈려(공개 질문 1,734개 중 7건 오인) 경제 의미가 분명한 묶음 표현만 쓴다
        keywords=["카드", "소비", "지출", "이용금액", "결제", "씀씀이", "제주 경기", "지역 경기", "경기 상황", "경기가 어"],
        caveats=[
            "특정 카드사(들)의 결제 기준 집계로, 제주 전체 소비를 대표하지 않을 수 있습니다.",
            "'내국인'은 제주도민이 아닌 국내 거주자(주로 관광객), '법인'은 법인카드 이용분입니다.",
            "외국인 금액은 현금·해외 간편결제가 빠져 실제보다 작게 잡힐 수 있습니다.",
        ],
    ),
    "wifi": Dataset(
        key="wifi", table="wifi_users", hub_id=1049,
        title="방문 형태별 와이파이 이용자 수 정보",
        description="제주 공공 와이파이 이용자 수를 월·방문 형태(관광·거주·업무 등)별로 집계한 데이터",
        time_column="ym", time_grain="month",
        measure="users", measure_label="와이파이 이용자 수", unit="명",
        dimensions={
            "visit_type": Dimension("visit_type", "방문 형태",
                                    ["관광", "거주", "업무", "국제회의 및 인센티브 투어", "기타", "미상"],
                                    {"관광객": ["관광"], "주민": ["거주"], "도민": ["거주"],
                                     "출장": ["업무"], "비즈니스": ["업무"],
                                     "마이스": ["국제회의 및 인센티브 투어"], "MICE": ["국제회의 및 인센티브 투어"]}),
        },
        keywords=["와이파이", "wifi", "방문", "방문객", "유동", "체류"],
        caveats=[
            "공공 와이파이 접속 기준이라 방문객 수 자체가 아니며, AP 증설·접속 방식 변화에 영향을 받습니다.",
            "'미상'은 원본의 NULL 값(방문 형태 미분류)입니다.",
        ],
    ),
    "menu": Dataset(
        key="menu", table="menu_sales", hub_id=495,
        title="메뉴별 외식업 매출액",
        description="제주 외식업 매출액을 월·메뉴 분류별로 집계한 데이터",
        time_column="ym", time_grain="month",
        measure="amount", measure_label="외식업 매출액", unit="백만원",
        dimensions={
            "menu": Dimension("menu", "메뉴 분류", [
                "과일/샐러드류", "구이류", "국/탕/찌개/전골류", "기타", "김치류", "냉채/무침류", "데침/삶음류",
                "떡류", "만두류", "면류", "묵류", "밥류", "볶음류", "빙과류", "빵/과자류", "음료류",
                "장/장아찌류", "적/꼬치류", "전/부침류", "조림류", "주류", "죽류", "찜류", "추가/사리",
                "튀김류", "회류"], {"고기": ["구이류"], "회": ["회류"], "술": ["주류"],
                                                     "커피": ["음료류"], "디저트": ["빵/과자류", "빙과류"],
                                                     "국밥": ["국/탕/찌개/전골류"], "국수": ["면류"]}),
        },
        keywords=["외식", "음식", "메뉴", "식당", "음식점", "요식", "먹거리", "매출"],
        caveats=["표본 가맹점 기준 매출로 추정되며 제주 전체 외식업 매출과 다를 수 있습니다."],
    ),
    "bus": Dataset(
        key="bus", table="bus_hourly", hub_id=512,
        title="일별 시간대별 버스 승차 인원 수 현황",
        description="제주 버스 승차 인원을 일·요일·시간대·이용자 유형별로 집계한 데이터",
        time_column="date", time_grain="day",
        measure="riders", measure_label="버스 승차 인원", unit="명",
        dimensions={
            "hour_band": Dimension("hour_band", "시간대",
                                   ["01시-06시", "07시-09시", "10시-12시", "13시-15시", "16시-18시", "19시-21시", "22시-24시"],
                                   {"출근": ["07시-09시"], "아침": ["07시-09시"], "퇴근": ["16시-18시"],
                                    "저녁": ["19시-21시"], "심야": ["22시-24시", "01시-06시"], "점심": ["10시-12시", "13시-15시"]}),
            "weekday": Dimension("weekday", "요일", ["월", "화", "수", "목", "금", "토", "일"],
                                 {"주말": ["토", "일"], "평일": ["월", "화", "수", "목", "금"]}),
            "user_type": Dimension("user_type", "이용자 유형",
                                   ["일반", "청소년", "어린이", "경로", "장애 일반", "장애 동반", "유공 일반", "유공 동반", "기타"],
                                   {"어르신": ["경로"], "노인": ["경로"], "학생": ["청소년", "어린이"],
                                    "장애인": ["장애 일반", "장애 동반"]}),
        },
        keywords=["버스", "대중교통", "승차", "교통", "출퇴근"],
        caveats=["교통카드 승차 기준이며 현금 승차는 빠질 수 있습니다. 제공 기간은 2023-12-25 이후입니다."],
    ),
    "bus_route": Dataset(
        key="bus_route", table="bus_route_month", hub_id=561,
        title="일별 버스 승차 인원 수 현황(노선별)",
        description="제주 버스 노선별 승차·하차·환승 인원(원본은 일 단위, 여기서는 월 단위로 모아 집계)",
        time_column="ym", time_grain="month",
        measure="riders", measure_label="버스 이용 인원(노선별)", unit="명",
        dimensions={
            "act_type": Dimension("act_type", "구분", ["승차", "하차", "환승"]),
            "route": Dimension("route", "노선(대표 번호)", []),
            "bus_number": Dimension("bus_number", "세부 노선 번호", []),
            "user_type": Dimension("user_type", "이용자 유형",
                                   ["일반", "청소년", "어린이", "경로", "장애 일반", "장애 동반", "유공 일반", "유공 동반", "기타"],
                                   {"어르신": ["경로"], "노인": ["경로"], "학생": ["청소년", "어린이"]}),
        },
        keywords=["노선", "버스 노선", "환승", "하차", "몇번 버스", "번 버스"],
        caveats=["원본 일 단위 데이터를 월 단위로 합산했습니다. 노선 개편 시 같은 번호라도 경로가 다를 수 있습니다.",
                 "운영진이 이 데이터(561)에 가공 중 일부 수치가 빠진 오류가 있다고 확인했습니다(2026-11-17, 대회 종료 후 재업로드 예정). 인원의 절대 규모보다 같은 노선 안의 흐름 비교에 쓰세요."],
    ),
}


class DatasetCatalog(MutableMapping[str, Dataset]):
    """기존 사전 인터페이스를 유지하면서 이용자별 데이터 사전을 분리한다.

    Streamlit은 세션마다 스크립트 스레드를 다시 만들 수 있으므로 매 실행 때 bind한다.
    CLI는 기본 사전을 쓰며, 세션 사전은 전역 캐시에 보관하지 않는다.
    """

    def __init__(self):
        self._current: ContextVar[dict[str, Dataset] | None] = ContextVar("jeju_catalog", default=None)

    def _data(self) -> dict[str, Dataset]:
        current = self._current.get()
        return _BASE_DATASETS if current is None else current

    def bind(self, catalog: dict[str, Dataset]):
        return self._current.set(catalog)

    def reset(self, token) -> None:
        self._current.reset(token)

    def __getitem__(self, key: str) -> Dataset:
        return self._data()[key]

    def __setitem__(self, key: str, value: Dataset) -> None:
        self._data()[key] = value

    def __delitem__(self, key: str) -> None:
        del self._data()[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data())

    def __len__(self) -> int:
        return len(self._data())


DATASETS = DatasetCatalog()


def new_catalog() -> dict[str, Dataset]:
    """공개 탑재 데이터만 복사한다. 차원·동의어도 세션 간 공유하지 않는다."""
    return deepcopy({k: ds for k, ds in _BASE_DATASETS.items() if not k.startswith("u_")})


def resolve_values(ds: Dataset, dim_key: str, text: str) -> list[str]:
    """사용자 표현을 실제 값 목록으로 바꾼다. 없으면 빈 목록."""
    dim = ds.dimensions[dim_key]
    if text in dim.values:
        return [text]
    return list(dim.synonyms.get(text, []))


def catalog_text(datasets=None) -> str:
    """LLM 프롬프트와 화면 안내에 쓰는 데이터 사전 요약. datasets를 주면 그 데이터만 넣는다(외부 전송 정책)."""
    lines = []
    for ds in (DATASETS.values() if datasets is None else datasets):
        lines.append(f"- dataset={ds.key}: {ds.title} | 측정값={ds.measure_label}({ds.unit}) | 시간단위={ds.time_grain}")
        for k, d in ds.dimensions.items():
            vals = ", ".join(d.values[:12]) if d.values else "(값 다수)"
            lines.append(f"    dimension={k} ({d.label}): {vals}")
    return "\n".join(lines)
