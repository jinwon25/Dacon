"""규칙 기반 질의 해석기: 한국어 질문 -> QuerySpec.

LLM이 없거나(오프라인·저사양) LLM 계획이 검증에 실패했을 때 쓰는 결정적 경로다.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .query import QuerySpec
from .semantic import DATASETS, Dataset

DIM_HINTS = {
    "user_type": ["유형별", "이용자별", "고객별", "국적별", "누가", "내외국인", "내국인과 외국인", "외국인과 내국인"],
    "time_type": ["시간대별", "시간별"],
    "hour_band": ["시간대별", "시간별"],
    "age_range": ["연령대별", "연령별", "나이별", "세대별"],
    "visit_type": ["방문형태별", "방문 형태별", "목적별", "유형별"],
    "menu": ["메뉴별", "음식별", "메뉴"],
    "weekday": ["요일별"],
    "act_type": ["승하차", "환승"],
    "route": ["노선별", "노선 순위", "어느 노선", "어떤 노선"],
    "bus_number": ["세부 노선별"],
}
YOY = ["전년", "작년 대비", "지난해 대비", "전년 동기", "증감", "늘었", "줄었", "감소", "증가", "변화율", "비교", "얼마나 변", "달라졌"]
SHARE = ["비중", "점유", "비율", "구성비", "차지"]
TREND = ["추이", "추세", "흐름", "월별", "연도별", "연별", "년별", "그래프", "변화 추이", "날짜별", "매일"]


def _has_trend(q: str) -> bool:
    return any(k in q for k in TREND) or bool(re.search(r"(?<!요)일별", q))
# 순위 표현. 뒤쪽은 공개 데이터 spider-ko(한국어 질문 8,034개)에서 'ORDER BY … DESC LIMIT'·max()와
# 함께 자주 쓰인 표현을 통계로 뽑아 추가했다(scripts/mine_spider_ko.py).
RANK = ["순위", "가장 많", "가장 큰", "top", "TOP", "상위", "많이", "인기",
        "가장 높", "가장 자주", "가장 흔", "최대", "최다", "제일", "1위", "베스트"]
# 적은 순 순위(같은 방법으로 'ORDER BY … ASC LIMIT'·min()과 함께 쓰인 표현)
RANK_ASC = ["가장 적", "가장 낮", "최소", "최저", "제일 적", "제일 낮", "꼴찌", "하위", "덜 팔린", "적게 팔린"]
# '각 연령대', '연령대마다', '연령대에 따라'처럼 '별' 대신 쓰는 묶어 보기 표현(spider-ko의 GROUP BY 질문에서 확인)
DIM_ALIASES = {
    "user_type": ["이용자 유형", "유형", "국적", "고객"], "time_type": ["시간대"], "hour_band": ["시간대"],
    "age_range": ["연령대", "연령", "나이"], "visit_type": ["방문 형태", "방문 유형", "방문 목적"],
    "menu": ["메뉴", "음식 종류"], "weekday": ["요일"], "route": ["노선"],
}
GROUP_FORMS = ("각 {a}", "{a}마다", "{a}에 따라", "{a}에 따른", "{a} 기준으로", "{a}별")


def _aliases(ds: Dataset, d: str) -> list[str]:
    """묶어 보기 표현의 기준어. 사전에 없는 차원(가져온 데이터)은 화면에 보이는 한글 라벨과 원래 컬럼명을 쓴다."""
    if d in DIM_ALIASES or d in DIM_HINTS:
        return DIM_ALIASES.get(d, [])
    label = ds.dimensions[d].label
    out = [label, label.replace(" ", ""), d]   # 라벨의 일부('구분')만 쓰면 여러 차원이 함께 잡히므로 전체 라벨을 기본으로 쓴다
    # 명세서 한글명은 '요일구분'·'이용자구분'·'업종명'처럼 끝말이 붙어 있다 → '요일별'·'업종별'도 알아듣게 끝말을 뗀 형태를 더한다
    stem = re.sub(r"\s*(구분|명|이름|코드|유형)$", "", label).strip()
    if len(stem) >= 2 and stem != label:
        out.append(stem)
    return list(dict.fromkeys(out))


@dataclass
class Parsed:
    spec: QuerySpec
    reasons: list[str]
    score: float = 0.0     # 데이터 선택 근거 점수(데이터 키워드 2점, 실제 값 1점, 동의어 0.5점)


def pick_dataset(q: str) -> tuple[Dataset, str, float]:
    scores = {}
    for ds in DATASETS.values():
        hit = [k for k in ds.keywords if k in q]
        # 긴 키워드에 들어 있는 짧은 키워드는 한 번만 센다('음식점'이 맞으면 '음식'은 다시 세지 않음)
        s = sum(2 for k in hit if not any(k != o and k in o for o in hit))
        # 가져온 데이터의 측정값 이름 줄기('매출금액' → '매출')는 약한 단서(1점): 같은 낱말의 공개 데이터와
        # 동점이면 가져온 데이터가 이기는 규칙 때문에, 2점을 주면 '카드 매출' 같은 질문까지 가로챈다
        stem = re.sub(r"(금액|액|건수|수|값)$", "", ds.measure_label or "")
        if ds.key.startswith("u_") and len(stem) >= 2 and stem in q and not any(stem in k for k in hit):
            s += 1
        # 가져온 데이터(u_)의 실제 값('노형동'·'한식 음식점업')은 이용자가 그 파일을 두고 묻는다는 강한 단서라 2점
        vw = 2 if ds.key.startswith("u_") else 1
        for dim in ds.dimensions.values():
            s += sum(vw for v in dim.values if len(v) >= 2 and v in q)
            s += sum(1 for k in dim.synonyms if k in q) * 0.5
        scores[ds.key] = s
    # 노선 번호(예: 202번)가 있으면 노선 데이터
    if re.search(r"\d{3}(-\d+)?\s*번", q) or "노선" in q or "환승" in q or "하차" in q:
        scores["bus_route"] += 3
    # 같은 점수면 이용자가 직접 가져온 데이터(u_)를 먼저 고른다(그 데이터에 대해 물을 가능성이 크다)
    best = max(scores, key=lambda k: (scores[k], k.startswith("u_"), k == "card"))
    if scores[best] == 0:
        return DATASETS["card"], "데이터 단서가 없어 대표 데이터(카드 이용금액)를 사용", 0.0
    return DATASETS[best], f"키워드 점수 {scores[best]:.1f}로 '{DATASETS[best].title}' 선택", scores[best]


def parse_period(q: str, latest_year: int) -> tuple[str | None, str | None, str]:
    """질문에서 기간을 찾는다. 반환: (start, end, 설명)"""
    years = [int(y) for y in re.findall(r"(20\d{2})\s*년?", q)]
    yy = re.findall(r"(?<!\d)(\d{2})년", q)
    if not years and yy:
        years = [2000 + int(y) for y in yy]
    rel = None
    if "재작년" in q:
        rel = latest_year - 2
    elif "작년" in q or "지난해" in q:
        rel = latest_year - 1
    elif "올해" in q or "금년" in q or "최근" in q:
        rel = latest_year
    if not years and rel:
        years = [rel]

    m = re.search(r"최근\s*(\d+)\s*(개월|달)", q)
    if m:
        return f"-{m.group(1)}m", None, f"최근 {m.group(1)}개월"
    if not years:
        return None, None, "전체 기간"
    y0, y1 = min(years), max(years)
    if re.search(r"(\d{4})\s*년?\s*[~\-부터]\s*(\d{4})", q) or len(set(years)) > 1:
        return f"{y0}-01", f"{y1}-12", f"{y0}~{y1}년"
    y = years[0]
    if "상반기" in q:
        return f"{y}-01", f"{y}-06", f"{y}년 상반기"
    if "하반기" in q:
        return f"{y}-07", f"{y}-12", f"{y}년 하반기"
    qm = re.search(r"([1-4])\s*분기", q)
    if qm:
        k = int(qm.group(1))
        return f"{y}-{3 * k - 2:02d}", f"{y}-{3 * k:02d}", f"{y}년 {k}분기"
    mm = re.findall(r"(\d{1,2})\s*월", q)
    if mm:
        a, b = int(mm[0]), int(mm[-1])
        if 1 <= a <= 12 and 1 <= b <= 12:
            return f"{y}-{min(a, b):02d}", f"{y}-{max(a, b):02d}", f"{y}년 {min(a, b)}~{max(a, b)}월" if a != b else f"{y}년 {a}월"
    if "여름" in q:
        return f"{y}-06", f"{y}-08", f"{y}년 여름"
    if "겨울" in q:
        return f"{y}-01", f"{y}-02", f"{y}년 겨울(1~2월)"
    return f"{y}-01", f"{y}-12", f"{y}년"


def extract_filters(ds: Dataset, q: str) -> tuple[dict[str, list[str]], dict[str, dict[str, list[str]]]]:
    """반환: (차원별 값 조건, 차원별 {사용자 표현: 실제 값 목록})"""
    filters: dict[str, list[str]] = {}
    surfaces: dict[str, dict[str, list[str]]] = {}
    for key, dim in ds.dimensions.items():
        found: list[str] = []
        text = q
        # 긴 표현부터 매칭하고, 매칭된 부분은 지워 '내국인 관광객'이 '관광객'으로 다시 잡히지 않게 한다.
        cands = [(s, vals) for s, vals in dim.synonyms.items()] + \
                [(v, [v]) for v in dim.values if len(v) >= 2 or key == "time_type"]
        for surface, vals in sorted(cands, key=lambda x: -len(x[0])):
            if surface in text:
                surfaces.setdefault(key, {})[surface] = vals
                text = text.replace(surface, " ")
        smap = surfaces.get(key, {})
        # '중국인 관광객'처럼 구체적 대상과 일반어('관광객')가 함께 나오면 일반어는 수식어로 보고 버린다.
        if len(smap) > 1:
            for generic in ("관광객", "해외"):
                if generic in smap:
                    smap.pop(generic)
        for vals in smap.values():
            found += [v for v in vals if v not in found]
        if key == "route":
            found = re.findall(r"(?<![\d-])(\d{3})\s*번", q)
        if key == "bus_number":
            found = re.findall(r"(\d{3}-\d+)\s*번?", q)
        if key in ("route", "bus_number"):
            surfaces.pop(key, None)
        if found:
            filters[key] = found
    return filters, surfaces


def parse(q: str, latest_year: int = 2025) -> Parsed:
    q = q.strip()
    reasons: list[str] = []
    ds, why, score = pick_dataset(q)
    reasons.append(why)

    start, end, pdesc = parse_period(q, latest_year)
    reasons.append(f"기간 해석: {pdesc}")

    # 데이터 이름 안의 낱말('카드 이용 현황(요일별)'의 '요일별')을 조건·나눠 보기로 읽지 않도록 이름을 지운 문장을 쓴다
    qd = q.replace(ds.title, " ") if ds.key.startswith("u_") and len(ds.title) >= 4 else q
    filters, surfaces = extract_filters(ds, qd)

    if any(k in q for k in SHARE):
        analysis = "share"
    elif any(k in q for k in YOY) and not any(k in q for k in ("추이", "추세", "흐름")):
        analysis = "compare_yoy"
    elif any(k in q for k in RANK + RANK_ASC):
        analysis = "breakdown"
    elif _has_trend(q):
        analysis = "trend"
    else:
        analysis = "trend" if start is None else "breakdown"

    group_by = [d for d in ds.dimensions if any(h in qd for h in DIM_HINTS.get(d, []))
                or any(f.format(a=a) in qd for a in _aliases(ds, d) for f in GROUP_FORMS)]
    segment_dim, segments = None, {}
    # '외국인'처럼 여러 값을 묶는 표현은 하나의 묶음(세그먼트)으로 집계한다.
    # 단, '국적별'처럼 세부로 나눠 달라고 했으면 세부 값 그대로 나눈다.
    for d, smap in surfaces.items():
        grouped = any(len(v) > 1 for v in smap.values())
        if grouped and d not in group_by:
            segment_dim, segments = d, dict(smap)
            reasons.append(f"묶음 비교: {list(smap)}")
            break
    if segment_dim is None:
        for d, vals in filters.items():
            if len(vals) > 1 and d not in group_by:
                group_by.append(d)
    if ds.key == "bus_route" and analysis in ("breakdown", "share") and "노선" in q and "route" not in group_by \
            and "route" not in filters:
        group_by.insert(0, "route")
    if ds.dimensions and analysis in ("breakdown", "share", "compare_yoy") and not group_by and segment_dim is None:
        group_by = [next(iter(ds.dimensions))]
    group_by = group_by[:2]

    grain = "month"
    if any(k in q for k in ("연도별", "연별", "년별", "해마다", "연간")):
        grain = "year"
    elif ds.time_grain == "day" and re.search(r"(?<!요)일별", q):
        grain = "day"
    if "weekday" in group_by and analysis == "trend" and not _has_trend(q):
        analysis = "breakdown"  # '요일별 승차 인원'은 요일 비교로 본다
    if "올해" in q or "금년" in q:
        reasons.append(f"'올해'는 데이터의 최신 연도({latest_year}년)로 해석했습니다")

    top_n = None
    tm = re.search(r"(?:상위|top|TOP)\s*(\d+)|(\d+)\s*(?:위|개)", q)
    if tm:
        top_n = int(tm.group(1) or tm.group(2))
    elif analysis == "breakdown" and any(k in q for k in RANK + RANK_ASC):
        top_n = 10
    order = "asc" if analysis in ("breakdown", "share") and any(k in q for k in RANK_ASC) else "desc"

    if analysis == "compare_yoy" and start is None:
        start = "-6m"
        reasons.append("비교 기간이 없어 최근 6개월을 전년 동기와 비교")
    reasons.append(f"분석 유형: {analysis}, 나눠 볼 기준: {group_by or '없음'}, 조건: {filters or '없음'}")
    spec = QuerySpec(dataset=ds.key, analysis=analysis, group_by=group_by, filters=filters,
                     start=start, end=end, time_grain=grain, top_n=top_n,
                     segment_dim=segment_dim, segments=segments, order=order)
    return Parsed(spec, reasons, score)
