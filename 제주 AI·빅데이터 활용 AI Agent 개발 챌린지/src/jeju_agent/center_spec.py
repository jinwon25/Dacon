"""제주빅데이터센터 데이터 명세서(공개 자료)를 읽는 도우미.

- center_spec.json 은 scripts/build_center_spec.py 가 공개 명세서 xlsx에서 만든다(컬럼 이름·설명·형식·반출 여부만, 예시 값 없음).
- 공식 Q&A(2026-11-05): 명세서는 외부에 공개된 자료라 Agent의 데이터 안내 기능과 제출물에 활용할 수 있다.

쓰임
1. match(columns): 이용자가 올린 CSV의 컬럼 구성을 보고 어느 센터 데이터인지 알아낸다(공식 Q&A: CSV 헤더는 명세서의 컬럼명).
   → 한글 컬럼명·단위·반출 가능 여부를 자동으로 채운다.
2. recommend(question): "노형동 음식점 매출이 궁금해"처럼 물으면 센터에서 어떤 데이터를 내려받으면 되는지 추천한다.
   센터 이용자는 메뉴에서 데이터를 골라 1개월 단위로 내려받으므로(공식 Q&A), 무엇을 받을지가 첫 관문이다.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

SPEC_PATH = Path(__file__).with_name("center_spec.json")
PARTITION = {"pt_year", "pt_month", "pt_day"}


@dataclass
class Match:
    spec: dict
    score: float          # 올린 CSV 컬럼 중 명세서와 이름이 같은 비율
    missing: list[str]    # 명세서에는 있는데 CSV에 없는 컬럼(이용자가 일부 컬럼만 고른 경우)

    @property
    def title(self) -> str:
        return self.spec["title"]

    @property
    def restricted(self) -> bool:
        return self.spec.get("export") != "가능"

    def column(self, name: str) -> dict | None:
        n = name.strip().lower()
        return next((c for c in self.spec["columns"] if c["en"].lower() == n), None)


@lru_cache(maxsize=1)
def load() -> dict:
    if not SPEC_PATH.exists():
        return {"datasets": [], "version": ""}
    return json.loads(SPEC_PATH.read_text(encoding="utf-8"))


def datasets() -> list[dict]:
    return load()["datasets"]


def version() -> str:
    return load().get("version", "")


def match(columns: list[str], min_score: float = 0.7, values: str = "") -> Match | None:
    """CSV 컬럼 이름으로 명세서의 데이터를 찾는다. 같은 이름 비율이 가장 높고 min_score 이상인 것.
    (요일별·시간대·읍면동처럼 컬럼이 거의 같은 데이터가 있어, 명세서에만 있는 컬럼이 적은 쪽을 고른다)
    컬럼이 완전히 같은 데이터(내국인·중국인, 구매·판매, 제주시·서귀포)는 values(데이터 값 일부)에
    데이터 이름의 낱말('중국인'·'판매')이 들어 있는 쪽을 고른다."""
    cols = {c.strip().lower() for c in columns if c and c.strip()}
    core = cols - PARTITION
    if len(core) < 3:
        return None
    best: Match | None = None
    best_key = None
    for d in datasets():
        names = {c["en"].lower() for c in d["columns"]}
        inter = core & names
        if len(inter) < 3:
            continue
        score = len(inter) / len(core)
        missing = sorted(names - cols - PARTITION)
        hint = sum(w in values for w in re.findall(r"[가-힣A-Za-z0-9]{2,}", d["title"]))
        key = (score, -len(missing), hint)
        if best_key is None or key > best_key:
            best, best_key = Match(d, score, missing), key
    return best if best and best.score >= min_score else None


# ---------- 데이터 추천 ----------
# 질문 낱말 → 명세서 낱말. 도민이 쓰는 말과 명세서 용어가 다를 때 잇는다.
ALIASES = {
    "매출": ["매출", "이용금액", "금액", "소비"], "소비": ["이용금액", "소비", "카드"], "카드": ["카드"],
    "음식점": ["외식업", "음식"], "식당": ["외식업", "음식"], "맛집": ["외식업", "메뉴"], "메뉴": ["메뉴"],
    "가게": ["업종", "매장", "가맹점"], "상권": ["업종", "읍면동", "매장"], "창업": ["업종", "매장", "휴폐업"],
    "관광객": ["관광", "내국인", "외국인", "유동인구"], "외국인": ["외국인", "중국"], "중국인": ["중국"],
    "유동인구": ["유동인구"], "사람": ["유동인구", "이용자"], "인구": ["유동인구", "인구"],
    "버스": ["버스"], "정류장": ["정류소", "버스"], "교통": ["버스", "교통", "통행"], "도로": ["교통량", "도로"],
    "와이파이": ["와이파이"], "기업": ["기업"], "회사": ["기업"], "폐업": ["휴폐업"], "재무": ["재무"],
    "골프": ["골프장"], "온라인": ["온라인"], "지역화폐": ["탐나는전"], "탐나는전": ["탐나는전"],
    "쓰레기": ["폐기물", "생활"], "농산물": ["농산물", "경매"], "주차": ["주차"],
    "시간대": ["시간대", "시간"], "요일": ["요일"], "동네": ["읍면동"], "읍면동": ["읍면동"], "격자": ["격자"],
}
PLACE = re.compile(r"[가-힣]{1,4}(동|읍|면|리)")
STOP = {"제주", "제주도", "얼마나", "어때", "알고", "싶어", "궁금해", "보고", "분석", "데이터", "자료", "현황", "어떤", "무슨"}


def _tokens(text: str) -> list[str]:
    return [w for w in re.findall(r"[가-힣A-Za-z0-9]+", text) if len(w) >= 2 and w not in STOP]


def recommend(question: str, k: int = 3) -> list[dict]:
    """질문에 맞는 센터 데이터 후보(점수순). 각 항목: id·title·export·provider·why·columns(한글)."""
    words = _tokens(question)
    terms: list[str] = []
    for w in words:
        if PLACE.fullmatch(w):            # '노형동'·'애월읍'·'한림' 같은 지명 → 읍면동 단위 데이터
            terms += ["읍면동", "법정동"]
            continue
        hit = [a for key, vals in ALIASES.items() if key in w for a in vals]
        terms += hit or [w]
    terms = list(dict.fromkeys(terms))
    if not terms:
        return []
    out = []
    for d in datasets():
        title = d["title"]
        cols_ko = " ".join(c["ko"] for c in d["columns"])
        desc = d.get("description", "")
        score, why = 0.0, []
        for t in terms:
            if t in title:
                score += 3
                why.append(t)
            elif t in cols_ko:
                score += 1.5
                why.append(t)
            elif t in desc:
                score += 1
                why.append(t)
        if score == 0:
            continue
        score += 0.3 if "_v02" in title else 0          # 공식 Q&A: v02 권장(계속 갱신)
        score -= 0.3 if "_v01" in title else 0
        out.append({"id": d["id"], "title": title, "export": d.get("export", ""), "provider": d.get("provider", ""),
                    "category": d.get("category", ""), "score": round(score, 2), "why": list(dict.fromkeys(why)),
                    "columns": [c["ko"] for c in d["columns"] if c["en"].lower() not in PARTITION]})
    out.sort(key=lambda x: -x["score"])
    return out[:k]
