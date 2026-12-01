"""LLM 질문 해석 보강: 작은 로컬 모델(4B)이 다양한 질문을 안정적으로 해석하도록 돕는 장치들.

근거(Text-to-SQL·의미 계층 에이전트 연구에서 효과가 확인된 방법을 작은 모델에 맞게 축소 적용)
- 구조화 출력: Ollama의 JSON 스키마 형식 제한(format=schema). 데이터·분석 유형·시간 단위를 허용 값으로만 출력
- 동적 예시: 질문과 비슷한 검증된 예시를 고른다(DAIL-SQL, Gao et al. 2023)
- 값 연결(schema linking): 질문 속 표현이 어떤 실제 값에 대응하는지 미리 알려 준다(CHESS, Talaei et al. 2024)
- 자기 수정: 실행 오류 메시지를 돌려줘 한 번 고치게 한다(DIN-SQL, Pourreza & Rafiei 2023)
- 규칙 초안 보정: 규칙 해석기가 이해하지 못한 단어가 남은 질문만 LLM이 초안을 고친다(지연·오류를 줄이는 선택적 호출)
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

from jsonschema import Draft202012Validator, ValidationError

from .llm import LLMFormatError
from .query import ANALYSES
from .rules import DIM_HINTS, RANK, SHARE, TREND, YOY
from .semantic import DATASETS

EXAMPLES_PATH = Path(__file__).with_name("plan_examples.json")

# ---------- 구조화 출력 스키마 ----------
_STR_LIST = {"type": "array", "items": {"type": "string"}}
PLAN_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "out_of_scope": {"type": "boolean"},
        "note": {"type": "string"},
        "steps": {
            "type": "array",
            "maxItems": 2,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "dataset": {"type": "string", "enum": list(DATASETS)},
                    "analysis": {"type": "string", "enum": list(ANALYSES)},
                    "group_by": _STR_LIST,
                    "filters": {"type": "object", "additionalProperties": _STR_LIST},
                    "segment_dim": {"type": ["string", "null"]},
                    "segments": {"type": "object", "additionalProperties": _STR_LIST},
                    "start": {"type": ["string", "null"]},
                    "end": {"type": ["string", "null"]},
                    "time_grain": {"type": "string", "enum": ["month", "year", "day", "weekday"]},
                    "top_n": {"type": ["integer", "null"]},
                    "order": {"type": "string", "enum": ["desc", "asc"]},
                },
                "required": ["dataset", "analysis"],
            },
        },
    },
    "required": ["out_of_scope", "steps", "note"],
}


# ---------- 동의어 요약(프롬프트용) ----------
def synonyms_text(datasets=None) -> str:
    lines = []
    for ds in (DATASETS.values() if datasets is None else datasets):
        for key, dim in ds.dimensions.items():
            if dim.synonyms:
                pairs = ", ".join(f"{s}→{'/'.join(v)}" for s, v in list(dim.synonyms.items())[:10])
                lines.append(f"- {ds.key}.{key}: {pairs}")
    return "\n".join(lines)


# ---------- 값 연결: 질문 속 표현 → 실제 값 ----------
def value_hints(q: str) -> list[str]:
    hints = []
    for ds in DATASETS.values():
        for key, dim in ds.dimensions.items():
            found = []
            for s, vals in dim.synonyms.items():
                if s in q:
                    found.append(f"'{s}'→{'/'.join(vals)}")
            for v in dim.values:
                if len(v) >= 2 and v in q:
                    found.append(f"'{v}'")
            # 부분 일치(CHESS의 값 검색을 단순화): '만두'→'만두류', '국밥'처럼 실제 값의 일부만 말한 경우
            for tok in _content_tokens(q):
                for v in dim.values:
                    if isinstance(v, str) and len(v) > len(tok) and tok in v and f"'{v}'" not in found:
                        found.append(f"'{tok}'→{v}(부분 일치)")
            if found:
                hints.append(f"{ds.key}.{key}: {', '.join(found[:6])}")
    for m in re.findall(r"(\d{3})\s*번", q):
        hints.append(f"bus_route.route: '{m}'")
    return hints[:10]


# ---------- 규칙이 이해하지 못한 단어 ----------
_PARTICLES = ("에서는", "에서", "까지", "부터", "보다", "처럼", "으로", "이랑", "랑", "하고", "들은", "들이", "들의", "들",
              "은", "는", "이", "가", "을", "를", "의", "에", "로", "와", "과", "도", "만", "별", "요")
# 질문 형식·기간·일반 표현(분석 내용과 무관)
_COMMON = set("""
제주 제주도 데이터 자료 정보 현황 보여줘 보여 알려줘 알려 알고 싶어 궁금해 궁금 어때 어땠어 어떤가 어떻게 얼마 얼마나 어느 어떤 무엇 뭐
있어 있나 있나요 했어 했나 됐어 됐나 되나 인가 인가요 해줘 줘 좀 그리고 그럼 또 다시 최근 요즘 요새 올해 작년 지난해 전년 내년 이번 지난
상반기 하반기 분기 월 년 일 주 개월 동안 기간 기준 대비 같은 때 때문 시기 이후 이전 전후 사이 현재 지금 매년 매달 매월 해마다
상위 하위 순위 가장 제일 많이 적게 많은 적은 큰 작은 높은 낮은 정도 수준 전체 합계 총 평균 비교 차이 변화 추이 흐름 증감 늘었 줄었
늘어 줄어 증가 감소 비중 비율 이용 사용 인원 수 금액 사람 사람들 명 원 억 만 개 위 번 별로 별 모두 각각 따로 함께 같이 진짜 정말 혹시
확 많아 적어 많았 적었 많은지 적은지 컸 작았 어떻게 됐는지 그래프 그림 표 한번 하나 둘 셋 에요 예요 이에요 입니다 습니까
타는 탄 탔어 탔나 타요 타 쓰는 쓴 썼어 써 쓰나 팔린 팔렸 팔려 먹는 먹은 오는 온 왔어 가는 간 중에 중 접속 이상 이하 미만 초과
봄 여름 가을 겨울 연말 연초 명절 주말 평일 그거 이거 저거 거 것 같은데 같아 하면 보면 해서 되는 하는 한 된 정리 분석 확인 동기 시간 시간대 무렵 쯤
""".split())
_DATE_TOKEN = re.compile(r"^(년|월|일|분기|개월|주)")


def _vocab() -> set[str]:
    # 세션별 업로드의 값·라벨이 들어가므로 전역 lru_cache에 남기지 않는다.
    words: set[str] = set(_COMMON)
    for lst in (YOY, SHARE, TREND, RANK):
        words.update(lst)
    for hs in DIM_HINTS.values():
        words.update(hs)
    for ds in DATASETS.values():
        words.update(ds.keywords)
        words.update(re.findall(r"[가-힣A-Za-z]+", ds.title + " " + ds.measure_label))
        for dim in ds.dimensions.values():
            words.add(dim.label)
            words.update(dim.synonyms)
            words.update(v for v in dim.values if isinstance(v, str))
    return {w for w in words if w}


def plan_schema(datasets) -> dict:
    """현재 전송 정책을 통과한 데이터만 구조화 출력 후보로 허용한다."""
    from copy import deepcopy
    schema = deepcopy(PLAN_SCHEMA)
    schema["properties"]["steps"]["items"]["properties"]["dataset"]["enum"] = [d.key for d in datasets]
    return schema


def validate_plan_response(obj, schema: dict) -> None:
    """생성 요청과 동일한 스키마로 응답을 검증한다. 타입을 바꾸거나 일부 단계를 버리지 않는다.

    OpenAI 호환 백엔드의 JSON 모드는 스키마 준수를 보장하지 않는다. Ollama의 형식 제한과
    별개로 로컬에서 다시 검사하며, 오류에는 값이나 임의 구분키를 넣지 않는다.
    """
    try:
        Draft202012Validator(schema).validate(obj)
    except ValidationError as exc:
        # 경로의 임의 사전 키도 실제 값일 수 있다. 공개된 스키마 필드만 오류에 포함한다.
        known = set(PLAN_SCHEMA["properties"]) | set(
            PLAN_SCHEMA["properties"]["steps"]["items"]["properties"])
        path = []
        for item in exc.absolute_path:
            path.append(str(item) if isinstance(item, int) else item if item in known else "구분키")
        where = ".".join(path) or "응답"
        raise LLMFormatError(f"AI 계획 형식 오류: {where} ({exc.validator})") from None
    if obj["out_of_scope"] and obj["steps"]:
        raise LLMFormatError("범위 밖 응답의 steps는 빈 목록이어야 합니다")
    if not obj["out_of_scope"] and not obj["steps"]:
        raise LLMFormatError("분석 가능한 응답에는 분석 단계가 필요합니다")


def _content_tokens(q: str) -> list[str]:
    """조사를 뗀 내용어(2글자 이상, 일반 표현 제외)."""
    out = []
    for raw in re.findall(r"[가-힣]+", q):
        tok = _strip(raw)
        if len(tok) >= 2 and tok not in _COMMON and not _DATE_TOKEN.match(raw):
            out.append(tok)
    return out


def _strip(tok: str) -> str:
    for p in _PARTICLES:
        if tok.endswith(p) and len(tok) - len(p) >= 2:
            return tok[: -len(p)]
    return tok


def uncovered_terms(q: str) -> list[str]:
    """규칙 해석기의 어휘로 설명되지 않는 내용어(2글자 이상)."""
    vocab = _vocab()
    out = []
    for raw in re.findall(r"[가-힣A-Za-z]+", q):
        tok = _strip(raw)
        if len(tok) < 2 or tok in vocab or raw in vocab or _DATE_TOKEN.match(raw):
            continue
        # 아는 단어를 품고 있으면 이해된 것으로 본다(예: '관광객들'→'관광객'). 반대로 아는 단어의 일부일 뿐이면
        # 규칙은 이해하지 못한다(예: '만두'는 실제 값 '만두류'의 일부지만 규칙은 정확히 일치해야 잡음)
        if any(len(v) >= 2 and v in tok for v in vocab):
            continue
        out.append(tok)
    return out


# ---------- 동적 예시 ----------
@lru_cache(maxsize=1)
def _examples() -> list[dict]:
    try:
        return json.loads(EXAMPLES_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []


def _bigrams(s: str) -> set[str]:
    s = re.sub(r"\s+", "", s)
    return {s[i:i + 2] for i in range(len(s) - 1)}


def similar_examples(q: str, k: int = 4) -> list[dict]:
    qb = _bigrams(q)
    scored = sorted(_examples(), key=lambda e: -len(qb & _bigrams(e["q"])) / (len(qb | _bigrams(e["q"])) or 1))
    return scored[:k]


def examples_text(q: str, k: int = 4) -> str:
    out = []
    for e in similar_examples(q, k):
        out.append(f"질문: {e['q']}\n" + json.dumps(e["plan"], ensure_ascii=False, separators=(",", ":")))
    return "\n\n".join(out)
