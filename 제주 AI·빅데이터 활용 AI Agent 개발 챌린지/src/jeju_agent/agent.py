"""제주 데이터 분석 Agent: 계획 → 실행 → 검증 → 보고.

1) 계획: 규칙 기반 해석기를 먼저 쓴다. 규칙이 데이터 단서를 못 찾은 질문만 LLM이 의미 계층 안에서
   분석 명세(JSON)를 만들거나 '답할 수 없음'을 판단한다. LLM이 실패하거나 없으면 규칙 결과를 쓴다.
2) 실행: query.Engine이 명세를 검증해 SQL로 실행한다(읽기 전용).
3) 검증: 기간 범위·부분 연도·빈 결과·삭제된 조건을 경고로 남기고, 데이터별 해석 주의점을 붙인다.
4) 보고: 결과표에서 뽑은 사실 문장만으로 답한다. LLM 서술에 근거 없는 숫자가 있으면 템플릿 서술로 바꾼다.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import json
import re

from . import facts as F
from . import policy
from .events import overlaps, related as related_events
from .llm import LLM, LLMError, LLMFormatError
from .llm_plan import plan_schema, validate_plan_response, examples_text, synonyms_text, uncovered_terms, value_hints
from .query import Engine, QueryResult, QuerySpec
from .rules import parse
from .semantic import DATASETS, catalog_text

PLAN_SYSTEM = """너는 제주 공공데이터 분석 계획가다. 사용자의 질문을 아래 데이터 사전 안에서만 분석 명세(JSON)로 바꾼다.
SQL을 쓰지 말고 JSON 하나만 출력한다.

[데이터 사전]
{catalog}

[자주 쓰는 표현 → 실제 값]
{synonyms}

[출력 형식]
{{"steps": [{{"dataset": "{dataset_keys}", "analysis": "trend|breakdown|compare_yoy|share",
  "group_by": ["차원 키"], "filters": {{"차원 키": ["실제 값"]}}, "segment_dim": "차원 키 또는 null",
  "segments": {{"묶음 이름": ["실제 값"]}}, "start": "YYYY-MM, -6m 또는 null", "end": "YYYY-MM 또는 null",
  "time_grain": "month|year|day|weekday", "top_n": 숫자 또는 null, "order": "desc|asc"}}], "out_of_scope": false, "note": "해석 요약 한 문장"}}

[규칙]
- steps는 1~2개. 값은 데이터 사전의 실제 값만 쓴다(없는 값을 만들지 않는다).
- 여러 값을 하나로 묶어 볼 때는 segments(예: 외국인 = 중국·일본·동남아·기타외국), 값별로 나눠 볼 때는 group_by.
- 늘었나/줄었나/작년보다/전년 대비 → compare_yoy, 추이/흐름/월별 → trend, 순위/가장 많은/상위 → breakdown, 비중/비율 → share.
- 가장 적은/최저/하위/덜 팔린 → breakdown + order="asc". 그 밖에는 order="desc".
- 최신 연도는 {latest}년이다. '올해'={latest}년, '작년'={prev}년. '최근 N개월'은 start="-Nm", end=null. 기간 언급이 없으면 null.
- [규칙 해석 초안]이 있으면 질문과 맞는 부분은 그대로 두고, [이해하지 못한 단어]가 뜻하는 조건만 고친다.
- 현재 데이터 사전의 측정값·차원으로 답할 수 없는 질문은 out_of_scope=true, steps=[]로 하고 note에 이유를 쓴다. 이용자가 올린 데이터도 사전에 있으면 분석 대상이다.
"""

SMALL_TALK = [
    (re.compile(r"^(안녕|하이|헬로|hello|hi\b|반가워|반갑)", re.I),
     "안녕하세요! 제주의 카드 소비, 공공 와이파이 방문, 버스 이용, 외식 매출 데이터를 일상 언어로 물어보시면 숫자와 근거로 답해 드려요."),
    (re.compile(r"(고마워|고맙|감사|땡큐|thank)", re.I),
     "도움이 되었다니 다행이에요. 더 궁금한 게 있으면 언제든 물어보세요."),
    (re.compile(r"(뭐 할 수|무엇을 할 수|뭘 할 수|뭐 물어|무엇을 물어|뭘 물어|사용법|도움말|어떻게 써|어떻게 사용|뭐 하는|넌 누구|너는 누구|소개)"),
     "저는 '물어봅서'예요. 제주 공공데이터로 숫자와 근거를 찾아 드려요. 이런 걸 물어볼 수 있어요."),
]

EXAMPLE_QUESTIONS = ["2025년 상반기 외국인 카드 소비는 작년보다 늘었어?", "청소년 버스 승차 추이",
                     "2024년 메뉴별 외식업 매출 상위 10개", "와이파이 방문 형태별 이용자 비중"]


def small_talk(q: str) -> str | None:
    """인사·감사·사용법 질문이면 분석 없이 바로 답한다."""
    s = q.strip()
    for pat, msg in SMALL_TALK:
        if pat.search(s):
            return msg + "\n\n" + _scope_help() + "\n\n예시: " + " · ".join(f"“{e}”" for e in EXAMPLE_QUESTIONS)
    return None


def _spec_dict(spec: QuerySpec) -> dict:
    return {f: getattr(spec, f) for f in ("dataset", "analysis", "group_by", "filters", "segment_dim", "segments",
                                         "start", "end", "time_grain", "top_n", "order")}


NARRATE_SYSTEM = """너는 데이터에 익숙하지 않은 제주 도민에게 분석 결과를 풀어 설명하는 안내원이다.
- 화면에는 이미 한 줄 결론과 숫자 카드가 있다. 숫자를 다시 나열하지 말고, 그 숫자가 무슨 뜻인지 풀어 준다.
- 2~3문장, 해요체(예: ~줄었어요, ~일 수 있어요). 한 문장은 짧게 쓴다.
- 숫자는 화면 카드에 이미 있으니 되도록 쓰지 않는다. 꼭 필요하면 [사실]의 숫자를 단위까지 글자 그대로 옮긴다. 새로 계산하거나 반올림하거나 만들어내지 않는다.
- '전년 동기'는 '작년 같은 기간'으로, '항목·집계·세그먼트·비중' 같은 말은 일상어로 바꾼다.
- 원인을 단정하지 않는다. 원인은 [관련 사건]에 있는 것만 '~일 수 있어요'로 언급한다. [관련 사건]이 없으면 원인을 추측하지 않는다.
- 숫자와 단위는 붙여 쓴다(2025년, 1,926억 원, 22.3%).
- 마지막 문장에는 [알아 둘 점] 중 가장 중요한 하나를 쉬운 말로 덧붙인다.
- '관련 사건', '알아 둘 점', '사실' 같은 입력의 칸 이름은 답에 쓰지 않는다. '때문', '탓', '원인' 같은 말도 쓰지 않는다."""


@dataclass
class StepOutput:
    result: QueryResult
    facts: list[str]


@dataclass
class AgentResponse:
    question: str
    answer: str
    steps: list[StepOutput] = field(default_factory=list)
    plan_source: str = "rules"       # llm | rules | rules(fallback)
    narration_source: str = "template"
    reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    caveats: list[str] = field(default_factory=list)
    breaks: list[str] = field(default_factory=list)
    events: list = field(default_factory=list)
    trace: list[str] = field(default_factory=list)
    error: str | None = None
    elapsed: float = 0.0


class JejuAgent:
    def __init__(self, engine: Engine, llm: LLM | None = None):
        self.engine = engine
        self.llm = llm or LLM()
        ok, why = self.llm.available() if self.llm.enabled else (False, "LLM 사용 안 함(규칙 기반 모드)")
        self.llm_ok, self.llm_status = ok, why
        self.latest_year = max(engine.coverage(k)[1].year for k in DATASETS)

    # ---------- 계획 ----------
    def _plan_llm(self, q: str, draft: QuerySpec | None = None, unknown: list[str] | None = None,
                  error: str | None = None) -> tuple[list[QuerySpec], str, bool]:
        ok, why = policy.input_gate(self.llm.cfg, DATASETS.values())
        if not ok:
            raise LLMError(why)  # 사전에서 제한 표를 빼더라도 질문 자체에 실제 값이 있을 수 있다.
        # 시스템 프롬프트는 질문과 무관하게 고정(Ollama가 앞부분 계산을 재사용해 지연이 줄어듦).
        # 질문마다 바뀌는 정보는 사용자 메시지에만 넣는다.
        # 외부 LLM이고 전송 차단(block) 설정이면 센터 내 제한 데이터의 사전은 프롬프트에서 뺀다(policy.py)
        usable = policy.allowed_datasets(self.llm.cfg, DATASETS.values())
        if not usable:
            raise LLMError("외부 AI로 보낼 수 있는 데이터가 없습니다(제한 데이터 전송 차단)")
        sys_ = PLAN_SYSTEM.format(catalog=catalog_text(usable), synonyms=synonyms_text(usable),
                                  dataset_keys="|".join(ds.key for ds in usable),
                                  latest=self.latest_year, prev=self.latest_year - 1)
        parts = ["[비슷한 질문 예시]\n" + examples_text(q, 4)]
        keys = {d.key for d in usable}
        hints = [h for h in value_hints(q) if h.split(".", 1)[0] in keys]
        if hints:
            parts.append("[질문에서 찾은 값 후보]\n" + "\n".join(f"- {h}" for h in hints))
        if draft is not None:
            parts.append("[규칙 해석 초안]\n" + json.dumps(_spec_dict(draft), ensure_ascii=False, default=str))
        if unknown:
            parts.append("[이해하지 못한 단어]\n" + ", ".join(unknown))
        if error:
            parts.append(f"[이전 시도 오류 — 고쳐서 다시 작성]\n{error}")
        parts.append(f"질문: {q}")
        schema = plan_schema(usable)
        obj = self.llm.chat_json(sys_, "\n\n".join(parts), schema=schema)
        validate_plan_response(obj, schema)
        if obj.get("out_of_scope"):
            return [], obj.get("note") or "제공 데이터로 답하기 어려운 질문입니다.", True
        specs = []
        for s in obj["steps"]:
            specs.append(QuerySpec(
                dataset=s["dataset"], analysis=s["analysis"],
                group_by=s.get("group_by", []),
                filters=s.get("filters", {}),
                start=s.get("start"), end=s.get("end"), time_grain=s.get("time_grain") or "month",
                top_n=s.get("top_n"), segment_dim=s.get("segment_dim"),
                order=s.get("order") if s.get("order") in ("desc", "asc") else "desc",
                segments=s.get("segments", {}),
            ))
        if not specs:
            raise LLMError("유효한 분석 단계가 없습니다")
        return specs, obj.get("note") or "", False

    def _plan_with_correction(self, q: str, draft, unknown, resp) -> tuple[list[QuerySpec], str, bool]:
        """계획 형식·실행 오류는 한 번 수정. 통신·호출 한도 오류는 재요청하지 않는다."""
        error = None
        for attempt in (1, 2):
            try:
                specs, note, oos = self._plan_llm(q, draft, unknown, error)
                resp.trace.append(f"AI 계획 {attempt}차({self.llm.last_latency:.1f}초): {note or '-'}")
                if oos:
                    return [], note, True
                for sp in specs:
                    self.engine.run(QuerySpec(**_spec_dict(sp)))
                return specs, note, False
            except (LLMFormatError, ValueError) as e:
                error = str(e)
                resp.trace.append(f"AI 계획 검증 오류: {error}")
        raise LLMError(f"자기 수정 후에도 실행 오류: {error}")

    # ---------- 서술 ----------
    def _template(self, q: str, steps: list[StepOutput]) -> str:
        parts = []
        for st in steps:
            ds, sp = st.result.dataset, st.result.spec
            cond = ", ".join(f"{ds.dimensions[k].label}={F.filter_values_text(ds, k, v)}" for k, v in sp.filters.items())
            cond = f", 조건: {cond}" if cond else ""
            parts.append(f"**{ds.title}** ({sp.start[:7]}~{sp.end[:7]}{cond}) 기준으로 보면,")
            parts += [f"- {f}" for f in st.facts]
        return "\n".join(parts)

    def _narrate(self, q: str, steps: list[StepOutput], warnings: list[str], caveats: list[str]) -> tuple[str, str, list[str]]:
        all_facts = [f for st in steps for f in st.facts]
        template = self._template(q, steps)
        if not (self.llm_ok and all_facts):
            return template, "template", []
        ok, why = policy.input_gate(self.llm.cfg, DATASETS.values())
        if not ok:
            return template, "template(전송 차단)", [why]
        ok, why = policy.llm_gate(self.llm.cfg, [st.result.dataset for st in steps], [st.result for st in steps])
        if not ok:                                  # 점검을 통과하지 못한 제한 데이터 결과는 외부 AI로 보내지 않음
            return template, "template(전송 차단)", [why]
        events = [w for w in warnings if w.startswith("사건:")]
        others = [w for w in warnings if not w.startswith("사건:")]
        user = (f"[질문]\n{q}\n\n[사실]\n" + "\n".join(f"- {f}" for f in all_facts) +
                "\n\n[관련 사건]\n" + ("\n".join(f"- {e[3:].strip()}" for e in events) or "- 없음") +
                "\n\n[알아 둘 점]\n" + "\n".join(f"- {c}" for c in (others + caveats)[:5]))
        try:
            text = self.llm.chat(NARRATE_SYSTEM, user).strip()
        except LLMError as e:
            return template, "template", [f"서술 생성 실패: {e}"]
        if len(text) < 10:
            return template, "template", ["LLM 서술이 비어 있어 템플릿 서술 사용"]
        bad = F.unverified_numbers(text, all_facts, warnings + caveats)
        if bad:
            return template, "template(검증 실패)", [f"LLM 서술에 근거 없는 수치 {bad[:5]}가 있어 템플릿 서술로 대체"]
        wrong_unit = F.unit_mismatches(text, all_facts, warnings + caveats)
        if wrong_unit:
            return template, "template(검증 실패)", [f"LLM 서술의 숫자 단위가 결과와 달라({wrong_unit[:3]}) 템플릿 서술로 대체"]
        probs = F.narration_problems(text, has_events=bool(events), context=user)
        if probs:
            return template, "template(검증 실패)", [f"LLM 서술 문제({', '.join(probs)})로 템플릿 서술로 대체"]
        # 숫자 목록은 화면의 결론·카드·근거 탭에 이미 있으므로 서술 뒤에 반복하지 않는다
        return F.tidy(text), "llm", []

    # ---------- 실행 ----------
    def ask(self, q: str, on_step=None) -> AgentResponse:
        """on_step(문구): 화면에 지금 단계를 알리는 콜백(선택). 예: '데이터를 조회하고 있어요'"""
        step = on_step or (lambda _msg: None)
        t0 = time.time()
        resp = AgentResponse(question=q, answer="")
        p = parse(q, self.latest_year)
        unknown = uncovered_terms(q)
        no_clue = weak_clue(p, unknown)
        talk = small_talk(q) if no_clue else None
        if talk:                                      # 인사·감사·사용법: 분석 없이 안내
            resp.answer, resp.plan_source = talk, "talk"
            resp.elapsed = time.time() - t0
            return resp
        # 규칙 우선. 규칙의 단서가 없거나 약하면 AI가 처음부터 해석(범위 밖 판단 포함)하고,
        # 단서는 충분하지만 이해하지 못한 단어가 남은 질문은 AI가 규칙 초안을 보정한다.
        specs: list[QuerySpec] = []
        input_ok, input_reason = policy.input_gate(self.llm.cfg, DATASETS.values())
        if not input_ok:
            resp.trace.append(input_reason)
        if self.llm_ok and input_ok and (no_clue or unknown):
            draft = None if no_clue else p.spec
            resp.trace.append("규칙 해석기의 데이터 단서가 없거나 약해 AI에게 해석을 맡김" if no_clue else
                              f"규칙 해석기가 이해하지 못한 단어({', '.join(unknown)})가 있어 AI가 해석을 보정")
            try:
                step("AI가 질문을 해석하고 있어요…")
                specs, note, oos = self._plan_with_correction(q, draft, unknown, resp)
                resp.plan_source = "llm"
                # 안전장치: 질문 속 실제 값(예: '노형동'·'한식 음식점업')이 들어 있는 데이터를 규칙이 골랐는데
                # AI가 그 값이 없는 다른 데이터로 바꾸면, 질문과 다른 데이터로 답하게 된다 → 규칙 해석을 쓴다.
                anchored = draft is not None and draft.filters and _value_hits(q, draft.dataset)
                if anchored and specs and all(sp.dataset != draft.dataset and not _value_hits(q, sp.dataset) for sp in specs):
                    resp.trace.append(f"AI가 질문의 값({', '.join(anchored[:3])})이 없는 데이터를 골라 규칙 해석을 사용")
                    specs, resp.plan_source = [], "rules(fallback)"
                    oos = False
                if oos:
                    # AI가 쓴 이유는 다른 문장과 같은 해요체·띄어쓰기로 맞춘다
                    resp.answer = f"이 질문은 지금 탑재된 데이터로 답하기 어려워요. ({F.tidy(note)})\n\n" + _scope_help()
                    resp.elapsed = time.time() - t0
                    return resp
            except Exception as e:
                resp.trace.append(f"AI 계획 실패 → 규칙 해석 사용: {e}")
                specs, resp.plan_source = [], "rules(fallback)"
        if not specs:
            if no_clue:                               # 규칙도 단서를 못 찾음: 엉뚱한 기본 분석 대신 정직하게 안내
                resp.answer = ("이 질문을 탑재된 데이터와 연결하지 못했어요. 어떤 데이터(카드 소비·와이파이 방문·버스·외식)를, "
                               "언제(예: 2025년 상반기)를 알고 싶은지 넣어 다시 물어봐 주세요.\n\n" + _scope_help() +
                               "\n\n예시: " + " · ".join(f"“{e}”" for e in EXAMPLE_QUESTIONS))
                resp.elapsed = time.time() - t0
                return resp
            specs, resp.reasons = [p.spec], p.reasons

        step("데이터를 조회하고 있어요…")
        for spec in specs:
            try:
                r = self.engine.run(spec)
            except ValueError as e:
                if resp.plan_source == "llm":  # LLM 명세가 틀렸으면 규칙 기반으로 한 번 더 시도
                    resp.trace.append(f"LLM 명세 실행 실패({e}) → 규칙 기반 재시도")
                    resp.reasons, resp.plan_source = p.reasons, "rules(fallback)"
                    try:
                        r = self.engine.run(p.spec)
                    except ValueError as e2:
                        resp.error = str(e2)
                        continue
                else:
                    resp.error = str(e)
                    continue
            resp.steps.append(StepOutput(r, F.extract(r)))
            resp.warnings += [w for w in r.warnings if w not in resp.warnings]
            resp.caveats += [c for c in r.dataset.caveats if c not in resp.caveats]
            resp.breaks += F.structural_breaks(r)
            for ev in related_events(r.dataset.key, r.spec.start, r.spec.end, r.coverage[1]):
                if ev not in resp.events:
                    resp.events.append(ev)
            resp.trace.append(f"실행: {r.dataset.title} · {r.spec.analysis} · {len(r.df)}행")

        if not resp.steps:
            resp.answer = f"분석을 실행하지 못했습니다: {resp.error}\n\n" + _scope_help()
        else:
            last = max(st.result.spec.end[:7] for st in resp.steps)
            first = min(st.result.spec.start[:7] for st in resp.steps)
            in_period = [ev for ev in resp.events if overlaps(ev, first, last)]
            notes = resp.warnings + resp.breaks + [f"사건: {ev.title}({ev.start}~): {ev.impact}" for ev in in_period]
            if self.llm_ok:
                step("쉬운 설명을 쓰고 있어요…")
            resp.answer, resp.narration_source, extra = self._narrate(q, resp.steps, notes, resp.caveats)
            resp.trace += extra
        resp.elapsed = time.time() - t0
        return resp


def _value_hits(q: str, key: str) -> list[str]:
    """질문에 그대로 들어 있는 이 데이터의 실제 값(두 글자 이상)."""
    ds = DATASETS.get(key)
    if ds is None:
        return []
    return [v for d in ds.dimensions.values() for v in d.values if len(v) >= 2 and v in q]


def needs_llm(p) -> bool:
    """규칙 해석 결과가 데이터 단서 없이 기본값으로 떨어졌는지(=LLM에 맡길 질문인지)."""
    return bool(p.reasons) and p.reasons[0].startswith("데이터 단서가 없어")


# 근거 약함 기준: 공개 데이터의 '서비스와 무관한 질문' 1,734개(spider-ko 검증셋, query-gating 시험셋)와
# 우리 평가 질문을 비교해 정했다. 우리 질문은 모두 점수 1.5 이상·모르는 단어 2개 이하였고,
# 무관한 질문은 대부분 점수 1 이하(데이터 키워드 없이 동의어만 겹침)이거나 모르는 단어 3개 이상이었다.
WEAK_SCORE, WEAK_UNKNOWN = 1.5, 3


def weak_clue(p, unknown: list[str]) -> bool:
    """단서가 우연히 겹친 것일 가능성이 큰가(예: '고등학생은 몇 명?'의 '학생'). 이런 질문은 단서 없음처럼 다룬다."""
    return needs_llm(p) or getattr(p, "score", 99) < WEAK_SCORE or len(unknown) >= WEAK_UNKNOWN


def _scope_help() -> str:
    lines = ["현재 답할 수 있는 데이터:"]
    for ds in DATASETS.values():
        lines.append(f"- {ds.title}: {ds.description}")
    return "\n".join(lines)
