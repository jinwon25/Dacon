"""물어봅서(제주 데이터 AI) - Streamlit 화면.  실행: streamlit run app.py

화면 구성 원칙(상용 분석 도구의 검증된 패턴을 참고)
- 답 먼저: 핵심 숫자 카드 → 쉬운 설명 → 차트 순서(지표 요약 카드형 BI 패턴)
- 해석 공개: 질문을 어떻게 이해했는지 칩으로 보여 주어 오해를 바로 알아챌 수 있게 함(검색형 BI의 해석 토큰 패턴)
- 근거 가까이: 데이터·SQL·주의점을 답 바로 아래 한 곳에 모음(출처 표시형 AI 검색 패턴)
- 대화는 시간순, 입력창은 하단 고정(채팅형 분석 도구 패턴)
"""
from __future__ import annotations

import json
import hashlib
import sys
import time
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from jeju_agent import ui  # noqa: E402
from jeju_agent import facts as F  # noqa: E402
from jeju_agent.agent import AgentResponse, JejuAgent  # noqa: E402
from jeju_agent.briefing import cross_check_cards, run_briefing  # noqa: E402
from jeju_agent.build_db import DB_PATH as DB  # noqa: E402
from jeju_agent.charts import figure, title as chart_title  # noqa: E402
from jeju_agent.events import overlaps  # noqa: E402
from jeju_agent.export_check import check as export_check, report_allowed  # noqa: E402
from jeju_agent import center_spec, importer, repro, policy  # noqa: E402
from jeju_agent.policy import CENTER_RESTRICTED, PUBLIC_FILE, SOURCE_LABEL  # noqa: E402
from jeju_agent.llm import LLM, LLMConfig  # noqa: E402
from jeju_agent.query import Engine  # noqa: E402
from jeju_agent.report import build_report  # noqa: E402
from jeju_agent.rules import parse  # noqa: E402
from jeju_agent.semantic import DATASETS  # noqa: E402
from jeju_agent.workspace import Workspace, clear_user_state  # noqa: E402
from jeju_agent.csv_export import for_spreadsheet  # noqa: E402

st.set_page_config(page_title="물어봅서 · 제주 데이터 AI", page_icon="🍊", layout="wide", initial_sidebar_state="auto")
st.markdown(ui.CSS, unsafe_allow_html=True)

# 묶음별 색: 감귤(소비)·바다(방문)·현무암(교통)·유채(외식)
GROUP_ICON = {"관광·소비": "shopping_bag", "방문": "travel_explore", "교통": "directions_bus", "외식": "restaurant"}
SUGGESTION_GROUPS = {
    "관광·소비": ["2025년 상반기 내국인 관광객과 외국인 카드 소비 전년 대비",
                    "외국인 국적별 카드 이용금액 최근 6개월 전년 대비",
                    "2025년 연령대별 카드 소비 비중"],
    "방문": ["와이파이 방문 형태별 이용자 추이",
              "2025년 9월 방문 형태별 와이파이 이용자"],
    "교통": ["청소년 버스 승차 추이",
              "버스 시간대별 승차 인원 비중",
              "202번 버스 이용 추이"],
    "외식": ["2024년 메뉴별 외식업 매출 상위 10개",
              "국수 외식 매출 추이"],
}
# 데이터 안내 탭의 '이런 걸 물어볼 수 있어요'(규칙 해석기로 바로 풀리는 질문만)
DATASET_EXAMPLES = {
    "card": ["2025년 상반기 내국인 관광객과 외국인 카드 소비 전년 대비", "2025년 연령대별 카드 소비 비중"],
    "wifi": ["와이파이 방문 형태별 이용자 추이", "2025년 9월 방문 형태별 와이파이 이용자"],
    "menu": ["2024년 메뉴별 외식업 매출 상위 10개", "2024년 가장 적게 팔린 메뉴 3개"],
    "bus": ["청소년 버스 승차 추이", "버스 요일별 승차 인원"],
    "bus_route": ["202번 버스 이용 추이", "2023년 이용객이 가장 많은 버스 노선 상위 5"],
}


def _pill_ask(key: str) -> None:
    """예시 질문 칩을 누르면 질문하기 탭에 답을 준비하고, 칩 선택은 바로 풀어 다시 누를 수 있게 한다."""
    q = st.session_state.get(key)
    if q:
        _ask_elsewhere(q)
    st.session_state[key] = None


def _ask_elsewhere(question: str) -> None:
    """다른 탭에서 누른 질문: 질문하기 화면으로 옮겨 답을 바로 보여 준다."""
    st.session_state.pending_q = question
    st.session_state.nav = "질문하기"


PLAN_LABEL = {"llm": "AI", "rules": "규칙", "rules(fallback)": "규칙(AI 실패 후 전환)"}
NARR_LABEL = {"llm": "AI 서술(수치 검증 통과)", "template": "정형 문장", "template(검증 실패)": "정형 문장(AI 서술이 수치 검증 실패)",
              "template(전송 차단)": "정형 문장(제한 데이터라 외부 AI로 보내지 않음)"}

# ---------- 준비 ----------
if not DB.exists():
    st.error("분석용 DB가 없습니다. 먼저 `python scripts/setup_data.py`를 실행하세요.")
    st.stop()


if "workspace" not in st.session_state:
    st.session_state.workspace = Workspace()
workspace: Workspace = st.session_state.workspace
workspace.activate()  # 규칙·AI·SQL·화면 모두 현재 세션의 사전만 본다.
IMPORTS = workspace.imports


IMPORT_KEYS = tuple(sorted(IMPORTS))
engine = workspace.engine(DB)


@st.cache_resource
def get_briefing():
    """데이터가 바뀌지 않으므로 브리핑은 한 번만 계산해 모든 접속자가 함께 쓴다(탑재 데이터 기준)."""
    base = Engine(DB)
    try:
        return run_briefing(base)
    finally:
        base.close()


@st.cache_resource
def get_briefing_figures():
    """브리핑 차트 6개도 한 번만 만든다. 데이터는 캐시돼 있어도 Plotly 그림을 매번 새로 만들면 0.6초가 들었다.
    Figure는 그리기 전용으로만 쓰고(st.plotly_chart는 바꾸지 않음) 접속자끼리 함께 쓴다."""
    return [figure(it.result, height=300, fixed=True) for it in get_briefing()]


def _answer_figure(result):
    """지난 답의 차트를 다시 그릴 때마다 새로 만들지 않는다(대화가 길수록 조작마다 느려졌다).
    결과 객체가 그대로일 때만 재사용: id는 지운 뒤 재사용될 수 있어 객체 동일성까지 확인한다."""
    cache = st.session_state.setdefault("_answer_figs", {})
    hit = cache.get(id(result))
    if hit is None or hit[0] is not result:
        hit = cache[id(result)] = (result, figure(result))
    return hit[1]

# ---------- 대화 목록(ChatGPT·Claude의 '새 대화·최근 대화') ----------
# 센터 PC는 여러 사람이 함께 쓰므로 대화는 이 브라우저 세션에만 두고 파일로 저장하지 않는다.
st.session_state.setdefault("chats", [{"id": 1, "history": []}])
st.session_state.setdefault("cur_chat", 1)


def current_history() -> list:
    for c in st.session_state.chats:
        if c["id"] == st.session_state.cur_chat:
            return c["history"]
    st.session_state.cur_chat = st.session_state.chats[0]["id"]
    return st.session_state.chats[0]["history"]


def _new_chat() -> None:
    st.session_state.nav = "질문하기"
    st.session_state._nav_last = "질문하기"
    st.session_state.focus_answer = False
    if not current_history():          # 이미 빈 대화면 그대로 쓴다
        return
    nid = max(c["id"] for c in st.session_state.chats) + 1
    st.session_state.chats.insert(0, {"id": nid, "history": []})
    st.session_state.cur_chat = nid


def _switch_chat(cid: int) -> None:
    st.session_state.cur_chat = cid
    st.session_state.nav = "질문하기"
    st.session_state._nav_last = "질문하기"
    st.session_state.focus_answer = True


def _clear_all() -> None:
    clear_user_state(st.session_state)
    st.toast("대화와 가져온 데이터를 모두 지웠어요. 다음 사람이 안심하고 쓸 수 있어요.", icon=":material/check_circle:")


FEEDBACK_LOG = ROOT / "data" / "feedback.jsonl"


def _log_feedback(key: str, resp) -> None:
    """평가·해석 방식만 기록한다. 공용 PC에서 질문 원문·업로드 이름·결과값을 보존하지 않는다."""
    v = st.session_state.get(key)
    if v is None:
        return
    rec = {"time": time.strftime("%Y-%m-%d %H:%M"), "rating": "좋아요" if v == 1 else "아쉬워요",
           "plan_source": resp.plan_source, "narration_source": resp.narration_source,
           "datasets": ["uploaded" if s.result.dataset.key.startswith("u_") else s.result.dataset.key for s in resp.steps]}
    try:
        with FEEDBACK_LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        st.toast("의견 고마워요. 더 나은 답을 만드는 데 쓸게요.", icon=":material/thumb_up:")
    except OSError:
        pass


# 탐색은 사이드바 한 곳에 둔다. 위젯 키는 유지해 기존 대화·화면 선택이 이어진다.
NAV_Q, NAV_B, NAV_D, NAV_U = "질문하기", "제주 경기 브리핑", "데이터 안내", "내 데이터 분석"
NAV_ICON = {NAV_Q: ":material/forum:", NAV_B: ":material/monitoring:", NAV_D: ":material/dataset:", NAV_U: ":material/upload_file:"}
st.session_state.setdefault("nav", NAV_Q)


def _keep_nav() -> None:
    """선택을 해제해도 마지막 화면을 유지한다."""
    if st.session_state.get("nav") is None:
        st.session_state.nav = st.session_state.get("_nav_last", NAV_Q)
    st.session_state._nav_last = st.session_state.nav
    st.session_state.focus_answer = st.session_state.nav == NAV_Q
    # 다른 화면으로 옮기면 이전 화면의 스크롤 위치에서 시작하지 않고 맨 위부터 보여 준다.
    st.session_state.scroll_top = st.session_state.nav != NAV_Q


def _open_import() -> None:
    st.session_state.nav = NAV_U
    st.session_state._nav_last = NAV_U


with st.sidebar:
    # 로고·이름을 누르면 다른 서비스처럼 첫 화면(질문하기, 빈 대화)으로 돌아간다. 지난 대화는 '최근 대화'에 남는다.
    st.button("물어봅서", key="sb-home", on_click=_new_chat, help="처음 화면으로")
    st.button("새 대화", icon=":material/edit_square:", key="sb-new", on_click=_new_chat, use_container_width=True)
    st.markdown("<div class='jj-side-h'>워크스페이스</div>", unsafe_allow_html=True)
    st.segmented_control("화면", [NAV_Q, NAV_B, NAV_D, NAV_U], key="nav", label_visibility="collapsed",
                         format_func=lambda n: f"{NAV_ICON[n]} {n}", selection_mode="single", on_change=_keep_nav)
    # 사이드바가 질문 처리보다 먼저 그려지므로, 지금 막 보낸 질문도 현재 대화의 제목으로 반영한다
    incoming = st.session_state.get("chat_q") or st.session_state.get("pending_q")

    def _title(c):
        if c["history"]:
            return c["history"][0].question
        return incoming if (incoming and c["id"] == st.session_state.cur_chat) else None
    used = [c for c in st.session_state.chats if _title(c)]
    st.markdown(f"<div class='jj-side-h sep'>최근 대화<span class='cnt'>{len(used)}</span></div>", unsafe_allow_html=True)
    if not used:
        st.markdown("<div class='jj-side-empty'>대화를 시작하면 여기에 표시돼요</div>", unsafe_allow_html=True)
    for c in used:
        title = _title(c)
        st.button(title[:40], key=f"chat-{c['id']}", help=title, use_container_width=True, icon=":material/chat_bubble:",
                  type="primary" if c["id"] == st.session_state.cur_chat else "secondary",
                  on_click=_switch_chat, args=(c["id"],))
    rows = []
    for ds in DATASETS.values():
        lo, hi = engine.coverage(ds.key)
        rows.append((ds.key, ds.title, lo, engine.true_max.get(ds.table, hi)))
    st.markdown("<div class='jj-side-h sep admin'>관리</div>", unsafe_allow_html=True)
    adv = st.expander("고급 설정 · 운영자용", icon=":material/tune:")
    with adv:
        options = ["ollama", "none", "openai"]
        default = LLMConfig().backend  # 환경변수 JEJU_LLM_BACKEND를 기본값으로 따른다
        backend = st.selectbox("AI 모델 연결", options, index=options.index(default) if default in options else 0,
                               format_func={"ollama": "로컬 AI (Ollama)", "none": "AI 없이 (규칙 기반)",
                                            "openai": "외부 API (OpenAI 호환)"}.get)
        model = st.text_input("모델 이름", LLMConfig().model, disabled=backend == "none")
        st.caption("로컬 AI가 꺼져 있거나 응답하지 않으면 자동으로 규칙 기반 모드로 동작합니다.")

# 소스 갱신 때 이전 세션의 구 LLM 객체를 재사용하지 않는다. 대화·업로드는 그대로 둔다.
key = (backend, model, IMPORT_KEYS, workspace.revision, LLM)
if st.session_state.get("agent_key") != key:
    st.session_state.agent = JejuAgent(engine, LLM(LLMConfig(backend=backend, model=model)))
    st.session_state.agent_key = key
agent: JejuAgent = st.session_state.agent

# 자동 실행 시 앱이 Ollama보다 먼저 켜질 수 있다. AI가 미연결이면 30초마다 다시 확인해 연결되면 바로 쓴다.
if backend != "none" and not agent.llm_ok:
    now = time.time()
    if now - st.session_state.get("llm_probe_at", 0) > 30:
        st.session_state.llm_probe_at = now
        agent.llm_ok, agent.llm_status = agent.llm.available()

_input_ok, _input_reason = policy.input_gate(agent.llm.cfg, DATASETS.values())
_base = [k for k in DATASETS if not k.startswith("u_")]
_lo = min(engine.coverage(k)[0] for k in _base)
_hi = max(engine.true_max.get(DATASETS[k].table, engine.coverage(k)[1]) for k in _base)
_hero = f"제주빅데이터센터 데이터 {len(_base)}종, {_lo:%Y.%m}–{_hi:%Y.%m}" + (f" · 내 데이터 {len(IMPORTS)}종" if IMPORTS else "")
with adv:
    if not _input_ok:
        st.caption(_input_reason)
    st.markdown(ui.system_check(engine, agent, DB, ROOT), unsafe_allow_html=True)
    if not agent.llm_ok and backend != "none":
        st.caption(agent.llm_status)
with st.sidebar:
    # 덜 쓰는 기능은 맨 아래(Slack·ClickUp): 공용 PC를 위한 대화 지우기, 출처 안내
    if used or IMPORTS or st.session_state.get("u_prof") is not None:
        with st.popover("대화·데이터 지우기", icon=":material/delete_sweep:", use_container_width=True):
            st.markdown(ui.clear_panel(len(used), len(IMPORTS), st.session_state.get("u_prof") is not None),
                        unsafe_allow_html=True)
            st.button("모두 지우기", key="sb-clear-confirm", on_click=_clear_all, type="primary", icon=":material/delete:")
    st.markdown(ui.side_footer(), unsafe_allow_html=True)
    # Streamlit 문서는 lang="en"으로 시작한다. 한국어로 알려야 줄바꿈·글꼴 선택·화면 읽기 프로그램 발음이 맞는다.
    # 사이드바 접기·펼치기 버튼은 Streamlit이 이름(aria-label) 없이 그려 화면 읽기 프로그램이 '버튼'으로만 읽는다.
    # 감시 코드는 부모 문서에 한 번만 심는다(이 iframe은 다시 그릴 때 사라질 수 있어 그 안에서 돌리면 멈춘다).
    components.html("""<script>
        const d = window.parent.document;
        d.documentElement.lang = 'ko';
        if (!d.getElementById('jj-a11y-names-v4')) {
          const s = d.createElement('script');
          s.id = 'jj-a11y-names-v4';
          // 업로드 상자의 영어 문구도 실제 글자를 한국어로 바꾼다(화면 읽기·복사에서도 한국어). 화면 표시는 CSS가 맡는다.
          s.textContent = `(() => {
            const pairs = [['[data-testid="stSidebarCollapseButton"] button', '사이드바 접기'],
                           ['[data-testid="stSidebarCollapsedControl"] button', '사이드바 펼치기'],
                           ['[data-testid="stChatInputSubmitButton"]', '보내기']];   // 아이콘만 있는 전송 버튼
            const texts = [['[data-testid="stFileUploaderDropzoneInstructions"] div > span', 'CSV 파일을 여기로 끌어다 놓으세요'],
                           ['[data-testid="stFileUploaderDropzoneInstructions"] div > small', '파일당 200MB · CSV(UTF-8·CP949)'],
                           ['[data-testid="stFileUploaderDropzone"] button', '파일 선택']];
            const name = () => {
              for (const [sel, label] of pairs) { const b = document.querySelector(sel);
                if (b && b.getAttribute('aria-label') !== label) { b.setAttribute('aria-label', label); b.title = label; } }
              for (const [sel, text] of texts) for (const el of document.querySelectorAll(sel))
                if (el.children.length === 0 && el.textContent !== text) el.textContent = text;
              for (const i of document.querySelectorAll('[data-testid="stFileUploaderDropzoneInput"]:not([aria-label])'))
                i.setAttribute('aria-label', 'CSV 파일 선택');   // 숨은 파일 입력에도 이름(화면 읽기 프로그램)
            };
            name(); new MutationObserver(name).observe(document.body, {childList: true, subtree: true});
          })();`;
          d.head.appendChild(s);
        }
        </script>""", height=0, tab_index=-1)


# ---------- 이어서 물어보기 ----------
SUBJECT = {"card": "카드 소비", "wifi": "와이파이 이용자", "menu": "외식업 매출", "bus": "버스 승차", "bus_route": "버스 이용"}


def followups(resp: AgentResponse, limit: int = 3) -> list[str]:
    """마지막 답에서 자연스럽게 이어질 질문. 규칙 해석기가 같은 데이터로 풀어내는 질문만 남긴다."""
    r = resp.steps[0].result
    sp, key = r.spec, r.dataset.key
    subj = SUBJECT.get(key, r.dataset.measure_label)
    # 묶음 비교 대상은 '내국인 관광객·외국인'처럼 가운뎃점으로 잇는다(규칙 해석기는 띄어쓰기와 같게 읽는다)
    who = "·".join(sp.segments) if sp.segments else " ".join(
        F.dim_value(k, v) for k, vs in F.user_filters(r.dataset, sp.filters).items() for v in vs[:1])
    who = (who + " ").lstrip()
    cands = []
    if sp.analysis == "compare_yoy":
        cands.append(f"{who}{subj} 월별 추이")
    if sp.analysis == "trend":
        cands.append(f"{who}{subj} 최근 6개월 전년 대비")
    if sp.analysis in ("breakdown", "share") and not r.df.empty:
        lab = next((c for c in r.df.columns if c not in ("period", "value", "share_pct")), None)
        if lab:
            top = r.df.sort_values("value", ascending=False)
            name = next((str(v) for v in top[lab] if str(v) not in F.UNINFORMATIVE), None)
            if name and lab not in ("weekday",):   # '수 버스 승차 추이'처럼 요일 한 글자는 질문이 되지 않음
                cands.append(f"{name}{'번' if lab == 'route' else ''} {subj} 추이")
    if key == "card" and "time_type" not in sp.group_by:
        cands.append(f"{who}{subj} 시간대별 비중")
    if key == "card" and "age_range" not in sp.group_by:
        cands.append(f"{who}연령대별 카드 소비 비중")
    if key == "bus" and "weekday" not in sp.group_by:
        cands.append("버스 요일별 승차 인원")
    out = []
    for c in cands:
        try:
            if parse(c, agent.latest_year).spec.dataset == key and c != resp.question and c not in out:
                out.append(c)
        except Exception:
            continue
    return out[:limit]


# ---------- 공통 렌더링 ----------
def _table_config(r) -> dict:
    """결과표: 컬럼을 한글 라벨로, 순위·비중 표의 값에는 표 안 막대를 붙여 크기를 바로 비교하게 한다
    (대화형 분석 화면의 '표 안 막대' 패턴 참고. 숫자는 그대로 보여 막대는 보조 수단)."""
    df, ds = r.df, r.dataset
    cfg = {c: st.column_config.TextColumn(ds.dimensions[c].label) for c in df.columns if c in ds.dimensions}
    if "segment" in df.columns:          # 묶음 비교('내국인 관광객'·'외국인')의 묶음 이름 열도 한글 제목으로
        cfg["segment"] = st.column_config.TextColumn("비교 대상")
    unit = f" ({ds.unit})" if ds.unit else ""
    if "period" in df.columns:
        cfg["period"] = st.column_config.DateColumn("기간", format="YYYY-MM" if r.spec.time_grain != "day" else "YYYY-MM-DD")
    if "value" in df.columns and r.spec.analysis in ("breakdown", "share") and len(df) > 1:
        vmax = float(pd.to_numeric(df["value"], errors="coerce").max() or 0)
        if vmax > 0:
            cfg["value"] = st.column_config.ProgressColumn(ds.measure_label + unit, min_value=0, max_value=vmax,
                                                           format="localized")
    elif "value" in df.columns:
        cfg["value"] = st.column_config.NumberColumn(ds.measure_label + unit, format="localized")
    for c, lab in (("cur", "이번"), ("prev", "작년 같은 기간"), ("diff", "차이")):
        if c in df.columns:
            cfg[c] = st.column_config.NumberColumn(lab + unit, format="localized")
    for c, lab in (("change_pct", "증감률(%)"), ("share_pct", "비중(%)")):
        if c in df.columns:
            cfg[c] = st.column_config.NumberColumn(lab, format="%.1f")
    return cfg


def render_result(resp: AgentResponse, idx: int) -> None:
    """도민이 읽는 순서: 한 줄 결론 → 숫자 카드 → 쉬운 설명 → 차트 → 알아 두세요 → (필요하면) 근거."""
    if not resp.steps:
        st.markdown(resp.answer)
        return
    st.markdown(f"<div id='answer-{st.session_state.cur_chat}-{idx}' tabindex='-1' aria-label='답변 요약'></div>"
                + ui.chips(resp.steps[0].result, resp.plan_source), unsafe_allow_html=True)
    for stp in resp.steps:
        st.markdown(ui.answer_headline(F.headline(stp.result)) + ui.kpi_cards(stp.result), unsafe_allow_html=True)
    if resp.narration_source == "llm":  # 수치 검증을 통과한 AI 설명만 보여 준다(정형 문장은 근거 탭으로)
        st.markdown(ui.ai_explain(resp.answer), unsafe_allow_html=True)
    for i, stp in enumerate(resp.steps):
        fig = _answer_figure(stp.result)
        if fig is not None:
            st.markdown(ui.chart_title(chart_title(stp.result)), unsafe_allow_html=True)
            st.plotly_chart(fig, use_container_width=True, key=f"fig-{idx}-{i}", theme=None,
                            config={"displayModeBar": False})
    first = min(stp.result.spec.start[:7] for stp in resp.steps)
    last = max(stp.result.spec.end[:7] for stp in resp.steps)
    in_ev = [ev for ev in resp.events if overlaps(ev, first, last)]
    later = [ev for ev in resp.events if ev not in in_ev]
    tips = list(dict.fromkeys(t for stp in resp.steps for t in ui.tips(stp.result)))
    st.markdown(ui.know_box(tips, resp.breaks, in_ev, later, F.period_ko(first, last)), unsafe_allow_html=True)
    with st.expander("근거와 처리 과정 보기"):
        t0, t1, t2, t3, t4 = st.tabs(["숫자 근거", "데이터·결과표", "실행한 SQL", "해석 주의점", "처리 과정"])
        with t0:
            st.caption("화면의 결론과 카드는 아래 숫자에서 나왔어요. 모두 결과표 값을 그대로 옮긴 거예요.")
            for stp in resp.steps:
                st.markdown("\n".join(f"- {f}" for f in stp.facts))
            if resp.narration_source != "llm" and resp.narration_source != "template":
                st.caption(NARR_LABEL.get(resp.narration_source, resp.narration_source))
        with t1:
            for i, stp in enumerate(resp.steps):
                r = stp.result
                st.markdown(f"**{r.dataset.title}** · {r.dataset.provider} · [원본 보기]({r.dataset.source_url})  \n"
                            f"<span class='jj-small'>제공 기간 {r.coverage[0]} ~ {r.coverage[1]} · 분석 기간 {r.spec.start} ~ "
                            f"{r.spec.end} · 단위 {r.dataset.unit}</span>", unsafe_allow_html=True)
                st.dataframe(r.df, use_container_width=True, hide_index=True, column_config=_table_config(r))
                chk = export_check(r)       # 공식 Q&A Q08: 10 미만 셀·합계 역산 위험 자가 점검(반출 승인 아님)
                show = {"pass": st.success, "info": st.info, "warn": st.warning, "block": st.error}[chk.status]
                show(f"**{chk.summary()}** · {chk.source}\n\n" + "\n".join(f"- {x}" for x in chk.reasons + chk.notes))
                b1, b2, _ = st.columns([1.3, 1.6, 4])
                csv_file = for_spreadsheet(r.df) if chk.ok else None
                b1.download_button("결과표 CSV 받기", csv_file.data if csv_file else b"",
                                   file_name=f"jeju_{r.dataset.key}_{idx}_{i}.csv", key=f"dl-{idx}-{i}",
                                   disabled=not chk.ok)
                if csv_file and csv_file.text_cells:
                    st.caption(f"CSV에서 수식으로 읽힐 수 있는 문자값 {csv_file.text_cells}개를 텍스트로 저장해요. 분석 수치는 그대로예요.")
                # 조건값이 들어갈 수 있으므로 재현 파일에도 같은 내보내기 점검을 적용한다.
                b2.download_button("재현 스크립트(.py) 받기", repro.script(r, IMPORTS.get(r.dataset.key)).encode("utf-8"),
                                   file_name=f"재현_{r.dataset.key}_{idx}_{i}.py", key=f"py-{idx}-{i}",
                                   disabled=not chk.ok,
                                   help="이 결과표를 같은 데이터·SQL로 다시 계산하는 파이썬 파일이에요")
        with t2:
            for stp in resp.steps:
                st.code(stp.result.sql, language="sql")
                st.caption(f"매개변수: {[str(p) for p in stp.result.params]}")
        with t3:
            for w in resp.breaks + resp.warnings + resp.caveats:
                st.markdown(f"- {w}")
            for ev in resp.events:
                st.markdown(f"- {ev.title}: {ev.impact} (출처: {ev.source})")
        with t4:
            st.markdown(f"- 질문 해석: **{PLAN_LABEL.get(resp.plan_source, resp.plan_source)}**, "
                        f"답변 문장: **{NARR_LABEL.get(resp.narration_source, resp.narration_source)}** · "
                        f"소요 {resp.elapsed:.1f}초")
            for t in resp.reasons + resp.trace:
                st.markdown(f"- {t}")
            for stp in resp.steps:
                st.code(json.dumps(stp.result.spec.to_dict(), ensure_ascii=False, indent=1), language="json")
    # 답이 모두 끝난 뒤 맨 아래 동작 줄(ChatGPT·Claude·Perplexity 방식)
    action_bar(resp, idx, build_report(resp, in_ev, later))


@st.fragment
def action_bar(resp, idx: int, report_html: str) -> None:
    """다시 묻기 · 좋아요/싫어요 · 보고서로 저장. 부분 갱신(st.fragment)이라 👍를 눌러도 차트까지 다시 그리지 않는다."""
    cid = st.session_state.cur_chat
    st.markdown("<div class='jj-actbar-line'></div>", unsafe_allow_html=True)
    with st.container(key=f"answer-actions-{cid}-{idx}"):
        acts = st.columns([1.3, 1.0, 1.7], gap="small", vertical_alignment="center")
        if acts[0].button("다시 묻기", key=f"again-{cid}-{idx}", icon=":material/refresh:", type="tertiary",
                          help="같은 질문을 한 번 더 물어 새 답을 받아요"):
            st.session_state.pending_q = resp.question
            st.rerun()                               # 새 답은 화면 전체를 다시 그려야 하므로 앱 전체 갱신
        with acts[1]:
            fk = f"fb-{cid}-{idx}"
            st.feedback("thumbs", key=fk, on_change=_log_feedback, args=(fk, resp))
        acts[2].download_button("보고서로 저장", report_html.encode("utf-8"), file_name=f"물어봅서_보고서_{idx + 1}.html",
                                mime="text/html", key=f"rep-{cid}-{idx}", icon=":material/download:", type="tertiary",
                                disabled=not report_allowed(resp),
                                help="결론·숫자·근거를 인쇄용 파일로 내려받아요")
    if not report_allowed(resp):
        st.caption("센터 내 제한 데이터의 반출 기준을 확인할 수 없어 보고서 저장을 멈췄어요. 센터에 반출 심사를 신청하세요.")


# 화면 전환: st.tabs는 선택 상태를 서버에 두지 않아, 다시 그릴 때 첫 탭으로 돌아가는 일이 있었다.
# 선택 화면만 그린다. 상단 바는 현재 위치·데이터·도움말을 맡고 탐색은 사이드바에서 한다.
NAV = st.session_state.get("nav") or NAV_Q
# 지금 그리는 화면을 기록한다. 코드가 화면을 바꾼 경우(가져오기 뒤 질문하기 등)에도, 선택된 메뉴를 다시 눌러
# 선택이 풀렸을 때 이전 화면이 아니라 지금 화면에 머문다.
st.session_state._nav_last = NAV
with st.container(key="page-header"):
    heading, tools = st.columns([3, 2], vertical_alignment="center")
    with heading:
        st.markdown(ui.workspace_header(NAV), unsafe_allow_html=True)
    with tools:
        with st.container(key="header-tools"):
            state_label = ("외부 전송 차단" if not _input_ok else "로컬 AI" if backend == "ollama" and agent.llm_ok
                           else "외부 AI" if backend == "openai" and agent.llm_ok else "규칙 기반")
            st.markdown(ui.connection_badge(state_label), unsafe_allow_html=True)
            with st.popover(f"데이터 {len(rows)}종", icon=":material/database:"):
                st.markdown(ui.data_panel(_hero, rows), unsafe_allow_html=True)
            with st.popover("이용 안내", icon=":material/help:"):
                st.markdown(ui.help_panel("2025년 상반기 외국인 카드 소비 전년 대비"), unsafe_allow_html=True)
BOT_AVATAR = "🍊"

# ---------- 질문하기 ----------
def _pick(question: str) -> None:
    st.session_state.pending_q = question


PLACEHOLDER = "제주 데이터에 대해 물어보세요"


def composer() -> None:
    st.chat_input(PLACEHOLDER, key="chat_q")
    st.markdown(ui.disclaimer(), unsafe_allow_html=True)


if NAV == NAV_Q:
    # 탭 안의 입력창은 호출 위치에 그려지므로, 값은 먼저 읽는다.
    # 예시·이어서 물어보기 버튼은 콜백으로 받아, 다시 그릴 때 답이 바로 보이게 한다.
    q = st.session_state.get("chat_q") or st.session_state.pop("pending_q", None)
    history = current_history()

    if not history and not q:
        # 소개·질문·예시는 하나의 시작 작업대. 데이터·브리핑의 넓은 본문에는 영향을 주지 않는다.
        with st.container(key="home-workspace"):
            st.markdown(ui.greeting(), unsafe_allow_html=True)
            with st.container(key="home-composer", border=True):
                st.chat_input(PLACEHOLDER, key="chat_q")
                with st.container(key="composer-tools"):
                    st.button("내 데이터 분석", key="home-upload", icon=":material/attach_file:",
                              type="tertiary", on_click=_open_import)
                    st.markdown("<span class='jj-composer-hint'>기간과 대상을 함께 적으면 더 정확해요</span>", unsafe_allow_html=True)
            st.markdown(ui.disclaimer(), unsafe_allow_html=True)
            st.markdown("<h2 class='jj-suggestions-title'>이런 질문으로 시작해 보세요</h2>", unsafe_allow_html=True)
            with st.container(key="home-examples"):
                cols = st.columns(len(SUGGESTION_GROUPS))
                for c, (group, qs) in zip(cols, SUGGESTION_GROUPS.items()):
                    with c:
                        with st.container(key=f"suggestion-card-{ui.GROUP_THEME[group]}"):
                            st.markdown(ui.suggestion_heading(group, GROUP_ICON[group]), unsafe_allow_html=True)
                            st.button(qs[0], key=f"sg-{group}-0", use_container_width=True, on_click=_pick, args=(qs[0],),
                                      icon=":material/arrow_outward:")
            with st.expander("예시 질문 더 보기"):
                for group, qs in SUGGESTION_GROUPS.items():
                    for i, s_ in enumerate(qs[1:], 1):
                        st.button(s_, key=f"sg-{group}-{i}", use_container_width=True, on_click=_pick, args=(s_,))
            st.markdown(ui.steps(), unsafe_allow_html=True)
            st.markdown(ui.JEJU_SCENE, unsafe_allow_html=True)
    else:
        with st.container(key="conversation"):
            top = st.columns([6, 1])
            with top[1]:
                st.button("새 대화", icon=":material/edit_square:", type="tertiary", on_click=_new_chat, key="new-chat",
                          use_container_width=True)
            for idx, resp in enumerate(history):
                st.markdown(ui.question(resp.question), unsafe_allow_html=True)
                with st.chat_message("assistant", avatar=BOT_AVATAR):
                    render_result(resp, idx)
            if q:
                st.markdown(ui.question(q), unsafe_allow_html=True)
                with st.chat_message("assistant", avatar=BOT_AVATAR):
                    holder = st.empty()
                    with holder.status("숫자 찾는 중이우다…", expanded=False) as stat:
                        try:
                            resp = agent.ask(q, on_step=lambda m: stat.update(label=m))
                        except Exception as e:  # 예상하지 못한 오류도 도민에게는 쉬운 안내로 보여 주고 대화는 이어간다
                            resp = AgentResponse(question=q, answer=(
                                "이 질문은 처리하지 못했어요. 데이터 종류와 기간을 넣어 다시 물어봐 주세요. "
                                "예: “2025년 상반기 외국인 카드 소비 작년보다 늘었어?”\n\n"
                                f"(운영자용 정보: {type(e).__name__})"), error=str(e))
                    holder.empty()
                    history.append(resp)
                    render_result(resp, len(history) - 1)
            # 마지막 답 아래: 이어서 물어보기(규칙 해석기로 실제 풀리는 질문만)
            if history and history[-1].steps:
                fus = followups(history[-1])
                if fus:
                    st.markdown("<div class='jj-follow-h'>이어서 물어보기</div>", unsafe_allow_html=True)
                    fc = st.columns(3)  # 개수와 상관없이 같은 폭(하나일 때 전체 폭으로 늘어나지 않게)
                    for i, (c, f) in enumerate(zip(fc, fus)):
                        c.button(f, key=f"fu-{len(history)}-{i}", icon=":material/subdirectory_arrow_right:",
                                 use_container_width=True, on_click=_pick, args=(f,))
            if history and history[-1].steps:
                st.markdown(f"<div class='jj-jump'><a href='#answer-{st.session_state.cur_chat}-{len(history)-1}' "
                            "target='_self'>최근 답변 결론부터 보기 ↑</a></div>", unsafe_allow_html=True)
        composer()
        focus = st.session_state.pop("focus_answer", False)
        if history and history[-1].steps and (q or focus):
            anchor = json.dumps(f"answer-{st.session_state.cur_chat}-{len(history)-1}")
            # shortcut: Streamlit 1.45의 iframe에서 결과에 초점을 옮긴다. DOM 변경 시 위의 앵커 링크로도 이동 가능하다.
            components.html(f"""<script>
                setTimeout(() => {{
                    const result = window.parent.document.getElementById({anchor});
                    if (result) {{ result.focus({{preventScroll:true}}); result.scrollIntoView({{block:'start',behavior:'instant'}}); }}
                }}, 250);
                </script>""", height=0, tab_index=-1)

# ---------- 브리핑 ----------
# Tableau Pulse·Google Analytics 인사이트·금융 앱 소비 리포트 패턴: 한눈에 요약 → 핵심 카드 → 교차 검증 → 주제별 상세
if NAV == NAV_B:
    items = get_briefing()
    st.markdown("<h1 class='jj-section'>제주 관광·생활 경기 브리핑</h1>"
                "<div class='jj-small'>소비·방문·교통·외식 데이터마다 가장 최근 6개월을 작년 같은 기간과 비교했어요.</div>",
                unsafe_allow_html=True)
    heads = [(it, *ui.headline(it.result)) for it in items]
    heads = [(it, who, chg) for it, who, chg in heads if chg is not None]
    if heads:
        checks = cross_check_cards(items)
        lines = ["카드는 소비액, 와이파이는 접속 이용자, 버스는 승차 인원, 외식은 매출액을 비교해요.",
                 "데이터마다 최신 기간이 달라요. 각 카드의 측정값과 비교 기간을 확인하세요."]
        if checks:
            lines.append(f"데이터끼리 방향이 엇갈리는 곳이 {len(checks)}건 있어요. 아래 '교차 검증'을 먼저 확인하세요.")
        st.markdown(ui.glance(lines), unsafe_allow_html=True)
        st.markdown("<div class='jj-bcards'>" + "".join(
            ui.brief_card(ui.DATASET_ICON.get(it.result.dataset.key, "📄"), it.title, who, chg,
                          measure=it.result.dataset.measure_label, key=it.result.dataset.key, period=
                          F.period_ko(it.result.spec.start, it.result.spec.end)) for it, who, chg in heads) + "</div>",
                    unsafe_allow_html=True)
    else:
        checks = cross_check_cards(items)

    if checks:
        st.markdown("<h2 class='jj-section gap'>교차 검증: 데이터끼리 말이 맞는가?</h2>"
                    "<div class='jj-small'>서로 다른 데이터의 지표가 엇갈리면 한쪽만 보고 결론 내리지 않도록 알려 드려요.</div>",
                    unsafe_allow_html=True)
        for c in checks:
            st.markdown(ui.check_card(c), unsafe_allow_html=True)

    st.markdown("<h2 class='jj-section gap'>주제별 자세히 보기</h2>", unsafe_allow_html=True)
    figs = get_briefing_figures()
    for row in range(0, len(items), 2):
        cs = st.columns(2)
        for j, (c, it) in enumerate(zip(cs, items[row:row + 2])):
            with c.container(border=True):
                meta = f"{F.period_ko(it.result.spec.start, it.result.spec.end)}, 작년 같은 기간과 비교 (출처: {it.result.dataset.title})"
                st.markdown(ui.brief_detail_head(ui.DATASET_ICON.get(it.result.dataset.key, "📄"), it.title, meta, it.result),
                            unsafe_allow_html=True)
                fig = figs[row + j]
                if fig is not None:
                    st.plotly_chart(fig, use_container_width=True, key=f"bf-{row}-{it.title}", theme=None,
                                    config={"displayModeBar": False})
                st.button("이 주제 자세히 묻기", key=f"bq-{row}-{it.title}", icon=":material/arrow_forward:",
                          type="tertiary", on_click=_ask_elsewhere, args=(it.question,))

# ---------- 데이터 안내 ----------
# 공공데이터포털·Kaggle 데이터 카드 패턴: 요약 타일 → 데이터 카드(설명·기간·나눠 볼 기준·예시 질문·주의점)
if NAV == NAV_D:
    import datetime as _dt
    BASE = [ds for ds in DATASETS.values() if not ds.key.startswith("u_")]   # 가져온 데이터는 '내 데이터 분석' 탭에
    cov = {ds.key: (engine.coverage(ds.key)[0], engine.true_max.get(ds.table, engine.coverage(ds.key)[1]))
           for ds in BASE}
    first, last = min(v[0] for v in cov.values()), max(v[1] for v in cov.values())
    st.markdown("<h1 class='jj-section'>탑재된 데이터</h1>"
                "<div class='jj-small'>모두 제주데이터허브에 공개된 제주빅데이터센터 데이터예요. 예시 질문을 누르면 바로 답을 받아 볼 수 있어요.</div>"
                + ui.stat_tiles([("database", "데이터", f"{len(BASE)}종"),
                                 ("calendar_month", "제공 기간", f"{first:%Y.%m} – {last:%Y.%m}"),
                                 ("account_balance", "출처", "제주데이터허브")]), unsafe_allow_html=True)
    span_lo, span_hi = _dt.date(2018, 1, 1), _dt.date(2025, 12, 31)
    total = (span_hi - span_lo).days
    # 행마다 열을 만들어 화면의 좌→우 순서와 DOM·키보드·모바일 읽기 순서를 맞춘다.
    for row in range(0, len(BASE), 2):
        dcols = st.columns(2)
        for c, ds in zip(dcols, BASE[row:row + 2]):
            lo, hi = cov[ds.key]
            left = max(0, (lo - span_lo).days) / total * 100
            width = max(2.0, (min(hi, span_hi) - max(lo, span_lo)).days / total * 100)
            with c.container(border=True, key=f"dcard-{ui.THEME_OF.get(ds.key, 'basalt')}-{ds.key}"):
                st.markdown(ui.dataset_card(ds, lo, hi, left, width), unsafe_allow_html=True)
                st.pills("이런 걸 물어볼 수 있어요", DATASET_EXAMPLES.get(ds.key, []), key=f"dx-{ds.key}",
                         on_change=_pill_ask, args=(f"dx-{ds.key}",))
                with st.expander("해석할 때 주의할 점"):
                    for caveat in ds.caveats:
                        st.markdown(f"- {caveat}")

# ---------- 내 데이터 분석(센터에서 받은 CSV) ----------
ROLE_KO = {"time": "기간", "measure": "측정값(합산)", "dim": "구분(나눠 보기)", "skip": "쓰지 않음"}
ROLE_EN = {v: k for k, v in ROLE_KO.items()}


def _remove_import(k: str) -> None:
    workspace.remove(k)
    st.toast("가져온 데이터를 지웠어요.", icon=":material/delete:")


def _prepare_import() -> None:
    """'분석 준비하기' 콜백. 화면을 다시 그리기 전에 등록해, 같은 탭에 머문 채 결과가 바로 보이게 한다."""
    import dataclasses
    ss = st.session_state
    prof, form = ss.get("u_prof"), ss.get("u_form") or {}
    if prof is None:
        return
    roles, labels = form.get("roles", {}), form.get("labels", {})
    cols = [dataclasses.replace(c, role=c.role if (c.role == "time" or roles.get(c.name) == "time")
                                else roles.get(c.name, c.role)) for c in prof.columns]
    measure = ss.get("u_measure")
    measure = measure if measure in labels else None
    try:
        imp = importer.build(dataclasses.replace(prof, columns=cols), (ss.get("u_title") or "내 데이터").strip(), measure,
                             (ss.get(f"u_unit_{ss.get('u_measure')}") or "").strip(), labels, ss.get("u_src", CENTER_RESTRICTED),
                             exclude_holiday=ss.get("u_hol", True))
        key, n = imp.dataset.key, 2
        while key in IMPORTS and IMPORTS[key].dataset.title != imp.dataset.title:   # 다른 데이터와 키가 겹치면 번호를 붙임
            key = f"{imp.dataset.key}_{n}"
            n += 1
        if key != imp.dataset.key:
            imp.dataset.key = imp.dataset.table = key
        imp.summary["files"] = list(ss.get("u_files") or [])      # 재현 스크립트용 파일 이름(내용은 남기지 않음)
        workspace.put(imp)
        # 준비가 끝나면 첫 분석(월별 추이)을 바로 실행해 '질문하기' 탭에 보여 준다(무엇을 물을지 몰라도 시작할 수 있게)
        ss.pending_q = importer.example_questions(imp.dataset, imp.dataset_latest_year)[0]
        ss.nav = "질문하기"
        st.toast(f"'{imp.dataset.title}' 준비 완료! 첫 분석을 띄웠어요. "
                 "더 물어볼 질문은 ‘내 데이터 분석’에 있어요.", icon=":material/check_circle:")
    except Exception as e:
        ss.u_error = str(e)


if NAV == NAV_U:
    st.markdown("<h1 class='jj-section'>내 데이터 분석</h1>"
                "<div class='jj-small'>센터에서 받은 CSV를 올리면 바로 질문할 수 있게 준비해요.</div>"
                + ui.import_steps()
                + ui.trust_chips([("lock", "이 PC 메모리에만 보관"), ("delete_sweep", "지우기 전에 지울 범위를 먼저 보여 줘요"),
                                  ("menu_book", f"센터 명세서({center_spec.version().split(',')[0]})로 자동 한글화"),
                                  ("functions", "평균·비율은 자동으로 합산 제외")]), unsafe_allow_html=True)
    # 단계마다 같은 모양의 상자 하나(1 찾기 → 2 내려받기 → 3 올리기 → 4 준비·질문)를 위에서 아래로
    with st.container(border=True, key="ustep-1"):
        st.markdown(ui.step_head(1, "받을 데이터 찾기", "센터 데이터 71종 중에서 골라 드려요"), unsafe_allow_html=True)
        need = st.text_input("무엇이 궁금하세요?", placeholder="예: 노형동 음식점 카드 매출, 애월읍 유동인구, 버스 정류장 이용객",
                             key="u_need", label_visibility="collapsed")
        if need.strip():
            recs = center_spec.recommend(need, 4)
            if not recs:
                st.info("맞는 데이터를 찾지 못했어요. '매출', '유동인구', '버스'처럼 다른 낱말로 적어 보세요.")
            st.markdown("<div class='jj-recs'>" + "".join(ui.rec_card(r) for r in recs) + "</div>", unsafe_allow_html=True)
            if recs:
                st.caption("같은 이름에 _v01·_v02가 있으면 계속 갱신되는 _v02를 고르세요. 추천은 명세서 낱말 비교 결과라 "
                           "최종 선택 전 명세서 설명을 확인하세요.")
        else:
            st.caption(f"제주빅데이터센터 데이터 명세서({center_spec.version()}, 공개 자료)에서 데이터 이름·항목·반출 가능 여부를 찾아요.")
    with st.container(border=True, key="ustep-2"):
        st.markdown(ui.step_head(2, "센터에서 내려받기", "이미 CSV가 있으면 3단계로 가세요"), unsafe_allow_html=True)
        st.markdown(ui.todo_list([("badge", "센터 담당자에게 데이터 번호·이름·필요 기간을 알려 주세요"),
                                  ("calendar_month", "센터 조회 메뉴에서 한 달씩 CSV로 받아요"),
                                  ("folder_open", "미리 요청했다면 바탕화면 ‘요청파일’ 폴더를 확인하세요")]),
                    unsafe_allow_html=True)
    with st.container(border=True, key="ustep-3"):
        st.markdown(ui.step_head(3, "파일 올리기", "한 달씩 받은 파일을 한꺼번에"), unsafe_allow_html=True)
        ups = st.file_uploader("CSV 파일 올리기 (UTF-8 또는 CP949)", type=["csv"], key="u_file", accept_multiple_files=True,
                               label_visibility="collapsed")
        st.caption("여러 달 파일을 한 번에 골라도 돼요. 컬럼 구성이 같은 파일끼리 합쳐요.")
    up = ups[0] if ups else None
    if up is not None:
        fid = tuple((u.name, hashlib.sha256(u.getbuffer()).digest()) for u in ups)
        if st.session_state.get("u_prof_id") != fid:
            try:
                df_raw, enc, notes = importer.read_many([(u.name, u.getvalue()) for u in ups])
                st.session_state.u_prof = importer.profile(df_raw, enc, notes)
                st.session_state.u_prof_id = fid
                st.session_state.u_files = [u.name for u in ups]
            except Exception as e:
                st.session_state.u_prof, st.session_state.u_prof_id = None, None
                st.error(f"파일을 읽지 못했어요: {e}")
        prof = st.session_state.get("u_prof")
        # 4단계도 1~3단계와 같은 모양의 상자 안에: 파일 요약 → 컬럼 역할·이름 → 이름·측정값·출처 → 준비 버튼
        if prof is not None:
            with st.container(border=True, key="ustep-4"):
                st.markdown(ui.step_head(4, "분석 준비하고 질문하기", "컬럼 역할과 이름을 확인한 뒤 준비를 누르세요"), unsafe_allow_html=True)
                tl = next((c.label for c in prof.columns if c.name == prof.time_col), "-")
                names = up.name if len(ups) == 1 else f"{up.name} 외 {len(ups) - 1}개"
                st.markdown(f"**{names}** · {len(prof.df):,}행 · 컬럼 {len(prof.columns)}개 · 인코딩 {prof.encoding} · "
                            f"기간 컬럼: {tl}" + (f" ({prof.time_col})" if prof.time_col and prof.time_col != tl else ""))
                for n_ in prof.notes:
                    st.info(n_)
                for w in prof.warnings:
                    st.warning(w)
                st.caption("① 컬럼 역할과 한글 이름을 확인하고 필요하면 고치세요.")
                table = pd.DataFrame([{"컬럼(원문)": c.name, "한글 이름": c.label, "역할": ROLE_KO[c.role],
                                       "값 종류": c.n_unique, "예시": c.sample, "메모": c.note} for c in prof.columns])
                edited = st.data_editor(
                    table, hide_index=True, use_container_width=True, key=f"u_edit_{abs(hash(fid))}",
                    disabled=["컬럼(원문)", "값 종류", "예시", "메모"],
                    column_config={"역할": st.column_config.SelectboxColumn(
                        "역할", options=[ROLE_KO[r] for r in ("measure", "dim", "skip", "time")], required=True)})
                labels, roles = {}, {}
                for _, row in edited.iterrows():
                    labels[row["컬럼(원문)"]] = str(row["한글 이름"]).strip() or row["컬럼(원문)"]
                    roles[row["컬럼(원문)"]] = ROLE_EN.get(row["역할"], "skip")
                measures = [n for n, r in roles.items() if r == "measure"]
                st.caption("② 무엇을 더해서 볼지, 어떤 데이터인지 정하세요.")
                c1, c2, c3 = st.columns([2, 2, 1])
                c1.text_input("데이터 이름 (질문에 이 이름을 넣으면 이 데이터로 답해요)", importer.default_title(prof, up.name),
                              key="u_title")
                mopt = measures + ["(행 수 세기)"]
                dm = importer.default_measure(prof)
                measure = c2.selectbox("합산할 측정값", mopt, key="u_measure", index=mopt.index(dm) if dm in mopt else 0,
                                       format_func=lambda m: f"{labels.get(m, m)} ({m})" if m in labels else m)
                c3.text_input("단위", importer.guess_unit(measure, prof) if measure in labels else "건", key=f"u_unit_{measure}",
                              help="명·건 단위면 내보내기 전 10 미만 셀 점검을 적용해요")
                st.radio("데이터 출처", [CENTER_RESTRICTED, PUBLIC_FILE], format_func=SOURCE_LABEL.get, horizontal=True,
                         key="u_src", help="센터 제한 데이터가 있으면 질문·사전·결과의 외부 AI 전송을 기본 차단해요. "
                                           "전송에는 센터의 심의·승인이 필요하며, 자가 점검 통과만으로 허용되지 않아요.")
                hol_cols = importer.holiday_columns(prof)
                if hol_cols:
                    st.checkbox(f"'{labels.get(hol_cols[0], hol_cols[0])}'에 공휴일과 요일이 함께 있어요. 공휴일이 요일 집계에도 들어 있는 "
                                "데이터라면(센터 카드 데이터 등) 합계에서 공휴일을 빼 이중 계산을 막아요.", value=True, key="u_hol")
                st.session_state.u_form = {"labels": labels, "roles": roles}
                st.button("분석 준비하기", type="primary", icon=":material/play_arrow:", disabled=not prof.time_col,
                          on_click=_prepare_import)
                if st.session_state.get("u_error"):
                    st.error(f"준비하지 못했어요: {st.session_state.pop('u_error')}")
    if IMPORTS:
        st.markdown("<h2 class='jj-section'>가져온 데이터</h2>", unsafe_allow_html=True)
    for k, imp in list(IMPORTS.items()):
        ds = imp.dataset
        lo, hi = engine.coverage(k)
        with st.container(border=True):
            st.markdown(f"**{ds.title}** · {SOURCE_LABEL.get(ds.source_class, ds.source_class)}  \n"
                        f"<span class='jj-small'>기간 {lo:%Y.%m} – {hi:%Y.%m} ({'월' if ds.time_grain == 'month' else '일'} 단위) · "
                        f"측정값 {ds.measure_label}({ds.unit or '단위 없음'}) · 나눠 볼 기준: "
                        f"{', '.join(d.label for d in ds.dimensions.values()) or '없음'} · {imp.summary['rows']:,}행</span>",
                        unsafe_allow_html=True)
            st.pills("이런 걸 물어볼 수 있어요", importer.example_questions(ds, imp.dataset_latest_year), key=f"ux-{k}",
                     on_change=_pill_ask, args=(f"ux-{k}",))
            with st.expander("해석할 때 주의할 점"):
                for c in ds.caveats:
                    st.markdown(f"- {c}")
            st.button("이 데이터 지우기", key=f"rm-{k}", icon=":material/delete:", type="tertiary",
                      on_click=_remove_import, args=(k,))

# ---------- 바닥글 ----------
st.markdown(ui.footer(), unsafe_allow_html=True)
if st.session_state.pop("scroll_top", False):
    components.html("""<script>
        const d = window.parent.document;
        (d.querySelector('[data-testid="stMain"]') || d.scrollingElement).scrollTo({top: 0, behavior: 'instant'});
        </script>""", height=0, tab_index=-1)
