"""화면 구성 요소: 제주 색 체계, 전역 스타일, 핵심 지표 카드, 해석 칩, 안내 상자.

색은 제주의 자연에서 따왔다(공공기관 CI를 흉내 내지 않은 독자 팔레트).
- 바다 청록 #0F7C80(주색) · 현무암 #23292B(본문) · 해무 #F2F5F4(배경, 바다 안개빛 회녹색)
- 감귤 #F08A24(강조) · 유채 #F2C230(주의) · 한라 초록 #2E7D5B(증가) · 동백 #C8443A(감소)
증가·감소는 색만으로 구분하지 않고 ▲▼ 기호를 함께 쓴다(색각 이상 사용자 배려).
서체는 Pretendard 하나로 통일한다. 센터 PC가 오프라인일 수 있으므로 CDN 대신 static/fonts에 동봉한
가변 서체(SIL OFL 1.1, 라이선스 파일 동봉)를 Streamlit 정적 파일 경로(app/static/)로 불러온다.
"""
from __future__ import annotations

import html
import re
from pathlib import Path
from urllib.parse import quote

import pandas as pd

from .facts import BREAK_TAIL, UNINFORMATIVE, dim_value, fmt, period_ko, share_str, ym_ko
from .query import QueryResult

SEA, BASALT, SAND = "#0F7C80", "#23292B", "#F2F5F4"
TANGERINE, CANOLA, HALLA, CAMELLIA = "#F08A24", "#F2C230", "#2E7D5B", "#C8443A"
# 범주 색은 고정 순서 7개까지 쓰고, 다중 선은 선 모양도 구분한다. 배경 대비 3:1 이상 검사.
# 바다 청록 · 감귤 · 깊은 바다 · 동백 · 유채 · 보라 · 한라 초록
SERIES = ["#0097A7", "#CF660B", "#3A6FD8", "#C93B6B", "#9D7900", "#8E5BD0", "#3E9B4F"]
# 증감 색: 국내 금융 앱 관례(증가 빨강, 감소 파랑). 적록 색각 이상에도 구분되고 ▲▼ 기호를 함께 쓴다.
UP, DOWN = "#D6453D", "#2F6FD6"
# 글자는 Pretendard, 이모지는 토스페이스(Pretendard에 없는 이모지 글자만 토스페이스로 그려짐)
FONT = "Pretendard, Tossface, 'Malgun Gothic', 'Apple SD Gothic Neo', sans-serif"

# 아이콘 원칙: 내용·분류(데이터 종류, 주제, 안내)는 토스페이스 이모지, 동작 버튼(새 대화·보내기)은 선 아이콘
DATASET_ICON = {"card": "🛍️", "wifi": "📶", "menu": "🍽️", "bus": "🚌", "bus_route": "🚏"}
# 주제별 제주 색: 소비=귤, 방문=바다, 교통=유채, 외식=동백. 아이콘 칸 배경(옅게)과 카드 윗줄에만 쓰고 글자에는 쓰지 않는다.
THEME_OF = {"card": "tangerine", "wifi": "sea", "bus": "canola", "bus_route": "canola", "menu": "camellia"}
GROUP_THEME = {"관광·소비": "tangerine", "방문": "sea", "교통": "canola", "외식": "camellia"}


def tile(key: str, icon: str | None = None, theme: str | None = None) -> str:
    """주제 아이콘 칸: 제주 색을 옅게 깐 둥근 사각형 안에 토스페이스 아이콘(크게)."""
    th = theme or THEME_OF.get(key, "basalt")
    return f"<span class='jj-it t-{th}'>{icon or DATASET_ICON.get(key, '📄')}</span>"


# 첫 화면 머리 그림: 한라산과 오름, 유채밭, 바다, 귤빛 해(직접 그린 단순 도형, 외부 이미지 없음)
JEJU_SCENE = (
    "<svg class='jj-scene' viewBox='0 0 1600 130' preserveAspectRatio='xMidYMax slice' aria-hidden='true'>"
    "<circle cx='1180' cy='44' r='19' fill='#F08A24' opacity='.85'/>"
    "<path d='M0 104 C300 100 560 62 800 26 C1040 62 1300 100 1600 104 L1600 130 L0 130Z' fill='#D5E7DA'/>"
    "<path d='M800 26 C786 29 772 34 758 40 C776 38 790 35 800 26Z M800 26 C812 31 826 36 842 40 C826 35 812 30 800 26Z' fill='#F7FAF8' opacity='.95'/>"
    "<path d='M170 112 C225 88 290 88 345 112Z M1080 110 C1125 90 1175 88 1225 110Z M1300 114 C1335 100 1375 100 1410 114Z' fill='#B5D4C0'/>"
    "<path d='M0 116 C160 109 340 109 500 116 L500 130 L0 130Z' fill='#F4D35E' opacity='.75'/>"
    "<path d='M0 120 Q50 113 100 120 T200 120 T300 120 T400 120 T500 120 T600 120 T700 120 T800 120 T900 120 T1000 120 T1100 120 T1200 120 T1300 120 T1400 120 T1500 120 T1600 120 L1600 130 L0 130Z' fill='#0F7C80' opacity='.55'/>"
    "<path d='M0 125 Q60 120 120 125 T240 125 T360 125 T480 125 T600 125 T720 125 T840 125 T960 125 T1080 125 T1200 125 T1320 125 T1440 125 T1560 125 T1680 125 L1600 130 L0 130Z' fill='#0B5E61' opacity='.7'/>"
    "</svg>")

_NUM = re.compile(r"(\d{4}년\s?\d{1,2}월|\d{4}년|\d{1,2}월|[\d][\d,]*(?:\.\d+)?\s?(?:%|만\s?명|억\s?원|만\s?원|천\s?명|명|건|원|배|개월|곳|개))")
_MAYBE = re.compile(r"(수 있|수도 있|가능성|추정|보입니다|보여요|듯|ㄹ 거예요|을 거예요|았을 거|었을 거|겠어요|겠습니다)")
_SENT = re.compile(r"(?<=[.!?])\s+")
_HAN = re.compile(r"[㐀-䶿一-鿿]")   # 한자(CJK 통합 한자)


def ai_explain(text: str) -> str:
    """AI 쉬운 설명 카드: 머리줄(아이콘·제목·검증 배지) → 한 문장씩 짧은 항목, 숫자·기간 굵게,
    원인 추측 문장에는 '가능성' 꼬리표(사실과 추측을 구분해 보이게)."""
    # 모델이 문장 중간에 줄을 바꿔 쓰는 경우가 있어, 줄을 먼저 이어 붙인 뒤 문장 끝(…요./…다.)에서만 나눈다
    flat = " ".join(line.strip() for line in text.strip().splitlines() if line.strip())
    # 로컬 모델이 가끔 중국어 한자를 섞어 쓴다(예: '数据统计'). 이 앱의 한국어 설명에는 한자가 없으므로 그런 문장은 뺀다.
    sents = [x.strip() for x in _SENT.split(flat) if x.strip() and not _HAN.search(x)]
    items = []
    for s in sents:
        body = _NUM.sub(r"<b>\1</b>", glue(html.escape(s)))
        # 꼬리표와 문장을 별도 칸으로: 줄이 넘어가도 둘째 줄이 문장 시작선에 맞춰진다(복사해도 '가능성 이는'처럼 띄어짐)
        tag = "<span class='maybe'>가능성</span> " if _MAYBE.search(s) else ""
        items.append(f"<li class='{'m' if tag else ''}'>{tag}<span class='tx'>{body}</span></li>")
    if not items:          # 문장이 모두 걸러지면 빈 카드를 그리지 않는다
        return ""
    return ("<div class='jj-ai'><div class='hd'><span class='t'>쉬운 설명</span>"
            "<span class='ok' title='설명 속 숫자·단위를 결과표와 대조했고, 근거 없는 원인 단정은 걸러냈어요'>✓ 숫자 대조 완료</span></div>"
            f"<ul>{''.join(items)}</ul>"
            "<div class='ft'>AI가 쓴 문장이라 틀릴 수 있어요. 정확한 숫자는 위 카드와 아래 근거에서 확인하세요.</div></div>")

ANALYSIS_LABEL = {"trend": "시간에 따른 흐름", "breakdown": "순위", "compare_yoy": "작년 같은 기간과 비교", "share": "차지하는 비율"}

LOGO = f"""<svg width="44" height="44" viewBox="0 0 44 44" aria-hidden="true">
<circle cx="22" cy="23" r="15" fill="{TANGERINE}"/>
<path d="M22 8c3-4 8-4 10-2-3 3-7 4-10 2z" fill="{HALLA}"/>
<path d="M7 29c4 3 8 3 12 0s8-3 12 0 7 3 9 1" stroke="#fff" stroke-width="2.4" fill="none" stroke-linecap="round"/>
<path d="M9 34c4 3 8 3 12 0s8-3 12 0" stroke="#fff" stroke-width="2.4" fill="none" stroke-linecap="round" opacity=".7"/>
</svg>"""

# 사이드바 로고 버튼(누르면 첫 화면)은 Streamlit 버튼이라 SVG를 넣을 수 없어, 같은 로고를 CSS 배경 그림으로 쓴다.
LOGO_URI = "data:image/svg+xml," + quote(LOGO.replace(' aria-hidden="true"', ' xmlns="http://www.w3.org/2000/svg"'))

CSS = f"""
<style>
@font-face {{ font-family:"Pretendard"; font-weight:45 920; font-style:normal; font-display:swap; src:url("./app/static/fonts/PretendardVariable.woff2") format("woff2-variations"),
      url("./app/static/fonts/PretendardVariable.woff2") format("woff2"); }}
:root {{ --sea:{SEA}; --sea-700:#0B5E61; --sea-50:#E8F3F2; --sea-100:#CFE6E4; --basalt:{BASALT}; --stone:#5A6366; --stone-2:#5F676A; --line:#E2E8E6; --line-2:#CAD4D1; --sand:{SAND}; --card:#FFFFFF; --tangerine:{TANGERINE}; --canola:{CANOLA}; --canola-50:#FFF8E1; --halla:{HALLA}; --camellia:{CAMELLIA}; --shadow-1:none; --r-sm:8px; --r-md:12px; --r-lg:16px; --workspace-answer:1200px; --measure-copy:72ch;
  /* 역할 색(직접 색값을 옮김) */
  --stone-100:#ECE8E0; --icon:#7E8B93; --bg:#F1F4F3; --camellia-50:#FBE5E2; --camellia-900:#8A2E27; --canola-100:#FCF1C7; --canola-200:#F1E2AE; --canola-500:#E5B520; --canola-700:#8A6D00; --canola-800:#6B5300; --canola-900:#3F3500; --disabled:#D6DEE2; --down-bg:#E7EEFC; --down-text:#2558B8; --hover:#E9EDEF; --ok-bg:#E4F3EA; --ok-text:#1F6B45; --placeholder:#646C6F; --scroll:#BAC5CB; --sea-200:#9FBFBE; --sea-25:#F3F8F7; --sea-400:#3FA7A3; --sea-800:#084B4E; --sea-active:#E3EEEC; --stone-300:#BDB7AC; --stone-50:#F1EFEA; --surface-2:#FAFBFC; --tangerine-50:#FFEEDC; --tangerine-900:#8A4B0B; --text-2:#49575E; --up-bg:#FCE9E7; --up-text:#B4352E; --white:#FFFFFF;
}}

/* ---- 서체: Pretendard 하나로 통일. 아이콘 글꼴·코드만 제외 ---- */
html,body,.stApp,.stApp *:not([data-testid="stIconMaterial"]):not(code):not(pre):not(code *):not(pre *) {{ font-family:{FONT}; }}
.stApp {{ -webkit-font-smoothing:antialiased; text-rendering:optimizeLegibility; letter-spacing:0; }}
.stApp ::selection {{ background:var(--sea-100); color:var(--basalt); }}
.stApp textarea {{ caret-color:var(--sea); }}
.stApp * {{ scrollbar-color:var(--scroll) transparent; scrollbar-width:thin; }}
.stApp .jj-icon {{ font-family:"Material Symbols Rounded" !important; font-weight:400; font-style:normal; font-size:22px; line-height:1; letter-spacing:normal; text-transform:none; display:inline-block; white-space:nowrap; word-wrap:normal; direction:ltr; font-feature-settings:"liga"; -webkit-font-smoothing:antialiased; }}
.stApp [data-testid="stExpanderIcon"] {{ font-family:"Material Symbols Rounded" !important; }}
/* 한국어는 어절 단위로 줄바꿈(단어 중간에서 끊기지 않게) */
.stApp p,.stApp li,.stApp button,.stApp label,.stApp span,.stApp div {{ word-break:keep-all; overflow-wrap:break-word; }}
/* 줄바꿈 원칙(W3C KLREQ: 한국어는 어절 단위 / MDN text-wrap):
   - 본문·설명·목록: pretty → 마지막 줄에 '데이터'·'있어요.' 같은 한 단어만 남는 고아 줄을 막는다.
   - 제목·버튼·짧은 안내(3~4줄 이하): balance → 줄 길이를 고르게 나눠 '상위 / 10개' 같은 끊김을 막는다. */
.stApp p,.stApp li,.stMarkdown div,.jj-small,.desc {{ text-wrap:pretty; }}
/* 가운데 정렬 문단은 두 줄 길이가 비슷해야 안정적이다(balance). */
/* (.stApp을 앞에 붙여 위 '.stMarkdown div' 규칙보다 우선하게 한다) */
.stApp h1,.stApp h2,.stApp h3,.stApp button p,.stApp .jj-greet-s,.stApp .jj-disclaimer,.stApp .jj-composer-hint,.stApp .jj-q,.stApp .jj-chip,.stApp .jj-bcard .who,.stApp .jj-bcard .per,.stApp .jj-kpi .lbl,.stApp .jj-kpi .sub,.stApp .jj-isteps span,.stApp .jj-ct div,.stApp .jj-dcard .hd .t,.stApp .jj-tile .v,.stApp .jj-side-empty,.stApp .jj-side-foot p {{ text-wrap:balance; }}
.stMarkdown p,.stMarkdown li {{ line-height:1.7; }}
h1,h2,h3,h4,h5 {{ color:var(--basalt); letter-spacing:-0.01em; font-weight:600; text-wrap:balance; }}
.jj-section,.jj-greet-h,.jj-headline,.jj-xcheck .h {{ text-wrap:balance; }}
.jj-bcard .chg,.jj-dstats .v {{ white-space:nowrap; }}
.stApp code,.stApp pre,.stApp code *,.stApp pre * {{ font-family:"Cascadia Mono", Consolas, "D2Coding", monospace; }}

/* ---- 앱 프레임: 밝은 공용 PC 화면, 왼쪽 탐색 + 넓은 흰 작업 화면 ---- */
header[data-testid="stHeader"] {{ background:transparent; height:0; }}
[data-testid="stStatusWidget"] {{ visibility:hidden; }}
.stMain {{ background:var(--bg); }}
.block-container {{ max-width:none; width:calc(100% - 40px); margin:16px 20px 24px; padding:16px 32px 24px; min-height:calc(100dvh - 40px); flex-shrink:0; height:auto; background:var(--card); border:1px solid var(--line); border-radius:20px; }}
@media (max-width:760px) {{
  .block-container {{ width:calc(100% - 16px); margin:8px; padding:44px 16px 24px; border-radius:16px; }}
}}

/* ---- 사이드바: 브랜드 → 새 대화 → 화면 탐색 → 최근 대화 → 관리 ---- */
[data-testid="stSidebar"] {{ background:var(--bg); border-right:none; }}
/* 폭 고정은 '펼친 상태'에만. 항상 고정하면 접었을 때 사이드바는 화면 밖으로 나가도 260px 빈 기둥이 남는다. */
/* 접을 때 폭을 0으로 줄이면 펼치는 동안 글자가 한 글자씩 줄바꿈되며 출렁인다. 폭은 그대로 두고 자리만 비킨다. */
[data-testid="stSidebarHeader"] {{ position:absolute; padding:0; height:auto; min-height:0; z-index:5; }}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {{ gap:8px; }}
[class*="st-key-sb-new"] button {{ justify-content:flex-start !important; font-weight:600 !important; background:var(--sea-700) !important; color:var(--white) !important; border:1px solid var(--sea-700) !important; margin:0; }}
[class*="st-key-sb-new"] button:hover {{ background:var(--sea-800) !important; border-color:var(--sea-800) !important; }}
/* 제목은 다음 목록에 붙이고 구획 위쪽을 넓게 둔다. */
[data-testid="stSidebar"] .jj-side-h {{ display:flex; align-items:center; justify-content:space-between; gap:8px; font-weight:600; letter-spacing:.01em; }}
[data-testid="stSidebar"] .jj-side-h.first {{ margin-top:4px; }}
.jj-side-h .cnt {{ font-weight:600; color:var(--stone-2); background:rgba(255,255,255,.7); border-radius:999px; padding:0 7px; }}
.jj-side-empty {{ color:var(--stone); line-height:1.65; }}
[class*="st-key-chat-"] button {{ width:100%; min-height:36px !important; padding:6px 8px !important; justify-content:flex-start !important; text-align:left !important; font-size:.9375rem !important; border-radius:8px !important; border:none !important; background:transparent !important; box-shadow:none !important; color:var(--basalt) !important; overflow:hidden; }}
[class*="st-key-chat-"] button:hover {{ background:rgba(255,255,255,.75) !important; }}
[class*="st-key-chat-"] button > div,[class*="st-key-chat-"] button [data-testid="stMarkdownContainer"] {{ min-width:0; max-width:100%; overflow:hidden; }}
[class*="st-key-chat-"] button p {{ white-space:nowrap; overflow:hidden; text-overflow:ellipsis; max-width:100%; }}
[class*="st-key-chat-"] button [data-testid="stIconMaterial"] {{ font-size:15px !important; color:var(--stone-2); }}
[class*="st-key-chat-"] button[kind="primary"] {{ background:var(--sea-active) !important; color:var(--sea-700) !important; font-weight:600 !important; }}
[class*="st-key-chat-"] button[kind="primary"] [data-testid="stIconMaterial"] {{ color:var(--sea) !important; }}
.jj-side-list {{ display:flex; flex-direction:column; gap:8px; }}
.jj-side-item {{ display:grid; grid-template-columns:32px minmax(0,1fr); gap:10px; align-items:start; padding:8px; border-radius:var(--r-md); background:rgba(255,255,255,.45); border:1px solid transparent; }}
.jj-side-item .jj-it {{ margin:0; }}
.jj-side-item:hover {{ background:rgba(255,255,255,.85); border-color:var(--line); }}
.jj-side-item .t {{ font-size:.9375rem; font-weight:600; color:var(--basalt); line-height:1.45; }}
.jj-side-item .p {{ font-size:.8125rem; color:var(--stone); margin-top:4px; font-variant-numeric:tabular-nums; }}
[data-testid="stSidebar"] [data-testid="stExpander"] details {{ background:transparent !important; border:none !important; }}
[data-testid="stSidebar"] [data-testid="stExpander"] summary {{ border-radius:8px; }}
[data-testid="stSidebar"] [data-testid="stExpander"] summary:hover {{ background:rgba(255,255,255,.6); }}
/* '고급 설정'도 탐색 항목과 같은 크기·굵기·색(예전엔 굵게 튀어 보였음) */
[data-testid="stSidebar"] [data-testid="stExpander"] summary {{ padding:10px 12px !important; color:var(--text-2); }}
[data-testid="stSidebar"] [data-testid="stExpander"] summary p {{ font-size:.9375rem !important; font-weight:500 !important; }}
[data-testid="stSidebar"] [data-testid="stExpanderDetails"] {{ padding:4px 4px 8px !important; }}
/* 사이드바 '지우기'는 위험 동작이라 눈에 덜 띄게: 탐색 항목과 같은 왼쪽 정렬·한 줄 글씨 */
[data-testid="stSidebar"] [data-testid="stPopoverButton"] {{ justify-content:flex-start; gap:8px; min-height:40px; padding:8px 10px; border:1px solid transparent; background:transparent; color:var(--stone); box-shadow:none; }}
[data-testid="stSidebar"] [data-testid="stPopoverButton"]:hover {{ background:rgba(255,255,255,.75); color:var(--camellia); border-color:transparent; }}
[data-testid="stSidebar"] [data-testid="stPopoverButton"] [data-testid="stMarkdownContainer"] {{ flex:1; min-width:0; text-align:left; }}
[data-testid="stSidebar"] [data-testid="stPopoverButton"] p {{ font-size:.875rem; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}
[class*="st-key-sb-clear"] {{ margin-top:16px; }}
[class*="st-key-sb-clear"] button {{ justify-content:flex-start !important; padding-left:8px !important; color:var(--stone) !important; font-size:.875rem !important; }}
.jj-side-foot {{ font-size:.75rem; color:var(--stone-2); line-height:1.75; border-top:1px solid var(--line); }}
@media (pointer:coarse) {{
  [class*="st-key-chat-"] button,[data-testid="stSidebar"] [data-testid="stExpander"] summary {{ min-height:44px !important; }}
}}

/* ---- 바닥글 ---- */
.jj-foot {{ padding-top:16px; border-top:1px solid var(--line); font-size:.8125rem; color:var(--stone-2); display:flex; flex-wrap:wrap; gap:4px 16px; justify-content:space-between; line-height:1.6; }}

/* 키보드 사용자를 위한 포커스 표시 */
.stApp button:focus-visible,.stApp a:focus-visible,.stApp [role="tab"]:focus-visible,.stApp summary:focus-visible {{ outline:2px solid var(--sea) !important; outline-offset:2px; }}
@media (prefers-reduced-motion: reduce) {{ .stApp * {{ transition:none !important; animation:none !important; }} }}

/* ---- 상단 머리말: 바다색 띠와 물결 ---- */

/* ---- 같은 단일 선택 위젯을 왼쪽 세로 탐색 메뉴로 ---- */
.st-key-nav [data-testid="stButtonGroup"] {{ display:flex; flex-direction:column; gap:4px; width:100%; }}
/* 버튼을 감싼 줄바꿈 행도 세로로 펴야 마지막 항목('내 데이터 분석')까지 같은 폭으로 선택 표시된다. */
.st-key-nav [data-testid="stButtonGroup"] > div {{ display:flex; flex-direction:column; align-items:stretch; gap:4px; width:100% !important; max-width:none !important; align-self:stretch; }}  /* Streamlit 기본값 max-width:fit-content 해제 */
.st-key-nav button {{ flex:none !important; width:100%; justify-content:flex-start !important; text-align:left; background:transparent !important; border:1px solid transparent !important; border-radius:8px !important; color:var(--text-2) !important; font-weight:500 !important; box-shadow:none !important; margin:0; }}
.st-key-nav button p {{ font-size:.9375rem; }}
.st-key-nav button:hover {{ color:var(--sea-700) !important; background:var(--hover) !important; }}
[class*="st-key-nav"] button[kind="segmented_controlActive"],[class*="st-key-nav"] button[aria-checked="true"] {{ color:var(--sea-700) !important; font-weight:600 !important; }}
/* ---- 탭 ---- */
.stTabs [data-baseweb="tab-list"] {{ gap:2px; border-bottom:1px solid var(--line); }}
.stTabs [data-baseweb="tab"] {{ font-weight:600; padding:10px 14px; color:var(--stone); }}
.stTabs [data-baseweb="tab"][aria-selected="true"] {{ color:var(--sea-700); }}
.stTabs [data-baseweb="tab-highlight"] {{ background-color:var(--sea); height:3px; border-radius:3px 3px 0 0; }}

/* ---- 제목·문단 ---- */
.stApp [data-testid="stMarkdownContainer"] .jj-section {{ display:flex; align-items:flex-start; gap:12px; font-size:1.25rem; font-weight:600; line-height:1.5; margin:8px 0 6px; padding:0; color:var(--basalt); letter-spacing:-0.01em; }}
.stApp [data-testid="stMarkdownContainer"] h1.jj-section {{ font-size:1.5rem; }}
/* 제목 앞 짧은 세로 막대: 바다 → 귤(제주색). 장식 이모지 대신 한 가지 표시로 통일 */
.jj-section::before {{ display:none; }}
/* ---- 주제 아이콘 칸(제주 색) ---- */
.jj-it {{ display:inline-flex; align-items:center; justify-content:center; width:32px; height:32px; border-radius:8px; font-size:1.125rem; line-height:1; flex:none; margin-right:10px; vertical-align:middle; }}
.jj-it.t-tangerine {{ background:var(--tangerine-50); }} .jj-it.t-sea {{ background:var(--sea-50); }}
.jj-it.t-canola {{ background:var(--canola-100); }} .jj-it.t-camellia {{ background:var(--camellia-50); }} .jj-it.t-basalt {{ background:var(--stone-100); }}
/* 주제 색 띠는 카드 '바깥 테두리'의 맨 위에 붙인다. border-top 대신 안쪽 그림자로 그려 둥근 모서리에서
   선이 가늘어지지 않게 하고, 데이터 카드는 안쪽 HTML이 아니라 Streamlit 테두리 상자에 그려 띠가 떠 보이지 않게 한다. */
/* (Streamlit은 모든 컨테이너를 같은 래퍼로 감싸므로, 바로 아래 자식의 키로 데이터 카드 상자만 고른다.) */
.jj-bcard.t-tangerine,[data-testid="stVerticalBlockBorderWrapper"]:is(:has(>div>[class*="st-key-dcard-tangerine"]),:has(>[class*="st-key-dcard-tangerine"])) {{ box-shadow:inset 0 3px 0 var(--tangerine); }}
.jj-bcard.t-sea,[data-testid="stVerticalBlockBorderWrapper"]:is(:has(>div>[class*="st-key-dcard-sea"]),:has(>[class*="st-key-dcard-sea"])) {{ box-shadow:inset 0 3px 0 var(--sea); }}
.jj-bcard.t-canola,[data-testid="stVerticalBlockBorderWrapper"]:is(:has(>div>[class*="st-key-dcard-canola"]),:has(>[class*="st-key-dcard-canola"])) {{ box-shadow:inset 0 3px 0 var(--canola-500); }}
.jj-bcard.t-camellia,[data-testid="stVerticalBlockBorderWrapper"]:is(:has(>div>[class*="st-key-dcard-camellia"]),:has(>[class*="st-key-dcard-camellia"])) {{ box-shadow:inset 0 3px 0 var(--camellia); }}
/* ---- 첫 화면 제주 풍경 띠 ---- */
.jj-scene {{ display:block; width:100%; height:72px; margin:0 0 16px; border-radius:var(--r-lg); }}
/* ---- 내 데이터 분석: 단계 카드·안심 배지·추천 카드 ---- */
.jj-isteps {{ display:grid; grid-template-columns:repeat(4, minmax(0,1fr)); gap:12px; margin:10px 0 10px; counter-reset:s; }}
.jj-isteps .st {{ position:relative; background:var(--card); border:1px solid var(--line); border-radius:var(--r-md); padding:14px 16px; display:flex; flex-direction:column; gap:4px; box-shadow:var(--shadow-1); }}
.jj-isteps .st:not(:last-child)::after {{ content:"›"; position:absolute; right:-11px; top:50%; transform:translateY(-50%); width:18px; height:18px; border-radius:50%; background:var(--sand); color:var(--stone); font-weight:600; display:flex; align-items:center; justify-content:center; font-size:1rem; z-index:1; }}
.jj-isteps .top {{ display:flex; align-items:center; justify-content:space-between; margin-bottom:4px; }}
.jj-isteps .top .jj-it {{ margin-right:0; }}
.jj-isteps .n {{ font-size:.8125rem; font-weight:600; color:var(--sea-700); }}
.jj-isteps .n::after {{ content:"단계"; font-weight:600; color:var(--stone-2); margin-left:1px; }}
.jj-isteps b {{ font-size:1rem; color:var(--basalt); }}
.jj-isteps span:not(.n):not(.jj-it) {{ font-size:.875rem; color:var(--stone); line-height:1.5; }}
@media (max-width:900px) {{
  .jj-isteps {{ grid-template-columns:repeat(2, minmax(0,1fr)); }}
  .jj-isteps .st:nth-child(2)::after {{ display:none; }}
}}
.jj-trust {{ display:flex; flex-wrap:wrap; gap:8px; margin:2px 0 14px; }}
.jj-trust span {{ font-size:.875rem; color:var(--basalt); background:var(--card); border:1px solid var(--line-2); border-radius:999px; padding:4px 12px; }}
.jj-shead {{ display:flex; align-items:baseline; gap:8px; margin:0 0 6px; flex-wrap:wrap; }}
.jj-shead .n {{ display:inline-flex; width:22px; height:22px; border-radius:50%; background:var(--sea); color:var(--white); font-size:.8125rem; font-weight:600; align-items:center; justify-content:center; align-self:center; }}
.jj-shead b {{ font-size:1.0625rem; color:var(--basalt); }}
.jj-shead .s {{ font-size:.875rem; color:var(--stone); }}
.jj-recs {{ display:grid; grid-template-columns:repeat(2, minmax(0,1fr)); gap:10px; margin:6px 0 8px; }}
@media (max-width:900px) {{ .jj-recs {{ grid-template-columns:1fr; }} }}
.jj-rec {{ background:var(--sand); border:1px solid var(--line); border-radius:var(--r-md); padding:12px 14px; margin:0; }}
.jj-rec .hd {{ display:flex; align-items:center; gap:8px; flex-wrap:wrap; }}
.jj-rec .id {{ font-size:.8125rem; font-weight:600; color:var(--sea-700); background:var(--sea-50); border-radius:6px; padding:1px 7px; }}
.jj-rec .hd b {{ font-size:1rem; color:var(--basalt); }}
.jj-rec .ex {{ margin-left:auto; font-size:.8125rem; font-weight:600; border-radius:999px; padding:2px 10px; white-space:nowrap; }}
.jj-rec .ex.no {{ color:var(--camellia-900); background:var(--camellia-50); }} .jj-rec .ex.ok {{ color:var(--ok-text); background:var(--ok-bg); }}
.jj-rec .pv {{ font-size:.8125rem; color:var(--stone-2); margin:4px 0 6px; }}
.jj-rec .tags {{ display:flex; flex-wrap:wrap; gap:4px; align-items:center; }}
.jj-rec .tags .jj-tag {{ background:var(--card); }}
.jj-rec .more {{ font-size:.8125rem; color:var(--stone-2); margin-left:4px; }}
/* ---- AI 쉬운 설명 카드 ---- */
.jj-ai {{ background:var(--card); border:1px solid var(--sea-100); border-radius:var(--r-md); padding:14px 18px 12px; margin:10px 0 6px; max-width:var(--measure-copy); }}
.jj-ai .hd {{ display:flex; align-items:center; gap:0; margin-bottom:8px; }}
.jj-ai .hd .t {{ font-size:1rem; font-weight:600; color:var(--basalt); }}
.jj-ai .hd .ok {{ margin-left:auto; font-size:.8125rem; font-weight:600; color:var(--ok-text); background:var(--ok-bg); border-radius:999px; padding:3px 10px; white-space:nowrap; }}
.jj-ai ul {{ list-style:none; margin:0; padding:0; }}
.jj-ai li {{ position:relative; padding:6px 0 6px 18px; font-size:1.0625rem; line-height:1.7; color:var(--basalt); border-top:1px dashed var(--line); }}
.jj-ai li:first-child {{ border-top:none; }}
.jj-ai li::before {{ content:""; position:absolute; left:2px; top:17px; width:6px; height:6px; border-radius:50%; background:var(--sea); }}
.jj-ai li.m::before {{ background:var(--tangerine); }}
.jj-ai li b {{ color:var(--sea-700); font-weight:600; }}
.jj-ai .maybe {{ display:inline-block; font-size:.8125rem; font-weight:600; color:var(--tangerine-900); background:var(--tangerine-50); border-radius:6px; padding:1px 7px; margin-right:8px; vertical-align:1px; }}
.jj-ai .ft {{ font-size:.8125rem; color:var(--stone-2); margin-top:6px; padding-top:8px; border-top:1px solid var(--line); }}
.jj-section.gap,.stApp [data-testid="stMarkdownContainer"] .jj-section.gap {{ margin-top:32px; }}  /* 새 구역: 위 카드와 확실히 떼어 구역이 나뉘어 보이게(앞 규칙의 8px에 밀리던 것) */  /* 앞 내용과의 간격 = 요소 간격 16 + 16 = 32px */
.jj-small {{ color:var(--stone); font-size:.9375rem; line-height:1.6; }}

/* ---- 첫 화면: 처리 단계 안내 ---- */

/* ---- 예시 질문 ---- */
/* 추천은 실제 작업대 폭에 따라 4 → 2 → 1열로 읽는다. */
.st-key-home-examples {{ margin-top:0; }}
.st-key-home-examples [data-testid="stHorizontalBlock"] {{ display:grid; }}
.st-key-home-examples [data-testid="stColumn"] {{ width:100% !important; min-width:0 !important; flex:none !important; }}
.st-key-home-examples [data-testid="stVerticalBlock"] {{ gap:0; }}
[class*="st-key-suggestion-card-"] {{ border:1px solid var(--line); border-radius:var(--r-md); height:100%; }}
[class*="st-key-suggestion-card-"]:hover {{ border-color:var(--sea-200); background:var(--sea-25); }}
.jj-suggestion-h {{ display:flex; align-items:center; font-weight:600; }}
.jj-suggestion-h .jj-icon {{ color:var(--sea); }}
.st-key-home-examples [data-testid="stButton"] button {{ background:transparent !important; border:none !important; border-radius:6px !important; flex-direction:row-reverse; justify-content:space-between; gap:10px; }}
.st-key-home-examples button [data-testid="stIconMaterial"] {{ font-size:18px !important; flex:none; }}
.st-key-home-examples button [data-testid="stMarkdownContainer"] {{ flex:1; min-width:0; text-align:left; }}
.st-key-home-examples button p {{ text-align:left; }}
@container jj-home (max-width:900px) {{
  .st-key-home-examples [data-testid="stHorizontalBlock"] {{ grid-template-columns:repeat(2, minmax(0,1fr)); }}
  .st-key-home-examples [data-testid="stButton"] button {{ min-height:76px !important; }}
}}
@container jj-home (max-width:540px) {{
  .st-key-home-examples [data-testid="stHorizontalBlock"] {{ grid-template-columns:1fr; }}
}}
div[data-testid="stButton"] > button[kind="secondary"] {{ border-radius:var(--r-md); border:1px solid var(--line); background:var(--card); color:var(--basalt); text-align:left; justify-content:flex-start; min-height:46px; font-size:.9375rem; line-height:1.45; padding:10px 14px; box-shadow:var(--shadow-1); transition:border-color .15s, background .15s; }}
div[data-testid="stButton"] > button[kind="secondary"]:hover {{ border-color:var(--sea); color:var(--sea-700); background:var(--sea-50); }}
div[data-testid="stButton"] > button[kind="primary"] {{ border-radius:var(--r-md); font-weight:600; }}
div[data-testid="stDownloadButton"] > button {{ border-radius:var(--r-sm); font-size:.9375rem; }}

/* ---- 대화 ---- */
[data-testid="stChatMessage"] {{ background:transparent; padding:.35rem 0; gap:.75rem; }}
/* 말풍선 높이(32px)를 아바타(32px)에 맞춘다 */
.jj-q {{ display:inline-block; }}
[data-testid="stChatInput"] {{ background:var(--card); border:1px solid var(--line-2); border-radius:24px !important; padding:6px 6px 6px 10px; min-height:56px; max-width:var(--workspace-answer); margin:0 auto; box-shadow:0 1px 2px rgba(35,41,43,.05), 0 6px 20px rgba(35,41,43,.08); }}
[data-testid="stChatInput"]:focus-within {{ border-color:var(--sea); box-shadow:0 0 0 3px rgba(15,124,128,.14); }}
[data-testid="stChatInput"] div,[data-testid="stChatInput"] textarea {{ background-color:transparent !important; }}
[data-testid="stChatInput"] textarea {{ font-size:1rem !important; line-height:1.5; padding-left:2px !important; }}  /* 글 상자 왼쪽 끝 = 바깥 상자의 잘림선: 첫 글자 왼쪽과 커서가 1px 깎이던 것 */
div[data-testid="stButton"] > button[kind="tertiary"] {{ color:var(--stone); font-size:.9375rem; }}
div[data-testid="stButton"] > button[kind="tertiary"]:hover {{ color:var(--camellia); }}

/* ---- 해석 칩: 질문을 어떻게 이해했는지 ---- */
.jj-chips {{ display:flex; flex-wrap:wrap; gap:6px; align-items:center; margin:2px 0 12px; }}
.jj-chips .lead {{ font-size:.875rem; font-weight:600; color:var(--stone); margin-right:2px; }}
.jj-chip {{ font-size:.875rem; padding:4px 10px; border-radius:999px; background:var(--card); color:var(--basalt); border:1px solid var(--line-2); line-height:1.5; }}
.jj-chip b {{ color:var(--sea-700); font-weight:600; margin-right:5px; }}
.jj-chip.muted {{ background:var(--stone-50); color:var(--stone); border-color:var(--line); }}

/* ---- 핵심 지표 카드 ---- */
.jj-kpis {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(min(100%, 180px), 1fr)); gap:12px; margin:4px 0 12px; }}
.jj-kpis.three {{ grid-template-columns:repeat(3, minmax(0, 1fr)); }}
.jj-kpi {{ min-width:0; background:var(--card); border:1px solid var(--line); border-radius:var(--r-md); padding:14px 16px; box-shadow:var(--shadow-1); }}
.jj-kpi .lbl {{ font-size:.875rem; color:var(--stone); font-weight:600; min-width:0; line-height:1.5; }}
/* 큰 숫자는 비례 숫자(고정폭 숫자는 표·축에만) */
.jj-kpi .val {{ font-size:1.5rem; font-weight:600; color:var(--basalt); margin-top:4px; line-height:1.2; letter-spacing:-0.01em; white-space:normal; overflow-wrap:break-word; }}
.jj-kpi.total {{ background:var(--sea-50); border-color:var(--sea-100); }}
.jj-kpi .head {{ display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:4px 8px; }}
.jj-kpi .head .delta {{ margin-top:0; flex-shrink:0; white-space:nowrap; }}
/* 카드 안 작년·올해 비교 막대(같은 축 길이) */
.jj-mini {{ margin-top:10px; display:grid; gap:5px; }}
.jj-mini .r {{ display:grid; grid-template-columns:40px minmax(12px, 1fr) auto; align-items:center; gap:8px; font-size:.8125rem; color:var(--stone); }}
.jj-mini .t {{ height:6px; background:var(--stone-100); border-radius:4px; overflow:hidden; }}
.jj-mini .t i {{ display:block; height:100%; border-radius:4px; background:var(--stone-300); }}
.jj-mini .t i.up {{ background:{UP}; }} .jj-mini .t i.down {{ background:{DOWN}; }}
.jj-mini .v {{ max-width:14ch; font-variant-numeric:tabular-nums; color:var(--stone); overflow-wrap:break-word; }}
.jj-kpi .delta {{ display:inline-block; font-size:.875rem; font-weight:600; padding:2px 8px; border-radius:999px; margin-top:8px; font-variant-numeric:tabular-nums; }}
.jj-kpi .up {{ background:var(--up-bg); color:var(--up-text); }} .jj-kpi .down {{ background:var(--down-bg); color:var(--down-text); }}
.jj-kpi .flat {{ background:var(--stone-50); color:var(--stone); }}
.jj-kpi .sub {{ font-size:.8125rem; color:var(--stone-2); margin-top:6px; font-variant-numeric:tabular-nums; }}
@container jj-conversation (max-width:760px) {{ .jj-kpis.three {{ grid-template-columns:1fr; }} }}
@container jj-conversation (max-width:520px) {{
  .jj-kpis,.jj-kpis.three {{ grid-template-columns:1fr; }}
  .jj-kpi .val {{ font-size:1.25rem; }}
}}

/* ---- 카드형 묶음 ---- */
[data-testid="stVerticalBlockBorderWrapper"] {{ border-radius:var(--r-md); }}

/* ---- 안내 상자 ---- */

/* ---- 데이터 카드 ---- */
.jj-tag {{ font-size:.8125rem; padding:2px 8px; border-radius:6px; background:var(--stone-50); color:var(--stone); margin:2px 4px 2px 0; display:inline-block; }}
.jj-bar {{ height:6px; border-radius:6px; background:var(--stone-100); margin:10px 0 3px; position:relative; }}
.jj-bar span {{ position:absolute; top:0; bottom:0; border-radius:6px; background:linear-gradient(90deg, var(--sea), var(--sea-400)); }}
.jj-axis {{ display:flex; justify-content:space-between; font-size:.8125rem; color:var(--stone-2); font-variant-numeric:tabular-nums; margin-bottom:4px; }}

/* ---- 펼침 상자 ---- */
[data-testid="stExpander"] details {{ border-radius:var(--r-md); border-color:var(--line); background:var(--card); }}
[data-testid="stExpander"] summary p {{ font-weight:600; }}
/* ---- 도민용 답변: 한 줄 결론 · 알아 두세요 · 최근 소식 ---- */
.jj-answer-summary {{ margin:8px 0 16px; padding:2px 0; }}
/* Markdown의 기본 h2 여백·크기보다 구체적으로 지정해, 강조선과 실제 글줄 높이를 맞춘다. */
.stApp [data-testid="stMarkdownContainer"] h2.jj-headline {{ font-size:1.25rem; font-weight:600; line-height:1.55; color:var(--basalt); letter-spacing:-0.01em; margin:0; padding:0; max-width:var(--measure-copy); text-wrap:pretty; word-break:keep-all; overflow-wrap:break-word; }}
.jj-know {{ background:var(--canola-50); border:1px solid var(--canola-200); border-radius:var(--r-md); padding:12px 16px; margin:4px 0; }}
.jj-know-h {{ font-size:.875rem; font-weight:600; color:var(--canola-800); margin-bottom:4px; }}
.jj-know ul {{ margin:0; padding-left:1.1rem; }}
.jj-know li {{ font-size:.9375rem; line-height:1.65; color:var(--canola-900); margin:2px 0; }}
.jj-know li b {{ color:var(--canola-800); margin-right:4px; }}
/* ---- 대화 화면(Claude·ChatGPT·Gemini 공통 패턴) ---- */
/* 처음 질문은 1120px, 대화·차트는 1200px. */
.st-key-home-workspace {{ width:100%; margin:48px auto 0; gap:12px; container:jj-home / inline-size; }}
.st-key-conversation {{ width:100%; max-width:var(--workspace-answer); margin:16px auto 0; container:jj-conversation / inline-size; }}
[data-testid="stChatInputTextArea"]::placeholder {{ color:var(--placeholder); opacity:1; }}
.jj-greet-s {{ margin-left:auto; margin-right:auto; }}
.jj-greet {{ text-align:center; padding:0 0 32px; }}  /* 소개 문단 ↔ 입력창 약 28px(레퍼런스처럼 입력창에 숨 쉴 공간) */
.jj-greet-mark {{ display:flex; justify-content:center; }}
.stApp [data-testid="stMarkdownContainer"] h1.jj-greet-h {{ font-size:2rem; font-weight:600; line-height:1.3; margin:0; padding:0; color:var(--basalt); }}
.jj-greet-s {{ font-size:1rem; color:var(--stone); line-height:1.7; }}
.jj-q-row {{ display:flex; justify-content:flex-end; margin:8px 0 2px; }}
.jj-q {{ background:var(--sea-50); color:var(--basalt); border:1px solid var(--sea-100); padding:10px 16px; border-radius:20px 20px 4px 20px; font-size:1rem; font-weight:500; line-height:1.55; max-width:min(70%, 720px); }}
/* 차트 제목 */
.jj-ct {{ margin:14px 0 0; }}
.jj-ct h3 {{ font-size:1rem; font-weight:600; color:var(--basalt); letter-spacing:-0.01em; margin:0; padding:0; }}
.jj-ct div {{ font-size:.875rem; color:var(--stone); margin-top:2px; }}
/* 홈 입력은 소개와 예시 사이의 정상 흐름, 대화 입력의 하단 고정은 Streamlit에 맡긴다. */
.st-key-home-composer {{ gap:0; }}
/* Streamlit의 실제 입력과 버튼을 한 입력 패널 안에 둔다. 장식용 가짜 툴바는 만들지 않는다. */
[data-testid="stVerticalBlockBorderWrapper"]:has(>div>.st-key-home-composer),[data-testid="stVerticalBlockBorderWrapper"]:has(>.st-key-home-composer) {{ border:1px solid var(--line-2) !important; box-shadow:0 4px 18px rgba(28,50,62,.055); }}
[data-testid="stVerticalBlockBorderWrapper"]:has(>div>.st-key-home-composer:focus-within),[data-testid="stVerticalBlockBorderWrapper"]:has(>.st-key-home-composer:focus-within) {{ border-color:var(--sea) !important; outline:2px solid var(--sea); outline-offset:2px; }}
.st-key-home-composer [data-testid="stChatInput"] {{ border:none; border-radius:0 !important; box-shadow:none; }}
.st-key-home-composer [data-testid="stChatInput"]:focus-within {{ border:0 !important; box-shadow:none; outline:none; }}
.st-key-composer-tools {{ display:flex; flex-direction:row; align-items:center; justify-content:space-between; gap:12px; }}
.st-key-composer-tools > [data-testid="stElementContainer"] {{ width:auto; flex:0 1 auto; }}
/* 입력창 안 도구는 작은 알약 칩(레퍼런스의 'Add files' 칩). 칩 왼쪽 끝을 입력 글자 시작선에 맞춘다. */
.st-key-composer-tools button {{ font-size:.8125rem !important; padding:4px 12px 4px 10px !important; min-height:32px; border:1px solid var(--line) !important; border-radius:999px !important; background:var(--surface-2) !important; color:var(--stone) !important; gap:4px; }}
.st-key-composer-tools button:hover {{ border-color:var(--sea-100) !important; background:var(--sea-50) !important; color:var(--sea-700) !important; }}
.st-key-composer-tools button [data-testid="stIconMaterial"] {{ font-size:16px !important; }}
.jj-composer-hint {{ font-size:.8125rem; color:var(--stone); }}
.stApp [data-testid="stMarkdownContainer"] h2.jj-suggestions-title {{ line-height:1.5; padding:0; }}  /* 이전엔 카드와 4px 겹쳤음: 제목 ↔ 카드 8px 확보 */
[data-testid="stChatInputSubmitButton"] {{ background:var(--sea) !important; border-radius:50% !important; width:38px; height:38px; color:var(--white) !important; }}
[data-testid="stChatInputSubmitButton"]:disabled {{ background:var(--disabled) !important; }}
[data-testid="stChatInputSubmitButton"] svg {{ fill:var(--white) !important; color:var(--white) !important; }}
.jj-disclaimer {{ max-width:var(--measure-copy); text-align:center; font-size:.8125rem; color:var(--stone-2); line-height:1.6; margin:0 auto 8px; }}
.jj-follow-h {{ font-size:.875rem; font-weight:600; color:var(--stone); margin:12px 0 4px; }}
[class*="st-key-fu-"] button {{ min-height:44px !important; font-size:.9375rem !important; border-radius:999px !important; }}
[class*="st-key-new-chat"] button {{ justify-content:flex-end !important; }}
/* 빈 화면의 처리 단계 안내(작게) */
.jj-flow {{ display:flex; flex-wrap:wrap; justify-content:center; align-items:center; gap:6px 8px; margin:8px 0 4px; font-size:.875rem; color:var(--stone); }}
.jj-flow-h {{ font-weight:600; margin-right:4px; }}
.jj-flow b {{ display:inline-flex; width:18px; height:18px; border-radius:50%; background:var(--sea-50); color:var(--sea-700); align-items:center; justify-content:center; font-size:.8125rem; margin-right:2px; }}
.jj-flow .arr {{ color:var(--line-2); }}
/* ---- 토스페이스 이모지 ---- */
/* ---- 탭별 고도화: 요약 타일 · 브리핑 카드 · 한눈에 보기 · 예시 질문 ---- */
.jj-tiles {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(200px, 1fr)); gap:12px; margin:8px 0 16px; }}
.jj-tile {{ display:flex; gap:12px; align-items:center; background:var(--card); border:1px solid var(--line); border-radius:var(--r-md); padding:14px 16px; box-shadow:var(--shadow-1); }}
.jj-tile .ic {{ font-size:1.5rem; line-height:1; }}
.jj-tile .k {{ font-size:.8125rem; color:var(--stone); font-weight:600; }}
.jj-tile .v {{ font-size:1rem; font-weight:600; color:var(--basalt); margin-top:2px; }}
.jj-bcards {{ display:grid; grid-template-columns:repeat(3, minmax(0,1fr)); gap:12px; margin:8px 0 4px; }}
@media (max-width:900px) {{ .jj-bcards {{ grid-template-columns:repeat(2, minmax(0,1fr)); }} }}
@media (max-width:560px) {{ .jj-bcards {{ grid-template-columns:1fr; }} }}
.jj-bcard {{ background:var(--card); border:1px solid var(--line); border-radius:var(--r-md); padding:16px 18px; box-shadow:var(--shadow-1); }}
.jj-bcard .top {{ font-size:.875rem; color:var(--stone); font-weight:600; display:flex; align-items:center; gap:6px; }}
.jj-bcard .who {{ font-size:1.25rem; font-weight:600; color:var(--basalt); margin-top:10px; letter-spacing:-0.01em; }}
.jj-bcard .chg {{ font-size:1.5rem; font-weight:600; margin-top:2px; letter-spacing:-0.01em; }}
.jj-bcard .chg span {{ font-size:.9375rem; font-weight:600; margin-left:2px; }}
.jj-bcard .chg.up {{ color:var(--up-text); }} .jj-bcard .chg.down {{ color:var(--down-text); }}
.jj-bcard .per {{ font-size:.8125rem; color:var(--stone-2); margin-top:8px; }}
.jj-glance {{ background:var(--card); border:1px solid var(--sea-100); border-radius:var(--r-lg); padding:16px 20px; margin:8px 0 8px; }}
.jj-glance .h {{ font-size:.9375rem; font-weight:600; color:var(--sea-700); margin-bottom:6px; }}
.jj-glance {{ border-left:4px solid var(--tangerine) !important; }}
.jj-glance ul {{ margin:0; padding-left:1.1rem; }}
.jj-glance li {{ font-size:1rem; line-height:1.7; color:var(--basalt); }}
[class*="st-key-dx-"] button,[class*="st-key-bq-"] button {{ min-height:36px !important; font-size:.9375rem !important; border-radius:999px !important; padding:6px 14px !important; box-shadow:none !important; }}
/* ---- 교차 검증 카드 ---- */
.jj-chg {{ display:inline-block; font-weight:600; font-size:.9375rem; padding:2px 8px; border-radius:999px; white-space:nowrap; }}
.jj-chg.up {{ background:var(--up-bg); color:var(--up-text); }} .jj-chg.down {{ background:var(--down-bg); color:var(--down-text); }}
.jj-xcheck {{ background:var(--card); border:1px solid var(--line); border-radius:var(--r-md); padding:16px 20px; margin:8px 0 12px; box-shadow:var(--shadow-1); }}
.jj-xcheck .h {{ font-size:1rem; font-weight:600; color:var(--basalt); letter-spacing:-0.01em; }}
.jj-xcheck .vs {{ display:grid; grid-template-columns:1fr auto 1fr; gap:12px; align-items:stretch; margin:12px 0; }}
.jj-xcheck .side {{ background:var(--sand); border-radius:var(--r-sm); padding:10px 14px; }}
.jj-xcheck .side .nm {{ font-size:.875rem; color:var(--stone); font-weight:600; margin-bottom:6px; }}
.jj-xcheck .side .per {{ font-size:.8125rem; color:var(--stone-2); margin-top:6px; }}
.jj-xcheck .mid {{ align-self:center; font-size:.875rem; font-weight:600; color:var(--stone-2); }}
.jj-xcheck .verdict {{ font-size:1rem; font-weight:600; color:var(--sea-700); margin-bottom:4px; }}
.jj-xcheck ul {{ margin:0; padding-left:1.1rem; }}
.jj-xcheck li {{ font-size:.9375rem; color:var(--stone); line-height:1.65; }}
@media (max-width:640px) {{ .jj-xcheck .vs {{ grid-template-columns:1fr; }} .jj-xcheck .mid {{ display:none; }} }}

/* ---- 브리핑 상세 카드 머리글: 줄 수 고정으로 옆 카드와 높이 맞춤 ---- */
.jj-dh .t {{ font-size:1rem; font-weight:600; color:var(--basalt); white-space:nowrap; overflow:hidden; text-overflow:ellipsis; display:flex; gap:6px; align-items:center; }}
.jj-dh .m {{ font-size:.8125rem; color:var(--stone-2); margin-top:4px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}
.jj-dstats {{ display:grid; grid-template-columns:repeat(3, minmax(0,1fr)); gap:8px; margin-top:12px; min-height:62px; }}
.jj-dstats .cell {{ background:var(--sand); border-radius:var(--r-sm); padding:8px 10px; min-width:0; }}
.jj-dstats .k {{ font-size:.8125rem; color:var(--stone); font-weight:600; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}
.jj-dstats .v {{ font-size:.9375rem; font-weight:600; color:var(--basalt); margin-top:3px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}
.jj-dstats .v .jj-chg {{ font-size:.8125rem; padding:1px 6px; }}

/* ---- 데이터 안내 카드: 구역을 나누고 여백을 넉넉히 ---- */
.jj-dcard .hd {{ display:flex; justify-content:space-between; align-items:center; gap:12px; }}
.jj-dcard .hd .t {{ font-size:1rem; font-weight:600; color:var(--basalt); letter-spacing:-0.01em; display:flex; gap:8px; align-items:center; }}
.jj-dcard .hd a {{ font-size:.875rem; font-weight:600; color:var(--sea-700); text-decoration:none; white-space:nowrap; }}
.jj-dcard .hd a:hover {{ text-decoration:underline; }}
.jj-dcard .desc {{ font-size:.9375rem; color:var(--stone); line-height:1.6; margin-top:6px; }}
.jj-dcard .meta {{ display:grid; grid-template-columns:1fr 1fr; gap:8px; margin-top:14px; }}
.jj-dcard .meta > div {{ background:var(--sand); border-radius:var(--r-sm); padding:8px 12px; }}
.jj-dcard .k {{ display:block; font-size:.8125rem; color:var(--stone); font-weight:600; }}
.jj-dcard .v {{ display:block; font-size:.9375rem; color:var(--basalt); font-weight:600; margin-top:2px; }}
.jj-dcard .jj-bar {{ margin-top:16px; }}
.jj-dcard .dims {{ margin-top:14px; }}
.jj-dcard .tags {{ display:flex; flex-wrap:wrap; gap:6px; margin-top:6px; }}
.jj-dcard .tags .jj-tag {{ margin:0; font-size:.875rem; padding:3px 10px; border-radius:999px; background:var(--sea-50); color:var(--sea-700); }}
/* 데이터 카드: 나눠 볼 기준 ↔ 예시 질문 사이 16px, 예시 질문 제목은 다른 구역 제목과 같은 모양 */
[class*="st-key-dx-"] {{ margin-top:16px; }}
[class*="st-key-dx-"] label p {{ font-size:.8125rem !important; font-weight:600 !important; color:var(--stone) !important; }}
.jj-dcard .desc {{ min-height:0; }}
.jj-sys {{ width:100%; border-collapse:collapse; font-size:.8125rem; margin-top:6px; }}
.jj-sys td {{ padding:4px 4px; border-bottom:1px solid var(--line); vertical-align:top; color:var(--stone); }}
.jj-sys td:first-child {{ width:20px; }}
/* ---- 얇은 상단 바(ChatGPT·Claude·구글 방식) ---- */

/* ---- 답 아래 동작: 실제 세 항목만 묶고 좁은 작업대에서는 위에서 아래로 ---- */
.jj-actbar-line {{ border-top:1px solid var(--line); margin:8px 0 0; }}
[class*="st-key-answer-actions-"] {{ max-width:32rem; width:100%; container:jj-actions / inline-size; }}
[class*="st-key-answer-actions-"] [data-testid="stColumn"] {{ min-width:0; }}
[class*="st-key-answer-actions-"] [data-testid="stButton"] button,[class*="st-key-answer-actions-"] [data-testid="stDownloadButton"] button {{ min-height:40px !important; padding:8px !important; font-size:.875rem !important; color:var(--stone) !important; }}
[class*="st-key-answer-actions-"] [data-testid="stButton"] button p,[class*="st-key-answer-actions-"] [data-testid="stDownloadButton"] button p {{ white-space:normal; }}
@media (pointer:coarse) {{
  [class*="st-key-answer-actions-"] [data-testid="stButton"] button,[class*="st-key-answer-actions-"] [data-testid="stDownloadButton"] button {{ min-height:44px !important; }}
}}
.jj-know li.later {{ color:var(--stone); font-size:.875rem; list-style:none; margin-left:-1.1rem; margin-top:6px; padding-top:6px; border-top:1px dashed var(--canola-200); }}
/* 사이드바가 닫혀 있으면 열기 버튼과 로고 사이 공간을 확보한다. */
/* 접힘 버튼(stSidebarCollapsedControl)은 사이드바가 열려 있어도 DOM에 남으므로, 실제로 닫힌 상태로 판단한다. */

/* ---- 상단 바: 현재 위치와 실제 데이터·도움말 동작 ---- */
.st-key-page-header {{ container:jj-header / inline-size; }}
.st-key-page-header [data-testid="stColumn"] {{ min-width:0; }}
.jj-workspace-header {{ display:flex; align-items:center; }}
.jj-workspace-header .home {{ color:var(--sea); display:flex; align-items:center; }}
.jj-workspace-header .path {{ color:var(--stone); }}
.jj-workspace-header .slash {{ color:var(--icon); }}
.jj-workspace-header .current {{ color:var(--basalt); }}
.st-key-header-tools {{ display:flex; flex-direction:row; justify-content:flex-end; }}
.st-key-header-tools > div {{ width:auto !important; flex:0 0 auto !important; }}
.st-key-header-tools [data-testid="stPopover"] > button {{ font-size:.8125rem; min-height:38px; padding:8px 10px; border:1px solid var(--line); border-radius:8px; background:var(--white); }}
.jj-connection {{ display:inline-flex; align-items:center; gap:6px; white-space:nowrap; }}
.jj-connection i {{ width:6px; height:6px; border-radius:50%; background:var(--sea); }}
/* 펼치기 버튼(왼쪽 위 36px)과 겹칠 때만 비켜 준다. 넓은 화면에서는 본문이 가운데로 와서 겹치지 않는다. */
@media (max-width:1500px) {{
  .stApp:has([data-testid="stSidebar"][aria-expanded="false"]) .jj-workspace-header {{ padding-left:36px; }}
}}
@container jj-header (max-width:850px) {{
  .st-key-page-header > [data-testid="stHorizontalBlock"] {{ display:grid; grid-template-columns:minmax(0,1fr) auto; gap:12px; }}
  .st-key-page-header > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {{ width:auto !important; flex:none !important; }}
  .jj-workspace-header .path,.jj-workspace-header .slash {{ display:none; }}
  .st-key-header-tools > div:has(.jj-connection) {{ display:none; }}
}}
@container jj-header (max-width:520px) {{
  .st-key-page-header > [data-testid="stHorizontalBlock"] {{ grid-template-columns:1fr; gap:8px; }}
  .st-key-header-tools {{ justify-content:flex-start; }}
}}
@media (max-width:760px) {{
  .st-key-page-header > [data-testid="stHorizontalBlock"] {{ flex-direction:column; gap:8px; }}
  .st-key-page-header > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {{ width:100%; flex:none; }}
  .st-key-header-tools {{ justify-content:flex-start; }}
  .st-key-home-workspace {{ margin-top:32px; }}
  .stApp [data-testid="stMarkdownContainer"] h1.jj-greet-h {{ font-size:1.75rem; }}
  .jj-greet-s {{ font-size:.9375rem; }}
  .jj-composer-hint {{ display:none; }}
}}
/* 답변 위의 새 대화도 자기 행을 쓴다. 사이드바가 열려 있으면 중복 동작을 숨긴다. */
[data-testid="stHorizontalBlock"]:has([class*="st-key-new-chat"]) {{ margin:0 0 4px; }}
.stApp:has([data-testid="stSidebar"][aria-expanded="true"]) [data-testid="stHorizontalBlock"]:has([class*="st-key-new-chat"]) {{ display:none; }}

/* ---- 디자인 점검(2026-11-14) 보정 ---- */
/* 목록: Streamlit 기본 li 왼쪽 여백(0.6em)까지 더해져 제목보다 27px 들어가던 것을 18px로 */
.jj-know ul,.jj-glance ul,.jj-xcheck ul {{ padding-left:18px; }}
.jj-know li,.jj-glance li,.jj-xcheck li {{ padding-left:2px; }}
/* 아래 고정 입력 띠: 흰 띠가 작업 카드 밖(회색 바탕)까지 덮던 것을 바탕색으로 맞춘다. */
[data-testid="stBottom"] > div {{ background:var(--bg); }}
/* 답 아래 이어서 묻기·바로가기는 답 본문(아바타 32 + 간격 12 = 44px 안쪽)과 같은 세로선에 */
.jj-follow-h,.jj-jump {{ padding-left:44px; }}
.st-key-conversation [data-testid="stHorizontalBlock"]:has([class*="st-key-fu-"]) {{ padding-left:44px; }}
.jj-jump {{ margin:12px 0 16px; font-size:.875rem; }}
.jj-know {{ margin-bottom:12px; }}  /* '알아 두세요' ↔ '근거와 처리 과정 보기' 4px → 12px */
.jj-jump a {{ color:var(--sea-700) !important; text-decoration:none; font-weight:600; }}
.jj-jump a:hover {{ text-decoration:underline; }}
@container jj-conversation (max-width:520px) {{
  .jj-follow-h,.jj-jump,.st-key-conversation [data-testid="stHorizontalBlock"]:has([class*="st-key-fu-"]) {{ padding-left:0; }}
}}
/* 브리핑 카드 아래 '이 주제 자세히 묻기': 카드 글자 시작선에 붙이고, 삭제용 빨강 대신 바다색으로 반응 */
[class*="st-key-bq-"] button[kind="tertiary"] {{ padding:6px 0 !important; }}
[class*="st-key-bq-"] button[kind="tertiary"]:hover {{ color:var(--sea-700) !important; }}
/* 파일 올리기 상자의 영어 안내를 한국어로(Streamlit 1.45에는 번역 옵션이 없음) */
[data-testid="stFileUploaderDropzoneInstructions"] > div > span {{ font-size:0 !important; }}
[data-testid="stFileUploaderDropzoneInstructions"] > div > span::after {{ content:"CSV 파일을 여기로 끌어다 놓으세요"; font-size:.9375rem; font-weight:600; color:var(--basalt); }}
[data-testid="stFileUploaderDropzoneInstructions"] > div > small {{ font-size:0 !important; }}
[data-testid="stFileUploaderDropzoneInstructions"] > div > small::after {{ content:"파일당 200MB · CSV(UTF-8·CP949)"; font-size:.8125rem; color:var(--stone); }}
[data-testid="stFileUploaderDropzone"] button {{ font-size:0 !important; }}
[data-testid="stFileUploaderDropzone"] button::after {{ content:"파일 선택"; font-size:.875rem; font-weight:600; }}

/* ---- 디자인 점검 2차: 폭 비율·좁은 화면 ---- */
/* 큰 모니터에서 브리핑·데이터 화면 글줄과 카드가 1,550px까지 늘어나던 것을 1,360px 안에 가운데 정렬.
   (padding의 %는 stMain 폭 기준이라 40px 바깥 여백을 빼고 계산) */
/* 1,360px 상한은 일반 FHD 모니터에서도 카드 안 좌우에 빈 띠를 남겨, 아주 넓은 화면(2,000px 이상)에서만 묶는다. */
/* 상한을 두면 사이드바를 접었을 때 카드 안 좌우에 빈 띠가 생기고 펼치기 버튼과 브레드크럼 사이가 벌어진다.
   카드 안 여백은 항상 32px로 두고, 넓이는 각 화면의 내용(첫 화면 열·카드 격자)이 정한다. */
.block-container {{ padding-left:32px; padding-right:32px; }}
@media (max-width:760px) {{ .block-container {{ padding-left:16px; padding-right:16px; }} }}
/* 보조 문구(st.caption) 대비 4.04 → 기준 4.5 이상: 회색을 한 단계 진하게 */
/* Streamlit 기본 캡션은 opacity .6이라 색을 지정해도 대비가 2.6:1로 떨어진다 → 불투명하게, 색으로만 위계 표현 */
.stApp [data-testid="stCaptionContainer"],.stApp [data-testid="stCaptionContainer"] p {{ color:var(--stone); opacity:1; }}
/* 브리핑 상세 숫자 칸: 좁은 카드에서는 세로로 쌓아 증감 칩이 칸 밖으로 넘치지 않게 */
@media (max-width:640px) {{
  .jj-dstats {{ grid-template-columns:1fr; min-height:0; }}
  .jj-dstats .v {{ white-space:normal; }}
}}
/* ---- 첫 화면 재구성(디자인 점검 3차) ----
   폭 880px(채팅형 첫 화면의 표준 폭) · 덩어리 간격 위계: 인사말→입력 28 / 입력→예시 40 / 예시→처리 단계 32 */
/* 첫 화면 열은 작업 영역 폭에 비례(66%)해 720~1,040px 사이에서 늘어난다: 사이드바를 접어도 양옆이 휑하지 않게 */
.st-key-home-workspace {{ margin-top:clamp(16px, 4vh, 48px); max-width:clamp(720px, 66%, 1040px) !important; }}       /* 내용을 화면 위쪽 1/3 지점에 */
.jj-side-empty,.jj-side-foot p {{ text-wrap:balance; }}
.jj-side-foot p {{ margin:0 0 6px; font-size:.75rem; line-height:1.6; }}
/* 덩어리 안(로고→제목→소개)은 20·14px, 덩어리 사이는 36~48px로 벌려 위계를 만든다 */
.jj-greet-mark {{ margin-bottom:20px; }}
.jj-greet-mark svg {{ width:52px; height:52px; }}
.jj-greet-s {{ margin-top:14px; }}
.jj-greet {{ padding-bottom:40px; }}                                   /* 소개 → 입력창 화면상 36px */
.st-key-home-workspace .jj-disclaimer {{ margin:0 auto; }}
/* (Streamlit 마크다운 아래 -16px 여백과 요소 간격 12px을 감안한 값: 화면상 40px / 12px) */
.stApp [data-testid="stMarkdownContainer"] h2.jj-suggestions-title {{ margin:52px 0 18px; font-size:.875rem; color:var(--stone); font-weight:600; }}
/* 예시 카드: 2×2, 머리(아이콘·분류) 아래 질문 한 줄, 화살표는 오른쪽 가운데. 빈 아래 공간 없이 내용 높이만큼 */
.st-key-home-examples [data-testid="stHorizontalBlock"] {{ grid-template-columns:repeat(2, minmax(0,1fr)) !important; gap:14px; }}
[class*="st-key-suggestion-card-"] {{ padding:16px 18px 14px; background:var(--surface-2); transition:border-color .15s, background .15s; }}
.jj-suggestion-h {{ font-size:.8125rem; color:var(--stone); gap:6px; }}
.jj-suggestion-h .jj-icon {{ font-size:18px; }}
.jj-suggestion-h .jj-it {{ width:24px; height:24px; border-radius:6px; font-size:.875rem; margin-right:2px; }}
/* 첫 화면 등장: 로고 → 입력창 → 예시가 60ms 간격으로 살짝 떠오른다(움직임 줄이기 설정이면 위 규칙으로 꺼짐) */
@keyframes jj-rise {{ from {{ opacity:0; transform:translateY(6px); }} to {{ opacity:1; transform:none; }} }}
.st-key-home-workspace > div {{ animation:jj-rise .4s cubic-bezier(.22,1,.36,1) both; }}
.st-key-home-workspace > div:nth-child(2) {{ animation-delay:.06s; }}
.st-key-home-workspace > div:nth-child(3) {{ animation-delay:.12s; }}
.st-key-home-workspace > div:nth-child(n+4) {{ animation-delay:.18s; }}
/* 머리글 마크다운의 아래 -16px을 상쇄하고 6px 띄운다(22px) */
.st-key-home-examples [data-testid="stButton"] button {{ min-height:0 !important; padding:22px 0 0 !important; align-items:flex-start !important; }}
.st-key-home-examples button p {{ font-size:.9375rem; line-height:1.5; font-weight:600; color:var(--basalt); }}
.st-key-home-examples button [data-testid="stIconMaterial"] {{ margin-top:2px; color:var(--icon); }}   /* 화살표는 질문 첫 줄 높이에: 두 줄 카드와 한 줄 카드에서 같은 자리 */
[class*="st-key-suggestion-card-"]:hover .jj-suggestion-h,[class*="st-key-suggestion-card-"]:hover button p,[class*="st-key-suggestion-card-"]:hover [data-testid="stIconMaterial"] {{ color:var(--sea-700) !important; }}
@container jj-home (max-width:540px) {{
  .st-key-home-examples [data-testid="stHorizontalBlock"] {{ grid-template-columns:1fr !important; }}
}}
/* '예시 질문 더 보기': 입력 폼 같던 테두리 상자 → 가운데 글자 링크. 펼치면 목록만 가볍게 */
.st-key-home-workspace [data-testid="stExpander"] {{ margin-top:6px; }}
.st-key-home-workspace [data-testid="stExpander"] details {{ border:none !important; background:transparent !important; }}
.st-key-home-workspace [data-testid="stExpander"] summary {{ justify-content:center; gap:4px; padding:8px !important; color:var(--sea-700); width:fit-content; margin:0 auto; border-radius:999px; }}
.st-key-home-workspace [data-testid="stExpander"] summary:hover {{ background:var(--sea-50); }}
.st-key-home-workspace [data-testid="stExpander"] summary p {{ font-size:.875rem !important; font-weight:600; flex:none; }}
.st-key-home-workspace [data-testid="stExpanderDetails"] {{ padding:4px 0 0 !important; }}
.st-key-home-workspace [data-testid="stExpanderDetails"] [data-testid="stVerticalBlock"] {{ gap:6px; }}
.st-key-home-workspace [data-testid="stExpanderDetails"] button {{ min-height:40px !important; }}
.st-key-home-workspace .jj-flow {{ margin:36px 0 8px; font-size:.8125rem; }}
.jj-foot {{ margin-top:48px; }}
/* 페이지 제목 묶음(제목·소개) ↔ 첫 내용(타일·한눈에 보기·단계 카드) 12px → 24px */
/* (margin은 Streamlit 마크다운의 -16px과 겹쳐 상쇄되므로 padding으로 띄운다) */
/* (Streamlit이 제목을 stHeadingWithActionElements로 감싸므로 그 다음 형제를 고른다) */
.stApp [data-testid="stHeadingWithActionElements"]:has(.jj-section) + .jj-small {{ padding-bottom:12px; }}                                       /* 본문 끝 ↔ 바닥글을 확실히 떼어 놓는다 */
@media (max-width:760px) {{ .st-key-home-workspace {{ margin-top:24px; }} }}

/* ---- 상단 바·바닥글(디자인 점검 4차) ---- */
/* 화면 맨 위 '스타일 주입' 요소가 빈 줄(+간격 16px)을 차지해 상단 바가 33px 아래에서 시작하던 것을 없앤다.
   display:none 안의 <style>도 그대로 적용된다. */
.block-container [data-testid="stElementContainer"]:has(> [data-testid="stMarkdown"] style) {{ display:none; }}
.block-container {{ padding-top:20px; padding-bottom:28px; }}
@media (max-width:760px) {{ .block-container {{ padding-top:44px; }} }}   /* 좁은 화면: 펼치기 버튼 자리 */
/* 상단 바: 레퍼런스처럼 얇게(행 높이 36px). 왼쪽 위치·오른쪽 도구의 세로 중심을 맞추고 크기 비율을 통일 */
/* ChatGPT·Claude·Gemini처럼 구분선 없이 여백으로만 나눈다 */
.st-key-page-header {{ padding:0 0 8px; border-bottom:none !important; }}
/* 브레드크럼 마크다운의 -16px 때문에 세로 가운데 정렬이 8px 어긋나던 것 */
.st-key-page-header [data-testid="stMarkdownContainer"] {{ margin-bottom:0 !important; }}
.st-key-page-header [data-testid="stColumn"] {{ margin-top:0 !important; margin-bottom:0 !important; }}
.st-key-page-header > [data-testid="stHorizontalBlock"] {{ align-items:center; }}
.jj-workspace-header {{ min-height:36px; gap:8px; }}
.jj-workspace-header .home .jj-icon {{ font-size:20px; }}
.jj-workspace-header .path {{ font-size:.8125rem; }}
.jj-workspace-header .current {{ font-size:.875rem; font-weight:600; }}
.st-key-header-tools {{ gap:6px; align-items:center !important; }}
.st-key-header-tools > [data-testid="stElementContainer"] {{ display:flex; align-items:center; align-self:center; }}
.st-key-header-tools [data-testid="stMarkdown"],.st-key-header-tools [data-testid="stMarkdownContainer"] {{ display:flex; align-items:center; }}
.st-key-header-tools [data-testid="stMarkdownContainer"] p {{ margin:0 !important; }}   /* 문단 아래 16px이 배지를 위로 밀던 것 */
.st-key-header-tools [data-testid="stPopover"] > button,.st-key-header-tools [data-testid="stPopoverButton"] {{ min-height:36px !important; height:36px; padding:0 12px !important; border-radius:var(--r-sm); gap:6px; }}
.st-key-header-tools [data-testid="stPopoverButton"] p {{ font-size:.8125rem !important; font-weight:500; }}
.st-key-header-tools [data-testid="stPopoverButton"] [data-testid="stIconMaterial"] {{ font-size:17px !important; }}
.jj-connection {{ height:28px; padding:0 10px; border-radius:999px; background:var(--sea-50); color:var(--sea-700); font-size:.75rem; font-weight:600; margin-right:4px; }}
/* ---- 사이드바 접기·펼치기(ChatGPT·Claude 패턴) ----
   접기: 사이드바 머리에 항상 보이는 32px 아이콘 버튼(로고 줄과 같은 높이)
   펼치기: 본문 시작선(카드 안 52px)·상단 바 세로 중심(49px)에 맞춘 36px 버튼, 브레드크럼은 그 오른쪽 12px부터 */
[data-testid="stSidebar"] {{ transition:transform .3s, margin-left .3s; }}
[data-testid="stSidebarCollapseButton"] {{ display:flex !important; }}
[data-testid="stSidebarCollapseButton"] button,[data-testid="stSidebarCollapsedControl"] button {{ width:32px; height:32px; display:flex; align-items:center; justify-content:center; border-radius:var(--r-sm); color:var(--stone) !important; transition:background .15s, color .15s; }}
[data-testid="stSidebarCollapseButton"] button:hover {{ background:rgba(255,255,255,.85); color:var(--basalt) !important; }}
/* 상단 바 세로 중심(카드 위 16 + 안쪽 20 + 행 높이 36의 절반 = 54px)에 버튼 중심을 맞춘다 */
[data-testid="stSidebarCollapsedControl"] {{ position:fixed !important; top:32px !important; left:52px !important; z-index:10; padding:0 !important; height:auto !important; }}
[data-testid="stSidebarCollapsedControl"] [data-testid="stLogoSpacer"] {{ display:none; }}
[data-testid="stSidebarCollapsedControl"] button {{ width:36px; height:36px; background:var(--white); border:1px solid var(--line); box-shadow:0 1px 2px rgba(35,41,43,.06); }}
[data-testid="stSidebarCollapsedControl"] button:hover {{ background:var(--sea-50); border-color:var(--sea-100); color:var(--sea-700) !important; }}
@media (max-width:2100px) {{
  .stApp:has([data-testid="stSidebar"][aria-expanded="false"]) .jj-workspace-header {{ padding-left:48px !important; }}
}}
@media (max-width:760px) {{
  [data-testid="stSidebarCollapsedControl"] {{ top:16px !important; left:24px !important; }}
  .stApp:has([data-testid="stSidebar"][aria-expanded="false"]) .jj-workspace-header {{ padding-left:0 !important; }}
}}

/* 입력창: 대화형 서비스의 부드러운 큰 모서리 */
[data-testid="stVerticalBlockBorderWrapper"]:has(>div>.st-key-home-composer),[data-testid="stVerticalBlockBorderWrapper"]:has(>.st-key-home-composer) {{ border-radius:22px !important; }}
/* 바닥글: 마크다운의 -16px 때문에 카드 아래 끝과 9px만 떨어져 있던 것을 28px 이상으로 */
.jj-foot {{ padding:16px 0 20px; }}
.jj-side-foot {{ padding-top:14px; }}

/* ---- 디자인 점검 5차: unslop 다듬기 모드 · 제주 색 · 입력창 ----
   참고: unslop by Damir Sokolovsky (@heydamir), CC BY 4.0 — 원칙만 참고(문장·코드 복제 없음) */
/* 큰 제목만 살짝 좁게, 작은 글자는 0 */
.stApp [data-testid="stMarkdownContainer"] h1.jj-greet-h {{ letter-spacing:-0.02em; }}
/* 사이드바 메뉴: 행 40px · 간격 2px(공용 PC 클릭 편의로 지침 32~36보다 약간 크게) */
.st-key-nav [data-testid="stButtonGroup"],.st-key-nav [data-testid="stButtonGroup"] > div {{ gap:2px !important; }}
.st-key-nav button {{ min-height:40px !important; padding:8px 12px !important; }}
/* 제주 표식 하나: 지금 보고 있는 화면 메뉴 왼쪽의 짧은 감귤색 막대(이곳에만 쓴다) */
[class*="st-key-nav"] button[kind="segmented_controlActive"],[class*="st-key-nav"] button[aria-checked="true"] {{ box-shadow:inset 3px 0 0 var(--tangerine) !important; background:var(--sea-active) !important; }}
/* 선 아이콘(Material Symbols)은 한 크기·글자 색으로 */
.jj-trust > span {{ display:inline-flex; align-items:center; gap:6px; }}
/* 칩 스타일(테두리·여백)이 칩 안 아이콘에도 걸려 아이콘이 상자에 갇히던 것 */
.jj-trust .jj-icon {{ border:none !important; padding:0 !important; background:none !important; border-radius:0 !important; }}
/* 단계 카드 설명 글자 규칙(14px)이 아이콘까지 줄이던 것 */
.jj-isteps .ico,.jj-isteps .ico .jj-icon {{ font-size:18px !important; line-height:1 !important; }}
.jj-trust .jj-icon,.jj-know-h .jj-icon {{ font-size:16px; color:var(--stone); }}
.jj-know-h {{ display:flex; align-items:center; gap:6px; }}
.jj-know-h .jj-icon {{ color:var(--canola-700); }}
.jj-tile .ic {{ display:inline-flex; align-items:center; justify-content:center; width:40px; height:40px; border-radius:var(--r-sm); background:var(--sand); }}
.jj-tile .ic .jj-icon {{ font-size:20px; color:var(--sea-700); }}
.jj-isteps .ico {{ display:inline-flex; align-items:center; justify-content:center; width:32px; height:32px; border-radius:var(--r-sm); background:var(--sand); }}
.jj-isteps .ico .jj-icon {{ font-size:18px; color:var(--sea-700); }}
.jj-isteps .n {{ letter-spacing:0; }}
.jj-sys .jj-icon {{ font-size:16px; color:var(--sea); }}
/* 숫자는 한 형식·고정폭 숫자 */
.jj-kpi .val,.jj-bcard .chg,.jj-tile .v,.jj-dstats .v {{ font-variant-numeric:tabular-nums; }}
/* 첫 화면의 제주 장면: 한라산·오름·유채밭·바다 지평선으로 첫 화면을 마무리(화면의 색은 여기에 모은다) */
/* 원본 비율(1600:130)대로 그려 한라산의 완만한 순상 화산 능선을 살리고, 양 끝은 흐리게 지워 바탕에 녹인다 */
.st-key-home-workspace .jj-scene {{ height:auto; aspect-ratio:1600 / 130; margin:20px 0 0; border-radius:0; -webkit-mask-image:linear-gradient(90deg, transparent 0, #000 14%, #000 86%, transparent 100%); mask-image:linear-gradient(90deg, transparent 0, #000 14%, #000 86%, transparent 100%); }}
/* 소개 문장은 넓은 화면에서 한 줄 */
.jj-greet-s {{ max-width:none; }}

/* 입력창(ChatGPT·Claude·시안 공통): 위 입력 칸 / 아래 한 줄 = 왼쪽 도구 · 오른쪽 안내+보내기 */
.st-key-home-composer {{ position:relative; }}
.st-key-home-composer [data-testid="stElementContainer"]:has([data-testid="stChatInput"]),.st-key-home-composer [data-testid="stChatInput"],.st-key-home-composer [data-testid="stChatInput"] > div {{ position:static !important; }}
.st-key-home-composer [data-testid="stChatInput"] div:has(> [data-testid="stChatInputSubmitButton"]) {{ top:auto !important; bottom:0 !important; right:0 !important; height:36px; display:flex; align-items:center; }}
.st-key-home-composer [data-testid="stChatInputSubmitButton"] {{ width:36px !important; height:36px !important; }}
.st-key-home-composer [data-testid="stChatInput"] textarea {{ padding-right:0 !important; }}
.st-key-composer-tools {{ min-height:36px; padding-right:48px; }}   /* 보내기 버튼 자리 */
/* 안쪽 여백을 네 방향 같게(ChatGPT·Claude): 패널 위아래 12·좌우 16, 그 안의 Streamlit 여백(왼쪽 16·위아래 4)은 없앤다.
   → 글자 시작선 = 칩 왼쪽 끝(17px), 보내기 버튼 오른쪽 끝 17px, 칩·버튼 아래 13px, 입력 칸 ↔ 도구 줄 8px */
[data-testid="stVerticalBlockBorderWrapper"]:has(>div>.st-key-home-composer),[data-testid="stVerticalBlockBorderWrapper"]:has(>.st-key-home-composer) {{ padding:12px 16px !important; }}
.st-key-home-composer [data-testid="stChatInput"] {{ padding:0 !important; min-height:40px; }}
.st-key-home-composer [data-testid="stChatInput"] > div {{ padding-left:0 !important; }}
.st-key-home-composer [data-testid="stChatInput"] textarea {{ min-height:40px !important; padding:6px 0 6px 2px !important; }}
.st-key-composer-tools {{ padding-left:0 !important; margin-top:8px; }}
/* 누르면 Streamlit이 입력 칸에 붙여 그리는 안쪽 테두리가 글자에 겹쳐 보이던 것 → 안쪽 테두리 제거,
   바깥은 테두리 색 + 옅은 번짐 하나(외곽선과 테두리가 이중으로 보이지 않게) */
.st-key-home-composer [data-testid="stChatInput"] > div,
.st-key-home-composer [data-testid="stChatInput"] > div:focus-within {{ border:none !important; box-shadow:none !important; }}
[data-testid="stVerticalBlockBorderWrapper"]:has(>div>.st-key-home-composer:focus-within),
[data-testid="stVerticalBlockBorderWrapper"]:has(>.st-key-home-composer:focus-within) {{
  outline:none !important; border-color:var(--sea) !important; box-shadow:0 0 0 3px rgba(15,124,128,.12) !important; }}

/* ---- 사이드바 재구성(Dribbble 사이드바 시안·ChatGPT·Claude 공통) ----
   폭 240 · 머리(로고=첫 화면 버튼 + 접기) → 새 대화 → 메뉴 | 최근 대화 | (아래 고정) 관리·출처
   구획 제목은 위 24·아래 8, 구획 사이는 얇은 구분선 */
[data-testid="stSidebar"][aria-expanded="true"] {{ width:240px !important; min-width:240px !important; max-width:240px !important; }}
[data-testid="stSidebar"][aria-expanded="false"] {{ width:240px !important; min-width:240px !important; max-width:240px !important; margin-left:-240px !important; }}
[data-testid="stSidebarUserContent"] {{ padding:16px 12px 16px !important; }}
/* 아래 묶음(관리·출처)을 바닥에 붙이기 위해 사이드바 내용을 화면 높이만큼 세운다 */
[data-testid="stSidebarUserContent"] > div {{ min-height:calc(100dvh - 32px); display:flex; flex-direction:column; }}
[data-testid="stSidebarUserContent"] > div > [data-testid="stVerticalBlockBorderWrapper"] {{ flex:1; display:flex; flex-direction:column; }}
[data-testid="stSidebarUserContent"] > div > [data-testid="stVerticalBlockBorderWrapper"] > [data-testid="stVerticalBlock"] {{ flex:1; }}
[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.jj-side-h.admin) {{ margin-top:auto; }}
/* 로고 버튼: 누르면 첫 화면. 로고는 배경 그림, 아래 줄 '제주 데이터 AI'는 덧붙인 글자 */
.st-key-sb-home {{ margin-right:40px; }}                         /* 오른쪽 접기 버튼 자리 */
.st-key-sb-home button {{ position:relative; width:100%; min-height:48px !important; padding:6px 8px 6px 50px !important; justify-content:flex-start !important; text-align:left; background:transparent !important; border:none !important; box-shadow:none !important; border-radius:var(--r-md) !important; transition:background .15s; }}
.st-key-sb-home button::before {{ content:""; position:absolute; left:6px; top:50%; width:36px; height:36px; transform:translateY(-50%); background:url("{LOGO_URI}") center / contain no-repeat; }}
.st-key-sb-home button:hover {{ background:rgba(255,255,255,.75) !important; }}
.st-key-sb-home button [data-testid="stMarkdownContainer"] {{ text-align:left; }}
.st-key-sb-home button p {{ font-size:1.0625rem !important; font-weight:600 !important; color:var(--basalt) !important; line-height:1.3; }}
.st-key-sb-home button [data-testid="stMarkdownContainer"]::after {{ content:"제주 데이터 AI"; display:block; font-size:.75rem; font-weight:400; color:var(--stone); line-height:1.4; }}
[data-testid="stSidebarHeader"] {{ top:24px !important; right:12px !important; }}   /* 접기 버튼 = 로고 줄 세로 중심 */
/* 새 대화: 머리와 12px, 높이 40 */
[class*="st-key-sb-new"] {{ margin-top:4px; }}
[class*="st-key-sb-new"] button {{ min-height:40px !important; border-radius:var(--r-sm) !important; font-size:.875rem !important; }}
/* 구획 제목과 구분선 */
/* (아래 12px = 마크다운 -16 + 블록 간격 8을 상쇄하고 화면상 8px) */
[data-testid="stSidebar"] .jj-side-h {{ margin:16px 8px 0; padding-bottom:16px; font-size:.75rem; color:var(--stone-2); }}
[data-testid="stSidebar"] .jj-side-h.sep {{ margin-top:12px; padding-top:16px; border-top:1px solid var(--line); }}
[data-testid="stSidebar"] .jj-side-h.admin {{ margin-top:16px; }}
.jj-side-empty {{ padding:2px 8px 4px 13px; font-size:.8125rem; white-space:nowrap; }}   /* 글 시작을 사이드바 정렬선(32px)에 */
.st-key-nav button,[class*="st-key-chat-"] button {{ padding-left:10px !important; }}
.jj-side-foot {{ margin-top:8px; padding:12px 8px 0; }}

/* ---- 펼친 사이드바 정렬선 통일: 항목 박스 19px + 안쪽 12px → 아이콘 31px(18px), 글자 57px(14px).
   섹션 제목·출처도 같은 31px 선에서 시작(ChatGPT·Claude처럼 한 줄 기준선) ---- */
[data-testid="stSidebar"][aria-expanded="true"] :is([data-testid="stButtonGroup"] button,[class*="st-key-chat-"] button,[data-testid="stExpander"] summary,[data-testid="stPopover"] button,[class*="st-key-sb-new"] button) {{ padding-left:12px !important; padding-right:12px !important; justify-content:flex-start !important; }}
[data-testid="stSidebar"][aria-expanded="true"] :is([data-testid="stButtonGroup"] button,[class*="st-key-chat-"] button,[data-testid="stExpander"] summary,[data-testid="stPopover"] button,[class*="st-key-sb-new"] button) :is(div,span):has(> [data-testid="stIconMaterial"]) {{ width:18px; min-width:18px; font-size:18px; margin:0 8px 0 0 !important; flex:none; justify-content:flex-start !important; }}
/* 펼치기 메뉴는 테두리가 없어 버튼보다 1px 안쪽 → 13px로 같은 선, 아이콘 칸 18px */
[data-testid="stSidebar"][aria-expanded="true"] :is([data-testid="stExpander"] summary,[class*="st-key-chat-"] button) {{ padding-left:13px !important; }}
/* 팝오버 버튼은 자체 gap 8px가 아이콘 여백에 더해져 글자가 8px 밀린다 → gap 0, 펼침 화살표만 오른쪽 끝 */
[data-testid="stSidebar"][aria-expanded="true"] [data-testid="stPopover"] button {{ gap:0 !important; }}
[data-testid="stSidebar"][aria-expanded="true"] [data-testid="stPopover"] button > div:last-child {{ margin-left:auto !important; margin-right:-1px !important; }}
/* '관리' 두 항목(펼치기 메뉴·팝오버)은 같은 종류 → 글자색·굵기·높이 통일 */
[data-testid="stSidebar"][aria-expanded="true"] [data-testid="stPopover"] button p {{ color:var(--text-2); font-weight:500 !important; }}
@media (min-width:761px) {{ [data-testid="stSidebar"][aria-expanded="true"] :is([data-testid="stExpander"] summary,[data-testid="stPopover"] button) {{ min-height:40px !important; height:40px; }} }}
[data-testid="stSidebar"][aria-expanded="true"] [data-testid="stExpander"] summary > span > span:has([data-testid="stExpanderIcon"]) {{ width:18px; font-size:18px; }}
[data-testid="stSidebar"][aria-expanded="true"] [data-testid="stExpanderIcon"] {{ font-size:18px !important; width:18px; }}
[data-testid="stSidebar"][aria-expanded="true"] :is([data-testid="stButtonGroup"] button,[class*="st-key-chat-"] button,[data-testid="stExpander"] summary,[data-testid="stPopover"] button,[class*="st-key-sb-new"] button) [data-testid="stIconMaterial"]:first-child {{ font-size:18px !important; width:18px; height:18px; margin:0 !important; flex:none; }}
[data-testid="stSidebar"][aria-expanded="true"] :is([data-testid="stButtonGroup"] button,[class*="st-key-chat-"] button,[data-testid="stExpander"] summary,[data-testid="stPopover"] button) p {{ font-size:.875rem !important; margin:0 !important; }}
[data-testid="stSidebar"][aria-expanded="true"] [class*="st-key-sb-new"] button p {{ font-size:.9375rem !important; margin:0 !important; }}
[data-testid="stSidebar"] .jj-side-h,[data-testid="stSidebar"] .jj-side-foot p {{ padding-left:5px; }}
/* ---- 접은 사이드바 = 아이콘 레일(ChatGPT·Claude 방식, 넓은 화면만) ----
   예전: 사이드바가 완전히 사라지고 펼치기 버튼만 작업 카드 안에 떠 있었다.
   지금: 64px 막대에 펼치기 · 새 대화 · 메뉴 4개 아이콘이 세로로 남아 접어도 이동할 수 있다. 글자는 화면 읽기용으로만 남긴다. */
@media (min-width:761px) {{
  [data-testid="stSidebar"][aria-expanded="false"] {{ transform:none !important; margin-left:0 !important;
    width:64px !important; min-width:64px !important; max-width:64px !important; transition:width .2s cubic-bezier(.22,1,.36,1); }}
  [data-testid="stSidebar"][aria-expanded="false"] [data-testid="stSidebarUserContent"] {{ padding:76px 0 16px !important; }}
  /* 레일 안 모든 버튼 44px 한 열, 레일(64px) 가운데 = 왼쪽 10px */
  [data-testid="stSidebar"][aria-expanded="false"] :is(.st-key-nav, .st-key-nav [data-testid="stButtonGroup"],
    .st-key-nav [data-testid="stButtonGroup"] > div, [class*="st-key-sb-new"]) {{ width:44px !important; min-width:44px !important; }}
  [data-testid="stSidebar"][aria-expanded="false"] [data-testid="stElementContainer"] {{ width:auto !important; }}
  [data-testid="stSidebar"][aria-expanded="false"] [data-testid="stSidebarHeader"] {{ display:none !important; }}
  [data-testid="stSidebar"][aria-expanded="false"] [data-testid="stElementContainer"]:has(.st-key-sb-home, .jj-side-h, .jj-side-empty,
    .jj-side-foot, [data-testid="stExpander"], [data-testid="stPopover"], [class*="st-key-chat-"], iframe) {{ display:none !important; }}
  [data-testid="stSidebar"][aria-expanded="false"] :is(.st-key-sb-home, [class*="st-key-chat-"], [data-testid="stExpander"],
    [data-testid="stPopover"], .jj-side-foot) {{ display:none !important; }}
  [data-testid="stSidebar"][aria-expanded="false"] [data-testid="stSidebarContent"] {{ overflow:hidden !important; }}
  [data-testid="stSidebar"][aria-expanded="false"] [data-testid="stSidebarUserContent"] > div > [data-testid="stVerticalBlockBorderWrapper"] > [data-testid="stVerticalBlock"] {{ gap:4px; align-items:center; }}
  [data-testid="stSidebar"][aria-expanded="false"] [class*="st-key-sb-new"] button,
  [data-testid="stSidebar"][aria-expanded="false"] .st-key-nav button {{ width:44px !important; min-height:44px !important; height:44px;
    padding:0 !important; justify-content:center !important; box-shadow:none !important; }}
  [data-testid="stSidebar"][aria-expanded="false"] .st-key-nav button[kind="segmented_controlActive"],
  [data-testid="stSidebar"][aria-expanded="false"] .st-key-nav button[aria-checked="true"] {{ box-shadow:none !important; }}
  [data-testid="stSidebar"][aria-expanded="false"] [class*="st-key-sb-new"] button [data-testid="stMarkdownContainer"],
  [data-testid="stSidebar"][aria-expanded="false"] .st-key-nav button [data-testid="stMarkdownContainer"] {{
    position:absolute; width:1px; height:1px; overflow:hidden; clip:rect(0 0 0 0); white-space:nowrap; }}
  [data-testid="stSidebar"][aria-expanded="false"] [class*="st-key-sb-new"] button [data-testid="stIconMaterial"],
  [data-testid="stSidebar"][aria-expanded="false"] .st-key-nav button [data-testid="stIconMaterial"] {{ margin:0 !important; font-size:20px !important; }}
  [data-testid="stSidebar"][aria-expanded="false"] [class*="st-key-sb-new"] {{ margin:0 0 12px; }}
  /* 펼치기 버튼: 레일 맨 위(새 대화 위)에, 레일 버튼과 같은 모양 */
  .stApp:has([data-testid="stSidebar"][aria-expanded="false"]) [data-testid="stSidebarCollapsedControl"] {{
    top:20px !important; left:8px !important; z-index:1000002 !important; margin:0 !important; }}   /* 안쪽 2px 보정 → 버튼 열 x10 */
  [data-testid="stSidebarCollapsedControl"] button {{ width:44px !important; height:44px !important; background:transparent !important;
    border:none !important; box-shadow:none !important; }}
  [data-testid="stSidebarCollapsedControl"] button:hover {{ background:rgba(255,255,255,.85) !important; }}
  /* 레일이 펼치기 버튼을 맡으므로 브레드크럼은 들여쓰지 않는다 */
  .stApp:has([data-testid="stSidebar"][aria-expanded="false"]) .jj-workspace-header {{ padding-left:0 !important; }}
}}

/* ---- 사이드바 ↔ 작업 카드 여백 균형 ----
   버튼 → 카드 사이가 사이드바 안쪽 22 + 회색 틈 20 = 42px로, 왼쪽(22px)보다 두 배 가까이 넓어 보였다.
   사이드바 오른쪽 안쪽 16 + 틈 8 = 24px로 맞추고, 카드 바깥 여백은 위·오른쪽·아래 12px로 통일 */
@media (min-width:761px) {{
  .block-container {{ margin:12px 12px 12px 8px !important; width:calc(100% - 20px) !important; min-height:calc(100dvh - 24px) !important; }}
  /* 좌우 같게: 선택 박스가 사이드바 가운데(양쪽 18px)에 놓이도록. 오른쪽만 줄이면 박스가 오른쪽으로 쏠려 보인다 */
  [data-testid="stSidebar"][aria-expanded="true"] [data-testid="stSidebarUserContent"] {{ padding:16px 8px !important; }}
  [data-testid="stSidebar"][aria-expanded="true"] [data-testid="stSidebarHeader"] {{ right:16px !important; }}   /* 접기 버튼 = 버튼 열 오른쪽 끝 */
}}

/* 예시 질문 카드: 한 장만 두 줄이어도 같은 줄 카드 높이를 맞춘다 */
.st-key-home-examples [data-testid="stHorizontalBlock"] {{ align-items:stretch; }}
.st-key-home-examples [data-testid="stColumn"] [data-testid="stVerticalBlockBorderWrapper"],
.st-key-home-examples [data-testid="stColumn"] [data-testid="stVerticalBlock"] {{ height:100%; }}
[class*="st-key-suggestion-card-"] {{ height:100%; box-sizing:border-box; }}

/* ---- 답변 화면 세로 리듬(ChatGPT·Claude 방식: 문단 간격 일정, 덩어리 앞뒤만 더 띄움) ----
   측정 전: 10·20·16·26·0·20·12·24·7·34·4·28px → 덩어리 안 8~16 / 덩어리 사이 24 / 답변 ↔ 이어서 묻기 32 */
.jj-chips {{ margin-top:8px; }}                       /* 질문 말풍선 → 해석 칩 16 */
.jj-answer-summary {{ margin-top:4px; }}              /* 해석 칩 → 결론 한 줄 16 */
.jj-ct {{ margin-top:12px; }}                          /* 숫자 카드 → 차트 제목 24 */
.jj-ai {{ margin:12px 0 12px; max-width:none; }}       /* 숫자 카드 → 쉬운 설명 → 차트 제목 모두 24. 폭은 숫자 카드 줄·알아 두세요와 같게(72ch로 묶여 오른쪽이 비고 줄바꿈이 잦았다) */
.jj-know {{ margin-top:8px; }}                         /* 차트 → 알아 두세요 24 */
.jj-actbar-line {{ margin-top:0; }}                    /* 근거 보기 → 동작 줄 16 */
.jj-follow-h {{ margin-bottom:8px; }}                  /* 이어서 물어보기 제목 → 버튼 8 */
.jj-jump {{ margin-top:4px; }}                         /* 이어서 묻기 → 바로가기 20 */
/* 답 아래 동작 줄: 칸 3등분 대신 왼쪽부터 같은 간격으로(ChatGPT·Claude) */
[class*="st-key-answer-actions-"] {{ max-width:none; }}
[class*="st-key-answer-actions-"] [data-testid="stHorizontalBlock"] {{ justify-content:flex-start; gap:4px !important; flex-wrap:wrap; flex-direction:row !important; align-items:center !important; }}  /* 좁은 화면에서도 한 줄(넘치면 줄바꿈): 예전 세로 쌓기 규칙이 남아 휴대폰에서 버튼이 한 줄씩 들쭉날쭉 쌓였다 */
[class*="st-key-answer-actions-"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {{ width:auto !important; flex:0 0 auto !important; min-width:0; }}
[class*="st-key-answer-actions-"] [data-testid="stButton"] button, [class*="st-key-answer-actions-"] [data-testid="stDownloadButton"] button {{
  padding:8px 10px !important; border-radius:var(--r-sm) !important; }}
[class*="st-key-answer-actions-"] [data-testid="stButton"] button:hover, [class*="st-key-answer-actions-"] [data-testid="stDownloadButton"] button:hover {{
  background:var(--hover) !important; color:var(--basalt) !important; }}
/* AI 고지 문구: 대화 끝 가운데 대신 아래 고정 입력창 바로 밑(ChatGPT·Claude·Gemini 위치) */
.stMain:has(.st-key-conversation) .jj-disclaimer {{ display:none; }}
[data-testid="stBottomBlockContainer"]::after {{ content:"AI 설명은 틀릴 수 있어요. 숫자는 답 아래 ‘근거와 처리 과정 보기’에서 확인하세요";
  display:block; max-width:var(--workspace-answer); margin:8px auto 0; text-align:center; font-size:.75rem; color:var(--stone); text-wrap:balance; word-break:keep-all; }}

/* 쉬운 설명: 점 · (가능성 꼬리표) · 문장을 칸으로 나눠, 여러 줄이어도 문장 시작선이 흔들리지 않게 */
.jj-ai li {{ display:flex; align-items:baseline; gap:8px; }}
.jj-ai li .maybe {{ flex:none; margin:0; position:relative; top:-1px; }}
.jj-ai li .tx {{ flex:1; min-width:0; text-wrap:pretty; }}
.jj-ai li {{ font-size:1rem; }}                          /* 넓어진 폭에 맞춰 본문 크기를 다른 상자(알아 두세요)와 한 단계로 */

/* ---- 대화·데이터 지우기 확인 창: 질문형 제목 · 지워지는 것 · 남는 것 · 경고 · 빨간 버튼 ---- */
.jj-clear-h {{ font-size:1rem; font-weight:600; color:var(--basalt); }}
.jj-clear ul {{ list-style:none; margin:12px 0 0; padding:0; display:flex; flex-direction:column; gap:6px; }}
.jj-clear li {{ display:flex; align-items:center; gap:8px; margin:0; font-size:.875rem; color:var(--basalt); }}
.jj-clear li .jj-icon {{ font-size:16px; color:var(--camellia); }}
.jj-clear li b {{ margin-left:auto; font-weight:600; font-variant-numeric:tabular-nums; }}
.jj-clear .keep {{ margin-top:12px; padding:10px 12px; border-radius:var(--r-sm); background:var(--sand); font-size:.8125rem;
  color:var(--stone); display:flex; gap:8px; align-items:center; }}
.jj-clear .keep .jj-icon {{ font-size:16px; color:var(--sea-700); }}
.jj-clear .warn {{ margin-top:10px; padding-bottom:16px; font-size:.75rem; color:var(--camellia-900); }}
[data-testid="stPopoverBody"]:has(.jj-clear) {{ padding:20px !important; min-width:300px; max-width:320px; }}
[class*="st-key-sb-clear-confirm"] button {{ width:100%; background:var(--camellia) !important; border-color:var(--camellia) !important;
  color:var(--white) !important; min-height:40px !important; justify-content:center !important; padding:8px 14px !important;
  font-size:.875rem !important; font-weight:600 !important; }}
[class*="st-key-sb-clear-confirm"] button:hover {{ background:var(--camellia-900) !important; border-color:var(--camellia-900) !important; }}
[class*="st-key-sb-clear-confirm"] {{ margin-top:0; }}
@media (min-width:761px) {{
  [data-testid="stSidebar"][aria-expanded="true"] [data-testid="stSidebarHeader"] {{ right:6px !important; }}  /* 접기 버튼 오른쪽 끝 = 버튼 열 끝 */
}}

/* 같은 줄 카드(데이터 안내·브리핑 상세)는 높이를 맞춰 아래 끝을 가지런히 */
[data-testid="stHorizontalBlock"]:has([class*="st-key-dcard-"]),[data-testid="stHorizontalBlock"]:has([class*="st-key-bq-"]) {{ align-items:stretch; }}
[data-testid="stHorizontalBlock"]:has([class*="st-key-dcard-"]) > [data-testid="stColumn"] > div,[data-testid="stHorizontalBlock"]:has([class*="st-key-bq-"]) > [data-testid="stColumn"] > div {{ height:100%; }}
[data-testid="stVerticalBlockBorderWrapper"]:is(:has(>div>[class*="st-key-dcard-"]),:has(>[class*="st-key-dcard-"])) {{ height:100%; }}
/* 칸 안의 중간 상자들도 늘려야 카드 테두리가 옆 카드와 같은 높이가 된다(예시 질문 수가 다르면 38px 차이 났음) */
[data-testid="stHorizontalBlock"]:has([class*="st-key-dcard-"]) > [data-testid="stColumn"] :is([data-testid="stVerticalBlockBorderWrapper"],[data-testid="stVerticalBlock"]):has([class*="st-key-dcard-"]),[class*="st-key-dcard-"] {{ height:100%; box-sizing:border-box; }}

/* 답을 만드는 동안 첫 화면(예시 카드 등) 잔상이 흐릿하게 남아 섞여 보이던 것: 대화 영역이 생기면 바로 숨긴다 */
.stMain:has(.st-key-conversation) .st-key-home-workspace {{ display:none !important; }}

/* ---- 상단 팝오버(이용 안내·데이터 N종): 나열식 문단 → 제목·단계·목록이 있는 패널 ---- */
/* 팝오버는 .stApp 바깥(별도 층)에 그려지므로 서체·아이콘 글꼴·줄바꿈 규칙을 따로 건다 */
[data-testid="stPopoverBody"],[data-testid="stPopoverBody"] *:not(.jj-icon):not([data-testid="stIconMaterial"]) {{ font-family:{FONT}; }}
[data-testid="stPopoverBody"] {{ word-break:keep-all; }}
[data-testid="stPopoverBody"] .jj-icon {{ font-family:"Material Symbols Rounded" !important; font-weight:400; font-style:normal; line-height:1; letter-spacing:normal; display:inline-block; white-space:nowrap; font-feature-settings:"liga"; }}
[data-testid="stPopoverBody"]:has(.jj-pop) {{ min-width:340px; max-width:380px; }}
.jj-pop-h {{ font-size:1rem; font-weight:600; color:var(--basalt); }}
.jj-pop-sub {{ font-size:.8125rem; color:var(--stone); font-variant-numeric:tabular-nums; }}
.jj-pop-steps {{ list-style:none; margin:12px 0 0; padding:0; display:flex; flex-direction:column; }}
.jj-pop-steps li {{ display:grid; grid-template-columns:24px minmax(0,1fr); gap:10px; align-items:start; margin:0; padding:0; }}
.jj-pop-steps .n {{ width:22px; height:22px; border-radius:50%; background:var(--sea-50); color:var(--sea-700); font-size:.75rem; font-weight:600; display:flex; align-items:center; justify-content:center; margin-top:1px; }}
.jj-pop-steps b {{ display:flex; align-items:center; gap:6px; font-size:.875rem; font-weight:600; color:var(--basalt); line-height:1.5; }}
.jj-pop-steps b .jj-icon {{ font-size:16px; color:var(--sea-700); }}
.jj-pop-steps span:not(.n):not(.jj-icon) {{ display:block; font-size:.8125rem; color:var(--stone); line-height:1.55; margin-top:2px; }}
.jj-pop-ex {{ padding:10px 12px; border-radius:var(--r-sm); background:var(--sand); display:flex; gap:8px; align-items:baseline; font-size:.8125rem; }}
.jj-pop-ex span {{ color:var(--stone); font-weight:600; flex:none; }}
.jj-pop-ex em {{ font-style:normal; color:var(--basalt); }}
.jj-pop-ft {{ border-top:1px solid var(--line); font-size:.75rem; color:var(--stone); line-height:1.6; }}
/* 팝오버 여백 체계(4px 단위): 바깥 20 · 덩어리 사이 16 · 덩어리 안 4~8.
   마크다운의 아래 -16px이 안쪽 여백을 깎아 마지막 줄이 아래 끝에 1px로 붙던 것을 padding-bottom으로 되돌린다. */
[data-testid="stPopoverBody"]:has(.jj-pop) {{ padding:20px !important; }}
.jj-pop {{ padding-bottom:16px; }}
.jj-pop-sub {{ margin:4px 0 16px; }}
.jj-pop-steps {{ margin-top:16px; gap:16px; }}
.jj-pop-ex {{ margin-top:16px; }}
.jj-pop-ft {{ margin-top:16px; padding-top:12px; }}
.jj-pop .jj-side-list {{ gap:8px; }}
.jj-pop .jj-side-item {{ background:var(--sand); padding:12px 14px; align-items:center; gap:12px; border:none; }}
.jj-pop .jj-side-item .t {{ font-size:.875rem; line-height:1.45; }}
.jj-pop .jj-side-item .p {{ font-size:.8125rem; margin-top:4px; }}

/* ---- 내 데이터 분석: 진행 표시 한 줄 · 안심 포인트 한 줄 · 단계마다 같은 상자 ---- */
.jj-stepper {{ list-style:none; display:flex; align-items:center; flex-wrap:wrap; gap:8px 0; margin:20px 0 12px; padding:0; counter-reset:none; }}
.jj-stepper li {{ display:flex; align-items:center; gap:8px; margin:0; padding:0; font-size:.875rem; font-weight:500; color:var(--basalt); }}
.jj-stepper li:not(:last-child)::after {{ content:""; width:40px; height:1px; background:var(--line-2); margin:0 12px; }}
.jj-stepper .n {{ width:24px; height:24px; border-radius:50%; background:var(--sea-50); color:var(--sea-700); font-size:.75rem;
  font-weight:600; display:flex; align-items:center; justify-content:center; font-variant-numeric:tabular-nums; }}
.jj-trust {{ gap:6px 20px; margin:0 0 20px; }}
.jj-trust > span {{ border:none !important; background:none !important; padding:0 !important; font-size:.8125rem; color:var(--stone); }}
.jj-trust .jj-icon {{ font-size:15px !important; color:var(--sea-700) !important; }}
/* 단계 상자 사이 간격과 안쪽 여백을 같게, 안내 문구는 읽기 좋은 길이로 */
[data-testid="stVerticalBlockBorderWrapper"]:is(:has(>div>[class*="st-key-ustep-"]), :has(>[class*="st-key-ustep-"])) {{
  padding:20px 24px !important; }}
[class*="st-key-ustep-"] [data-testid="stCaptionContainer"] {{ max-width:72ch; }}
[class*="st-key-ustep-"] .jj-shead {{ margin-bottom:10px; }}
@media (max-width:760px) {{ .jj-stepper li:not(:last-child)::after {{ width:16px; margin:0 8px; }} }}
/* 2단계 할 일 목록: 아이콘 칸 + 본문 글자, 줄 사이 8px. 아래 16px은 마크다운 -16px 상쇄(상자 아래 끝에 붙지 않게) */
.jj-todo {{ list-style:none; margin:4px 0 0; padding:0 0 16px; display:flex; flex-direction:column; gap:8px; }}
/* Streamlit이 모든 제목 옆에 붙이는 '제목 바로가기 링크' 버튼: 메뉴로 이동하는 앱에선 쓸 일이 없고 복사 버튼으로 오해받아 숨긴다 */
[data-testid="stHeaderActionElements"] {{ display:none !important; }}
.jj-todo li {{ display:grid; grid-template-columns:28px minmax(0,1fr); gap:10px; align-items:center; margin:0; padding:0;
  font-size:.9375rem; color:var(--basalt); line-height:1.5; }}
.jj-todo .jj-icon {{ width:28px; height:28px; border-radius:var(--r-sm); background:var(--sand); color:var(--sea-700);
  font-size:16px; display:flex; align-items:center; justify-content:center; }}
/* 진행 표시 ↔ 안심 포인트 간격을 덩어리 안(8px)으로, 안심 포인트 ↔ 첫 상자는 덩어리 사이(24px)로 */
.jj-stepper {{ margin:24px 0 10px; }}
.jj-trust {{ margin:0 0 24px; }}

/* ---- 운영자용 상태 목록 ---- */
.jj-sys-h {{ font-size:.75rem; font-weight:600; color:var(--stone-2); margin:14px 0 4px; }}
.jj-sys {{ list-style:none; margin:0; padding:0; border-top:1px solid var(--line); }}
.jj-sys li {{ display:grid; grid-template-columns:8px minmax(0,1fr); gap:10px; align-items:start; margin:0; padding:7px 0;
  border-bottom:1px solid var(--line); }}
.jj-sys li i {{ width:6px; height:6px; border-radius:50%; background:var(--ok-text); margin-top:7px; }}
.jj-sys li.bad i {{ background:var(--tangerine); }}
.jj-sys b {{ display:block; font-size:.8125rem; font-weight:500; color:var(--basalt); line-height:1.45; }}
.jj-sys span {{ display:block; font-size:.75rem; color:var(--stone); line-height:1.45; font-variant-numeric:tabular-nums; }}
.jj-sys li.bad span {{ color:var(--tangerine-900); }}
.jj-sys {{ margin-top:12px; }}
.jj-sys-ft {{ font-size:.6875rem; color:var(--stone); margin-top:8px; font-variant-numeric:tabular-nums; }}
.jj-sys .sr {{ position:absolute; width:1px; height:1px; overflow:hidden; clip:rect(0 0 0 0); white-space:nowrap; }}
/* 예시 질문 카드: 한 열로 쌓이면 빈 아래 공간(최소 높이)을 없앤다 */
@container jj-home (max-width:540px) {{
  .st-key-home-examples [data-testid="stButton"] button {{ min-height:0 !important; padding-top:22px !important; }}
  [class*="st-key-suggestion-card-"] {{ padding:14px 16px 12px; }}
}}
/* 좁은 화면 머리말: 펼치기 버튼은 위쪽 여백(44px) 줄에 따로 있으므로 들여쓰지 않고,
   브레드크럼과 도구 버튼의 왼쪽 시작선을 맞춘다 */
@media (max-width:760px) {{
  .stApp:has([data-testid="stSidebar"][aria-expanded="false"]) .jj-workspace-header {{ padding-left:0; }}
}}

/* ---- 검토 보정(2026-11-15) ---- */
.jj-foot span {{ display:block; text-wrap:balance; word-break:keep-all; }}   /* 좁은 화면에서 '공개 데이터'만 둘째 줄에 남던 것 */
/* 버튼 도움말(help=): 앱 바깥 층에 그려져 Streamlit 기본 글꼴(Source Sans Pro)·옅은 상자로 나왔다
   → ChatGPT·Claude처럼 어두운 작은 말풍선(13px, 모서리 6px). 옅은 상자는 바로 아래 버튼과 경계가 흐렸다 */
[data-baseweb="tooltip"] {{ border-radius:8px !important; box-shadow:0 6px 16px rgba(35,41,43,.20), 0 1px 3px rgba(35,41,43,.12) !important; }}
[data-baseweb="tooltip"] > div {{ background:var(--basalt) !important; border-radius:8px !important; }}
[data-testid="stTooltipContent"] {{ padding:7px 11px !important; max-width:280px; letter-spacing:-.005em; }}
/* 차트 툴팁(Plotly SVG): 흰 상자에 부드러운 그림자, 묶음 툴팁은 둥근 모서리(상용 대시보드의 떠 있는 카드형) */
.js-plotly-plot .hoverlayer .hovertext path,.js-plotly-plot .hoverlayer .legend rect.bg {{ filter:drop-shadow(0 6px 14px rgba(35,41,43,.14)) drop-shadow(0 1px 2px rgba(35,41,43,.08)); }}
.js-plotly-plot .hoverlayer .legend rect.bg {{ rx:8px; ry:8px; }}
[data-testid="stTooltipContent"],[data-testid="stTooltipContent"] * {{ font-family:{FONT}; color:#FFFFFF !important; font-size:.8125rem !important; line-height:1.45; font-weight:500; word-break:keep-all; }}
[data-testid="stTooltipContent"] p,[data-testid="stTooltipContent"] > div {{ margin:0 !important; }}   /* 글 상자의 아래 −16px 여백이 말풍선 높이를 15px로 눌렀다 */
/* 예시 질문 알약(데이터 안내·가져온 데이터): 좁은 카드에서 두 줄이 되면 높이 36px에 갇혀 글자가 틀 위아래로 삐져나오던 것
   → 줄 수만큼 늘어나고, 두 줄일 때는 왼쪽 정렬로 읽기 쉽게 */
[class*="st-key-dx-"] button,[class*="st-key-ux-"] button {{ height:auto !important; min-height:36px !important; white-space:normal; border-radius:999px !important; padding:6px 14px !important; }}
[class*="st-key-dx-"] button p,[class*="st-key-ux-"] button p {{ text-align:left; line-height:1.45; }}
[class*="st-key-ux-"] label p {{ font-size:.8125rem !important; font-weight:600 !important; color:var(--stone) !important; }}
/* 답 머리: 아바타(32px)보다 해석 칩 줄(31px)이 8px 아래에서 시작해 어긋나 보이던 것 → 칩의 위 여백을 메시지 위 여백으로 옮겨
   아바타와 칩의 위 끝을 맞추고, 질문 말풍선 → 칩 16px은 그대로 둔다(말풍선 아래 2 + 메시지 위 14) */
[data-testid="stChatMessage"] {{ padding-top:14px; }}
.jj-chips {{ margin-top:0; }}
/* 이어서 물어보기: 한 버튼만 두 줄이면 옆 버튼이 낮아 들쭉날쭉하던 것 → 같은 줄 버튼은 같은 높이 */
.st-key-conversation [data-testid="stHorizontalBlock"]:has([class*="st-key-fu-"]) {{ align-items:stretch; }}
.st-key-conversation [data-testid="stHorizontalBlock"]:has([class*="st-key-fu-"]) > [data-testid="stColumn"] > div,
.st-key-conversation [data-testid="stHorizontalBlock"]:has([class*="st-key-fu-"]) > [data-testid="stColumn"] [data-testid="stVerticalBlock"],
[class*="st-key-fu-"],[class*="st-key-fu-"] [data-testid="stButton"],[class*="st-key-fu-"] button {{ height:100%; }}
</style>
"""


def _tossface_css() -> str:
    """static/fonts/tossface의 공식 CSS(1.6.1)를 읽어 woff2 경로만 app/static/ 아래로 바꾼다.
    토스페이스 라이선스: 원본 그대로 재배포·번들 가능(라이선스 동봉), 서체 자체 판매·수정 금지."""
    path = Path(__file__).resolve().parents[2] / "static" / "fonts" / "tossface" / "tossface-official.css"
    try:
        css = path.read_text(encoding="utf-8")
    except OSError:
        return ""
    return re.sub(r'src:\s*url\("\./(TossFaceFontMac-\d+)\.woff2"\)[^;]*;',
                  r'src: url("./app/static/fonts/tossface/\1.woff2") format("woff2");', css)


CSS = CSS.replace("<style>", "<style>\n" + _tossface_css(), 1)


# 숫자와 단위·연월은 한 덩어리로 읽히므로 그 사이 공백을 줄바꿈 없는 공백(NBSP)으로 바꾼다.
# 예: '20.7만 명', '2,323억 원', '2025년 9월'이 줄 끝에서 '20.7만 / 명'처럼 갈라지지 않게.
_GLUE = re.compile(r"\d{4}년 \d{1,2}월|\d[\d,]*(?:\.\d+)?(?:만|억|천)? (?:명|원|건|개|곳|배|회)")


def glue(s: str) -> str:
    return _GLUE.sub(lambda m: m.group(0).replace(" ", " "), s)


def esc(s) -> str:
    return glue(html.escape(str(s)))


def material_icon(name: str) -> str:
    """Streamlit에 동봉된 Material Symbols와 같은 아이콘 서체를 쓴다."""
    return f"<span class='jj-icon' aria-hidden='true'>{esc(name)}</span>"


def workspace_header(page: str) -> str:
    return (f"<div class='jj-workspace-header'><span class='home'>{material_icon('space_dashboard')}</span>"
            "<span class='path'>제주 데이터 AI</span><span class='slash' aria-hidden='true'>/</span>"
            f"<span class='current'>{esc(page)}</span></div>")


def connection_badge(label: str) -> str:
    return f"<span class='jj-connection'><i aria-hidden='true'></i>{esc(label)}</span>"


def suggestion_heading(group: str, icon: str) -> str:
    # 분류는 토스페이스(브리핑·데이터 화면의 같은 분류와 같은 그림). icon 인자는 호환을 위해 남겨 둔다.
    key = {"관광·소비": "card", "방문": "wifi", "교통": "bus", "외식": "menu"}.get(group)
    return f"<div class='jj-suggestion-h'>{tile(key, theme=GROUP_THEME.get(group)) if key else material_icon(icon)}<span>{esc(group)}</span></div>"


def stat_tiles(items: list[tuple[str, str, str]]) -> str:
    """요약 타일 한 줄: [(아이콘, 이름, 값)]"""
    return "<div class='jj-tiles'>" + "".join(
        f"<div class='jj-tile'><span class='ic'>{material_icon(ic)}</span><div><div class='k'>{esc(k)}</div><div class='v'>{esc(v)}</div></div></div>"
        for ic, k, v in items) + "</div>"


def brief_card(icon: str, topic: str, who: str, change: float, period: str, measure: str, key: str = "") -> str:
    """브리핑 요약 카드: 주제(제주색 아이콘 칸) → 가장 크게 달라진 대상 → 증감률(크게) → 기간."""
    up = change > 0
    arrow, cls, word = ("▲", "up", "늘었어요") if up else ("▼", "down", "줄었어요")
    th = THEME_OF.get(key, "basalt")
    return (f"<div class='jj-bcard t-{th}'><div class='top'>{tile(key, icon)}{esc(topic)}</div>"
            f"<div class='who'>{esc(who)} · {esc(measure)}</div>"
            f"<div class='chg {cls}'>{arrow} {abs(change):.1f}% <span>{word}</span></div>"
            f"<div class='per'>{esc(period)}, 작년 같은 기간 대비</div></div>")


# 아래 단계 상자의 제목과 같은 낱말을 써서, 위 진행 표시와 아래 상자가 한눈에 이어지게 한다.
IMPORT_STEPS = [("받을 데이터 찾기", "궁금한 것을 적으면 명세서에서 찾아 줘요"),
                ("센터에서 내려받기", "센터 메뉴에서 1개월 단위로 받아요"),
                ("파일 올리기", "월별 파일 여러 개를 함께 올려요"),
                ("질문하기", "자동으로 한글화하고 첫 분석을 띄워요")]


def import_steps() -> str:
    """'내 데이터 분석' 진행 표시 한 줄(①—②—③—④). 아래 단계 상자와 내용이 겹치므로 큰 카드 대신 짧게."""
    cells = "".join(f"<li title='{esc(d)}'><span class='n'>{i}</span>{esc(t)}</li>" for i, (t, d) in enumerate(IMPORT_STEPS, 1))
    return f"<ol class='jj-stepper' aria-label='진행 순서'>{cells}</ol>"


def todo_list(items: list[tuple[str, str]]) -> str:
    """해야 할 일 목록: [(아이콘, 문구)]. 한 문장에 뭉친 안내를 할 일 단위로 나눠 보여 준다."""
    return "<ul class='jj-todo'>" + "".join(f"<li>{material_icon(ic)}<span>{esc(t)}</span></li>" for ic, t in items) + "</ul>"


def clear_panel(chats: int, imports: int, csv_selected: bool) -> str:
    """'대화·데이터 지우기' 확인 창 본문: 지워지는 것(개수) · 남는 것 · 되돌릴 수 없음."""
    items = [("chat_bubble", "대화", f"{chats}개"), ("table_view", "가져온 데이터", f"{imports}종")]
    if csv_selected:
        items.append(("description", "선택 중인 CSV", "1건"))
    lis = "".join(f"<li>{material_icon(ic)}<span>{esc(t)}</span><b>{esc(n)}</b></li>" for ic, t, n in items)
    return (f"<div class='jj-clear'><div class='jj-clear-h'>대화와 데이터를 지울까요?</div><ul>{lis}</ul>"
            f"<div class='keep'>{material_icon('folder')}PC에 있는 원본 CSV 파일은 그대로 남아요</div>"
            "<div class='warn'>지우면 이 화면에서 되돌릴 수 없어요</div></div>")


def trust_chips(items: list[tuple[str, str]]) -> str:
    """안심 포인트 한 줄: [(아이콘, 짧은 문구)]."""
    return "<div class='jj-trust'>" + "".join(f"<span>{material_icon(ic)}{esc(t)}</span>" for ic, t in items) + "</div>"


def step_head(n: int, title: str, sub: str = "") -> str:
    """단계 칸의 머리: 번호 동그라미 + 제목 + (작은 설명)."""
    return (f"<div class='jj-shead s{n}'><span class='n'>{n}</span><b>{esc(title)}</b>"
            + (f"<span class='s'>{esc(sub)}</span>" if sub else "") + "</div>")


def rec_card(r: dict) -> str:
    """받을 데이터 추천 카드: 번호·이름 → 제공처 → 반출 여부 배지 → 들어 있는 항목 태그."""
    ok = r.get("export") == "가능"
    badge = ("<span class='ex ok'>반출 가능 · 신청 필요</span>" if ok
             else "<span class='ex no'>반출 불가 · 가공 결과만 신청</span>")
    cols = r.get("columns", [])
    tags = "".join(f"<span class='jj-tag'>{esc(c)}</span>" for c in cols[:8])
    more = f"<span class='more'>외 {len(cols) - 8}개</span>" if len(cols) > 8 else ""
    return (f"<div class='jj-rec'><div class='hd'><span class='id'>{esc(r['id'])}</span><b>{esc(r['title'])}</b>{badge}</div>"
            f"<div class='pv'>{esc(r.get('provider', ''))}</div><div class='tags'>{tags}{more}</div></div>")


def glance(lines: list[str]) -> str:
    """'한눈에 보기' 요약 상자."""
    return ("<div class='jj-glance'><div class='h'>한눈에 보기</div><ul>" +
            "".join(f"<li>{esc(t)}</li>" for t in lines) + "</ul></div>")


def chips(res: QueryResult, plan_source: str) -> str:
    sp, ds = res.spec, res.dataset
    def chip(k: str, v: str) -> str:
        return f"<span class='jj-chip'><b>{esc(k)}</b>{esc(v)}</span>"
    items = [chip("데이터", ds.title), chip("기간", period_ko(sp.start, sp.end)),
             chip("분석", ANALYSIS_LABEL.get(sp.analysis, sp.analysis))]
    for k, v in sp.filters.items():
        lab = ds.dimensions[k].label if k in ds.dimensions else k
        from .facts import filter_values_text
        items.append(chip(lab, filter_values_text(ds, k, v, sep=", ")))
    if sp.segments:
        items.append(chip("비교 대상", " · ".join(sp.segments)))
    groups = [ds.dimensions[g].label for g in sp.group_by if g in ds.dimensions]
    if groups:
        items.append(chip("나눠 보기", " × ".join(groups) + "별"))
    # 해석 방식(AI/규칙)은 도민에게 의미가 적어 '근거와 처리 과정'에만 둔다
    return "<div class='jj-chips'><span class='lead'>이렇게 이해했어요</span>" + "".join(items) + "</div>"


def _delta(p: float | None) -> str:
    if p is None or pd.isna(p):
        return ""
    if p > 0.05:
        return f"<span class='delta up'>▲ {abs(p):.1f}% 증가</span>"
    if p < -0.05:
        return f"<span class='delta down'>▼ {abs(p):.1f}% 감소</span>"
    return "<span class='delta flat'>■ 거의 같음</span>"


def _mini(prev: float, cur: float, unit: str, change: float | None) -> str:
    """작년·올해 값을 같은 길이 축에 그린 작은 막대 두 줄."""
    m = max(abs(prev or 0), abs(cur or 0)) or 1
    cls = "up" if (change or 0) > 0.05 else "down" if (change or 0) < -0.05 else ""
    return ("<div class='jj-mini'>"
            f"<div class='r'><span>작년</span><span class='t'><i style='width:{abs(prev) / m * 100:.1f}%'></i></span>"
            f"<span class='v'>{esc(fmt(prev, unit))}</span></div>"
            f"<div class='r'><span>이번</span><span class='t'><i class='{cls}' style='width:{abs(cur) / m * 100:.1f}%'></i></span>"
            "<span class='v'></span></div></div>")


def _cmp_card(label: str, cur: float, prev: float, change: float | None, unit: str, total: bool = False) -> str:
    return (f"<div class='jj-kpi{' total' if total else ''}'><div class='head'><div class='lbl' title='{esc(label)}'>{esc(label)}</div>"
            f"{_delta(change)}</div><div class='val'>{esc(fmt(cur, unit))}</div>{_mini(prev, cur, unit, change)}</div>")


def _card(label: str, value: str, delta: str = "", sub: str = "") -> str:
    return (f"<div class='jj-kpi'><div class='lbl' title='{esc(label)}'>{esc(label)}</div><div class='val'>{esc(value)}</div>"
            f"{delta}{f'<div class=sub>{esc(sub)}</div>' if sub else ''}</div>")


def _label_col(df: pd.DataFrame) -> str | None:
    skip = {"period", "value", "cur", "prev", "diff", "change_pct", "share_pct"}
    cols = [c for c in df.columns if c not in skip]
    return cols[0] if cols else None


def _name(r, lab: str | None) -> str:
    if lab is None:
        return "전체"
    return dim_value(lab, r[lab])


def kpi_cards(res: QueryResult, limit: int = 4) -> str:
    """분석 유형에 맞춰 핵심 숫자 카드를 만든다. 모든 숫자는 결과표에서 그대로 가져온다."""
    df, unit, a = res.df, res.dataset.unit, res.spec.analysis
    if df.empty:
        return ""
    lab = _label_col(df)
    cards: list[str] = []
    if a == "compare_yoy":
        d = df.dropna(subset=["cur"]).copy()
        d = d.reindex(d["cur"].abs().sort_values(ascending=False).index)
        if lab is None:
            r = d.iloc[0]
            cards.append(_cmp_card("전체", r["cur"], r["prev"], r["change_pct"], unit, total=True))
        else:
            if len(d) > 1:
                cur, prev = d["cur"].sum(), d["prev"].sum()
                cards.append(_cmp_card("전체", cur, prev, (cur / prev - 1) * 100 if prev else None, unit, total=True))
            for _, r in d.head(limit - len(cards)).iterrows():
                cards.append(_cmp_card(_name(r, lab), r["cur"], r["prev"], r["change_pct"], unit))
    elif a == "trend":
        # 설명 문장(facts.extract)과 같은 기준: 일부 날짜만 든 달은 최고·최저·평균 계산에서 뺀다
        partial = res.partial_periods if res.spec.time_grain == "month" else set()
        full = df[~df["period"].isin(partial)] if partial else df
        if full.empty:
            full = df
        note_partial = (f"일부 날짜만 있는 {', '.join(ym_ko(x) for x in sorted(partial))}은 빼고 계산했어요"
                        if partial else "")
        if lab is None:
            s = full.sort_values("period").set_index("period")["value"]
            cards.append(_card(f"최근 · {ym_ko(s.index[-1])}", fmt(s.iloc[-1], unit), sub=note_partial))
            cards.append(_card(f"가장 많았던 때 · {ym_ko(s.idxmax())}", fmt(s.max(), unit)))
            cards.append(_card(f"가장 적었던 때 · {ym_ko(s.idxmin())}", fmt(s.min(), unit)))
            if len(s) > 1:
                cards.append(_card("월평균" if res.spec.time_grain == "month" else "평균", fmt(s.mean(), unit),
                                   sub=period_ko(s.index[0], s.index[-1])))
        else:
            last = full[full["period"] == full["period"].max()].sort_values("value", ascending=False)
            for _, r in last.head(limit).iterrows():
                cards.append(_card(f"{_name(r, lab)} · {ym_ko(r['period'])}", fmt(r["value"], unit)))
    else:  # breakdown, share
        asc = getattr(res.spec, "order", "desc") == "asc"
        d = df.sort_values("value", ascending=asc)
        if len(d) == 1:                         # 항목 하나: 순위·'전체의 100%' 없이 이름·기간과 값만
            r = d.iloc[0]
            cards.append(_card(f"{_name(r, lab) if lab else '전체'} · {period_ko(res.spec.start, res.spec.end)}",
                               fmt(r["value"], unit)))
            d = d.iloc[0:0]
        # 순위 번호는 결론 문장과 같은 기준: 미분류 값('기타'·'알수없음')은 크기순 자리에 두되 번호를 매기지 않는다
        # (예전엔 결론은 '1위는 구이류', 카드는 '1위 · 기타'로 서로 달랐다)
        i = 0
        for _, r in d.head(limit).iterrows():
            sub = f"전체의 {share_str(r['share_pct'])}" if "share_pct" in d.columns and pd.notna(r.get("share_pct")) else ""
            name = _name(r, lab) if lab else "전체"
            if name in UNINFORMATIVE:
                rank = "구분 안 된 값"
            else:
                i += 1
                rank = f"적은 순 {i}" if asc else f"{i}위"
            cards.append(_card(f"{rank} · {name}", fmt(r["value"], unit), sub=sub))
    return "<div class='jj-kpis'>" + "".join(cards) + "</div>"


def headline(res: QueryResult) -> tuple[str, float | None]:
    """브리핑 카드용 한 줄 신호: 변화 폭이 가장 큰 항목."""
    df = res.df.dropna(subset=["change_pct"]) if "change_pct" in res.df.columns else pd.DataFrame()
    if df.empty:
        return "", None
    lab = _label_col(df)
    r = df.loc[df["change_pct"].abs().idxmax()]
    return (str(r[lab]) if lab else "전체"), float(r["change_pct"])


def question(text: str) -> str:
    """사용자 질문: 오른쪽 정렬 말풍선(답은 왼쪽 전체 폭) — 채팅형 AI 도구의 공통 배치."""
    return f"<div class='jj-q-row'><div class='jj-q'>{esc(text)}</div></div>"


def greeting() -> str:
    return (f"<div class='jj-greet'><div class='jj-greet-mark'>{LOGO}</div><h1 class='jj-greet-h'>뭐가 궁금허우꽈?</h1>"
            # 제목(제주어)과 뜻이 겹치는 '무엇이 궁금하세요?'는 빼고, 하는 일만 한 줄로.
            "<div class='jj-greet-s'>소비·방문·교통·외식 데이터로 답하고, 어떤 데이터로 계산했는지 근거까지 보여 드려요</div></div>")


def disclaimer() -> str:
    return ("<div class='jj-disclaimer'>AI 설명은 틀릴 수 있어요. "
            "숫자는 답 아래 ‘근거와 처리 과정 보기’에서 확인하세요</div>")


STEPS = [("질문 해석", "어떤 데이터·기간·조건인지 이해합니다"), ("데이터 조회", "읽기 전용 SQL로 집계합니다"),
         ("수치 검증", "기간·빈 결과·근거 없는 숫자를 점검합니다"), ("답변·근거", "쉬운 설명과 근거를 함께 보여 줍니다")]


def steps() -> str:
    """빈 화면 아래쪽의 작은 처리 단계 안내."""
    return ("<div class='jj-flow'><span class='jj-flow-h'>이렇게 답해요</span>" + "<span class='arr'>→</span>".join(
        f"<span title='{esc(d)}'><b>{i}</b> {esc(t)}</span>" for i, (t, d) in enumerate(STEPS, 1)) + "</div>")


def side_datasets(rows, header: bool = True) -> str:
    """사이드바 데이터 목록. rows: [(데이터 키, 제목, 시작일, 종료일)]"""
    items = "".join(f"<div class='jj-side-item'>{tile(k)}"
                    f"<div><div class='t'>{esc(t)}</div><div class='p'>{lo:%Y.%m} – {hi:%Y.%m}</div></div></div>"
                    for k, t, lo, hi in rows)
    head = f"<div class='jj-side-h first'>탑재 데이터 · {len(rows)}종</div>" if header else ""
    return f"{head}<div class='jj-side-list'>{items}</div>"


HELP_STEPS = [
    ("edit_note", "기간·대상·궁금한 점을 함께 적어요", "예시처럼 언제, 누구의, 무엇을 알고 싶은지 한 문장으로"),
    ("insights", "결론 한 줄과 숫자 카드·차트로 답해요", "작년 같은 기간과 비교하거나 순위·흐름을 보여 드려요"),
    ("fact_check", "‘근거와 처리 과정 보기’에서 확인해요", "원본 데이터, 결과표, 실행한 SQL을 그대로 볼 수 있어요"),
]


def help_panel(example: str) -> str:
    """상단 '이용 안내' 팝오버: 번호 단계 3개 + 예시 질문 칩 + 메뉴 안내(문단 나열 대신)."""
    steps = "".join(f"<li><span class='n'>{i}</span><div><b>{material_icon(ic)}{esc(t)}</b><span>{esc(d)}</span></div></li>"
                    for i, (ic, t, d) in enumerate(HELP_STEPS, 1))
    return (f"<div class='jj-pop'><div class='jj-pop-h'>물어봅서 이렇게 써요</div><ol class='jj-pop-steps'>{steps}</ol>"
            f"<div class='jj-pop-ex'><span>예시</span><em>{esc(example)}</em></div>"
            "<div class='jj-pop-ft'>새 대화와 화면 전환은 왼쪽 메뉴에 있어요</div></div>")


def data_panel(summary: str, rows) -> str:
    """상단 '데이터 N종' 팝오버: 제목·기간 요약 → 데이터 목록 → 데이터 안내로 가는 안내."""
    return (f"<div class='jj-pop'><div class='jj-pop-h'>탑재된 데이터</div><div class='jj-pop-sub'>{esc(summary)}</div>"
            f"{side_datasets(rows, header=False)}"
            "<div class='jj-pop-ft'>측정값·주의점은 ‘데이터 안내’에서 확인하세요</div></div>")


def side_footer() -> str:
    # 좁은 사이드바(228px)에서 의미 단위로 끊기도록 줄을 나눈다.
    return "<div class='jj-side-foot'><p>출처: 제주데이터허브<br>(제주특별자치도 공개 데이터)</p></div>"


def footer() -> str:
    return ("<div class='jj-foot'><span>물어봅서(제주 데이터 AI). 데이터 출처: 제주데이터허브 공개 데이터</span>"
            "<span>수치는 원본 집계 그대로이며, 증감의 원인은 가능성으로만 안내합니다</span></div>")


def chart_title(t: tuple[str, str]) -> str:
    return f"<div class='jj-ct'><h3>{esc(t[0])}</h3><div>{esc(t[1])}</div></div>"


def answer_headline(text: str) -> str:
    return f"<div class='jj-answer-summary'><h2 class='jj-headline'>{esc(text)}</h2></div>" if text else ""


# 데이터별로 도민이 꼭 알아야 할 점(semantic.py의 해석 주의점을 쉬운 말로 옮김)
PLAIN_TIPS = {
    "card": ["일부 카드사의 결제만 모은 숫자라, 제주 전체 소비와는 다를 수 있어요.",
             "여기서 '내국인'은 제주도민이 아니라 다른 지역에서 온 국내 방문객(주로 관광객)이에요.",
             "외국인 금액에는 현금·해외 간편결제가 빠져 있어 실제보다 작게 나올 수 있어요."],
    "wifi": ["공공 와이파이에 접속한 사람 수라서 실제 방문객 수와는 달라요. 와이파이 기기가 늘면 숫자도 늘 수 있어요."],
    "menu": ["일부 가게(표본)의 매출이라 제주 전체 외식 매출과는 다를 수 있어요."],
    "bus": ["교통카드로 탄 사람만 센 숫자예요. 현금으로 탄 사람은 빠질 수 있어요."],
    "bus_route": ["노선이 개편되면 같은 번호라도 다니는 길이 달라졌을 수 있어요."],
}


def tips(res: QueryResult, limit: int = 2) -> list[str]:
    """이 결과를 읽을 때 꼭 알아야 할 점 1~2개."""
    t = PLAIN_TIPS.get(res.dataset.key, [])
    if not t:   # 가져온 데이터: 질문의 다른 측정값을 무시하고 고른 측정값으로 답한다는 안내만
        return [c for c in res.dataset.caveats if "으로 답합니다" in c][:1]
    text = " ".join(map(str, list(res.spec.segments) + [v for vs in res.spec.filters.values() for v in vs]))
    labels = " ".join(res.df.astype(str).values.ravel()[:200]) if not res.df.empty else ""
    picked = [t[0]]
    if res.dataset.key == "card":
        if "내국인" in text or "내국인" in labels:
            picked.append(t[1])
        elif any(k in text or k in labels for k in ("중국", "일본", "외국")):
            picked.append(t[2])
    return picked[:limit]


def know_box(items: list[str], breaks: list[str], in_events: list, later_events: list, period: str) -> str:
    """'알아 두세요' 상자: 흐름 변화 → 관련 사건 → 데이터 특성 순. 분석 기간 이후 소식은 원인이 아님을 밝힌다."""
    rows = []
    shown = breaks[:2]                       # 너무 길어지지 않게 2건까지, 나머지는 건수만
    for i, b in enumerate(shown):
        # 같은 꼬리 문장('정책이나 집계 방식이 바뀐 영향일 수 있어요')은 마지막 건에만 한 번 붙인다
        if i < len(shown) - 1 and b.endswith(BREAK_TAIL):
            b = b[:-len(BREAK_TAIL)]
        rows.append(f"<li><b>흐름이 갑자기 바뀐 때</b> {esc(b)}</li>")
    if len(breaks) > 2:
        rows.append(f"<li><b>흐름이 갑자기 바뀐 때</b> 외 {len(breaks) - 2}건은 ‘근거와 처리 과정 보기 → 해석 주의점’에 있어요.</li>")
    # 사건 이름이 괄호로 끝나는 경우('…인상 등)(2026년 5월부터)')가 있어 시점을 앞에 둔다
    for ev in in_events:
        rows.append(f"<li><b>같은 시기 있었던 일</b> {esc(ym_ko(ev.start))}부터 {esc(ev.title)} — {esc(ev.impact)}</li>")
    for t in items:
        rows.append(f"<li>{esc(t)}</li>")
    for ev in later_events:
        rows.append(f"<li class='later'><b>최근 소식</b> {esc(ym_ko(ev.start))}부터 {esc(ev.title)}. "
                    f"이번 분석 기간({esc(period)}) 이후의 일이라 이 결과의 원인으로 볼 수 없어요.</li>")
    if not rows:
        return ""
    return "<div class='jj-know'><div class='jj-know-h'>" + material_icon('info') + "알아 두세요</div><ul>" + "".join(rows) + "</ul></div>"


# ---------- 브리핑: 교차 검증 카드 ----------
def _pill(v: float) -> str:
    cls, arrow = ("up", "▲") if v > 0 else ("down", "▼")
    return f"<span class='jj-chg {cls}'>{arrow} {abs(v):.1f}%</span>"


def check_card(c: dict) -> str:
    """두 지표를 나란히 놓고(무엇이 엇갈리는지) → 한 줄 판단 → 확인할 점 목록."""
    def side(x):
        name, v, per = x
        return f"<div class='side'><div class='nm'>{esc(name)}</div>{_pill(v)}<div class='per'>{esc(per)}</div></div>"
    return ("<div class='jj-xcheck'>"
            f"<div class='h'>{esc(c['title'])}</div>"
            f"<div class='vs'>{side(c['a'])}<div class='mid'>vs</div>{side(c['b'])}</div>"
            f"<div class='verdict'>{esc(c['verdict'])}</div>"
            "<ul>" + "".join(f"<li>{esc(t)}</li>" for t in c["checks"]) + "</ul></div>")


# ---------- 브리핑: 주제별 상세 카드 머리글 ----------
def brief_detail_head(icon: str, title: str, meta: str, res: QueryResult) -> str:
    icon = tile(res.dataset.key, icon)
    """제목(1줄) · 출처·기간(1줄) · 핵심 숫자 3칸(전체/가장 늘어난/가장 줄어든). 카드끼리 높이가 맞도록 줄 수를 고정."""
    df = res.df.dropna(subset=["change_pct"]) if "change_pct" in res.df.columns else res.df.iloc[0:0]
    lab = _label_col(df)
    cells = []
    if not df.empty:
        if lab is not None and len(df) > 1 and not res.spec.top_n:
            cur, prev = df["cur"].sum(), df["prev"].sum()
            if prev:
                cells.append(("전체", "", (cur / prev - 1) * 100))
        if lab is not None:
            up = df.loc[df["change_pct"].idxmax()]
            dn = df.loc[df["change_pct"].idxmin()]
            if up["change_pct"] > 0:
                cells.append(("가장 많이 늘어난", _name(up, lab), up["change_pct"]))
            if dn["change_pct"] < 0:
                cells.append(("가장 많이 줄어든", _name(dn, lab), dn["change_pct"]))
            if up["change_pct"] <= 0 and dn["change_pct"] < 0 and len(df) > 1:
                cells.insert(-1, ("가장 적게 줄어든", _name(up, lab), up["change_pct"]))
    cells = cells[:3]
    stats = "".join(f"<div class='cell' title='{esc(k)}: {esc(n)} {v:+.1f}%'><div class='k'>{esc(k)}</div>"
                    f"<div class='v'>{esc(n) + ' ' if n else ''}{_pill(v)}</div></div>" for k, n, v in cells)
    return (f"<div class='jj-dh'><div class='t' title='{esc(title)}'>{icon}{esc(title)}</div>"
            f"<div class='m' title='{esc(meta)}'>{esc(meta)}</div><div class='jj-dstats'>{stats}</div></div>")


# ---------- 데이터 안내: 데이터 카드 ----------
UNIT_SHOWN = {"백만원": "억 원", "명": "명"}


def dataset_card(ds, lo, hi, left: float, width: float) -> str:
    """제목·원본 링크 → 한 줄 설명 → 기간·측정값 표 → 제공 기간 막대(시작·끝 연도만) → 나눠 볼 기준."""
    dims = "".join(f"<span class='jj-tag'>{esc(d.label)}</span>" for d in ds.dimensions.values())
    return (
        f"<div class='jj-dcard t-{THEME_OF.get(ds.key, 'basalt')}'>"
        f"<div class='hd'><span class='t'>{tile(ds.key)}{esc(ds.title)}</span>"
        f"<a href='{ds.source_url}' target='_blank' rel='noopener'>원본 ↗</a></div>"
        f"<div class='desc'>{esc(ds.description)}</div>"
        "<div class='meta'>"
        f"<div><span class='k'>제공 기간</span><span class='v'>{lo:%Y.%m} – {hi:%Y.%m}</span></div>"
        f"<div><span class='k'>측정값</span><span class='v'>{esc(ds.measure_label)}({esc(UNIT_SHOWN.get(ds.unit, ds.unit))})</span></div>"
        "</div>"
        f"<div class='jj-bar'><span style='left:{left:.1f}%;width:{width:.1f}%'></span></div>"
        "<div class='jj-axis'><span>2018</span><span>2025</span></div>"
        f"<div class='dims'><span class='k'>나눠 볼 수 있는 기준</span><div class='tags'>{dims}</div></div>"
        "</div>")


# ---------- 운영자용 시스템 점검 ----------
def system_check(engine, agent, db_path, root) -> str:
    """운영자용 상태 목록: 연결 / 데이터 / 환경 세 묶음, 각 줄은 상태 점 + 이름(1줄) + 값(흐린 2줄).
    좁은 사이드바에서도 이름을 자르지 않고, 문제가 있는 줄만 주황 점으로 눈에 띄게 한다."""
    import importlib.metadata as md
    from . import policy
    from .semantic import DATASETS as _DS

    def row(ok: bool, name: str, detail: str) -> str:
        return (f"<li class='{'' if ok else 'bad'}'><i aria-hidden='true'></i><div><b>{esc(name)}</b>"
                f"<span>{esc(detail)}</span></div>{'' if ok else '<em class=sr>확인 필요</em>'}</li>")

    # 핵심만: AI 연결 · 분석 DB · 데이터(정상이면 한 줄로 묶음). 서체·버전은 문제가 있을 때만 보인다.
    ext = policy.is_external(agent.llm.cfg)
    rows = [row(agent.llm_ok, "외부 AI API" if ext else "로컬 AI",
                agent.llm.cfg.model if agent.llm_ok else "미연결 · 규칙 기반으로 동작")]
    if ext:
        lim = agent.llm.cfg.daily_limit
        rows.append(row(True, "AI 사용량", f"오늘 {agent.llm.calls_today()}회" + (f" / 한도 {lim}회" if lim else " · 한도 없음")))
        rows.append(row(True, "제한 데이터 전송", policy.POLICY_LABEL[policy.restricted_policy()]))
    db_ok = db_path.exists()
    rows.append(row(db_ok, "분석 DB", f"{db_path.stat().st_size / 1e6:.1f}MB" if db_ok else "없음 → setup.bat 실행"))
    bad, spans = [], []
    for ds in _DS.values():
        try:
            lo, hi = engine.coverage(ds.key)
            spans += [lo, engine.true_max.get(ds.table, hi)]
        except Exception as e:  # 표가 없거나 손상
            bad.append(row(False, ds.title, type(e).__name__))
    ok_n = len(_DS) - len(bad)
    if ok_n:
        rows.append(row(True, f"데이터 {ok_n}종", f"{min(spans):%Y.%m} – {max(spans):%Y.%m}"))
    rows += bad
    if not (root / "static" / "fonts" / "PretendardVariable.woff2").exists():
        rows.append(row(False, "서체", "없음 · 기본 서체로 표시"))
    try:
        ver = f"streamlit {md.version('streamlit')} · duckdb {md.version('duckdb')}"
    except md.PackageNotFoundError:
        ver = ""
    return (f"<ul class='jj-sys'>{''.join(rows)}</ul>" + (f"<div class='jj-sys-ft'>{esc(ver)}</div>" if ver else ""))
