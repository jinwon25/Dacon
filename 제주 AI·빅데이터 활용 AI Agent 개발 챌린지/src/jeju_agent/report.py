"""답변을 인쇄·첨부용 보고서(HTML 한 파일)로 만든다.

인터넷 없이 열리도록 외부 파일을 쓰지 않는다. 숫자는 모두 결과표에서 그대로 가져온다.
"""
from __future__ import annotations

import datetime as dt
import html

from . import facts as F
from .export_check import check as export_check, report_allowed, NOT_APPROVAL
from .ui import ANALYSIS_LABEL, tips

CSS = """
body{font-family:Pretendard,'Malgun Gothic','Apple SD Gothic Neo',sans-serif;color:#23292B;max-width:860px;margin:32px auto;
padding:0 24px;line-height:1.65;word-break:keep-all}
h1{font-size:22px;margin:0 0 4px}h2{font-size:16px;margin:28px 0 8px;border-bottom:1px solid #E6E1D7;padding-bottom:4px}
.meta{color:#5E676A;font-size:13px}.head{font-size:17px;font-weight:700;border-left:4px solid #F08A24;padding-left:10px;margin:16px 0}
table{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums}
th,td{border:1px solid #E6E1D7;padding:6px 8px;text-align:left}th{background:#F2F5F4}
.chips span{display:inline-block;border:1px solid #D9D3C7;border-radius:999px;padding:2px 10px;margin:0 6px 6px 0;font-size:12px}
.know{background:#FFF8E1;border:1px solid #F1E2AE;border-radius:8px;padding:8px 16px}
pre{background:#F2F5F4;border:1px solid #E6E1D7;border-radius:6px;padding:10px;font-size:12px;white-space:pre-wrap}
.foot{color:#737B7E;font-size:12px;margin-top:32px}
@media print{body{margin:0}h2{break-after:avoid}}
"""


def _e(s) -> str:
    return html.escape(str(s))


def build_report(resp, in_events: list, later_events: list) -> str:
    """resp: AgentResponse. 결론·숫자·설명·결과표·알아 두세요·근거를 한 문서로."""
    if not report_allowed(resp):
        # 표만 빼면 제목·결론·사실 문장·SQL 매개변수로 제한 값이 새어 나갈 수 있다.
        return ("<!doctype html><html lang='ko'><head><meta charset='utf-8'><title>보고서 저장 제한</title>"
                "</head><body><h1>보고서를 저장할 수 없습니다</h1><p>센터 내 제한 데이터가 반출 전 자가 점검을 "
                "통과하지 못했거나 점검에 필요한 정보가 없습니다. 상위 범주로 묶거나 센터에 기준을 확인하세요.</p><p>"
                + _e(NOT_APPROVAL) + "</p></body></html>")
    now = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    parts = [f"<h1>{_e(resp.question)}</h1><div class='meta'>물어봅서(제주 데이터 AI), {now} 작성</div>"]
    for st in resp.steps:
        r, sp, ds = st.result, st.result.spec, st.result.dataset
        chips = [f"데이터 · {ds.title}", f"기간 · {F.period_ko(sp.start, sp.end)}",
                 f"분석 · {ANALYSIS_LABEL.get(sp.analysis, sp.analysis)}"]
        chips += [f"{ds.dimensions[k].label if k in ds.dimensions else k} · {F.filter_values_text(ds, k, v, sep=', ')}"
                  for k, v in sp.filters.items()]
        parts.append("<div class='chips'>" + "".join(f"<span>{_e(c)}</span>" for c in chips) + "</div>")
        head = F.headline(r)
        if head:
            parts.append(f"<div class='head'>{_e(head)}</div>")
        parts.append("<h2>숫자로 보면</h2><ul>" + "".join(f"<li>{_e(f)}</li>" for f in st.facts) + "</ul>")
    if resp.narration_source == "llm":
        parts.append("<h2>쉽게 풀어 보면</h2><p>" + "<br>".join(_e(x) for x in resp.answer.splitlines() if x.strip()) + "</p>")
    know = list(resp.breaks) + [f"{ev.title}({ev.start}부터): {ev.impact}" for ev in in_events]
    know += list(dict.fromkeys(t for st in resp.steps for t in tips(st.result)))
    know += [f"최근 소식(분석 기간 이후라 원인으로 볼 수 없음): {ev.title}({ev.start}부터)" for ev in later_events]
    if know:
        parts.append("<h2>알아 두세요</h2><div class='know'><ul>" + "".join(f"<li>{_e(k)}</li>" for k in know) + "</ul></div>")
    for st in resp.steps:
        r, ds = st.result, st.result.dataset
        chk = export_check(r)
        if chk.status == "block":      # 제한 데이터에서 10 미만·역산 위험이 있으면 결과표를 보고서에 넣지 않는다
            parts.append(f"<h2>결과표 · {_e(ds.title)}</h2><p>반출 전 점검에서 걸려 결과표를 넣지 않았습니다.</p>")
        else:
            df = r.df.head(50).copy()
            parts.append(f"<h2>결과표 · {_e(ds.title)}</h2>" + df.to_html(index=False, border=0, na_rep="-",
                                                                         float_format=lambda v: f"{v:,.1f}"))
        parts.append(f"<h2>내보내기 전 점검</h2><p><b>{_e(chk.summary())}</b> · {_e(chk.source)}</p><ul>" +
                     "".join(f"<li>{_e(x)}</li>" for x in chk.reasons + chk.notes) + "</ul>")
        parts.append(f"<h2>근거</h2><ul><li>출처: {_e(ds.provider)} · <a href='{_e(ds.source_url)}'>{_e(ds.source_url)}</a></li>"
                     f"<li>데이터 제공 기간: {_e(r.coverage[0])} ~ {_e(r.coverage[1])} · 분석 기간: {_e(r.spec.start)} ~ {_e(r.spec.end)}"
                     f" · 단위: {_e(ds.unit)}</li></ul><pre>{_e(r.sql)}</pre>")
        if r.warnings or ds.caveats:
            parts.append("<ul>" + "".join(f"<li>{_e(w)}</li>" for w in list(r.warnings) + list(ds.caveats)) + "</ul>")
    parts.append("<div class='foot'>수치는 원본 집계를 그대로 계산한 값입니다. 증감의 원인은 단정하지 않으며 가능성으로만 안내합니다.</div>")
    return ("<!doctype html><html lang='ko'><head><meta charset='utf-8'><title>" + _e(resp.question) +
            "</title><style>" + CSS + "</style></head><body>" + "".join(parts) + "</body></html>")
