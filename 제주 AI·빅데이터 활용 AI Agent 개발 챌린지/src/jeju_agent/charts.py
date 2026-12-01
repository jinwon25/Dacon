"""분석 결과를 Plotly 차트로 바꾼다. 분석 유형에 맞는 차트를 자동 선택한다.

데이터 시각화 원칙(Knaflic 'Storytelling with Data', Few의 대시보드 설계, 사내 dataviz 지침)
- 비교(전년 대비): 0 기준 편차 막대(증감률). 규모가 다른 항목의 변화를 같은 눈금으로 비교하고, 금액은 이름 아래 표기.
- 추이: 2px 선 + 옅은 면, 일부 날짜만 든 달은 빼서 가짜 급락을 그리지 않는다. 최근값·최고값만 직접 표기.
- 순위·비율: 가로 막대(두께 상한 24px), 끝에 값·비율을 적고 1위만 강조. 미분류 값은 회색.
  비율도 도넛 대신 막대(각도·면적보다 길이가 정확히 읽힘).
- 색은 정체성(범주)만 담고, 글자는 본문 색. 증가는 빨강·감소는 파랑(국내 금융 앱 관례, 적록 색각 이상에도 구분됨).
- 축 눈금과 마우스 설명은 카드와 같은 단위(만 명, 억 원)로 쓴다.
"""
from __future__ import annotations

import math

import pandas as pd
import plotly.graph_objects as go

from .facts import UNINFORMATIVE, break_points, dim_value, fmt, period_ko, share_str, ym_ko
from .query import QueryResult
from .ui import BASALT, DOWN, FONT, SEA, SERIES, UP

GRID = "#ECE7DD"
TIP_LINE = "#D5DEDB"       # 툴팁 테두리: 격자(GRID)보다 한 단계 진해 흰 바탕 위에서도 상자 경계가 보이게
AXIS = "#5A6366"
MUTED = "#B9B3A8"          # 비교 기준(작년)·미분류 값
SEA_LIGHT = "#9CCFD3"      # 강조하지 않는 막대(바다색의 옅은 단계)
SURFACE = "#F2F5F4"
# 증감을 글자로 쓸 때의 색: 막대 색(UP·DOWN)보다 한 단계 어둡게 해 13px 굵은 글씨도 대비 4.5:1 이상(5.2:1)
UP_TEXT, DOWN_TEXT = "#B73A33", "#2A62C4"
SKIP = {"period", "value", "cur", "prev", "diff", "change_pct", "share_pct"}


def _labels(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in SKIP]


def _name(row, cols: list[str]) -> str:
    if not cols:
        return "전체"
    return " · ".join(dim_value(c, row[c]) for c in cols)


def _style(fig: go.Figure, height: int) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=8, r=24, t=8, b=8), font=dict(family=FONT, size=13.5, color=BASALT),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, title_text="", font=dict(size=12)),
        # 툴팁: 흰 상자 + 옅은 테두리(그림자·둥근 모서리는 ui.py CSS). 묶음 툴팁의 머리(날짜)는 작고 옅게, 값이 먼저 보이게
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor=TIP_LINE, align="left", namelength=-1,
                        font=dict(family=FONT, color=BASALT, size=13),
                        grouptitlefont=dict(family=FONT, color=AXIS, size=12)),
        showlegend=False, dragmode=False,
    )
    # 막대 툴팁은 기본으로 막대 색 테두리·꼬리를 그려 글자 옆에 색 조각이 겹쳐 보였다 → 모든 툴팁을 같은 흰 상자로
    fig.update_traces(hoverlabel=dict(bgcolor="#FFFFFF", bordercolor=TIP_LINE))
    tick = dict(color=AXIS, size=13)
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID, automargin=True, tickfont=tick, title_text="")
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID, automargin=True, tickfont=tick, title_text="")
    return fig


def _nice_ticks(vmax: float, n: int = 5) -> list[float]:
    """0부터 vmax까지 보기 좋은 간격(1·2·2.5·5 × 10^k)의 눈금."""
    if not vmax or vmax <= 0:
        return [0.0]
    raw = vmax / n
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    return [i * step for i in range(int(vmax // step) + 2)]


def _short(v: float, unit: str) -> str:
    return "0" if v == 0 else fmt(v, unit).replace(".0만", "만").replace(".0억", "억")


def _unit_ticks(vmax: float, unit: str) -> dict:
    """카드·문장과 같은 표기(예: 20만 명, 1,000억 원)의 눈금 설정."""
    vals = _nice_ticks(vmax)
    return dict(tickmode="array", tickvals=vals, ticktext=[_short(v, unit) for v in vals])


def _prev_period(start: str, end: str) -> str:
    s, e = str(start)[:7], str(end)[:7]
    try:
        return period_ko(f"{int(s[:4]) - 1}{s[4:]}", f"{int(e[:4]) - 1}{e[4:]}")
    except ValueError:
        return "작년 같은 기간"


# ---------- 차트 제목(무엇을 그렸는지 한 줄로) ----------
def title(res: QueryResult) -> tuple[str, str]:
    """(제목, 보조 설명). 차트 위에 붙여 읽는 사람이 무엇을 보는지 바로 알게 한다."""
    ds, sp = res.dataset, res.spec
    measure, unit = ds.measure_label, ds.unit
    unit_ko = {"백만원": "억 원", "명": "명"}.get(unit, unit)
    dims = [ds.dimensions[g].label for g in sp.group_by if g in ds.dimensions]
    if sp.analysis == "compare_yoy":
        return (f"{measure}, 작년 같은 기간보다 늘거나 줄어든 정도",
                f"{_prev_period(sp.start, sp.end)} 대비 {period_ko(sp.start, sp.end)}, 이름 아래 숫자는 {period_ko(sp.start, sp.end)} 값")
    if sp.analysis == "trend":
        grain = {"month": "월별", "year": "연도별", "day": "일별", "weekday": "요일별"}.get(sp.time_grain, "")
        note = ", 일부 날짜만 있는 달은 뺐어요" if res.partial_periods and sp.time_grain == "month" else ""
        return f"{measure} {grain} 흐름", f"{period_ko(sp.start, sp.end)}, 단위 {unit_ko}{note}"
    lead = f"{'·'.join(dims)}별 " if dims else ""
    kind = "비율" if sp.analysis == "share" else ("적은 순 순위" if getattr(sp, "order", "desc") == "asc" else "순위")
    return f"{lead}{measure} {kind}", f"{period_ko(sp.start, sp.end)}, 막대 끝 숫자는 값과 전체 대비 비율"


# ---------- 차트 ----------
def figure(res: QueryResult, height: int = 380, fixed: bool = False) -> go.Figure | None:
    """fixed=True면 행 수와 상관없이 height로 그린다(카드를 나란히 놓을 때 높이를 맞추기 위해)."""
    df, a = res.df.copy(), res.spec.analysis
    if df.empty:
        return None
    if a == "trend":
        return _trend(res, df, height)
    if a in ("breakdown", "share"):
        if len(df) == 1:                        # 막대 하나짜리 순위 차트는 숫자 카드와 같은 내용 → 그리지 않음
            return None
        fig = _ranking(res, df, height)
    else:
        if len(df) == 1 and not fixed:          # 막대 하나짜리 증감 차트는 숫자 카드(▲2.2%)와 같은 내용
            return None
        fig = _dumbbell(res, df, height)
    if fixed and fig is not None:
        # 카드를 나란히 놓을 때 높이를 맞추되, 항목이 많으면 줄 간격(최소 30px)이 확보되게 늘린다(글자 겹침 방지)
        n = len(fig.data[0].y) if fig.data and getattr(fig.data[0], "y", None) is not None else 0
        h = max(height, 60 + 30 * n)
        fig.update_layout(height=h)
        # 높이를 고정하면 항목이 적은 차트(예: 버스 3개)의 막대만 두꺼워진다. 실제 줄 높이로 간격을 다시 잡아
        # 카드끼리 막대 두께(약 22px)를 맞춘다. 위·아래 여백과 값 축 글자 몫으로 약 70px을 뺀다.
        if n:
            per_row = (h - 70) / n
            fig.update_layout(bargap=min(0.85, max(0.3, 1 - 22 / per_row)))
    return fig


def _trend(res: QueryResult, df: pd.DataFrame, height: int) -> go.Figure:
    unit, cols, sp = res.dataset.unit, _labels(df), res.spec
    if sp.time_grain == "month" and res.partial_periods:   # 카드·문장과 같은 기준: 일부 날짜만 든 달 제외
        df = df[~df["period"].isin(res.partial_periods)]
    fig = go.Figure()
    is_date = sp.time_grain in ("month", "day")
    if not cols:
        s = df.sort_values("period")
        fig.add_trace(go.Scatter(
            x=s["period"], y=s["value"], mode="lines", line=dict(color=SEA, width=2.2, shape="linear"),
            fill="tozeroy", fillcolor="rgba(15,124,128,0.10)", customdata=[fmt(v, unit) for v in s["value"]],
            name=res.dataset.measure_label, hovertemplate="<b>%{customdata}</b><extra></extra>"))
        # 최근값과 최고값만 직접 표기(점마다 숫자를 달지 않는다)
        last, peak = s.iloc[-1], s.loc[s["value"].idxmax()]
        pts = [(last, "최근")] + ([(peak, "최고")] if peak["period"] != last["period"] else [])
        for r, lab in pts:
            fig.add_trace(go.Scatter(x=[r["period"]], y=[r["value"]], mode="markers",
                                     marker=dict(size=9, color=SEA, line=dict(color=SURFACE, width=2)), hoverinfo="skip"))
            fig.add_annotation(x=r["period"], y=r["value"], text=f"{lab} <b>{fmt(r['value'], unit)}</b>",
                               showarrow=False, yshift=16, font=dict(size=13, color=BASALT),
                               xanchor="right" if lab == "최근" else "center")
        vmax = float(s["value"].max())
        if len(s) >= 6:                      # 기준선: 이 기간 평균(지금 값이 평소보다 높은지 낮은지 바로 보이게)
            avg = float(s["value"].mean())
            fig.add_hline(y=avg, line_dash="dash", line_color="#9AA1A3", line_width=1)
            # 기준선 이름은 그림 밖 오른쪽 끝에(선 위에 두면 시작 부분의 실제 선을 가렸다)
            fig.add_annotation(x=1, xref="paper", xanchor="left", xshift=6, y=avg, yanchor="middle", showarrow=False,
                               text=f"평균<br>{fmt(avg, unit)}", align="left", font=dict(size=12, color=AXIS))
    else:
        key = cols[0]
        df = df.copy()
        df[key] = df.apply(lambda r: _name(r, cols), axis=1)
        order = df.groupby(key)["value"].sum().sort_values(ascending=False).index.tolist()
        shown = order[:len(SERIES)]          # 범주 색은 고정 순서 7개까지(돌려 쓰지 않음)
        # 색은 크기 순위가 아니라 항목을 따른다: 데이터 정의의 값 순서(없으면 가나다순)로 매겨,
        # '외국인'이 어떤 답에서나 같은 색이 되게 한다(순위로 매기면 답마다 색이 바뀌었다)
        dim = res.dataset.dimensions.get(cols[0]) if len(cols) == 1 else None
        ref = [dim_value(cols[0], v) for v in dim.values] if dim and len(dim.values) <= len(SERIES) else []
        stable = ref + sorted(n for n in shown if n not in ref)   # 전체 값 목록 기준: 빠진 항목이 있어도 자리 유지
        slot = {n: i for i, n in enumerate(n for n in stable if n not in UNINFORMATIVE)}
        for name in shown:
            index = min(slot.get(name, len(SERIES) - 1), len(SERIES) - 1)   # 정의 밖 값이 섞여도 색 목록을 넘지 않게
            g = df[df[key] == name].sort_values("period")
            color = MUTED if name in UNINFORMATIVE else SERIES[index]   # 미분류 값은 회색
            fig.add_trace(go.Scatter(
                x=g["period"], y=g["value"], mode="lines", name=name,
                line=dict(color=color, width=2, dash=("solid", "dash", "dot", "dashdot", "longdash", "longdashdot", "solid")[index]),
                customdata=[fmt(v, unit) for v in g["value"]],
                hovertemplate=f"{name} <b>%{{customdata}}</b><extra></extra>"))
            if len(shown) <= 4:              # 4개 이하는 선 끝에 이름을 직접 표기
                fig.add_annotation(x=g["period"].iloc[-1], y=g["value"].iloc[-1], text=name, showarrow=False,
                                   xanchor="left", xshift=6, font=dict(size=13, color=BASALT))
        fig.update_layout(showlegend=True)
        vmax = float(df[df[key].isin(shown)]["value"].max())
    # 구조 변화 주석: 급변한 달에 점선과 짧은 설명(그래프만 봐도 '언제 무엇이 바뀌었는지' 보이게)
    if sp.time_grain == "month" and not cols:
        for _name_, period, r in break_points(res)[:1]:
            fig.add_vline(x=period, line_dash="dot", line_color="#8A8F8C", line_width=1.2)
            fig.add_annotation(x=period, y=vmax * 1.1, text=f"{ym_ko(period)} 갑자기 {'늘어남' if r > 0 else '줄어듦'}",
                               showarrow=False, xanchor="right", xshift=-6, font=dict(size=13, color=AXIS),
                               bgcolor="rgba(242,245,244,.9)")
    fig.update_yaxes(rangemode="tozero", range=[0, vmax * 1.15], **_unit_ticks(vmax * 1.15, unit))
    if is_date:
        fig.update_xaxes(tickformat="%Y.%m" if sp.time_grain == "month" else "%m.%d", showgrid=False)
        if sp.time_grain == "month" and df["period"].nunique() <= 12:
            fig.update_xaxes(dtick="M1")          # 몇 달뿐이면 눈금이 같은 달로 겹쳐 찍히지 않게 한 달 간격으로
    fig.update_xaxes(showline=True, linecolor="#D9D3C7", showspikes=True, spikemode="across", spikesnap="data",
                     spikethickness=1, spikecolor="#9AA1A3", spikedash="solid")
    if sp.time_grain == "month":
        fig.update_xaxes(hoverformat="%Y년 %-m월")   # 툴팁 머리는 눈금(2025.08)보다 읽기 쉬운 말로
    # 툴팁 하나에 그 시점의 모든 선 값을: 선 위를 정확히 짚지 않아도 가장 가까운 시점을 잡는다
    fig.update_layout(hovermode="x unified")
    has_avg = not cols and len(df) >= 6
    return _style(fig, height).update_layout(showlegend=bool(cols), margin=dict(r=72 if cols or has_avg else 24))


def _ranking(res: QueryResult, df: pd.DataFrame, height: int) -> go.Figure:
    unit, cols = res.dataset.unit, _labels(df)
    total = res.total if res.total is not None else df["value"].sum()
    d = df.copy()
    d["_name"] = d.apply(lambda r: _name(r, cols), axis=1)
    asc = getattr(res.spec, "order", "desc") == "asc"
    d = d.sort_values("value", ascending=not asc)    # 가로 막대: 묻는 쪽(많은 순/적은 순)의 1등이 위로
    d["_full"] = d["_name"]
    # 순위 번호는 결론 문장·숫자 카드와 같은 기준: 미분류 값('기타'·'알수없음')은 자리는 두되 번호를 건너뛴다
    ranks, i = {}, 0
    for idx in d.sort_values("value", ascending=asc).index:
        if d.at[idx, "_full"] not in UNINFORMATIVE:
            i += 1
            ranks[idx] = f"{i}. "
    d["_name"] = [ranks.get(idx, "") + _short_label(n, 12) for idx, n in zip(d.index, d["_full"])]   # 긴 이름은 줄임
    plain = dict(zip(d["_name"], d["_full"]))
    top_name = next((n for n in d.sort_values("value", ascending=asc)["_name"] if plain[n] not in UNINFORMATIVE), None)
    colors = [MUTED if plain[n] in UNINFORMATIVE else SEA if n == top_name else SEA_LIGHT for n in d["_name"]]
    share = d["value"] / total * 100 if total else None
    text = [f"{fmt(v, unit)} · {share_str(s)}" if share is not None else fmt(v, unit)
            for v, s in zip(d["value"], share if share is not None else [0] * len(d))]
    fig = go.Figure(go.Bar(
        x=d["value"], y=d["_name"], orientation="h", marker=dict(color=colors, cornerradius=4),
        text=text, textposition="outside", cliponaxis=False, textfont=dict(color=BASALT, size=12),
        customdata=[f"{full} · {ranks[idx][:-2]}위" if idx in ranks else f"{full} · 구분 안 된 값"
                    for idx, full in zip(d.index, d["_full"])],
        hovertemplate="%{customdata}<br><b>%{text}</b><extra></extra>"))
    n = len(d)
    row = 34 if height >= 380 else 28
    h = max(150, 40 + row * n)
    gap = max(0.2, 1 - 22 / row)                     # 막대 두께 약 22px(상한 24px)
    fig.update_layout(bargap=gap)
    # 모든 막대에 값이 적혀 있으므로 값 축은 숨긴다(잉크 절약)
    fig.update_xaxes(visible=False, range=[0, float(d["value"].max()) * 1.35])
    fig.update_yaxes(showgrid=False, ticksuffix="  ")
    return _style(fig, h)


def _short_label(n: str, limit: int = 9) -> str:
    """이름표가 길면 줄여서(전체 이름은 마우스를 올리면 보임) 축 글자가 차트를 밀어내거나 잘리지 않게 한다."""
    return n if len(n) <= limit else n[:limit - 1] + "…"


def _dumbbell(res: QueryResult, df: pd.DataFrame, height: int) -> go.Figure:
    """전년 대비: 0을 가운데 둔 증감률 막대(편차 차트).

    규모가 크게 다른 항목(예: 내국인 1,926억 vs 외국인 397억)의 '변화'를 같은 눈금으로 비교하려면
    금액 축보다 증감률 축이 정확하다(FT Chart Doctor의 deviation 유형). 증가 빨강·감소 파랑.
    값(증감률·이번 금액)은 막대 끝이 아니라 차트 오른쪽의 고정 열에 정렬한다. 막대 길이·방향과 상관없이
    글자가 이름표나 다른 막대와 겹치지 않고, 표처럼 위아래로 비교해 읽을 수 있다.
    """
    unit, cols, sp = res.dataset.unit, _labels(df), res.spec
    d = df.dropna(subset=["cur", "prev", "change_pct"]).copy()
    if d.empty:
        return None
    d["_name"] = d.apply(lambda r: _name(r, cols), axis=1) if cols else "전체"
    d = d.sort_values("change_pct", ascending=True)   # 가장 많이 늘어난 항목이 위
    prev_lab, cur_lab = _prev_period(sp.start, sp.end), period_ko(sp.start, sp.end)
    ys = list(range(len(d)))
    hover = [f"<b>{n}</b><br>{prev_lab} {fmt(p, unit)}<br>{cur_lab} <b>{fmt(c, unit)}</b><br>"
             + ("변화 없어요" if round(ch, 1) == 0 else f"{'▲' if ch > 0 else '▼'} {abs(ch):.1f}% {'늘었어요' if ch > 0 else '줄었어요'}")
             for n, p, c, ch in zip(d["_name"], d["prev"], d["cur"], d["change_pct"])]
    colors = [UP if v > 0 else DOWN for v in d["change_pct"]]
    fig = go.Figure(go.Bar(
        x=d["change_pct"], y=ys, orientation="h", marker=dict(color=colors, cornerradius=4),
        hovertext=hover, hoverinfo="text"))
    mn, mx = float(d["change_pct"].min()), float(d["change_pct"].max())
    span = max(5.0, max(mx, 0) - min(mn, 0))
    lo = min(mn, 0) - span * 0.06
    hi = max(mx, 0) + span * 0.06
    fig.add_vline(x=0, line_color="#8A8F8C", line_width=1.2)
    # 오른쪽 값 열: 증감률(굵게, 방향 색) + 이번 기간 값(옅게)
    for y, v, c in zip(ys, d["change_pct"], d["cur"]):
        fig.add_annotation(x=1.0, xref="paper", xanchor="left", xshift=12, y=y, yref="y", showarrow=False, align="left",
                           text=f"<b><span style='color:{UP_TEXT if v > 0 else DOWN_TEXT}'>{'▲' if v > 0 else '▼'} {abs(v):.1f}%</span></b>"
                                f"  <span style='color:{AXIS}'>{fmt(c, unit)}</span>",
                           font=dict(size=13, color=BASALT))
    # 방향 범례는 0 기준선 바로 위에: 줄어든 쪽 글자는 선의 왼쪽, 늘어난 쪽 글자는 오른쪽에 붙인다.
    # (예전에는 차트 왼쪽 끝에 있어 0선과 떨어져, 화살표가 어느 기준을 가리키는지 읽기 어려웠다.)
    down_t = f"<span style='color:{DOWN_TEXT}'>◀ 작년보다 줄었어요</span>"
    up_t = f"<span style='color:{UP_TEXT}'>작년보다 늘었어요 ▶</span>"
    common = dict(y=1.0, yref="paper", yanchor="bottom", yshift=6, showarrow=False, font=dict(size=13))
    if mn < 0 and (0 - lo) / (hi - lo) < 0.3:
        # 0선이 왼쪽 끝 가까이 있으면 '줄었어요'가 차트 밖으로 잘리므로 예전처럼 왼쪽 위 한 줄로 둔다.
        fig.add_annotation(x=0, xref="paper", xanchor="left", text="   ".join([down_t] + ([up_t] if mx > 0 else [])), **common)
    else:
        if mn < 0:
            fig.add_annotation(x=0, xref="x", xanchor="right", xshift=-6, text=down_t, **common)
        if mx > 0:
            fig.add_annotation(x=0, xref="x", xanchor="left", xshift=6, text=up_t, **common)
    # 눈금은 4개 안팎의 깔끔한 간격으로, 기울이지 않는다(좁은 카드에서 눈금 글자가 겹치지 않게)
    raw = (hi - lo) / 4
    step = next((x for x in (1, 2, 5, 10, 20, 25, 50, 100, 200, 500) if x >= raw), 1000)
    fig.update_xaxes(range=[lo, hi], ticksuffix="%", zeroline=False, showgrid=True, dtick=step, tick0=0, tickangle=0)
    fig.update_yaxes(tickmode="array", tickvals=ys, ticktext=[_short_label(n) for n in d["_name"]],
                     showgrid=False, ticksuffix="  ")
    row = 40 if height >= 380 else 34
    fig.update_layout(bargap=max(0.3, 1 - 20 / row))
    return _style(fig, max(170, 70 + row * len(d))).update_layout(margin=dict(t=34, r=170))
