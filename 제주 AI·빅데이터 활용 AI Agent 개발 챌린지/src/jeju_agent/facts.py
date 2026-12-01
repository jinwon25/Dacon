"""결과표에서 '검증 가능한 사실 문장'을 결정적으로 뽑고, LLM 서술의 수치를 검증한다."""
from __future__ import annotations

import re

import pandas as pd

from .query import QueryResult


def fmt(v: float | None, unit: str) -> str:
    if v is None or pd.isna(v):
        return "-"
    if unit == "백만원":
        eok = v / 100
        if abs(eok) >= 1:
            return f"{eok:,.0f}억 원" if abs(eok) >= 100 else f"{eok:,.1f}억 원"
        return f"{v:,.0f}백만 원"
    if unit == "명":
        if abs(v) >= 10_000:
            return f"{v / 10_000:,.1f}만 명"
        return f"{v:,.0f}명"
    return f"{v:,.0f}{unit}"


def ym_ko(p: str) -> str:
    """'2025-09' → '2025년 9월', '2025' → '2025년'. 그 밖의 형식은 그대로."""
    m = re.fullmatch(r"(\d{4})-(\d{2})(?:-(\d{2}))?", str(p))
    if m:
        y, mo, d = m.groups()
        return f"{y}년 {int(mo)}월" + (f" {int(d)}일" if d else "")
    if re.fullmatch(r"\d{4}", str(p)):
        return f"{p}년"
    return str(p)


def dim_value(dim: str, v) -> str:
    """화면 표기용 값: 숫자 노선 번호에만 '번'을 붙인다(202 → 202번, 우도 → 우도)."""
    s = str(v)
    if dim in ("route", "bus_number") and re.fullmatch(r"\d[\d-]*", s):
        return s + "번"
    if dim == "weekday" and s in "월화수목금토일" and len(s) == 1:
        return s + "요일"                       # '1위는 수예요' → '1위는 수요일이에요'
    return s


def auto_excluded(ds, k: str, v: list[str]) -> list[str]:
    """이 조건이 '겹치는 값 기본 제외'(예: 공휴일)로 자동으로 붙은 것이면 뺀 값 목록, 아니면 빈 목록."""
    excl = (getattr(ds, "default_exclude", None) or {}).get(k) if ds is not None else None
    if not excl or set(excl) & set(v):
        return []
    allv = ds.dimensions[k].values if k in ds.dimensions else []
    return list(excl) if (not allv or len(v) >= len(allv) - len(excl)) else []


def filter_values_text(ds, k: str, v: list[str], n: int = 4, sep: str = "/") -> str:
    """조건 값 표시: 자동 제외면 '공휴일 제외', 아니면 값 n개(넘치면 …)."""
    ex = auto_excluded(ds, k, v)
    if ex:
        return f"{', '.join(ex)} 제외"
    return sep.join(dim_value(k, x) for x in v[:n]) + ("…" if len(v) > n else "")


def user_filters(ds, filters: dict) -> dict:
    """사용자가 직접 건 조건만(자동 제외 조건은 뺀다). 이어서 물어볼 질문을 만들 때 쓴다."""
    return {k: v for k, v in filters.items() if not auto_excluded(ds, k, v)}


def filter_name(spec, ds=None) -> str:
    """조건 값을 사람이 읽는 이름으로: route 202 → '202번', 자동 제외 → '공휴일 제외'."""
    return ", ".join(filter_values_text(ds, k, v, 3) for k, v in spec.filters.items())


def period_ko(start: str, end: str) -> str:
    """'2024-01'~'2024-12' → '2024년', 1~6월 → '2024년 상반기', 같은 해 → '2025년 1~6월'."""
    s, e = str(start)[:7], str(end)[:7]
    if len(s) == 7 and len(e) == 7 and s[:4] == e[:4]:
        y, a, b = s[:4], int(s[5:]), int(e[5:])
        if (a, b) == (1, 12):
            return f"{y}년"
        if (a, b) == (1, 6):
            return f"{y}년 상반기"
        if (a, b) == (7, 12):
            return f"{y}년 하반기"
        return f"{y}년 {a}월" if a == b else f"{y}년 {a}~{b}월"
    return f"{ym_ko(s)} ~ {ym_ko(e)}"


def share_str(p: float) -> str:
    """비율 표기: 아주 작은 값은 0.0% 대신 '0.1% 미만'."""
    return "0.1% 미만" if 0 < p < 0.05 else f"{p:.1f}%"


def pct(v: float | None) -> str:
    if v is None or pd.isna(v):
        return "비교 불가"
    return f"{v:+.1f}%"


def _label_cols(df: pd.DataFrame) -> list[str]:
    skip = {"period", "value", "cur", "prev", "diff", "change_pct", "share_pct"}
    return [c for c in df.columns if c not in skip]


def _label(row: pd.Series, cols: list[str]) -> str:
    if not cols:
        return "전체"
    return " · ".join(dim_value(c, row[c]) for c in cols)


def extract(res: QueryResult) -> list[str]:
    df, ds, spec = res.df, res.dataset, res.spec
    unit = ds.unit
    out: list[str] = []
    if df.empty:
        return out
    cols = _label_cols(df)
    a = spec.analysis

    if a == "compare_yoy":
        for _, r in df.head(8).iterrows():
            out.append(f"{_label(r, cols)}: {fmt(r['cur'], unit)} (작년 같은 기간 {fmt(r['prev'], unit)}, {pct(r['change_pct'])})")
        if len(df) > 1 and df["change_pct"].notna().any():
            up = df.loc[df["change_pct"].idxmax()]
            dn = df.loc[df["change_pct"].idxmin()]
            u, d = f"{_label(up, cols)}({pct(up['change_pct'])})", f"{_label(dn, cols)}({pct(dn['change_pct'])})"
            if dn["change_pct"] >= 0:
                out.append(f"모두 늘었고, 가장 많이 늘어난 것은 {u}, 가장 적게 늘어난 것은 {d}입니다.")
            elif up["change_pct"] < 0:
                out.append(f"모두 줄었고, 가장 많이 줄어든 것은 {d}, 가장 적게 줄어든 것은 {u}입니다.")
            else:
                out.append(f"가장 많이 늘어난 것은 {u}, 가장 많이 줄어든 것은 {d}입니다.")
        tot_c, tot_p = df["cur"].sum(), df["prev"].sum()
        if len(df) > 1 and tot_p:
            lab = f"표시된 상위 {len(df)}개 전체" if spec.top_n else "전체"
            out.append(f"{lab}: {fmt(tot_c, unit)} (작년 같은 기간 {fmt(tot_p, unit)}, {pct((tot_c - tot_p) / tot_p * 100)})")
    elif a in ("breakdown", "share"):
        total = res.total if res.total is not None else df["value"].sum()
        for _, r in df.head(5).iterrows():
            share = r["value"] / total * 100 if total else 0
            out.append(f"{_label(r, cols)}: {fmt(r['value'], unit)} (전체의 {share_str(share)})")
        out.append(f"{ym_ko(spec.start[:7])}~{ym_ko(spec.end[:7])} 전체: {fmt(total, unit)}")
    else:  # trend
        groups = [("전체", df)] if not cols else list(df.groupby(cols, sort=False))[:6]
        for key, g in groups:
            name = key if isinstance(key, str) else " · ".join(map(str, key)) if isinstance(key, tuple) else str(key)
            if name == "전체" and spec.filters:
                name = filter_name(spec, res.dataset)
            g = g.sort_values("period")
            if spec.time_grain == "month" and res.partial_periods:
                g = g[~g["period"].isin(res.partial_periods)]
            if g.empty:
                continue
            last = g.iloc[-1]
            peak, low = g.loc[g["value"].idxmax()], g.loc[g["value"].idxmin()]
            s = (f"[{name}] 최근 {ym_ko(last['period'])} {fmt(last['value'], unit)}, "
                 f"최고 {ym_ko(peak['period'])} {fmt(peak['value'], unit)}, 최저 {ym_ko(low['period'])} {fmt(low['value'], unit)}")
            if spec.time_grain == "month" and len(g) >= 24:
                last12, prev12 = g["value"].iloc[-12:].sum(), g["value"].iloc[-24:-12].sum()
                if prev12:
                    s += f", 최근 12개월은 그 전 12개월보다 {pct((last12 - prev12) / prev12 * 100)}"
            out.append(s)
    return out


def break_points(res: QueryResult, threshold: float = 0.35, min_level: float = 0.0) -> list[tuple[str, str, float]]:
    """월별 추이에서 '직전 3개월 평균 대비 급변 후 그 수준이 유지되는' 시점: [(이름, 'YYYY-MM', 변화율)].

    계절성 변동과 구분하려고 급변 이후 2개월 평균도 같은 방향으로 벗어나야 단절로 본다.
    """
    df, spec = res.df, res.spec
    if spec.analysis != "trend" or spec.time_grain != "month" or df.empty:
        return []
    cols = _label_cols(df)
    groups = [("전체", df)] if not cols else list(df.groupby(cols, sort=False))
    out = []
    for key, g in groups:
        name = key if isinstance(key, str) else " · ".join(map(str, key)) if isinstance(key, tuple) else str(key)
        if name == "전체" and spec.filters:
            name = filter_name(spec, res.dataset)
        v = g[~g["period"].isin(res.partial_periods)].sort_values("period").reset_index(drop=True)
        if len(v) < 6:
            continue
        for i in range(3, len(v) - 1):
            base = v["value"].iloc[i - 3:i].mean()
            if base <= min_level or base == 0:
                continue
            now = v["value"].iloc[i]
            after = v["value"].iloc[i:i + 2].mean()
            r_now, r_after = (now - base) / base, (after - base) / base
            if abs(r_now) >= threshold and abs(r_after) >= threshold and (r_now > 0) == (r_after > 0):
                out.append((name, str(v["period"].iloc[i]), r_now))
                break
    return out[:4]


# 흐름 변화 문장의 공통 꼬리. 화면에서 여러 건을 나란히 보여 줄 때는 한 번만 붙인다(ui.know_box).
BREAK_TAIL = " 실제 변화뿐 아니라 정책이나 집계 방식이 바뀐 영향일 수 있어요."


def structural_breaks(res: QueryResult, threshold: float = 0.35, min_level: float = 0.0) -> list[str]:
    """구조 변화를 도민용 문장으로."""
    notes = []
    for name, period, r in break_points(res, threshold, min_level):
        word = "늘어난" if r > 0 else "줄어든"
        notes.append(f"{name}: {ym_ko(period)}에 그 전 3개월 평균보다 {abs(r) * 100:.0f}% 갑자기 "
                     f"{word} 뒤 그 수준이 이어지고 있어요." + BREAK_TAIL)
    return notes


_NUM = re.compile(r"[-+]?\d[\d,]*\.?\d*")


def _nums(text: str) -> set[str]:
    vals = set()
    for t in _NUM.findall(text):
        t = t.replace(",", "").lstrip("+")
        if t in ("", "-", "."):
            continue
        try:
            f = float(t)
        except ValueError:
            continue
        vals.add(f"{abs(f):.1f}")
    return vals


def unverified_numbers(answer: str, facts: list[str], extra: list[str] = ()) -> list[str]:
    """답변에 나온 숫자 중 사실 문장에 없는 것을 찾는다(연도·월·순번 같은 작은 정수는 허용)."""
    allowed = _nums(" ".join(list(facts) + list(extra)))
    bad = []
    for t in _NUM.findall(answer):
        raw = t.replace(",", "").lstrip("+")
        try:
            f = float(raw)
        except ValueError:
            continue
        if f.is_integer() and (abs(f) <= 12 or 2000 <= abs(f) <= 2100):
            continue
        if f"{abs(f):.1f}" not in allowed:
            bad.append(t)
    return bad


# 숫자 + 단위 쌍. '19.0%'와 '19억 원'처럼 숫자는 같아도 단위가 다르면 다른 값으로 본다.
# 조·천억·천만은 화면 표기(fmt)가 쓰지 않는 단위라 사실 문장에 짝이 없어 항상 걸린다: 작은 정수(5조→5)로 숫자 검증을
# 비켜 가던 큰 금액 오기를 막는다(실제 사례: 약 5,222억 원을 "약 5 조 2천억 원"으로 씀)
_NUM_UNIT = re.compile(r"(\d[\d,]*\.?\d*)\s*(%|퍼센트|조|천\s*억|천\s*만|억\s*원|억|만\s*명|만|천\s*명|명|백만\s*원|원)")


def _unit_key(u: str) -> str:
    u = u.replace(" ", "")
    return {"퍼센트": "%", "억원": "억", "만명": "만", "천명": "천"}.get(u, u)


def _pairs(text: str) -> set[tuple[str, str]]:
    out = set()
    for num, unit in _NUM_UNIT.findall(text):
        try:
            v = abs(float(num.replace(",", "")))
        except ValueError:
            continue
        out.add((f"{v:.1f}", _unit_key(unit)))
    return out


def unit_mismatches(answer: str, facts: list[str], extra: list[str] = ()) -> list[str]:
    """답변의 '숫자+단위'가 사실 문장의 '숫자+단위'와 다르면 돌려준다(예: 19.0% → '19억 원' 오기)."""
    allowed = _pairs(" ".join(list(facts) + list(extra)))
    bad = []
    for num, unit in _NUM_UNIT.findall(answer):
        try:
            v = abs(float(num.replace(",", "")))
        except ValueError:
            continue
        if (f"{v:.1f}", _unit_key(unit)) not in allowed:
            bad.append(f"{num}{unit}")
    return bad


# 관련 사건이 없을 때 원인을 지어내는 표현
_CAUSE = re.compile(r"때문|탓|원인|영향으로|영향을|영향일|영향이 있|여파|덕분|날씨|여행 계획|경기 (?:침체|둔화)"
                    r"|가능성이 있|로 인해|로 인한|에 따라 줄|에 따라 늘")
# 데이터 자체의 한계(집계 방식·표본 등)를 말하는 문장은 원인 추측이 아니다(데이터 안내 문구를 풀어 쓴 것)
_DATA_LIMIT = re.compile(r"집계|표본|방식|기기|카드사|태그|분류|접속")
# 실제 바깥 사건 이름: 입력(사실·사건·안내)에 없는데 답변에 나오면 지어낸 원인이다
_OUTSIDE = re.compile(r"코로나|메르스|사스|사드|팬데믹|감염병|거리두기|태풍|폭염|폭우|장마|폭설|지진|환율|유가|금리"
                      r"|물가|올림픽|월드컵|전쟁|엔데믹|불황")
# 숫자 대조를 비켜 가는 비율 주장('2분의 1'·'절반'·'대부분'): 근거 문장에 없으면 지어낸 것으로 본다
# 실제 사례: 22.1%인 '기타'를 "전체 매출 중 약 2 분의 1"이라고 썼는데 숫자 검증을 통과했다
_RATIO = re.compile(r"\d+\s*분의\s*\d+|절반|과반|대부분|대다수|열에 \S+|배 가까이|두 배|세 배")
# 지침·입력 형식이 답변에 새어 나온 표현
_META = re.compile(r"관련 사건|알아 둘 점|\[사실\]|\[주의\]|사실 목록|주어진 (?:데이터|사실)")


def narration_problems(text: str, has_events: bool, context: str = "") -> list[str]:
    """LLM 서술의 문제. context: 모델에 준 사실·사건·안내 원문(바깥 사건 이름이 근거에 있는지 대조)."""
    probs = []
    if not has_events:
        for sent in re.split(r"(?<=[.!?。])\s+", text):
            m = _CAUSE.search(sent)
            if m and not _DATA_LIMIT.search(sent):
                probs.append(f"근거 없는 원인 추측('{m.group(0)}')")
                break
    for m in _OUTSIDE.finditer(text):
        if m.group(0) not in context:
            probs.append(f"근거에 없는 사건 언급('{m.group(0)}')")
            break
    m = _RATIO.search(text)
    if m and m.group(0) not in context:
        probs.append(f"근거 없는 비율 표현('{m.group(0)}')")
    m = _META.search(text)
    if m:
        probs.append(f"지침 문구 노출('{m.group(0)}')")
    return probs


# ---------- 도민용 한 줄 결론(결과표에서 결정적으로 생성, LLM 미사용) ----------
# 숫자를 읽을 때의 받침(영·일·삼·육·칠·팔은 받침 있음, 이·사·오·구는 없음). 8 = 'ㄹ'
_DIGIT_BATCHIM = {"0": 21, "1": 8, "2": 0, "3": 16, "4": 0, "5": 0, "6": 1, "7": 8, "8": 8, "9": 0, "%": 0}


def _batchim(word: str) -> int | None:
    """마지막 글자의 받침 번호(0=없음). 판단할 수 없으면 None."""
    ch = word.rstrip()[-1:]
    if ch in _DIGIT_BATCHIM:
        return _DIGIT_BATCHIM[ch]
    if not ch or not ("가" <= ch <= "힣"):
        return None
    return (ord(ch) - 0xAC00) % 28


def josa(word: str, kind: str) -> str:
    """kind: 은는 | 이가 | 으로 | 이에요. 받침을 판단할 수 없으면 '은(는)'처럼 함께 적는다."""
    forms = {"은는": ("은", "는"), "이가": ("이", "가"), "으로": ("으로", "로"), "이에요": ("이에요", "예요")}[kind]
    b = _batchim(word)
    if b is None:
        return f"{word}(으)로" if kind == "으로" else f"{word}{forms[0]}({forms[1]})"
    has = b != 0 and not (kind == "으로" and b == 8)  # 'ㄹ' 받침 뒤는 '로'
    return word + (forms[0] if has else forms[1])


def _is(word: str, paren: str = "") -> str:
    """'중국' + '(-23.2%)' → '중국(-23.2%)이에요' (조사는 괄호 앞 낱말 기준)."""
    full = josa(word, "이에요")
    return full[:len(word)] + paren + full[len(word):]


# 결론 문장의 '1위'로 내세우기에 의미가 없는 범주(원본의 미분류 값)
UNINFORMATIVE = {"알수없음", "미상", "기타", "기타외국"}


def _chg(v: float) -> str:
    return f"{abs(v):.1f}% {'늘었' if v > 0 else '줄었'}"


def headline(res: QueryResult) -> str:
    """질문에 대한 직접 답 한두 문장(해요체). 숫자는 결과표 값 그대로 쓴다."""
    df, spec, unit = res.df, res.spec, res.dataset.unit
    if df.empty:
        return ""
    cols = _label_cols(df)
    a = spec.analysis
    if a == "compare_yoy":
        d = df.dropna(subset=["change_pct"])
        if d.empty:
            return ""
        if not cols or len(d) == 1:
            r = d.iloc[0]
            name = f"{_label(r, cols)} {res.dataset.measure_label}" if cols else res.dataset.measure_label
            return (f"{josa(name, '은는')} 작년 같은 기간보다 {_chg(r['change_pct'])}어요. "
                    f"({fmt(r['prev'], unit)} → {fmt(r['cur'], unit)})")
        if len(d) == 2:
            r1, r2 = d.iloc[0], d.iloc[1]
            return (f"{josa(_label(r1, cols) + ' ' + res.dataset.measure_label, '은는')} 작년 같은 기간보다 {_chg(r1['change_pct'])}고, "
                    f"{josa(_label(r2, cols) + ' ' + res.dataset.measure_label, '은는')} {_chg(r2['change_pct'])}어요.")
        tc, tp = d["cur"].sum(), d["prev"].sum()
        up, dn = d.loc[d["change_pct"].idxmax()], d.loc[d["change_pct"].idxmin()]
        lead = f"전체는 작년 같은 기간보다 {_chg((tc - tp) / tp * 100)}어요. " if tp and not spec.top_n else ""
        def lab(r):
            return _is(_label(r, cols), f"({pct(r['change_pct'])})")
        if dn["change_pct"] >= 0:
            tail = f"모두 늘었고, 가장 많이 늘어난 것은 {lab(up)}."
        elif up["change_pct"] < 0:
            tail = f"모두 줄었고, 가장 많이 줄어든 것은 {lab(dn)}."
        else:
            tail = (f"가장 많이 늘어난 것은 {_label(up, cols)}({pct(up['change_pct'])}), "
                    f"가장 많이 줄어든 것은 {lab(dn)}.")
        return lead + tail
    if a in ("breakdown", "share"):
        total = res.total if res.total is not None else df["value"].sum()
        asc = getattr(spec, "order", "desc") == "asc"
        d = df.sort_values("value", ascending=asc)
        known = d[~d.apply(lambda r: _label(r, cols) in UNINFORMATIVE, axis=1)] if cols else d
        r = (known if not known.empty else d).iloc[0]
        share = f", 전체의 {share_str(r['value'] / total * 100)}" if total else ""
        skipped = [_label(x, cols) for _, x in d.iterrows() if cols and _label(x, cols) in UNINFORMATIVE
                   and (x["value"] < r["value"] if asc else x["value"] > r["value"])]
        note = f" '{skipped[0]}'{josa(skipped[0], '은는')[len(skipped[0]):]} 구분되지 않은 값이라 빼고 봤어요." if skipped else ""
        if len(d) == 1:                         # 항목이 하나면 순위·비중(100%)은 뜻이 없다 → 값 하나로 답
            name = _label(r, cols) if cols else "전체"
            return f"{period_ko(spec.start, spec.end)} 기준 {josa(name, '은는')} {_is(fmt(r['value'], unit))}."
        lead = "가장 적은 것은" if asc else "1위는"
        return (f"{period_ko(spec.start, spec.end)} 기준 {lead} {_is(_label(r, cols))}. "
                f"({fmt(r['value'], unit)}{share}){note}")
    # trend: 설명 문장·카드와 같이 일부 날짜만 든 달은 뺀다
    g = df
    if spec.time_grain == "month" and res.partial_periods:
        g = g[~g["period"].isin(res.partial_periods)]
    if g.empty:
        return ""
    if cols:
        lastp = g["period"].max()
        top = g[g["period"] == lastp].sort_values("value", ascending=False).iloc[0]
        return f"가장 최근({ym_ko(lastp)})에는 {josa(_label(top, cols), '이가')} {josa(fmt(top['value'], unit), '으로')} 가장 많아요."
    s = g.sort_values("period").set_index("period")["value"]
    last_p, last_v = s.index[-1], s.iloc[-1]
    head = f"가장 최근인 {ym_ko(last_p)}에는 {josa(fmt(last_v, unit), '으로')}"
    if last_v == s.max():
        return head + ", 이 기간 중 가장 많아요."
    gap = f"가장 많았던 {ym_ko(s.idxmax())}({fmt(s.max(), unit)})보다 {(1 - last_v / s.max()) * 100:.1f}% 적어요."
    if last_v == s.min():
        return head + ", 이 기간 중 가장 적어요. " + gap
    return head + ", " + gap


_SPACE_UNIT = re.compile(r"(\d)\s+(?=(?:년|월|일|억|만|천|원|명|%|개|위|시|분기))")
# AI가 지침과 달리 쓴 어려운 말을 쉬운 말로(뜻이 같은 것만)
_PLAIN = [("전년 동기 대비", "작년 같은 기간보다"), ("전년 동기", "작년 같은 기간"), ("전년 대비", "작년보다")]
_SPACE_JOSA = re.compile(r"([)\]%])\s+(?=(?:을|를|이|가|은|는|의|로|으로|와|과|도|만)(?:[\s,.]|$))")


# 지침(해요체)과 달리 '~합니다'로 끝낸 문장을 해요체로. 뜻이 같고 기계적으로 바꿀 수 있는 어미만 다룬다.
_FORMAL = re.compile(r"(있습니다|없습니다|아닙니다|합니다|됩니다)(?=[.!?,\s]|$)")
_FORMAL_MAP = {"있습니다": "있어요", "없습니다": "없어요", "아닙니다": "아니에요", "합니다": "해요", "됩니다": "돼요"}
# 'ㅆ' 받침(과거형) 뒤 '습니다'는 뜻 그대로 '어요'로 바꿀 수 있다(었·았·였·했·쳤…)
_PAST = re.compile(r"([가-힣])습니다(?=[.!?,\s]|$)")
_IPNIDA = re.compile(r"([가-힣A-Za-z0-9%)\]]+?)입니다(?=[.!?,\s]|$)")


def _ipnida(m: re.Match) -> str:
    word = m.group(1)
    b = _batchim(word.rstrip(")]"))
    if b is None:
        return m.group(0)
    return word + ("이에요" if b else "예요")


def tidy(text: str) -> str:
    """LLM 문장의 띄어쓰기 보정: '2025 년'→'2025년', '1,926 억 원'→'1,926억 원', '(…) 를'→'(…)를'.
    '~합니다'로 끝낸 문장은 화면의 다른 문장과 같은 해요체로 맞춘다('고려해야 합니다'→'고려해야 해요')."""
    text = _SPACE_UNIT.sub(r"\1", text)
    for old, new in _PLAIN:
        text = text.replace(old, new)
    text = _FORMAL.sub(lambda m: _FORMAL_MAP[m.group(1)], text)
    text = _IPNIDA.sub(_ipnida, text)
    text = _PAST.sub(lambda m: m.group(1) + ("어요" if _batchim(m.group(1)) == 20 else "습니다"), text)   # ㅆ 받침만: '기록했습니다'→'기록했어요'
    text = re.sub(r"않습니다(?=[.!?,\s]|$)", "않아요", text)
    return _SPACE_JOSA.sub(r"\1", text)
