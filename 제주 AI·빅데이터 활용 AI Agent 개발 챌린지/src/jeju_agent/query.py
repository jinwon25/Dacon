"""분석 명세(QuerySpec)를 검증하고 SQL로 바꿔 실행한다.

- 모든 차원·값은 의미 계층(semantic.py)에 있는 것만 허용한다(존재하지 않는 값은 경고 후 제외).
- 요청 기간이 데이터 제공 기간을 벗어나면 자동으로 맞추고 그 사실을 경고로 남긴다.
- 전년 대비(yoy) 비교는 같은 월 구간끼리만 비교해, 부분 연도와 전체 연도를 비교하는 오류를 막는다.
- DB는 읽기 전용으로 열고 외부 파일 접근을 막는다.
"""
from __future__ import annotations

import datetime as dt
import threading
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import duckdb
import pandas as pd

from .semantic import DATASETS, Dataset

ANALYSES = ("trend", "breakdown", "compare_yoy", "share")
TIME_GRAINS = ("month", "year", "day", "weekday")


def _ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


@dataclass
class QuerySpec:
    dataset: str
    analysis: str = "trend"              # trend | breakdown | compare_yoy | share
    group_by: list[str] = field(default_factory=list)   # 차원 키 (최대 2개)
    filters: dict[str, list[str]] = field(default_factory=dict)
    start: str | None = None             # 'YYYY-MM' 또는 'YYYY-MM-DD'
    end: str | None = None
    time_grain: str = "month"
    top_n: int | None = None
    order: str = "desc"                  # 순위 정렬: desc(많은 순) | asc(적은 순, 예: '가장 적게 팔린')
    # 값 묶음 비교: 예) segment_dim="user_type", segments={"내국인 관광객": ["내국인"], "외국인": ["중국", ...]}
    segment_dim: str | None = None
    segments: dict[str, list[str]] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class QueryResult:
    spec: QuerySpec
    df: pd.DataFrame
    sql: str
    params: list
    warnings: list[str]
    coverage: tuple[str, str]
    dataset: Dataset
    partial_periods: set[str] = field(default_factory=set)   # 일부 날짜만 포함된 월('YYYY-MM')
    total: float | None = None   # 상위 N개로 자르기 전 전체 합계(비중 계산 기준)


def _parse_date(s: str | None, end: bool = False) -> dt.date | None:
    if not s:
        return None
    s = str(s).strip()
    m = re.fullmatch(r"(\d{4})(?:[-./]?(\d{1,2}))?(?:[-./]?(\d{1,2}))?", s)
    if not m:
        raise ValueError(f"날짜 형식을 이해하지 못했습니다: {s}")
    y = int(m.group(1))
    mo = int(m.group(2)) if m.group(2) else (12 if end else 1)
    if m.group(3):
        return dt.date(y, mo, int(m.group(3)))
    if end:
        nxt = dt.date(y + (mo == 12), mo % 12 + 1, 1)
        return nxt - dt.timedelta(days=1)
    return dt.date(y, mo, 1)


class Engine:
    def __init__(self, db_path: str | Path, extra_tables: dict[str, pd.DataFrame] | None = None):
        """extra_tables: 사용자가 가져온 표 {표 이름: DataFrame}. 있으면 메모리 DB에 올리고 기본 DB는 읽기 전용으로 붙인다."""
        self.db_path = str(db_path)
        self._search_path = None
        if extra_tables:
            self.con = duckdb.connect(":memory:")
            self.con.execute(f"ATTACH '{self.db_path.replace(chr(39), chr(39) * 2)}' AS base (READ_ONLY)")
            for name, frame in extra_tables.items():
                if not re.fullmatch(r"u_[0-9a-z_]+", name):
                    raise ValueError(f"가져온 표 이름이 올바르지 않습니다: {name}")
                self.con.register("_incoming", frame)
                self.con.execute(f"CREATE TABLE memory.main.{_ident(name)} AS SELECT * FROM _incoming")
                self.con.unregister("_incoming")
            self._search_path = "base.main,memory.main"
        else:
            self.con = duckdb.connect(self.db_path, read_only=True)
        self.con.execute("SET enable_external_access = false")
        # Streamlit은 접속자마다 다른 스레드에서 실행된다. DuckDB 연결 객체는 여러 스레드가 동시에 쓰면 안전하지 않으므로
        # 스레드마다 같은 연결에서 커서를 하나씩 만들어 쓴다(읽기 전용·외부 접근 차단 설정은 그대로 이어받음).
        self._local = threading.local()
        self._coverage: dict[str, tuple[dt.date, dt.date]] = {}
        self.true_max: dict[str, dt.date] = {}
        self.true_min: dict[str, dt.date] = {}
        try:
            for t, mn, mx in self._cur().execute("SELECT * FROM _coverage").fetchall():
                self.true_max[t], self.true_min[t] = mx, mn
        except duckdb.Error:
            pass

    def _cur(self):
        cur = getattr(self._local, "cur", None)
        if cur is None:
            cur = self._local.cur = self.con.cursor()
            if self._search_path:           # 커서마다 검색 경로를 다시 정해야 기본 DB의 표 이름을 그대로 쓸 수 있다
                cur.execute(f"SET search_path = '{self._search_path}'")
        return cur

    def close(self) -> None:
        """세션 데이터 교체·삭제 시 메모리 DB와 현재 스레드 커서를 즉시 닫는다."""
        cur = getattr(self._local, "cur", None)
        if cur is not None:
            cur.close()
            self._local.cur = None
        self.con.close()

    # ---------- 메타 ----------
    def coverage(self, key: str) -> tuple[dt.date, dt.date]:
        if key not in self._coverage:
            ds = DATASETS[key]
            time_col = _ident(ds.time_column)
            lo, hi = self._cur().execute(f"SELECT min({time_col}), max({time_col}) FROM {_ident(ds.table)}").fetchone()
            if ds.time_grain == "month":
                hi = (dt.date(hi.year + (hi.month == 12), hi.month % 12 + 1, 1) - dt.timedelta(days=1))
            self._coverage[key] = (lo, hi)
        return self._coverage[key]

    def distinct(self, key: str, dim: str, limit: int = 2000) -> list[str]:
        ds = DATASETS[key]
        col = _ident(ds.dimensions[dim].column)
        return [r[0] for r in self._cur().execute(
            f"SELECT DISTINCT {col} FROM {_ident(ds.table)} ORDER BY 1 LIMIT {int(limit)}").fetchall()]

    # ---------- 검증 ----------
    def validate(self, spec: QuerySpec) -> tuple[QuerySpec, list[str]]:
        warns: list[str] = []
        if spec.dataset not in DATASETS:
            raise ValueError(f"알 수 없는 데이터: {spec.dataset}")
        ds = DATASETS[spec.dataset]
        if spec.analysis not in ANALYSES:
            warns.append(f"분석 유형 '{spec.analysis}'를 지원하지 않아 추세(trend)로 바꿨습니다.")
            spec.analysis = "trend"
        if spec.analysis in ("breakdown", "share") and not ds.dimensions:
            raise ValueError("나눠 볼 구분 컬럼이 없어 순위·비중을 계산할 수 없습니다. 월별 추이나 전체 전년 비교로 물어보세요.")
        if spec.time_grain not in TIME_GRAINS or (spec.time_grain == "day" and ds.time_grain != "day") \
                or (spec.time_grain == "weekday" and "weekday" not in ds.dimensions):
            spec.time_grain = "month"
        spec.group_by = [g for g in spec.group_by if g in ds.dimensions][:2]

        clean: dict[str, list[str]] = {}
        for dim, vals in (spec.filters or {}).items():
            if dim not in ds.dimensions:
                warns.append(f"'{dim}' 조건은 이 데이터에 없어 제외했습니다.")
                continue
            allowed = set(ds.dimensions[dim].values) or set(self.distinct(ds.key, dim))
            ok = [v for v in vals if v in allowed]
            bad = [v for v in vals if v not in allowed]
            if bad and not ok:
                # 핵심 조건이 통째로 빠지면 전체 합계가 나와 오해를 부르므로 실행을 멈춘다.
                raise ValueError(f"{ds.dimensions[dim].label} '{', '.join(bad)}'에 해당하는 데이터가 없습니다.")
            if bad:
                warns.append(f"{ds.dimensions[dim].label} 값 {bad}은(는) 데이터에 없어 제외했습니다.")
            if ok:
                clean[dim] = ok
        spec.filters = clean

        if spec.segment_dim:
            if spec.segment_dim not in ds.dimensions or not spec.segments:
                spec.segment_dim, spec.segments = None, {}
            else:
                allowed = set(ds.dimensions[spec.segment_dim].values) or set(self.distinct(ds.key, spec.segment_dim))
                cleaned = {k: [v for v in vs if v in allowed] for k, vs in spec.segments.items()}
                dropped = [k for k, vs in cleaned.items() if not vs]
                spec.segments = {k: vs for k, vs in cleaned.items() if vs}
                if not spec.segments:
                    # 묶음이 통째로 사라지면 전체 합계가 나와 오해를 부르므로 실행을 멈춘다.
                    raise ValueError(f"묶음 {dropped}에 해당하는 {ds.dimensions[spec.segment_dim].label} 값이 없습니다.")
                if dropped:
                    warns.append(f"묶음 {dropped}은(는) 해당 값이 없어 제외했습니다.")
                if spec.segments:
                    spec.group_by = [g for g in spec.group_by if g != spec.segment_dim]
                    spec.filters.pop(spec.segment_dim, None)

        # 겹치는 값 기본 제외(예: 공휴일이 요일 집계에도 들어 있는 데이터 → 공식 Q&A Q07). 사용자가 그 차원을 직접
        # 조건으로 걸거나 나눠 보면 그대로 두고, 나눠 볼 때는 행끼리 더하지 말라고 알린다.
        for dim, excl in (getattr(ds, "default_exclude", None) or {}).items():
            if dim not in ds.dimensions:
                continue
            label = ds.dimensions[dim].label
            if dim in spec.group_by and spec.analysis == "share" and dim not in spec.filters:
                # 비중은 전체 합이 분모라, 겹치는 값(공휴일)이 들어가면 모든 비율이 틀어진다 → 빼고 계산
                keep = [v for v in (ds.dimensions[dim].values or self.distinct(ds.key, dim)) if v not in excl]
                if keep:
                    spec.filters[dim] = keep
                    warns.append(f"{label}의 {', '.join(excl)} 값은 다른 값과 겹쳐 집계돼 있어 비중 계산에서 뺐습니다"
                                 f"(이중 계산 방지). {excl[0]}만 보려면 질문에 '{excl[0]}'을 넣으세요.")
            elif dim in spec.group_by or spec.segment_dim == dim:
                warns.append(f"{label}의 {', '.join(excl)} 값은 다른 값과 겹쳐 집계돼 있어, 표의 행을 모두 더하면 이중 계산됩니다.")
            elif dim not in spec.filters:
                keep = [v for v in (ds.dimensions[dim].values or self.distinct(ds.key, dim)) if v not in excl]
                if keep:
                    spec.filters[dim] = keep
                    warns.append(f"{label}의 {', '.join(excl)} 값은 다른 값과 겹쳐 집계돼 있어 합계에서 뺐습니다(이중 계산 방지).")

        lo, hi = self.coverage(ds.key)
        rel = re.fullmatch(r"-(\d+)m", str(spec.start or ""))
        if rel:  # 최근 N개월: 데이터의 마지막 월 기준
            n = int(rel.group(1))
            y, mth = hi.year, hi.month - n + 1
            while mth <= 0:
                y, mth = y - 1, mth + 12
            spec.start, spec.end = f"{y}-{mth:02d}", hi.isoformat()
            warns.append(f"'최근 {n}개월'은 데이터의 마지막 월({hi:%Y-%m}) 기준으로 계산했습니다.")
        s = _parse_date(spec.start) or lo
        e = _parse_date(spec.end, end=True) or hi
        if s > e:
            s, e = e, s
        if s < lo or e > hi:
            warns.append(f"요청 기간이 데이터 제공 기간({lo:%Y-%m-%d}~{hi:%Y-%m-%d})을 벗어나 제공 범위로 맞췄습니다.")
        s, e = max(s, lo), min(e, hi)
        if s > e:
            raise ValueError(f"요청 기간에 해당하는 데이터가 없습니다. 제공 기간: {lo:%Y-%m}~{hi:%Y-%m}")
        spec.start, spec.end = s.isoformat(), e.isoformat()
        if spec.top_n is not None:
            spec.top_n = max(1, min(int(spec.top_n), 50))
        if spec.order not in ("desc", "asc"):
            spec.order = "desc"
        return spec, warns

    # ---------- SQL 생성 ----------
    def _time_expr(self, ds: Dataset, grain: str) -> str:
        t = _ident(ds.time_column)
        if grain == "year":
            return f"CAST(year({t}) AS VARCHAR)"
        if grain == "day":
            return f"strftime({t}, '%Y-%m-%d')"
        if grain == "weekday":
            return _ident(ds.dimensions["weekday"].column)
        return f"strftime({t}, '%Y-%m')"

    def _where(self, ds: Dataset, spec: QuerySpec, start: dt.date, end: dt.date) -> tuple[str, list]:
        conds = [f"{_ident(ds.time_column)} BETWEEN ? AND ?"]
        params: list = [start, end]
        for dim, vals in spec.filters.items():
            col = _ident(ds.dimensions[dim].column)
            conds.append(f"{col} IN ({', '.join('?' for _ in vals)})")
            params += vals
        if spec.segment_dim:
            col = _ident(ds.dimensions[spec.segment_dim].column)
            allv = [v for vs in spec.segments.values() for v in vs]
            conds.append(f"{col} IN ({', '.join('?' for _ in allv)})")
            params += allv
        return " AND ".join(conds), params

    def _segment_expr(self, ds: Dataset, spec: QuerySpec) -> str:
        col = _ident(ds.dimensions[spec.segment_dim].column)
        parts = []
        for label, vals in spec.segments.items():
            safe_label = label.replace("'", "")
            safe_vals = ", ".join("'" + v.replace("'", "''") + "'" for v in vals)
            parts.append(f"WHEN {col} IN ({safe_vals}) THEN '{safe_label}'")
        return f"CASE {' '.join(parts)} END AS segment"

    def run(self, spec: QuerySpec) -> QueryResult:
        spec, warns = self.validate(spec)
        ds = DATASETS[spec.dataset]
        s, e = dt.date.fromisoformat(spec.start), dt.date.fromisoformat(spec.end)
        dims = [_ident(ds.dimensions[g].column) for g in spec.group_by]
        if spec.segment_dim:
            dims = [self._segment_expr(ds, spec)] + dims
        m, table, time_col = _ident(ds.measure), _ident(ds.table), _ident(ds.time_column)

        if spec.analysis == "trend":
            tcol = self._time_expr(ds, spec.time_grain)
            where, params = self._where(ds, spec, s, e)
            sel = ", ".join([f"{tcol} AS period"] + dims)
            sql = f"SELECT {sel}, SUM({m}) AS value FROM {table} WHERE {where} GROUP BY ALL ORDER BY period"
            if spec.time_grain == "year":
                months = self._cur().execute(
                    f"SELECT CAST(year({time_col}) AS VARCHAR) y, count(DISTINCT strftime({time_col}, '%m')) "
                    f"FROM {table} WHERE {time_col} BETWEEN ? AND ? GROUP BY 1", [s, e]).fetchall()
                partial = [y for y, n in months if n < 12]
                if partial:
                    warns.append(f"{', '.join(sorted(partial))}년은 12개월 전체가 아닌 일부 월만 포함됩니다. 연도 간 단순 비교에 주의하세요.")
        elif spec.analysis in ("breakdown", "share"):
            if not dims:
                first = next(iter(ds.dimensions))
                dims = [_ident(ds.dimensions[first].column)]
                spec.group_by = [first]
            where, params = self._where(ds, spec, s, e)
            sql = f"SELECT {', '.join(dims)}, SUM({m}) AS value FROM {table} WHERE {where} GROUP BY ALL ORDER BY value {'ASC' if spec.order == 'asc' else 'DESC'}"
        else:  # compare_yoy
            ps, pe = _shift_year(s, -1), _shift_year(e, -1)
            lo, _ = self.coverage(ds.key)
            if ps < lo:
                raise ValueError(f"전년 동기({ps:%Y-%m}~{pe:%Y-%m}) 데이터가 없어 비교할 수 없습니다. 제공 시작: {lo:%Y-%m}")
            w1, p1 = self._where(ds, spec, s, e)
            w0, p0 = self._where(ds, spec, ps, pe)
            key = ", ".join(dims) if dims else "'전체' AS total"
            names = (["segment"] if spec.segment_dim else []) + [ds.dimensions[g].column for g in spec.group_by]
            names = [_ident(name) for name in (names or ["total"])]
            grp = "GROUP BY ALL"
            sql = (f"WITH cur AS (SELECT {key}, SUM({m}) AS cur FROM {table} WHERE {w1} {grp}), "
                   f"prev AS (SELECT {key}, SUM({m}) AS prev FROM {table} WHERE {w0} {grp}) "
                   f"SELECT * , (cur - prev) AS diff, CASE WHEN prev > 0 THEN (cur - prev) / prev * 100 END AS change_pct "
                   f"FROM cur FULL OUTER JOIN prev USING ({', '.join(names)}) ORDER BY cur DESC NULLS LAST")
            params = p1 + p0
            warns.append(f"비교 기간: {s:%Y-%m}~{e:%Y-%m} vs 전년 동기 {ps:%Y-%m}~{pe:%Y-%m}")

        df = self._cur().execute(sql, params).df()
        total = None
        if spec.analysis in ("breakdown", "share") and not df.empty:
            total = float(df["value"].sum())           # 자르기 전 전체 합계 기준으로 비중 계산
            df["share_pct"] = df["value"] / total * 100
        if spec.top_n and spec.analysis != "trend" and len(df) > spec.top_n:
            df = df.head(spec.top_n)
            kind = "하위" if spec.order == "asc" else "상위"
            sql += f"  -- 결과 {kind} {spec.top_n}개만 표시"
            warns.append(f"{kind} {spec.top_n}개만 표시합니다. 비중은 전체 합계 기준입니다.")
        if df.empty:
            warns.append("조건에 맞는 데이터가 없습니다. 조건을 넓혀 보세요.")
        lo, hi = self.coverage(ds.key)
        partial: set[str] = set()
        tm, tn = self.true_max.get(ds.table), self.true_min.get(ds.table)
        month_end = (dt.date(tm.year + (tm.month == 12), tm.month % 12 + 1, 1) - dt.timedelta(days=1)) if tm else None
        if tm and tm < month_end and e >= dt.date(tm.year, tm.month, 1):
            if spec.analysis == "trend" and spec.time_grain in ("month", "year"):
                partial.add(f"{tm:%Y-%m}")
                warns.append(f"마지막 월({tm:%Y-%m})은 {tm.day}일까지만 포함돼 다른 달보다 작게 보입니다(요약 수치 계산에서 제외).")
            elif ds.time_grain == "month" and spec.analysis == "compare_yoy":
                warns.append(f"{tm:%Y-%m}은 {tm.day}일까지만 포함돼 전년 같은 달(전체)과 비교하면 감소로 치우칩니다.")
        if tn and tn.day > 1 and s <= tn and spec.analysis == "trend" and spec.time_grain in ("month", "year"):
            partial.add(f"{tn:%Y-%m}")
            warns.append(f"첫 월({tn:%Y-%m})은 {tn.day}일부터만 포함됩니다(요약 수치 계산에서 제외).")
        return QueryResult(spec, df, sql, params, warns, (lo.isoformat(), hi.isoformat()), ds, partial, total)

    # ---------- 고급: 읽기 전용 SQL ----------
    def run_sql(self, sql: str, limit: int = 1000) -> pd.DataFrame:
        q = sql.strip().rstrip(";")
        if ";" in q or not re.match(r"(?is)^\s*(select|with)\b", q):
            raise ValueError("SELECT/WITH로 시작하는 단일 조회문만 실행할 수 있습니다.")
        if re.search(r"(?i)\b(read_csv|read_parquet|read_json|attach|copy|install|load|pragma|export|import)\b", q):
            raise ValueError("파일·확장 접근 함수는 사용할 수 없습니다.")
        return self._cur().execute(f"SELECT * FROM ({q}) LIMIT {int(limit)}").df()


def _shift_year(d: dt.date, years: int) -> dt.date:
    try:
        return d.replace(year=d.year + years)
    except ValueError:  # 2월 29일
        return d.replace(year=d.year + years, day=28)
