"""내 데이터 가져오기: 센터·제주데이터허브에서 받은 CSV를 자동으로 살펴 분석 가능한 데이터로 등록한다.

공식 Q&A Q06(2026-11-02): 센터 이용자는 메뉴에서 목록·기간(1개월 단위)·조건을 골라 CSV를 내려받는다.
CSV 컬럼명은 영문, 인코딩은 UTF-8이다. 이용자는 SQL을 쓰지 않는다.

그래서 이 모듈은
1. 인코딩(UTF-8 → CP949)을 판별해 읽고,
2. 기간 컬럼(YYYYMM·YYYYMMDD·날짜·연/월 분리), 합산할 측정값, 나눠 볼 구분 컬럼을 추정하고,
3. 영문 컬럼명을 한글 설명으로 바꿔(사용자가 고칠 수 있음),
4. 의미 계층(semantic.Dataset)을 자동으로 만든다. 그러면 기존 계획→실행→검증→보고 흐름이 그대로 동작한다.

합산하면 안 되는 값(평균·비율·단가)은 측정값 후보에서 빼고, 이유를 주의점으로 남긴다.
가져온 데이터의 출처 구분 기본값은 '센터 내 제한'이다(외부 AI 전송 차단, 반출 점검 강화).

공식 Q&A(2026-11-09 정정)의 센터 CSV 공통 형식도 반영한다.
- 헤더는 명세서의 영문 컬럼명, 구분자 쉼표, 결측값 NA, UTF-8 BOM 없음, 파티션 컬럼 없음, 숫자도 따옴표. 과거 파티션 컬럼은 호환 처리한다.
- 한 번에 1개월씩 내려받는다 → 여러 달 파일을 한꺼번에 올리면 합친다(read_many).
- 헤더가 명세서와 맞으면(center_spec.match) 한글 컬럼명·단위·반출 가능 여부를 명세서에서 가져온다.
"""
from __future__ import annotations

import io
import re
from dataclasses import dataclass, field

import pandas as pd

from . import center_spec
from .policy import CENTER_RESTRICTED
from .semantic import Dataset, Dimension

# 센터·공공데이터에서 자주 쓰는 영문 약어 → 한글. 컬럼명을 '_'로 나눠 조각마다 바꾼다.
TOKENS = {
    "base": "기준", "std": "기준", "stdr": "기준", "crtr": "기준", "year": "연도", "yr": "연도", "month": "월", "mon": "월",
    "ym": "연월", "yyyymm": "연월", "date": "일자", "dt": "일자", "ymd": "일자", "day": "일", "week": "주", "weekday": "요일",
    "dow": "요일", "hour": "시간", "hr": "시간", "time": "시간대", "tm": "시간대", "holiday": "공휴일",
    "sido": "시도", "sgg": "시군구", "signgu": "시군구", "emd": "읍면동", "bjd": "법정동", "hjd": "행정동", "adong": "행정동",
    "dstrct": "지역", "district": "지역", "region": "지역", "area": "지역", "zone": "권역", "addr": "주소", "city": "시",
    "se": "구분", "type": "유형", "tp": "유형", "kind": "종류", "cl": "분류", "category": "분류", "cat": "분류", "grp": "그룹",
    "nm": "이름", "name": "이름", "cd": "코드", "code": "코드", "id": "ID", "no": "번호",
    "age": "연령", "agrde": "연령대", "range": "대", "sex": "성별", "gender": "성별", "male": "남성", "female": "여성",
    "nation": "국가", "nationality": "국적", "country": "국가", "foreign": "외국인", "resident": "거주자",
    "user": "이용자", "users": "이용자 수", "cust": "고객", "customer": "고객", "visitor": "방문자", "visit": "방문",
    "tour": "관광", "tourist": "관광객", "pop": "인구", "population": "인구", "psn": "인원", "person": "인원", "ppl": "인원",
    "induty": "업종", "industry": "업종", "biz": "업종", "store": "가맹점", "shop": "점포", "mrhst": "가맹점", "card": "카드",
    "menu": "메뉴", "sales": "매출", "sale": "매출", "amt": "금액", "amount": "금액", "price": "가격", "cost": "비용",
    "cnt": "건수", "count": "건수", "num": "수", "qty": "수량", "use": "이용", "usage": "이용",
    "bus": "버스", "route": "노선", "station": "정류소", "stop": "정류소", "ride": "승차", "board": "승차", "alight": "하차",
    "transfer": "환승", "wifi": "와이파이", "ap": "AP", "avg": "평균", "mean": "평균", "rate": "비율", "ratio": "비율",
    "pct": "비율", "per": "당", "sum": "합계", "tot": "합계", "total": "합계", "unit": "단위", "lat": "위도", "lon": "경도",
    "lng": "경도", "ver": "버전", "version": "버전",
}
TIME_NAME = re.compile(r"(^|_)(ym|yyyymm|year_month|yearmonth|date|dt|ymd|de)($|_)|base_year_month|base_date|stdr_ym|crtr_ym", re.I)
ID_LIKE = re.compile(r"(^|_)(cd|code|id|no|seq|lat|lon|lng|x|y|zip|bjd_cd|hjd_cd)($|_)", re.I)
NON_ADDITIVE = re.compile(r"(^|_)(avg|mean|rate|ratio|pct|per|prc|price|unit|rank|score|idx|index|lat|lon|lng)($|_)", re.I)
AMOUNT = re.compile(r"(amt|amount|sales|sale|krw|won|cost|pay|spend|금액|매출|비용|요금|\(원\))", re.I)
PEOPLE = re.compile(r"(users|user|pop|visitor|psn|person|ppl|people|cust|rider|passenger|tourist|인원|인구|이용자|방문객|관광객|승객|고객|\(명\))", re.I)
COUNT = re.compile(r"(cnt|count|num|qty|freq|건수|횟수|개수|수량|\(건\))", re.I)
DIM_ORDER_HINT = re.compile(r"(^|_)(se|type|tp|cl|nm|sex|gender|age|agrde|nation|induty|sgg|emd|bjd|dstrct|zone|hour|hr|time|tm|day|week|grp|cd)($|_)", re.I)
PARTITION_COL = re.compile(r"(?i)^pt_(year|month|day)$")
MAX_DIMS = 10
TITLE_STOP = {"제주", "제주도", "제주시", "서귀포", "현황", "데이터", "정보", "통계", "자료", "월별", "일별", "연도별", "기준",
              "전체", "이용", "목록", "내역", "추이", "분석", "파일"}
MAX_VALUES_LISTED = 100          # 법정동 73개(카드 v02)도 값 목록에 들어가야 '노형동' 같은 질문을 알아듣는다
NA_VALUES = ["", "NA", "N/A", "NULL", "null", "NaN"]   # 센터 CSV의 결측 표기는 NA(공식 Q&A 11-04)
RESERVED_DIMENSIONS = {"_period", "_value", "period", "value", "cur", "prev", "diff", "change_pct", "share_pct", "segment", "total"}


def korean_label(col: str) -> str:
    """'base_year_month' → '기준 연도 월', 'user_type_se' → '이용자 유형 구분'. 모르는 조각은 그대로 둔다."""
    parts = [p for p in re.split(r"[_\s]+", col.strip()) if p]
    if len(parts) > 1 and parts[-1].lower() in ("nm", "name"):
        parts = parts[:-1]           # 'sgg_nm' → '시군구'(이름 컬럼은 '이름'을 붙이지 않는 편이 자연스럽다)
    out = [TOKENS.get(p.lower(), p) for p in parts]
    label = " ".join(out)
    label = label.replace("연도 월", "연월")
    if re.fullmatch(r"(?i)(day|dow|weekday)_(se|cd|nm|type)", col.strip()):
        label = "요일 구분"          # 센터 데이터의 day_se는 요일(월~일·공휴일) 구분
    return label or col


@dataclass
class ColumnInfo:
    name: str
    label: str
    role: str                 # time | measure | dim | skip
    dtype: str
    n_unique: int
    sample: str
    note: str = ""


@dataclass
class Profile:
    df: pd.DataFrame          # 원본(읽은 그대로)
    encoding: str
    columns: list[ColumnInfo]
    time_col: str | None
    time_kind: str | None     # yyyymm | yyyymmdd | date | year_month_pair
    month_col: str | None = None   # 연·월이 나뉜 경우의 월 컬럼
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)      # 정보성 안내(파일 합치기, 명세서 일치 등)
    spec: object = None                                  # center_spec.Match | None

    def by_role(self, role: str) -> list[ColumnInfo]:
        return [c for c in self.columns if c.role == role]


def read_csv(data: bytes) -> tuple[pd.DataFrame, str]:
    """UTF-8(BOM 포함)을 먼저 시도하고, 실패하면 CP949로 읽는다(제주데이터허브 일부 데이터가 CP949)."""
    for enc in ("utf-8-sig", "cp949"):
        try:
            df = pd.read_csv(io.BytesIO(data), encoding=enc, dtype=str, keep_default_na=False, na_values=NA_VALUES)
            df.columns = [str(c).strip() for c in df.columns]
            return df, enc
        except UnicodeDecodeError:
            continue
    raise ValueError("파일 인코딩을 읽지 못했습니다(UTF-8 또는 CP949 CSV만 지원).")


def read_many(files: list[tuple[str, bytes]]) -> tuple[pd.DataFrame, str, list[str]]:
    """월별로 따로 받은 CSV 여러 개를 하나로 합친다. (표, 인코딩, 안내 문구)

    센터는 한 번에 1개월씩 내려받는다(공식 Q&A 11-05). 컬럼 구성이 다른 파일은 섞지 않고 오류로 알린다.
    내용이 완전히 같은 파일만 한 번 읽고, 파일 안의 동일한 관측 행은 보존한다."""
    if not files:
        raise ValueError("파일이 없습니다.")
    frames, encs, notes = [], [], []
    base_cols = None
    seen_files = set()
    repeated = 0
    for name, data in files:
        if data in seen_files:
            repeated += 1
            continue
        seen_files.add(data)
        df, enc = read_csv(data)
        if base_cols is None:
            base_cols = list(df.columns)
        elif set(df.columns) != set(base_cols):
            diff = sorted(set(df.columns) ^ set(base_cols))[:4]
            raise ValueError(f"'{name}'의 컬럼 구성이 첫 파일과 달라 합칠 수 없습니다(다른 컬럼: {', '.join(diff)}). "
                             "같은 데이터를 같은 컬럼으로 받은 파일만 함께 올려 주세요.")
        frames.append(df[base_cols])
        encs.append(enc)
    df = pd.concat(frames, ignore_index=True)
    if len(files) > 1:
        notes.append(f"파일 {len(frames)}개를 합쳤습니다({len(df):,}행).")
        if repeated:
            notes.append(f"내용이 완전히 같은 파일 {repeated}개는 중복 업로드로 보고 한 번만 반영했습니다.")
    return df, (encs[0] if len(set(encs)) == 1 else "+".join(dict.fromkeys(encs))), notes


def _numeric(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.replace(",", "", regex=False).str.strip(), errors="coerce")


def _time_kind(s: pd.Series) -> str | None:
    v = s.dropna().astype(str).str.strip()
    if v.empty:
        return None
    v = v.head(500)
    if v.str.fullmatch(r"(19|20)\d{2}(0[1-9]|1[0-2])").all():
        return "yyyymm"
    if v.str.fullmatch(r"(19|20)\d{2}-(0[1-9]|1[0-2])").all():
        return "yyyy-mm"
    if v.str.fullmatch(r"(19|20)\d{2}(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])").all():
        return "yyyymmdd"
    if v.str.fullmatch(r"(19|20)\d{2}[-./](0?[1-9]|1[0-2])[-./](0?[1-9]|[12]\d|3[01]).*").all():
        return "date"
    return None


def _paired_name_col(col: str, columns: list[str]) -> str | None:
    """'biz_cd'에 'biz_nm'이 함께 있으면 'biz_nm'을 돌려준다(코드와 이름은 같은 구분이라 하나만 쓴다)."""
    m = re.fullmatch(r"(?i)(.+?)_(cd|code)", col)
    if not m:
        return None
    base = m.group(1).lower()
    return next((c for c in columns if c.lower() in (f"{base}_nm", f"{base}_name")), None)


def profile(df: pd.DataFrame, encoding: str = "utf-8", notes: list[str] | None = None) -> Profile:
    """컬럼 역할(기간·측정값·구분)을 추정한다. 결과는 화면에서 사용자가 고칠 수 있다.
    헤더가 센터 명세서와 맞으면 명세서의 한글명·형식으로 더 정확하게 정한다."""
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    n = len(df)
    warns: list[str] = []
    spec = center_spec.match(list(df.columns), values=" ".join(df.head(50).astype(str).to_numpy().ravel()))
    # 1) 기간 컬럼: 이름 힌트가 있는 컬럼 먼저, 그다음 값 형식으로(파티션 컬럼 pt_year·pt_month는 맨 뒤)
    time_col = kind = month_col = None
    cands = sorted(df.columns, key=lambda c: 2 if PARTITION_COL.match(c) else (0 if TIME_NAME.search(c) else 1))
    for c in cands:
        k = _time_kind(df[c])
        if k:
            time_col, kind = c, k
            break
    if time_col is None:   # 연·월이 나뉜 경우(year + month)
        yc = next((c for c in df.columns if re.fullmatch(r"(?i).*(year|yr|yyyy)", c)), None)
        mc = next((c for c in df.columns if re.fullmatch(r"(?i).*(month|mon|mm)", c)), None)
        if yc and mc and _numeric(df[yc]).between(1900, 2100).all() and _numeric(df[mc]).between(1, 12).all():
            time_col, kind, month_col = yc, "year_month_pair", mc
    if time_col is None:
        warns.append("기간 컬럼(예: 202501, 2025-01-31)을 찾지 못했습니다. 기간이 없는 데이터는 지금 분석할 수 없습니다.")

    cols: list[ColumnInfo] = []
    for c in df.columns:
        s = df[c]
        nu = int(s.nunique(dropna=True))
        sample = ", ".join(map(str, s.dropna().astype(str).unique()[:3]))
        num = _numeric(s)
        is_num = s.notna().sum() > 0 and num.notna().sum() >= 0.98 * s.notna().sum()
        role, note = "dim", ""
        sc = spec.column(c) if spec else None
        pair = _paired_name_col(c, list(df.columns))
        if c in (time_col, month_col):
            role = "time"
        elif PARTITION_COL.match(c):
            role, note = "skip", "파티션 컬럼(기간 컬럼과 같은 정보)"
        elif pair:
            role, note = "skip", f"코드 컬럼('{pair}'와 같은 구분이라 이름 쪽을 사용)"
        elif sc and sc["type"] == "STRING":
            role = "dim"                     # 명세서상 문자형(연령대 '10'·'20'처럼 숫자처럼 보여도 구분값)
            if nu <= 1:
                role, note = "skip", "값이 하나뿐"
            elif not is_num and nu > 2000 and nu > 0.5 * n:
                role, note = "skip", "값이 거의 모두 달라(이름·주소 등) 묶어 보기 어려움"
            elif ID_LIKE.search(c) and nu > 200:
                role, note = "skip", "식별 번호·좌표처럼 보여 묶어 보기 어려움"
        elif is_num and not ID_LIKE.search(c):
            if NON_ADDITIVE.search(c):
                role, note = "skip", "평균·비율·단가처럼 더하면 안 되는 값으로 보여 합산 분석에서 제외"
            elif (num.dropna() % 1 == 0).all() and nu <= 24 and DIM_ORDER_HINT.search(c)                     and not (AMOUNT.search(c) or PEOPLE.search(c) or COUNT.search(c)):
                role, note = ("skip", "값이 하나뿐") if nu <= 1 else ("dim", "")  # 시간·연령대 코드처럼 숫자지만 구분값
            else:
                role = "measure"
        elif nu <= 1:
            role, note = "skip", "값이 하나뿐"
        elif not is_num and nu > 2000 and nu > 0.5 * n:
            role, note = "skip", "값이 거의 모두 달라(이름·주소 등) 묶어 보기 어려움"
        label = sc["ko"] if sc and sc.get("ko") else korean_label(c)
        cols.append(ColumnInfo(c, label, role, "숫자" if is_num else "문자", nu, sample, note))
    dims = [c for c in cols if c.role == "dim"]
    if len(dims) > MAX_DIMS:   # 구분값이 너무 많으면 값 종류가 적은 순으로 남긴다
        keep = {c.name for c in sorted(dims, key=lambda c: c.n_unique)[:MAX_DIMS]}
        for c in dims:
            if c.name not in keep:
                c.role, c.note = "skip", f"구분 컬럼이 많아 값 종류가 적은 {MAX_DIMS}개만 사용"
    if not [c for c in cols if c.role == "measure"]:
        warns.append("합산할 숫자 컬럼(측정값)을 찾지 못했습니다. 행 수(건수)를 측정값으로 씁니다.")
    info = list(notes or [])
    if spec:
        info.append(f"센터 데이터 명세서({center_spec.version()})의 「{spec.spec['id']} {spec.title}」와 컬럼이 일치합니다"
                    f"({spec.score:.0%}). 한글 컬럼명·단위를 명세서에서 가져왔습니다"
                    + (". 반출 불가 데이터라 결과는 분석·시각화 등 가공 형태로만 반출 신청할 수 있습니다." if spec.restricted else "."))
    return Profile(df, encoding, cols, time_col, kind, month_col, warns, info, spec)


def default_title(p: Profile, filename: str) -> str:
    """데이터 이름 기본값: 명세서와 맞으면 명세서 데이터명, 아니면 파일 이름."""
    if p.spec is not None:
        return re.sub(r"_v\d+$", "", p.spec.title).strip()
    return re.sub(r"[_\-]+", " ", re.sub(r"\.csv$", "", filename, flags=re.I)).strip()[:30]


def default_measure(p: Profile) -> str | None:
    """합산 측정값 기본값: 금액보다 건수·인원(10 미만 점검이 가능)을 먼저 고른다."""
    ms = [c.name for c in p.by_role("measure")]
    for pat in (COUNT, PEOPLE, AMOUNT):
        hit = [m for m in ms if pat.search(m) and not re.search(r"(?i)user", m)]
        if hit:
            return hit[0]
    return ms[0] if ms else None


def guess_unit(col: str, p: Profile | None = None) -> str:
    sc = p.spec.column(col) if p is not None and p.spec is not None else None
    if sc and sc.get("unit"):
        return sc["unit"]
    if AMOUNT.search(col):
        return "원"
    if PEOPLE.search(col):
        return "명"
    if COUNT.search(col):
        return "건"
    return ""


def _slug(text: str) -> str:
    s = re.sub(r"[^0-9a-zA-Z]+", "_", text).strip("_").lower()[:24]
    return s or "data"


def to_period(p: Profile) -> tuple[pd.Series, str]:
    """기간 컬럼을 DATE로 바꾼다. (값, 'month'|'day')"""
    s = p.df[p.time_col].astype(str).str.strip()
    if p.time_kind == "yyyymm":
        return pd.to_datetime(s, format="%Y%m", errors="coerce").dt.date, "month"
    if p.time_kind == "yyyy-mm":
        return pd.to_datetime(s, format="%Y-%m", errors="coerce").dt.date, "month"
    if p.time_kind == "yyyymmdd":
        return pd.to_datetime(s, format="%Y%m%d", errors="coerce").dt.date, "day"
    if p.time_kind == "year_month_pair":
        y, m = _numeric(p.df[p.time_col]).astype(int), _numeric(p.df[p.month_col]).astype(int)
        return pd.to_datetime(dict(year=y, month=m, day=1), errors="coerce").dt.date, "month"
    d = pd.to_datetime(s.str.slice(0, 10).str.replace(r"[./]", "-", regex=True), errors="coerce")
    grain = "month" if (d.dropna().dt.day == 1).all() else "day"
    return d.dt.date, grain


WEEKDAYS = {"월", "화", "수", "목", "금", "토", "일", "월요일", "화요일", "수요일", "목요일", "금요일", "토요일", "일요일"}


def holiday_values(values: list[str]) -> list[str]:
    """요일 값과 공휴일 값이 한 컬럼에 함께 있으면 공휴일 값 목록을 돌려준다(없으면 빈 목록)."""
    hol = [v for v in values if "공휴" in v or v.lower() in ("holiday", "hol")]
    has_week = any(v in WEEKDAYS or v.lower()[:3] in ("mon", "tue", "wed", "thu", "fri", "sat", "sun") for v in values)
    return hol if hol and has_week else []


def holiday_columns(p: "Profile") -> list[str]:
    return [c.name for c in p.by_role("dim")
            if holiday_values(p.df[c.name].dropna().astype(str).str.strip().unique().tolist()[:MAX_VALUES_LISTED])]


@dataclass
class Imported:
    dataset: Dataset
    table: pd.DataFrame       # 분석용으로 정리한 표(_period DATE + 구분 + 측정값)
    summary: dict

    @property
    def dataset_latest_year(self) -> int:
        return int(max(self.table["_period"]).year) if len(self.table) else 2025


def build(p: Profile, title: str, measure: str | None, unit: str, labels: dict[str, str] | None = None,
          source_class: str = CENTER_RESTRICTED, key: str | None = None, exclude_holiday: bool = True) -> Imported:
    """Profile과 사용자가 고친 값으로 분석용 표와 의미 계층을 만든다."""
    if not p.time_col:
        raise ValueError("기간 컬럼이 없어 분석할 수 없습니다.")
    labels = labels or {}
    period, grain = to_period(p)
    t = pd.DataFrame({"_period": period})
    bad = int(t["_period"].isna().sum())
    dims: dict[str, Dimension] = {}
    for c in p.by_role("dim"):
        if c.name.casefold() in RESERVED_DIMENSIONS:
            raise ValueError(f"구분 컬럼 '{c.name}'은 분석 내부 이름과 겹칩니다. 원본 컬럼명을 바꾸거나 '쓰지 않음'으로 설정하세요.")
        vals = p.df[c.name].astype(str).str.strip().where(p.df[c.name].notna(), "미상")
        t[c.name] = vals
        uniq = sorted(vals.unique().tolist())
        dims[c.name] = Dimension(c.name, labels.get(c.name, c.label), uniq if len(uniq) <= MAX_VALUES_LISTED else [])
    if measure:
        m_label = labels.get(measure, korean_label(measure))
        t["_value"] = _numeric(p.df[measure])
    else:
        m_label, unit = "행 수", unit or "건"
        t["_value"] = 1.0
    t = t.dropna(subset=["_period"])
    if t.empty:
        raise ValueError("분석할 수 있는 날짜가 없습니다. 기간 컬럼에 실제 존재하는 날짜가 있는지 확인하세요.")
    key = key or "u_" + _slug(title if re.search(r"[A-Za-z0-9]", title) else (measure or "data"))
    caveats = [f"사용자가 가져온 파일입니다(인코딩 {p.encoding}, {len(p.df):,}행). 원본의 집계 기준·출처는 파일 제공처의 설명을 따릅니다.",
               f"측정값 '{m_label}'을 모두 더해 집계합니다. 평균·비율 컬럼은 더하면 틀리므로 분석에서 뺐습니다."]
    others = [labels.get(c.name, c.label) for c in p.by_role("measure") if c.name != measure]
    if others:   # 질문에 다른 측정값(예: 금액)을 써도 이 값으로 답하므로 미리 알린다
        caveats[1] += (f" 질문에 {', '.join(others[:3])}을(를) 써도 '{m_label}'으로 답합니다. "
                       "다른 값을 보려면 '내 데이터 분석'에서 측정값을 바꿔 다시 준비하세요.")
    skipped = [c for c in p.columns if c.role == "skip" and "더하면" in c.note]
    if skipped:
        caveats.append("합산에서 제외한 컬럼: " + ", ".join(f"{c.label}({c.name})" for c in skipped[:6]))
    if bad:
        caveats.append(f"기간 값을 읽지 못한 {bad:,}행은 제외했습니다.")
    if measure and re.search(r"(?i)user_?cnt|users|이용자", measure + m_label) and dims:
        caveats.append(f"'{m_label}'를 여러 구분(업종·지역 등)에 걸쳐 더하면 같은 사람이 여러 번 셀 수 있습니다. "
                       "전체 이용자 규모보다는 구분끼리 비교하는 용도로 보세요.")
    if p.spec is not None:
        sp = p.spec
        caveats.insert(0, f"센터 데이터 명세서의 「{sp.spec['id']} {sp.title}」({sp.spec.get('provider', '')}) 형식입니다. "
                          + ("반출 불가 데이터라 결과는 반출 신청·심사를 거쳐야 밖으로 가져갈 수 있습니다." if sp.restricted
                             else "반출 가능 데이터입니다(센터 반출 신청 필요)."))
    na_cols = [c.label for c in p.by_role("dim") if p.df[c.name].isna().any()]
    if na_cols:
        caveats.append(f"{', '.join(na_cols[:4])}의 빈 값(NA)은 '미상'으로 묶었습니다.")
    # 공식 Q&A Q07: 공휴일이 요일 집계에도 중복 포함된 데이터가 있다 → 합산 시 이중 계산 방지
    default_exclude: dict[str, list[str]] = {}
    for c, d in dims.items():
        hol = holiday_values(d.values)
        if not hol:
            continue
        if exclude_holiday:
            default_exclude[c] = hol
            caveats.append(f"'{d.label}'의 {', '.join(hol)} 행은 요일 행과 겹친다고 보고 합계에서 기본으로 뺐습니다. "
                           f"공휴일만 보려면 질문에 '{hol[0]}'을 넣으세요.")
        else:
            caveats.append(f"'{d.label}'에 공휴일과 요일이 함께 있습니다. 공휴일이 요일 집계에도 들어 있으면 "
                           "전체 합계가 이중 계산됩니다.")
    months = sorted({(d.year, d.month) for d in t["_period"]})
    if grain == "month" and months:
        full = pd.period_range(f"{months[0][0]}-{months[0][1]:02d}", f"{months[-1][0]}-{months[-1][1]:02d}", freq="M")
        missing = [str(x) for x in full if (x.year, x.month) not in set(months)]
        if missing:
            caveats.append(f"중간에 빠진 달이 있습니다: {', '.join(missing[:6])}{' 외' if len(missing) > 6 else ''}. 추이 해석에 주의하세요.")
    # 제목 낱말을 데이터 선택 키워드로 쓴다. '제주'·'현황'처럼 모든 질문에 흔한 말은 빼서 다른 데이터 질문을 가로채지 않게 한다.
    words = [w for w in re.split(r"[\s_()·,]+", title) if len(w) >= 2 and w not in TITLE_STOP]
    words = [title] + words
    ds = Dataset(
        key=key, table=key, title=title, hub_id=0,
        description=f"사용자가 가져온 데이터({', '.join(d.label for d in dims.values()) or '구분 없음'}별 {m_label})",
        time_column="_period", time_grain=grain, measure="_value", measure_label=m_label, unit=unit,
        dimensions=dims, keywords=list(dict.fromkeys(words + [m_label, "내 데이터", "가져온 데이터", "올린 데이터"])),
        caveats=caveats, provider="사용자 제공 파일", source_class=source_class, default_exclude=default_exclude)
    summary = {"rows": len(t), "period": (str(min(t["_period"])), str(max(t["_period"]))) if len(t) else None,
               "grain": grain, "dims": len(dims), "excluded_rows": bad}
    # 재현 스크립트가 같은 설정으로 다시 만들 수 있게 가져오기 설정을 남긴다(파일 내용은 남기지 않음)
    summary["build_args"] = {"title": title, "measure": measure, "unit": unit, "labels": labels,
                             "roles": {c.name: c.role for c in p.columns}, "source_class": source_class,
                             "key": key, "exclude_holiday": exclude_holiday}
    return Imported(ds, t, summary)


def example_questions(ds: Dataset, latest_year: int) -> list[str]:
    """가져온 데이터에 바로 쓸 수 있는 예시 질문(규칙 해석기로 풀리도록 데이터 제목·라벨을 넣는다)."""
    name = ds.title
    out = [f"{name} 월별 추이"]
    dims = list(ds.dimensions.values())
    if dims:
        out.append(f"{latest_year}년 {name} {dims[0].label}별 비중")
        out.append(f"{latest_year}년 {name} {dims[0].label}별 순위 상위 5")
    out.append(f"{latest_year}년 {name} 작년보다 늘었어?")
    if len(dims) > 1 and dims[1].values:
        out.append(f"{name} {dims[1].values[0]} 추이")
    return out


def register(imp: Imported) -> None:
    """의미 계층에 등록한다. 규칙 해석기·AI 계획기·화면이 같은 사전을 쓰므로 바로 질문할 수 있다."""
    from . import semantic
    semantic.DATASETS[imp.dataset.key] = imp.dataset


def unregister(key: str) -> None:
    from . import semantic
    if key.startswith("u_"):
        semantic.DATASETS.pop(key, None)
