"""원본 CSV를 정제해 분석용 DuckDB 파일(data/jeju.duckdb)을 만든다.

정제 내용
- 컬럼명을 의미 계층(semantic.py)의 이름으로 통일
- 연월(ym)을 DATE(해당 월 1일)로, 일자(date)를 DATE로 변환
- 와이파이 방문형태의 'NULL' 문자열을 '미상'으로 변경
- 노선별 버스 데이터(약 1,400만 행)는 월·노선·구분·이용자유형 단위로 합산
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
DB_PATH = ROOT / "data" / "jeju.duckdb"


def _csv(hub_id: int, pattern: str = "*.csv") -> str:
    files = glob.glob(str(RAW / str(hub_id) / pattern))
    if not files:
        raise FileNotFoundError(f"data/raw/{hub_id} 에 CSV가 없습니다. scripts/fetch_data.py 를 먼저 실행하세요.")
    return files[0].replace("\\", "/")


def _detect_encoding(path: str) -> str:
    head = open(path, "rb").read(200_000)
    try:
        head.decode("utf-8")
        return "utf-8"
    except UnicodeDecodeError:
        return "cp949"


def _read(path: str) -> str:
    enc = _detect_encoding(path)
    return f"read_csv('{path}', header=true, encoding='{enc}', sample_size=-1)"


YM = "make_date(CAST(base_year_month // 100 AS INT), CAST(base_year_month % 100 AS INT), 1)"


def build(db_path: Path = DB_PATH, include_route: bool = True) -> dict:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = db_path.with_suffix(".building")
    tmp.unlink(missing_ok=True)
    con = duckdb.connect(str(tmp))
    stats = {}

    con.execute(f"""
        CREATE TABLE card_spend AS
        SELECT {YM} AS ym, time_type, user_type, age_range,
               CAST(use_amout_by_million AS DOUBLE) AS amount
        FROM {_read(_csv(502))}""")
    con.execute(f"""
        CREATE TABLE wifi_users AS
        SELECT {YM} AS ym,
               CASE WHEN visit_type IS NULL OR visit_type = 'NULL' THEN '미상' ELSE visit_type END AS visit_type,
               CAST(user_count AS DOUBLE) AS users
        FROM {_read(_csv(1049))}""")
    con.execute(f"""
        CREATE TABLE menu_sales AS
        SELECT {YM} AS ym, menu_name AS menu, CAST(sale_amount_by_million AS DOUBLE) AS amount
        FROM {_read(_csv(495))}""")
    con.execute(f"""
        CREATE TABLE bus_hourly AS
        SELECT strptime(CAST(base_date AS VARCHAR), '%Y%m%d')::DATE AS date,
               day_of_week AS weekday, base_hour AS hour_band, user_type,
               CAST(user_count AS DOUBLE) AS riders
        FROM {_read(_csv(512))}""")
    if include_route:
        con.execute(f"""
            CREATE TABLE bus_route_month AS
            SELECT date_trunc('month', strptime(CAST(base_date AS VARCHAR), '%Y%m%d'))::DATE AS ym,
                   act_type, trim(bus_number) AS bus_number,
                   split_part(trim(bus_number), '-', 1) AS route, user_type,
                   SUM(user_count)::DOUBLE AS riders
            FROM {_read(_csv(561))}
            GROUP BY ALL""")

    # 원본의 실제 최종 일자(월 단위 표에서 마지막 월이 일부만 포함됐는지 판단하는 데 사용)
    con.execute("CREATE TABLE _coverage (tbl VARCHAR, min_date DATE, max_date DATE)")
    con.execute("INSERT INTO _coverage SELECT 'bus_hourly', min(date), max(date) FROM bus_hourly")
    if include_route:
        con.execute(f"""INSERT INTO _coverage
            SELECT 'bus_route_month', min(d), max(d) FROM (
              SELECT strptime(CAST(base_date AS VARCHAR), '%Y%m%d')::DATE d FROM {_read(_csv(561))})""")

    for (t,) in con.execute("SELECT table_name FROM information_schema.tables WHERE table_name NOT LIKE '\\_%' ESCAPE '\\'").fetchall():
        stats[t] = con.execute(f"SELECT count(*) FROM {t}").fetchone()[0]

    # 데이터 출처 메타정보를 DB 안에도 남겨 재현성을 높인다.
    metas = []
    for m in glob.glob(str(RAW / "*" / "meta.json")):
        metas.append(json.loads(Path(m).read_text(encoding="utf-8")))
    con.execute("CREATE TABLE _sources (meta JSON)")
    for m in metas:
        con.execute("INSERT INTO _sources VALUES (?)", [json.dumps(m, ensure_ascii=False)])
    con.close()
    db_path.unlink(missing_ok=True)
    tmp.replace(db_path)
    return stats


if __name__ == "__main__":
    print(build())
