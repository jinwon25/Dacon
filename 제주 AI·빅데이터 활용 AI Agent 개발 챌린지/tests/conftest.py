"""원본 데이터 없이 돌아가는 합성 DB 픽스처."""
import datetime as dt
import os
import sys
from pathlib import Path

import duckdb
import pytest

os.environ.setdefault("JEJU_SKIP_DOTENV", "1")      # 개발자 PC의 .env가 테스트 결과를 바꾸지 않게
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from jeju_agent.query import Engine  # noqa: E402


def _months(y0, y1, last_month=12):
    for y in range(y0, y1 + 1):
        for m in range(1, 13):
            if y == y1 and m > last_month:
                return
            yield dt.date(y, m, 1)


@pytest.fixture(scope="session")
def db_path(tmp_path_factory):
    p = tmp_path_factory.mktemp("db") / "test.duckdb"
    con = duckdb.connect(str(p))
    con.execute("CREATE TABLE card_spend (ym DATE, time_type VARCHAR, user_type VARCHAR, age_range VARCHAR, amount DOUBLE)")
    rows = []
    for d in _months(2023, 2025, last_month=6):
        for ut, base in [("제주도민", 1000), ("내국인", 800), ("중국", 50), ("일본", 10), ("동남아", 20), ("기타외국", 40), ("법인", 500)]:
            v = base * (0.8 if (ut == "내국인" and d.year == 2025) else 1.0) * (1.2 if (ut == "동남아" and d.year == 2025) else 1.0)
            rows.append((d, "오후", ut, "40대", v))
    con.executemany("INSERT INTO card_spend VALUES (?,?,?,?,?)", rows)

    con.execute("CREATE TABLE wifi_users (ym DATE, visit_type VARCHAR, users DOUBLE)")
    con.executemany("INSERT INTO wifi_users VALUES (?,?,?)",
                    [(d, vt, 1000 * (1.3 if d.year == 2025 else 1)) for d in _months(2023, 2025, 9) for vt in ("관광", "거주")])

    con.execute("CREATE TABLE menu_sales (ym DATE, menu VARCHAR, amount DOUBLE)")
    con.executemany("INSERT INTO menu_sales VALUES (?,?,?)", [(d, "구이류", 100.0) for d in _months(2023, 2024)])

    con.execute("CREATE TABLE bus_hourly (date DATE, weekday VARCHAR, hour_band VARCHAR, user_type VARCHAR, riders DOUBLE)")
    rows = []
    d = dt.date(2024, 1, 1)
    wd = "월화수목금토일"
    while d <= dt.date(2025, 10, 26):
        teen = 100 if d < dt.date(2025, 8, 1) else 30   # 무료화 이후 급감(구조 변화)
        rows += [(d, wd[d.weekday()], "07시-09시", "일반", 200.0), (d, wd[d.weekday()], "07시-09시", "청소년", float(teen))]
        d += dt.timedelta(days=1)
    con.executemany("INSERT INTO bus_hourly VALUES (?,?,?,?,?)", rows)

    con.execute("CREATE TABLE bus_route_month (ym DATE, act_type VARCHAR, bus_number VARCHAR, route VARCHAR, user_type VARCHAR, riders DOUBLE)")
    con.executemany("INSERT INTO bus_route_month VALUES (?,?,?,?,?,?)",
                    [(m, "승차", "202-14", "202", "일반", 500.0) for m in _months(2024, 2025, 10)])
    con.execute("CREATE TABLE _coverage (tbl VARCHAR, min_date DATE, max_date DATE)")
    con.execute("INSERT INTO _coverage VALUES ('bus_hourly', '2024-01-01', '2025-10-26'), ('bus_route_month', '2024-01-01', '2025-10-19')")
    con.close()
    return p


@pytest.fixture()
def engine(db_path):
    return Engine(db_path)
