"""결과 설명서(docs/findings.md)의 핵심 수치를 데이터에서 다시 계산해 대조: python scripts/reproduce_findings.py

문서에 적은 숫자가 실제 분석 엔진·데이터와 일치하는지 확인한다(결과 신뢰성·재현성).
분석용 DB(data/jeju.duckdb)가 필요하다. 없으면 python scripts/setup_data.py 를 먼저 실행한다.
모두 일치하면 종료 코드 0, 하나라도 다르면 1.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from jeju_agent import facts as F  # noqa: E402
from jeju_agent.briefing import cross_checks, run_briefing  # noqa: E402
from jeju_agent.query import Engine, QuerySpec  # noqa: E402
from jeju_agent.semantic import FOREIGN  # noqa: E402

H1 = dict(start="2025-01", end="2025-06")


def pct_of(df, col, name):
    r = df[df[col] == name]
    return round(float(r["change_pct"].iloc[0]), 1) if not r.empty else None


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    db = ROOT / "data" / "jeju.duckdb"
    if not db.exists():
        sys.exit("분석용 DB가 없습니다. 먼저 python scripts/setup_data.py 를 실행하세요.")
    e = Engine(db)
    checks: list[tuple[str, object, object]] = []

    # 발견 ①: 이용자 유형별 카드 소비(2025년 1~6월, 작년 같은 기간 대비)
    r = e.run(QuerySpec("card", "compare_yoy", segment_dim="user_type",
                        segments={"제주도민": ["제주도민"], "법인": ["법인"], "내국인 관광객": ["내국인"], "외국인": FOREIGN}, **H1))
    for name, want in [("제주도민", -6.6), ("법인", -4.2), ("내국인 관광객", -22.3), ("외국인", 2.2)]:
        checks.append((f"카드 {name} 증감률(%)", want, pct_of(r.df, "segment", name)))
    row = r.df[r.df["segment"] == "내국인 관광객"].iloc[0]
    checks.append(("카드 내국인 관광객 2025년 1~6월", "1,926억 원", F.fmt(row["cur"], "백만원")))
    checks.append(("카드 내국인 관광객 작년 같은 기간", "2,480억 원", F.fmt(row["prev"], "백만원")))

    r = e.run(QuerySpec("card", "compare_yoy", group_by=["user_type"], filters={"user_type": FOREIGN}, **H1))
    for name, want in [("동남아", 22.9), ("기타외국", 14.5), ("중국", -23.2), ("일본", -18.7)]:
        checks.append((f"카드 {name} 증감률(%)", want, pct_of(r.df, "user_type", name)))

    r = e.run(QuerySpec("card", "compare_yoy", group_by=["time_type"], filters={"user_type": ["내국인"]}, **H1))
    checks.append(("내국인 관광객 가장 크게 준 시간대", "오전 -27.7", f"{r.df.loc[r.df['change_pct'].idxmin(), 'time_type']} "
                   f"{r.df['change_pct'].min():.1f}"))
    checks.append(("내국인 관광객 시간대별 감소 범위", "-21~-28%",
                   f"{r.df['change_pct'].max():.0f}~{r.df['change_pct'].min():.0f}%"))

    for label, flt, want_low, want_up in [("내국인 관광객", {"user_type": ["내국인"]}, "20대 -28.2", "없음"),
                                          ("이용자 전체", {}, "20대 -20.8", "70대 이상 +3.1")]:
        r = e.run(QuerySpec("card", "compare_yoy", group_by=["age_range"], filters=flt, **H1))
        known = r.df[(r.df["age_range"] != "알수없음") & r.df["change_pct"].notna()]
        low = known.loc[known["change_pct"].idxmin()]
        ups = ", ".join(f"{a} {v:+.1f}" for a, v in zip(known["age_range"], known["change_pct"]) if v > 0) or "없음"
        checks.append((f"{label} 가장 크게 준 연령대", want_low, f"{low['age_range']} {low['change_pct']:.1f}"))
        checks.append((f"{label} 늘어난 연령대", want_up, ups))

    # 발견 ②: 와이파이 방문 형태(2025년 1~6월)
    r = e.run(QuerySpec("wifi", "compare_yoy", group_by=["visit_type"], **H1))
    for name, want in [("관광", 36.5), ("거주", 30.6), ("기타", 35.4)]:
        checks.append((f"와이파이 {name} 증감률(%)", want, pct_of(r.df, "visit_type", name)))
    checks.append(("교차 검증 경고 발생", True, any("엇갈립니다" in n for n in cross_checks(run_briefing(e)))))

    # 발견 ③: 청소년 버스 승차 월별 인원과 구조 변화
    r = e.run(QuerySpec("bus", "trend", filters={"user_type": ["청소년"]}))
    s = r.df.set_index("period")["value"]
    for m, want in [("2025-06", 176745), ("2025-07", 188944), ("2025-08", 76679), ("2025-09", 49949)]:
        checks.append((f"청소년 버스 승차 {m}(명)", want, int(s.get(m, -1))))
    checks.append(("청소년 버스 구조 변화 시점", "2025-08", next((p for _, p, _ in F.break_points(r)), None)))

    ok = 0
    print(f"{'항목':<28} {'문서':>14} {'다시 계산':>14}  결과")
    for name, want, got in checks:
        same = want == got
        ok += same
        print(f"{name:<28} {str(want):>14} {str(got):>14}  {'일치' if same else '불일치'}")
    print(f"\n{ok}/{len(checks)}개 일치")
    sys.exit(0 if ok == len(checks) else 1)


if __name__ == "__main__":
    main()
