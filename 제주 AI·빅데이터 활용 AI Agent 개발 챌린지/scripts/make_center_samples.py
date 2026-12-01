"""센터 CSV 형식을 흉내 낸 합성 예시 파일 만들기: python scripts/make_center_samples.py

- 공통 형식: 공식 Q&A 정정(2026-11-09) — UTF-8 BOM 없음, 모든 값 따옴표, 파티션 컬럼 없음.
- 요일별 컬럼은 명세서 v13 기반(실제 머리글 후속 문의는 아직 미답변).
- 읍면동 컬럼은 11-09 운영진이 공개한 실제 14개 머리글을 사용한다. 값은 모두 합성이다.
- 값은 무작위다. 어떤 실제 현황도 나타내지 않는다. 공휴일 행은 요일 행과 중복 집계된다(공식 Q&A 11-02)는 점을 흉내 냈다.
결과: samples/center_format/card_week_v02_YYYYMM.csv (4개월)
"""
from __future__ import annotations

import csv
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "samples" / "center_format"
COLS = ["base_year_month", "dstrct_se", "bjd", "biz_cd", "biz_nm", "user_type", "tour_type",
        "week", "age", "sex", "user_cnt", "use_cnt", "use_amt"]
AREA_COLS = ["base_year_month", "dstrct_se", "city", "area_type", "bjd", "biz_cd", "biz_nm", "user_type",
             "tour_type", "age", "sex", "user_cnt", "use_cnt", "use_amt"]
BJD = [("제주시 중부(서)", "노형동"), ("제주시 중부(동)", "일도이동"), ("서귀포시 서부", "대정읍"), ("서귀포시 동부", "성산읍")]
BIZ = [("I56111", "한식 음식점업"), ("G47122", "체인화 편의점"), ("I56221", "커피 전문점")]
USERS = [("제주도민", "도민"), ("내국인", "개별"), ("내국인", "단체"), ("중국", "NA")]
WEEK = ["월요일", "화요일", "수요일", "목요일", "금요일", "토요일", "일요일"]
MONTHS = ["202412", "202501", "202502", "202503"]


def main() -> None:
    rnd = random.Random(20261108)
    OUT.mkdir(parents=True, exist_ok=True)
    for ym in MONTHS:
        rows = []
        for dstrct, bjd in BJD:
            for biz_cd, biz_nm in BIZ:
                for user, tour in USERS:
                    for age in ("30", "60"):
                        for sex in ("남성", "여성"):
                            base = rnd.randint(5, 60) * (3 if user == "제주도민" else 1)
                            week_rows = []
                            for w in WEEK:
                                cnt = max(1, int(base * rnd.uniform(0.6, 1.4)))
                                week_rows.append((w, cnt))
                            # 공휴일: 해당 요일 행에도 이미 들어 있는 값의 일부(중복 집계)
                            week_rows.append(("공휴일", max(1, int(week_rows[0][1] * rnd.uniform(0.2, 0.5)))))
                            for w, cnt in week_rows:
                                users = max(1, int(cnt * rnd.uniform(0.7, 0.95)))
                                amt = cnt * rnd.randint(8, 30) * 1000
                                rows.append([ym, dstrct, bjd, biz_cd, biz_nm, user, tour, w, age, sex,
                                             users, cnt, amt])
        f = OUT / f"card_week_v02_{ym}.csv"
        with f.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh, quoting=csv.QUOTE_ALL, lineterminator="\n")
            writer.writerow(COLS)
            writer.writerows(rows)
        print(f"만듦: {f.relative_to(ROOT)} ({len(rows):,}행)")
    area_rows = []
    for dstrct, bjd in BJD:
        for biz_cd, biz_nm in BIZ:
            for user, tour in USERS:
                area_rows.append(["202501", dstrct, "제주시" if dstrct.startswith("제주시") else "서귀포시",
                                  "합성지역유형", bjd, biz_cd, biz_nm, user, tour, "30", "여성", 20, 30, 300000])
    target = OUT / "card_area_v02_202501.csv"
    with target.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, quoting=csv.QUOTE_ALL, lineterminator="\n")
        writer.writerow(AREA_COLS)
        writer.writerows(area_rows)
    print(f"만듦: {target.relative_to(ROOT)} ({len(area_rows):,}행, 실제 머리글·합성 값)")


if __name__ == "__main__":
    main()
