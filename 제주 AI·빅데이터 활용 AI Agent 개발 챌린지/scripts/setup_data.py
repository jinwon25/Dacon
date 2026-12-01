"""데이터 내려받기 + 분석 DB 만들기를 한 번에: python scripts/setup_data.py [--rebuild]

제출 zip처럼 분석용 DB(data/jeju.duckdb)가 이미 들어 있으면 내려받기를 건너뛴다(인터넷 없이 바로 실행).
최신 데이터로 다시 만들려면 --rebuild 를 붙인다.
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jeju_agent.build_db import DB_PATH, build  # noqa: E402
from jeju_agent.catalog import DEFAULT_DATASETS, fetch_dataset  # noqa: E402


def main() -> None:
    if DB_PATH.exists() and "--rebuild" not in sys.argv:
        print(f"분석용 DB가 이미 있습니다: {DB_PATH} ({DB_PATH.stat().st_size / 1e6:.1f}MB)")
        print("내려받기를 건너뜁니다. 최신 데이터로 다시 만들려면: python scripts/setup_data.py --rebuild")
        return
    raw = ROOT / "data" / "raw"
    print("1/2 제주데이터허브에서 필수 데이터를 내려받습니다(처음 한 번, 약 500MB).")
    for i, name in DEFAULT_DATASETS.items():
        t = time.time()
        try:
            fetch_dataset(i, raw)
            if not any((raw / str(i)).glob("*.csv")):
                raise FileNotFoundError("제공처에서 내려받을 수 있는 CSV가 없습니다.")
            print(f"  [완료] {name} ({time.time() - t:.0f}초)")
        except Exception as e:
            print(f"  [실패] {name}: {e}")
            if not any((raw / str(i)).glob("*.csv")):
                print("  인터넷 연결을 확인하거나, 센터에서 받은 CSV를 data/raw/<데이터ID>/ 에 넣고 다시 실행하세요.")
                sys.exit(1)
    print("2/2 분석용 DB를 만듭니다(약 1분).")
    stats = build()
    print(f"  [완료] {DB_PATH} {stats}")


if __name__ == "__main__":
    main()
