"""필수 데이터 내려받기: python scripts/fetch_data.py [--include-large] [--force]"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jeju_agent.catalog import DEFAULT_DATASETS, LARGE_DATASETS, fetch_dataset  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--include-large", action="store_true", help="약 600MB 정류소 데이터까지 받기")
    ap.add_argument("--force", action="store_true", help="이미 받은 파일도 다시 받기")
    ap.add_argument("--ids", type=int, nargs="*", help="특정 데이터 ID만 받기")
    a = ap.parse_args()
    ids = a.ids or list(DEFAULT_DATASETS) + (list(LARGE_DATASETS) if a.include_large else [])
    raw = ROOT / "data" / "raw"
    for i in ids:
        try:
            m = fetch_dataset(i, raw, force=a.force)
            print(f"[OK] {i} {m['title']} ({m['startDate']}~{m['endDate']}) files={len(m['files'])}")
        except Exception as e:  # 일부 실패해도 나머지는 진행
            print(f"[FAIL] {i}: {e}")


if __name__ == "__main__":
    main()
