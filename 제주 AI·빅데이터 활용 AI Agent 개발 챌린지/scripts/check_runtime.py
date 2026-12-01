"""설치 후 오프라인 실행 점검: python scripts/check_runtime.py [--json 경로]

외부 API를 호출하거나 키·질문·업로드 내용을 출력하지 않는다.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, help="점검 요약 저장 위치(선택)")
    parser.add_argument("--db", type=Path, default=ROOT / "data" / "jeju.duckdb")
    args = parser.parse_args()
    rows = []

    def record(name, ok, detail):
        rows.append({"항목": name, "통과": bool(ok), "내용": detail})
        print(f"{'통과' if ok else '실패'} · {name}: {detail}")

    record("Python", sys.version_info >= (3, 10), ".".join(map(str, sys.version_info[:3])))
    for package in ("duckdb", "pandas", "plotly", "requests", "streamlit", "jsonschema"):
        try:
            version = importlib.metadata.version(package)
            record(package, True, version)
        except importlib.metadata.PackageNotFoundError:
            record(package, False, "설치되지 않음: python -m pip install -r requirements.txt")
    record("분석 DB", args.db.is_file(), "있음" if args.db.is_file() else "없음: python scripts/setup_data.py")
    if all(row["통과"] for row in rows):
        from jeju_agent.agent import JejuAgent
        from jeju_agent.llm import LLM, LLMConfig
        from jeju_agent.query import Engine
        from jeju_agent.semantic import DATASETS

        engine = None
        try:
            engine = Engine(args.db)
            for key, dataset in DATASETS.items():
                lo, hi = engine.coverage(key)
                record(f"데이터 {key}", lo is not None and hi is not None, f"{lo} ~ {hi}")
            agent = JejuAgent(engine, LLM(LLMConfig(backend="none")))
            cases = [("소비 비교", "2025년 상반기 내국인 관광객과 외국인 카드 소비 전년 대비", "card"),
                     ("방문 추이", "와이파이 방문 형태별 이용자 추이", "wifi"),
                     ("교통 추이", "청소년 버스 승차 추이", "bus"),
                     ("노선 추이", "202번 버스 이용 추이", "bus_route"),
                     ("외식 순위", "2024년 메뉴별 외식업 매출 상위 10개", "menu")]
            for title, question, expected in cases:
                started = time.perf_counter()
                response = agent.ask(question)
                ok = (not response.error and response.steps and
                      response.steps[0].result.dataset.key == expected and
                      all(not step.result.df.empty for step in response.steps))
                record(title, ok, f"{time.perf_counter() - started:.2f}초 · 결과표 {len(response.steps)}개")
            cfg = LLMConfig()
            detail = f"{cfg.backend} · {cfg.model} (연결·과금 호출은 하지 않음)"
            if cfg.backend == "openai":
                detail += " · 키 설정됨" if cfg.api_key else " · 키 없음, 규칙 기반으로 대체"
            record("AI 설정 참고", True, detail)
        except Exception as exc:
            record("분석 실행", False, f"{type(exc).__name__}: 매뉴얼의 설치·DB 준비 절차를 확인하세요")
        finally:
            if engine is not None:
                engine.close()
    report = {"종류": "오프라인 기능 점검(센터 실기기·화면 시각 검증·대회 규정 검토는 별도)",
              "통과": all(row["통과"] for row in rows), "점검": rows}
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if report["통과"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
