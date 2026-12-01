"""질문 해석 정확도 평가: python scripts/evaluate.py [--llm]

tests/eval_questions.json 의 질문마다 '정답 명세'의 각 항목(데이터·분석 유형·기간·조건 등)을 비교한다.
결과는 docs/eval_report.md 로 저장한다. --llm 을 주면 LLM 계획기도 함께 평가한다(Ollama 실행 필요).
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jeju_agent.agent import JejuAgent  # noqa: E402
from jeju_agent.llm import LLM, LLMConfig  # noqa: E402
from jeju_agent.query import Engine, QuerySpec  # noqa: E402
from jeju_agent.rules import parse  # noqa: E402

FIELDS = ["dataset", "analysis", "start", "end", "group_by", "filters", "segment_dim", "time_grain", "top_n"]


def compare(spec: QuerySpec, gold: dict) -> dict:
    out = {}
    for f in FIELDS:
        if f not in gold:
            continue
        got, exp = getattr(spec, f), gold[f]
        if f in ("start", "end") and got:
            got = str(got)[:7]
        if f == "group_by":
            ok = set(exp) <= set(got)
        elif f == "filters":
            ok = all(set(v) == set(got.get(k, [])) or set(v) == set(spec.segments and sum(spec.segments.values(), []) or [])
                     for k, v in exp.items())
        else:
            ok = got == exp
        out[f] = ok
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", action="store_true")
    a = ap.parse_args()
    sets = {"개발셋(규칙 튜닝에 사용)": "eval_questions.json", "홀드아웃(튜닝에 미사용)": "eval_holdout.json"}
    planners = {"rules": lambda q: parse(q, 2025).spec}
    if a.llm:
        agent = JejuAgent(Engine(ROOT / "data" / "jeju.duckdb"), LLM(LLMConfig()))
        if agent.llm_ok:
            planners["llm"] = lambda q: agent._plan_llm(q)[0][0]
        else:
            print("LLM 사용 불가:", agent.llm_status)

    lines = ["# 질문 해석 평가 결과", "", f"- 실행 시각: {time.strftime('%Y-%m-%d %H:%M')}",
             "- 채점: 질문마다 정답 명세의 항목(데이터·분석 유형·기간·조건·나눔 기준 등)을 비교", ""]
    for set_name, fname in sets.items():
        gold = json.loads((ROOT / "tests" / fname).read_text(encoding="utf-8"))
        lines += [f"## {set_name} — {len(gold)}문항", ""]
        _evaluate(gold, planners, lines)
    out = ROOT / "docs" / "eval_report.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


def _evaluate(gold, planners, lines):
    for name, plan in planners.items():
        full, field_ok, field_n, fails, t0 = 0, 0, 0, [], time.time()
        for g in gold:
            try:
                res = compare(plan(g["q"]), g)
            except Exception as e:
                res = {f: False for f in FIELDS if f in g}
                res["error"] = str(e)[:60]
            oks = [v for k, v in res.items() if k != "error"]
            field_ok += sum(oks)
            field_n += len(oks)
            if all(oks):
                full += 1
            else:
                fails.append((g["q"], [k for k, v in res.items() if v is False]))
        el = time.time() - t0
        planner_title = "규칙 기반" if name == "rules" else "로컬 모델"
        lines += [f"### {planner_title}", "",
                  f"- 질문 단위 완전 일치: **{full}/{len(gold)} ({full / len(gold) * 100:.0f}%)**",
                  f"- 항목 단위 정확도: {field_ok}/{field_n} ({field_ok / field_n * 100:.0f}%)",
                  f"- 평균 처리 시간: {el / len(gold) * 1000:.0f}ms/질문", ""]
        if fails:
            lines += ["| 틀린 질문 | 틀린 항목 |", "|---|---|"] + [f"| {q} | {', '.join(f)} |" for q, f in fails] + [""]


if __name__ == "__main__":
    main()
