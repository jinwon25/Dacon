"""Agent가 실제로 쓰는 Prompt를 코드에서 그대로 뽑아 문서로: python scripts/export_prompts.py

대회 제출물(실행 소스 코드)의 'Prompt' 항목. 코드에서 직접 만들어 문서와 코드가 어긋나지 않게 한다.
결과: docs/prompts.md
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from jeju_agent.agent import NARRATE_SYSTEM, PLAN_SYSTEM, SMALL_TALK, _spec_dict  # noqa: E402
from jeju_agent.llm import LLMConfig  # noqa: E402
from jeju_agent.llm_plan import PLAN_SCHEMA, examples_text, synonyms_text, uncovered_terms, value_hints  # noqa: E402
from jeju_agent.rules import parse  # noqa: E402
from jeju_agent.semantic import DATASETS, catalog_text  # noqa: E402

LATEST = 2025
EXAMPLE_Q = "할머니 할아버지들 버스 이용 흐름"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    cfg = LLMConfig()
    plan_sys = PLAN_SYSTEM.format(catalog=catalog_text(), synonyms=synonyms_text(), dataset_keys="|".join(DATASETS),
                                  latest=LATEST, prev=LATEST - 1)
    p = parse(EXAMPLE_Q, LATEST)
    user = "\n\n".join([
        "[비슷한 질문 예시]\n" + examples_text(EXAMPLE_Q, 4),
        "[질문에서 찾은 값 후보]\n" + "\n".join(f"- {h}" for h in value_hints(EXAMPLE_Q)),
        "[규칙 해석 초안]\n" + json.dumps(_spec_dict(p.spec), ensure_ascii=False, default=str),
        "[이해하지 못한 단어]\n" + ", ".join(uncovered_terms(EXAMPLE_Q)),
        f"질문: {EXAMPLE_Q}",
    ])
    fence = "```"
    lines = [
        "# Agent Prompt 목록",
        "",
        "`python scripts/export_prompts.py`로 코드(`src/jeju_agent/agent.py`, `llm_plan.py`)에서 자동 생성한 문서입니다. "
        "Agent가 로컬 LLM에 보내는 내용을 그대로 옮겼습니다.",
        "",
        "## 실행 설정",
        "",
        "| 항목 | 값 | 바꾸는 방법 |",
        "|---|---|---|",
        f"| 모델 | `{cfg.model}` | 환경변수 `JEJU_LLM_MODEL` |",
        f"| 온도(temperature) | {cfg.temperature} | 코드 고정(계획 JSON의 일관성) |",
        f"| 문맥 길이(num_ctx) | {cfg.num_ctx} | `JEJU_LLM_NUM_CTX` |",
        f"| 생각 단계(think) | {cfg.think} | `JEJU_LLM_THINK` |",
        "| 출력 형식 | 계획: 생성 요청과 수신 응답을 같은 JSON 스키마로 검증(아래), 설명: 자유 문장 | — |",
        "",
        "LLM은 모든 질문에 쓰이지 않습니다. 규칙 해석기가 데이터 단서를 못 찾았거나(약함 포함), 이해하지 못한 단어가 남은 질문만 계획을 맡고, "
        "설명 문장은 결과가 나온 뒤 한 번 씁니다.",
        "",
        "## 1. 계획 Prompt (시스템)",
        "",
        "질문을 분석 명세(JSON)로 바꿉니다. SQL은 쓰지 않습니다. 질문과 무관하게 고정되어 Ollama가 앞부분 계산을 재사용합니다.",
        "",
        fence + "text", plan_sys.strip(), fence,
        "",
        "## 2. 계획 Prompt (사용자 메시지 예시)",
        "",
        f"질문마다 바뀌는 정보만 여기에 담습니다. 아래는 \"{EXAMPLE_Q}\"를 물었을 때 실제로 만들어지는 메시지입니다. "
        "실행 오류가 나면 끝에 `[이전 시도 오류 — 고쳐서 다시 작성]`과 오류 문구를 붙여 한 번 다시 요청합니다.",
        "",
        fence + "text", user, fence,
        "",
        "## 3. 계획 출력 스키마",
        "",
        "Ollama의 구조화 출력(`format`)으로 전달해, 이 형식과 허용 값으로만 출력하게 합니다.",
        "아래는 탑재 데이터 기준 예시입니다. 실제 요청의 dataset enum은 현재 세션의 업로드와 외부 전송 정책을 반영해 "
        "`plan_schema(usable)`로 생성합니다. 다른 이용자의 데이터는 후보에 들어가지 않습니다.",
        "",
        fence + "json", json.dumps(PLAN_SCHEMA, ensure_ascii=False, indent=1), fence,
        "",
        "## 4. 설명 Prompt (시스템)",
        "",
        "결과가 나온 뒤 쉬운 설명 2~3문장을 씁니다. 사용자 메시지에는 `[질문]`, `[사실]`(결과표에서 뽑은 문장), "
        "`[관련 사건]`(분석 기간과 겹치는 사건만), `[알아 둘 점]`이 들어갑니다. 결과에 없는 숫자·틀린 단위·근거 없는 원인 추측·지침 문구가 "
        "있으면 화면에 보이지 않습니다.",
        "",
        fence + "text", NARRATE_SYSTEM.strip(), fence,
        "",
        "## 5. LLM 없이 답하는 안내 문구",
        "",
        "인사·감사·사용법 질문은 LLM을 부르지 않고 아래 문구로 답합니다.",
        "",
        "| 질문 유형(정규식) | 답 첫 문장 |",
        "|---|---|",
    ]
    for pat, msg in SMALL_TALK:
        lines.append(f"| `{pat.pattern.replace('|', chr(92) + '|')}` | {msg} |")
    out = ROOT / "docs" / "prompts.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("저장:", out)


if __name__ == "__main__":
    main()
