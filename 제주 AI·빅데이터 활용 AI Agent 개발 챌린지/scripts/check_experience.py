"""Streamlit AppTest로 주요 이용 흐름 확인(브라우저·화면 시각 검증은 별도).

실행: python scripts/check_experience.py
외부 AI를 호출하지 않고, 실제 동봉 DB와 합성 업로드만 사용한다.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys

os.environ["JEJU_LLM_BACKEND"] = "none"
os.environ["JEJU_SKIP_DOTENV"] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from streamlit.testing.v1 import AppTest  # noqa: E402
import pandas as pd  # noqa: E402
from jeju_agent import importer  # noqa: E402


def prepare(app, nav=None):
    # Streamlit 1.45.1 AppTest의 ButtonGroup은 단일 선택도 list로 받는다.
    # 실제 위젯의 단일 값을 테스트 직렬화 시에만 list로 감싼다(앱 동작은 바꾸지 않는다).
    for node in app:
        if node.type == "button_group":
            value = node.value
            node.set_value(value if isinstance(value, list) else ([] if value is None else [value]))
            if node.key == "nav" and nav:
                node.set_value([nav])
    return app


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    rows = []
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()

    def verify(step, condition=True):
        errors = [error.message for error in app.exception]
        ok = not errors and bool(condition)
        rows.append({"단계": step, "통과": ok, "예외": errors})
        print(f"{'통과' if ok else '실패'} · {step}" + (f": {errors}" if errors else ""))
        if not ok:
            raise AssertionError(step)

    verify("첫 화면", len(app.chat_input) == 1)
    prepare(app).button(key="sg-관광·소비-0").click().run()
    verify("예시 질문 → 근거가 있는 분석", len(app.dataframe) == 1 and
           len(app.session_state["chats"][0]["history"]) == 1)
    prepare(app).chat_input[0].set_value("청소년 버스 승차 추이").run()
    history = app.session_state["chats"][0]["history"]
    verify("후속 질문 → 구조 변화 안내", len(history) == 2 and bool(history[-1].breaks))
    prepare(app, "제주 경기 브리핑").run()
    verify("경기 브리핑", any("교차 검증" in node.value for node in app.markdown))
    prepare(app, "데이터 안내").run()
    verify("데이터 안내", len(app.chat_input) == 0)
    prepare(app, "내 데이터 분석").run()
    verify("내 데이터 분석", len(app.get("file_uploader")) == 1)

    frame = pd.DataFrame({"base_year_month": ["202501", "202502"], "card_use_cnt": [30, 40]})
    uploaded = importer.build(importer.profile(frame, "utf-8"), "업로드 시험", "card_use_cnt", "건", key="u_smoke")
    app.session_state["workspace"].put(uploaded)
    prepare(app).run()
    other = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    verify("두 세션의 업로드 분리", not other.exception and
           "u_smoke" in app.session_state["workspace"].catalog and
           "u_smoke" not in other.session_state["workspace"].catalog)
    # 전체 삭제 콜백을 실제 버튼으로 실행해 재실행·위젯 정리 오류까지 확인한다.
    clear_button = next(button for button in app.button if button.key == "sb-clear-confirm")
    prepare(app)
    clear_button.click().run()
    verify("전체 삭제 → 첫 화면 복귀", not app.session_state["workspace"].imports and
           app.session_state["chats"] == [{"id": 1, "history": []}] and len(app.chat_input) == 1)
    out = ROOT / "docs" / "research" / "official_review" / "experience_check_20261114.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"종류": "AppTest 기능 검증(화면 시각 검증 아님)", "결과": rows},
                              ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
