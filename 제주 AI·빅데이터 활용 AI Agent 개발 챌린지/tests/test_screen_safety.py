"""실제 앱 재실행의 업로드 갱신·삭제 확인과 시각 정보의 의미를 검증한다."""
import io
from pathlib import Path

import pandas as pd
import streamlit as st
from streamlit.testing.v1 import AppTest

from jeju_agent import build_db, facts, ui
from jeju_agent.charts import figure
from jeju_agent.query import QuerySpec

ROOT = Path(__file__).resolve().parents[1]


def prepare(app, nav=None):
    for node in app:
        if node.type == "button_group":
            value = node.value
            node.set_value(value if isinstance(value, list) else ([] if value is None else [value]))
            if node.key == "nav" and nav:
                node.set_value([nav])
    return app


class Upload(io.BytesIO):
    name = "same.csv"
    @property
    def size(self): return len(self.getvalue())


def test_same_name_same_size_upload_uses_new_bytes(monkeypatch, db_path):
    monkeypatch.setattr(build_db, "DB_PATH", db_path)
    monkeypatch.setenv("JEJU_LLM_BACKEND", "none")
    a = Upload(b"base_year_month,count\n202501,20\n202502,30\n")
    b = Upload(b"base_year_month,count\n202501,90\n202502,80\n")
    assert a.size == b.size
    selected = [a]
    monkeypatch.setattr(st, "file_uploader", lambda *a, **k: selected)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    prepare(app, "내 데이터 분석").run()
    assert not app.exception
    assert pd.to_numeric(app.session_state["u_prof"].df["count"]).sum() == 50
    selected[:] = [b]
    prepare(app).run()
    assert not app.exception
    assert pd.to_numeric(app.session_state["u_prof"].df["count"]).sum() == 170
    # 확인 패널이 그려져도 삭제 버튼을 누르기 전에는 업로드가 유지된다.
    assert app.session_state["u_prof"] is not None
    assert any(button.key == "sb-clear-confirm" for button in app.button)
    prepare(app)
    next(button for button in app.button if button.key == "sb-new").click().run()
    assert not app.exception and app.session_state["nav"] == "질문하기"
    assert app.session_state["u_prof"] is not None


def test_briefing_card_names_the_measured_quantity(engine):
    text = ui.brief_card("", "국적별 소비", "중국", -23.2, "2025년 상반기", "카드 이용금액", "card")
    assert "중국 · 카드 이용금액" in text and "2025년 상반기" in text
    result = engine.run(QuerySpec("wifi", "compare_yoy", group_by=["visit_type"], start="2025-01", end="2025-06"))
    assert result.dataset.measure_label in facts.headline(result)


def test_multiline_chart_also_uses_line_patterns(engine):
    chart = figure(engine.run(QuerySpec("wifi", "trend", group_by=["visit_type"])))
    lines = [trace for trace in chart.data if trace.mode == "lines"]
    assert len(lines) >= 2 and len({trace.line.dash for trace in lines}) >= 2


def test_series_contrast_on_actual_chart_background():
    def luminance(color):
        values = [int(color[i:i+2], 16) / 255 for i in (1, 3, 5)]
        values = [v / 12.92 if v <= .04045 else ((v + .055) / 1.055) ** 2.4 for v in values]
        return sum(v*w for v, w in zip(values, (.2126, .7152, .0722)))
    background = luminance(ui.SAND)
    for color in ui.SERIES:
        light = luminance(color)
        assert (max(light, background) + .05) / (min(light, background) + .05) >= 3
