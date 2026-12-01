"""재현 스크립트가 화면의 결과표와 같은 숫자를 다시 만드는지 실제로 실행해 확인한다."""
import os
import subprocess
import sys
from pathlib import Path


from jeju_agent import importer, repro
from jeju_agent.query import Engine, QuerySpec
from test_importer import _center_csv

ROOT = Path(__file__).resolve().parents[1]


def _run(code: str, cwd: Path) -> str:
    f = cwd / "repro_run.py"
    f.write_text(code, encoding="utf-8")
    out = subprocess.run([sys.executable, str(f)], cwd=cwd, capture_output=True, text=True, encoding="utf-8",
                         env={**os.environ, "PYTHONIOENCODING": "utf-8", "JEJU_SKIP_DOTENV": "1"})
    assert out.returncode == 0, out.stderr
    return out.stdout


def test_base_dataset_script_reproduces_numbers(db_path, tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "jeju.duckdb").write_bytes(Path(db_path).read_bytes())
    r = Engine(db_path).run(QuerySpec(dataset="card", analysis="breakdown", group_by=["user_type"],
                                      start="2025-01", end="2025-06", top_n=3))
    out = _run(repro.script(r), tmp_path)
    top = r.df.iloc[0]
    assert top["user_type"] in out and f"{top['value']:.1f}" in out


def test_imported_dataset_script_reproduces_numbers(db_path, tmp_path):
    csv = tmp_path / "center.csv"
    csv.write_bytes(_center_csv())
    df, enc = importer.read_csv(csv.read_bytes())
    imp = importer.build(importer.profile(df, enc), "카드 이용 현황", "card_use_cnt", "건", key="u_card_r")
    importer.register(imp)
    try:
        r = Engine(db_path, {imp.dataset.table: imp.table}).run(
            QuerySpec(dataset="u_card_r", analysis="trend", start="2025-01", end="2025-03"))
    finally:
        importer.unregister("u_card_r")
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "jeju.duckdb").write_bytes(Path(db_path).read_bytes())
    code = repro.script(r, imp).replace("'여기에_원본_CSV_경로.csv'", repr(str(csv))).replace(
        'sys.path.insert(0, "src")', f'sys.path.insert(0, {str(ROOT / "src")!r})')
    out = _run(code, tmp_path)
    for v in r.df["value"]:
        assert f"{v:.1f}" in out
