"""재현 스크립트: 화면의 결과표를 누구나 다시 계산해 볼 수 있는 파이썬 파일을 만든다.

- 탑재 데이터: 프로젝트 코드 없이 duckdb만으로 data/jeju.duckdb에 같은 SQL·매개변수를 실행한다.
- 가져온 데이터: 원본 CSV를 같은 가져오기 설정(역할·측정값·공휴일 제외)으로 다시 읽고 같은 분석 명세를 실행한다.
결과 수치를 AI가 만든 것이 아니라 코드가 계산했다는 것을 이용자가 직접 확인하게 하려는 것이다.
"""
from __future__ import annotations

import datetime as dt
import json

from .export_check import check


def _pyval(v):
    if isinstance(v, (dt.date, dt.datetime)):
        return f"datetime.date({v.year}, {v.month}, {v.day})"
    return repr(v)


def script(result, imported=None) -> str:
    if not check(result).ok:
        return '# 반출 전 자가 점검을 통과하지 못해 재현 스크립트를 만들지 않습니다.\nraise SystemExit("센터 반출 기준을 먼저 확인하세요.")\n'
    ds, spec = result.dataset, result.spec
    now = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    head = (f'물어봅서 재현 스크립트 ({now})\n\n데이터: {ds.title}\n분석 명세: '
            f'{json.dumps(spec.to_dict(), ensure_ascii=False, default=str)}\n')
    sql = result.sql
    if imported is None:
        params = "[" + ", ".join(_pyval(p) for p in result.params) + "]"
        post = ""
        if spec.analysis in ("breakdown", "share"):
            post += 'df["share_pct"] = df["value"] / df["value"].sum() * 100   # 비중은 자르기 전 전체 합계 기준\n'
        if spec.top_n and spec.analysis != "trend":
            post += f"df = df.head({spec.top_n})\n"
        instructions = head + '\n실행: 물어봅서 폴더에서 python 이_파일.py (필요: pip install duckdb pandas)\n'
        return f'''{instructions!r}
import datetime

import duckdb

con = duckdb.connect("data/jeju.duckdb", read_only=True)
sql = {sql!r}
params = {params}
df = con.execute(sql, params).df()
{post}print(df.to_string(index=False))
'''
    args = dict(imported.summary.get("build_args") or {})
    roles = args.pop("roles", {})
    files = list(imported.summary.get("files") or ["여기에_원본_CSV_경로.csv"])
    spec_json = json.dumps(spec.to_dict(), ensure_ascii=False, default=str)
    instructions = head + '\n가져온 파일로 같은 결과를 다시 계산합니다. CSV_FILES에 원본 경로를 적고 물어봅서 폴더에서 실행하세요.\n'
    return f'''{instructions!r}
import dataclasses
import json
import sys
from pathlib import Path

sys.path.insert(0, "src")
from jeju_agent import importer  # noqa: E402
from jeju_agent.query import Engine, QuerySpec  # noqa: E402

CSV_FILES = {files!r}   # 앱에 올렸던 파일 이름. 실제 경로로 바꾸세요.
ARGS = {args!r}
ROLES = {roles!r}

df, enc, _notes = importer.read_many([(p, Path(p).read_bytes()) for p in CSV_FILES])
prof = importer.profile(df, enc)
prof = dataclasses.replace(prof, columns=[dataclasses.replace(c, role=ROLES.get(c.name, c.role)) for c in prof.columns])
imp = importer.build(prof, **{{**ARGS, "key": "{ds.key}"}})
importer.register(imp)
engine = Engine("data/jeju.duckdb", {{imp.dataset.table: imp.table}})
spec = QuerySpec(**json.loads({spec_json!r}))
result = engine.run(spec)
print(result.sql)
print(result.df.to_string(index=False))
'''
