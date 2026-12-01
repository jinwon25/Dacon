"""제주빅데이터센터 데이터 명세서(공개 xlsx) → src/jeju_agent/center_spec.json

python scripts/build_center_spec.py [명세서.xlsx]

- 명세서는 제주데이터허브 「제주빅데이터센터 > 제공데이터」에서 누구나 내려받을 수 있는 공개 자료다.
  공식 Q&A(2026-11-05): 외부에 공개된 자료이므로 에이전트의 데이터 안내 기능에 활용하고 제출 ZIP·외부 저장소에 넣어도 된다.
- 파일을 주지 않으면 공개 주소에서 내려받는다(data/external/center_spec.xlsx).
- 컬럼별 영문명·한글명·형식·비고, 데이터별 설명·반출 가능 여부·제공처만 옮긴다. 시트의 예시 값(데이터형식 칸)은 옮기지 않는다.
- 참고표(업종코드표 등)와 [참고n] 표는 옮기지 않는다.
"""
from __future__ import annotations

import datetime as dt
import json
import re
import sys
from pathlib import Path

import openpyxl
import requests

ROOT = Path(__file__).resolve().parents[1]
URL = "https://jejudatahub.net/document/%EB%8D%B0%EC%9D%B4%ED%84%B0%EB%AA%85%EC%84%B8%EC%84%9C_kr.xlsx"
OUT = ROOT / "src" / "jeju_agent" / "center_spec.json"
ID = re.compile(r"^\d-\d{2}$")
UNIT = re.compile(r"\((명|건|원|천원|백만원|개|회|%|km|분|초|대|kWh|톤)\)")


def _s(v) -> str:
    return re.sub(r"\s+", " ", str(v)).strip() if v is not None else ""


def parse_sheet(ws) -> dict | None:
    rows = [list(r) for r in ws.iter_rows(values_only=True)]
    meta, cols, in_cols = {}, [], False
    for r in rows:
        cells = [_s(v) for v in r]
        head = cells[0] if cells else ""
        if not in_cols:
            if head == "데이터명(한글)":
                meta["title"] = next((c for c in cells[1:] if c), "")
            elif head == "설명":
                meta["description"] = next((c for c in cells[1:] if c), "")[:400]
            elif head == "등록일자":
                meta["export"] = "가능" if any("반출 가능" in c for c in cells) else "불가능"
                if "제공처" in cells:
                    meta["provider"] = next((c for c in cells[cells.index("제공처") + 1:] if c), "")
            elif head == "No" and len(cells) > 2 and cells[1].lower().startswith(("컬럼명", "column")):
                in_cols = True
            continue
        if not re.fullmatch(r"\d+", head or ""):
            break
        en, ko, typ = cells[1], cells[2], cells[3]
        note = next((c for c in cells[5:] if c), "")
        if not en:
            continue
        u = UNIT.search(note) or UNIT.search(ko)
        cols.append({"en": en.strip(), "ko": ko, "type": typ.upper(), "note": note[:120], "unit": u.group(1) if u else ""})
    if not cols:
        return None
    meta["columns"] = cols
    return meta


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "external" / "center_spec.xlsx"
    if not src.exists():
        src.parent.mkdir(parents=True, exist_ok=True)
        r = requests.get(URL, timeout=60)
        r.raise_for_status()
        src.write_bytes(r.content)
        print(f"내려받음: {URL}")
    wb = openpyxl.load_workbook(src, read_only=True, data_only=True)
    first = wb[wb.sheetnames[0]]
    version, category, cats = "", "", {}
    for r in first.iter_rows(values_only=True):
        cells = [_s(v) for v in r]
        m = next((re.search(r"\(v\d+[^)]*\)", c) for c in cells if re.search(r"\(v\d+", c)), None)
        if m:
            version = m.group(0).strip("()")
        if cells and ID.match(cells[0]):
            if cells[1]:
                category = re.sub(r"\s*\(\d+\)", "", cells[1])
            cats[cells[0]] = category
    datasets = []
    for name in wb.sheetnames[1:]:
        m = re.match(r"^(\d-\d{2})\s*(.*)$", name.strip())
        if not m:
            continue
        d = parse_sheet(wb[name])
        if not d:
            print(f"건너뜀(컬럼 표 없음): {name}")
            continue
        d = {"id": m.group(1), "category": cats.get(m.group(1), ""), **d}
        d["title"] = d.get("title") or m.group(2).strip()
        datasets.append(d)
    out = {"source": "제주빅데이터센터 데이터 명세서(제주데이터허브 공개 자료)", "url": URL, "version": version,
           "collected": dt.date.today().isoformat(), "datasets": datasets}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    n_cols = sum(len(d["columns"]) for d in datasets)
    print(f"저장: {OUT.relative_to(ROOT)} · {version} · 데이터 {len(datasets)}종 · 컬럼 {n_cols}개")


if __name__ == "__main__":
    main()
