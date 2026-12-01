"""대회 제출용 zip 만들기: python scripts/package_submission.py

- 제출 필수 항목(실행 코드·Prompt·매뉴얼·데이터 활용 명세·결과 설명자료)을 담는다.
- 만들어 둔 분석용 DB(data/jeju.duckdb, 약 7MB)를 넣어 센터 PC에서 인터넷 없이 바로 실행되게 한다.
  (원본 CSV 약 500MB는 넣지 않는다. 필요하면 setup_data.py --rebuild 로 다시 만든다.)
- 규정(민감정보 금지)에 따라 키·이메일·전화번호·개인 경로 패턴을 검사하고, 걸리면 만들지 않는다.
결과: dist/물어봅서_제출본_YYYYMMDD.zip 와 포함 파일 목록
"""
import datetime as dt
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXCLUDE_DIRS = {".venv", "__pycache__", ".pytest_cache", "dist", ".git", ".impeccable"}
EXCLUDE_PATHS = {"data/raw", "data/external", "docs/research/official_review"}  # 원본·외부 데이터·내부 규정 검토
EXCLUDE_FILES = {"docs/official_rules_raw.txt", "docs/competition_notes.md", "docs/official_qna.md", "docs/research/_findings_raw.txt",
                 "docs/research/center_datasets.txt", "docs/research/hub_catalog.json",
                 "docs/research/hub_catalog_summary.txt", ".env", "data/feedback.jsonl", "data/llm_usage.jsonl"}
TEXT = {".py", ".md", ".txt", ".json", ".toml", ".bat", ".ps1", ".css", ".example", ".gitignore"}
SENSITIVE = [
    ("API 키", re.compile(r"(sk-[A-Za-z0-9]{20,}|serviceKey=[A-Za-z0-9%]{20,}|api[_-]?key\s*[=:]\s*['\"][A-Za-z0-9]{16,})", re.I)),
    ("이메일", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.(com|net|kr|org|io)\b")),
    ("전화번호", re.compile(r"\b01[016789]-?\d{3,4}-?\d{4}\b")),
    ("개인 경로", re.compile(r"[A-Za-z]:\\\\?Users\\\\?[^\\\\\s\"']+", re.I)),
]
ALLOW_EMAIL = {"noreply@anthropic.com"}


def files() -> list[Path]:
    out = []
    for p in sorted(ROOT.rglob("*")):
        rel = p.relative_to(ROOT).as_posix()
        if not p.is_file() or any(part in EXCLUDE_DIRS for part in p.relative_to(ROOT).parts):
            continue
        if p.name.startswith(".env") and p.name != ".env.example":
            continue
        if rel in EXCLUDE_FILES or any(rel.startswith(x + "/") for x in EXCLUDE_PATHS) or p.suffix in {".pyc", ".building", ".part"}:
            continue
        out.append(p)
    return out


def scan(paths: list[Path]) -> list[str]:
    hits = []
    for p in paths:
        if p.suffix not in TEXT and p.name not in {".env.example", ".gitignore"}:
            continue
        s = p.read_text(encoding="utf-8", errors="ignore")
        for name, pat in SENSITIVE:
            for m in pat.finditer(s):
                if m.group(0) in ALLOW_EMAIL:
                    continue
                # 검사 결과·콘솔에도 실제 키와 개인 정보를 복사하지 않는다.
                line = s.count("\n", 0, m.start()) + 1
                hits.append(f"{p.relative_to(ROOT).as_posix()}:{line}: {name} 감지(값 비공개)")
    return hits


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    paths = files()
    must = ["README.md", "requirements.txt", ".env.example", "app.py", "setup.bat", "run.bat", "docs/manual.md",
            "docs/data_spec.md", "docs/findings.md", "docs/prompts.md", "docs/ai_usage.md", "data/jeju.duckdb"]
    rels = {p.relative_to(ROOT).as_posix() for p in paths}
    missing = [m for m in must if m not in rels]
    if missing:
        sys.exit(f"필수 파일이 없습니다: {missing} (data/jeju.duckdb 는 setup_data.py 로 만든다)")
    hits = scan(paths)
    if hits:
        print("민감정보로 보이는 내용이 있어 만들지 않습니다:")
        print("\n".join("  " + h for h in hits))
        sys.exit(1)
    pdf = ROOT / "docs" / "proposal.pdf"
    if pdf.exists():
        from pypdf import PdfReader
        reader = PdfReader(str(pdf))
        if not 1 <= len(reader.pages) <= 15:
            sys.exit("기획서 PDF가 1~15쪽 범위를 벗어났습니다. PDF를 다시 만드세요.")
        if not all((page.extract_text() or "").strip() for page in reader.pages):
            sys.exit("기획서 PDF에 본문이 없는 페이지가 있습니다. 렌더링을 확인하세요.")
    out_dir = ROOT / "dist"
    out_dir.mkdir(exist_ok=True)
    name = f"물어봅서_제출본_{dt.date.today():%Y%m%d}"
    zpath = out_dir / f"{name}.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for p in paths:
            z.write(p, f"{name}/{p.relative_to(ROOT).as_posix()}")
    (out_dir / f"{name}_파일목록.txt").write_text("\n".join(sorted(rels)), encoding="utf-8")
    size = zpath.stat().st_size / 1e6
    print(f"만들었습니다: {zpath} ({size:.1f}MB, 파일 {len(paths)}개)")
    print("민감정보 검사: 통과 · 원본 CSV·외부 데이터·내부 메모 제외 · 분석용 DB 포함(인터넷 없이 실행)")
    print("기획서 PDF:", "포함" if pdf.exists() else "없음(별도 제출 필요: python scripts/build_proposal_pdf.py)")


if __name__ == "__main__":
    main()
