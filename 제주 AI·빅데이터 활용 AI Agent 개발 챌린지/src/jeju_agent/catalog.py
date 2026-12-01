"""제주데이터허브 공개 API로 데이터 메타정보와 파일을 내려받는다.

재현성을 위해 수집 과정 전체를 코드로 남긴다. 원본 파일은 data/raw/<데이터ID>/ 에 저장하고,
메타정보(제목·기간·제공처·파일 목록)는 data/raw/<데이터ID>/meta.json 에 함께 저장한다.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import requests

HUB = "https://jejudatahub.net"
VIEW_URL = HUB + "/api/data/view"
DOWNLOAD_URL = HUB + "/api/file/test-download"
DATA_PAGE = HUB + "/data/view/data/{id}"

# 대회 필수 데이터(제공처: 제주빅데이터센터) 중 본 Agent가 기본으로 쓰는 데이터
DEFAULT_DATASETS = {
    512: "일별 시간대별 버스 승차 인원 수 현황",
    561: "일별 버스 승차 인원 수 현황",
    1049: "방문 형태별 와이파이 이용자 수 정보",
    502: "시간대별 카드 이용금액 현황",
    495: "메뉴별 외식업 매출액",
}
# 용량이 큰 데이터(약 600MB). --include-large 옵션을 줄 때만 받는다.
LARGE_DATASETS = {743: "이용자 유형별 버스정류소 이용 인원 현황"}


@dataclass
class FileInfo:
    id: int
    file_id: int
    name: str
    size: int
    save_name: str


def get_meta(data_id: int, timeout: int = 30) -> dict:
    r = requests.get(VIEW_URL, params={"id": data_id}, timeout=timeout)
    r.raise_for_status()
    return r.json()


def file_infos(meta: dict) -> list[FileInfo]:
    df = meta.get("dataFile") or {}
    out = []
    for f in df.get("fileInfos") or []:
        out.append(FileInfo(f["id"], f["fileId"], f["fileName"], f.get("fileSize") or 0, f["saveFileName"]))
    return out


def download_file(fi: FileInfo, dest: Path, timeout: int = 600) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    params = {"id": fi.id, "fileId": fi.file_id, "saveFileName": fi.save_name,
              "fileName": fi.name, "fileSize": fi.size}
    with requests.get(DOWNLOAD_URL, params=params, stream=True, timeout=timeout) as r:
        r.raise_for_status()
        tmp = dest.with_suffix(dest.suffix + ".part")
        with open(tmp, "wb") as fh:
            for chunk in r.iter_content(1 << 20):
                fh.write(chunk)
    got = tmp.stat().st_size
    if fi.size and got < 0.95 * fi.size:
        tmp.unlink(missing_ok=True)
        raise IOError(f"불완전한 다운로드: {fi.name} {got}/{fi.size} bytes")
    tmp.replace(dest)
    return dest


def fetch_dataset(data_id: int, raw_dir: Path, force: bool = False) -> dict:
    meta = get_meta(data_id)
    folder = raw_dir / str(data_id)
    folder.mkdir(parents=True, exist_ok=True)
    keep = {k: meta.get(k) for k in ("id", "title", "description", "categoryName", "startDate",
                                     "endDate", "owner", "updateAt", "tag")}
    keep["source_url"] = DATA_PAGE.format(id=data_id)
    keep["fetched_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    keep["files"] = []
    for fi in file_infos(meta):
        dest = folder / fi.name
        if force or not dest.exists():
            download_file(fi, dest)
        keep["files"].append({"name": fi.name, "size": dest.stat().st_size})
    (folder / "meta.json").write_text(json.dumps(keep, ensure_ascii=False, indent=2), encoding="utf-8")
    return keep
