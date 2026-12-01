"""데이터 출처 구분과 외부 LLM 전송 정책.

대회 공식 Q&A(2026-11-09·10·12 최신 답변 대조, DAKER 게시판) 기준
- 외부 유료 LLM API(OpenAI·Gemini·Claude 등)는 쓸 수 있다(Q01). 비용 효율을 고려하라고 권고했다.
- 제주데이터허브 공개 Open API는 Agent가 직접 호출할 수 있다(Q05).
- 센터 반출 불가 데이터의 원본·원본 조회 결과는 외부 LLM으로 보낼 수 없다. 집계·가공 결과는 데이터별
  반출 기준을 충족하는 범위에서 외부 전송 가능(10-30 답변).
- 반출 기준을 충족한 집계값을 텍스트로 외부 LLM에 보내는 것은 "가능하긴 하나, 기준을 정확히 충족하는지
  검수하는 과정이나 암호화 같은 데이터 보안 조치를 포함할 것을 권장"(Q06-3 후속 답변, 11-03).
- 센터 PC에는 DLP 보안정책이 있어 외부로 나가는 전송이 차단될 수 있다(11-04 답변).

그래서 정책은 다음과 같다(JEJU_RESTRICTED_TO_EXTERNAL_LLM).
1. 데이터마다 출처 구분(source_class)을 둔다: 공개 Open API / 공개 내려받기 파일 / 센터 내 제한 데이터.
2. 원본 행은 어떤 설정에서도 외부 LLM으로 보내지 않는다(코드가 집계한 결과 문장만 보낸다).
3. block(기본): 제한 데이터가 있는 세션에서는 질문·사전·결과를 외부 AI로 보내지 않는다.
   질문에 실제 값이 포함되면 질문도 외부 전송 데이터에 해당한다(11-10 답변).
4. checked: 센터가 승인한 전송 범위를 운영자가 확인하고 JEJU_CENTER_EXTERNAL_APPROVAL에 승인 참조를
   설정했을 때만, 추가로 반출 전 자가 점검을 통과한 집계를 전송한다. 자가 점검 자체는 승인이 아니다.
5. allow: 센터의 명시적 승인 범위 내에서 점검 없이 전송(승인 참조 필수).
로컬 LLM(Ollama, 같은 PC)은 PC 밖으로 나가지 않으므로 항상 허용한다.
"""
from __future__ import annotations

import os
from urllib.parse import urlparse

PUBLIC_API = "public_api"            # 제주데이터허브 공개 Open API로 받은 데이터
PUBLIC_FILE = "public_file"          # 공개 내려받기 파일
CENTER_RESTRICTED = "center_restricted"   # 센터 PC 안에서만 열람(반출은 별도 신청·심사)

SOURCE_LABEL = {
    PUBLIC_API: "공개 데이터(제주데이터허브 Open API)",
    PUBLIC_FILE: "공개 데이터(내려받기 파일)",
    CENTER_RESTRICTED: "센터 내 제한 데이터(반출은 센터 신청·심사 필요)",
}

LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1", "0.0.0.0"}


POLICIES = ("checked", "block", "allow")
POLICY_LABEL = {"checked": "센터 승인 후 점검 통과 집계만", "block": "전송 차단(기본)", "allow": "센터 승인 범위에서 허용"}


def restricted_policy() -> str:
    """제한 데이터 외부 전송은 기본 차단. checked·allow도 승인 참조가 별도로 필요하다."""
    v = os.getenv("JEJU_RESTRICTED_TO_EXTERNAL_LLM", "block").strip().lower()
    return v if v in POLICIES else "block"


def is_external(cfg) -> bool:
    """LLM 요청이 이 PC 밖으로 나가는가. Ollama라도 원격 주소면 외부로 본다."""
    if cfg.backend == "none":
        return False
    url = cfg.host if cfg.backend == "ollama" else cfg.base_url
    host = (urlparse(url).hostname or "").lower()
    return host not in LOCAL_HOSTS


def source_class(dataset) -> str:
    return getattr(dataset, "source_class", PUBLIC_API)


def restricted_keys(datasets) -> list[str]:
    return [ds.key for ds in datasets if source_class(ds) == CENTER_RESTRICTED]


def approval_reference() -> str:
    """운영자가 전송 범위에 대한 센터 승인을 확인한 참조. 키나 원본 자료를 넣지 않는다."""
    return os.getenv("JEJU_CENTER_EXTERNAL_APPROVAL", "").strip()


def input_gate(cfg, datasets) -> tuple[bool, str]:
    """질문·사전도 전송 데이터다. 제한 자료가 있으면 세션 전체에 먼저 적용한다.

    질문에 어느 데이터의 실제 값이 섞였는지 확정할 수 없어, 승인 전에는 공개 데이터에 관한
    질문처럼 보이더라도 외부 AI로 보내지 않는 보수적인 처리다. 로컬 분석은 계속 가능하다.
    """
    if not is_external(cfg) or not restricted_keys(datasets):
        return True, ""
    if restricted_policy() == "block" or not approval_reference():
        return False, ("센터 내 제한 데이터가 있어 질문·데이터 사전·결과를 외부 AI로 보내지 않습니다. "
                       "자가 점검 통과만으로 전송할 수 없으며 센터의 심의·승인이 필요합니다. "
                       "이 PC의 규칙 기반 분석으로 답합니다.")
    return True, ""


def llm_gate(cfg, datasets, results=None) -> tuple[bool, str]:
    """이 데이터들의 집계 결과를 지금 LLM 설정으로 보내도 되는가. (허용 여부, 이유)

    results: 보낼 집계 결과(QueryResult 목록). checked 정책에서 반출 전 자가 점검을 여기에 적용한다."""
    datasets = list(datasets)
    blocked = restricted_keys(datasets)
    pol = restricted_policy()
    if not blocked or not is_external(cfg):
        return True, ""
    ok, why = input_gate(cfg, datasets)
    if not ok:
        return False, why
    if pol == "allow":
        return True, ""
    if pol == "checked" and results is not None:
        from .export_check import check
        bad = []
        checked_keys = set()
        for r in results:
            if source_class(r.dataset) != CENTER_RESTRICTED:
                continue
            checked_keys.add(r.dataset.key)
            chk = check(r)
            if chk.status != "pass":
                why = chk.reasons[0] if chk.reasons else "10 미만 기준을 확인할 수 없는 측정값(금액 등)"
                bad.append(f"{r.dataset.title}: {why}")
        if set(blocked) - checked_keys:
            bad.append("외부 AI로 보낼 제한 데이터에 대응하는 점검 결과가 없습니다")
        if not bad:
            return True, ""
        return False, ("센터 내 제한 데이터의 결과가 반출 전 자가 점검을 통과하지 못해 외부 AI로 보내지 않았습니다"
                       f"({'; '.join(bad[:2])}). 프로그램이 만든 설명으로 답합니다.")
    return False, (f"센터 내 제한 데이터({', '.join(blocked)})는 외부 AI로 보내지 않습니다"
                   "(전송 차단 설정). 프로그램이 만든 설명으로 답합니다.")


def allowed_datasets(cfg, datasets) -> list:
    """외부 LLM 해석 프롬프트(데이터 사전: 컬럼 이름·설명·구분값 이름, 수치 없음)에 넣어도 되는 데이터만 남긴다."""
    if not is_external(cfg) or (restricted_policy() in ("allow", "checked") and approval_reference()):
        return list(datasets)
    return [ds for ds in datasets if source_class(ds) != CENTER_RESTRICTED]
