"""LLM 백엔드. SDK 없이 HTTP(requests)로만 호출해 설치 의존성을 줄인다.

- ollama : 센터 PC 로컬 실행(기본). 인터넷 없이 동작.
- openai : OpenAI 호환 API(OpenAI, Gemini·Claude의 OpenAI 호환 주소, LM Studio, vLLM 등). 키는 환경변수로만 받는다.
- none   : LLM 없이 규칙 기반 해석·템플릿 문장만 사용.

외부 유료 API의 평가용 키·평가 비용은 참가자가 준비한다(2026-11-10 공식 규정).
향후 센터 운영비 부담 안내(Q01)와 구분하고, 사용량을 통제·기록한다.
- JEJU_LLM_DAILY_LIMIT : 하루 호출 상한(0=제한 없음). 넘으면 규칙 기반으로 답한다.
- JEJU_LLM_MAX_TOKENS  : 공통 출력 상한. 0이면 Ollama는 계획·설명별 상한을 쓴다.
- 완료된 호출의 시각·모델·토큰·시간·종료 사유·설정을 기록한다(질문·데이터 원문은 남기지 않음).
"""
from __future__ import annotations

import json
import os
import re
import datetime as dt
import time
import threading
import math
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

import requests

USAGE_LOG = Path(os.getenv("JEJU_USAGE_LOG", str(Path(__file__).resolve().parents[2] / "data" / "llm_usage.jsonl")))
_BUDGET_LOCK = threading.RLock()
_RESERVED_CALLS: dict[str, tuple[str, int]] = {}
_OLLAMA_SLOTS_LOCK = threading.Lock()
_OLLAMA_SLOTS: dict[tuple, threading.Lock] = {}


@dataclass
class LLMConfig:
    backend: str = os.getenv("JEJU_LLM_BACKEND", "ollama")          # ollama | openai | none
    model: str = os.getenv("JEJU_LLM_MODEL", "qwen3.5:4b")
    host: str = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
    base_url: str = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    api_key: str | None = os.getenv("OPENAI_API_KEY")
    timeout: int = int(os.getenv("JEJU_LLM_TIMEOUT", "120"))
    # 짧은 계획·서술은 기본 non-thinking으로 운영한다. thinking 품질·지연의 대조 측정은 별도다.
    think: bool = os.getenv("JEJU_LLM_THINK", "false").lower() == "true"
    # 기본 계획 프롬프트는 약 1,900토큰(실측). 확장된 사전·질문은 실제 토큰 수를 따로 확인한다.
    num_ctx: int = int(os.getenv("JEJU_LLM_NUM_CTX", "3072"))
    # 마지막 호출 뒤 모델을 메모리에 남겨 둘 시간(Ollama 기본 5분). 메모리가 작은 PC는 줄인다(예: 1m)
    keep_alive: str = os.getenv("JEJU_LLM_KEEP_ALIVE", "5m")
    temperature: float = 0.1
    daily_limit: int = int(os.getenv("JEJU_LLM_DAILY_LIMIT", "0"))
    max_tokens: int = int(os.getenv("JEJU_LLM_MAX_TOKENS", "0"))
    plan_tokens: int = int(os.getenv("JEJU_LLM_PLAN_TOKENS", "512"))
    narration_tokens: int = int(os.getenv("JEJU_LLM_NARRATION_TOKENS", "192"))
    queue_timeout: float = float(os.getenv("JEJU_LLM_QUEUE_TIMEOUT", "2"))
    # 실험에서만 고정한다. 같은 seed라도 다른 실행 환경의 완전 일치는 보장하지 않는다.
    seed: int | None = int(os.environ["JEJU_LLM_SEED"]) if os.getenv("JEJU_LLM_SEED") else None


class LLMError(RuntimeError):
    pass


class LLMFormatError(LLMError):
    """형식이 잘못된 모델 응답. 통신·한도 오류와 구분해 한 번만 수정을 요청한다."""


class LLMBusyError(LLMError):
    """로컬 추론 슬롯이 사용 중이다. 기다림을 늘리지 않고 규칙·정형 설명으로 돌아간다."""


@contextmanager
def _ollama_slot(host: str, timeout: float):
    """한 프로세스에서 같은 Ollama 서버의 메모리 경쟁을 막는다. HTTP 밖에서 해제한다."""
    if not math.isfinite(timeout) or timeout < 0:
        raise LLMError("로컬 AI 대기 시간은 0 이상의 유한한 값이어야 합니다")
    url = urlsplit(host)
    hostname = (url.hostname or "").lower()
    if hostname in {"localhost", "127.0.0.1", "::1"}:
        hostname = "loopback"
    key = (url.scheme.lower(), hostname, url.port or (443 if url.scheme == "https" else 80))
    with _OLLAMA_SLOTS_LOCK:
        slot = _OLLAMA_SLOTS.setdefault(key, threading.Lock())
    start = time.perf_counter()
    if not slot.acquire(timeout=timeout):
        raise LLMBusyError("로컬 AI가 다른 질문을 처리 중이라 규칙 분석과 정형 설명을 사용합니다")
    try:
        yield time.perf_counter() - start
    finally:
        slot.release()


def _rate(tokens, duration_ns):
    if (isinstance(tokens, (int, float)) and not isinstance(tokens, bool) and tokens >= 0
            and isinstance(duration_ns, (int, float)) and not isinstance(duration_ns, bool)
            and math.isfinite(tokens) and math.isfinite(duration_ns) and duration_ns > 0):
        return round(tokens * 1e9 / duration_ns, 3)
    return None


class LLM:
    def __init__(self, cfg: LLMConfig | None = None):
        self.cfg = cfg or LLMConfig()
        self.last_latency: float | None = None
        self.last_stats: dict = {}          # Ollama 토큰 수·처리 시간(평가용)
        self._think_supported = True
        self._day, self._calls = "", 0

    def calls_today(self) -> int:
        """단일 서버 프로세스의 오늘 요청 예약 수. 재시작 시 성공 기록에서 초기화한다."""
        with _BUDGET_LOCK:
            today, key = dt.date.today().isoformat(), str(USAGE_LOG.resolve())
            day, count = _RESERVED_CALLS.get(key, ("", 0))
            if day != today:
                count = 0
                try:
                    with open(USAGE_LOG, encoding="utf-8") as fh:
                        count = sum(1 for line in fh if line.startswith('{"date": "' + today))
                except OSError:
                    pass
                _RESERVED_CALLS[key] = (today, count)
            self._day, self._calls = today, count
            return count

    def _reserve_call(self) -> None:
        # shortcut: 한 Streamlit 프로세스의 세션을 보호한다. 다중 서버가 되면 공통 저장소가 필요하다.
        with _BUDGET_LOCK:
            count = self.calls_today()
            if self.cfg.daily_limit and count >= self.cfg.daily_limit:
                raise LLMError(f"오늘 AI 호출 한도({self.cfg.daily_limit}회)에 도달했습니다(JEJU_LLM_DAILY_LIMIT)")
            self._calls = count + 1
            _RESERVED_CALLS[str(USAGE_LOG.resolve())] = (self._day, self._calls)

    def _log_usage(self, prompt_tokens, completion_tokens) -> None:
        rec = {"date": self._day, "time": time.strftime("%H:%M:%S"), "backend": self.cfg.backend,
               "model": self.cfg.model, "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
               "latency_s": round(self.last_latency or 0, 3),
               **{key: self.last_stats.get(key) for key in
                  ("outcome", "done_reason", "queue_wait_s", "http_attempts", "load_s", "prefill_s", "decode_s",
                   "generation_tokens_per_s", "num_ctx", "num_predict", "seed")}}
        try:
            USAGE_LOG.parent.mkdir(parents=True, exist_ok=True)
            with open(USAGE_LOG, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except OSError:          # 기록 실패가 답변을 막지 않게 한다
            pass

    @property
    def enabled(self) -> bool:
        return self.cfg.backend in ("ollama", "openai")

    def available(self) -> tuple[bool, str]:
        """백엔드 연결 상태를 확인한다. (가능 여부, 설명)"""
        if self.cfg.backend == "none":
            return False, "LLM 사용 안 함(규칙 기반 모드)"
        try:
            if self.cfg.backend == "ollama":
                r = requests.get(self.cfg.host + "/api/tags", timeout=3)
                r.raise_for_status()
                names = [m["name"] for m in r.json().get("models", [])]
                want = self.cfg.model if ":" in self.cfg.model else self.cfg.model + ":latest"
                if want not in names:   # 'qwen3.5:9b'만 있는데 'qwen3.5:4b'를 연결됨으로 보지 않도록 정확히 비교
                    return False, f"Ollama는 실행 중이나 모델 '{self.cfg.model}'이 없습니다. `ollama pull {self.cfg.model}` 필요"
                return True, f"Ollama · {self.cfg.model}"
            if not self.cfg.api_key:
                return False, "OPENAI_API_KEY 환경변수가 없습니다"
            return True, f"OpenAI 호환 API · {self.cfg.model}"
        except Exception as e:  # 연결 실패 시 규칙 기반으로 자동 전환
            return False, f"LLM 연결 실패({type(e).__name__}) → 규칙 기반 모드"

    def chat(self, system: str, user: str, json_mode: bool = False, schema: dict | None = None) -> str:
        self.last_stats = {"http_attempts": 0, "outcome": "error"}
        self.last_latency = 0.0
        if not self.enabled:
            raise LLMError("LLM 백엔드가 꺼져 있습니다")
        if self.cfg.backend == "openai" and not self.cfg.api_key:
            raise LLMError("OPENAI_API_KEY 환경변수가 없습니다(.env.example 참고)")
        usage = (None, None)
        t0 = time.perf_counter()

        def post(url, body, **kwargs):
            self._reserve_call()
            self.last_stats["http_attempts"] += 1
            return requests.post(url, json=body, timeout=self.cfg.timeout, **kwargs)

        try:
            gate = _ollama_slot(self.cfg.host, self.cfg.queue_timeout) if self.cfg.backend == "ollama" else nullcontext(0.0)
            with gate as queue_wait:
                self.last_stats["queue_wait_s"] = round(queue_wait, 6)
                if self.cfg.backend == "ollama":
                    cap = self.cfg.max_tokens or (self.cfg.plan_tokens if json_mode else self.cfg.narration_tokens)
                    if cap < 0:
                        raise LLMError("출력 토큰 상한은 0 이상이어야 합니다")
                    body = {"model": self.cfg.model, "stream": False,
                            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                            "options": {"temperature": self.cfg.temperature, "num_ctx": self.cfg.num_ctx,
                                        **({"num_predict": cap} if cap else {}),
                                        **({"seed": self.cfg.seed} if self.cfg.seed is not None else {})},
                            "keep_alive": self.cfg.keep_alive}
                    self.last_stats.update(num_ctx=self.cfg.num_ctx, num_predict=cap, seed=self.cfg.seed)
                    if json_mode:
                        body["format"] = schema or "json"
                    if self._think_supported:
                        body["think"] = self.cfg.think
                    r = post(self.cfg.host.rstrip("/") + "/api/chat", body)
                    if r.status_code == 400 and "think" in body and any(
                            message in r.text.lower() for message in
                            ("does not support thinking", "think is not supported", "unsupported option: think")):
                        self._think_supported = False
                        body.pop("think")
                        r = post(self.cfg.host.rstrip("/") + "/api/chat", body)
                    r.raise_for_status()
                    data = r.json()
                    text = data["message"]["content"]
                    if data.get("done") is False:
                        raise LLMError("로컬 AI가 응답 생성을 완료하지 못했습니다")
                    self.last_stats.update({k: data.get(k) for k in
                                           ("prompt_eval_count", "prompt_eval_cached_count", "prompt_eval_duration",
                                            "eval_count", "eval_duration", "load_duration", "total_duration")})
                    for source, target in (("load_duration", "load_s"), ("prompt_eval_duration", "prefill_s"),
                                           ("eval_duration", "decode_s"), ("total_duration", "server_total_s")):
                        value = data.get(source)
                        if isinstance(value, (int, float)) and math.isfinite(value) and value >= 0:
                            self.last_stats[target] = round(value / 1e9, 6)
                    self.last_stats["generation_tokens_per_s"] = _rate(data.get("eval_count"), data.get("eval_duration"))
                    usage = (data.get("prompt_eval_count"), data.get("eval_count"))
                    reason = data.get("done_reason")
                elif self.cfg.backend == "openai":
                    body = {"model": self.cfg.model, "temperature": self.cfg.temperature,
                            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
                    if json_mode:
                        body["response_format"] = {"type": "json_object"}
                    if self.cfg.max_tokens:
                        body["max_tokens"] = self.cfg.max_tokens
                    r = post(self.cfg.base_url.rstrip("/") + "/chat/completions", body,
                             headers={"Authorization": f"Bearer {self.cfg.api_key}"})
                    if r.status_code in (401, 403):
                        raise LLMError(f"API 키가 거부되었습니다(HTTP {r.status_code}). 키와 권한을 확인하세요")
                    if r.status_code == 429:
                        raise LLMError("API 사용 한도 또는 요금 한도를 넘었습니다(HTTP 429)")
                    r.raise_for_status()
                    data = r.json()
                    choice = data["choices"][0]
                    text, reason = choice["message"]["content"], choice.get("finish_reason")
                    u = data.get("usage") or {}
                    usage = (u.get("prompt_tokens"), u.get("completion_tokens"))
                else:
                    raise LLMError("LLM 백엔드가 꺼져 있습니다")
                if not isinstance(text, str):
                    raise LLMError("AI 응답에 읽을 수 있는 문장이 없습니다")
                self.last_stats["done_reason"] = reason if reason in {"stop", "length", "load", "error"} else "unknown"
                self.last_stats["outcome"] = "truncated" if reason == "length" else "ok"
        except requests.RequestException as e:
            raise LLMError(f"LLM 호출 실패: {e}") from e
        except (KeyError, IndexError, TypeError, ValueError) as e:
            raise LLMError("AI 서버의 응답 형식이 올바르지 않습니다") from e
        finally:
            self.last_latency = time.perf_counter() - t0
        self._log_usage(*usage)
        if self.last_stats.get("outcome") == "truncated":
            raise LLMError("출력 토큰 상한에 도달해 응답이 중간에 끊겼습니다. 규칙 분석과 정형 설명을 사용합니다")
        return text

    def chat_json(self, system: str, user: str, schema: dict | None = None) -> dict:
        text = self.chat(system, user, json_mode=True, schema=schema)
        return parse_json(text)


def parse_json(text: str) -> dict:
    """모델 출력에서 JSON 객체를 꺼낸다(코드블록·앞뒤 설명 허용)."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    if m:
        text = m.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < 0:
        raise LLMFormatError("JSON 객체를 찾지 못했습니다")

    def unique_keys(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise LLMFormatError("JSON에 중복 필드가 있습니다")
            obj[key] = value
        return obj

    def reject_constant(_value):
        raise LLMFormatError("JSON에 유한하지 않은 숫자가 있습니다")

    try:
        return json.loads(text[start:end + 1], object_pairs_hook=unique_keys, parse_constant=reject_constant)
    except json.JSONDecodeError as e:
        # 오류 문장에 모델 응답 원문·센터 값을 복사하지 않는다.
        raise LLMFormatError(f"JSON 파싱 실패(행 {e.lineno}, 열 {e.colno})") from e
