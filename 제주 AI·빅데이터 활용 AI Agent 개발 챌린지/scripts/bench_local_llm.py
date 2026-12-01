"""공개 질문만 쓰는 로컬 추론 실험: schema 대 json, 형식·정답·실행·시간을 별도 측정.

python scripts/bench_local_llm.py --out dist/local_llm_20261114/pilot
모델을 자동으로 받거나 내리지 않는다. 재개는 동일한 지문에서만 --resume으로 허용한다.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import statistics
import sys
import time
from urllib.parse import urlsplit

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from jeju_agent import llm as module
from jeju_agent.agent import JejuAgent
from jeju_agent.llm import LLM, LLMConfig, parse_json
from jeju_agent.llm_plan import validate_plan_response
from jeju_agent.query import Engine


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def memory():
    if os.name != "nt":
        return {}
    class Status(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
            (name, ctypes.c_ulonglong) for name in ("total", "available", "page_total", "page_available", "virtual_total", "virtual_available", "extended")]
    status = Status()
    status.length = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return {}
    return {"ram_bytes": status.total, "available_bytes": status.available}


def gold_fields(spec, expected):
    """정의한 골든 필드만 비교한다. 모든 가능한 동치 SQL의 정답 판정은 아니다."""
    result = {}
    for field, value in expected.items():
        got = getattr(spec, field)
        if field in {"start", "end"}:
            got = str(got)[:7] if got else None
        if isinstance(value, list):
            result[field] = sorted(got or []) == sorted(value)
        elif isinstance(value, dict):
            result[field] = {k: sorted(v) for k, v in (got or {}).items()} == {k: sorted(v) for k, v in value.items()}
        else:
            result[field] = got == value
    return result


def summarize(rows):
    summary = {}
    for mode in sorted({row["format"] for row in rows}):
        group = [row for row in rows if row["format"] == mode]
        latency = sorted(row["wall_s"] for row in group)
        summary[mode] = {"n": len(group), **{name: sum(bool(r.get(name)) for r in group) for name in
                                           ("json_valid", "schema_valid", "gold_match", "success")},
                         "wrong_valid_schema": sum(bool(r.get("schema_valid")) and not r.get("gold_match", False) for r in group),
                         "executable_success_count": sum(bool(r.get("executable")) for r in group),
                         "wall_median_s": statistics.median(latency),
                         "wall_p95_nearest_rank_s": latency[max(0, math.ceil(.95 * len(latency))-1)],
                         "truncated": sum(r["stats"].get("outcome") == "truncated" for r in group)}
    return summary


class BenchLLM(LLM):
    mode = "schema"
    def chat_json(self, system, user, schema=None):
        self.json_valid = self.schema_valid = False
        self.prompt_sha256 = digest([system, user])
        self.response_text = self.chat(system, user, json_mode=True, schema=schema if self.mode == "schema" else None)
        obj = parse_json(self.response_text)
        self.json_valid = True
        validate_plan_response(obj, schema)
        self.schema_valid = True
        return obj


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="qwen3.5:4b")
    parser.add_argument("--host", default="http://127.0.0.1:11434")
    parser.add_argument("--formats", nargs="+", choices=("schema", "json"), default=["schema", "json"])
    parser.add_argument("--limit", type=int, default=4)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--num-ctx", type=int, default=3072)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=int, default=90)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if urlsplit(args.host).hostname not in {"127.0.0.1", "localhost", "::1"}:
        parser.error("실험은 loopback Ollama만 허용합니다")
    if min(args.limit, args.repeat, args.num_ctx, args.max_tokens, args.timeout) <= 0:
        parser.error("질문 수·반복·문맥·출력·시간은 양수여야 합니다")
    cases = json.loads((ROOT / "tests/eval_local_llm.json").read_text(encoding="utf-8"))[:args.limit]
    host = args.host.rstrip("/")
    get = lambda path: requests.get(host + "/api/" + path, timeout=4).json()
    tags, loaded, version = get("tags"), get("ps"), get("version")
    model = next((m for m in tags["models"] if m["name"] == args.model), None)
    if model is None:
        parser.error("이미 설치된 모델을 정확한 태그로 지정하세요. 자동 다운로드하지 않습니다")
    current = next((m for m in loaded.get("models", []) if m["name"] == args.model), {})
    before = memory()
    if before.get("available_bytes", 2**40) < 1024**3 and (not current or current.get("context_length", 0) < args.num_ctx):
        parser.error("여유 메모리가 1GiB 미만이라 모델 적재·문맥 확장을 중단합니다. 실행 중인 모델과 같은 문맥만 측정하세요")
    config = {key: value for key, value in vars(args).items() if key not in {"out", "resume"}}
    sources = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in
               ("src/jeju_agent/llm.py", "src/jeju_agent/agent.py", "src/jeju_agent/llm_plan.py",
                "src/jeju_agent/query.py", "src/jeju_agent/semantic.py", "scripts/bench_local_llm.py",
                "src/jeju_agent/plan_examples.json")}
    identity = {"config": config, "case_sha256": digest(cases), "sources": sources,
                "db_sha256": hashlib.sha256((ROOT / "data/jeju.duckdb").read_bytes()).hexdigest(),
                "model_digest": model["digest"], "ollama_version": version}
    fingerprint = digest(identity)
    args.out.mkdir(parents=True, exist_ok=True)
    manifest_file, rows_file = args.out / "manifest.json", args.out / "rows.jsonl"
    rows = []
    if manifest_file.exists():
        if not args.resume or json.loads(manifest_file.read_text(encoding="utf-8"))["fingerprint"] != fingerprint:
            parser.error("기존 결과와 혼합하지 않습니다. 새 출력 폴더 또는 같은 조건의 --resume을 사용하세요")
        rows = [json.loads(line) for line in rows_file.read_text(encoding="utf-8").splitlines()] if rows_file.exists() else []
    else:
        manifest = {"fingerprint": fingerprint, **identity, "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "hardware": {"os": platform.system(), "cpu": platform.processor(), "logical_cpus": os.cpu_count(), **before},
                    "model": {key: model.get(key) for key in ("name", "size", "digest", "details")},
                    "loaded_before": {key: current.get(key) for key in ("size", "size_vram", "context_length")},
                    "measurement": "non-streaming wall time; provider-reported phases; not TTFT, cold start or peak process RAM"}
        manifest_file.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    module.USAGE_LOG = args.out / "usage.jsonl"
    llm = BenchLLM(LLMConfig(backend="ollama", host=host, model=args.model, num_ctx=args.num_ctx,
                           max_tokens=args.max_tokens, timeout=args.timeout, seed=args.seed, api_key=None))
    engine = Engine(ROOT / "data/jeju.duckdb")
    agent = JejuAgent(engine, llm)
    done = {(r["repeat"], r["case_id"], r["format"]) for r in rows}
    try:
        for repeat in range(args.repeat):
            for index, case in enumerate(cases):
                order = args.formats if (index + repeat) % 2 == 0 else list(reversed(args.formats))
                for mode in order:
                    if (repeat, case["id"], mode) in done:
                        continue
                    if memory().get("available_bytes", 2**40) < 256 * 1024**2:
                        raise RuntimeError("여유 메모리가 256MiB 미만이라 실험 중단. 부분 결과는 보존됩니다")
                    llm.mode = mode
                    llm.response_text = ""
                    row = {"repeat": repeat, "case_id": case["id"], "q": case["q"], "format": mode,
                           "json_valid": False, "schema_valid": False, "gold_match": False, "success": False}
                    start = time.perf_counter()
                    try:
                        specs, _, oos = agent._plan_llm(case["q"])
                        if case.get("out_of_scope"):
                            row["gold_match"] = bool(oos and not specs)
                            row["success"] = row["gold_match"]
                        elif not oos and len(specs) == 1:
                            result = engine.run(specs[0])
                            row["gold_fields"] = gold_fields(result.spec, case["expected"])
                            row["gold_match"] = all(row["gold_fields"].values())
                            row["executable"], row["result_rows"] = True, len(result.df)
                            row["success"] = row["gold_match"] and not result.df.empty
                    except Exception as error:
                        row["error_type"] = type(error).__name__
                    row.update(wall_s=round(time.perf_counter()-start, 6), json_valid=llm.json_valid,
                               schema_valid=llm.schema_valid, stats=llm.last_stats,
                               prompt_sha256=llm.prompt_sha256, response=llm.response_text, memory_after=memory())
                    rows.append(row)
                    with rows_file.open("a", encoding="utf-8") as file:
                        file.write(json.dumps(row, ensure_ascii=False) + "\n")
                    print(f"{case['id']} · {mode} · {row['wall_s']:.1f}s · schema={row['schema_valid']} · gold={row['gold_match']}", flush=True)
    finally:
        engine.close()
        (args.out / "summary.json").write_text(json.dumps(summarize(rows), ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summarize(rows), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
