#!/usr/bin/env python3
"""
Apples-to-apples OpenAI HTTP benchmark for SparkEngine vs DeepSeek V4.1 Flash on :8888/v1.
Measures:
  1. Single-stream prose decode (tok/s, TTFT)
  2. Single-stream coding decode (tok/s, TTFT)
  3. Long-prompt prefill (4K, 16K, 32K tokens -> TTFT & prefill tok/s)
"""

import argparse
import json
import time
import urllib.request


def get_model_id(base_url: str) -> str:
    with urllib.request.urlopen(f"{base_url}/models", timeout=15) as r:
        data = json.loads(r.read().decode())
    return data["data"][0]["id"]


def run_stream(base_url: str, model_id: str, prompt: str, max_tokens: int, temperature: float = 0.0):
    payload = json.dumps({
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    t_first = None
    chunks = 0
    usage = None
    text_parts = []
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data: "):
                continue
            body = line[6:]
            if body == "[DONE]":
                break
            ev = json.loads(body)
            if ev.get("usage"):
                usage = ev["usage"]
            choices = ev.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                c = delta.get("content") or delta.get("reasoning_content") or ""
                if c:
                    if t_first is None:
                        t_first = time.perf_counter()
                    chunks += 1
                    text_parts.append(c)
    t1 = time.perf_counter()
    ttft = (t_first - t0) if t_first else (t1 - t0)
    decode_s = max(1e-6, (t1 - t_first) if t_first else 1e-6)
    prompt_toks = usage.get("prompt_tokens", 0) if usage else 0
    comp_toks = usage.get("completion_tokens", chunks) if usage else chunks
    # Fallback estimate if streaming server didn't emit usage
    if comp_toks == 0:
        comp_toks = chunks
    return {
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "ttft_s": round(ttft, 3),
        "prefill_tps": round(prompt_toks / max(ttft, 1e-6), 1) if prompt_toks else 0.0,
        "decode_tps": round(max(comp_toks - 1, 1) / decode_s, 2),
        "sample": "".join(text_parts)[:120].replace("\n", " "),
    }


def make_long_prompt(target_words: int) -> str:
    para = (
        "Distributed inference across unified-memory nodes requires careful balance between "
        "memory bandwidth, tensor-core compute utilization, and RDMA all-reduce latency. "
        "Hybrid sliding-window attention reduces global KV cache pressure while preserving "
        "long-range reasoning fidelity across multi-file software engineering repositories. "
    )
    reps = max(1, target_words // len(para.split()))
    return (para * reps) + "\n\nSummarize the main architectural takeaway in one concise sentence."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8888/v1")
    ap.add_argument("--out", default="")
    ap.add_argument("--max-decode", type=int, default=256)
    args = ap.parse_args()

    model_id = get_model_id(args.base_url)
    print(f"=== Benchmarking {model_id} at {args.base_url} ===", flush=True)
    results = {"model_id": model_id, "timestamp": time.time(), "tests": {}}

    # 1. Prose decode
    r = run_stream(
        args.base_url, model_id,
        "Write a clear, detailed technical explanation of how RoCEv2 RDMA works over 100GbE switches.",
        args.max_decode,
    )
    results["tests"]["decode_prose"] = r
    print(f"[prose ] gen={r['completion_tokens']} tok | decode={r['decode_tps']} tok/s | TTFT={r['ttft_s']}s", flush=True)

    # 2. Coding decode
    r = run_stream(
        args.base_url, model_id,
        "Write a complete, well-commented C++20 thread-safe lock-free ring buffer with unit tests.",
        args.max_decode,
    )
    results["tests"]["decode_code"] = r
    print(f"[code  ] gen={r['completion_tokens']} tok | decode={r['decode_tps']} tok/s | TTFT={r['ttft_s']}s", flush=True)

    # 3. Prefill scaling: ~4K and ~16K tokens
    for label, words in [("prefill_4k", 2800), ("prefill_16k", 11200)]:
        r = run_stream(args.base_url, model_id, make_long_prompt(words), 32)
        results["tests"][label] = r
        print(f"[{label:11s}] prompt={r['prompt_tokens']} tok | TTFT={r['ttft_s']}s | prefill={r['prefill_tps']} tok/s", flush=True)

    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Saved results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
