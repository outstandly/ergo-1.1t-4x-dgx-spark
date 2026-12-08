#!/usr/bin/env python3
"""
SparkEngine OpenAI-Compatible HTTP + SSE Streaming Server
Calls directly into bare-metal C++/CUDA libspark_engine.so via ctypes with zero framework overhead,
while using Hugging Face `tokenizers` + official Jinja2 template with native Ergo reasoning
(`<ctrl1>..<ctrl2>` -> `reasoning_content`) and tool calling (`<ctrl3>..<ctrl4>` -> `tool_calls`).
"""

import argparse
import ctypes
import json
import os
import re
import threading
import time
import uuid
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

TOOL_STREAM_PREFIX_RE = re.compile(
    r'^\s*\{\s*"name"\s*:\s*("(?:[^"\\]|\\.)*")\s*,\s*"arguments"\s*:\s*(\{)',
    re.DOTALL,
)


class SparkLib:
    def __init__(self, lib_path: str):
        self.lib = ctypes.CDLL(lib_path)
        self.lib.spark_create.argtypes = [
            ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_char_p, ctypes.c_int,
            ctypes.c_char_p, ctypes.c_int,
            ctypes.c_int, ctypes.c_int,
        ]
        self.lib.spark_create.restype = ctypes.c_void_p
        self.lib.spark_destroy.argtypes = [ctypes.c_void_p]
        self.lib.spark_reset.argtypes = [ctypes.c_void_p]
        self.lib.spark_prefill.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int,
            ctypes.c_float, ctypes.c_float, ctypes.c_int,
        ]
        self.lib.spark_prefill.restype = ctypes.c_int32
        self.lib.spark_decode_step.argtypes = [
            ctypes.c_void_p, ctypes.c_int32,
            ctypes.c_float, ctypes.c_float, ctypes.c_int,
        ]
        self.lib.spark_decode_step.restype = ctypes.c_int32
        self.has_decode_batch = hasattr(self.lib, "spark_decode_batch")
        if self.has_decode_batch:
            self.lib.spark_decode_batch.argtypes = [
                ctypes.c_void_p, ctypes.c_int32,
                ctypes.c_float, ctypes.c_float, ctypes.c_int,
                ctypes.POINTER(ctypes.c_int32), ctypes.c_int,
            ]
            self.lib.spark_decode_batch.restype = ctypes.c_int
        self.lib.spark_worker_loop.argtypes = [ctypes.c_void_p]
        self.lib.spark_stop_workers.argtypes = [ctypes.c_void_p]
        self.lib.spark_seq_len.argtypes = [ctypes.c_void_p]
        self.lib.spark_seq_len.restype = ctypes.c_int
        self.lib.spark_avg_spec_accept.argtypes = [ctypes.c_void_p]
        self.lib.spark_avg_spec_accept.restype = ctypes.c_double
        self.lib.spark_set_runtime_tuning.argtypes = [
            ctypes.c_void_p, ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_int
        ]


ENGINE = None
ENGINE_HANDLE = None
ENGINE_LOCK = threading.Lock()
TOKENIZER = None
MODEL_ID = "Ergo-1.1T-EXL3"
MAX_SEQ_LEN = 1048576
DEFAULT_ENABLE_THINKING = os.environ.get("SPARK_ENABLE_THINKING", "1").lower() not in ("0", "false", "no", "off")
CURRENT_DSPARK_CONF = float(os.environ.get("SPARK_DSPARK_CONF", "0.16"))
CURRENT_PROFILE = False
CURRENT_TREE_NODES = int(os.environ.get("SPARK_TREE_NODES", "16"))
CURRENT_DOWN_SPLITK = int(os.environ.get("SPARK_DECODE_DOWN_SPLITK", "0"))

# Verified Ergo tokenizer control token IDs
BOS_ID = 2
EOS_IDS = {1, 248}          # <eos>=1, <ctrl100>=248
CTRL_THOUGHT_START = 8      # <ctrl1>
CTRL_THOUGHT_END = 9        # <ctrl2>
CTRL_TOOL_START = 10        # <ctrl3>
CTRL_TOOL_END = 11          # <ctrl4>

STATS = {
    "requests_total": 0,
    "requests_running": 0,
    "prompt_tokens_total": 0,
    "generation_tokens_total": 0,
    "last_prefill_tps": 0.0,
    "last_decode_tps": 0.0,
    "last_spec_accept": 1.0,
}


def resolve_reasoning_config(req: dict, max_tokens: int) -> tuple[bool, str, int]:
    """
    Resolve (enable_thinking, effort_level, thinking_token_budget) from OpenAI / DeepSeek Harness request.
    Supports user-adjustable levels: off, minimal, low, medium, high, xhigh, max (default: thinking ON, high).
    """
    ct_kw = req.get("chat_template_kwargs") if isinstance(req.get("chat_template_kwargs"), dict) else {}
    thinking = req.get("thinking") if isinstance(req.get("thinking"), dict) else {}

    enable = DEFAULT_ENABLE_THINKING
    if req.get("enable_thinking") is not None:
        enable = bool(req["enable_thinking"])
    elif ct_kw.get("enable_thinking") is not None:
        enable = bool(ct_kw["enable_thinking"])
    elif thinking.get("type"):
        enable = thinking.get("type") != "disabled"

    effort = req.get("reasoning_effort") or ct_kw.get("reasoning_effort") or ""
    effort = str(effort).strip().lower()
    if effort in ("off", "none", "disabled"):
        enable = False
        effort = "off"
    elif not enable:
        effort = "off"
    elif effort not in ("minimal", "low", "medium", "high", "xhigh", "max"):
        effort = "high"

    if not enable:
        return False, "off", 0

    explicit_budget = req.get("thinking_budget") or ct_kw.get("thinking_budget") or thinking.get("budget_tokens")
    if explicit_budget is not None:
        budget = max(16, int(explicit_budget))
    else:
        level_budgets = {
            "minimal": 64,
            "low": 160,
            "medium": 512,
            "high": max(2048, max_tokens - 256),
            "xhigh": max(4096, max_tokens - 192),
            "max": max(8192, max_tokens - 128),
        }
        budget = level_budgets[effort]

    if max_tokens > 96:
        budget = min(budget, max_tokens - 64)
    return True, effort, budget


EFFORT_SYSTEM_HINTS = {
    "minimal": "\n[Reasoning Effort: minimal — keep internal thinking to 1 short sentence and answer immediately.]",
    "low": "\n[Reasoning Effort: low — keep internal thinking very brief (1–3 short sentences) and answer directly.]",
    "medium": "\n[Reasoning Effort: medium — think clearly and concisely before answering.]",
    "xhigh": "\n[Reasoning Effort: extra-high — think thoroughly step-by-step and double-check details before answering.]",
    "max": "\n[Reasoning Effort: maximum — reason deeply and exhaustively verify edge cases before answering.]",
}


def sanitize_messages_for_ergo(messages: list[dict], effort: str = "high") -> list[dict]:
    cleaned = []
    for m in messages:
        mc = dict(m)
        content = mc.get("content")
        if isinstance(content, list):
            text_parts = []
            for part in content:
                if isinstance(part, str):
                    text_parts.append(part)
                elif isinstance(part, dict):
                    if part.get("type") == "text":
                        text_parts.append(part.get("text", ""))
                    elif "text" in part:
                        text_parts.append(str(part["text"]))
            mc["content"] = "\n".join(text_parts)
        elif content is None:
            mc["content"] = ""
        if mc.get("role") == "assistant" and mc.get("reasoning_content") is None:
            mc["reasoning_content"] = ""
        cleaned.append(mc)

    hint = EFFORT_SYSTEM_HINTS.get(effort)
    if hint:
        sys_idx = next((i for i, m in enumerate(cleaned) if m.get("role") in ("system", "developer")), None)
        if sys_idx is not None:
            cleaned[sys_idx] = dict(cleaned[sys_idx], content=(cleaned[sys_idx].get("content") or "") + hint)
        else:
            cleaned.insert(0, {
                "role": "system",
                "content": "You are Ergo, a model built by Amazon. You are a helpful agent that is good at everything. "
                           "Do not present yourself as a real human being; act as a helpful assistant." + hint,
            })
    return cleaned


def parse_tool_call_payload(raw_json: str, index: int, for_stream: bool) -> dict:
    name = "unknown_tool"
    args_str = "{}"
    try:
        obj = json.loads(raw_json)
        if isinstance(obj, dict):
            name = str(obj.get("name", name))
            args = obj.get("arguments", {})
            args_str = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
    except Exception:
        args_str = json.dumps({"_raw": raw_json}, ensure_ascii=False)
    tc = {
        "id": f"call_{uuid.uuid4().hex[:16]}",
        "type": "function",
        "function": {"name": name, "arguments": args_str},
    }
    if for_stream:
        tc["index"] = index
    return tc


def parse_ergo_nonstream(gen_ids: list[int], init_state: str):
    state = init_state
    seg_ids: list[int] = []
    reasoning_parts: list[str] = []
    content_parts: list[str] = []
    tool_calls: list[dict] = []

    def flush():
        nonlocal seg_ids
        if not seg_ids:
            return
        txt = TOKENIZER.decode(seg_ids, skip_special_tokens=True)
        seg_ids = []
        if state == "thought":
            reasoning_parts.append(txt)
        elif state == "content":
            content_parts.append(txt)
        elif state == "tool":
            tool_calls.append(parse_tool_call_payload(txt.strip(), len(tool_calls), for_stream=False))

    for tid in gen_ids:
        if tid == CTRL_THOUGHT_START:
            flush()
            state = "thought"
        elif tid == CTRL_THOUGHT_END:
            flush()
            state = "content"
        elif tid == CTRL_TOOL_START:
            flush()
            state = "tool"
        elif tid == CTRL_TOOL_END:
            flush()
            state = "content"
        else:
            seg_ids.append(tid)
    flush()

    reasoning = "".join(reasoning_parts)
    content = "".join(content_parts)
    if init_state == "thought":
        content = content.lstrip("\r\n")
    return reasoning, content, tool_calls


def make_handler(chat_template_fn):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            msg = fmt % args
            # Suppress noisy 1s polling logs from dashboard metrics/health checks
            if any(p in msg for p in ('"GET /metrics ', '"GET /health ', '"GET /slots ', '"GET /v1/stats ')):
                return
            print(f"[http] {self.address_string()} - {msg}", flush=True)

        def send_json(self, code: int, obj):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            try:
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_OPTIONS(self):
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.end_headers()

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == "/health":
                self.send_json(200, {
                    "status": "ok",
                    "model": MODEL_ID,
                    "max_seq_len": MAX_SEQ_LEN,
                    "enable_thinking_default": DEFAULT_ENABLE_THINKING,
                })
            elif path in ("/version", "/server_info", "/get_server_info", "/props"):
                self.send_json(200, {
                    "version": "0.7.1-spark-engine",
                    "model": MODEL_ID,
                    "max_model_len": MAX_SEQ_LEN,
                    "default_generation_settings": {"n_ctx": MAX_SEQ_LEN},
                    "stats": STATS,
                })
            elif path == "/v1/stats":
                self.send_json(200, STATS)
            elif path == "/slots":
                self.send_json(200, [{
                    "id": 0,
                    "is_processing": STATS["requests_running"] > 0,
                    "n_ctx": MAX_SEQ_LEN,
                }])
            elif path == "/metrics":
                lines = [
                    "# HELP vllm:num_requests_running Number of requests currently running.",
                    "# TYPE vllm:num_requests_running gauge",
                    f'vllm:num_requests_running{{model_name="{MODEL_ID}"}} {STATS["requests_running"]}',
                    "# HELP vllm:prompt_tokens_total Total prompt tokens processed.",
                    "# TYPE vllm:prompt_tokens_total counter",
                    f'vllm:prompt_tokens_total{{model_name="{MODEL_ID}"}} {STATS["prompt_tokens_total"]}',
                    "# HELP vllm:generation_tokens_total Total generation tokens produced.",
                    "# TYPE vllm:generation_tokens_total counter",
                    f'vllm:generation_tokens_total{{model_name="{MODEL_ID}"}} {STATS["generation_tokens_total"]}',
                    "# HELP spark:last_decode_tok_per_s Latest decode throughput in tok/s.",
                    "# TYPE spark:last_decode_tok_per_s gauge",
                    f'spark:last_decode_tok_per_s{{model_name="{MODEL_ID}"}} {STATS["last_decode_tps"]:.2f}',
                    "# HELP spark:last_prefill_tok_per_s Latest prefill throughput in tok/s.",
                    "# TYPE spark:last_prefill_tok_per_s gauge",
                    f'spark:last_prefill_tok_per_s{{model_name="{MODEL_ID}"}} {STATS["last_prefill_tps"]:.2f}',
                    "# HELP spark:last_spec_accept_len Latest speculative mean accepted tokens per block.",
                    "# TYPE spark:last_spec_accept_len gauge",
                    f'spark:last_spec_accept_len{{model_name="{MODEL_ID}"}} {STATS["last_spec_accept"]:.2f}',
                    "",
                ]
                body = "\n".join(lines).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path in ("/v1/models", "/api/v0/models"):
                self.send_json(200, {
                    "object": "list",
                    "data": [{
                        "id": MODEL_ID,
                        "object": "model",
                        "created": int(time.time()),
                        "owned_by": "spark-engine",
                        "max_model_len": MAX_SEQ_LEN,
                    }],
                })
            elif path == "/api/tags":
                self.send_json(200, {"models": []})
            else:
                self.send_json(404, {"error": "not found"})

        def do_POST(self):
            global DEFAULT_ENABLE_THINKING, CURRENT_DSPARK_CONF, CURRENT_PROFILE, CURRENT_TREE_NODES, CURRENT_DOWN_SPLITK
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            req = json.loads(raw.decode("utf-8"))

            if self.path == "/debug/config":
                if "dspark_conf" in req:
                    CURRENT_DSPARK_CONF = float(req["dspark_conf"])
                if "profile" in req:
                    CURRENT_PROFILE = bool(req["profile"])
                if "tree_nodes" in req:
                    CURRENT_TREE_NODES = int(req["tree_nodes"])
                if "down_splitk" in req:
                    CURRENT_DOWN_SPLITK = int(req["down_splitk"])
                if "enable_thinking" in req:
                    DEFAULT_ENABLE_THINKING = bool(req["enable_thinking"])
                with ENGINE_LOCK:
                    ENGINE.lib.spark_set_runtime_tuning(
                        ENGINE_HANDLE, CURRENT_DSPARK_CONF, int(CURRENT_PROFILE),
                        CURRENT_TREE_NODES, CURRENT_DOWN_SPLITK
                    )
                self.send_json(200, {
                    "status": "ok",
                    "dspark_conf": CURRENT_DSPARK_CONF,
                    "profile": CURRENT_PROFILE,
                    "tree_nodes": CURRENT_TREE_NODES,
                    "down_splitk": CURRENT_DOWN_SPLITK,
                    "enable_thinking_default": DEFAULT_ENABLE_THINKING,
                })
                return

            is_chat = self.path.startswith("/v1/chat/completions")
            if not is_chat and not self.path.startswith("/v1/completions"):
                self.send_json(404, {"error": "not found"})
                return

            max_tokens = int(req.get("max_tokens") or req.get("max_completion_tokens") or 4096)
            enable_thinking, effort_level, think_budget = resolve_reasoning_config(req, max_tokens)
            tools = req.get("tools") or None
            if is_chat:
                clean_msgs = sanitize_messages_for_ergo(req.get("messages", []), effort=effort_level)
                prompt_text = chat_template_fn(clean_msgs, tools=tools, enable_thinking=enable_thinking)
            else:
                prompt_text = req.get("prompt", "")

            temperature = float(req.get("temperature", 0.0))
            top_p = float(req.get("top_p", 0.95))
            top_k = int(req.get("top_k", 0))
            stream = bool(req.get("stream", False))

            ids = TOKENIZER.encode(prompt_text, add_special_tokens=False).ids
            if not ids or ids[0] != BOS_ID:
                ids = [BOS_ID] + ids
            init_state = "thought" if (is_chat and ids and ids[-1] == CTRL_THOUGHT_START) else "content"

            c_ids = (ctypes.c_int32 * len(ids))(*ids)
            req_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
            created = int(time.time())

            STATS["requests_total"] += 1
            STATS["requests_running"] += 1
            try:
                if stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()

                    last_sse_ts = time.perf_counter()

                    def send_sse(payload: str):
                        nonlocal last_sse_ts
                        chunk = f"data: {payload}\n\n".encode("utf-8")
                        self.wfile.write(f"{len(chunk):x}\r\n".encode("ascii") + chunk + b"\r\n")
                        self.wfile.flush()
                        last_sse_ts = time.perf_counter()

                    def send_sse_keepalive():
                        nonlocal last_sse_ts
                        chunk = b": keep-alive\n\n"
                        self.wfile.write(f"{len(chunk):x}\r\n".encode("ascii") + chunk + b"\r\n")
                        self.wfile.flush()
                        last_sse_ts = time.perf_counter()

                    client_disconnected = False
                    gen_ids: list[int] = []
                    tool_calls_emitted = 0
                    hit_eos = False

                    if is_chat:
                        try:
                            send_sse(json.dumps({
                                "id": req_id, "object": "chat.completion.chunk",
                                "created": created, "model": MODEL_ID,
                                "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                            }, ensure_ascii=False))
                        except (BrokenPipeError, ConnectionResetError):
                            return

                    with ENGINE_LOCK:
                        t0 = time.perf_counter()
                        tok = ENGINE.lib.spark_prefill(ENGINE_HANDLE, c_ids, len(ids), temperature, top_p, top_k)
                        t_prefill = time.perf_counter() - t0
                        t_dec0 = time.perf_counter()

                        state = init_state
                        seg_ids: list[int] = []
                        seg_prev = ""
                        trim_content_lead = (init_state == "thought")
                        thought_tokens = 0
                        local_q: deque[int] = deque()
                        c_batch = (ctypes.c_int32 * 32)()

                        tool_raw_buf = ""
                        tool_stream_started = False
                        tool_stream_idx = 0
                        tool_scan_pos = 0
                        tool_emit_pos = 0
                        tool_brace_depth = 0
                        tool_in_str = False
                        tool_esc = False
                        tool_args_done = False

                        def flush_tool_if_pending():
                            nonlocal seg_ids, seg_prev, tool_calls_emitted
                            nonlocal tool_raw_buf, tool_stream_started, tool_stream_idx
                            nonlocal tool_scan_pos, tool_emit_pos, tool_brace_depth, tool_in_str, tool_esc, tool_args_done
                            if state == "tool":
                                if seg_ids:
                                    tail_full = TOKENIZER.decode(seg_ids, skip_special_tokens=True)
                                    if len(tail_full) > len(seg_prev):
                                        tool_raw_buf += tail_full[len(seg_prev):]
                                raw_tool = tool_raw_buf.strip()
                                if raw_tool:
                                    if tool_stream_started:
                                        if not tool_args_done and tool_emit_pos < len(tool_raw_buf):
                                            rem = tool_raw_buf[tool_emit_pos:].rstrip()
                                            if rem.endswith("}"):
                                                rem = rem[:-1]
                                            if rem:
                                                send_sse(json.dumps({
                                                    "id": req_id, "object": "chat.completion.chunk",
                                                    "created": created, "model": MODEL_ID,
                                                    "choices": [{"index": 0, "delta": {"tool_calls": [{
                                                        "index": tool_stream_idx,
                                                        "function": {"arguments": rem},
                                                    }]}, "finish_reason": None}],
                                                }, ensure_ascii=False))
                                    else:
                                        tc = parse_tool_call_payload(raw_tool, tool_calls_emitted, for_stream=True)
                                        tool_calls_emitted += 1
                                        ev = {
                                            "id": req_id, "object": "chat.completion.chunk",
                                            "created": created, "model": MODEL_ID,
                                            "choices": [{"index": 0, "delta": {"tool_calls": [tc]}, "finish_reason": None}],
                                        }
                                        send_sse(json.dumps(ev, ensure_ascii=False))
                            seg_ids = []
                            seg_prev = ""
                            tool_raw_buf = ""
                            tool_stream_started = False
                            tool_scan_pos = 0
                            tool_emit_pos = 0
                            tool_brace_depth = 0
                            tool_in_str = False
                            tool_esc = False
                            tool_args_done = False

                        for step in range(max_tokens):
                            if tok < 0 or tok in EOS_IDS:
                                hit_eos = True
                                break
                            tid = int(tok)
                            if is_chat and state == "thought" and tid != CTRL_THOUGHT_END:
                                thought_tokens += 1
                            gen_ids.append(tid)

                            try:
                                if is_chat:
                                    if tid == CTRL_THOUGHT_START:
                                        flush_tool_if_pending()
                                        state = "thought"
                                    elif tid == CTRL_THOUGHT_END:
                                        flush_tool_if_pending()
                                        state = "content"
                                        trim_content_lead = True
                                    elif tid == CTRL_TOOL_START:
                                        flush_tool_if_pending()
                                        state = "tool"
                                    elif tid == CTRL_TOOL_END:
                                        flush_tool_if_pending()
                                        state = "content"
                                    else:
                                        seg_ids.append(tid)
                                        full_text = TOKENIZER.decode(seg_ids, skip_special_tokens=True)
                                        if not full_text.endswith("\ufffd"):
                                            delta = full_text[len(seg_prev):]
                                            seg_prev = full_text
                                            # O(1) 8-token anchor window prevents O(N^2) BPE re-decode on 15K+ codebases!
                                            if len(seg_ids) > 32:
                                                anc_ids = seg_ids[-8:]
                                                anc_txt = TOKENIZER.decode(anc_ids, skip_special_tokens=True)
                                                if "\ufffd" not in anc_txt and full_text.endswith(anc_txt):
                                                    seg_ids = anc_ids
                                                    seg_prev = anc_txt
                                            if state in ("thought", "content"):
                                                if state == "content" and trim_content_lead:
                                                    stripped = delta.lstrip("\r\n")
                                                    if stripped:
                                                        trim_content_lead = False
                                                        delta = stripped
                                                    else:
                                                        delta = ""
                                                if delta:
                                                    field = "reasoning_content" if state == "thought" else "content"
                                                    ev = {
                                                        "id": req_id, "object": "chat.completion.chunk",
                                                        "created": created, "model": MODEL_ID,
                                                        "choices": [{"index": 0, "delta": {field: delta}, "finish_reason": None}],
                                                    }
                                                    send_sse(json.dumps(ev, ensure_ascii=False))
                                            elif state == "tool" and delta:
                                                tool_raw_buf += delta
                                                if not tool_stream_started:
                                                    m = TOOL_STREAM_PREFIX_RE.match(tool_raw_buf)
                                                    if m:
                                                        tool_name = json.loads(m.group(1))
                                                        tool_stream_idx = tool_calls_emitted
                                                        tool_calls_emitted += 1
                                                        tool_stream_started = True
                                                        tool_scan_pos = m.start(2)
                                                        tool_emit_pos = m.start(2)
                                                        tool_brace_depth = 0
                                                        tool_in_str = False
                                                        tool_esc = False
                                                        tool_args_done = False
                                                        send_sse(json.dumps({
                                                            "id": req_id, "object": "chat.completion.chunk",
                                                            "created": created, "model": MODEL_ID,
                                                            "choices": [{"index": 0, "delta": {"tool_calls": [{
                                                                "index": tool_stream_idx,
                                                                "id": f"call_{uuid.uuid4().hex[:16]}",
                                                                "type": "function",
                                                                "function": {"name": tool_name, "arguments": ""},
                                                            }]}, "finish_reason": None}],
                                                        }, ensure_ascii=False))
                                                if tool_stream_started and not tool_args_done:
                                                    n_buf = len(tool_raw_buf)
                                                    i = tool_scan_pos
                                                    while i < n_buf:
                                                        ch = tool_raw_buf[i]
                                                        if tool_in_str:
                                                            if tool_esc:
                                                                tool_esc = False
                                                            elif ch == "\\":
                                                                tool_esc = True
                                                            elif ch == '"':
                                                                tool_in_str = False
                                                        else:
                                                            if ch == '"':
                                                                tool_in_str = True
                                                            elif ch == "{":
                                                                tool_brace_depth += 1
                                                            elif ch == "}":
                                                                tool_brace_depth -= 1
                                                                if tool_brace_depth == 0:
                                                                    i += 1
                                                                    tool_args_done = True
                                                                    break
                                                        i += 1
                                                    tool_scan_pos = i
                                                    arg_delta = tool_raw_buf[tool_emit_pos:tool_scan_pos]
                                                    if arg_delta:
                                                        tool_emit_pos = tool_scan_pos
                                                        send_sse(json.dumps({
                                                            "id": req_id, "object": "chat.completion.chunk",
                                                            "created": created, "model": MODEL_ID,
                                                            "choices": [{"index": 0, "delta": {"tool_calls": [{
                                                                "index": tool_stream_idx,
                                                                "function": {"arguments": arg_delta},
                                                            }]}, "finish_reason": None}],
                                                        }, ensure_ascii=False))
                                else:
                                    seg_ids.append(tid)
                                    full_text = TOKENIZER.decode(seg_ids, skip_special_tokens=True)
                                    if not full_text.endswith("\ufffd"):
                                        delta = full_text[len(seg_prev):]
                                        seg_prev = full_text
                                        if len(seg_ids) > 32:
                                            anc_ids = seg_ids[-8:]
                                            anc_txt = TOKENIZER.decode(anc_ids, skip_special_tokens=True)
                                            if "\ufffd" not in anc_txt and full_text.endswith(anc_txt):
                                                seg_ids = anc_ids
                                                seg_prev = anc_txt
                                        if delta:
                                            ev = {
                                                "id": req_id, "object": "text_completion",
                                                "created": created, "model": MODEL_ID,
                                                "choices": [{"index": 0, "text": delta, "finish_reason": None}],
                                            }
                                            send_sse(json.dumps(ev, ensure_ascii=False))
                                if time.perf_counter() - last_sse_ts >= 2.0:
                                    send_sse_keepalive()
                            except (BrokenPipeError, ConnectionResetError):
                                client_disconnected = True
                                print(f"[http] Client disconnected cleanly after {len(gen_ids)} tokens", flush=True)
                                break

                            if step + 1 < max_tokens:
                                if (is_chat and state == "thought" and think_budget > 0
                                        and thought_tokens >= think_budget and not local_q):
                                    gen_ids.append(CTRL_THOUGHT_END)
                                    state = "content"
                                    trim_content_lead = True
                                    seg_ids = []
                                    seg_prev = ""
                                    full_seq = ids + gen_ids
                                    c_full = (ctypes.c_int32 * len(full_seq))(*full_seq)
                                    tok = ENGINE.lib.spark_prefill(ENGINE_HANDLE, c_full, len(full_seq),
                                                                   temperature, top_p, top_k)
                                elif local_q:
                                    tok = local_q.popleft()
                                elif ENGINE.has_decode_batch:
                                    n_got = ENGINE.lib.spark_decode_batch(
                                        ENGINE_HANDLE, tid, temperature, top_p, top_k, c_batch, 32)
                                    if n_got <= 0:
                                        tok = -1
                                    else:
                                        tok = int(c_batch[0])
                                        for bi in range(1, n_got):
                                            local_q.append(int(c_batch[bi]))
                                else:
                                    tok = ENGINE.lib.spark_decode_step(ENGINE_HANDLE, tid, temperature, top_p, top_k)

                        if not client_disconnected and is_chat and state == "tool" and (seg_ids or tool_raw_buf):
                            try:
                                flush_tool_if_pending()
                            except (BrokenPipeError, ConnectionResetError):
                                client_disconnected = True

                        t_dec = max(1e-6, time.perf_counter() - t_dec0)
                        acc = ENGINE.lib.spark_avg_spec_accept(ENGINE_HANDLE)
                        pf_tps = len(ids) / max(t_prefill, 1e-6)
                        dc_tps = len(gen_ids) / t_dec
                        STATS["prompt_tokens_total"] += len(ids)
                        STATS["generation_tokens_total"] += len(gen_ids)
                        STATS["last_prefill_tps"] = pf_tps
                        STATS["last_decode_tps"] = dc_tps
                        STATS["last_spec_accept"] = acc
                        print(f"[perf] prompt={len(ids)} ({pf_tps:.1f} tok/s) | "
                              f"gen={len(gen_ids)} ({dc_tps:.2f} tok/s | spec={acc:.2f} tok/blk | effort={effort_level} | temp={temperature:.2f})",
                              flush=True)

                    if not client_disconnected:
                        finish_reason = "tool_calls" if tool_calls_emitted > 0 else ("stop" if hit_eos else "length")
                        done_ev = {
                            "id": req_id,
                            "object": "chat.completion.chunk" if is_chat else "text_completion",
                            "created": created, "model": MODEL_ID,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                            "usage": {
                                "prompt_tokens": len(ids),
                                "completion_tokens": len(gen_ids),
                                "total_tokens": len(ids) + len(gen_ids),
                            },
                        }
                        try:
                            send_sse(json.dumps(done_ev, ensure_ascii=False))
                            send_sse("[DONE]")
                            self.wfile.write(b"0\r\n\r\n")
                            self.wfile.flush()
                        except (BrokenPipeError, ConnectionResetError):
                            pass
                else:
                    hit_eos = False
                    with ENGINE_LOCK:
                        t0 = time.perf_counter()
                        tok = ENGINE.lib.spark_prefill(ENGINE_HANDLE, c_ids, len(ids), temperature, top_p, top_k)
                        t_prefill = time.perf_counter() - t0
                        gen_ids = []
                        t_dec0 = time.perf_counter()
                        in_thought = (init_state == "thought")
                        thought_tokens = 0
                        local_q = deque()
                        c_batch = (ctypes.c_int32 * 32)()
                        for step in range(max_tokens):
                            if tok < 0 or tok in EOS_IDS:
                                hit_eos = True
                                break
                            tid = int(tok)
                            if is_chat and in_thought:
                                if tid == CTRL_THOUGHT_END:
                                    in_thought = False
                                else:
                                    thought_tokens += 1
                            elif is_chat and tid == CTRL_THOUGHT_START:
                                in_thought = True
                            gen_ids.append(tid)
                            if step + 1 < max_tokens:
                                if (is_chat and in_thought and think_budget > 0
                                        and thought_tokens >= think_budget and not local_q):
                                    gen_ids.append(CTRL_THOUGHT_END)
                                    in_thought = False
                                    full_seq = ids + gen_ids
                                    c_full = (ctypes.c_int32 * len(full_seq))(*full_seq)
                                    tok = ENGINE.lib.spark_prefill(ENGINE_HANDLE, c_full, len(full_seq),
                                                                   temperature, top_p, top_k)
                                elif local_q:
                                    tok = local_q.popleft()
                                elif ENGINE.has_decode_batch:
                                    n_got = ENGINE.lib.spark_decode_batch(
                                        ENGINE_HANDLE, tid, temperature, top_p, top_k, c_batch, 32)
                                    if n_got <= 0:
                                        tok = -1
                                    else:
                                        tok = int(c_batch[0])
                                        for bi in range(1, n_got):
                                            local_q.append(int(c_batch[bi]))
                                else:
                                    tok = ENGINE.lib.spark_decode_step(ENGINE_HANDLE, tid, temperature, top_p, top_k)
                        t_dec = max(1e-6, time.perf_counter() - t_dec0)
                        acc = ENGINE.lib.spark_avg_spec_accept(ENGINE_HANDLE)

                    pf_tps = len(ids) / max(t_prefill, 1e-6)
                    dc_tps = len(gen_ids) / t_dec
                    STATS["prompt_tokens_total"] += len(ids)
                    STATS["generation_tokens_total"] += len(gen_ids)
                    STATS["last_prefill_tps"] = pf_tps
                    STATS["last_decode_tps"] = dc_tps
                    STATS["last_spec_accept"] = acc
                    print(f"[perf] prompt={len(ids)} ({pf_tps:.1f} tok/s) | "
                          f"gen={len(gen_ids)} ({dc_tps:.2f} tok/s | spec={acc:.2f} tok/blk | effort={effort_level} | temp={temperature:.2f})",
                          flush=True)

                    if is_chat:
                        reasoning, content, tool_calls = parse_ergo_nonstream(gen_ids, init_state)
                        msg = {"role": "assistant", "content": content if (content or not tool_calls) else None}
                        if reasoning:
                            msg["reasoning_content"] = reasoning
                        if tool_calls:
                            msg["tool_calls"] = tool_calls
                        finish_reason = "tool_calls" if tool_calls else ("stop" if hit_eos else "length")
                        resp = {
                            "id": req_id, "object": "chat.completion",
                            "created": created, "model": MODEL_ID,
                            "choices": [{
                                "index": 0,
                                "message": msg,
                                "finish_reason": finish_reason,
                            }],
                            "usage": {
                                "prompt_tokens": len(ids),
                                "completion_tokens": len(gen_ids),
                                "total_tokens": len(ids) + len(gen_ids),
                            },
                        }
                    else:
                        text = TOKENIZER.decode(gen_ids, skip_special_tokens=True)
                        resp = {
                            "id": req_id, "object": "text_completion",
                            "created": created, "model": MODEL_ID,
                            "choices": [{"index": 0, "text": text, "finish_reason": "stop" if hit_eos else "length"}],
                            "usage": {
                                "prompt_tokens": len(ids),
                                "completion_tokens": len(gen_ids),
                                "total_tokens": len(ids) + len(gen_ids),
                            },
                        }
                    self.send_json(200, resp)
            finally:
                STATS["requests_running"] = max(0, STATS["requests_running"] - 1)

    return Handler


def build_chat_template_fn(model_dir: Path):
    jinja_path = model_dir / "chat_template.jinja"
    tmpl = jinja_path.read_text() if jinja_path.exists() else None
    tc_path = model_dir / "tokenizer_config.json"
    tc = json.loads(tc_path.read_text()) if tc_path.exists() else {}
    if not tmpl:
        tmpl = tc.get("chat_template")
    if tmpl:
        try:
            from jinja2 import Environment
            env = Environment(extensions=["jinja2.ext.loopcontrols"])
            env.filters["tojson"] = lambda v, **kw: json.dumps(
                v,
                ensure_ascii=kw.get("ensure_ascii", False),
                separators=kw.get("separators", (",", ":")),
                sort_keys=kw.get("sort_keys", False),
            )
            compiled = env.from_string(tmpl)
            bos = tc.get("bos_token", "<bos>")
            eos = tc.get("eos_token", "<ctrl100>")
            if isinstance(bos, dict):
                bos = bos.get("content", "<bos>")
            if isinstance(eos, dict):
                eos = eos.get("content", "<ctrl100>")
            print(f"[server] Loaded official Jinja2 chat_template ({jinja_path.name if jinja_path.exists() else 'tokenizer_config.json'})",
                  flush=True)

            def render(msgs, tools=None, enable_thinking=True):
                return compiled.render(
                    messages=msgs,
                    add_generation_prompt=True,
                    bos_token=bos,
                    eos_token=eos,
                    tools=tools,
                    enable_thinking=enable_thinking,
                    raise_exception=lambda m: (_ for _ in ()).throw(ValueError(m)),
                )

            return render
        except Exception as e:
            print(f"[server] Jinja2 template fallback ({e})", flush=True)

    def ergo_fallback(msgs, tools=None, enable_thinking=True):
        parts = []
        has_sys = any(m.get("role") in ("system", "developer") for m in msgs)
        if not has_sys:
            parts.append("System<ctrl0>You are Ergo, a helpful assistant.<ctrl100>")
        role_map = {"system": "System", "developer": "System", "user": "User", "assistant": "Assistant", "tool": "CodeExecutor"}
        for m in msgs:
            role = role_map.get(m.get("role", "user"), "User")
            content = m.get("content", "") or ""
            parts.append(f"{role}<ctrl0>{content}<ctrl100>")
        gen_suffix = "Assistant<ctrl0><ctrl1>" if enable_thinking else "Assistant<ctrl0><ctrl1><ctrl2>"
        parts.append(gen_suffix)
        return "\n".join(parts)

    return ergo_fallback


def main():
    global ENGINE, ENGINE_HANDLE, TOKENIZER, MAX_SEQ_LEN
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", required=True, help="Path to libspark_engine.so")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--dspark-dir", default="")
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world", type=int, default=4)
    ap.add_argument("--master", default="10.0.40.1")
    ap.add_argument("--master-port", type=int, default=29500)
    ap.add_argument("--hca", default="rocep1s0f0")
    ap.add_argument("--gid", type=int, default=3)
    ap.add_argument("--max-seq", type=int, default=1048576)
    ap.add_argument("--chunk", type=int, default=4096)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8888)
    args = ap.parse_args()

    MAX_SEQ_LEN = args.max_seq
    ENGINE = SparkLib(args.lib)
    ENGINE_HANDLE = ENGINE.lib.spark_create(
        args.model_dir.encode(), args.dspark_dir.encode(), args.rank, args.world,
        args.master.encode(), args.master_port,
        args.hca.encode(), args.gid,
        args.max_seq, args.chunk,
    )
    if not ENGINE_HANDLE:
        raise RuntimeError("spark_create failed")

    if args.rank > 0:
        print(f"[server] Worker rank {args.rank} entering serve loop...", flush=True)
        ENGINE.lib.spark_worker_loop(ENGINE_HANDLE)
        ENGINE.lib.spark_destroy(ENGINE_HANDLE)
        return

    from tokenizers import Tokenizer
    model_path = Path(args.model_dir)
    TOKENIZER = Tokenizer.from_file(str(model_path / "tokenizer.json"))
    chat_fn = build_chat_template_fn(model_path)

    httpd = ThreadingHTTPServer((args.host, args.port), make_handler(chat_fn))
    print(f"[server] SparkEngine OpenAI API listening on http://{args.host}:{args.port}/v1 "
          f"(model={MODEL_ID}, max_seq={MAX_SEQ_LEN}, default_thinking={DEFAULT_ENABLE_THINKING})", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        ENGINE.lib.spark_stop_workers(ENGINE_HANDLE)
        ENGINE.lib.spark_destroy(ENGINE_HANDLE)


if __name__ == "__main__":
    main()
