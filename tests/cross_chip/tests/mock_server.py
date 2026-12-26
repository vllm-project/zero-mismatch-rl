#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Mock of the vLLM endpoints the cross_chip client uses (tests only). Binds port 0 (the OS
picks a free port) and prints it on the first stdout line.
Modes (argv[1]): exact | default | exact_drop_lp | exact_hits_grow | exact_no_counter
  exact:   deterministic, batch-invariant; echo logprobs == decode logprobs
  default: decode logprob depends on how many requests are in flight, echo differs
  exact_drop_lp: one decode log-prob is null
  exact_hits_grow: /metrics prefix_cache_hits grows on every request
  exact_no_counter: /metrics has no prefix-cache hit counter
"""
import http.server, json, sys, threading
mode = sys.argv[1]
inflight = [0]; hits = [0.0]; lock = threading.Lock()
def lp(ctx): return -((sum(ctx) * 2654435761) % 1000) / 997.0
def nxt(ctx): return (sum(ctx) * 31 + len(ctx)) % 5000
class H(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"
    def log_message(self, *a): pass
    def do_GET(self):
        if mode == "exact_no_counter":
            b = b"vllm:num_requests_running 0\n"
        else:
            b = f'vllm:prefix_cache_hits_total{{engine="0"}} {hits[0]}\nvllm:prefix_cache_queries_total{{engine="0"}} 9.0\n'.encode()
        self.send_response(200); self.end_headers(); self.wfile.write(b)
    def do_POST(self):
        d = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if mode == "exact_hits_grow":
            hits[0] += 1
        if self.path == "/tokenize":
            out = {"tokens": [ord(c) % 5000 for c in d["prompt"]]}
        elif d.get("echo"):
            p = d["prompt"]; pre = [0]
            for t in p: pre.append(pre[-1] + t)   # lp() only needs the prefix sum
            f = lambda i: -((pre[i] * 2654435761) % 1000) / 997.0
            tl = [None] + [f(i) + (1e-3 if mode == "default" else 0.0) for i in range(1, len(p))] + [f(len(p))]
            out = {"choices": [{"logprobs": {"token_logprobs": tl}}]}
        else:
            with lock: inflight[0] += 1; k = inflight[0]
            ctx = list(d["prompt"]); self.send_response(200); self.end_headers()
            for i in range(d["max_tokens"]):
                t = nxt(ctx); v = lp(ctx)
                if mode == "default": v += 1e-5 + 1e-4 * (k % 3)
                if mode == "exact_drop_lp" and i == 3: v = None
                ctx.append(t)
                ch = {"choices": [{"logprobs": {"tokens": [f"token_id:{t}"], "token_logprobs": [v]},
                                   "finish_reason": "length" if i == d["max_tokens"] - 1 else None}]}
                self.wfile.write(f"data: {json.dumps(ch)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")
            with lock: inflight[0] -= 1
            return
        b = json.dumps(out).encode(); self.send_response(200); self.end_headers(); self.wfile.write(b)
http.server.ThreadingHTTPServer.request_queue_size = 256
s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
print(s.server_address[1], flush=True); s.serve_forever()
