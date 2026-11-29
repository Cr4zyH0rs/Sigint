"""Issue #13 check: how late do explanations land when Ollama hangs?

Time-scaled simulation (all times / 100, so 100 windows take ~15 s instead of 25 min):
windows every 0.15 s (15 s), and a mock Ollama that accepts the request and never answers,
so every attempt runs to its timeout (0.6 s = 60 s), with 2 retries and backoff 0.5 s
(0.005 s). Compares the old live-mode worker (ThreadPoolExecutor(max_workers=1), no deadline)
with the new one (JobQueue maxsize 4 / max_age 0.3 s = 30 s, explain deadline 0.45 s = 45 s).
Reports, per window, the delay from window to its explanation row (scaled back to real seconds).

Usage: python stress/verify_issue13_queue.py [n]  -> results/issue13_queue.json
"""
from __future__ import annotations

import http.server
import json
import os
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from sigint import jobs  # noqa: E402
from sigint.db import Log  # noqa: E402
from sigint.explain import Explainer  # noqa: E402
from sigint.pipeline import Pipeline  # noqa: E402

S = 0.01  # time scale


class _Hang(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        time.sleep(100 * S * 2)   # longer than any timeout


class _Clf:
    def featurize(self, x):
        return x

    def predict(self, spec):
        p = np.zeros(76)
        p[0] = 1
        return "noise", 1.0, p


def run(new: bool, n: int, url: str):
    with tempfile.TemporaryDirectory() as d:
        ex = Explainer(url=url, timeout=60 * S, retries=2, backoff=0.5 * S,
                       deadline=(45 * S) if new else None)
        p = Pipeline(_Clf(), Log(os.path.join(d, "q.sqlite")), ex)
        done = {}
        orig = p._explain

        def timed(wid, prompt, res):
            orig(wid, prompt, res)
            done[wid] = time.monotonic()
        p._explain = timed
        skip = p._skip_explain

        def timed_skip(wid, res, why):
            skip(wid, res, why)
            done[wid] = time.monotonic()
        p._skip_explain = timed_skip
        if new:
            p.llm_pool = jobs.JobQueue("llm", maxsize=4, max_age=30 * S)
        else:
            pool = ThreadPoolExecutor(max_workers=1)
            p.llm_pool = type("Old", (), {"submit": lambda self, fn, *a, on_drop=None:
                                          pool.submit(fn, *a)})()
        x = np.zeros(12000 * 15, dtype=np.float32)
        t_win = {}
        t0 = time.monotonic()
        for i in range(n):
            while time.monotonic() < t0 + i * 15 * S:
                time.sleep(0.001)
            r = p.process(x, 1.7e9 + 15 * i)
            t_win[i + 1] = time.monotonic()
        t_end = time.monotonic()
        # what is still pending when the last window has been processed
        pending_at_end = n - len(done)
        if new:
            p.llm_pool.join_idle(60)
            p.llm_pool.shutdown(wait=True)
        else:
            pool.shutdown(wait=False, cancel_futures=True)
        lat = [(done[w] - t_win[w]) / S for w in done if w in t_win]
        rows = p.db._conn().execute("select text from explanations").fetchall()
    return dict(worker="JobQueue(4, 30 s) + 45 s deadline" if new else "ThreadPoolExecutor(1), no deadline",
                windows=n, explanation_rows=len(rows),
                skipped_rows=sum(r[0].startswith("LLM skipped") for r in rows),
                rows_missing_when_last_window_done=pending_at_end,
                delay_s_median=float(np.median(lat)) if lat else None,
                delay_s_max=float(max(lat)) if lat else None,
                sim_wall_s=round(t_end - t0, 2))


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Hang)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    res = dict(note="time-scaled x0.01; delays reported in real seconds", old=run(False, n, url),
               new=run(True, n, url))
    with open(os.path.join(ROOT, "results", "issue13_queue.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))
    os._exit(0)  # the old pool's hung worker thread would keep the process alive


if __name__ == "__main__":
    main()
