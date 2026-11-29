"""Bounded background job queue for slow side work (LLM explanations, fldigi labelling).

Issue #13: the live loop used a ThreadPoolExecutor(max_workers=1), whose work queue has no
bound (https://docs.python.org/3/library/concurrent.futures.html#threadpoolexecutor). With
Ollama down, one explanation could take ~182 s while a new window arrives every 15 s, so
jobs piled up and explanations landed long after their window.

This queue holds at most `maxsize` pending jobs. When it is full the OLDEST pending job is
dropped (the newest window is the one worth explaining), and a job that has waited longer
than `max_age` seconds is dropped instead of run. Dropped jobs call their `on_drop(reason)`
so the caller can record why (e.g. an "LLM skipped" row). Exceptions raised by a job are
logged with a traceback instead of disappearing inside the worker thread.
Queue and threading primitives: https://docs.python.org/3/library/collections.html#collections.deque ,
https://docs.python.org/3/library/threading.html#condition-objects
"""
from __future__ import annotations

import collections
import logging
import threading
import time

log = logging.getLogger("sigint.jobs")


class JobQueue:
    def __init__(self, name: str, maxsize: int = 4, max_age: float = 30.0, clock=time.monotonic):
        if maxsize < 1:
            raise ValueError("maxsize must be >= 1")
        self.name, self.maxsize, self.max_age, self.clock = name, maxsize, max_age, clock
        self._q: collections.deque = collections.deque()
        self._cv = threading.Condition()
        self._stop = False
        self.stats = dict(submitted=0, done=0, failed=0, dropped_full=0, dropped_stale=0,
                          dropped_shutdown=0)
        self._thread = threading.Thread(target=self._run, name=f"jobs-{name}", daemon=True)
        self._thread.start()

    def submit(self, fn, *args, on_drop=None) -> bool:
        """Queue fn(*args). Returns False if the queue is shut down (job not queued)."""
        dropped = None
        with self._cv:
            if self._stop:
                return False
            if len(self._q) >= self.maxsize:
                dropped = self._q.popleft()
                self.stats["dropped_full"] += 1
            self._q.append((self.clock(), fn, args, on_drop))
            self.stats["submitted"] += 1
            self._cv.notify()
        if dropped is not None:
            self._call_drop(dropped, "queue full")
        return True

    def pending(self) -> int:
        with self._cv:
            return len(self._q)

    def _call_drop(self, job, reason):
        on_drop = job[3]
        if on_drop is None:
            return
        try:
            on_drop(reason)
        except Exception:
            log.exception("%s: on_drop failed", self.name)

    def _run(self):
        while True:
            with self._cv:
                while not self._q and not self._stop:
                    self._cv.wait()
                if self._stop:
                    return
                job = self._q.popleft()
            t_sub, fn, args, _ = job
            if self.clock() - t_sub > self.max_age:
                self.stats["dropped_stale"] += 1
                self._call_drop(job, "stale")
                continue
            try:
                fn(*args)
                self.stats["done"] += 1
            except Exception:
                self.stats["failed"] += 1
                log.exception("%s: job failed", self.name)

    def join_idle(self, timeout: float = 10.0) -> bool:
        """Wait until nothing is pending or running (tests / --wav). True if idle in time."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            with self._cv:
                busy = bool(self._q)
            s = self.stats
            finished = s["done"] + s["failed"] + s["dropped_full"] + s["dropped_stale"]
            if not busy and finished >= s["submitted"]:
                return True
            time.sleep(0.01)
        return False

    def shutdown(self, wait: bool = False, timeout: float = 5.0):
        """Stop the worker. Pending jobs are dropped with reason "shutdown"."""
        with self._cv:
            self._stop = True
            left = list(self._q)
            self._q.clear()
            self.stats["dropped_shutdown"] += len(left)
            self._cv.notify_all()
        for job in left:
            self._call_drop(job, "shutdown")
        if wait:
            self._thread.join(timeout)
