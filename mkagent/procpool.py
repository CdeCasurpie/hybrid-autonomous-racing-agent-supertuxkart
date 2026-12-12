"""Crash-tolerant process pool for the native STK engine.

The native engine occasionally dies (segfault) or hangs. A shared mp.Queue/Pool deadlocks when a
worker dies mid-write, so every worker gets its own Pipe and the parent:
  * hands out one job at a time,
  * detects dead workers (exitcode) and hung workers (no reply within `job_timeout`),
  * kills/respawns them and records the failed job (it is NOT retried, to avoid crash loops).

Worker functions are given as "module:function" strings so they can be imported in spawned children.
  init_fn() -> ctx             (called once per worker process, e.g. builds a PySTKBackend)
  run_fn(ctx, job) -> result   (must be picklable)
  close_fn(ctx)                (optional)
"""
from __future__ import annotations

import importlib
import multiprocessing as mp
import os
import time
import traceback
from multiprocessing.connection import wait


def _resolve(path):
    mod, fn = path.split(":")
    return getattr(importlib.import_module(mod), fn)


def _worker(conn, init_path, run_path, close_path):
    os.environ.pop("DISPLAY", None)
    os.environ.pop("WAYLAND_DISPLAY", None)
    ctx = None
    try:
        ctx = _resolve(init_path)()
        conn.send(("ready", None))
        run = _resolve(run_path)
        while True:
            msg = conn.recv()
            if msg is None:
                break
            try:
                conn.send(("ok", run(ctx, msg)))
            except Exception:
                conn.send(("err", traceback.format_exc()[-2000:]))
    except (EOFError, KeyboardInterrupt):
        pass
    finally:
        if ctx is not None and close_path:
            try:
                _resolve(close_path)(ctx)
            except Exception:
                pass


class RobustPool:
    def __init__(self, n, init_fn, run_fn, close_fn=None, job_timeout=900.0, log=print):
        self.n, self.args = n, (init_fn, run_fn, close_fn)
        self.job_timeout, self.log = job_timeout, log
        self.mp = mp.get_context("spawn")
        self.workers = {}          # wid -> dict(proc, conn, job, since, ready)
        self.next_id = 0
        for _ in range(n):
            self._spawn()

    def _spawn(self):
        a, b = self.mp.Pipe()
        p = self.mp.Process(target=_worker, args=(b, *self.args), daemon=True)
        p.start()
        b.close()
        wid = self.next_id
        self.next_id += 1
        self.workers[wid] = {"proc": p, "conn": a, "job": None, "since": time.time(), "ready": False}
        return wid

    def _kill(self, wid):
        w = self.workers.pop(wid)
        try:
            w["proc"].kill()
        except Exception:
            pass
        w["proc"].join(5)
        try:
            w["conn"].close()
        except Exception:
            pass
        return w["proc"].exitcode

    def imap(self, jobs):
        """Yield (job, status, payload): status in ok | err | crash | timeout."""
        pending = list(jobs)[::-1]
        outstanding = 0
        while pending or outstanding:
            # hand out work
            for wid, w in list(self.workers.items()):
                if w["ready"] and w["job"] is None and pending:
                    job = pending.pop()
                    try:
                        w["conn"].send(job)
                        w["job"], w["since"] = job, time.time()
                        outstanding += 1
                    except (BrokenPipeError, OSError):
                        pending.append(job)
            conns = {w["conn"]: wid for wid, w in self.workers.items()}
            for c in wait(list(conns), timeout=5.0):
                wid = conns[c]
                w = self.workers.get(wid)
                if w is None:
                    continue
                try:
                    kind, payload = c.recv()
                except (EOFError, OSError):
                    job = w["job"]
                    code = self._kill(wid)
                    self._spawn()
                    if job is not None:
                        outstanding -= 1
                        self.log(f"worker crashed (exitcode {code}) on job {job}")
                        yield job, "crash", code
                    continue
                if kind == "ready":
                    w["ready"] = True
                    continue
                job, w["job"] = w["job"], None
                outstanding -= 1
                yield job, kind, payload
            # hang watchdog
            now = time.time()
            for wid, w in list(self.workers.items()):
                limit = self.job_timeout if w["ready"] else 900.0
                if (w["job"] is not None or not w["ready"]) and now - w["since"] > limit:
                    job = w["job"]
                    code = self._kill(wid)
                    self._spawn()
                    if job is not None:
                        outstanding -= 1
                        self.log(f"worker hung > {limit:.0f}s on job {job}; killed (exitcode {code})")
                        yield job, "timeout", code

    def close(self):
        for wid, w in list(self.workers.items()):
            try:
                w["conn"].send(None)
            except Exception:
                pass
        for wid in list(self.workers):
            w = self.workers[wid]
            w["proc"].join(10)
            if w["proc"].is_alive():
                self._kill(wid)
        self.workers.clear()
