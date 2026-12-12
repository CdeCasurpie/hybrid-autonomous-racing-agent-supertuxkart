"""Tiny status file every job updates; scripts/monitor.py reads these over SSH."""
from __future__ import annotations

import json
import os
import socket
import time
from pathlib import Path


class Status:
    def __init__(self, run_dir, job, total=None, unit="steps"):
        self.path = Path(run_dir) / "status.json"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.data = {"job": job, "host": socket.gethostname(), "pid": os.getpid(), "phase": "starting",
                     "done": 0, "total": total, "unit": unit, "rate": None, "metrics": {},
                     "started": time.time(), "updated": time.time(), "state": "running"}
        self._last = (time.time(), 0)
        self.write()

    def update(self, done=None, phase=None, total=None, **metrics):
        now = time.time()
        if done is not None:
            t0, d0 = self._last
            if now - t0 >= 5:
                self.data["rate"] = (done - d0) / (now - t0)
                self._last = (now, done)
            self.data["done"] = done
        if phase is not None:
            self.data["phase"] = phase
        if total is not None:
            self.data["total"] = total
        self.data["metrics"].update({k: (round(v, 4) if isinstance(v, float) else v) for k, v in metrics.items()})
        self.data["updated"] = now
        self.write()

    def finish(self, state="finished", **metrics):
        self.data["state"] = state
        self.update(phase=state, **metrics)

    def write(self):
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data))
        tmp.replace(self.path)
