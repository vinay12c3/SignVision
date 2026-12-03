"""Run training scripts in the background so they can be started from the web app."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time

from signvision.config import BACKEND_DIR, MODEL_PATHS, REPORTS_DIR

SCRIPTS = {"static": ["scripts.train_static"], "dynamic": ["scripts.train_dynamic"],
           "sentence": ["scripts.train_dynamic", "--kind", "sentence"]}


def quick_args(kind: str) -> list[str]:
    """Training from the app only retrains the network the app uses (GRU or LSTM) and skips the
    comparison models (the other network and the SVM / random forest / ... baselines), which roughly
    halves the time. Run the script from the command line for the full comparison in the reports."""
    args = ["--no-baselines"]
    if kind == "static":
        return args
    try:
        import torch
        cell = torch.load(MODEL_PATHS[kind], map_location="cpu", weights_only=False)["hparams"].get("cell")
        if cell in ("gru", "lstm"):
            args += ["--arch", cell]
    except Exception:            # no model yet: train both and keep the better one
        pass
    return args


class TrainingManager:
    def __init__(self, on_finished):
        self._on_finished = on_finished
        self._lock = threading.Lock()
        self.jobs: dict[str, dict] = {}

    def log_path(self, kind: str):
        return REPORTS_DIR / kind / "train.log"

    def _job_file(self, kind: str):
        # which training process runs, so a restarted server still knows (its own job list starts empty)
        return REPORTS_DIR / kind / "train.json"

    def _recover(self, kind: str) -> dict | None:
        """The job of a training started before this server (re)started, read back from train.json."""
        try:
            saved = json.loads(self._job_file(kind).read_text())
        except (OSError, ValueError):
            return None
        job = {"kind": kind, "started": saved.get("started"), "returncode": None}
        if _alive(saved.get("pid")):
            return {**job, "state": "running"}
        log = self.log_path(kind)
        text = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
        return {**job, "state": "done" if "saved model to" in text else "failed"}

    def start(self, kind: str) -> dict:
        with self._lock:
            job = self.jobs.get(kind) or self._recover(kind)
            if job and job["state"] == "running":
                return job
            log = self.log_path(kind)
            log.parent.mkdir(parents=True, exist_ok=True)
            fh = open(log, "w", encoding="utf-8")
            proc = subprocess.Popen(
                [sys.executable, "-u", "-m", *SCRIPTS[kind], *quick_args(kind)], cwd=BACKEND_DIR,
                stdout=fh, stderr=subprocess.STDOUT,
            )
            job = {"kind": kind, "state": "running", "started": time.time(), "returncode": None}
            self.jobs[kind] = job
            self._job_file(kind).write_text(json.dumps({"pid": proc.pid, "started": job["started"]}))
            threading.Thread(target=self._wait, args=(kind, proc, fh), daemon=True).start()
            return job

    def _wait(self, kind, proc, fh):
        code = proc.wait()
        fh.close()
        with self._lock:
            self.jobs[kind].update(state="done" if code == 0 else "failed", returncode=code)
        if code == 0:
            self._on_finished()

    def status(self, kind: str) -> dict:
        job = dict(self.jobs.get(kind) or self._recover(kind) or {"kind": kind, "state": "idle"})
        log = self.log_path(kind)
        job["log"] = log.read_text(encoding="utf-8", errors="replace")[-6000:] if log.exists() else ""
        return job


def _alive(pid) -> bool:
    """Is this training process still running?"""
    if not isinstance(pid, int) or pid <= 0:
        return False
    if os.name == "nt":
        import ctypes
        handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)   # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        code = ctypes.c_ulong()
        ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
        ctypes.windll.kernel32.CloseHandle(handle)
        return code.value == 259                                          # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:                                   # an exited child that wasn't reaped yet is not running
        with open(f"/proc/{pid}/stat") as f:
            return f.read().split(")")[-1].split()[0] != "Z"
    except OSError:
        return True
