"""A durable work queue with cooperative cancellation and checkpoint-based pause."""

from datetime import datetime, timezone
import json
from pathlib import Path
from queue import Queue
from threading import Condition, RLock, Thread
import time
from uuid import uuid4

from .transcribe import read_json, write_json

STOPPING = {"pausing": "paused", "cancelling": "cancelled"}
CHECKPOINTS_RETAINED = "Completed checkpoints and variants are retained."


class JobInterrupted(Exception):
    pass


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Jobs:
    def __init__(self, path, handler):
        self.path = Path(path)
        self.path.mkdir(exist_ok=True, parents=True)
        self.handler = handler
        self.lock = RLock()
        self.finished = Condition(self.lock)
        self.pending = Queue()
        self.exports = Queue()
        self.jobs = {}
        self.last_write = {}
        history = ((path, read_json(path)) for path in self.path.glob("*.json"))
        for state, work in sorted(history, key=lambda saved: saved[1]["created"]):
            if work["state"] == "cancelling" or (work["state"] == "cancelled" and work["stage"] != "Cancelled"):
                work.update(state="cancelled", stage="Cancelled", detail=CHECKPOINTS_RETAINED,
                            done=None, total=None)
                write_json(state, work)
            elif work["state"] in {"running", "pausing"}:
                work.update(state="paused", detail="Windows or the local service was restarted. "
                                                   "Completed checkpoints are retained.")
                write_json(state, work)
            if work["state"] == "queued":
                self._queue(work)
            self.jobs[work["id"]] = work
        self.worker = Thread(target=self._serve, args=(self.pending,), name="Festival training queue", daemon=True)
        self.export_worker = Thread(target=self._serve, args=(self.exports,), name="Festival export queue", daemon=True)

    def start(self):
        self.worker.start()
        self.export_worker.start()

    def _queue(self, job):
        worker = self.exports if job["action"] in {"export", "units"} else self.pending
        worker.put(job["id"])

    def _save(self, work):
        work["updated"] = now()
        write_json(self.path / f"{work['id']}.json", work)

    def _append(self, id_, message):
        with (self.path / f"{id_}.log").open("a", encoding="utf-8") as file:
            file.write(f"{now()} {message}\n")

    def enqueue(self, project, action, settings):
        with self.lock:
            if action not in {"export", "units"} and self.busy(project):
                raise ValueError("Finish, resume or cancel this voice's existing job first.")
            id_ = uuid4().hex
            work = {"id": id_, "project": project, "action": action, "settings": settings,
                    "state": "queued", "created": now(), "stage": "Waiting for the local worker"}
            self.jobs[id_] = work
            self._save(work)
            self._queue(work)
            return dict(work)

    def busy(self, project, include_exports=False):
        with self.lock:
            return any(job["project"] == project and (include_exports or job["action"] not in {"export", "units"}) and job["state"] in
                       {"queued", "running", "pausing", "paused", "cancelling"}
                       for job in self.jobs.values())

    def list(self, project):
        with self.lock:
            return [dict(job) for job in reversed(self.jobs.values()) if job["project"] == project][:25]

    def get(self, id_):
        with self.lock:
            if id_ not in self.jobs:
                raise ValueError("Unknown job.")
            return dict(self.jobs[id_])

    def control(self, id_, operation):
        transitions = {"pause": {"queued": "paused", "running": "pausing"},
                       "resume": {"paused": "queued", "failed": "queued"}}
        with self.lock:
            work = self.jobs.get(id_)
            if work is None:
                raise ValueError("Unknown job.")
            state = work["state"]
            if operation == "cancel":
                if state not in {"queued", "paused", "pausing", "running", "cancelling", "cancelled"}:
                    raise ValueError(f"Cannot cancel a {state} job.")
                self._cancel(work)
                self.finished.wait_for(lambda: work["state"] != "cancelling", timeout=1.5)
                return dict(work)
            target = transitions.get(operation, {}).get(state)
            if not target:
                raise ValueError(f"Cannot {operation} a {state} job.")
            if (operation == "resume" and state == "failed" and
                    work["action"] not in {"export", "units"} and self.busy(work["project"])):
                raise ValueError("There is another active job for that voice.")
            work["state"] = target
            if target == "pausing":
                work["detail"] = "Stopping at the last completed checkpoint."
            if target == "queued":
                work["detail"] = "Resuming from completed checkpoints."
                self._queue(work)
            self._save(work)
            return dict(work)

    def cancel_active(self):
        with self.lock:
            for work in self.jobs.values():
                if work["state"] in {"queued", "running", "pausing"}:
                    self._cancel(work)

    def _cancel(self, work):
        if work["state"] in {"queued", "paused"}:
            self._stop(work, "cancelled")
        elif work["state"] in {"running", "pausing"}:
            work.update(state="cancelling", stage="Stopping the job", detail="", done=None, total=None)
            self._save(work)

    def _stop(self, work, state):
        work.update(state=state, detail=CHECKPOINTS_RETAINED)
        if state == "cancelled":
            work.update(stage="Cancelled", done=None, total=None, ended=now())
        self._save(work)
        self.finished.notify_all()

    def check(self, id_):
        with self.lock:
            state = self.jobs[id_]["state"]
            if state in STOPPING:
                raise JobInterrupted(state)

    def report(self, id_, stage, done=None, total=None, *, percent=None, **extra):
        with self.lock:
            self.check(id_)
            work = self.jobs[id_]
            previous = work.get("stage")
            work.update(stage=stage, done=done, total=total)
            if percent is not None:
                work["percent"] = percent
            if extra:
                work["metrics"] = extra
                if work["action"] == "build" and "variant" in extra:
                    work["variant"] = extra["variant"]
            instant = time.monotonic()
            if previous != stage or instant - self.last_write.get(id_, 0) > 0.45 or done == total:
                self._save(work)
                self.last_write[id_] = instant
            if previous != stage:
                self._append(id_, stage + (" " + json.dumps(extra, ensure_ascii=False) if extra else ""))

    def _serve(self, pending):
        while True:
            id_ = pending.get()
            with self.lock:
                work = self.jobs[id_]
                if work["state"] != "queued":
                    continue
                work.update(state="running", detail="")
                if work["action"] in {"build", "prepare"}:
                    work.update(percent=0, done=None, total=None)
                self._save(work)
            try:
                result = self.handler(dict(work), lambda: self.check(id_),
                                      lambda stage, done=None, total=None, **info:
                                      self.report(id_, stage, done, total, **info))
                with self.lock:
                    self.check(id_)
                    work.update(state="completed", result=result, ended=now())
                    work["percent"] = 100
                    self._save(work)
            except JobInterrupted as exc:
                with self.lock:
                    self._stop(work, STOPPING.get(work["state"], STOPPING[str(exc)]))
            except Exception as exc:
                with self.lock:
                    if work["state"] in STOPPING:
                        self._stop(work, STOPPING[work["state"]])
                        continue
                    self._append(id_, str(exc))
                    work.update(state="failed", detail=str(exc)[-5000:], ended=now())
                    self._save(work)
