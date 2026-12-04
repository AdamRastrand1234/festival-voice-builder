"""A durable work queue with cooperative cancellation and checkpoint-based pause."""

from datetime import datetime, timezone
import json
from pathlib import Path
from queue import Queue
from threading import RLock, Thread
import time
from uuid import uuid4

from .transcribe import read_json, write_json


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
        self.pending = Queue()
        self.exports = Queue()
        self.jobs = {}
        self.last_write = {}
        for state in self.path.glob("*.json"):
            work = read_json(state)
            if work["state"] in {"running", "pausing", "cancelling"}:
                work["state"] = "paused" if work["state"] != "cancelling" else "cancelled"
                work["detail"] = "Windows or the local service was restarted. Completed checkpoints are retained."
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
                       "cancel": {"queued": "cancelled", "paused": "cancelled", "running": "cancelling",
                                  "pausing": "cancelling"},
                       "resume": {"paused": "queued", "failed": "queued"}}
        with self.lock:
            previous = self.get(id_)
            target = transitions.get(operation, {}).get(previous["state"])
            if not target:
                raise ValueError(f"Cannot {operation} a {previous['state']} job.")
            if (operation == "resume" and previous["state"] == "failed" and
                    previous["action"] not in {"export", "units"} and self.busy(previous["project"])):
                raise ValueError("There is another active job for that voice.")
            work = self.jobs[id_]
            work["state"] = target
            if target == "pausing":
                work["detail"] = "Pause requested. A native training step may need to reach its next checkpoint."
            elif target == "cancelling":
                work["detail"] = "Cancellation requested. Previously validated results are saved."
            if target == "queued":
                work["detail"] = "Resuming from completed checkpoints."
                self._queue(work)
            self._save(work)
            return dict(work)

    def check(self, id_):
        with self.lock:
            state = self.jobs[id_]["state"]
            if state in {"pausing", "cancelling"}:
                raise JobInterrupted(state)

    def report(self, id_, stage, done=None, total=None, **extra):
        with self.lock:
            work = self.jobs[id_]
            previous = work.get("stage")
            work.update(stage=stage, done=done, total=total)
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
                self._save(work)
            try:
                result = self.handler(dict(work), lambda: self.check(id_),
                                      lambda stage, done=None, total=None, **info:
                                      self.report(id_, stage, done, total, **info))
                with self.lock:
                    work.update(state="completed", result=result, ended=now())
                    self._save(work)
            except JobInterrupted as exc:
                with self.lock:
                    work.update(state="paused" if str(exc) == "pausing" else "cancelled",
                                detail="Completed checkpoints and variants are retained.")
                    self._save(work)
            except Exception as exc:
                with self.lock:
                    self._append(id_, str(exc))
                    work.update(state="failed", detail=str(exc)[-5000:], ended=now())
                    self._save(work)
