"""Read job subprocess output while polling for pause or cancellation."""

import json
import os
from queue import Empty, Queue
import signal
import subprocess
from threading import Thread


class JobProcess:
    def __init__(self, command, *, stop_on_eof=False, input_pipe=False, background=False):
        self.stop_on_eof = stop_on_eof
        self.group = os.name != "nt" and not stop_on_eof
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        if background and os.name == "nt":
            flags |= subprocess.BELOW_NORMAL_PRIORITY_CLASS
        self.process = subprocess.Popen(
            command, stdin=subprocess.PIPE if stop_on_eof or input_pipe else subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
            start_new_session=self.group, creationflags=flags,
        )
        self.output = Queue()
        self.reader = Thread(target=self._receive, daemon=True)
        self.reader.start()

    def _receive(self):
        try:
            for line in self.process.stdout:
                self.output.put(line)
        finally:
            self.output.put(None)

    def read(self, check):
        while True:
            if check:
                check()
            try:
                return self.output.get(timeout=0.075)
            except Empty:
                pass

    def wait(self, check):
        while True:
            if check:
                check()
            try:
                return self.process.wait(timeout=0.075)
            except subprocess.TimeoutExpired:
                pass

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        process = self.process
        if process.stdin:
            try:
                process.stdin.close()
            except BrokenPipeError:
                pass
        if process.poll() is None:
            if self.stop_on_eof:
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    # Disconnecting the SSH bridge also closes the guest's control pipe.
                    process.kill()
            elif self.group:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            else:
                process.kill()
        process.wait()
        self.reader.join(timeout=2)
        process.stdout.close()


def run_progress(command, check=None, report=None, *, stop_on_eof=False):
    result, messages = {}, []
    if check:
        check()
    with JobProcess(command, stop_on_eof=stop_on_eof, background=True) as process:
        while line := process.read(check):
            try:
                payload = json.loads(line)
            except ValueError:
                messages = [*messages[-34:], line.strip()]
            else:
                if isinstance(payload, dict) and payload.get("stage"):
                    result = dict(payload)
                    if report:
                        report(payload.pop("stage"), **payload)
        if status := process.wait(check):
            raise RuntimeError("\n".join(messages) or f"Job process exited with status {status}.")
    return result
