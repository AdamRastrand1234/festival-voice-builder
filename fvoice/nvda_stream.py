"""One warm Festival session for the voice selected in NVDA."""

import atexit
from base64 import b64decode
from collections import OrderedDict
import json
import os
from queue import Empty, Queue
import subprocess
from threading import RLock, Thread
import time

from .media import ENGINE_PYTHON, ROOT, engine_command, linux_path


class Session:
    def __init__(self, variant):
        self.key = (variant["engine_id"], variant["method"], variant["profile"], variant.get("generation"))
        args = [item for item in self.key if item is not None]
        command = engine_command(ENGINE_PYTHON, linux_path(ROOT / "engine/realtime.py"), *args)
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, encoding="utf-8", errors="replace",
                                        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        self.queue = Queue()
        Thread(target=self._receive, daemon=True).start()
        try:
            self._read("ready", 29)
        except RuntimeError:
            self.close()
            raise

    def _receive(self):
        for line in self.process.stdout:
            self.queue.put(line)
        self.queue.put(None)

    def _read(self, field, timeout):
        messages = []
        end = time.monotonic() + timeout
        try:
            while line := self.queue.get(timeout=max(0, end - time.monotonic())):
                try:
                    data = json.loads(line)
                    if field in data:
                        if data[field]:
                            return data
                        raise RuntimeError(data.get("detail", "Festival failed to speak."))
                except (ValueError, TypeError):
                    messages.append(line.strip())
                    messages = messages[-8:]
        except Empty:
            messages.append("The local Festival response timed out.")
        raise RuntimeError("\n".join(messages) or "The local Festival process terminated.")

    def talk(self, text, rate, pitch):
        request = {"text": text, "rate": rate, "pitch": pitch}
        self.process.stdin.write(json.dumps(request, ensure_ascii=True) + "\n")
        self.process.stdin.flush()
        return b64decode(self._read("success", 15)["wave"], validate=True)

    def close(self):
        if self.process.poll() is None:
            try:
                self.process.stdin.write('{"action":"close"}\n')
                self.process.stdin.flush()
                self.process.wait(timeout=2)
            except (OSError, subprocess.TimeoutExpired):
                self.process.terminate()
                try:
                    self.process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
        self.process.stdin.close()
        self.process.stdout.close()


class Realtime:
    def __init__(self):
        self.lock = RLock()
        self.sessions = OrderedDict()
        self.capacity = None

    def warm(self, variant):
        key = (variant["engine_id"], variant["method"], variant["profile"], variant.get("generation"))
        with self.lock:
            if session := self.sessions.pop(key, None):
                if session.process.poll() is None:
                    self.sessions[key] = session
                    return session
                session.close()
            if self.capacity is None:
                self.capacity = 1
                if os.name == "nt":
                    from .guest import guest_memory
                    self.capacity = 2 if guest_memory() >= 4096 else 1
            while len(self.sessions) >= self.capacity:
                _, oldest = self.sessions.popitem(last=False)
                oldest.close()
            session = Session(variant)
            self.sessions[key] = session
            return session

    def speak(self, variant, text, rate, pitch):
        with self.lock:
            session = self.warm(variant)
            try:
                return session.talk(text, rate, pitch)
            except (RuntimeError, OSError, ValueError):
                self.sessions.pop(session.key).close()
                raise

    def close(self):
        with self.lock:
            while self.sessions:
                _, session = self.sessions.popitem()
                session.close()

    def release_voice(self, project, identifiers):
        with self.lock:
            for key in list(self.sessions):
                engine_id = key[0]
                if engine_id in identifiers or engine_id.startswith(project + "-"):
                    self.sessions.pop(key).close()


realtime = Realtime()
atexit.register(realtime.close)
