"""Start one localhost service per installation and open the default browser."""

import argparse
from configparser import ConfigParser, Error as ConfigError
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import socket
from stat import S_ISREG
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import build_opener, ProxyHandler, Request
import webbrowser

from .media import DATA, ROOT, RUNTIME
from .pianissimo import ASR_RUNTIME_VERSION, MODEL_DIRECTORY, MODEL_FILES, MODEL_ID
from .transcribe import read_json, write_json

OPENER = build_opener(ProxyHandler({}))
LOOPBACK = re.compile(r"http://127\.0\.0\.1:[0-9]{1,5}\Z")
SPEECH_READY = RUNTIME / "vm/speech-v2"
RUNTIME_FILES = (
    "python-packages/fastapi/__init__.py", "python-packages/uvicorn/__init__.py",
    "python-packages/numpy/__init__.py", "python-packages/scipy/__init__.py",
    "python-packages/soundfile.py", "python-packages/langid/__init__.py",
    "python-packages/num2words2/__init__.py", "python-packages/num2words2/_rust.pyd",
    "python-packages/silero_vad/data/silero_vad.jit", "python-packages/torchaudio/__init__.py",
    "python-packages/onnx_asr/__init__.py", "python-packages/onnxruntime/__init__.py",
    "python-packages/torch/lib/torch_cpu.dll",
    "python-packages/paramiko/__init__.py", "python-packages/pycdlib/__init__.py",
    "vm/qemu/qemu-system-x86_64.exe", "vm/qemu/qemu-img.exe", "vm/qemu/share/edk2-x86_64-code.fd",
    "vm/base.img", "vm/base.sha256", "vm/disk.qcow2", "vm/uefi-vars.fd", "vm/seed.iso", "vm/ready", "vm/speech-v2",
    "vm/control.key", "vm/guest-host.key", "vm/share-host.key",
    "nvda/bin/nvda_noUIAccess.exe", "nvda/bin/library.zip", "nvda/connection.json",
)


def check_installation(*, require_speech=True):
    model_sizes = {RUNTIME / MODEL_DIRECTORY / name: size for name, (size, _) in MODEL_FILES.items()}
    resources = [*model_sizes,
                 *(RUNTIME / name for name in RUNTIME_FILES),
                 *(ROOT / name for name in ("web/index.html", "web/app.js", "web/style.css", "engine/voice.py",
                                            "FestivalSpeechSynthesizer.nvda-addon"))]
    for path in resources:
        if path == SPEECH_READY and not require_speech:
            continue
        try:
            details = path.stat()
            minimum = 0 if path in {RUNTIME / "vm/ready", SPEECH_READY} else 1
            ready = S_ISREG(details.st_mode) and details.st_size >= minimum
            if path in model_sizes:
                ready = ready and details.st_size == model_sizes[path]
        except OSError:
            ready = False
        if not ready:
            name = path.relative_to(ROOT).as_posix()
            raise RuntimeError(f"Installation incomplete. Required file {name} is missing or incomplete. Run install.bat.")
    from .guest import check_base_image
    check_base_image()


def connection_path():
    return RUNTIME / "nvda/connection.json"


def register():
    destination = connection_path()
    destination.parent.mkdir(exist_ok=True, parents=True)
    write_json(destination, {"root": "../..", "python": Path(sys.executable).relative_to(ROOT).as_posix(),
                            "packages": (RUNTIME / "python-packages").relative_to(ROOT).as_posix(),
                            "endpoint": (DATA / "endpoint.json").relative_to(ROOT).as_posix(),
                            "voices": (DATA / "nvda-voices.json").relative_to(ROOT).as_posix()})


def endpoint_ready(data):
    try:
        url = read_json(data / "endpoint.json")["url"]
        if not LOOPBACK.fullmatch(url):
            return None
        with OPENER.open(url + "/api/session", timeout=0.7) as response:
            info = json.load(response)
        token = read_json(data / "service-token.json")["token"]
        if info.get("token") == token and info.get("app") == "Festival Voice Builder":
            return url, (info.get("model"), info.get("asrRuntimeVersion"))
    except (OSError, KeyError, ValueError, URLError):
        pass
    return None


def wait_for_service(data, process=None):
    until = time.monotonic() + 22
    while time.monotonic() < until:
        if connection := endpoint_ready(data):
            url, _ = connection
            return url
        if process and process.poll() is not None:
            if connection := endpoint_ready(data):
                url, _ = connection
                return url
            raise RuntimeError(f"The local service exited with status {process.returncode}.")
        time.sleep(0.25)
    raise RuntimeError("The local Festival service did not become ready.")


def locked(file):
    if os.name == "nt":
        import msvcrt

        try:
            file.seek(0)
            msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            return False
        return True
    import fcntl

    try:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    return True


def run_worker(data):
    import uvicorn

    with (data / "server.lock").open("a+b") as lock:
        if not locked(lock):
            wait_for_service(data)
            return
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen(128)
            port = listener.getsockname()[1]
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
            os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
            from .web import app
            write_json(data / "endpoint.json", {"url": f"http://127.0.0.1:{port}", "pid": os.getpid()})
            server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port,
                                                   access_log=False, proxy_headers=False))
            app.state.shutdown = lambda: setattr(server, "should_exit", True)
            server.run(sockets=[listener])


@contextmanager
def guest_setup_lock():
    folder = RUNTIME / "vm"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "setup.lock").open("a+b") as lock:
        if not locked(lock):
            raise RuntimeError("Another Festival launcher is preparing the local engine. Try again when it finishes.")
        yield


def prepare_guest(data):
    from .guest import provision

    if endpoint_ready(data):
        stop_idle_worker(data, "Festival has active jobs. Prepare the engine when they finish.")
    print("Preparing Festival, Vocos and Montreal Forced Aligner in the local engine", flush=True)
    provision()


def start_worker(data):
    if os.name != "nt":
        return start_service(data)
    check_installation(require_speech=False)
    with guest_setup_lock():
        if not SPEECH_READY.is_file():
            prepare_guest(data)
        return start_service(data)


def start_service(data):
    if connection := endpoint_ready(data):
        url, runtime = connection
        if runtime == (MODEL_ID, ASR_RUNTIME_VERSION):
            return url
        # A worker keeps its old imports after an update, while the
        # subprocesses it launches use the updated files on disk.
        stop_idle_worker(data, "The previous Festival service has active jobs. Open run.bat again when they finish.")
    data.mkdir(parents=True, exist_ok=True)
    flag = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    RUNTIME.mkdir(exist_ok=True)
    with (RUNTIME / "server.log").open("ab") as log:
        process = subprocess.Popen([sys.executable, "-m", "fvoice.launcher", "--worker"], cwd=ROOT,
                                   stdout=log, stderr=log, stdin=subprocess.DEVNULL, creationflags=flag)
    return wait_for_service(data, process)


def stop_idle_worker(data, error):
    active = {"queued", "running", "pausing", "cancelling"}
    if any(read_json(path).get("state") in active for path in (data / "jobs").glob("*.json")):
        raise RuntimeError(error)
    stop_worker(data)


def stop_worker(data):
    if connection := endpoint_ready(data):
        url, _ = connection
        body = read_json(data / "service-token.json")
        request = Request(url + "/api/shutdown", data=b"", headers={"X-FVB-Token": body["token"]})
        with OPENER.open(request, timeout=5):
            pass
    deadline = time.monotonic() + 42
    while time.monotonic() < deadline:
        with (data / "server.lock").open("a+b") as lock:
            if locked(lock):
                return
        time.sleep(0.25)
    raise RuntimeError("The Festival service is still closing.")


def prewarm_nvda(data, profile):
    if not profile.is_file():
        return
    settings = ConfigParser(interpolation=None, strict=False)
    try:
        # NVDA puts schemaVersion above its named sections and uses nested brackets.
        settings.read_string("[nvda]\n" + profile.read_text(encoding="utf-8-sig"))
        if settings.get("speech", "synth", fallback="").strip('"') != "festivalVoiceBuilder":
            return
        voices = read_json(data / "nvda-voices.json")
        if not voices:
            return
        voice = settings.get("[festivalVoiceBuilder]", "voice", fallback="").strip('"')
        variant = settings.get("[festivalVoiceBuilder]", "variant", fallback="").strip('"')
        key = f"{voice}/{variant}"
        if key not in voices:
            if voice in voices:  # Previous add-on versions stored the full key in Voice.
                key = voice
            else:
                selected = [item for item in voices if item.startswith(voice + "/")] or list(voices)
                key = next((item for item in selected if voices[item].get("default")), selected[0])
        url = start_worker(data)
        token = read_json(data / "service-token.json")["token"]
        print("Preparing the selected Festival voice for NVDA.", flush=True)
        request = Request(url + "/api/nvda/warm", data=json.dumps({"voice": key}).encode(),
                          headers={"Content-Type": "application/json", "X-FVB-Token": token})
        with OPENER.open(request, timeout=46):
            pass
    except (OSError, ValueError, RuntimeError, ConfigError):
        print("NVDA will start while the local Festival voice is unavailable.", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--check-install", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--prepare-guest", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--register-only", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--service-only", action="store_true")
    parser.add_argument("--stop", action="store_true")
    parser.add_argument("--prewarm-nvda", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.check_install:
        check_installation()
    elif args.prepare_guest:
        with guest_setup_lock():
            prepare_guest(DATA)
    elif args.register_only:
        DATA.mkdir(parents=True, exist_ok=True)
        register()
    elif args.stop:
        if DATA.is_dir():
            stop_worker(DATA)
    elif args.worker:
        DATA.mkdir(parents=True, exist_ok=True)
        run_worker(DATA)
    elif args.prewarm_nvda:
        prewarm_nvda(DATA, RUNTIME / "nvda/userConfig/nvda.ini")
    else:
        url = start_worker(DATA)
        if not args.service_only:
            webbrowser.open(url)
        print(url)


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError) as error:
        sys.exit(str(error))
