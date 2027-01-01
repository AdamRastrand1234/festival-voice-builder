"""Keep the selected Festival voice loaded while NVDA is reading."""

from base64 import b64encode
import json
import os
from pathlib import Path
import select
import shutil
import subprocess
import sys
import tempfile
import time
from uuid import uuid4

from linguistics import Pronouncer
from voice import (CLUSTER_METHODS, PARAMETRIC_METHODS, RATE, check_wave, load_json, model_alignment,
                   project_address, synthesize, variant_address, voice_settings)


class Festival:
    def __init__(self, work, settings, heap=14000000):
        self.proc = subprocess.Popen(["stdbuf", "-oL", "-eL", "festival", "--heap", str(heap), "--pipe"],
                                     cwd=work, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, bufsize=0)
        try:
            self.run(settings, timeout=26)
        except (RuntimeError, OSError):
            self.close()
            raise

    def run(self, scheme, timeout):
        marker = ("FVB_COMPLETE_" + uuid4().hex).encode("ascii")
        script = "(begin\n" + "\n".join(scheme) + "\n)\n"
        script += f'(format t "%s\\n" "{marker.decode()}")\n'
        self.proc.stdin.write(script.encode("ascii"))
        log = b""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            ready, _, _ = select.select([self.proc.stdout], [], [], max(0, end - time.monotonic()))
            if not ready:
                break
            data = os.read(self.proc.stdout.fileno(), 8192)
            if not data:
                raise RuntimeError("The Festival process exited during speech synthesis.")
            log = (log + data)[-65536:]
            if marker in log:
                if b"SIOD ERROR" in log or b"EST Error" in log:
                    raise RuntimeError(log.decode(errors="replace")[-1600:])
                return
        raise RuntimeError("The loaded Festival voice timed out.")

    def close(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()


def adjust_speech(source, destination, rate, pitch):
    effects = []
    if pitch != 50:
        effects.extend(("pitch", str((pitch - 50) * 12)))
    if rate != 50:
        effects.extend(("tempo", "-s", f"{2 ** ((rate - 50) / 55):.5f}"))
    if not effects:
        return source
    subprocess.run(["sox", str(source), str(destination), *effects], check=True, capture_output=True)
    return destination


def main(args):
    if args[0] == "--adjust":
        _, source, destination, rate, pitch = args
        adjusted = adjust_speech(Path(source), Path(destination), int(rate), int(pitch))
        if adjusted == Path(source):
            shutil.copyfile(adjusted, destination)
        return
    project, method, profile, *generation = args
    address = project_address(project)
    work = variant_address(address, method, profile, generation[0] if generation else None)
    if not (work / "model.json").is_file():
        raise ValueError("The selected Festival model is unavailable.")
    source = load_json(model_alignment(address, work) / "source.json")
    lookup = Pronouncer(source["language"])
    festival = None
    loaded = None
    try:
        if method in PARAMETRIC_METHODS:
            from vocos_vocoder import load_vocos
            load_vocos()
        if method == "hybrid":
            from hybrid import hybrid_frontend, load_hybrid_voice
            loaded = load_hybrid_voice(work)
            festival = Festival(work, hybrid_frontend(), heap=8000000)
        elif method in CLUSTER_METHODS:
            from cluster_voice import cluster_frontend
            festival = Festival(work, cluster_frontend(work, method, profile))
        elif method == "hts":
            from hts_voice import hts_frontend
            festival = Festival(work, hts_frontend())
        else:
            if method == "clunits":
                from clunits import load_clunits
                loaded = load_clunits(work)
            festival = Festival(work, voice_settings(work, method, profile))
        print(json.dumps({"ready": True}), flush=True)
        for line in sys.stdin:
            try:
                request = json.loads(line)
                if request.get("action") == "close":
                    return
                rate = int(request["rate"])
                pitch = int(request.get("pitch", 50))
                with tempfile.TemporaryDirectory(prefix="fvb-realtime-", dir=work) as temporary:
                    wav = Path(temporary) / "speech.wav"
                    synthesize(work, method, profile, request["text"], wav, source["language"],
                               source["inventory"], loaded=loaded, frontend=festival.run, lookup=lookup)
                    output = adjust_speech(wav, wav.with_name("adjusted.wav"), rate, pitch)
                    check_wave(output, minimum_frames=RATE // 100)
                    with output.open("rb") as audio:
                        payload = audio.read(10 * 1024**2 + 1)
                    if len(payload) > 10 * 1024**2:
                        raise ValueError("Split this screen reader request into shorter phrases.")
                    print(json.dumps({"success": True, "wave": b64encode(payload).decode("ascii")}), flush=True)
            except (ValueError, KeyError, RuntimeError, OSError, subprocess.SubprocessError) as exc:
                print(json.dumps({"success": False, "detail": str(exc)}), flush=True)
    finally:
        if festival:
            festival.close()


if __name__ == "__main__":
    main(sys.argv[1:])
