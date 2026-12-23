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
import wave

from linguistics import Pronouncer, encode, scheme_string
from voice import (CLUSTER_METHODS, RATE, WORLD_METHODS, check_wave, chunks, load_json, model_alignment,
                   project_address, variant_address, voice_settings)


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


def speech(voice, work, text, lookup, inventory, destination):
    with tempfile.TemporaryDirectory(prefix="nvda-", dir=work) as temporary:
        temporary = Path(temporary)
        forms, output = [], []
        for phrase in chunks(text):
            encoded, entries, _ = encode(phrase, lookup, inventory)
            if not entries:
                continue
            path = temporary / (str(len(output)) + ".wav")
            output.append(path)
            forms.extend(entries.values())
            forms.append(f"(utt.save.wave (utt.synth (Utterance Text {scheme_string(encoded)})) "
                         f"{scheme_string(str(path))} 'riff)")
        if not output:
            raise ValueError("Enter text with at least one pronounceable word.")
        voice.run(forms, timeout=9)
        with wave.open(str(destination), "wb") as writer:
            writer.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
            for path in output:
                with wave.open(str(path), "rb") as reader:
                    if (reader.getframerate(), reader.getnchannels(), reader.getsampwidth()) != (RATE, 1, 2):
                        converted = path.with_suffix(".converted.wav")
                        subprocess.run(["sox", str(path), "-r", str(RATE), "-c", "1", "-b", "16",
                                        "-e", "signed-integer", str(converted)], check=True)
                        with wave.open(str(converted), "rb") as reader:
                            writer.writeframes(reader.readframes(reader.getnframes()))
                    else:
                        writer.writeframes(reader.readframes(reader.getnframes()))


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
    try:
        if method == "hybrid":
            from hybrid import hybrid_frontend, load_hybrid_voice, speak_hybrid
            loaded = load_hybrid_voice(work)
            festival = Festival(work, hybrid_frontend(), heap=8000000)
        elif method in WORLD_METHODS:
            from hybrid import hybrid_frontend
            from world_voice import load_world_voice, speak_world
            loaded = load_world_voice(work)
            festival = Festival(work, hybrid_frontend(), heap=8000000)
        elif method in CLUSTER_METHODS:
            from cluster_world import cluster_frontend, speak_cluster
            festival = Festival(work, cluster_frontend(work, method, profile))
        elif method == "hts":
            from hts_voice import hts_frontend, speak_hts
            festival = Festival(work, hts_frontend())
        else:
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
                    if method == "hybrid":
                        speak_hybrid(work, profile, request["text"], wav, source["language"], source["inventory"],
                                     loaded=loaded, frontend=festival.run, lookup=lookup)
                    elif method in WORLD_METHODS:
                        speak_world(work, request["text"], wav, source["language"], source["inventory"],
                                    loaded=loaded, frontend=festival.run, lookup=lookup)
                    elif method in CLUSTER_METHODS:
                        speak_cluster(work, method, profile, request["text"], wav, source["language"], source["inventory"],
                                      frontend=festival.run, lookup=lookup)
                    elif method == "hts":
                        speak_hts(work, profile, request["text"], wav, source["language"], source["inventory"],
                                  frontend=festival.run, lookup=lookup)
                    else:
                        speech(festival, work, request["text"], lookup, source["inventory"], wav)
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
