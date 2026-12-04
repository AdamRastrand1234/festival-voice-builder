"""NVDA driver for current local Festival Voice Builder variants."""

from collections import OrderedDict
from io import BytesIO
import json
import os
from pathlib import Path
from queue import Empty, Queue
import re
import subprocess
from threading import Event, Thread
import time
from urllib.error import URLError
from urllib.request import build_opener, ProxyHandler, Request
import wave

import config
from logHandler import log
import nvwave
import queueHandler
import synthDriverHandler
from speech.commands import BreakCommand, IndexCommand, PitchCommand, RateCommand, VolumeCommand
from synthDriverHandler import VoiceInfo, synthDoneSpeaking, synthIndexReached

OPENER = build_opener(ProxyHandler({}))
FREQUENCY = 22050
READY_URL = re.compile(r"http://127\.0\.0\.1:[0-9]{1,5}\Z")
CACHE_LIMIT = 8 * 1024**2


def load_json(path):
    with Path(path).open(encoding="utf-8") as file:
        return json.load(file)


def connection():
    default = Path(__file__).resolve().parents[4] / "connection.json"
    path = Path(os.environ.get("FVB_NVDA_CONNECTION") or default)
    data = load_json(path)
    root = (path.parent / data["root"]).resolve()
    return {**data, "root": str(root), **{name: str(root / data[name])
            for name in ("python", "endpoint", "voices", "packages") if name in data}}


def voice_list():
    try:
        return load_json(connection()["voices"])
    except (OSError, ValueError, KeyError):
        return {}


def voice_projects():
    projects = {}
    for identifier, info in voice_list().items():
        voice, separator, variant = identifier.partition("/")
        if not separator or not variant:
            continue
        name, _, old_label = info["name"].partition(" — ")
        project = projects.setdefault(voice, {"name": info.get("voice_name", name), "language": info["language"],
                                               "variants": {}, "default": ""})
        project["variants"][variant] = {"name": info.get("variant_name", old_label or variant),
                                        "version": info.get("version")}
        if info.get("default"):
            project["default"] = variant
    return projects


def import_endpoint(connect):
    try:
        uri = load_json(connect["endpoint"])["url"]
        if not READY_URL.fullmatch(uri):
            return None
        with OPENER.open(uri + "/api/session", timeout=0.6) as response:
            result = json.load(response)
        token = load_json(Path(connect["endpoint"]).with_name("service-token.json"))["token"]
        if result.get("app") == "Festival Voice Builder" and result.get("token") == token:
            return uri, token
    except (OSError, URLError, ValueError, KeyError):
        pass
    return None


def get_endpoint():
    connect = connection()
    if endpoint := import_endpoint(connect):
        return endpoint
    environment = dict(os.environ)
    if "packages" in connect:
        cache = Path(connect["root"]) / ".runtime"
        environment.update(PYTHONPATH=connect["packages"], FVB_DATA=str(Path(connect["endpoint"]).parent),
                           PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", HF_HOME=str(cache / "huggingface"),
                           TORCH_HOME=str(cache / "torch-cache"), CUDA_CACHE_PATH=str(cache / "cuda-cache"),
                           TEMP=str(cache / "tmp"), TMP=str(cache / "tmp"))
    subprocess.Popen([connect["python"], "-m", "fvoice.launcher", "--service-only"], cwd=connect["root"], env=environment,
                     creationflags=subprocess.CREATE_NO_WINDOW, stdin=subprocess.DEVNULL,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        if endpoint := import_endpoint(connect):
            return endpoint
        time.sleep(0.18)
    raise RuntimeError("The local Festival service failed to start.")


def http_request(endpoint, action, payload):
    uri, token = endpoint
    request = Request(uri + "/api/nvda/" + action, data=json.dumps(payload).encode("utf-8"),
                      headers={"Content-Type": "application/json", "X-FVB-Token": token})
    return OPENER.open(request, timeout=35)


def request_audio(endpoint, voice, text, rate, pitch):
    with http_request(endpoint, "speak", {"voice": voice, "text": text, "rate": rate, "pitch": pitch}) as response:
        data = response.read(10 * 1024**2)
    with wave.open(BytesIO(data), "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (FREQUENCY, 1, 2):
            raise RuntimeError("Unexpected Festival audio format.")
        return wav.readframes(wav.getnframes())


class SynthDriver(synthDriverHandler.SynthDriver):
    name = "festivalVoiceBuilder"
    description = "Festival Speech Synthesizer"
    supportedSettings = (synthDriverHandler.SynthDriver.VoiceSetting(),
                         synthDriverHandler.SynthDriver.VariantSetting(),
                         synthDriverHandler.SynthDriver.RateSetting(),
                         synthDriverHandler.SynthDriver.PitchSetting(),
                         synthDriverHandler.SynthDriver.VolumeSetting())
    supportedCommands = {BreakCommand, IndexCommand, PitchCommand, RateCommand, VolumeCommand}
    supportedNotifications = {synthIndexReached, synthDoneSpeaking}
    _cache_availableVoices = False
    _cache_availableVariants = False

    @classmethod
    def check(cls):
        return bool(voice_projects())

    def __init__(self):
        super().__init__()
        self._selected = ""
        self._preferred_variants = {}
        self._rate = 50
        self._pitch = 50
        self._volume = 100
        self._generation = 0
        self._ending = Event()
        self._unpaused = Event()
        self._unpaused.set()
        self._queue = Queue()
        self._pcm_cache = OrderedDict()
        self._pcm_cache_size = 0
        self._player = nvwave.WavePlayer(channels=1, samplesPerSec=FREQUENCY, bitsPerSample=16,
                                         outputDevice=config.conf["audio"]["outputDevice"], wantDucking=True)
        self._worker = Thread(target=self._serve, name="Festival speech queue", daemon=True)
        self._worker.start()
        self._warm_selection()

    def _getAvailableVoices(self):
        voices = voice_projects()
        return OrderedDict((key, VoiceInfo(key, info["name"], info["language"])) for key, info in
                           sorted(voices.items(), key=lambda pair: pair[1]["name"].casefold()))

    def _get_availableVoices(self):
        return self._getAvailableVoices()

    def _selection(self, projects):
        if self._selected not in projects:
            self._selected = min(projects, key=lambda key: projects[key]["name"].casefold(), default="")
        project = projects.get(self._selected)
        if not project:
            return "", ""
        variants = project["variants"]
        variant = self._preferred_variants.get(self._selected)
        if variant not in variants:
            variant = project["default"] or next(iter(variants))
        return self._selected, variant

    def _speech_selection(self):
        projects = voice_projects()
        voice, variant = self._selection(projects)
        if not voice:
            return "", None
        return f"{voice}/{variant}", projects[voice]["variants"][variant]["version"]

    def _warm_selection(self):
        voice, version = self._speech_selection()
        if voice:
            self._queue.put((self._generation, None, voice, version))

    def _get_voice(self):
        return self._selection(voice_projects())[0]

    def _set_voice(self, value):
        projects = voice_projects()
        # Older profiles saved the method and quality in the voice ID.
        voice, _, variant = value.partition("/")
        if voice not in projects:
            return
        before = self._selection(projects)
        self._selected = voice
        if variant in projects[voice]["variants"]:
            self._preferred_variants[voice] = variant
        if self._selection(projects) != before:
            self.cancel()
            self._warm_selection()

    def _getAvailableVariants(self):
        projects = voice_projects()
        voice, _ = self._selection(projects)
        variants = projects[voice]["variants"] if voice else {}
        return OrderedDict((key, VoiceInfo(key, info["name"])) for key, info in variants.items())

    def _get_availableVariants(self):
        return self._getAvailableVariants()

    def _get_variant(self):
        return self._selection(voice_projects())[1]

    def _set_variant(self, value):
        projects = voice_projects()
        voice, current = self._selection(projects)
        if voice and value != current and value in projects[voice]["variants"]:
            self._preferred_variants[voice] = value
            self.cancel()
            self._warm_selection()

    def _get_language(self):
        projects = voice_projects()
        voice, _ = self._selection(projects)
        return projects[voice]["language"] if voice else None

    def _get_rate(self):
        return self._rate

    def _set_rate(self, value):
        self._rate = max(0, min(100, int(value)))

    def _get_pitch(self):
        return self._pitch

    def _set_pitch(self, value):
        self._pitch = max(0, min(100, int(value)))

    def _get_volume(self):
        return self._volume

    def _set_volume(self, value):
        self._volume = max(0, min(100, int(value)))

    def speak(self, speechSequence):
        voice, version = self._speech_selection()
        self._queue.put((self._generation, tuple(speechSequence), voice, version))

    def cancel(self):
        self._generation += 1
        self._unpaused.set()
        try:
            self._player.stop()
        except OSError:
            log.debugWarning("Festival player could not stop", exc_info=True)
        while True:
            try:
                self._queue.get_nowait()
            except Empty:
                return

    def pause(self, switch):
        if switch:
            self._unpaused.clear()
        else:
            self._unpaused.set()
        try:
            self._player.pause(switch)
        except OSError:
            log.debugWarning("Festival player could not change pause state", exc_info=True)

    def terminate(self):
        self._ending.set()
        self.cancel()
        self._queue.put(None)
        self._player.close()

    def _is_current(self, generation):
        return not self._ending.is_set() and generation == self._generation

    def _feed(self, data, generation, volume):
        if not self._is_current(generation):
            return
        self._player.open()
        self._player.setVolume(all=max(0.000001, volume / 100))
        for offset in range(0, len(data), 2 * FREQUENCY // 5):
            self._unpaused.wait()
            if not self._is_current(generation):
                return
            self._player.feed(data[offset:offset + 2 * FREQUENCY // 5])

    def _serve(self):
        endpoint = None
        while (item := self._queue.get()) is not None:
            generation, sequence, voice, version = item
            if not self._is_current(generation):
                continue
            if sequence is None:
                try:
                    if voice:
                        endpoint = endpoint or get_endpoint()
                        with http_request(endpoint, "warm", {"voice": voice}):
                            pass
                except (OSError, ValueError, RuntimeError):
                    endpoint = None
                continue
            try:
                if not voice:
                    raise RuntimeError("No Festival voice is enabled.")
                if endpoint is None:
                    endpoint = get_endpoint()
                spoken = []
                rate, pitch, volume = self._rate, self._pitch, self._volume
                for part in (*sequence, None):
                    if not self._is_current(generation):
                        break
                    if isinstance(part, str):
                        spoken.append(part)
                        continue
                    if spoken:
                        text = " ".join(spoken).strip()
                        spoken.clear()
                        if text and any(char.isalnum() for char in text):
                            self._play_text(endpoint, voice, version, text, generation, rate, pitch, volume)
                    if isinstance(part, IndexCommand):
                        self._player.sync()
                        if self._is_current(generation):
                            synthIndexReached.notify(synth=self, index=part.index)
                    elif isinstance(part, BreakCommand):
                        self._feed(b"\0\0" * (FREQUENCY * max(0, part.time) // 1000), generation, volume)
                    elif isinstance(part, PitchCommand):
                        pitch = max(0, min(100, part.newValue))
                    elif isinstance(part, RateCommand):
                        rate = max(0, min(100, part.newValue))
                    elif isinstance(part, VolumeCommand):
                        volume = max(0, min(100, part.newValue))
                if self._is_current(generation):
                    self._player.idle()
                    synthDoneSpeaking.notify(synth=self)
            except Exception:
                endpoint = None
                if self._is_current(generation):
                    log.error("Festival Speech Synthesizer is unavailable", exc_info=True)
                    synthDoneSpeaking.notify(synth=self)
                    queueHandler.queueFunction(queueHandler.eventQueue, self._restore_speech)

    def _play_text(self, endpoint, voice, version, text, generation, rate, pitch, volume):
        words = text.split()
        phrases = []
        if len(words) > 18:
            phrases.append(" ".join(words[:8]))
            words = words[8:]
        phrases.extend(" ".join(words[index:index + 24]) for index in range(0, len(words), 24))
        for segment in phrases:
            if not self._is_current(generation):
                return
            key = (voice, version, rate, pitch, segment)
            pcm = self._pcm_cache.get(key)
            if pcm is None:
                pcm = request_audio(endpoint, voice, segment, rate, pitch)
                if version and len(pcm) <= CACHE_LIMIT:
                    self._pcm_cache[key] = pcm
                    self._pcm_cache_size += len(pcm)
                    while self._pcm_cache_size > CACHE_LIMIT or len(self._pcm_cache) > 64:
                        _, evicted = self._pcm_cache.popitem(last=False)
                        self._pcm_cache_size -= len(evicted)
            else:
                self._pcm_cache.move_to_end(key)
            self._feed(pcm, generation, volume)

    def _restore_speech(self):
        if synthDriverHandler.getSynth() is self:
            synthDriverHandler.setSynth(None)
            synthDriverHandler.setSynth("auto", isFallback=True)
            import ui
            ui.message("Festival Speech Synthesizer is unavailable. NVDA switched to its default synthesizer.")
