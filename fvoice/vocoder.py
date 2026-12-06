"""Render the selected Festival recordings with the voice's neural decoder."""

import argparse
from functools import lru_cache
import io
import json
from pathlib import Path
from threading import Lock
import time
import wave

from .media import RUNTIME

CHECKPOINT = RUNTIME / "vocos-mel-24khz" / "pytorch_model.bin"
MODEL = "charactr/vocos-mel-24khz"
COARTICULATION_VERSION = "coarticulation-1"
PHRASE_MODEL_VERSION = "phrase-flow-1"
RECORDING_MODEL_VERSION = "recording-codec-1"
REVISION = "0feb3fdd929bcd6649e0e7c5a688cf7dd012ef21"
SHA256 = "97ec976ad1fd67a33ab2682d29c0ac7df85234fae875aefcc5fb215681a91b2a"
SIZE = 54365991
RATE = 24000
OUTPUT_RATE = 22050
UP, DOWN = 160, 147
FFT, HOP, MELS = 1024, 256, 100
_model_lock = Lock()


def install():
    from .install_model import download, sha256

    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    if CHECKPOINT.is_file() and CHECKPOINT.stat().st_size == SIZE and sha256(CHECKPOINT) == SHA256:
        return
    stage = CHECKPOINT.with_suffix(".pending")
    try:
        download(f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{CHECKPOINT.name}?download=true", stage, SIZE)
        if sha256(stage) != SHA256:
            raise RuntimeError("The Vocos model failed SHA-256 verification. Run install.bat again.")
        stage.replace(CHECKPOINT)
    finally:
        stage.unlink(missing_ok=True)
        stage.with_suffix(stage.suffix + ".part").unlink(missing_ok=True)


def load_conditioning(source, *, phonetic_timing=False):
    import numpy as np

    with np.load(source, allow_pickle=False) as data:
        pcm, spans = data["pcm"], data["spans"]
        timing = (data["origins"], data["units"], data["phrases"]) if phonetic_timing else ()
    if pcm.ndim != 1 or pcm.dtype.kind != "i" or spans.ndim != 2 or spans.shape[1] != 3 or not len(spans):
        raise ValueError("Festival did not return valid recording spans.")
    if spans.dtype.kind != "i" or np.any(spans[:, 0] < 0) or np.any(spans[:, 1] <= 0):
        raise ValueError("Festival returned invalid unit boundaries.")
    if np.any(spans[:, 0] + spans[:, 1] > len(pcm)):
        raise ValueError("A Festival unit extends past the source samples.")
    return pcm, spans, *timing


@lru_cache(maxsize=1)
def analysis_filters():
    import numpy as np
    from torchaudio.functional import melscale_fbanks

    window = np.hanning(FFT + 1)[:-1].astype(np.float32)
    bank = melscale_fbanks(FFT // 2 + 1, 0.0, RATE / 2, MELS, RATE).numpy()
    return window, bank


def condition(pcm, spans):
    import numpy as np
    from scipy.fft import rfft
    from scipy.signal import resample_poly

    starts = np.r_[0, np.cumsum(spans[:, 1])]
    offsets = np.rint((spans[:, 0] - starts[:-1]) * (UP / DOWN)).astype(np.int64)
    edges = (starts * UP + DOWN - 1) // DOWN
    length = int(edges[-1])
    recorded = resample_poly(pcm.astype(np.float32) / 32768, UP, DOWN)
    window, bank = analysis_filters()
    centers = np.arange((length + HOP - 1) // HOP + 1) * HOP
    relative = np.arange(-FFT // 2, FFT // 2)
    mels = np.empty((len(centers), MELS), dtype=np.float32)
    for batch in range(0, len(centers), 128):
        center = centers[batch:batch + 128]
        first = np.searchsorted(edges[1:], center + relative[0], side="right")
        last = np.minimum(len(spans) - 1, np.searchsorted(edges[1:], center + relative[-1], side="right"))
        powers = np.zeros((len(center), FFT // 2 + 1), dtype=np.float32)
        for step in range(int(np.max(last - first)) + 1):
            rows = np.flatnonzero(first + step <= last)
            runs = first[rows] + step
            positions = center[rows, None] + relative
            left = positions - edges[runs, None]
            right = edges[runs + 1, None] - 1 - positions
            width = np.clip((edges[runs + 1] - edges[runs]) // 4, 1, RATE // 250)[:, None]
            # A taper of up to 4 ms protects each analysis window from the artificial source edge.
            # Accumulating energy independently keeps the source phases out of the join.
            ramp = np.minimum(np.where(runs[:, None] > 0, left / width, 1.0),
                              np.where(runs[:, None] + 1 < len(spans), right / width, 1.0))
            taper = np.sin(np.clip(ramp, 0, 1) * (np.pi / 2)).astype(np.float32) ** 2
            samples = recorded[np.clip(positions + offsets[runs, None], 0, len(recorded) - 1)]
            samples *= taper * (left >= 0) * (right >= 0)
            magnitude = np.abs(rfft(samples * window, axis=1))
            powers[rows] += magnitude**2
        mels[batch:batch + len(center)] = np.log(np.maximum(np.sqrt(powers) @ bank, 1e-7))

    # Within one voiced phone, bridge a change of recording while keeping that phone's endpoints.
    # The other transitions keep their spectral timing, including short closures and releases.
    for run in np.flatnonzero(spans[:, 2]):
        if not run:
            continue
        seam = edges[run] / HOP
        low = max(int(np.ceil(edges[run - 1] / HOP)), int(seam) - 3)
        high = min(int(edges[run + 1] // HOP), len(mels) - 1, int(seam) + 4)
        if high - low >= 3:
            step = np.arange(1, high - low, dtype=np.float32)[:, None] / (high - low)
            line = (1 - step) * mels[low] + step * mels[high]
            weight = 0.72 * np.sin(np.pi * step)**2
            mels[low + 1:high] += weight * (line - mels[low + 1:high])
    return mels, length


class Vocoder:
    def __init__(self, *, device=None):
        import torch
        from vocos import Vocos
        from vocos.feature_extractors import MelSpectrogramFeatures
        from vocos.heads import ISTFTHead
        from vocos.models import VocosBackbone

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if self.device.type == "cpu" and torch.get_num_threads() > 4:
            torch.set_num_threads(4)
        self.model = Vocos(MelSpectrogramFeatures(RATE, FFT, HOP, MELS, padding="center"),
                           VocosBackbone(MELS, 512, 1536, 8), ISTFTHead(512, FFT, HOP, padding="center"))
        self.model.load_state_dict(torch.load(CHECKPOINT, map_location="cpu", weights_only=True))
        self.model.eval().to(self.device)

    def decode(self, mel, block=512, *, head=None):
        import numpy as np
        import torch

        # 27 context frames in the convolution stack plus the inverse STFT window.
        context = 32
        last = len(mel) - 1
        parts = []
        with torch.inference_mode():
            for start in range(0, last, block):
                end = min(start + block, last)
                left, right = max(0, start - context), min(last, end + context)
                stack = torch.from_numpy(mel[left:right + 1].T.copy()).unsqueeze(0).to(self.device)
                decoded = self.model.decode(stack) if head is None else head(self.model.backbone(stack))
                decoded = decoded[0]
                parts.append(decoded[(start - left) * HOP:(end - left) * HOP].cpu().numpy())
        return np.concatenate(parts)


@lru_cache(maxsize=1)
def _vocoder():
    return Vocoder()


@lru_cache(maxsize=6)
def _acoustic_version(path, revision):
    from safetensors import safe_open

    with safe_open(path, framework="pt", device="cpu") as weights:
        return (weights.metadata() or {}).get("version")


@lru_cache(maxsize=3)
def _acoustic_model(path, revision, device):
    version = _acoustic_version(path, revision)
    if version == RECORDING_MODEL_VERSION:
        from .recording_voice import load_model
    elif version == PHRASE_MODEL_VERSION:
        from .phrase_model import load_model
    elif version == COARTICULATION_VERSION:
        from .coarticulation import load_model
    else:
        raise ValueError("This acoustic model version is unavailable. Rebuild the neural variant.")

    return load_model(path, device)


def voice_model(path, device):
    return _acoustic_model(path, path.stat().st_mtime_ns, device)


def acoustic_path(variant):
    if (variant.get("proof") and (variant.get("metrics") or {}).get("acoustic_model") in
            {COARTICULATION_VERSION, PHRASE_MODEL_VERSION, RECORDING_MODEL_VERSION}):
        return Path(variant["proof"]).with_suffix(".safetensors")
    return None


def recorded_voice(acoustic, realtime):
    import torch

    from .recording_codec import recording_codec

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with _model_lock:
        decoder = None if realtime and device.type == "cpu" else recording_codec()
        return voice_model(acoustic, device), decoder


def warm(acoustic=None, *, realtime=False):
    import numpy as np
    import torch

    if acoustic and _acoustic_version(acoustic, acoustic.stat().st_mtime_ns) == RECORDING_MODEL_VERSION:
        _, decoder = recorded_voice(acoustic, realtime)
        if decoder is not None:
            decoder.render(np.zeros(OUTPUT_RATE // 16, dtype=np.float32))
        return
    with _model_lock:
        model = _vocoder()
        mel = np.full((8, MELS), -14, dtype=np.float32)
        head = None
        if acoustic:
            acoustic_model = voice_model(acoustic, model.device)
            head = getattr(acoustic_model, "waveform_head", None)
            if getattr(acoustic_model, "acoustic_version", None) == PHRASE_MODEL_VERSION:
                from .acoustic import CONTROL_COUNT

                with torch.inference_mode():
                    acoustic_model.generate(torch.from_numpy(mel).to(model.device)[None],
                                            torch.zeros((1, len(mel)), device=model.device, dtype=torch.long),
                                            torch.zeros((1, len(mel), CONTROL_COUNT), device=model.device))
        model.decode(mel, head=head)


def render(source, destination, *, minimum_frames=OUTPUT_RATE // 100, acoustic=None, realtime=False):
    import numpy as np
    from scipy.signal import resample_poly

    started = time.monotonic()
    pcm, spans, *timing = load_conditioning(source, phonetic_timing=bool(acoustic))
    version = _acoustic_version(acoustic, acoustic.stat().st_mtime_ns) if acoustic else None
    if acoustic:
        origins, units, phrases = timing
        if (origins.shape != (len(spans),) or units.ndim != 2 or units.shape[1] != 8 or
                not len(units) or np.any(units[:, 0] <= 0) or units[:, 0].sum() != spans[:, 1].sum() or
                phrases.ndim != 1 or not len(phrases) or phrases[0] != 0 or phrases[-1] >= len(units) or
                np.any(np.diff(phrases) <= 0)):
            raise ValueError("Festival returned an invalid phonetic timeline.")
    if version == RECORDING_MODEL_VERSION:
        from .recording_codec import MODEL as CODEC_MODEL

        voice, decoder = recorded_voice(acoustic, realtime)
        samples = voice.render(pcm, spans, units, phrases, decoder)
        vocoder = CODEC_MODEL if decoder is not None else "recorded-waveform"
    else:
        with _model_lock:
            decoder = _vocoder()
        head = None
        if acoustic:
            voice = voice_model(acoustic, decoder.device)
            if version == PHRASE_MODEL_VERSION:
                from .phrase_model import reconstruct

                mel = reconstruct(voice, pcm, spans, origins, units, phrases)
                head = getattr(voice, "waveform_head", None)
            else:
                from .acoustic import selected_recordings
                from .coarticulation import reconstruct

                raw = selected_recordings(pcm, spans, origins)
                mel = reconstruct(voice, raw, units, phrases)
            length = (int(spans[:, 1].sum()) * UP + DOWN - 1) // DOWN
        else:
            mel, length = condition(pcm, spans)
        wave24 = decoder.decode(mel, head=head)[:length]
        samples = resample_poly(wave24, DOWN, UP)[:int(spans[:, 1].sum())]
        vocoder = MODEL
    if len(samples) < minimum_frames:
        raise RuntimeError("The neural renderer returned speech that was too short.")
    limit = float(np.max(np.abs(samples)))
    if not np.isfinite(limit):
        raise RuntimeError("The neural renderer returned invalid speech.")
    if limit > 0.98:
        samples *= 0.98 / limit
    output = np.rint(samples * 32768).astype("<i2")
    if np.count_nonzero(np.abs(output) > 150) < min(OUTPUT_RATE // 10, max(1, len(output) // 40)):
        raise RuntimeError("The neural renderer returned silent speech.")
    with wave.open(str(destination) if isinstance(destination, Path) else destination, "wb") as file:
        file.setparams((1, 2, OUTPUT_RATE, 0, "NONE", "not compressed"))
        file.writeframes(output.tobytes())
    result = {"seconds": round(len(output) / OUTPUT_RATE, 4), "peak": int(np.max(np.abs(output))),
              "rms_dbfs": round(float(10 * np.log10(np.mean(samples**2))), 2),
              "vocoder": vocoder, "vocoder_seconds": round(time.monotonic() - started, 3)}
    if version is not None:
        result["acoustic_model"] = version
    return result


def wav_bytes(conditioning, acoustic=None, *, realtime=False):
    output = io.BytesIO()
    render(io.BytesIO(conditioning), output, acoustic=acoustic, realtime=realtime)
    return output.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--install", action="store_true")
    action.add_argument("--render", nargs=2, type=Path, metavar=("CONDITIONING", "WAV"))
    parser.add_argument("--acoustic", type=Path)
    args = parser.parse_args()
    if args.install:
        install()
    else:
        source, destination = args.render
        staged = destination.with_suffix(".part")
        try:
            result = render(source, staged, minimum_frames=OUTPUT_RATE // 4, acoustic=args.acoustic)
            staged.replace(destination)
        finally:
            staged.unlink(missing_ok=True)
        print(json.dumps({"stage": "Rendered the validation speech", **result}), flush=True)
