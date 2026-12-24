"""Adapt Festival's F0 and mel-cepstra to the 24 kHz Vocos checkpoint."""

from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile
import wave

import numpy as np
from scipy.signal import resample_poly
from threadpoolctl import threadpool_limits

from voice import RATE, check_wave


MODEL_PATH = Path("/opt/fvb/vocos-v1/model.onnx")
MODEL_RATE = 24000
FFT_SIZE = 1024
HOP = 256
MEL_COUNT = 100
WINDOW = np.hanning(FFT_SIZE + 1)[:-1]
FREQUENCIES = np.fft.rfftfreq(FFT_SIZE, 1 / MODEL_RATE)
BIN_WIDTH = MODEL_RATE / FFT_SIZE
INPUT_GAIN = 1.35
MEL_ALPHA = 0.455  # FestVox's 22,050 Hz mel-cepstral analysis.
FORMANT_EMPHASIS = 0.3
PITCH_WEIGHTS = np.array([1, 2, 3, 4, 5, 4, 3, 2, 1]) / 25


@lru_cache(maxsize=1)
def load_vocos():
    if not MODEL_PATH.is_file():
        raise RuntimeError("The Vocos model is missing. Run install.bat to repair the speech runtime.")
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError("Vocos requires ONNX Runtime. Run install.bat to repair the speech runtime.") from exc

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(MODEL_PATH), sess_options=options, providers=["CPUExecutionProvider"])


@lru_cache(maxsize=1)
def mel_filters():
    # Vocos was trained with torchaudio's unnormalized HTK triangular filters.
    edge_mels = np.linspace(0, 2595 * np.log10(1 + MODEL_RATE / 1400), MEL_COUNT + 2)
    edges = 700 * (10 ** (edge_mels / 2595) - 1)
    distances = FREQUENCIES[:, None] - edges[None, :]
    slopes = np.diff(edges)
    return np.maximum(0, np.minimum(distances[:, :-2] / slopes[:-1],
                                    -distances[:, 2:] / slopes[1:])).astype(np.float32)


@lru_cache(maxsize=4)
def cepstral_basis(order):
    angular = 2 * np.pi * np.minimum(FREQUENCIES, RATE / 2) / RATE
    warped = angular + 2 * np.arctan2(MEL_ALPHA * np.sin(angular), 1 - MEL_ALPHA * np.cos(angular))
    return np.cos(np.arange(order)[:, None] * warped).astype(np.float32)


def stabilize_f0(f0):
    """Filter short F0 jumps without mixing pitch across unvoiced spans."""
    voiced = np.isfinite(f0) & (f0 > 0)
    edges = np.flatnonzero(np.diff(np.r_[False, voiced, False]))
    result = np.zeros(len(f0))
    for start, end in zip(edges[::2], edges[1::2], strict=True):
        if end - start == 1:
            continue
        pitch = np.log(f0[start:end].clip(50, 650))
        median = np.median(np.lib.stride_tricks.sliding_window_view(np.pad(pitch, 2, mode="edge"), 5), axis=1)
        pitch = np.clip(pitch, median - 0.06, median + 0.06)
        padded = np.pad(pitch, 4, mode="edge")
        result[start:end] = np.exp(np.convolve(padded, PITCH_WEIGHTS, mode="valid")).clip(50, 650)
    return result


def excitation_power(pitch):
    """Approximate the expected Hann-window power of harmonics and breath noise."""
    spacing = pitch / BIN_WIDTH
    harmonics = np.arange(1, int(RATE / (2 * 50)) + 1)
    positions = spacing[:, None] * harmonics
    rows, orders = np.nonzero((positions > 0) & (positions < RATE / (2 * BIN_WIDTH)))
    position = positions[rows, orders]
    lower = position.astype(np.intp)
    fraction = position - lower
    impulse = np.zeros((len(pitch), len(FREQUENCIES)), dtype=np.float32)
    np.add.at(impulse, (rows, lower), spacing[rows] * (1 - fraction))
    np.add.at(impulse, (rows, lower + 1), spacing[rows] * fraction)
    harmonic = (2 / 3) * impulse
    harmonic[:, 1:] += impulse[:, :-1] / 6
    harmonic[:, :-1] += impulse[:, 1:] / 6
    noise = np.interp(FREQUENCIES, [0, 1000, 4000, 8000, RATE / 2], [0.004, 0.008, 0.04, 0.18, 0.4])
    return np.where(pitch[:, None] > 0, (1 - noise) * harmonic + noise, 1).astype(np.float32)


def conditioning(f0, cepstrum, frame_ms):
    count = max(1, round(len(f0) * frame_ms * MODEL_RATE / 1000))
    positions = np.arange((count + HOP - 1) // HOP + 1) * (HOP * 1000 / (MODEL_RATE * frame_ms))
    positions = positions.clip(0, len(f0) - 1)
    left = positions.astype(np.intp)
    right = np.minimum(left + 1, len(f0) - 1)
    fraction = positions - left
    pitch = stabilize_f0(f0)
    voiced_pair = (pitch[left] > 0) & (pitch[right] > 0)
    pitch = np.where(voiced_pair, pitch[left] * (1 - fraction) + pitch[right] * fraction,
                     pitch[np.rint(positions).astype(np.intp)])
    frames = (cepstrum[left] * (1 - fraction[:, None]) + cepstrum[right] * fraction[:, None]).astype(np.float32)

    # The source spectra are in PCM16 units. Vocos expects log mel magnitudes
    # from a Hann-windowed STFT of audio scaled to [-1, 1].
    basis = cepstral_basis(frames.shape[1])
    envelope = np.exp(np.clip(frames @ basis, -30, 17.5))
    # Restore spectral contrast lost in the statistical models while retaining
    # their predicted frame energy.
    frames[:, 1] -= FORMANT_EMPHASIS * MEL_ALPHA * frames[:, 2]
    frames[:, 2:] *= 1 + FORMANT_EMPHASIS
    enhanced = np.exp(np.clip(frames @ basis, -30, 17.5))
    enhanced *= np.sqrt(np.sum(envelope**2, axis=1, keepdims=True) /
                        np.sum(enhanced**2, axis=1, keepdims=True))
    magnitude = enhanced * np.sqrt(excitation_power(pitch) * np.sum(WINDOW**2))
    magnitude *= INPUT_GAIN / 32768
    magnitude *= np.interp(FREQUENCIES, [0, RATE / 2 - 500, RATE / 2], [1, 1, 0])
    mel = np.log(np.maximum(magnitude.astype(np.float32) @ mel_filters(), 1e-7))
    return np.ascontiguousarray(mel.T[None, :, :], dtype=np.float32), count


def inverse_stft(real, imaginary, length):
    frames = np.fft.irfft(real[0].T + 1j * imaginary[0].T, n=FFT_SIZE)
    output = np.zeros(FFT_SIZE + (len(frames) - 1) * HOP)
    weights = np.zeros_like(output)
    window_power = WINDOW**2
    for index, frame in enumerate(frames):
        area = slice(index * HOP, index * HOP + FFT_SIZE)
        output[area] += frame * WINDOW
        weights[area] += window_power
    centered = slice(FFT_SIZE // 2, FFT_SIZE // 2 + length)
    return output[centered] / weights[centered]


def render_mel_cepstrum(f0, cepstrum, frame_ms):
    if (not len(f0) or cepstrum.ndim != 2 or len(f0) != len(cepstrum) or cepstrum.shape[1] < 3
            or not np.isfinite(cepstrum).all() or not np.isfinite(frame_ms) or frame_ms <= 0):
        raise ValueError("Invalid pitch or mel-cepstral parameters for Vocos.")
    with threadpool_limits(limits=1, user_api="blas"):
        mel, length = conditioning(f0, cepstrum, frame_ms)
        real, imaginary = load_vocos().run(["re", "im"], {"mel": mel})
        waveform = inverse_stft(real, imaginary, length)
    samples = resample_poly(waveform, 147, 160) * 32768
    if not len(samples) or not np.isfinite(samples).all():
        raise RuntimeError("Vocos produced invalid audio samples.")
    gain = min(1.0, 31000 / max(1.0, np.max(np.abs(samples))))
    return np.rint(samples * gain).astype("<i2").tobytes()


def write_wave(destination, chunks, *, pause=0, minimum_frames=RATE // 4):
    destination.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(dir=destination.parent, prefix=f".{destination.name}.", suffix=".part", delete=False) as file:
        staging = Path(file.name)
    try:
        with wave.open(str(staging), "wb") as writer:
            writer.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
            for index, chunk in enumerate(chunks):
                if index and pause:
                    writer.writeframes(b"\0" * (pause * 2))
                writer.writeframes(chunk)
        metrics = check_wave(staging, minimum_frames=minimum_frames)
        staging.replace(destination)
    finally:
        staging.unlink(missing_ok=True)
    return metrics
