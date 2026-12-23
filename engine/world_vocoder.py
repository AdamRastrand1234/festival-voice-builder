"""Render acoustic parameters with WORLD while retaining voiced pitch contours."""

from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile
import wave

import numpy as np
import pyworld

from voice import RATE, check_wave

FFT_SIZE = pyworld.get_cheaptrick_fft_size(RATE, 55.0)
MEL_ALPHA = 0.455  # The engine's 22,050 Hz mel-cepstral analysis.
FORMANT_EMPHASIS = 0.3
PITCH_WEIGHTS = np.array([1, 2, 3, 4, 5, 4, 3, 2, 1]) / 25
FREQUENCIES = np.linspace(0, RATE / 2, FFT_SIZE // 2 + 1)
VOICED_NOISE = np.interp(FREQUENCIES, [0, 1000, 3000, 6000, RATE / 2], [0.003, 0.005, 0.012, 0.04, 0.10])


def voiced_runs(voiced):
    edges = np.flatnonzero(np.diff(np.r_[False, voiced, False]))
    return zip(edges[::2], edges[1::2], strict=True)


def stabilize_f0(f0):
    """Filter short F0 jumps in log Hz, without mixing pitch across unvoiced spans."""
    voiced = np.isfinite(f0) & (f0 > 0)
    result = np.zeros(len(f0))
    for start, end in voiced_runs(voiced):
        pitch = np.log(f0[start:end].clip(50, 650))
        # A lone predicted voiced frame can sound like a click in a fricative.
        if len(pitch) == 1:
            continue
        median = np.median(np.lib.stride_tricks.sliding_window_view(np.pad(pitch, 2, mode="edge"), 5), axis=1)
        pitch = np.clip(pitch, median - 0.06, median + 0.06)
        padded = np.pad(pitch, 4, mode="edge")
        result[start:end] = np.exp(np.convolve(padded, PITCH_WEIGHTS, mode="valid")).clip(50, 650)
    return result


@lru_cache(maxsize=4)
def mel_basis(order):
    # Evaluate the real mel-cepstral series on WORLD's linear frequency grid.
    frequency = 2 * np.pi * FREQUENCIES / RATE
    warped = frequency + 2 * np.arctan2(MEL_ALPHA * np.sin(frequency), 1 - MEL_ALPHA * np.cos(frequency))
    return np.cos(np.arange(order)[:, None] * warped)


def pcm16(waveform, scale=1.0):
    if not len(waveform) or not np.isfinite(waveform).all():
        raise RuntimeError("WORLD produced invalid audio samples.")
    gain = min(scale, 31000 / max(1.0, np.max(np.abs(waveform))))
    return np.rint(waveform * gain).astype("<i2").tobytes()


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


def render_mel_cepstrum(f0, cepstrum, frame_ms):
    if (not len(f0) or cepstrum.ndim != 2 or len(f0) != len(cepstrum) or cepstrum.shape[1] < 3
            or not np.isfinite(cepstrum).all()):
        raise ValueError("Invalid pitch or mel-cepstral parameters for WORLD.")
    f0 = stabilize_f0(f0)
    # The ClusterGen and HTS models encode log amplitude in PCM units.
    basis = mel_basis(cepstrum.shape[1])
    original = np.exp(np.clip(2 * (cepstrum @ basis), -60, 35))
    # Counter the statistical models' spectral averaging with a mel-cepstral
    # postfilter, preserving the original power of each frame.
    enhanced = cepstrum.copy()
    enhanced[:, 1] -= FORMANT_EMPHASIS * MEL_ALPHA * cepstrum[:, 2]
    enhanced[:, 2:] *= 1 + FORMANT_EMPHASIS
    envelope = np.exp(np.clip(2 * (enhanced @ basis), -60, 35))
    envelope *= original.sum(axis=1, keepdims=True) / envelope.sum(axis=1, keepdims=True)
    # The source models use a mostly periodic excitation for voiced frames.
    # Keep that balance when reconstructing their missing aperiodicity bands.
    noise = np.where(f0[:, None] > 0, VOICED_NOISE, 0.999)
    return pcm16(pyworld.synthesize(f0, envelope, noise, RATE, frame_period=frame_ms))
