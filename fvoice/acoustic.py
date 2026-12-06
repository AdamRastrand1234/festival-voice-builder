"""Vocos mel frames measured in the original recordings, with a shared phonetic clock."""

import numpy as np
from scipy.fft import rfft
from scipy.signal import resample_poly

from .vocoder import DOWN, FFT, HOP, MELS, OUTPUT_RATE, UP, analysis_filters

CONTROL_COUNT = 10
SOURCE_HOP = HOP * DOWN / UP


def frame_positions(samples):
    return np.arange(int(np.ceil(samples / SOURCE_HOP)) + 1) * SOURCE_HOP


def mel_windows(signal, centers):
    window, bank = analysis_filters()
    relative = np.arange(-FFT // 2, FFT // 2)
    mels = np.empty((len(centers), MELS), dtype=np.float32)
    for start in range(0, len(centers), 256):
        indexes = centers[start:start + 256, None] + relative
        samples = signal[np.clip(indexes, 0, len(signal) - 1)]
        samples *= (indexes >= 0) & (indexes < len(signal))
        energy = np.abs(rfft(samples * window, axis=1))
        mels[start:start + len(indexes)] = np.log(np.maximum(energy @ bank, 1e-7))
    return mels


def recording_mel(audio):
    signal = resample_poly(audio, UP, DOWN)
    centers = np.arange(len(frame_positions(len(audio)))) * HOP
    return mel_windows(signal, centers)


def frame_units(lengths):
    edges = np.r_[0, np.cumsum(lengths, dtype=np.int64)]
    positions = np.minimum(frame_positions(edges[-1]), edges[-1] - 1e-4)
    owner = np.searchsorted(edges[1:], positions, side="right")
    progress = ((positions - edges[owner]) / lengths[owner]).astype(np.float32)
    return edges, positions, owner, progress


def timing_controls(units, phrases=(0,)):
    # Each row has duration, phone, the four Festival flags, a source switch and period.
    edges, positions, owner, progress = frame_units(units[:, 0])
    duration, phone, half, stress, begins, ends, _, period = units[owner].T
    switches = edges[np.flatnonzero(units[:, 6])]
    distance = np.full(len(positions), 1.0, dtype=np.float32)
    if len(switches):
        next_index = np.searchsorted(switches, positions)
        next_switch = switches[np.minimum(next_index, len(switches) - 1)]
        last_switch = switches[np.maximum(next_index - 1, 0)]
        samples = np.minimum(np.abs(positions - last_switch), np.abs(positions - next_switch))
        distance = np.minimum(samples / (OUTPUT_RATE * 0.19), 1).astype(np.float32)
    voicing = period > 0
    pitch = np.where(voicing, np.log(155 / np.maximum(period, 1)), 0)
    starts = edges[np.r_[phrases, len(units)]]
    phrase = np.searchsorted(starts[1:], positions, side="right")
    phrase_progress = (positions - starts[phrase]) / (starts[phrase + 1] - starts[phrase])
    features = np.column_stack((half, stress, begins, ends, 2 * progress - 1,
                                np.log(np.maximum(duration, 1) / 1000), voicing, pitch,
                                distance, 2 * phrase_progress - 1)).astype(np.float32)
    return phone.astype(np.int64), features


def selected_recordings(pcm, spans, origins, positions=None):
    """Measure around selected samples in their real recording context."""
    starts = np.r_[0, np.cumsum(spans[:, 1], dtype=np.int64)]
    if positions is None:
        positions = frame_positions(starts[-1])
    positions = np.clip(positions, 0, starts[-1] - 1e-4)
    owner = np.searchsorted(starts[1:], positions, side="right")
    native = origins[owner] + positions - starts[owner]
    grid = native / SOURCE_HOP
    first = np.floor(grid).astype(np.int64)
    offsets = spans[:, 0] - origins
    if np.any(offsets % DOWN):
        raise ValueError("Festival returned recording spans on the wrong analysis grid.")
    shift = offsets // DOWN * UP
    centers = first * HOP + shift[owner]
    unique, map_indexes = np.unique(np.r_[centers, centers + HOP], return_inverse=True)
    audio = resample_poly(pcm.astype(np.float32) / 32768, UP, DOWN)
    mel = mel_windows(audio, unique)
    left, right = np.split(map_indexes, 2)
    fraction = (grid - first).astype(np.float32)[:, None]
    return mel[left] + fraction * (mel[right] - mel[left])
