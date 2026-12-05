"""Reconstruct local joins in the recorded path selected by Hybrid Unit Selection."""

from functools import lru_cache
import shutil

import numpy as np

from hybrid import (BANDS, FFT, FREQUENCIES, RATE, build_hybrid, encode_predictors, fit, frame, predict,
                    read_pcm, validation_mask)


HOP = 110
WINDOW = np.hanning(4 * HOP)
HALF_WINDOW = len(WINDOW) // 2
FRACTIONS = np.linspace(0, 1, 7)
FREQUENCY_BINS = np.fft.rfftfreq(FFT, 1 / RATE)
BAND_CENTERS = np.geomspace(70, 8000, BANDS + 2)[1:-1]
ANGULAR_FREQUENCIES = 2 * np.pi * FREQUENCY_BINS / RATE
HOP_PHASE = ANGULAR_FREQUENCIES * HOP
MAXIMUM_HALF_MASK = 6 * HOP
TRAINING_EXAMPLES = 24000
BANK_FILES = ("recorded-units.npz", "hybrid.json", "network.npz")


def transform(waveform, center):
    return np.fft.rfft(frame(waveform, center, len(WINDOW)) * WINDOW, n=FFT)


def log_bands(spectra):
    return np.log(np.maximum(1e-8, np.abs(spectra)**2 @ FREQUENCIES.T))


def neighbors(left, first, right, last):
    # The analysis frames stop at the masked samples on both sides.
    return np.asarray([transform(left, first - HALF_WINDOW - HOP), transform(left, first - HALF_WINDOW),
                       transform(right, last + HALF_WINDOW), transform(right, last + HALF_WINDOW + HOP)])


def conditioning(spectra, length, left_period, right_period):
    acoustics = (log_bands(spectra).ravel() + 10) / 10
    details = [length / (2 * MAXIMUM_HALF_MASK), np.log1p(left_period) / 6, np.log1p(right_period) / 6]
    return np.concatenate((acoustics, details))


def phone_context(left, right):
    return left[1], left[2], right[2], right[3]


def mask_width(left_period, right_period):
    if not left_period or not right_period:
        return HOP if not left_period and not right_period else 3 * HOP // 2
    return min(MAXIMUM_HALF_MASK, max(2 * HOP, round(2.2 * max(left_period, right_period))))


def fit_joins(work):
    from voice import emit, load_json

    model_info = load_json(work / "hybrid.json")
    files = model_info["files"]
    with np.load(work / "recorded-units.npz") as bank:
        ranges, contexts = bank["ranges"], bank["contexts"]
    natural = (ranges[:-1, 0] == ranges[1:, 0]) & (ranges[:-1, 2] == ranges[1:, 1])
    candidates = np.flatnonzero(natural)
    rng = np.random.default_rng(411)
    chosen = np.sort(rng.choice(candidates, min(len(candidates), TRAINING_EXAMPLES), replace=False))
    phones, features, targets, clips = [], [], [], []
    current = None
    interior = FRACTIONS[1:-1, None]
    for pair in chosen:
        clip, _, boundary, left_period = ranges[pair]
        right_period = ranges[pair + 1, 3]
        if clip != current:
            signal = read_pcm(work / "wav" / (files[clip] + ".wav"))
            current = clip
        width = round(mask_width(left_period, right_period) * rng.uniform(0.7, 1.15))
        first, last = boundary - width, boundary + width
        if first < len(WINDOW) + HOP or last + len(WINDOW) + HOP > len(signal):
            continue
        spectra = neighbors(signal, first, signal, last)
        if np.max(np.abs(spectra)) < 0.02:
            continue
        measured = log_bands([transform(signal, round(first + part * (last - first))) for part in FRACTIONS[1:-1]])
        left, right = log_bands(spectra[[1, 2]])
        baseline = (1 - interior) * left + interior * right
        phones.append(phone_context(contexts[pair], contexts[pair + 1]))
        features.append(conditioning(spectra, last - first, left_period, right_period))
        targets.append((measured - baseline).ravel())
        clips.append(clip)
    emit("Collected natural training transitions", examples=len(clips), recordings=len(set(clips)))
    count = len(model_info["symbols"])
    phones = np.asarray(phones, np.int32)
    features = np.asarray(features, np.float32)
    targets = np.asarray(targets, np.float32)
    clips = np.asarray(clips)
    w, b, mean, scale, _ = fit(phones, features, targets, clips, count, 96, 28,
                              stage="Training the neural join reconstruction model")
    validation = validation_mask(clips)
    matrix = encode_predictors(phones[validation], features[validation], count)
    expected = targets[validation]
    predicted = np.clip(predict(matrix, w, b) * scale + mean, -2.0, 2.0)
    baseline = float(np.sqrt(np.mean(expected**2)))
    rmse = float(np.sqrt(np.mean((expected - predicted)**2)))
    staging = work / "joins.part.npz"
    np.savez(staging, w0=w[0], w1=w[1], w2=w[2], b0=b[0], b1=b[1], b2=b[2], mean=mean, scale=scale,
             phones=count, validation_rmse=rmse, interpolation_rmse=baseline, examples=len(clips))
    staging.replace(work / "joins.npz")
    emit("Local neural join model saved", log_spectral_rmse=round(rmse, 4),
         interpolation_rmse=round(baseline, 4), examples=len(clips))


def build_neural(work, aligned, profile):
    from voice import checkpoint, make_model_tree

    hybrid = aligned.parent / "hybrid" / profile
    if (hybrid / "model.json").is_file() and all((hybrid / name).is_file() for name in BANK_FILES):
        def copy_bank():
            make_model_tree(work, aligned, "clunits")
            for name in BANK_FILES:
                shutil.copyfile(hybrid / name, work / name)

        checkpoint(work, "Reusing the trained Hybrid unit bank", copy_bank)
    else:
        build_hybrid(work, aligned, profile)
    checkpoint(work, "Learning masked transitions from continuous speech", lambda: fit_joins(work))


def load_join_model(work):
    with np.load(work / "joins.npz") as archive:
        return ([archive[f"w{i}"] for i in range(3)], [archive[f"b{i}"] for i in range(3)],
                archive["mean"], archive["scale"], int(archive["phones"]))


def repair_windows(units):
    ends = np.cumsum(units[:, 2] - units[:, 1], dtype=np.int64)
    contiguous = (units[:-1, 0] == units[1:, 0]) & (units[:-1, 2] == units[1:, 1])
    joins = np.flatnonzero(~contiguous)
    boundaries = ends[joins]
    span_edges = [0, *boundaries, ends[-1]]
    windows = []
    for position, (index, at) in enumerate(zip(joins, boundaries, strict=True)):
        index = int(index)
        left, right = units[index:index + 2]
        width = mask_width(left[3], right[3])
        start = int(at - min(width, (at - span_edges[position] + 1) // 2))
        stop = int(at + min(width, (span_edges[position + 2] - at + 1) // 2))
        if windows and start <= windows[-1][1]:
            previous = windows[-1]
            start = previous[1]
            if stop - previous[0] <= 2 * MAXIMUM_HALF_MASK:
                windows[-1] = (previous[0], stop, previous[2], index + 1)
                continue
        windows.append((start, stop, index, index + 1))
    return ends, boundaries, windows


def phase_rate(first, last):
    error = np.angle(last * np.conj(first) * np.exp(-1j * HOP_PHASE))
    return ANGULAR_FREQUENCIES + error / HOP


def reconstruct(spectra, residual, length):
    previous, left, right, following = spectra
    slope_left, slope_right = phase_rate(previous, left), phase_rate(right, following)
    span = length + len(WINDOW)
    error = np.angle(right * np.conj(left) * np.exp(-0.5j * span * (slope_left + slope_right)))
    phase_left = np.angle(left)
    log_left, log_right = np.log(np.abs(left) + 1e-6), np.log(np.abs(right) + 1e-6)
    gain = np.vstack((np.zeros(BANDS), residual.reshape(-1, BANDS), np.zeros(BANDS)))
    waveform = np.zeros(length + 4 * HALF_WINDOW)
    weights = np.zeros_like(waveform)
    for center in range(-HALF_WINDOW, length + HALF_WINDOW, HOP):
        offset = center + HALF_WINDOW
        fraction = offset / span
        phase = phase_left + offset * (slope_left + 0.5 * fraction * (slope_right - slope_left)) + fraction * error
        position = np.clip(center / length, 0, 1) * (len(gain) - 1)
        index = min(int(position), len(gain) - 2)
        correction = gain[index] + (position - index) * (gain[index + 1] - gain[index])
        log_magnitude = (1 - fraction) * log_left + fraction * log_right
        log_magnitude += 0.5 * np.interp(FREQUENCY_BINS, BAND_CENTERS, correction)
        values = np.fft.irfft(np.exp(log_magnitude + 1j * phase), n=FFT)[:len(WINDOW)]
        region = slice(offset, offset + len(WINDOW))
        waveform[region] += values * WINDOW
        weights[region] += WINDOW**2
    patch = slice(2 * HALF_WINDOW, 2 * HALF_WINDOW + length)
    return waveform[patch] / np.maximum(weights[patch], 1e-6)


def render_neural(work, database, sequence, phonetics, files, model):
    @lru_cache(maxsize=24)
    def recording(index):
        return read_pcm(work / "wav" / (files[index] + ".wav"))

    units = database["ranges"][sequence]
    original = np.concatenate([recording(index)[first:last] for index, first, last, _ in units])
    output = original.copy()
    ends, boundaries, windows = repair_windows(units)
    phones, features, anchors = [], [], []
    for start, stop, left, right in windows:
        a, b = units[left], units[right]
        first = int(a[2] + start - ends[left])
        last = int(b[1] + stop - ends[right - 1])
        spectra = neighbors(recording(a[0]), first, recording(b[0]), last)
        anchors.append(spectra)
        features.append(conditioning(spectra, stop - start, a[3], b[3]))
        phones.append(phone_context(phonetics[left], phonetics[right]))
    if windows:
        weights, biases, mean, scale, count = model
        matrix = encode_predictors(np.asarray(phones, np.int32), np.asarray(features, np.float32), count)
        forecast = np.clip(predict(matrix, weights, biases) * scale + mean, -2.0, 2.0)
        for (start, stop, _, _), spectra, residual in zip(windows, anchors, forecast, strict=True):
            patch = reconstruct(spectra, residual, stop - start)
            fade = max(1, min(HOP, len(patch) // 4))
            ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(fade) / fade)
            patch[:fade] = (1 - ramp) * original[start:start + fade] + ramp * patch[:fade]
            release = ramp[::-1]
            patch[-fade:] = (1 - release) * original[stop - fade:stop] + release * patch[-fade:]
            output[start:stop] = patch
    sample_count = sum(stop - start for start, stop, _, _ in windows)
    pcm = np.rint(np.clip(output, -1, 32767 / 32768) * 32768).astype("<i2")
    return pcm, {"source_joins": len(boundaries), "reconstruction_regions": len(windows),
                 "reconstructed_samples": sample_count,
                 "recorded_samples": len(pcm) - sample_count}
