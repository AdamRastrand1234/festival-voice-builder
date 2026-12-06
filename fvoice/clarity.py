"""Use the selected recordings to restore the clarity of a neural waveform."""

import numpy as np
from scipy.fft import irfft, rfft, rfftfreq
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.signal import firwin, oaconvolve

from .vocoder import OUTPUT_RATE


WINDOW = 1024
FFT = 2048
HOP = 240
BLOCK = 192
CONTEXT = 7
WINDOW_VALUES = np.hanning(WINDOW + 1)[:-1].astype(np.float32)
WINDOW_POWER = WINDOW_VALUES**2
OFFSETS = np.arange(WINDOW) - WINDOW // 2
FREQUENCIES = rfftfreq(FFT, 1 / OUTPUT_RATE).astype(np.float32)
PITCH_BAND = (FREQUENCIES >= 65) & (FREQUENCIES <= 2600)
PITCH_LAGS = np.arange(OUTPUT_RATE // 485, OUTPUT_RATE // 58 + 1)
WINDOW_CORRELATION = irfft(np.abs(rfft(WINDOW_VALUES, FFT))**2, FFT)
WINDOW_CORRECTION = WINDOW_CORRELATION[0] / WINDOW_CORRELATION[:PITCH_LAGS[-1] + 2]

BAND_EDGES = (0, 180, 335, 505, 690, 915, 1195, 1510, 1880, 2320, 2860, 3500, 4300, 5300, 6560, 8100, 9900, 11026)
BAND_CENTERS = (np.asarray(BAND_EDGES[1:]) + BAND_EDGES[:-1]) / 2
BAND_BINS = np.searchsorted(FREQUENCIES, BAND_EDGES)
BANDS = tuple(slice(left, right) for left, right in zip(BAND_BINS[:-1], BAND_BINS[1:]))
MID_BAND = slice(np.searchsorted(FREQUENCIES, 350), np.searchsorted(FREQUENCIES, 3500))
BAND_LOOKUP = np.interp(FREQUENCIES, BAND_CENTERS, np.arange(len(BANDS))).astype(np.float32)
BAND_LOWER = BAND_LOOKUP.astype(np.intp)
BAND_UPPER = np.minimum(BAND_LOWER + 1, len(BANDS) - 1)
BAND_FRACTION = BAND_LOOKUP - BAND_LOWER.astype(np.float32)
PERIODIC_BAND = firwin(65, 2900, fs=OUTPUT_RATE).astype(np.float32)


def spectra(audio, centers):
    indices = centers[:, None] + OFFSETS
    windows = audio[np.clip(indices, 0, len(audio) - 1)].astype(np.float32)
    if audio.dtype.kind == "i":
        windows *= 1 / 32768
    windows *= (indices >= 0) & (indices < len(audio))
    return rfft(windows * WINDOW_VALUES, FFT, axis=-1)


def pitch_and_periodicity(power):
    """Find a short-time period in the voiced frequency band."""
    correlation = irfft(power * PITCH_BAND, FFT, axis=-1)[:, :len(WINDOW_CORRECTION)]
    correlation *= WINDOW_CORRECTION / np.maximum(correlation[:, :1], 1e-8)
    peaks = correlation[:, PITCH_LAGS]
    maxima = (peaks > correlation[:, PITCH_LAGS - 1]) & (peaks >= correlation[:, PITCH_LAGS + 1])
    # Prefer the fundamental period over a distant repeating multiple when the peaks are close.
    preference = np.linspace(1, .84, len(PITCH_LAGS), dtype=np.float32)
    ranks = np.where(maxima, peaks * preference, -1)
    lag = PITCH_LAGS[np.argmax(ranks, axis=1)]
    rows = np.arange(len(power))
    left, middle, right = correlation[rows, lag - 1], correlation[rows, lag], correlation[rows, lag + 1]
    denominator = np.minimum(left - 2 * middle + right, -1e-5)
    refined = lag + np.clip(.5 * (left - right) / denominator, -.5, .5)
    confidence = np.where(np.any(maxima, axis=1), middle, 0)
    return (OUTPUT_RATE / refined).astype(np.float32), confidence.clip(0, .98)


def band_power(power):
    return np.column_stack([power[:, band].mean(axis=1) for band in BANDS])


def spectral_shape(power, levels):
    return np.log(levels + 1e-6) - np.log(power[:, MID_BAND].mean(axis=1, keepdims=True) + 1e-6)


def aperiodic_power(power, pitch):
    harmonics = FREQUENCIES / pitch[:, None]
    distance = np.abs(harmonics - np.rint(harmonics)) * pitch[:, None]
    width = np.minimum(.245 * pitch[:, None], 16 + .0045 * FREQUENCIES)
    # A soft mask keeps the existing phase and protects energy close to each harmonic.
    noise = (1 - np.exp(-.5 * (distance / width)**2))**2
    total = band_power(power)
    valleys = np.column_stack([
        (power[:, band] * noise[:, band]).sum(axis=1) / np.maximum(noise[:, band].sum(axis=1), 1e-5)
        for band in BANDS
    ])
    return total, (valleys + 1e-7) / (total + 1e-7), noise


def select_centers(positions, spans, unit_lengths, duration_plan):
    source_edges = np.r_[0, np.cumsum(unit_lengths)]
    timing_edges = np.r_[0, np.cumsum(duration_plan)]
    selected = np.minimum(np.interp(positions, timing_edges, source_edges), source_edges[-1] - .001)
    span_edges = np.r_[0, np.cumsum(spans[:, 1])]
    owner = np.searchsorted(span_edges[1:], selected, side="right")
    return np.rint(spans[owner, 0] + selected - span_edges[owner]).astype(np.intp)


def join_strength(positions, units, duration_plan):
    # Within a phone, a switch of recording should have no abrupt spectral movement.
    same = np.r_[False, units[1:, 1] == units[:-1, 1]]
    voiced = (units[:, 7] > 0) & np.r_[False, units[:-1, 7] > 0]
    joins = np.r_[0, np.cumsum(duration_plan)][:-1][same & (units[:, 6] != 0) & voiced]
    if not len(joins):
        return np.zeros(len(positions), dtype=np.float32)
    after = np.searchsorted(joins, positions)
    left = np.abs(positions - joins[np.maximum(after - 1, 0)])
    right = np.abs(positions - joins[np.minimum(after, len(joins) - 1)])
    return np.exp(-.5 * (np.minimum(left, right) / (OUTPUT_RATE * .019))**2).astype(np.float32)


def expand_bands(values):
    return values[:, BAND_LOWER] + BAND_FRACTION * (values[:, BAND_UPPER] - values[:, BAND_LOWER])


def spectral_gain(output, original, joins, pauses):
    power = np.abs(output)**2
    reference = np.abs(original)**2
    pitch, confidence = pitch_and_periodicity(power)
    source_pitch, source_confidence = pitch_and_periodicity(reference)
    voiced = ((confidence - .35) / .31).clip(0, 1) * ((source_confidence - .42) / .28).clip(0, 1)
    voiced *= (reference[:, MID_BAND].mean(axis=1) > 2e-5)

    level, noise, mask = aperiodic_power(power, pitch)
    source_level, source_noise, _ = aperiodic_power(reference, source_pitch)
    current_shape = spectral_shape(power, level)
    source_shape = spectral_shape(reference, source_level)
    # Restore the recorded speaker's broad vowel resonances and match their local breath floor.
    shape = (.43 * (source_shape - current_shape)).clip(-.70, .56)
    shape *= np.clip((BAND_CENTERS - 220) / 650, .12, 1).astype(np.float32)
    shape *= 1 - .32 * joins[:, None]
    noise = (.91 * np.log((source_noise + .055) / (noise + .055))).clip(-1.30, 0)
    shape = gaussian_filter1d(shape * voiced[:, None], 1.25, axis=0)
    noise = gaussian_filter1d(noise * voiced[:, None], 1.25, axis=0)
    # Festival inserts defined silent spans. Taper any synthetic tail into their silence.
    pause_gain = (.5 * np.log((reference.mean(axis=1) + .0002) / (power.mean(axis=1) + .0002))).clip(-.75, 0)
    pause_gain = gaussian_filter1d(pause_gain * pauses, 1.35)
    return np.exp(expand_bands(shape) + mask * expand_bands(noise) + pause_gain[:, None]), source_confidence


def reinforce_periodicity(samples, positions, source_confidence):
    """Reduce excess irregular excitation by averaging corresponding points of adjacent cycles."""
    measurements = []
    for at in range(0, len(positions), BLOCK):
        power = np.abs(spectra(samples, positions[at:at + BLOCK]))**2
        measurements.append(np.column_stack(pitch_and_periodicity(power)))
    pitch, confidence = np.concatenate(measurements).T
    median_pitch = median_filter(pitch, size=3, mode="nearest")
    stability = np.clip(1 - np.abs(np.log(pitch / median_pitch)) / .125, 0, 1)

    decoded_noise = (1 - confidence) / np.maximum(confidence, .1)
    recorded_noise = (1 - source_confidence) / np.maximum(source_confidence, .1)
    # For equal-gain adjacent cycles, retain enough residual energy to match the recording.
    ratio = (.38 + .62 * recorded_noise / np.maximum(decoded_noise, 1e-4)).clip(1 / 3, 1)
    blend = (2 - np.sqrt(6 * ratio - 2)) / 3
    blend *= ((confidence - .48) / .30).clip(0, 1) * ((source_confidence - .59) / .26).clip(0, 1)
    blend = gaussian_filter1d(blend * stability, 1.35)
    if not np.any(blend > .01):
        return samples

    low = oaconvolve(samples, PERIODIC_BAND, mode="same")
    result = samples.copy()
    step = BLOCK * HOP
    extra = 2 * PITCH_LAGS[-1]
    for start in range(0, len(samples), step):
        end = min(start + step, len(samples))
        lo, hi = max(0, start - extra), min(len(samples), end + extra)
        grid = np.arange(lo, hi)
        current = slice(start - lo, end - lo)
        run_pitch = np.interp(grid, positions, median_pitch)
        phase = np.cumsum(run_pitch / OUTPUT_RATE)
        earlier = np.interp(phase[current] - 1, phase, low[lo:hi])
        later = np.interp(phase[current] + 1, phase, low[lo:hi])
        wet = np.interp(grid[current], positions, blend)
        result[start:end] += wet * (.5 * (earlier + later) - low[start:end])
    return result


def smooth_joins(samples, positions, joins, weights):
    """Interpolate the spectral envelope across recording switches inside voiced phones."""
    active = np.flatnonzero(joins > .02)
    if not len(active):
        return samples
    correction = np.zeros_like(weights)
    for region in np.split(active, np.flatnonzero(np.diff(active) > 1) + 1):
        start, end = int(region[0]), int(region[-1]) + 1
        lo, hi = max(0, start - 10), min(len(positions), end + 10)
        spectrum = spectra(samples, positions[lo:hi])
        power = np.abs(spectrum)**2
        shape = spectral_shape(power, band_power(power))
        _, confidence = pitch_and_periodicity(power)
        voiced = ((confidence - .43) / .32).clip(0, 1)
        delta = (gaussian_filter1d(shape, 2.4, axis=0) - shape).clip(-1.15, 1.15)
        gain = .69 * delta * (voiced * joins[lo:hi])[:, None]
        batch = slice(start - lo, end - lo)
        difference = irfft(spectrum[batch] * np.expm1(expand_bands(gain[batch])), FFT, axis=-1)[:, :WINDOW]
        for position, frame in zip(positions[start:end], difference * WINDOW_VALUES):
            correction[position:position + WINDOW] += frame
    output = slice(WINDOW // 2, WINDOW // 2 + len(samples))
    return samples + correction[output] / np.maximum(weights[output], 1e-8)


def restore_clarity(samples, pcm, spans, units, duration_plan):
    """Restore voiced timbre at the planned timings without inserting waveform cuts."""
    positions = np.arange(0, len(samples) + HOP, HOP)
    centers = select_centers(positions, spans, units[:, 0], duration_plan)
    joins = join_strength(positions, units, duration_plan)
    owners = np.minimum(np.searchsorted(np.cumsum(duration_plan), positions, side="right"), len(units) - 1)
    pauses = np.all(units[owners, 1:] == 0, axis=1)
    restored = np.zeros(int(positions[-1]) + WINDOW, dtype=np.float32)
    weights = np.zeros_like(restored)
    source_confidence = np.empty(len(positions), dtype=np.float32)
    for start in range(0, len(positions), BLOCK):
        end = min(start + BLOCK, len(positions))
        lo, hi = max(0, start - CONTEXT), min(end + CONTEXT, len(positions))
        output = spectra(samples, positions[lo:hi])
        original = spectra(pcm, centers[lo:hi])
        gain, periodicity = spectral_gain(output, original, joins[lo:hi], pauses[lo:hi])
        batch = slice(start - lo, end - lo)
        source_confidence[start:end] = periodicity[batch]
        frames = irfft(output[batch] * gain[batch], FFT, axis=-1)[:, :WINDOW]
        for position, frame in zip(positions[start:end], frames * WINDOW_VALUES):
            window = slice(position, position + WINDOW)
            restored[window] += frame
            weights[window] += WINDOW_POWER
    output = slice(WINDOW // 2, WINDOW // 2 + len(samples))
    waveform = restored[output] / np.maximum(weights[output], 1e-8)
    waveform = reinforce_periodicity(waveform, positions, source_confidence)
    return smooth_joins(waveform, positions, joins, weights)
