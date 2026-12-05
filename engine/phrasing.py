"""Re-time recorded speech on a shared pitch clock through each voiced span."""

import numpy as np


RATE = 22050
HOP = round(0.005 * RATE)


def cycle_similarity(signal, left, center, right):
    radius = min(center - left, right - center) // 2
    if radius < 10 or left - radius < 0 or right + radius > len(signal):
        return 0
    cycles = np.stack([signal[mark - radius:mark + radius] for mark in (left, center, right)])
    cycles -= cycles.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(cycles, axis=1)
    if norm[1] < 0.03:
        return 0
    return float(np.mean((cycles[[0, 2]] @ cycles[1]) / np.maximum(norm[[0, 2]] * norm[1], 1e-8)))


def voiced_epochs(signal, marks, first, last, period):
    if not period or len(marks) < 3:
        return None
    before = max(1, np.searchsorted(marks, first - 0.65 * period))
    after = min(len(marks) - 1, np.searchsorted(marks, last + 0.65 * period))
    if before >= after:
        return None
    centers = marks[before:after]
    left = centers - marks[before - 1:after - 1]
    right = marks[before + 1:after + 1] - centers
    consistent = (left >= 0.68 * period) & (left <= 1.46 * period) & (right >= 0.68 * period) & (right <= 1.46 * period)
    candidates = np.flatnonzero(consistent)
    usable = [index for index in candidates
              if cycle_similarity(signal, marks[before + index - 1], centers[index], marks[before + index + 1]) >= 0.56]
    if not usable:
        return None
    return centers[usable], (0.5 * (left + right))[usable]


def smooth_path(centers, observations, timeline, sigma):
    path = np.interp(timeline, centers, observations)
    reach = round(2.75 * sigma)
    steps = np.arange(-reach, reach + 1)
    weights = np.exp(-0.5 * (steps / sigma)**2)
    return np.convolve(np.pad(path, reach, mode="edge"), weights / weights.sum(), mode="valid")


def equalize_period(signal, anchor, begin, end, correction):
    # Apply a small envelope change to the original waveform and retain its phase.
    padding = 32
    size = 1 << (end - begin + 2 * padding - 1).bit_length()
    start = anchor + begin - padding
    stop = anchor + end + padding
    first, last = max(0, start), min(len(signal), stop)
    samples = np.zeros(size)
    samples[first - start:last - start] = signal[first:last]
    frequencies = np.fft.rfftfreq(size, 1 / RATE)
    bands = np.geomspace(70, 8000, len(correction) + 2)[1:-1]
    gain = np.exp(0.5 * np.interp(frequencies, bands, correction))
    return np.fft.irfft(np.fft.rfft(samples) * gain, n=size)[padding:padding + end - begin]


def synthesize_voiced_span(output, units, epochs, edges, targets, levels, timbre, recording):
    size = int(edges[-1])
    timeline = np.arange(0, size + HOP, HOP)
    centers = 0.5 * (edges[:-1] + edges[1:])
    periods = np.log([np.median(points[1]) for points in epochs])
    pitch = smooth_path(centers, periods, timeline, sigma=7)
    guide = np.where(targets[:, 1] >= np.log(RATE / 500), targets[:, 1], periods)
    preferred = smooth_path(centers, np.clip(guide, periods - 0.38, periods + 0.38), timeline, sigma=10)
    period_path = np.exp(0.77 * pitch + 0.23 * preferred)
    level = smooth_path(centers, levels, timeline, sigma=5)
    changes = np.flatnonzero(np.max(np.abs(timbre), axis=1) > 0.08)
    cuts = edges[changes + 1]
    colour_radius = round(0.048 * RATE)

    accum = np.zeros(size, dtype=np.float32)
    weights = np.zeros_like(accum)
    first, last = units[0, 1:3]
    initial = epochs[0][0]
    inside = initial[(initial >= first) & (initial < last)]
    start = inside[0] if inside.size else initial[np.argmin(abs(initial - first))]
    clock = float((start - first) * edges[1] / (last - first))
    while clock > 0:
        clock -= period_path[0]
    while clock < size + period_path[-1]:
        target_period = float(np.interp(clock, timeline, period_path))
        index = min(len(units) - 1, int(np.searchsorted(edges[1:], clock, side="right")))
        source, first, last, _ = units[index]
        fraction = np.clip((clock - edges[index]) / (edges[index + 1] - edges[index]), 0, 1)
        position = first + fraction * (last - first - 1)
        marks, local_periods = epochs[index]
        nearest = np.searchsorted(marks, position)
        candidates = np.asarray([max(0, nearest - 1), min(len(marks) - 1, nearest)])
        chosen = candidates[np.argmin(np.abs(marks[candidates] - position))]
        anchor = int(marks[chosen])
        center = round(clock)
        radius = round(max(0.83 * target_period, min(1.19 * target_period, local_periods[chosen])))
        signal = recording(source)
        begin = max(-radius, -anchor, -center)
        end = min(radius + 1, len(signal) - anchor, size - center)
        if begin < end:
            window = (0.5 + 0.5 * np.cos(np.pi * np.arange(begin, end) / radius)).astype(np.float32)
            gain = np.exp(np.clip(np.interp(clock, timeline, level) - levels[index], -0.29, 0.29))
            samples = signal[anchor + begin:anchor + end]
            if len(cuts):
                closest = int(np.argmin(np.abs(cuts - clock)))
                distance = cuts[closest] - clock
                if abs(distance) < colour_radius:
                    blend = np.copysign(0.25 * (1 + np.cos(np.pi * distance / colour_radius)), distance)
                    samples = equalize_period(signal, anchor, begin, end, blend * timbre[changes[closest]])
            region = slice(center + begin, center + end)
            accum[region] += samples * window * gain
            weights[region] += window
        clock += target_period

    positions = np.arange(size)
    edge = np.minimum(positions / period_path[0], (size - 1 - positions) / period_path[-1])
    envelope = (0.5 - 0.5 * np.cos(np.pi * np.clip(edge, 0, 1))) * np.minimum(1, weights / 0.55)
    output *= 1 - envelope
    output += envelope * accum / np.maximum(weights, 0.001)
    return envelope


def render_phrase(units, targets, levels, timbre, recording, pitchmarks):
    recorded_lengths = units[:, 2] - units[:, 1]
    epochs = [voiced_epochs(recording(source), pitchmarks(source), first, last, period) if period else None
              for source, first, last, period in units]
    voiced = [part is not None for part in epochs]
    breaks = np.flatnonzero(np.diff([False, *voiced, False]))
    spans = [(first, last) for first, last in zip(breaks[::2], breaks[1::2])
             if recorded_lengths[first:last].sum() >= 3 * max(units[first:last, 3])]

    # Adjust the two halves of a phone together. Keep the timing of unvoiced releases.
    expected = RATE * np.exp(np.clip(targets[:, 0], np.log(0.005), np.log(0.4)))
    rate = np.log(expected.reshape(-1, 2).sum(axis=1) / recorded_lengths.reshape(-1, 2).sum(axis=1))
    scale = np.repeat(np.exp(0.34 * np.clip(rate, -0.43, 0.37)), 2)
    lengths = recorded_lengths.copy()
    for first, last in spans:
        lengths[first:last] = np.maximum(2, np.rint(lengths[first:last] * scale[first:last])).astype(lengths.dtype)

    parts = []
    for length, (source, first, last, _) in zip(lengths, units, strict=True):
        samples = recording(source)[first:last]
        if length != len(samples):
            samples = np.interp(np.arange(length) * (len(samples) / length), np.arange(len(samples)), samples)
        parts.append(samples)
    output = np.concatenate(parts).astype(np.float32)
    edges = np.r_[0, np.cumsum(lengths, dtype=np.int64)]
    joined = np.zeros(len(units) - 1, dtype=bool)
    reconstructed = 0
    for first, last in spans:
        start, stop = edges[first], edges[last]
        grid = edges[first:last + 1] - start
        envelope = synthesize_voiced_span(output[start:stop], units[first:last], epochs[first:last],
                                          grid, targets[first:last], levels[first:last],
                                          timbre[first:last - 1], recording)
        reconstructed += int(np.count_nonzero(envelope > 0.5))
        joined[first:last - 1] = (envelope[grid[1:-1] - 1] > 0.95) & (envelope[grid[1:-1]] > 0.95)
    return output, lengths, joined, {"pitch_synchronous_samples": reconstructed,
                                      "retimed_units": int(np.count_nonzero(lengths != recorded_lengths))}
