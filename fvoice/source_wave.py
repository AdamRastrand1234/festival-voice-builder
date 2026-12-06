"""Place intact recording windows on a learned speech timeline."""

import numpy as np
from scipy.signal import correlate

from .vocoder import OUTPUT_RATE


HOP = round(OUTPUT_RATE * .008)
RADIUS = round(OUTPUT_RATE * .016)
JOIN_CONTEXT = round(OUTPUT_RATE * .010)


def aligned_position(pcm, expected, before, recording_offset, search):
    """Find a nearby position whose waveform agrees with the ongoing overlap."""
    offset = np.arange(-search, search + 1)
    start = expected + recording_offset
    available = pcm[start - search:start + search + len(before)]
    if len(available) != len(before) + 2 * search:
        return expected
    centered = before - before.mean()
    energy = float(centered @ centered)
    if energy < .001:
        return expected
    sums = np.r_[0., np.cumsum(available, dtype=np.float64)]
    squares = np.r_[0., np.cumsum(available**2, dtype=np.float64)]
    totals = sums[len(before):] - sums[:-len(before)]
    powers = squares[len(before):] - squares[:-len(before)] - totals**2 / len(before)
    corr = correlate(available, centered, mode="valid", method="direct") / np.sqrt(np.maximum(powers * energy, 1e-8))
    cost = corr - .16 * (offset / search)**2
    best = int(np.argmax(cost))
    return expected + int(offset[best]) if corr[best] >= .39 else expected


def guide_waveform(pcm, spans, units, durations):
    """Time-align overlapping windows from the exact selected recordings."""
    signal = pcm.astype(np.float32) / 32768
    samples = int(np.sum(durations))
    if len(spans) == 1 and np.array_equal(units[:, 0], durations):
        start = spans[0, 0]
        return signal[start:start + samples]

    original = np.r_[0, np.cumsum(units[:, 0])]
    planned = np.r_[0, np.cumsum(durations)]
    source_edges = np.r_[0, np.cumsum(spans[:, 1])]
    boundaries = np.rint(np.interp(source_edges, original, planned)).astype(np.intp)
    points = np.arange(HOP // 2, samples, HOP)
    missing = (np.searchsorted(points, boundaries[:-1]) == np.searchsorted(points, boundaries[1:]))
    points = np.unique(np.r_[points, ((boundaries[:-1] + boundaries[1:]) // 2)[missing]])
    owners = np.searchsorted(boundaries[1:], points, side="right").clip(0, len(spans) - 1)
    source_points = np.interp(points, planned, original)
    expected = np.rint(spans[owners, 0] + source_points - source_edges[owners]).astype(np.intp)
    periods = units[np.searchsorted(planned[1:], points, side="right").clip(0, len(units) - 1), 7]

    output = np.zeros(samples, dtype=np.float32)
    weights = np.zeros_like(output)
    last_center = last_source = -1
    for point, owner, location, period in zip(points, owners, expected, periods, strict=True):
        left, right = boundaries[owner:owner + 2]
        radius = min(RADIUS, max(HOP, (int(right - left) + JOIN_CONTEXT) // 2))
        low, high = max(0, point - radius), min(samples, point + radius + 1)
        region = slice(low, high)
        center = int(location)
        # Use the old clock directly when the same recording is already aligned.
        continuous = last_source >= 0 and center - last_source == point - last_center
        compare = slice(max(low, point - HOP), min(point + HOP // 2, high))
        covered = weights[compare] > .25
        if not continuous and covered.sum() >= 96:
            extent = np.flatnonzero(covered)
            begin, end = int(compare.start + extent[0]), int(compare.start + extent[-1] + 1)
            previous = output[begin:end] / np.maximum(weights[begin:end], 1e-4)
            search = min(158, max(54, int(period) // 2)) if period else 55
            center = aligned_position(signal, center, previous, begin - point, search)

        offsets = np.arange(low, high) - point
        weight = (.5 + .5 * np.cos(np.pi * offsets / radius)).astype(np.float32)
        edge = np.maximum(left - point - offsets, point + offsets - right + 1)
        reach = JOIN_CONTEXT if spans[owner, 2] or (owner + 1 < len(spans) and spans[owner + 1, 2]) else 112
        weight *= (.5 + .5 * np.cos(np.pi * (edge / reach).clip(0, 1))).astype(np.float32)
        grain = signal[(center + offsets).clip(0, len(signal) - 1)]
        output[region] += grain * weight
        weights[region] += weight
        last_center, last_source = point, center

    # A very short closure can fall between two window edges. Use its actual recorded samples.
    missing = np.flatnonzero(weights <= 1e-5)
    if len(missing):
        positions = np.minimum(np.interp(missing, planned, original), original[-1] - .001)
        owners = np.searchsorted(source_edges[1:], positions, side="right")
        indexes = (spans[owners, 0] + positions - source_edges[owners]).astype(np.intp)
        output[missing] = signal[indexes]
        weights[missing] = 1
    return output / weights
