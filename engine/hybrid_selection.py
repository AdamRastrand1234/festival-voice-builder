"""Exact Viterbi transitions for recorded units, plus Hybrid half-phone search and joins."""

import numpy as np

from linguistics import phonetic_features

RATE = 22050
# The left half sees more of the preceding phone. The right half sees more
# of the following one. The center phone and half must always match exactly.
CONTEXT_WEIGHTS = np.array([[0.14, 0.50, 0., 0.34, 0.10], [0.10, 0.34, 0., 0.50, 0.14]])


def phone_distances(phones):
    """Prefer a similar neighbor when no recording has the exact context."""
    features = [phonetic_features(phone).split() for phone in phones]
    distance = np.ones((len(phones), len(phones)))
    np.fill_diagonal(distance, 0)
    for i, a in enumerate(features[1:], 1):
        for j, b in enumerate(features[1:i], 1):
            # Silence and vowel/consonant substitutions pay the full cost.
            if a[1] == b[1]:
                differences = sum(x != y for x, y in zip(a, b, strict=True))
                distance[i, j] = distance[j, i] = min(1., 0.55 + differences / 6)
    return distance


def word_positions(words, clips=None):
    """Mark the first and last phone of each word on both of its halves."""
    boundary = words[1:] != words[:-1]
    if clips is not None:
        boundary |= clips[1:] != clips[:-1]
    return np.repeat(np.column_stack((np.r_[True, boundary], np.r_[boundary, True])), 2, axis=0)


def prepare_selection(database, phone_count):
    """Build the reusable search index in clip order, including rare phones."""
    center = database["contexts"][:, 2]
    half = database["flags"][:, 0]
    bounds = database["ranges"]
    database["by_phone"] = {(phone, side): np.flatnonzero((center == phone) & (half == side))
                            for phone in range(phone_count) for side in (0, 1)}
    database["join"] = join_vectors(database.pop("joins"), bounds[:, 3], database.pop("edges", None))
    # A phone can be reduced or almost missing in fast natural speech. Compare
    # the whole phone to this speaker's typical duration, never to a fixed speed.
    duration = np.log((bounds[1::2, 2] - bounds[::2, 1]) / RATE)
    typical = np.zeros(phone_count)
    for phone in range(1, phone_count):
        indices = database["by_phone"][phone, 0]
        if len(indices):
            typical[phone] = np.median(duration[indices // 2])
    short = np.maximum(0, typical[center[::2]] - duration - 0.35)
    database["duration_cost"] = np.repeat(0.5 * short**2, 2)
    if "words" in database:
        words = database["words"]
        database["word_positions"] = word_positions(words[::2], bounds[::2, 0])
        # Frequent function words are often reduced in connected speech.
        # Prefer reusing those sounds for the same word.
        database["word_cost"] = 0.2 + np.log1p(np.bincount(words)) / 35


def join_vectors(spectra, periods, edges=None, *, pitch_weight=6.0):
    """Put timbre, level and pitch differences in the same distance metric."""
    # Centering reduces cancellation in squared distances. Keep the spectral
    # contribution independent of the number of frequency bands.
    spectra = spectra - np.mean(spectra, axis=(0, 1))
    scale = np.maximum(np.std(spectra, axis=(0, 1)), 0.1)
    level = np.mean(spectra, axis=2, keepdims=True) * 0.17
    spectra *= np.sqrt(1.728 / spectra.shape[2]) / scale
    if edges is not None:
        pitch, voicing, rms_db = edges.transpose(2, 0, 1)
        relative = np.log(np.clip(pitch / np.median(pitch), 0.55, 1.82))
        prosody = np.stack((pitch_weight * relative * voicing, 0.9 * voicing, 0.056 * (rms_db + 22)), axis=2)
        return np.concatenate((spectra, level, prosody), axis=2)
    # Older databases have only the period of the half-phone's center.
    voiced = periods > 0
    prosody = np.zeros((len(periods), 2, 2), dtype=np.float32)
    if voiced.any():
        relative = np.log(periods[voiced] / np.median(periods[voiced]))
        prosody[voiced, :, 0] = pitch_weight * np.clip(relative, -0.6, 0.6)[:, None]
        prosody[voiced, :, 1] = 0.12
    return np.concatenate((spectra, level, prosody), axis=2)


def transitions(database, previous, current, costs, penalty):
    """Best predecessor of every current candidate, including natural continuations."""
    ranges = database["ranges"]
    vectors = database["join"]
    order = np.argsort(costs, kind="stable")
    first = order[0]
    source = np.full(len(current), first, dtype=np.int32)
    right = vectors[current, 0].astype(np.float64, copy=False)
    delta = right - vectors[previous[first], 1]
    best = costs[first] + penalty + np.einsum("ij,ij->i", delta, delta)

    # Rows are ordered by clip and time. Only the immediately preceding unit
    # can continue the recording without a splice. Check it before bounding.
    before = np.searchsorted(previous, current) - 1
    prior = previous[before]
    keep = ((prior + 1 == current) & (before >= 0)
            & (ranges[prior, 0] == ranges[current, 0])
            & (ranges[prior, 2] == ranges[current, 1]) & (costs[before] <= best))
    source[keep] = before[keep]
    best[keep] = costs[before[keep]]

    # Every remaining edge costs at least its path cost plus the splice
    # penalty. Skip only provably dominated edges, never a fixed top-k.
    # Block both axes to avoid a previous x current x bands tensor.
    right_norm = np.einsum("ij,ij->i", right, right)
    active = np.arange(len(current))
    start = 1
    while start < len(order):
        active = active[best[active] > costs[order[start]] + penalty]
        if not len(active):
            break
        rows = order[start:start + min(128, 8 * start)]
        left = vectors[previous[rows], 1].astype(np.float64, copy=False)
        base = costs[rows] + penalty + np.einsum("ij,ij->i", left, left)
        for offset in range(0, len(active), 1024):
            columns = active[offset:offset + 1024]
            scores = right[columns] @ left.T
            scores *= -2
            scores += base
            scores += right_norm[columns, None]
            winner = scores.argmin(axis=1)
            values = scores[np.arange(len(columns)), winner]
            better = values < best[columns]
            source[columns[better]] = rows[winner[better]]
            best[columns[better]] = values[better]
        start += len(rows)
    return best, source


def select_units(database, context, flags, predicted, words=None, positions=None):
    choices = []
    history = []
    distances = database.get("phone_distances")
    for i, (target, settings, forecast) in enumerate(zip(context, flags, predicted, strict=True)):
        current = database["by_phone"][(int(target[2]), int(settings[0]))]
        if not len(current):
            raise ValueError("No matching recorded half-phone. Rebuild the voice with aligned speech.")
        residual = database["features"][current] - forecast
        acoustic = 0.70 * np.mean(residual[:, 3:] ** 2, axis=1) + 0.12 * np.sum(residual[:, :3] ** 2, axis=1)
        recorded = database["contexts"][current]
        difference = distances[recorded, target] if distances is not None else recorded != target
        context_cost = difference @ CONTEXT_WEIGHTS[settings[0]]
        target_cost = acoustic + context_cost + 0.09 * np.sum(database["flags"][current] != settings, axis=1)
        if target[2] == 0:
            # Do not let a long gap in the recording dominate a short textual pause.
            bounds = database["ranges"][current]
            seconds = (bounds[:, 2] - bounds[:, 1]) / RATE
            target_cost += np.maximum(0, (seconds - 0.13) * 5)**2
        else:
            target_cost += database["duration_cost"][current]
            if words is not None and "words" in database:
                recorded_words = database["words"][current]
                target_cost += (recorded_words != words[i]) * database["word_cost"][recorded_words]
                target_cost += 0.18 * np.sum(database["word_positions"][current] != positions[i], axis=1)
        if choices:
            # A change in the middle of the same sound usually preserves more
            # coarticulation than cutting between two different sounds.
            starts_word = positions[i, 0] if positions is not None else settings[2]
            penalty = 1.45 if settings[0] else (2.3 if starts_word else 3.0)
            best, source = transitions(database, choices[-1], current, costs, penalty)
            target_cost += best
            history.append(source)
        choices.append(current)
        costs = target_cost - target_cost.min()
    if not choices:
        return []
    selected = []
    best = costs.argmin()
    for step in range(len(choices) - 1, -1, -1):
        selected.append(int(choices[step][best]))
        if step:
            best = history[step - 1][best]
    return selected[::-1]


def splice(left, end, right, start, period, room):
    """Align the waves near a cut and crossfade only a few milliseconds of PCM."""
    # Reserve at most half of either unit, so neighboring cuts cannot overlap.
    # The analysis can look just past a boundary, but never outside the recording.
    width = min(room, max(48, min(240, period)))
    if width < 4:
        return end, start, left[:0]
    half = width // 2
    radius = min(room - half, period * 2 // 3)
    step = min(width, room - half) // 2
    best = -np.inf
    for shift in (0, -step, step, -2 * step, 2 * step):
        x = min(max(end - room, end + shift - half), len(left) - width)
        y = max(0, start - room, start + shift - half - radius)
        stop = min(len(right), start + room, start + shift + width - half + radius)
        if stop - y < width:
            continue
        reference = left[x:x + width]
        search = right[y:stop]
        energy = np.r_[0., np.cumsum(search**2, dtype=np.float64)]
        power = energy[width:] - energy[:-width] + reference @ reference
        correlation = 2 * np.correlate(search, reference, mode="valid") / np.maximum(power, 1e-10)
        lags = np.arange(len(correlation)) + y - start - (x - end)
        scores = correlation - (0.10 * np.abs(lags) + 0.05 * abs(shift)) / width
        offset = scores.argmax()
        if scores[offset] > best:
            best = scores[offset]
            a, b = x, y + int(offset)
    # Move the actual cut to a locally compatible part of the aligned period.
    # A short raised cosine avoids phase cancellation over the rest of the phone.
    length = max(4, min(88, round(0.43 * width)))
    delta = left[a:a + width] - right[b:b + width]
    error = np.r_[0., np.cumsum(delta**2, dtype=np.float64)]
    energy = error[length:] - error[:-length]
    center = (width - length) / 2
    shift = np.arange(len(energy)) - center
    offset = int(np.argmin(energy + energy.mean() * (shift / width)**2))
    a += offset
    b += offset
    fade = (0.5 - 0.5 * np.cos(np.linspace(0, np.pi, length))).astype(np.float32)
    mixed = left[a:a + length] * (1 - fade) + right[b:b + length] * fade
    return a, b + length, mixed


def pause_cut(samples, available):
    """Find a quiet sample inside a labeled pause, leaving speech untouched."""
    # An internal pause can start with the tail of the preceding syllable.
    # Avoid a step to/from digital silence without fading the whole sentence.
    limit = min(available, RATE // 16, len(samples) // 4)
    if limit < 2:
        return 0
    width = min(limit, RATE // 250)
    energy = samples[:limit + width].astype(np.float64)**2
    power = np.r_[0., np.cumsum(energy)]
    local = (power[width:width + limit] - power[:limit]) / width
    # Prefer the original boundary if the start is already quiet.
    return int(np.argmin(energy[:limit] + 0.05 * local + np.arange(limit) * (1024 / limit)))


def assemble(units, recording, stats=None):
    """Copy each contiguous stretch unchanged, splicing only at source breaks."""
    parts = []
    start = int(units[0, 1])
    if stats is not None:
        stats["half_phones"] += len(units)
    for left, right in zip(units, units[1:]):
        if left[0] == right[0] and left[2] == right[1]:
            continue
        x, y = recording(left[0]), recording(right[0])
        periods = [int(value) for value in (left[3], right[3]) if value]
        period = round(sum(periods) / len(periods)) if periods else 110
        room = min(left[2] - left[1], right[2] - right[1]) // 2
        end, next_start, blend = splice(x, int(left[2]), y, int(right[1]), period, int(room))
        if stats is not None:
            stats["splices"] += 1
            stats["blended_samples"] += len(blend)
        # A view would retain the entire WAV even after eviction from the cache.
        parts.extend((x[start:end].copy(), blend))
        start = next_start
    parts.append(recording(units[-1, 0])[start:units[-1, 2]])
    return np.rint(np.concatenate(parts) * 32768).clip(-32768, 32767).astype("<i2")
