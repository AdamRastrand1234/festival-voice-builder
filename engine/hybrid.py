"""Acoustic-model-guided half-phone selection with pitch-synchronous spectral joins."""

from contextlib import nullcontext
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import time
import wave

import numpy as np

from linguistics import CATEGORIES, VOICELESS, Pronouncer, base_sound, encode, is_vowel, scheme_string
from multisyn import load_track

RATE = 22050
FFT = 512
BANDS = 22
PROFILES = {"basic": (48, 12, 12, 3), "standard": (80, 20, 22, 3),
            "high": (128, 28, 40, 5), "maximum": (192, 36, 64, 7)}


def filter_bank():
    log_frequency = np.linspace(np.log(70), np.log(8000), BANDS + 2)
    bins = np.fft.rfftfreq(FFT, 1 / RATE)
    bands = []
    for left, center, right in zip(*[np.exp(log_frequency[index:index + BANDS]) for index in range(3)]):
        weight = np.maximum(0, np.minimum((bins - left) / (center - left), (right - bins) / (right - center)))
        bands.append(weight / weight.sum())
    return np.asarray(bands)


FREQUENCIES = filter_bank()


def frame(signal, position, size):
    center = int(position)
    start = center - size // 2
    stop = start + size
    values = np.zeros(size, dtype=np.float32)
    first, last = max(0, start), min(len(signal), stop)
    if first < last:
        values[first - start:last - start] = signal[first:last]
    return values


def spectrum(signal, position):
    window = frame(signal, position, 440)
    fft = np.fft.rfft(window * np.hanning(440), n=FFT)
    return np.log(np.maximum(1e-8, FREQUENCIES @ (fft.real**2 + fft.imag**2)))


def read_pcm(path):
    with wave.open(str(path), "rb") as file:
        if (file.getframerate(), file.getnchannels(), file.getsampwidth()) != (RATE, 1, 2):
            raise ValueError(f"Hybrid selection needs a PCM16 mono training WAV at {RATE} Hz.")
        return np.frombuffer(file.readframes(file.getnframes()), dtype="<i2").astype(np.float32) / 32768


def scheme_dump():
    return '''
(define (fvb-dump-phones utt path)
  (let ((out (fopen path "w")) (last 0.0))
    (mapcar
      (lambda (item)
        (format out "%s\\t%.8f\\t%.8f\\t%s\\t%s\\t%s\\n"
          (item.name item) last (item.feat item "end")
          (item.feat item "R:SylStructure.parent.stress")
          (item.feat item "R:SylStructure.p.name")
          (item.feat item "R:SylStructure.n.name"))
        (set! last (item.feat item "end")))
      (utt.relation.items utt 'Segment))
    (fclose out)))
'''


def phones_from_file(path):
    phones = []
    for line in path.read_text(encoding="ascii").splitlines():
        label, start, end, stress, previous, following = line.split("\t")
        phones.append((label, float(start), float(end), int(stress in {"1", "2"}),
                       int(previous == "0"), int(following == "0")))
    return phones


def contextual_phones(phones, inventory):
    boundary = inventory["pau"]
    labels = [boundary, boundary, *[inventory[phone[0]] for phone in phones], boundary, boundary]
    for index, (_, first, last, stress, begins, ends) in enumerate(phones):
        yield first, last, labels[index:index + 5], stress, begins, ends


def closest_pitch_mark(marks, sample, first, last):
    position = int(np.searchsorted(marks, sample))
    near = [int(marks[i]) for i in [position - 1, position] if 0 <= i < len(marks)
            and first + 18 < marks[i] < last - 18]
    return min(near, key=lambda mark: abs(mark - sample)) if near else sample


def measure_period(pitch_range, center):
    nearest = np.argmin(np.abs(pitch_range[:, 0] - center)) if len(pitch_range) else None
    if nearest is None:
        return 0
    instant, valid, frequency = pitch_range[nearest][:3]
    if valid and abs(instant - center) < 0.025 and 45 <= frequency <= 500:
        return RATE / frequency
    return 0


def encode_predictors(context, flags, count):
    slots = context.shape[1]
    result = np.zeros((len(context), slots * count + flags.shape[1]), dtype=np.float32)
    rows = np.arange(len(context))[:, None]
    result[rows, np.arange(slots) * count + context] = 1.0
    result[:, slots * count:] = flags
    return result


def validation_mask(clips):
    groups = np.unique(clips)
    return np.isin(clips, groups[::10]) if len(groups) > 1 else np.arange(len(clips)) % 10 == 0


def fit(features, flags, targets, clips, phone_count, hidden, epochs,
        stage="Training the hybrid acoustic and duration network"):
    rng = np.random.default_rng(907)
    if len(clips) < 2:
        raise ValueError("The recording yielded too few acoustic examples for training.")
    validation = validation_mask(clips)
    train = np.flatnonzero(~validation)
    test = np.flatnonzero(validation)
    mean = np.mean(targets[train], axis=0)
    scale = np.maximum(np.std(targets[train], axis=0), 0.12)
    target = (targets - mean) / scale
    sizes = [features.shape[1] * phone_count + flags.shape[1], hidden, hidden, target.shape[1]]
    weights = [rng.normal(0, np.sqrt(2 / size), (size, width)).astype(np.float32)
               for size, width in zip(sizes, sizes[1:])]
    biases = [np.zeros(size, dtype=np.float32) for size in sizes[1:]]
    parameters = [*weights, *biases]
    first = [np.zeros_like(value) for value in parameters]
    second = [np.zeros_like(value) for value in parameters]
    iteration = 0
    for epoch in range(epochs):
        rng.shuffle(train)
        learning_rate = 0.0025 * (1 - 0.65 * epoch / epochs)
        for start in range(0, len(train), 256):
            indexes = train[start:start + 256]
            matrix = encode_predictors(features[indexes], flags[indexes], phone_count)
            activation = np.maximum(0, matrix @ weights[0] + biases[0])
            inner = np.maximum(0, activation @ weights[1] + biases[1])
            output = inner @ weights[2] + biases[2]
            delta3 = np.clip(output - target[indexes], -3, 3) / len(indexes)
            delta2 = (delta3 @ weights[2].T) * (inner > 0)
            delta1 = (delta2 @ weights[1].T) * (activation > 0)
            gradients = [matrix.T @ delta1, activation.T @ delta2, inner.T @ delta3,
                         delta1.sum(axis=0), delta2.sum(axis=0), delta3.sum(axis=0)]
            iteration += 1
            for value, gradient, m1, m2 in zip(parameters, gradients, first, second):
                m1 *= 0.9
                m1 += 0.1 * gradient
                m2 *= 0.999
                m2 += 0.001 * gradient**2
                value -= learning_rate * (m1 / (1 - 0.9**iteration)) / (np.sqrt(m2 / (1 - 0.999**iteration)) + 1e-7)
        if epoch == 0 or (epoch + 1) % 4 == 0 or epoch == epochs - 1:
            from voice import emit
            emit(stage, done=epoch + 1, total=epochs)
    validation = encode_predictors(features[test], flags[test], phone_count)
    expected = target[test]
    predicted = predict(validation, weights, biases)
    rmse = float(np.sqrt(np.mean((predicted - expected)**2)))
    return weights, biases, mean, scale, rmse


def predict(matrix, weights, biases):
    a = np.maximum(0, matrix @ weights[0] + biases[0])
    b = np.maximum(0, a @ weights[1] + biases[1])
    return b @ weights[2] + biases[2]


def build_hybrid(work, aligned, profile):
    from voice import checkpoint, emit, link, load_json, make_model_tree, record_json, tool, unit_features

    unit_features(aligned)
    data = load_json(aligned / "source.json")
    files = data["files"]
    symbols = ["pau", *sorted(data["inventory"].values())]
    inventory = {phone: index for index, phone in enumerate(symbols)}
    hidden, epochs, _, _ = PROFILES[profile]

    def acoustic_database():
        if not (aligned / "f0" / (files[-1] + ".f0")).is_file():
            tool(aligned, "hybrid-F0", "sh", "bin/do_clustergen", "parallel", "f0")
        make_model_tree(work, aligned, "clunits")
        prompts = work / "hybrid-phones"
        prompts.mkdir(exist_ok=True)
        script = work / "training-phones.scm"
        scheme = [scheme_dump()]
        for identifier in files:
            scheme.append(f'(fvb-dump-phones (utt.load nil "festival/utts/{identifier}.utt") '
                          f'"hybrid-phones/{identifier}.tsv")')
        script.write_text("\n".join(scheme), encoding="ascii")
        tool(work, "label-half-phone-contexts", "festival", "--heap", "10000000", "-b", script)
        contexts = []
        flags = []
        ranges = []
        features = []
        joins = []
        for index, identifier in enumerate(files):
            signal = read_pcm(aligned / "wav" / f"{identifier}.wav")
            marks = np.asarray([frame[0] for frame in load_track(aligned / "pm" / f"{identifier}.pm")]) * RATE
            pitch = np.asarray(load_track(aligned / "f0" / f"{identifier}.f0"))
            segments = phones_from_file(prompts / f"{identifier}.tsv")
            for onset, end, context, stress, begins, ends in contextual_phones(segments, inventory):
                first = min(len(signal) - 2, max(0, round(onset * RATE)))
                last = min(len(signal), max(first + 2, round(end * RATE)))
                midpoint = closest_pitch_mark(marks, (first + last) // 2, first, last)
                for half, (start, stop) in enumerate(((first, midpoint), (midpoint, last))):
                    middle = (start + stop) // 2
                    period = measure_period(pitch, middle / RATE)
                    acoustic = spectrum(signal, middle)
                    rms = np.sqrt(np.mean(np.square(signal[start:stop])))
                    left, right = spectrum(signal, start), spectrum(signal, stop)
                    features.append([np.log((stop - start) / RATE), np.log(max(1, period)), np.log(max(rms, 1e-5)), *acoustic])
                    joins.append([left, right])
                    contexts.append(context)
                    flags.append([half, stress, begins, ends])
                    ranges.append([index, start, stop, round(period)])
            if (index + 1) % 25 == 0 or index + 1 == len(files):
                emit("Analyzing recorded half-phones", done=index + 1, total=len(files))
        np.savez(work / "recorded-units.part.npz", contexts=np.asarray(contexts, np.int32),
                 flags=np.asarray(flags, np.int8), ranges=np.asarray(ranges, np.int32),
                 features=np.asarray(features, np.float32), joins=np.asarray(joins, np.float32))
        (work / "recorded-units.part.npz").replace(work / "recorded-units.npz")
        record_json(work / "hybrid.json", {"files": files, "symbols": symbols, "method": "acoustic-guided half-phone selection"})

    def fit_network():
        with np.load(work / "recorded-units.npz") as audio:
            w, b, mean, scale, rmse = fit(audio["contexts"], audio["flags"], audio["features"],
                                           audio["ranges"][:, 0], len(symbols), hidden, epochs)
        np.savez(work / "network.part.npz", w0=w[0], w1=w[1], w2=w[2], b0=b[0], b1=b[1], b2=b[2],
                 mean=mean, scale=scale, validation_rmse=rmse)
        (work / "network.part.npz").replace(work / "network.npz")
        emit("Hybrid acoustic model saved", normalized_held_out_rmse=round(rmse, 4), layers=[hidden, hidden])

    checkpoint(work, "Indexing recorded half-phones and their acoustic features", acoustic_database)
    checkpoint(work, "Fitting the hybrid acoustic network", fit_network)


def build_neural_bank(work, aligned, profile, generation=None):
    from voice import checkpoint, make_model_tree, variant_address

    hybrid = variant_address(aligned.parent, "hybrid", profile, generation)
    files = ("hybrid.json", "recorded-units.npz", "network.npz")
    if not (hybrid / "model.json").is_file() or not all((hybrid / name).is_file() for name in files):
        build_hybrid(work, aligned, profile)
        return

    def copy_bank():
        make_model_tree(work, aligned, "clunits")
        for name in files:
            shutil.copyfile(hybrid / name, work / name)

    checkpoint(work, "Reusing the trained Hybrid unit bank", copy_bank)


def difficult_joins(database, context, sequence):
    indices = np.asarray(sequence)
    units = database["ranges"][indices]
    same_clip = units[:-1, 0] == units[1:, 0]
    continuous = same_clip & (np.abs(units[:-1, 2] - units[1:, 1]) <= 2)
    voiced = (units[:-1, 3] > 0) & (units[1:, 3] > 0)
    pitch = np.abs(np.log(np.maximum(1, units[:-1, 3]) / np.maximum(1, units[1:, 3])))
    spectra = database["join"][indices]
    timbre = np.mean((spectra[:-1, 1] - spectra[1:, 0])**2, axis=1)
    same_phone = context[:-1, 2] == context[1:, 2]
    joins = ~continuous & voiced & ((pitch > .17) | (same_phone & (timbre > 1.15)))
    replace = np.r_[False, joins] | np.r_[joins, False]
    edges = np.r_[0, np.flatnonzero(~continuous) + 1, len(units)]
    for first, last in zip(edges[:-1], edges[1:]):
        if last - first <= 4 and np.any(replace[first:last]):
            replace[first:last] = True
    return replace, continuous


def select_units(database, context, flags, predicted, limit, keep_source_runs=False):
    reference = select_units(database, context, flags, predicted, limit) if keep_source_runs else None
    changeable, locked_joins = difficult_joins(database, context, reference) if keep_source_runs else (None, None)
    choices = []
    losses = []
    history = []
    for position, (target, settings, forecast) in enumerate(zip(context, flags, predicted)):
        candidates = database["by_phone"][(int(target[2]), int(settings[0]))]
        if keep_source_runs and not changeable[position]:
            candidates = np.asarray([reference[position]], dtype=candidates.dtype)
        actuals = database["features"][candidates]
        residual = actuals - forecast
        acoustic = 0.70 * np.mean(residual[:, 3:] ** 2, axis=1) + 0.12 * np.sum(residual[:, :3] ** 2, axis=1)
        context_cost = (database["contexts"][candidates] != target) @ np.asarray([0.11, 0.28, 0, 0.29, 0.12])
        target_cost = acoustic + context_cost + 0.09 * np.sum(database["flags"][candidates] != settings, axis=1)
        best = np.argpartition(target_cost, min(len(candidates) - 1, limit - 1))[:limit]
        if keep_source_runs and changeable[position]:
            original = np.searchsorted(candidates, reference[position])
            recordings = database["ranges"][candidates]
            lengths = recordings[:, 2] - recordings[:, 1]
            context_errors = (database["contexts"][candidates, 1:4:2] != target[1:4:2]).sum(axis=1)
            compatible = ((np.abs(np.log(lengths / lengths[original])) <= .45) &
                          (context_errors <= context_errors[original]) &
                          (target_cost <= target_cost[original] + 1.05))
            best = np.union1d(best[compatible[best]], [original])
            target_cost = target_cost + .32 * (candidates != reference[position])
        current = candidates[best]
        current_cost = target_cost[best]
        if position:
            previous = choices[-1]
            left = database["join"][previous, 1]
            right = database["join"][current, 0]
            join = np.mean((left[:, None, :] - right[None, :, :]) ** 2, axis=2)
            previous_ranges, current_ranges = database["ranges"][previous], database["ranges"][current]
            same_clip = previous_ranges[:, 0, None] == current_ranges[None, :, 0]
            same_time = abs(previous_ranges[:, 2, None] - current_ranges[None, :, 1]) <= 2
            continuous = same_clip & same_time
            if keep_source_runs:
                before, after = previous_ranges[:, 3, None], current_ranges[None, :, 3]
                mismatch = np.abs(np.log(np.maximum(1, before) / np.maximum(1, after)))
                pitch_cost = np.where((before > 0) & (after > 0), .86 * (mismatch / .18).clip(0, 3)**2, 0)
                weights = losses[-1][:, None] + np.where(continuous, -1.32, .62 + .53 * join + pitch_cost)
                if locked_joins[position - 1]:
                    weights = np.where(continuous, weights, np.inf)
            else:
                weights = losses[-1][:, None] + np.where(continuous, -0.5, 0.33 + 0.40 * join)
            source = np.argmin(weights, axis=0)
            current_cost += weights[source, np.arange(len(current))]
            history.append(source)
        choices.append(current)
        losses.append(current_cost)
    selected = []
    best = int(np.argmin(losses[-1]))
    for step in range(len(choices) - 1, -1, -1):
        selected.append(int(choices[step][best]))
        if step:
            best = int(history[step - 1][best])
    return list(reversed(selected))


def spectral_join(left, left_edge, right, right_edge, spacing, periods):
    half = periods // 2
    size = 2 * spacing
    extent = (half + 1) * spacing
    buffer = np.zeros(2 * extent, dtype=np.float32)
    weights = np.zeros_like(buffer)
    window = np.hanning(size).astype(np.float32)
    for step in range(-half, half + 1):
        offset = step * spacing
        mix = (step + half) / (2 * half)
        a = np.fft.rfft(frame(left, left_edge + offset, size) * window)
        b = np.fft.rfft(frame(right, right_edge + offset, size) * window)
        joined = np.fft.irfft((1 - mix) * a + mix * b, n=size)
        start = extent + offset - spacing
        buffer[start:start + size] += joined * window
        weights[start:start + size] += window**2
    return buffer / np.maximum(weights, 0.0001), extent


def render_selection(work, database, sequence, files, periods):
    @lru_cache(maxsize=24)
    def recording(index):
        return read_pcm(work / "wav" / (files[index] + ".wav"))

    units = database["ranges"][sequence]
    clips = [recording(index)[first:last] for index, first, last, _ in units]
    output = np.concatenate(clips)
    cursor = 0
    for i, (left, right) in enumerate(zip(units, units[1:])):
        cursor += len(clips[i])
        if left[0] == right[0] and abs(left[2] - right[1]) <= 2:
            continue
        candidates = [period for period in (left[3], right[3]) if period]
        period = round(sum(candidates) / len(candidates)) if candidates else 110
        width = min(len(clips[i]) // 2, len(clips[i + 1]) // 2)
        if width < 10:
            continue
        blend, reach = spectral_join(recording(left[0]), left[2], recording(right[0]), right[1],
                                     max(35, min(period, 300)), periods)
        width = min(width, reach)
        patch = blend[reach - width:reach + width]
        ramp = np.minimum(1, np.hanning(2 * width) * 2.4)
        output[cursor - width:cursor + width] = output[cursor - width:cursor + width] * (1 - ramp) + patch * ramp
    return (np.clip(output, -1, 32767 / 32768) * 32768).astype("<i2")


def hybrid_frontend():
    from voice import PREFIX

    return [scheme_dump(), f'(load "festvox/{PREFIX}_clunits.scm")',
            f"(set! {PREFIX}::clunits_prompting_stage t)", f"(voice_{PREFIX}_clunits)",
            "(Parameter.set 'Synth_Method 'None)"]


def load_hybrid_voice(work):
    from voice import load_json

    model_info = load_json(work / "hybrid.json")
    if (work / "model.json").is_file():
        model_info["keep_source_runs"] = bool(load_json(work / "model.json").get("keep_source_runs"))
    index = {symbol: position for position, symbol in enumerate(model_info["symbols"])}
    with np.load(work / "recorded-units.npz") as archive:
        database = dict(archive)
    with np.load(work / "network.npz") as network:
        weights = [network[f"w{i}"] for i in range(3)]
        biases = [network[f"b{i}"] for i in range(3)]
        database["acoustic_mean"] = network["mean"]
        database["acoustic_scale"] = network["scale"]
        database["features"] = (database["features"] - database["acoustic_mean"]) / database["acoustic_scale"]
    deviations = np.maximum(np.std(database["joins"], axis=(0, 1)), 0.1)
    database["join"] = database["joins"] / deviations
    database["by_phone"] = {(phone, half): np.flatnonzero((database["contexts"][:, 2] == phone) &
                               (database["flags"][:, 0] == half)) for phone in index.values() for half in [0, 1]}
    return model_info, index, database, weights, biases


def speak_hybrid(work, profile, text, destination, language, phone_inventory, *, loaded=None, frontend=None,
                 lookup=None, conditioning=False, keep_source_runs=None):
    from voice import check_wave, chunks, tool

    start = time.monotonic()
    model_info, index, database, weights, biases = loaded or load_hybrid_voice(work)
    if keep_source_runs is None:
        keep_source_runs = model_info.get("keep_source_runs", False)
    _, _, limit, periods = PROFILES[profile]
    lookup = lookup or Pronouncer(language)
    if conditioning:
        from conditioning import Conditioning

        acoustic = Conditioning(work, database, model_info["files"])
        sonorants = CATEGORIES["n"] + CATEGORIES["l"] + CATEGORIES["r"]
        voiced_phones = [index[symbol] for phone, symbol in phone_inventory.items() if symbol in index and
                         (is_vowel(phone) or (base_sound(phone) in sonorants and base_sound(phone) not in VOICELESS))]
    destination.parent.mkdir(exist_ok=True, parents=True)
    staged = destination.with_suffix(".part")
    selection = hashlib.sha256()
    with tempfile.TemporaryDirectory(prefix="hybrid-", dir=work) as temporary:
        directory = Path(temporary)
        script = [] if frontend else hybrid_frontend()
        paths = []
        for phrase in chunks(text):
            written, entries, _ = encode(phrase, lookup, phone_inventory)
            if not entries:
                continue
            path = directory / f"{len(paths):05d}.tsv"
            paths.append(path)
            script.extend(entries.values())
            script.append(f'(fvb-dump-phones (utt.synth (Utterance Text {scheme_string(written)})) "{path}")')
        if not paths:
            raise ValueError("Enter text with at least one pronounceable word.")
        if frontend:
            frontend(script, timeout=9)
        else:
            file = directory / "frontend.scm"
            file.write_text("\n".join(script), encoding="ascii")
            tool(work, f"predict-{directory.name}", "festival", "--heap", "8000000", "-b", file)
        with (nullcontext() if conditioning else wave.open(str(staged), "wb")) as writer:
            if writer:
                writer.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
            for number, path in enumerate(paths):
                phonetics = list(contextual_phones(phones_from_file(path), index))
                if not phonetics:
                    continue
                context = np.asarray([row[2] for row in phonetics for _ in range(2)], dtype=np.int32)
                flags = np.asarray([(half, *row[3:]) for row in phonetics for half in range(2)], dtype=np.int8)
                predicted = predict(encode_predictors(context, flags, len(index)), weights, biases)
                sequence = select_units(database, context, flags, predicted, limit, keep_source_runs)
                selection.update(np.asarray(sequence, dtype="<i4").tobytes())
                if conditioning:
                    voiced = np.isin(context[:, 2], voiced_phones)
                    acoustic.add_selection(sequence, voiced, flags)
                    if number + 1 < len(paths):
                        acoustic.add_pause()
                else:
                    pcm = render_selection(work, database, sequence, model_info["files"], periods)
                    writer.writeframes(pcm.tobytes())
                    if number + 1 < len(paths):
                        writer.writeframes(b"\0" * (RATE // 12 * 2))
    if conditioning:
        metrics = acoustic.save(destination)
    else:
        metrics = check_wave(staged, minimum_frames=RATE // (100 if frontend else 4))
        staged.replace(destination)
    return {**metrics, "selection_sha256": selection.hexdigest(),
            "elapsed": round(time.monotonic() - start, 3), "sentences": len(paths)}


def export_candidates(work, translations):
    model = json.loads((work / "hybrid.json").read_text(encoding="utf-8"))
    with np.load(work / "recorded-units.npz") as archive:
        phonetics, flags, bounds = [archive[name] for name in ("contexts", "flags", "ranges")]
    for context, feature, (clip, first, last, _) in zip(phonetics, flags, bounds):
        symbol = model["symbols"][context[2]]
        yield {"id": symbol + ("-right" if feature[0] else "-left"), "clip": model["files"][clip],
               "label": translations.get(symbol, symbol), "context": [translations.get(model["symbols"][code], model["symbols"][code])
                                                                     for code in context],
               "first": first / RATE, "last": last / RATE}
