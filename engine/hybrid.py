"""Acoustic-model-guided selection and joining of recorded half-phones."""

from functools import lru_cache
import hashlib
import json
from pathlib import Path
import tempfile
import time
import wave

import numpy as np
from threadpoolctl import threadpool_limits

from hybrid_selection import (RATE, assemble, pause_cut, prepare_selection,
                              select_units, word_positions)
from linguistics import Pronouncer, encode, scheme_string
from resources import cpu_threads
from unit_analysis import contextual_phones, index_recordings, phones_from_file, read_pcm, scheme_dump

HIDDEN = 192
MAX_EPOCHS = 200
PATIENCE = 20
INPUT_VERSION = 2


def encode_predictors(context, flags, count):
    slots = context.shape[1]
    result = np.zeros((len(context), slots * count + flags.shape[1]), dtype=np.float32)
    rows = np.arange(len(context))[:, None]
    result[rows, np.arange(slots) * count + context] = 1.0
    result[:, slots * count:] = flags
    return result


def phrase_predictors(context, flags, clips=None):
    """Relative position and distance to both ends of a spoken phrase."""
    pause = context[:, 2] == 0
    positions = np.arange(len(context))
    starts = np.where(pause, positions, -1)
    ends = np.where(pause, positions, len(context))
    if clips is not None:
        # A clip without edge silence must not pick up a neighbor's position.
        boundaries = np.flatnonzero(clips[1:] != clips[:-1])
        starts[boundaries + 1] = np.maximum(starts[boundaries + 1], boundaries)
        ends[boundaries] = np.minimum(ends[boundaries], boundaries + 1)
    before = positions - np.maximum.accumulate(starts)
    after = np.minimum.accumulate(ends[::-1])[::-1] - positions
    length = np.maximum(1, before + after)
    return np.column_stack((flags, before / length, np.exp(-before / 10),
                            np.exp(-after / 10), np.log1p(length) / 5)).astype(np.float32)


def network_threads(inputs, hidden):
    # Small minibatches can spend more time waking BLAS threads than doing
    # matrix arithmetic. Measure the same two largest shapes used in an update.
    cores = cpu_threads()
    options = sorted({cores, *(2**i for i in range(cores.bit_length()))})
    matrix = np.ones((256, inputs), dtype=np.float32)
    weights = np.ones((inputs, hidden), dtype=np.float32)
    delta = np.ones((256, hidden), dtype=np.float32)
    times = {}
    for threads in options:
        with threadpool_limits(limits=threads, user_api="blas"):
            matrix @ weights
            start = time.perf_counter()
            for _ in range(12):
                matrix @ weights
                matrix.T @ delta
            times[threads] = time.perf_counter() - start
    return min(times, key=times.get)


def validation_error(features, flags, target, test, phone_count, weights, biases):
    """Keep the one-hot validation matrix bounded even for long recordings."""
    squared = 0.0
    for start in range(0, len(test), 1024):
        indexes = test[start:start + 1024]
        inputs = encode_predictors(features[indexes], flags[indexes], phone_count)
        error = predict(inputs, weights, biases) - target[indexes]
        squared += np.sum(error**2, dtype=np.float64)
    return float(np.sqrt(squared / (len(test) * target.shape[1])))


def fit(features, flags, targets, clips, phone_count, hidden, epochs, *, report=None):
    if epochs < 1:
        raise ValueError("Hybrid training needs at least one epoch.")
    rng = np.random.default_rng(907)
    groups = np.unique(clips)
    if len(groups) < 2:
        raise ValueError("Hybrid training needs at least two clips to validate on separate speech.")
    validation = np.isin(clips, groups[::10])
    train = np.flatnonzero(~validation)
    test = np.flatnonzero(validation)
    # A missing pitch mark is not a one-sample pitch period. Keep unpitched
    # examples neutral so the model learns the variation within pitched speech.
    targets = np.array(targets, dtype=np.float32, copy=True)
    pitched = targets[:, 1] > 0
    if (pitched & ~validation).any():
        targets[~pitched, 1] = targets[pitched & ~validation, 1].mean()
    mean = np.mean(targets[train], axis=0)
    scale = np.maximum(np.std(targets[train], axis=0), 0.12)
    targets -= mean
    targets /= scale
    sizes = [features.shape[1] * phone_count + flags.shape[1], hidden, hidden, targets.shape[1]]
    weights = [rng.normal(0, np.sqrt(2 / size), (size, width)).astype(np.float32)
               for size, width in zip(sizes, sizes[1:])]
    biases = [np.zeros(size, dtype=np.float32) for size in sizes[1:]]
    parameters = [*weights, *biases]
    first = [np.zeros_like(value) for value in parameters]
    second = [np.zeros_like(value) for value in parameters]
    iteration = 0
    best_error = reference = float("inf")
    learning_rate = 0.0025
    stale = 0
    for epoch in range(1, epochs + 1):
        rng.shuffle(train)
        for start in range(0, len(train), 256):
            indexes = train[start:start + 256]
            matrix = encode_predictors(features[indexes], flags[indexes], phone_count)
            activation = np.maximum(0, matrix @ weights[0] + biases[0])
            inner = np.maximum(0, activation @ weights[1] + biases[1])
            output = inner @ weights[2] + biases[2]
            delta3 = np.clip(output - targets[indexes], -3, 3) / len(indexes)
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
        error = validation_error(features, flags, targets, test, phone_count, weights, biases)
        if not np.isfinite(error):
            raise ValueError("The hybrid network produced a non-finite validation error.")
        if error < best_error:
            best_error = error
            best_epoch = epoch
            best_weights = [value.copy() for value in weights]
            best_biases = [value.copy() for value in biases]
        # Always keep the true minimum. Tiny fluctuations should not reset patience.
        if error < reference - 0.0001:
            reference = error
            stale = 0
        else:
            stale += 1
            if stale in (5, 10, 15):
                learning_rate = max(0.0001, learning_rate * 0.5)
        if report:
            report("Training hybrid network", done=epoch, total=epochs, unit="epochs",
                   validation_rmse=round(error, 5), best_epoch=best_epoch, best_rmse=round(best_error, 5))
        if stale >= PATIENCE:
            break
    metrics = {"epochs_trained": epoch, "epoch_limit": epochs, "best_epoch": best_epoch,
               "validation_rmse": best_error, "validation_clips": len(groups[::10])}
    return best_weights, best_biases, mean, scale, metrics


def predict(matrix, weights, biases):
    a = np.maximum(0, matrix @ weights[0] + biases[0])
    b = np.maximum(0, a @ weights[1] + biases[1])
    return b @ weights[2] + biases[2]


def build_hybrid(work, aligned, profile):
    from voice import checkpoint, emit, load_json, make_model_tree, unit_features

    unit_features(aligned)
    data = load_json(aligned / "source.json")
    phone_count = 1 + len(data["inventory"])

    def acoustic_database():
        make_model_tree(work, aligned, "clunits")
        index_recordings(work, aligned, data, "hybrid")

    def fit_network():
        with np.load(work / "recorded-units.npz") as audio:
            contexts, clips = audio["contexts"], audio["ranges"][:, 0]
            flags = phrase_predictors(contexts, audio["flags"], clips)
            threads = network_threads(contexts.shape[1] * phone_count + flags.shape[1], HIDDEN)
            with threadpool_limits(limits=threads, user_api="blas"):
                w, b, mean, scale, metrics = fit(contexts, flags, audio["features"], clips,
                                                 phone_count, HIDDEN, MAX_EPOCHS, report=emit)
        np.savez(work / "network.part.npz", w0=w[0], w1=w[1], w2=w[2], b0=b[0], b1=b[1], b2=b[2],
                 mean=mean, scale=scale, input_version=INPUT_VERSION, **metrics)
        (work / "network.part.npz").replace(work / "network.npz")
        emit("Hybrid acoustic model saved", **metrics, layers=[HIDDEN, HIDDEN])

    checkpoint(work, "Indexing recorded half-phones, words and acoustic boundaries", acoustic_database)
    checkpoint(work, "Fitting the phrase-aware hybrid network with early stopping", fit_network)
    with np.load(work / "network.npz") as network:
        return {key: network[key].item() for key in
                ("epochs_trained", "epoch_limit", "best_epoch", "validation_rmse", "validation_clips")}


def render_selection(work, database, sequence, files, stats=None):
    @lru_cache(maxsize=24)
    def recording(index):
        return read_pcm(work / "wav" / (files[index] + ".wav"))

    units = database["ranges"][sequence]
    samples = assemble(units, recording, stats)
    # Keep the selected pause duration. Only extend digital silence up to
    # a quiet sample if the boundary would step by more than -60 dBFS.
    for i, edge in ((0, samples), (-1, samples[::-1])):
        if database["contexts"][sequence[i], 2] == 0 and abs(int(edge[0])) > 32:
            cut = pause_cut(edge, (units[i, 2] - units[i, 1]) // 2)
            edge[:cut] = 0
    return samples


def hybrid_frontend():
    from voice import PREFIX

    return [scheme_dump(), f'(load "festvox/{PREFIX}_clunits.scm")',
            f"(set! {PREFIX}::clunits_prompting_stage t)", f"(voice_{PREFIX}_clunits)",
            "(Parameter.set 'Synth_Method 'None)"]


def load_hybrid_voice(work):
    from voice import load_json

    model_info = load_json(work / "hybrid.json")
    index = {symbol: position for position, symbol in enumerate(model_info["symbols"])}
    with np.load(work / "recorded-units.npz") as archive:
        database = dict(archive)
    with np.load(work / "network.npz") as network:
        weights = [network[f"w{i}"] for i in range(3)]
        biases = [network[f"b{i}"] for i in range(3)]
        database["input_version"] = int(network.get("input_version", 1))
        features = database["features"]
        if database["input_version"] >= 2:
            features[features[:, 1] == 0, 1] = network["mean"][1]
        features -= network["mean"]
        features /= network["scale"]
    prepare_selection(database, len(index))
    return model_info, index, database, weights, biases


def speak_hybrid(work, profile, text, destination, language, phone_inventory, *, loaded=None, frontend=None, lookup=None):
    from voice import check_wave, chunks, tool

    start = time.monotonic()
    model_info, index, database, weights, biases = loaded or load_hybrid_voice(work)
    vocabulary = model_info.get("vocabulary", {})
    # A rare phone may be present only in clips skipped by the aligner.
    # Let the normal pronunciation fallback find the closest recorded sound.
    phone_inventory = {ipa: symbol for ipa, symbol in phone_inventory.items()
                       if symbol in index and len(database["by_phone"][index[symbol], 0])}
    lookup = lookup or Pronouncer(language)
    destination.parent.mkdir(exist_ok=True, parents=True)
    staged = destination.with_suffix(".part")
    selection = hashlib.sha256()
    stats = {"half_phones": 0, "splices": 0, "blended_samples": 0, "max_candidates": 0}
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
            tool(work, f"predict-{directory.name}", "festival", "--heap", "8000000", "-b", file,
                 log_dir=directory)
        with wave.open(str(staged), "wb") as writer, threadpool_limits(limits=1, user_api="blas"):
            writer.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
            for number, path in enumerate(paths):
                phonetics = list(contextual_phones(phones_from_file(path), index))
                if not len(database["by_phone"][0, 0]):
                    # Tightly trimmed clips may not contain any recorded pauses.
                    phonetics = [row for row in phonetics if row[2][2] != 0]
                if not phonetics:
                    continue
                context = np.asarray([row[2] for row in phonetics for _ in range(2)], dtype=np.int32)
                flags = np.asarray([(half, *row[3:6]) for row in phonetics for half in range(2)], dtype=np.int8)
                labels = [row[6] for row in phonetics]
                words = np.repeat([vocabulary.get(word, -1) for word in labels], 2)
                positions = word_positions(np.asarray(labels))
                inputs = phrase_predictors(context, flags) if database["input_version"] >= 2 else flags
                predicted = predict(encode_predictors(context, inputs, len(index)), weights, biases)
                sequence = select_units(database, context, flags, predicted, words, positions)
                peak = max(len(database["by_phone"][phone, side]) for phone, side in zip(context[:, 2], flags[:, 0]))
                stats["max_candidates"] = max(stats["max_candidates"], peak)
                selection.update(np.asarray(sequence, dtype="<i4").tobytes())
                pcm = render_selection(work, database, sequence, model_info["files"], stats)
                writer.writeframes(pcm.tobytes())
                if number + 1 < len(paths):
                    writer.writeframes(b"\0" * (RATE // 12 * 2))
            stats["crossfade_percent"] = round(100 * stats["blended_samples"] / max(1, writer.getnframes()), 2)
    metrics = check_wave(staged, minimum_frames=RATE // (100 if frontend else 4))
    staged.replace(destination)
    return {**metrics, **stats, "selection_sha256": selection.hexdigest(),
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
