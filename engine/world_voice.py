"""Fit Festival phone-context models to acoustic features resynthesized by WORLD."""

from concurrent.futures import ProcessPoolExecutor
import hashlib
import math
import os
from pathlib import Path
import tempfile
import time
import wave

import joblib
import numpy as np
import pyworld
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor

from hybrid import hybrid_frontend, phones_from_file, read_pcm, scheme_dump
from linguistics import Pronouncer, VOICELESS, base_sound, encode, scheme_string
from voice import RATE, check_wave, checkpoint, chunks, emit, load_json, make_model_tree, tool

FRAME_MS = 5.0
FRAME_SECONDS = FRAME_MS / 1000
SPECTRAL_SIZE = 48
FFT_SIZE = pyworld.get_cheaptrick_fft_size(RATE, 55.0)
MAX_FRAMES_PER_PHONE = 16000
MAX_TRAINING_FRAMES = 400000


def phone_contexts(phones, index):
    silence = index["pau"]
    labels = [silence, *[index[phone[0]] for phone in phones], silence]
    return np.asarray([[labels[i], labels[i + 1], labels[i + 2], *row[3:]]
                       for i, row in enumerate(phones)], dtype=np.int16)


def predictors(contexts, size, position=None):
    rows = len(contexts)
    flags = np.zeros((rows, 2 * size + 3 + (position is not None)), dtype=np.float32)
    indices = np.arange(rows)
    flags[indices, contexts[:, 0]] = 1
    flags[indices, size + contexts[:, 2]] = 1
    flags[:, 2 * size:2 * size + 3] = contexts[:, 3:]
    if position is not None:
        flags[:, -1] = position
    return flags


def extract_clip(args):
    wav, labels, index, stride, offset = args
    phones = phones_from_file(labels)
    signal = np.ascontiguousarray(read_pcm(wav), dtype=np.float64)
    f0, times = pyworld.harvest(signal, RATE, f0_floor=55, f0_ceil=650, frame_period=FRAME_MS)
    spectrum = pyworld.cheaptrick(signal, f0, times, RATE, fft_size=FFT_SIZE)
    noise = pyworld.d4c(signal, f0, times, RATE, fft_size=FFT_SIZE)
    spectrum = pyworld.code_spectral_envelope(spectrum, RATE, SPECTRAL_SIZE)
    noise = pyworld.code_aperiodicity(noise, RATE)
    voiced = f0 > 0
    if voiced.any():
        pitch = np.interp(times, times[voiced], np.log(f0[voiced]))
    else:
        pitch = np.full(len(times), np.log(140))
    acoustic = np.column_stack((voiced, pitch, spectrum, noise)).astype(np.float32)
    contexts = phone_contexts(phones, index)
    starts = np.asarray([row[1] for row in phones])
    ends = np.asarray([row[2] for row in phones])
    duration = np.maximum(ends - starts, FRAME_SECONDS)
    frames = np.arange(offset, np.searchsorted(times, ends[-1]), stride)
    owners = np.searchsorted(ends, times[frames], side="right")
    position = np.clip((times[frames] - starts[owners]) / duration[owners], 0, 1)
    return contexts, duration, contexts[owners], position, acoustic[frames]


def extract_world(aligned, cache):
    source = load_json(aligned / "source.json")
    symbols = ["pau", *sorted(source["inventory"].values())]
    index = {phone: number for number, phone in enumerate(symbols)}
    with tempfile.TemporaryDirectory(prefix="world-analysis-", dir=aligned) as folder:
        folder = Path(folder)
        clips = source["files"]
        wavs = aligned / "wav"
        samples = sum((wavs / f"{clip}.wav").stat().st_size // 2 for clip in clips)
        stride = max(2, math.ceil(samples / (RATE * FRAME_SECONDS * MAX_TRAINING_FRAMES)))
        parts = [[] for _ in range(5)]
        workers = min(8, len(os.sched_getaffinity(0)))
        analyzed = {}
        reused = 0
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for start in range(0, len(clips), 300):
                group = clips[start:start + 300]
                script = folder / "phones.scm"
                forms = [scheme_dump()]
                inputs = []
                for number, clip in enumerate(group, start):
                    labels = folder / f"{clip}.tsv"
                    forms.append(f'(fvb-dump-phones (utt.load nil "festival/utts/{clip}.utt") '
                                 f'{scheme_string(str(labels))})')
                    inputs.append((wavs / f"{clip}.wav", labels, index, stride, number % stride))
                script.write_text("\n".join(forms) + "\n", encoding="ascii")
                tool(aligned, f"WORLD phone contexts {start // 300 + 1}", "festival", "-b", script)
                jobs = {}
                order = []
                for args in inputs:
                    wav, labels, _, _, offset = args
                    with wav.open("rb") as audio:
                        signal = hashlib.file_digest(audio, "sha256").digest()
                    timings = hashlib.sha256(labels.read_bytes()).digest()
                    signature = signal, timings, offset
                    order.append(signature)
                    if signature not in analyzed and signature not in jobs:
                        jobs[signature] = args
                # Dispatch the long clips first, then assemble the results in
                # corpus order so the training examples and model are unchanged.
                scheduled = sorted(jobs, key=lambda signature: jobs[signature][0].stat().st_size, reverse=True)
                for offset, (signature, result) in enumerate(zip(
                    scheduled, pool.map(extract_clip, (jobs[key] for key in scheduled)), strict=True
                ), 1):
                    analyzed[signature] = result
                    if offset % 25 == 0:
                        emit("Analyzing pitch, spectrum and aperiodicity with WORLD",
                             done=start + offset, total=len(clips))
                for signature in order:
                    result = analyzed[signature]
                    for column, values in zip(parts, result, strict=True):
                        column.append(values)
                reused += len(group) - len(scheduled)
                emit("Analyzing pitch, spectrum and aperiodicity with WORLD",
                     done=start + len(group), total=len(clips), reused=reused)
    staging = cache.with_suffix(".part.npz")
    np.savez(staging, symbols=symbols, **{name: np.concatenate(part) for name, part in zip(
        ("phones", "duration", "frames", "position", "acoustic"), parts, strict=True
    )})
    staging.replace(cache)


def regress(method, x, y, leaf_size):
    if method == "world-rf":
        model = RandomForestRegressor(n_estimators=16, max_features=0.75, min_samples_leaf=leaf_size,
                                      n_jobs=4, random_state=23)
        model.fit(x, y)
        # NVDA predicts only a few frames per phone, so thread startup dominates.
        return model.set_params(n_jobs=1)
    return DecisionTreeRegressor(min_samples_leaf=leaf_size, random_state=23).fit(x, y)


def fit_world(work, cache, method):
    with np.load(cache, allow_pickle=False) as archive:
        symbols = archive["symbols"].tolist()
        phones, duration = archive["phones"], archive["duration"]
        frames, position, acoustic = archive["frames"], archive["position"], archive["acoustic"]
    size = len(symbols)
    duration_models, acoustic_models = {}, {}
    rng = np.random.default_rng(23)
    for phone, symbol in enumerate(symbols):
        labels = np.flatnonzero(phones[:, 1] == phone)
        selected = np.flatnonzero(frames[:, 1] == phone)
        if not len(selected):
            continue
        if len(selected) > MAX_FRAMES_PER_PHONE:
            selected = rng.choice(selected, MAX_FRAMES_PER_PHONE, replace=False)
        if len(labels) > MAX_FRAMES_PER_PHONE:
            labels = rng.choice(labels, MAX_FRAMES_PER_PHONE, replace=False)
        x = predictors(frames[selected], size, position[selected])
        target = acoustic[selected]
        mean = target.mean(axis=0)
        scale = np.maximum(target.std(axis=0), 0.02)
        duration_models[phone] = regress(method, predictors(phones[labels], size), np.log(duration[labels]), 5)
        acoustic_models[phone] = regress(method, x, (target - mean) / scale, 10), mean, scale
        emit("Fitting WORLD acoustic and duration models", phone=symbol, done=phone + 1, total=size)
    if not any(phone for phone in acoustic_models):
        raise ValueError("WORLD needs aligned speech frames for training.")
    staging = work / "world.part"
    joblib.dump((symbols, duration_models, acoustic_models), staging)
    staging.replace(work / "world.joblib")


def build_world(work, aligned, method):
    cache = aligned / "world-features.npz"
    checkpoint(aligned, "Extracting WORLD acoustic features", lambda: extract_world(aligned, cache))
    checkpoint(work, "Preparing Festival front end for WORLD", lambda: make_model_tree(work, aligned, "clunits"))
    checkpoint(work, "Fitting the WORLD voice variant", lambda: fit_world(work, cache, method))


def load_world_voice(work):
    return joblib.load(work / "world.joblib")


def smooth(values):
    padded = np.pad(values, ((1, 1), (0, 0)), mode="edge")
    return 0.2 * padded[:-2] + 0.6 * values + 0.2 * padded[2:]


def render(phones, loaded, inventory):
    symbols, duration_models, acoustic_models = loaded
    index = {phone: number for number, phone in enumerate(symbols)}
    contexts = phone_contexts(phones, index)
    size = len(symbols)
    labels = contexts[:, 1]
    duration = np.full(len(labels), 0.06, dtype=np.float64)
    for phone in np.unique(labels):
        if phone in duration_models:
            select = labels == phone
            duration[select] = np.exp(duration_models[phone].predict(predictors(contexts[select], size)))
    duration = np.clip(duration, 0.02, 0.35)
    frame_counts = np.rint(duration / FRAME_SECONDS).astype(int)
    contexts = np.repeat(contexts, frame_counts, axis=0)
    position = np.concatenate([(np.arange(count) + 0.5) / count for count in frame_counts])
    labels = contexts[:, 1]
    dimensions = next(iter(acoustic_models.values()))[1].size
    parameters = np.zeros((len(labels), dimensions), dtype=np.float64)
    for phone in np.unique(labels):
        select = labels == phone
        if phone in acoustic_models:
            model, mean, scale = acoustic_models[phone]
            parameters[select] = model.predict(predictors(contexts[select], size, position[select])) * scale + mean
        else:
            # A corpus without any recorded pauses still needs silent boundaries.
            parameters[select, 2] = -30
    unvoiced = {0, *[index[phone] for ipa, phone in inventory.items() if base_sound(ipa) in VOICELESS]}
    voiced = (parameters[:, 0] >= 0.5) & ~np.isin(labels, list(unvoiced))
    log_pitch = parameters[:, 1:2]
    voiced_weight = smooth(voiced[:, None].astype(float))[:, 0]
    log_pitch = smooth(log_pitch * voiced[:, None])[:, 0] / np.maximum(voiced_weight, 0.001)
    f0 = np.where(voiced, np.exp(np.clip(log_pitch, np.log(55), np.log(650))), 0.0)
    spectral = np.ascontiguousarray(smooth(parameters[:, 2:2 + SPECTRAL_SIZE]))
    noise = np.ascontiguousarray(smooth(parameters[:, 2 + SPECTRAL_SIZE:]).clip(-60, 0))
    envelope = pyworld.decode_spectral_envelope(spectral, RATE, FFT_SIZE)
    aperiodicity = pyworld.decode_aperiodicity(noise, RATE, FFT_SIZE)
    waveform = pyworld.synthesize(f0, envelope, aperiodicity, RATE, frame_period=FRAME_MS)
    if not np.isfinite(waveform).all():
        raise RuntimeError("WORLD produced invalid audio samples.")
    # Preserve recorded dynamics while avoiding clipping on loud phrases.
    return np.rint(waveform * (31000 / max(1.0, np.max(np.abs(waveform))))).astype("<i2").tobytes()


def speak_world(work, text, destination, language, phone_inventory, *, loaded=None, frontend=None, lookup=None):
    began = time.monotonic()
    loaded = loaded or load_world_voice(work)
    symbols, _, models = loaded
    fitted = {symbols[i] for i in models}
    inventory = {ipa: phone for ipa, phone in phone_inventory.items() if phone in fitted}
    lookup = lookup or Pronouncer(language)
    destination.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(prefix="world-", dir=work) as folder:
        folder = Path(folder)
        forms = [] if frontend else hybrid_frontend()
        label_paths = []
        for phrase in chunks(text):
            encoded, entries, _ = encode(phrase, lookup, inventory)
            if not entries:
                continue
            path = folder / f"{len(label_paths):05d}.tsv"
            label_paths.append(path)
            forms.extend(entries.values())
            forms.append(f"(fvb-dump-phones (utt.synth (Utterance Text {scheme_string(encoded)})) "
                         f"{scheme_string(str(path))})")
        if not label_paths:
            raise ValueError("Enter text with at least one pronounceable word.")
        if frontend:
            frontend(forms, timeout=9)
        else:
            script = folder / "text.scm"
            script.write_text("\n".join(forms) + "\n", encoding="ascii")
            tool(work, f"prepare-WORLD-{folder.name}", "festival", "--heap", "8000000", "-b", script)
        staged = destination.with_suffix(".part")
        with wave.open(str(staged), "wb") as target:
            target.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
            for number, path in enumerate(label_paths):
                if number:
                    target.writeframes(b"\0" * (RATE // 12 * 2))
                target.writeframes(render(phones_from_file(path), loaded, inventory))
        metrics = check_wave(staged, minimum_frames=RATE // 100 if frontend else RATE // 4)
        staged.replace(destination)
    return {**metrics, "elapsed": round(time.monotonic() - began, 3), "sentences": len(label_paths)}
