"""Play previously trained standalone WORLD voices."""

from pathlib import Path
import tempfile
import time

import joblib
import numpy as np
import pyworld

from hybrid import hybrid_frontend, phones_from_file
from linguistics import Pronouncer, VOICELESS, base_sound, encode, scheme_string
from voice import RATE, chunks, tool
from world_vocoder import FFT_SIZE, pcm16, stabilize_f0, write_wave

FRAME_MS = 5.0
FRAME_SECONDS = FRAME_MS / 1000
SPECTRAL_SIZE = 48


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
    f0 = stabilize_f0(np.where(voiced, np.exp(np.clip(parameters[:, 1], np.log(55), np.log(650))), 0.0))
    spectral = np.ascontiguousarray(smooth(parameters[:, 2:2 + SPECTRAL_SIZE]))
    noise = np.ascontiguousarray(smooth(parameters[:, 2 + SPECTRAL_SIZE:]).clip(-60, 0))
    envelope = pyworld.decode_spectral_envelope(spectral, RATE, FFT_SIZE)
    aperiodicity = pyworld.decode_aperiodicity(noise, RATE, FFT_SIZE)
    waveform = pyworld.synthesize(f0, envelope, aperiodicity, RATE, frame_period=FRAME_MS)
    # Preserve recorded dynamics while avoiding clipping on loud phrases.
    return pcm16(waveform, scale=31000)


def speak_world(work, text, destination, language, phone_inventory, *, loaded=None, frontend=None, lookup=None):
    began = time.monotonic()
    loaded = loaded or load_world_voice(work)
    symbols, _, models = loaded
    fitted = {symbols[i] for i in models}
    inventory = {ipa: phone for ipa, phone in phone_inventory.items() if phone in fitted}
    lookup = lookup or Pronouncer(language)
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
        audio = (render(phones_from_file(path), loaded, inventory) for path in label_paths)
        metrics = write_wave(destination, audio, pause=RATE // 12, minimum_frames=RATE // 100 if frontend else RATE // 4)
    return {**metrics, "elapsed": round(time.monotonic() - began, 3), "sentences": len(label_paths)}
