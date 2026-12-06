"""Pair real phrases with the same phones selected from other recordings."""

import numpy as np

from hybrid import PROFILES, encode_predictors, load_hybrid_voice, predict, select_units


def export_corpus(work, profile, destination, report):
    info, index, bank, weights, biases = load_hybrid_voice(work)
    ranges = bank["ranges"]
    clips = ranges[:, 0]
    held_out = np.arange(len(info["files"])) % 10 == 0
    available = ~held_out[clips]
    candidates = {key: values[available[values]] for key, values in bank["by_phone"].items()}
    _, _, limit, _ = PROFILES[profile]
    selected = np.empty(len(ranges), dtype=np.int32)
    boundaries = np.searchsorted(clips, np.arange(len(info["files"]) + 1))
    for clip, (start, end) in enumerate(zip(boundaries[:-1], boundaries[1:])):
        context = bank["contexts"][start:end]
        flags = bank["flags"][start:end]
        if not len(context):
            continue
        features = encode_predictors(context, flags, len(index))
        forecast = predict(features, weights, biases)
        used = set(zip(context[:, 2], flags[:, 0]))
        donor_phones = bank["by_phone"].copy()
        for key in used:
            donors = candidates[key]
            other_clips = donors[clips[donors] != clip]
            # Keep coverage for phones recorded only once or only in the held-out clips.
            if not len(other_clips):
                donors = bank["by_phone"][key]
                other_clips = donors[clips[donors] != clip]
            if len(other_clips):
                donor_phones[key] = other_clips
        database = {**bank, "by_phone": donor_phones}
        selected[start:end] = select_units(database, context, flags, forecast, limit)
        if clip == 0 or (clip + 1) % 25 == 0 or clip + 1 == len(held_out):
            report("Selecting alternate takes of recorded phrases", done=clip + 1, total=len(held_out))
    stage = destination.with_suffix(".part")
    with stage.open("wb") as file:
        np.savez(file, files=np.asarray(info["files"]), phone_count=len(index), ranges=ranges, bounds=boundaries,
                 phones=bank["contexts"][:, 2], flags=bank["flags"], donors=selected, held_out=held_out)
    stage.replace(destination)
