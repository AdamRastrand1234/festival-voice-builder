"""Fit context-dependent explicit-duration HMMs and generate HTS parameters for Vocos."""

from collections import defaultdict
from functools import partial
from pathlib import Path
import re
import struct
import subprocess
import tempfile
import time

import numpy as np
from threadpoolctl import threadpool_limits

from linguistics import Pronouncer, encode, phonetic_features, scheme_string
from resources import MIB, map_tasks

STATES = 3
MCEP = 25
FRAME_PERIOD = 110
WINDOWS = (b"1 1.0\n", b"3 -0.5 0.0 0.5\n", b"3 1.0 -2.0 1.0\n")
PROFILES = {"basic": (1200, 9), "standard": (720, 11),
            "high": (400, 13), "maximum": (225, 15)}


def track(path):
    header, data = path.read_bytes().split(b"EST_Header_End\n", 1)
    if b"DataType binary" not in header:
        raise ValueError(f"{path.name} is not a binary EST track.")
    channels = int(re.search(rb"NumChannels (\d+)", header)[1])
    return np.frombuffer(data, dtype="<f4" if b"ByteOrder 01" in header else ">f4").reshape(-1, channels + 2)


def deltas(values):
    extended = np.pad(values, ((1, 1), (0, 0)), mode="edge")
    left, right = extended[:-2], extended[2:]
    return np.concatenate((values, (right - left) * .5, left - 2 * values + right), axis=1)


def moments(values):
    return np.r_[len(values), values.sum(axis=0, dtype=np.float64),
                 np.einsum("ij,ij->j", values, values, dtype=np.float64)]


def empty_observations():
    duration = defaultdict(lambda: np.zeros(1 + STATES * 2))
    spectral = [defaultdict(lambda: np.zeros(1 + MCEP * len(WINDOWS) * 2)) for _ in range(STATES)]
    pitch = [defaultdict(lambda: np.zeros(2 + len(WINDOWS) * 2)) for _ in range(STATES)]
    return duration, spectral, pitch


def observations(aligned, profile):
    from voice import cg_features, emit, load_json

    features = cg_features(aligned)
    source = load_json(aligned / "source.json")
    duration, spectral, pitch = empty_observations()
    utterance_variances = []
    operation = partial(clip_observations, aligned, features, profile)
    with threadpool_limits(limits=1, user_api="blas"):
        for index, (lengths, spectra, pitches, variance) in enumerate(
                map_tasks(operation, source["files"], memory_per_worker=80 * MIB), 1):
            for destination, values in zip((duration, *spectral, *pitch), (lengths, *spectra, *pitches), strict=True):
                for context, totals in values.items():
                    destination[context] += totals
            if variance is not None:
                utterance_variances.append(variance)
            if index % 20 == 0 or index == len(source["files"]):
                emit("Estimating HMM statistics from aligned states", done=index, total=len(source["files"]),
                     unit="clips", checkpoint_fraction=0.6 * index / len(source["files"]))
    classes = {phone: phonetic_features(ipa).split()[1] + phonetic_features(ipa).split()[6]
               for ipa, phone in source["inventory"].items()}
    return duration, spectral, pitch, np.asarray(utterance_variances), classes


def clip_observations(aligned, features, profile, name):
    from voice import RATE, read_labels

    duration, spectral, pitch = empty_observations()
    coeffs = track(features / "ccoefs" / (name + ".mcep"))
    spectral_frames = deltas(coeffs[:, 3:3 + MCEP])
    voiced = (coeffs[:, 2] >= 50) & (coeffs[:, 2] <= 500) & (coeffs[:, -1] > 5)
    if voiced.any():
        # Keep deltas within voiced spans, as required by the MSD stream.
        voiced_positions = np.flatnonzero(voiced)
        voiced_runs = np.split(voiced_positions, np.flatnonzero(np.diff(voiced_positions) != 1) + 1)
        pitch_frames = np.zeros((len(coeffs), len(WINDOWS)))
        for run in voiced_runs:
            pitch_frames[run] = deltas(np.log(coeffs[run, 2:3]))
    else:
        pitch_frames = np.zeros((len(coeffs), len(WINDOWS)))
    phones = read_labels(aligned / "lab" / (name + ".lab"))
    names = ["pau", *["pau" if phone == "ssil" else phone for phone, _, _ in phones], "pau"]
    speech = np.zeros(len(coeffs), dtype=bool)
    state_times = np.asarray([float(line.split()[0]) for line in
                              (aligned / "lab" / (name + ".sl")).read_text().splitlines()
                              if len(line.split()) >= 4])
    intervals = np.asarray([(start, end) for _, start, end in phones]).reshape(-1, 2)
    starts = np.searchsorted(state_times, intervals[:, 0] + .0002, side="right")
    ends = np.searchsorted(state_times, intervals[:, 1] - .0002, side="left")
    for i, (_, start, end) in enumerate(phones):
        context = tuple(names[i:i + 3])
        boundaries = state_times[starts[i]:ends[i]]
        if len(boundaries) != STATES - 1:
            # Short phones and silence can have fewer labeled states.
            boundaries = np.linspace(start, end, STATES + 1)[1:-1]
        edges = np.clip(np.round(np.r_[start, boundaries, end] * RATE / FRAME_PERIOD).astype(int),
                        0, len(coeffs))
        lengths = np.maximum(1, np.diff(edges))
        if context[1] == "pau":
            lengths = np.minimum(lengths, 18)
        else:
            speech[edges[0]:edges[-1]] = True
        duration[context] += moments(lengths[None, :])
        for state, (first, last) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
            if last <= first:
                continue
            spectral[state][context] += moments(spectral_frames[first:last])
            observed = pitch_frames[first:last][voiced[first:last]]
            pitch[state][context] += np.r_[moments(observed), last - first]

    variance = coeffs[speech, 3:3 + MCEP].var(axis=0) if profile != "basic" and speech.sum() > 40 else None
    return dict(duration), list(map(dict, spectral)), list(map(dict, pitch)), variance


def questions(contexts, classes):
    known = sorted({item for row in contexts for item in row})
    groups = defaultdict(list)
    for phone in known:
        groups[classes.get(phone, "silence")].append(phone)
    groups = [*[[phone] for phone in known], *[group for group in groups.values() if len(group) > 1]]
    fragments = ("*L={phone}/*", "*/C={phone}/*", "*/R={phone}/*")
    patterns = []
    flags = []
    context = np.asarray(contexts)
    for axis, fragment in enumerate(fragments):
        for group in groups:
            patterns.append(", ".join('"' + fragment.format(phone=phone) + '"' for phone in group))
            flags.append(np.isin(context[:, axis], group))
    return np.asarray(flags).T, patterns


def gaussian(totals, size, floor, fallback=None):
    count = totals[0]
    if not count and fallback is not None:
        return fallback
    mean = totals[1:1 + size] / max(1, count)
    variance = np.maximum(totals[1 + size:1 + 2 * size] / max(1, count) - mean**2, floor)
    return np.r_[mean, variance]


def fit_tree(summary, size, state, classes, minimum, depth, kind):
    keys, values = zip(*sorted(summary.items()), strict=True)
    values = np.asarray(values, dtype=np.float64)
    flags, patterns = questions(keys, classes)
    central = np.asarray([pattern.startswith('"*/C=') for pattern in patterns])
    floor = .4 if kind == "duration" else .0002
    default = gaussian(values.sum(axis=0), size, floor)
    part = min(size, 13)
    used = [0, *range(1, 1 + part), *range(1 + size, 1 + size + part)]
    if kind == "pitch":
        used.append(values.shape[1] - 1)
    short = np.ascontiguousarray(values[:, used], dtype=np.float64)
    n_nodes, leaves, rows = 0, [], []

    def objective(stats):
        count = np.maximum(1, stats[..., :1])
        variance = np.maximum(stats[..., 1 + part:1 + 2 * part] / count -
                              (stats[..., 1:1 + part] / count) ** 2, floor)
        score = -0.5 * (count[:, 0] * np.log(variance).sum(axis=1))
        if kind == "pitch":
            weight = np.clip(stats[:, 0] / np.maximum(1, stats[:, -1]), .002, .998)
            score += stats[:, 0] * np.log(weight) + (stats[:, -1] - stats[:, 0]) * np.log(1 - weight)
        return score

    def grow(indexes, remaining):
        nonlocal n_nodes
        if remaining and len(indexes) > 1:
            options = flags[indexes]
            data = short[indexes]
            total = data.sum(axis=0, keepdims=True)
            left = options.T @ data
            right = total - left
            count_axis = -1 if kind == "pitch" else 0
            eligible = (left[:, count_axis] >= minimum) & (right[:, count_axis] >= minimum)
            center_count = max(12, minimum // 5)
            central_options = central & (left[:, count_axis] >= center_count) & (right[:, count_axis] >= center_count)
            scores = objective(left) + objective(right)
            center_gain = central_options & (scores > objective(total)[0] + part)
            scores = np.where(center_gain if center_gain.any() else eligible, scores, -np.inf)
            best = int(scores.argmax())
            if scores[best] > objective(total)[0] + part * 2:
                label = str(-n_nodes)
                n_nodes += 1
                row = len(rows)
                rows.append("")
                yes = options[:, best]
                no_child = grow(indexes[~yes], remaining - 1)
                yes_child = grow(indexes[yes], remaining - 1)
                rows[row] = f'{label} q{best} {no_child} {yes_child}'
                return label
        stats = values[indexes].sum(axis=0)
        pdf = gaussian(stats, size, floor, default)
        if kind == "pitch":
            pdf = np.r_[pdf, np.clip(stats[0] / max(1, stats[-1]), .001, .999)]
        leaves.append(pdf)
        return f"pdf_{len(leaves)}"

    root = grow(np.arange(len(values)), depth)
    questions_used = sorted({int(row.split()[1][1:]) for row in rows})
    declarations = [f"QS q{i} {{ {patterns[i]} }}" for i in questions_used]
    body = "\n".join(["{", *rows, "}"]) if rows else root
    return declarations, f"[{state}]\n{body}\n", np.asarray(leaves, dtype="<f4")


def tree_stream(trees):
    offset = 0
    contents = []
    definitions = []
    for declared, body, _ in trees:
        names = {}
        for line in declared:
            original = line.split()[1]
            names[original] = f"question{offset}"
            offset += 1
            definitions.append(line.replace(f" {original} ", f" {names[original]} ", 1))
        contents.append(re.sub(r"\bq\d+\b", lambda match: names[match[0]], body))
    return ("\n".join([*definitions, "", *contents])).encode("ascii")


def write_voice(path, duration, spectral, pitch, variance):
    from voice import RATE

    streams = [("MCP", MCEP, False, spectral), ("LF0", 1, True, pitch)]
    header = ["[GLOBAL]", "HTS_VOICE_VERSION:1.0", f"SAMPLING_FREQUENCY:{RATE}",
              f"FRAME_PERIOD:{FRAME_PERIOD}", f"NUM_STATES:{STATES}", "NUM_STREAMS:2",
              "STREAM_TYPE:MCP,LF0", "FULLCONTEXT_FORMAT:FestivalVoiceBuilder",
              "FULLCONTEXT_VERSION:1", "GV_OFF_CONTEXT:*/C=pau/*", "[STREAM]"]
    position = ["[POSITION]"]
    data = bytearray()

    def block(payload):
        start = len(data)
        data.extend(payload)
        return f"{start}-{len(data) - 1}"

    def add_trees(key, trees):
        pdf = struct.pack("<" + "I" * len(trees), *(len(tree[2]) for tree in trees))
        pdf += b"".join(tree[2].tobytes() for tree in trees)
        if key == "DURATION":
            position.extend([f"DURATION_PDF:{block(pdf)}", f"DURATION_TREE:{block(tree_stream(trees))}"])
        else:
            position.extend([f"STREAM_PDF[{key}]:{block(pdf)}", f"STREAM_TREE[{key}]:{block(tree_stream(trees))}"])

    add_trees("DURATION", duration)
    for name, length, msd, trees in streams:
        gv = name == "MCP" and len(variance) > 0
        header.extend([f"VECTOR_LENGTH[{name}]:{length}", f"IS_MSD[{name}]:{int(msd)}",
                       f"NUM_WINDOWS[{name}]:{len(WINDOWS)}", f"USE_GV[{name}]:{int(gv)}",
                       f"OPTION[{name}]:" + ("ALPHA=0.455" if name == "MCP" else "")])
        position.append(f"STREAM_WIN[{name}]:" + ",".join(block(window) for window in WINDOWS))
        add_trees(name, trees)
        if gv:
            values = np.r_[variance.mean(axis=0), np.maximum(variance.var(axis=0), .00001)]
            position.append(f"GV_PDF[{name}]:{block(struct.pack('<I', 1) + values.astype('<f4').tobytes())}")
    staging = path.with_suffix(".part")
    staging.write_bytes("\n".join([*header, *position, "[DATA]", ""]).encode("ascii") + data)
    staging.replace(path)


def fit_stream(task):
    return fit_tree(*task)


def build_hts(work, aligned, profile):
    from voice import checkpoint, emit, make_model_tree

    checkpoint(work, "Preparing Festival front end for HTS", lambda: make_model_tree(work, aligned, "clunits"))

    def train():
        duration, spectral, pitch, variance, classes = observations(aligned, profile)
        minimum, depth = PROFILES[profile]
        tasks = [(dict(duration), STATES, 2, classes, max(8, minimum // 15), depth, "duration")]
        tasks.extend((dict(rows), MCEP * len(WINDOWS), state, classes, minimum, depth, "spectrum")
                     for state, rows in enumerate(spectral, 2))
        tasks.extend((dict(rows), len(WINDOWS), state, classes, minimum, depth, "pitch")
                     for state, rows in enumerate(pitch, 2))
        fitted = []
        with threadpool_limits(limits=1, user_api="blas"):
            for tree in map_tasks(fit_stream, tasks, memory_per_worker=160 * MIB):
                fitted.append(tree)
                emit("Fitting HTS distributions", done=len(fitted), total=len(tasks), unit="trees",
                     checkpoint_fraction=0.6 + 0.3 * len(fitted) / len(tasks))
        durations, spectra, pitches = fitted[:1], fitted[1:1 + STATES], fitted[1 + STATES:]
        write_voice(work / "recorded.htsvoice", durations, spectra, pitches, variance)
        emit("Fitted HTS distributions", duration_leaves=len(durations[0][2]),
             spectral_leaves=sum(len(item[2]) for item in spectra), f0_leaves=sum(len(item[2]) for item in pitches))

    checkpoint(work, "Training explicit-duration HMMs for HTS synthesis", train)


def hts_frontend():
    from unit_analysis import scheme_dump

    return ['(load "festvox/build_clunits.scm")', "(voice_kal_diphone_custom)", scheme_dump()]


def render_hts(work, phonetic, task):
    from unit_analysis import phones_from_file
    from voice import RATE, tool
    from vocos_vocoder import render_mel_cepstrum

    phones = ["pau", *[row[0] for row in phones_from_file(phonetic)], "pau"]
    label = phonetic.with_suffix(".lab")
    label.write_text("\n".join(f"L={before}/C={center}/R={after}/" for before, center, after in
                               zip(phones[:-2], phones[1:-1], phones[2:], strict=True)) + "\n", encoding="ascii")
    spectrum, pitch = (phonetic.with_suffix(suffix) for suffix in (".mcp", ".lf0"))
    command = ("hts_engine", "-m", work / "recorded.htsvoice", "-jm", "0.65",
               "-om", spectrum, "-of", pitch, label)
    if task:
        tool(work, task, *command)
    else:
        subprocess.run(command, cwd=work, capture_output=True, check=True, timeout=9)
    log_pitch = np.fromfile(pitch, dtype=np.float32)
    f0 = np.where(log_pitch > 0, np.exp(np.clip(log_pitch, np.log(50), np.log(650))), 0.0)
    mcep = np.fromfile(spectrum, dtype=np.float32).reshape(-1, MCEP)
    return render_mel_cepstrum(f0, mcep, 1000 * FRAME_PERIOD / RATE)


def speak_hts(work, profile, text, destination, language, phone_inventory, *, frontend=None, lookup=None):
    from voice import RATE, chunks, tool
    from vocos_vocoder import write_wave

    began = time.monotonic()
    lookup = lookup or Pronouncer(language)
    with tempfile.TemporaryDirectory(prefix="hts-", dir=work) as temporary:
        temporary = Path(temporary)
        forms = [] if frontend else hts_frontend()
        phonetic_files = []
        for sentence in chunks(text):
            encoded, entries, _ = encode(sentence, lookup, phone_inventory)
            if entries:
                labels = temporary / (str(len(phonetic_files)) + ".tsv")
                phonetic_files.append(labels)
                forms.extend(entries.values())
                forms.append(f"(fvb-dump-phones (utt.synth (Utterance Text {scheme_string(encoded)})) "
                             f"{scheme_string(str(labels))})")
        if not phonetic_files:
            raise ValueError("Enter text with at least one pronounceable word.")
        if frontend:
            frontend(forms, timeout=9)
        else:
            script = temporary / "text.scm"
            script.write_text("\n".join(forms) + "\n", encoding="ascii")
            tool(work, f"prepare-hts-labels-{temporary.name}", "festival", "-b", script)
        audio = (render_hts(work, phonetic, None if frontend else f"synthesize-hts-{temporary.name}-{number}")
                 for number, phonetic in enumerate(phonetic_files))
        metrics = write_wave(destination, audio, minimum_frames=RATE // 100 if frontend else RATE // 4)
    return {**metrics, "elapsed": round(time.monotonic() - began, 3), "sentences": len(phonetic_files)}
