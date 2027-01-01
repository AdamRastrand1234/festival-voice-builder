"""Measure recorded phone interiors and boundaries for CLUNITS and Hybrid."""

from functools import partial
from pathlib import Path
import tempfile
import wave

import numpy as np
from threadpoolctl import threadpool_limits

from hybrid_selection import RATE, phone_distances
from multisyn import load_track
from resources import MIB, map_tasks

FFT = 512
BANDS = 22


def filter_bank():
    log_frequency = np.linspace(np.log(70), np.log(8000), BANDS + 2)
    bins = np.fft.rfftfreq(FFT, 1 / RATE)
    bands = []
    for left, center, right in zip(*[np.exp(log_frequency[index:index + BANDS]) for index in range(3)]):
        weight = np.maximum(0, np.minimum((bins - left) / (center - left), (right - bins) / (right - center)))
        bands.append(weight / weight.sum())
    return np.asarray(bands)


FREQUENCIES = filter_bank()
SPECTRAL_WINDOW = np.hanning(440)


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
    fft = np.fft.rfft(window * SPECTRAL_WINDOW, n=FFT)
    return np.log(np.maximum(1e-8, FREQUENCIES @ (fft.real**2 + fft.imag**2)))


def read_pcm(path):
    with wave.open(str(path), "rb") as file:
        if (file.getframerate(), file.getnchannels(), file.getsampwidth()) != (RATE, 1, 2):
            raise ValueError(f"Unit selection needs a PCM16 mono training WAV at {RATE} Hz.")
        return np.frombuffer(file.readframes(file.getnframes()), dtype="<i2").astype(np.float32) / 32768


def scheme_dump():
    return '''
(define (fvb-dump-phones utt path)
  (let ((out (fopen path "w")) (last 0.0))
    (mapcar
      (lambda (item)
        (format out "%s\\t%.8f\\t%.8f\\t%s\\t%s\\t%s\\t%s\\n"
          (item.name item) last (item.feat item "end")
          (item.feat item "R:SylStructure.parent.stress")
          (item.feat item "R:SylStructure.p.name")
          (item.feat item "R:SylStructure.n.name")
          (item.feat item "R:SylStructure.parent.parent.name"))
        (set! last (item.feat item "end")))
      (utt.relation.items utt 'Segment))
    (fclose out)))
'''


def phones_from_file(path):
    phones = []
    for line in path.read_text(encoding="ascii").splitlines():
        label, start, end, stress, previous, following, word = line.split("\t")
        phones.append((label, float(start), float(end), int(stress in {"1", "2"}),
                       int(previous == "0"), int(following == "0"), word))
    return phones


def contextual_phones(phones, inventory):
    boundary = inventory["pau"]
    labels = [boundary, boundary, *[inventory[phone[0]] for phone in phones], boundary, boundary]
    for index, (_, first, last, stress, begins, ends, word) in enumerate(phones):
        yield first, last, labels[index:index + 5], stress, begins, ends, word


def edge_features(signal, position, period):
    """Measure pitch, periodicity and level at the actual cut without changing PCM."""
    # FestVox interpolates F0 through unvoiced consonants. Check its estimate
    # against the waveform and suppress the pitch cost on aperiodic sounds.
    period = max(45, min(440, period or 154))
    length = max(220, 2 * period)
    span = round(0.18 * period)
    window = frame(signal, position, length + period + span)
    window -= window.mean()
    reference = window[:length]
    search = window[period - span:]
    energy = np.r_[0., np.cumsum(search**2, dtype=np.float64)]
    power = energy[length:] - energy[:-length] + reference @ reference
    scores = 2 * np.correlate(search, reference, mode="valid") / np.maximum(1e-10, power)
    lags = np.arange(-span, span + 1)
    best = np.argmax(scores - 0.1 * np.abs(lags) / period)
    voicing = np.clip((scores[best] - 0.25) / 0.55, 0, 1)
    start = len(window) // 2 - length // 2
    level = 10 * np.log10(1e-8 + np.mean(window[start:start + length]**2))
    return period + lags[best], voicing, level


def recorded_half_phones(aligned, prompts, inventory, clip):
    index, identifier = clip
    signal = read_pcm(aligned / "wav" / f"{identifier}.wav")
    marks = np.asarray([frame[0] for frame in load_track(aligned / "pm" / f"{identifier}.pm")]) * RATE
    pitch = np.asarray(load_track(aligned / "f0" / f"{identifier}.f0"))
    segments = phones_from_file(prompts / f"{identifier}.tsv")
    contexts, flags, ranges, features, joins, edges, words = [], [], [], [], [], [], []
    for onset, end, context, stress, begins, ends, word in contextual_phones(segments, inventory):
        first = min(len(signal) - 2, max(0, round(onset * RATE)))
        last = min(len(signal), max(first + 2, round(end * RATE)))
        midpoint = closest_pitch_mark(marks, (first + last) // 2, first, last)
        midpoint_spectrum = spectrum(signal, midpoint)
        left, right = spectrum(signal, first), spectrum(signal, last)
        for half, (start, stop, left_edge, right_edge) in enumerate((
                (first, midpoint, left, midpoint_spectrum), (midpoint, last, midpoint_spectrum, right))):
            middle = (start + stop) // 2
            period = measure_period(pitch, middle / RATE)
            left_info = (edges[-1][1] if ranges and start == ranges[-1][2]
                         else edge_features(signal, start, round(period)))
            edges.append((left_info, edge_features(signal, stop, round(period))))
            acoustic = spectrum(signal, middle)
            rms = np.sqrt(np.mean(np.square(signal[start:stop])))
            features.append([np.log((stop - start) / RATE), np.log(max(1, period)), np.log(max(rms, 1e-5)), *acoustic])
            joins.append([left_edge, right_edge])
            contexts.append(context)
            flags.append([half, stress, begins, ends])
            ranges.append([index, start, stop, round(period)])
        words.append(word)
    # Keep one compact array per clip rather than millions of Python floats.
    return (np.asarray(contexts, np.int32), np.asarray(flags, np.int8), np.asarray(ranges, np.int32),
            np.asarray(features, np.float32), np.asarray(joins, np.float32), np.asarray(edges, np.float32), words)


def closest_pitch_mark(marks, sample, first, last):
    position = int(np.searchsorted(marks, sample))
    near = [int(marks[i]) for i in [position - 1, position] if 0 <= i < len(marks)
            and first + 18 < marks[i] < last - 18]
    return min(near, key=lambda mark: abs(mark - sample)) if near else sample


def measure_period(pitch_range, center):
    if not len(pitch_range):
        return 0
    times = pitch_range[:, 0]
    nearest = int(np.searchsorted(times, center))
    if nearest and (nearest == len(times) or center - times[nearest - 1] <= times[nearest] - center):
        nearest -= 1
    instant, valid, frequency = pitch_range[nearest][:3]
    if valid and abs(instant - center) < 0.025 and 45 <= frequency <= 500:
        return RATE / frequency
    return 0


def index_recordings(work, aligned, data, method):
    """Measure each side of a phone. Only Hybrid selects the two halves independently."""
    from voice import emit, f0_features, record_json, tool

    files = data["files"]
    symbols = ["pau", *sorted(data["inventory"].values())]
    inventory = {phone: index for index, phone in enumerate(symbols)}
    f0_features(aligned, files)
    with tempfile.TemporaryDirectory(prefix="phones-", dir=work) as temporary:
        prompts = Path(temporary)
        script = prompts / "training-phones.scm"
        scheme = [scheme_dump()]
        for identifier in files:
            scheme.append(f'(fvb-dump-phones (utt.load nil "festival/utts/{identifier}.utt") '
                          f'"{prompts.name}/{identifier}.tsv")')
        script.write_text("\n".join(scheme), encoding="ascii")
        tool(work, "label-phone-contexts", "festival", "--heap", "10000000", "-b", script)
        columns = {key: [] for key in ("contexts", "flags", "ranges", "features", "joins", "edges")}
        vocabulary = {"0": 0}
        word_ids = []
        operation = partial(recorded_half_phones, aligned, prompts, inventory)
        with threadpool_limits(limits=1, user_api="blas"):
            for index, clip in enumerate(map_tasks(operation, list(enumerate(files)),
                                                   memory_per_worker=64 * MIB), 1):
                if len(clip[0]):
                    for destination, values in zip(columns.values(), clip[:-1], strict=True):
                        destination.append(values)
                    ids = [vocabulary.setdefault(word, len(vocabulary)) for word in clip[-1]]
                    word_ids.append(np.repeat(np.asarray(ids, np.int32), 2))
                if index % 20 == 0 or index == len(files):
                    emit("Analyzing recorded phones", done=index, total=len(files), unit="clips")
    if not columns["contexts"]:
        raise ValueError("The recording yielded no aligned phones.")
    columns["words"] = word_ids
    ipa = {symbol: phone for phone, symbol in data["inventory"].items()}
    distances = phone_distances([ipa.get(symbol, "pau") for symbol in symbols])
    # Release each set of per-clip arrays before allocating the next column.
    for key in columns:
        columns[key] = np.concatenate(columns[key])
    np.savez(work / "recorded-units.part.npz", phone_distances=distances, **columns)
    (work / "recorded-units.part.npz").replace(work / "recorded-units.npz")
    record_json(work / f"{method}.json", {"files": files, "symbols": symbols, "vocabulary": vocabulary,
                                         "method": "acoustic-guided half-phone selection" if method == "hybrid"
                                         else "cluster unit selection"})
