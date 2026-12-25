"""Build a native Festival MultiSyn diphone database from the shared alignment."""

from array import array
from bisect import bisect_left
from collections import Counter
from functools import partial
import math
import subprocess
import wave

from linguistics import scheme_string
from resources import MIB, map_tasks

PROFILES = {"basic": (0.18, 0.18), "standard": (0.25, 0.25),
            "high": (0.44, 0.36), "maximum": (0.65, 0.48)}


def load_track(path):
    result = subprocess.run(["ch_track", str(path), "-otype", "est_ascii", "-o", "-"],
                            capture_output=True, check=True, text=True, encoding="ascii")
    _, marker, data = result.stdout.partition("EST_Header_End\n")
    if not marker:
        raise ValueError(f"Invalid EST Track {path.name}.")
    return [tuple(map(float, line.split())) for line in data.splitlines() if line.strip()]


def label_segments(file):
    from voice import read_labels
    return read_labels(file)


def features(aligned, identifier):
    source = aligned / "wav" / f"{identifier}.wav"
    spectrum = load_track(aligned / "mcep" / f"{identifier}.mcep")
    pitch = load_track(aligned / "f0" / f"{identifier}.f0")
    with wave.open(str(source), "rb") as reader:
        samples = array("h", reader.readframes(reader.getnframes()))
        rate = reader.getframerate()
    times = [frame[0] for frame in pitch]
    rows = []
    for frame in spectrum:
        instant = frame[0]
        sample = round(instant * rate)
        window = samples[max(0, sample - 220):sample + 220]
        power = math.log(max(1, sum(x * x for x in window) / max(1, len(window))))
        index = min(len(times) - 1, bisect_left(times, instant))
        if index > 0 and abs(times[index - 1] - instant) < abs(times[index] - instant):
            index -= 1
        hz = pitch[index][2] if pitch and pitch[index][1] else 0
        hz = math.log(hz) if hz > 30 else None
        rows.append((instant, *frame[2:], power, hz))
    if not rows:
        raise ValueError(f"No pitch-synchronous join features for {identifier}.")
    return identifier, rows


def normalize_join_features(destination, norms, identifier):
    raw = destination / f"{identifier}.raw"
    lines = raw.read_text(encoding="ascii").splitlines()
    with (destination / f"{identifier}.coef").open("w", encoding="ascii") as output:
        output.write(f"EST_File Track\nDataType ascii\nNumFrames {len(lines)}\n"
                     f"NumChannels {len(norms)}\nNumAuxChannels 0\nEqualSpace 0\nBreaksPresent true\n"
                     "EST_Header_End\n")
        for row in lines:
            position, *values = row.split()
            normalized = [max(-6, min(6, (float(value) - mean) / scale)) if value != "unvoiced"
                          else -1.0 for value, (mean, scale) in zip(values, norms)]
            # Festival reserves exactly -1 in the F0 channel for unvoiced frames.
            if values[-1] != "unvoiced" and abs(normalized[-1] + 1.0) < 0.000002:
                normalized[-1] = -1.00001
            output.write(f"{position} 1 " + " ".join(f"{value:.6f}" for value in normalized) + "\n")
    raw.unlink()


def build_multisyn(work, aligned, profile):
    from voice import (PREFIX, checkpoint, emit, f0_features, link, load_json, make_model_tree, require_files, tool,
                       unit_features)

    unit_features(aligned)
    files = load_json(aligned / "source.json")["files"]

    def signal():
        f0_features(aligned, files)
        tool(aligned, "multisyn-LPC-and-residual", "sh", "bin/do_build", "parallel", "do_lpc")
        require_files(aligned, files, "lpc/%s.lpc")
        require_files(aligned, files, "lpc/%s.res")

    checkpoint(aligned, "Extracting MultiSyn LPC and residual audio", signal)

    def joins():
        make_model_tree(work, aligned, "clunits")
        link(work, aligned, "lpc")
        destination = work / "join"
        destination.mkdir(exist_ok=True)
        accumulators = None
        coverage = Counter()
        for id_ in files:
            labs = label_segments(aligned / "lab" / (id_ + ".lab"))
            coverage.update((a[0], b[0]) for a, b in zip(labs, labs[1:]))
        for index, (id_, rows) in enumerate(map_tasks(partial(features, aligned), files,
                                                     memory_per_worker=48 * MIB), 1):
            if accumulators is None:
                accumulators = [[0.0, 0.0, 0] for _ in rows[0][1:]]
            with (destination / f"{id_}.raw").open("w", encoding="ascii") as output:
                for row in rows:
                    output.write(" ".join(str(value) if value is not None else "unvoiced" for value in row) + "\n")
                    for total, value in zip(accumulators, row[1:]):
                        if value is not None:
                            total[0] += value
                            total[1] += value * value
                            total[2] += 1
            if index % 20 == 0 or index == len(files):
                emit("Extracting MultiSyn join features", done=index, total=len(files), unit="clips",
                     checkpoint_fraction=0.45 * index / len(files))
        norms = []
        for total, square, count in accumulators:
            mean = total / max(1, count)
            scale = math.sqrt(max(1e-8, square / max(1, count) - mean * mean))
            norms.append((mean, scale))
        normalize = partial(normalize_join_features, destination, norms)
        for index, _ in enumerate(map_tasks(normalize, files, memory_per_worker=48 * MIB), 1):
            if index % 20 == 0 or index == len(files):
                emit("Normalizing MultiSyn join features", done=index, total=len(files), unit="clips",
                     checkpoint_fraction=0.45 + 0.45 * index / len(files))
        definition = "\n".join(scheme_string(id_) for id_ in files)
        (work / "multisyn-list.scm").write_text(f"({definition})\n", encoding="ascii")
        inventory = set(phone for pair in coverage for phone in pair)
        bridges = []
        for left in sorted(inventory):
            for right in sorted(inventory):
                if (left, right) in coverage:
                    continue
                options = [phone for phone in inventory if coverage[(left, phone)] and coverage[(phone, right)]]
                if options:
                    bridge = max(options, key=lambda phone: (phone == "pau", min(coverage[(left, phone)],
                                                                                 coverage[(phone, right)]), phone))
                    bridges.append(f'("{left}_{right}" {bridge})')
        (work / "diphone-bridges.scm").write_text("(" + "\n".join(bridges) + ")\n", encoding="ascii")
        require_files(work, files, "join/%s.coef")
        from voice import record_json
        record_json(work / "diphone-count.json", {"candidates": sum(coverage.values()), "types": len(coverage)})

    checkpoint(work, "Building the MultiSyn diphone inventory and normalized join features", joins)

    def utterances():
        target = work / "multisyn-utts"
        target.mkdir(exist_ok=True)
        script = work / "multisyn-utts.scm"
        script.write_text('''
(define (prepare-diphones id)
  (let ((utt (utt.load nil (format nil "festival/utts/%s.utt" id))) (last 0.0))
    (utt.set_feat utt "fileid" id)
    (mapcar (lambda (item)
      (item.set_feat item "start" last)
      (set! last (item.feat item "end")))
      (utt.relation.items utt 'Segment))
    (utt.save utt (format nil "multisyn-utts/%s.utt" id))))
(mapcar prepare-diphones (car (load "multisyn-list.scm" t)))
''', encoding="ascii")
        tool(work, "multisyn-utterances", "festival", "--heap", "10000000", "-b", script)
        require_files(work, files, "multisyn-utts/%s.utt")

    checkpoint(work, "Saving MultiSyn selection utterances", utterances)


def runtime_scheme(work, profile):
    from voice import PREFIX
    search, beam = PROFILES[profile]
    return ['(set! load-path (cons "/usr/share/festival/multisyn/" load-path))',
            "(require 'multisyn)", f'(load "festvox/{PREFIX}_clunits.scm")',
            f"(set! {PREFIX}::clunits_prompting_stage t)", f"(voice_{PREFIX}_clunits)",
            '(set! fvb_du (make_du_voice (car (load "multisyn-list.scm" t)) '
            "'(\"multisyn-utts/\" \"lpc/\" \"lpc/\" \"join/\" \".utt\" \".res\" \".lpc\" \".coef\") 22050))",
            '(du_voice.setTargetCost fvb_du "flat")', "(du_voice.setJoinCost fvb_du t)",
            "(voice.init fvb_du nil)",
            f"(du_voice.set_ob_pruning_beam fvb_du {search})", f"(du_voice.set_pruning_beam fvb_du {beam})",
            "(du_voice.set_jc_spectral_weight fvb_du 0.65)", "(du_voice.set_jc_f0_weight fvb_du 0.45)",
            "(du_voice.set_jc_power_weight fvb_du 0.6)",
            "(du_voice.setDiphoneBackoff fvb_du '((_ pau)))", "(set! currentMultiSynVoice fvb_du)",
            '(set! fvb_bridges (car (load "diphone-bridges.scm" t)))',
            '''(define (fvb_backoff utt)
                 (mapcar (lambda (item)
                   (let ((next (item.next item)))
                     (if next
                       (let ((diphone (string-append (item.name item) "_" (item.name next))))
                         (let ((bridge (assoc_string diphone fvb_bridges)))
                           (if (and bridge (not (voice.unitAvailable fvb_du diphone)))
                               (item.insert item (list (cadr bridge)
                                  (list (list "end" (item.feat item "end")))) 'after)))))))
                  (utt.relation.items utt 'Segment)) utt)''',
            "(set! MultiSyn_module_hooks (list fvb_backoff))", "(Parameter.set 'Synth_Method 'MultiSyn)"]
