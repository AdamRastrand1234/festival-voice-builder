"""Build a native Festival MultiSyn diphone database from the shared alignment."""

from array import array
from bisect import bisect_left
from collections import Counter
from functools import partial
import math
from pathlib import Path
import subprocess
import tempfile
import wave

from linguistics import scheme_string
from resources import MIB, map_tasks


def load_track(path):
    result = subprocess.run(["ch_track", str(path), "-otype", "est_ascii", "-o", "-"],
                            capture_output=True, check=True, text=True, encoding="ascii")
    _, marker, data = result.stdout.partition("EST_Header_End\n")
    if not marker:
        raise ValueError(f"Invalid EST Track {path.name}.")
    return [tuple(map(float, line.split())) for line in data.splitlines() if line.strip()]


def index_diphones(work, *, prepare):
    """Use Festival's final phone sequence, which can include split pauses."""
    from voice import tool

    # Reindex older voices from the very same utterances used for synthesis,
    # leaving their saved segments and waveforms untouched.
    source = "festival/utts" if prepare else "multisyn-utts"
    with tempfile.TemporaryDirectory(prefix="diphones-", dir=work) as temporary:
        directory = Path(temporary)
        script = directory / "diphones.scm"
        script.write_text(f'''
(set! fvb_index (fopen "{directory.name}/diphones.tsv" "w"))
(set! fvb_prepare {"t" if prepare else "nil"})
(define (prepare-diphones id)
  (let ((utt (utt.load nil (format nil "{source}/%s.utt" id)))
        (last 0.0) (left nil) (middle 0.0))
    (utt.set_feat utt "fileid" id)
    (mapcar (lambda (item)
      (item.set_feat item "start" last)
      (let ((mid (/ (+ last (item.feat item "end")) 2.0)))
        (if left (format fvb_index "%s\\t%s\\t%s\\t%.8f\\t%.8f\\n" id left (item.name item) middle mid))
        (set! middle mid))
      (set! left (item.name item))
      (set! last (item.feat item "end")))
      (utt.relation.items utt 'Segment))
    (if fvb_prepare (utt.save utt (format nil "multisyn-utts/%s.utt" id)))))
(mapcar prepare-diphones (car (load "multisyn-list.scm" t)))
(fclose fvb_index)
''', encoding="ascii")
        tool(work, "multisyn-utterances", "festival", "--heap", "10000000", "-b", script)
        (directory / "diphones.tsv").replace(work / "diphones.tsv")


def diphones(work):
    """Read the exact segment pairs given to the native voice, in clip order."""
    path = work / "diphones.tsv"
    if not path.is_file():
        index_diphones(work, prepare=False)
    with path.open(encoding="ascii") as file:
        for line in file:
            clip, left, right, start, end = line.split("\t")
            yield clip, left, right, float(start), float(end)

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
    from voice import (checkpoint, emit, f0_features, link, load_json, make_model_tree, record_json,
                       require_files, tool, unit_features)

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
        require_files(work, files, "join/%s.coef")

    checkpoint(work, "Building the MultiSyn diphone inventory and normalized join features", joins)

    def utterances():
        (work / "multisyn-utts").mkdir(exist_ok=True)
        index_diphones(work, prepare=True)
        require_files(work, files, "multisyn-utts/%s.utt")
        coverage = Counter((left, right) for _, left, right, _, _ in diphones(work))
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
        record_json(work / "diphone-count.json", {"candidates": sum(coverage.values()), "types": len(coverage)})

    checkpoint(work, "Saving MultiSyn selection utterances and diphone index", utterances)


def runtime_scheme(work, profile):
    from voice import PREFIX
    # MultiSyn enables Viterbi pruning if either beam is positive. Disable
    # both so every matching diphone can participate in the final path.
    return ['(set! load-path (cons "/usr/share/festival/multisyn/" load-path))',
            "(require 'multisyn)", f'(load "festvox/{PREFIX}_clunits.scm")',
            f"(set! {PREFIX}::clunits_prompting_stage t)", f"(voice_{PREFIX}_clunits)",
            '(set! fvb_du (make_du_voice (car (load "multisyn-list.scm" t)) '
            "'(\"multisyn-utts/\" \"lpc/\" \"lpc/\" \"join/\" \".utt\" \".res\" \".lpc\" \".coef\") 22050))",
            '(du_voice.setTargetCost fvb_du "flat")', "(du_voice.setJoinCost fvb_du t)",
            "(voice.init fvb_du nil)",
            "(du_voice.set_ob_pruning_beam fvb_du -1)", "(du_voice.set_pruning_beam fvb_du -1)",
            # Balance spectral and pitch continuity while retaining the
            # target context when all matching diphones can compete.
            "(du_voice.set_jc_spectral_weight fvb_du 0.7)", "(du_voice.set_jc_f0_weight fvb_du 0.7)",
            "(du_voice.set_jc_power_weight fvb_du 0.5)", "(du_voice.set_target_cost_weight fvb_du 1.2)",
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


def render(phrases, run):
    """Count the actual diphones in the selected utterance, after backoff."""
    counts = phrases[0][2].parent / "candidates.txt"
    forms = ["""(set! fvb_max_candidates 0)
(define (fvb-write-multisyn utt path)
  (mapcar (lambda (item)
    (let ((count (voice.numAvailableCandidates fvb_du (item.name item))))
      (if (> count fvb_max_candidates) (set! fvb_max_candidates count))))
    (utt.relation.items utt 'Unit))
  (utt.save.wave utt path 'riff))"""]
    for text, entries, path in phrases:
        forms.extend(entries.values())
        forms.append(f'(fvb-write-multisyn (utt.synth (Utterance Text {scheme_string(text)})) "{path}")')
    forms.append(f'(let ((out (fopen "{counts}" "w"))) (format out "%d" fvb_max_candidates) (fclose out))')
    run(forms)
    return {"max_candidates": int(counts.read_text(encoding="ascii"))}
