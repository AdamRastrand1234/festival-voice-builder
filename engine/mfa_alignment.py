"""Use MFA phone timings in the existing Festival label and utterance formats."""

import math
from pathlib import Path
import re
import shutil
import sys

from voice import (ENVIRONMENT, checkpoint, emit, initialize_alignment, load_json,
                   prompt_batches, record_json, replace, tool)
from resources import MIB, worker_count


def festival_labels(alignment, inventory):
    rows = alignment["tiers"]["phones"]["entries"]
    duration = float(alignment["end"])
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Invalid MFA alignment duration.")
    labels = []
    end = 0.0
    for first, last, phone in rows:
        first, last = float(first), float(last)
        if not (math.isfinite(first) and math.isfinite(last) and -1e-5 <= first < last <= duration + 1e-5):
            raise ValueError("Invalid MFA phone interval.")
        if first < end - 1e-5:
            raise ValueError("Overlapping MFA phone intervals.")
        if first > end + 1e-5:
            labels.append((first, "pau"))
        if phone in {"", "sil", "sp"}:
            phone = "pau"
        elif phone not in inventory:
            raise ValueError(f"Unexpected MFA phone {phone!r}.")
        end = min(last, duration)
        if labels and phone == "pau" and labels[-1][1] == "pau":
            labels[-1] = (end, phone)
        else:
            labels.append((end, phone))
    if duration > end + 1e-5:
        if labels and labels[-1][1] == "pau":
            labels[-1] = (duration, "pau")
        else:
            labels.append((duration, "pau"))
    if not any(phone != "pau" for _, phone in labels):
        raise ValueError("MFA aligned no speech.")
    return labels


def run_mfa(work):
    binary = Path(sys.executable).with_name("mfa")
    if not binary.is_file():
        raise RuntimeError("Run install.bat to install Montreal Forced Aligner in the Festival engine.")
    scratch = work / "mfa-scratch"
    output = work / "mfa-output"
    for directory in (scratch, output):
        if directory.is_dir():
            shutil.rmtree(directory)
    scratch.mkdir()
    config = scratch / "single-voice.yaml"
    source = load_json(work / "source.json")
    clips = len(source["files"])
    # MFA normally permits skipping straight from the first state to the exit.
    # When a phone collapses to a single frame throughout a recording, neither
    # of its halves is usable. Give every non-silence phone three emitting states.
    topology = scratch / "phone-states.yaml"
    topology.write_text("".join(f"{phone}: {{min_states: 3, max_states: 3}}\n"
                                for phone in sorted(source["inventory"].values())), encoding="ascii")
    leaves = min(1000, max(128, 2 * clips))
    monophone_iterations, triphone_iterations = 22, 24
    config.write_text(f"""training:
  - monophone:
      num_iterations: {monophone_iterations}
  - triphone:
      num_iterations: {triphone_iterations}
      num_leaves: {leaves}
      max_gaussians: {5 * leaves}
""", encoding="ascii")

    def report_iteration(trace):
        message = trace.read()
        iterations = re.findall(r"(monophone|triphone) - Iteration (\d+) of \d+", message)
        if "Exporting triphone_ali TextGrids" in message:
            emit("Saving phone alignments", done=monophone_iterations + triphone_iterations,
                 total=monophone_iterations + triphone_iterations, unit="iterations")
        elif iterations:
            model, current = iterations[-1]
            started = int(current) + (monophone_iterations if model == "triphone" else 0)
            emit("Training phone aligner", done=started - 1, total=monophone_iterations + triphone_iterations,
                 unit="iterations")

    tool(work, "MFA phone alignment", binary, "train", work / "mfa-corpus", work / "mfa.dict",
         scratch / "acoustic.zip", "--output_directory", output, "--output_format", "json",
         "--temp_directory", scratch, "--config_path", config, "--topology_path", topology,
         "--num_jobs", str(worker_count(clips, memory_per_worker=160 * MIB)),
         "--single_speaker", "--overwrite", environment={"PATH": f"{binary.parent}:{ENVIRONMENT['PATH']}",
                                     "MFA_ROOT_DIR": str(scratch), "OPENBLAS_NUM_THREADS": "1",
                                     "OMP_NUM_THREADS": "1"}, observe=report_iteration)
    shutil.rmtree(scratch)


def import_labels(work):
    source_path = work / "source.json"
    source = load_json(source_path)
    inventory = set(source["inventory"].values())
    paths = {path.stem: path for path in (work / "mfa-output").rglob("*.json")}
    retained, missing, aligned_phones = [], [], set()
    for identifier in source["files"]:
        try:
            labels = festival_labels(load_json(paths[identifier]), inventory)
        except (KeyError, ValueError) as error:
            missing.append(f"{identifier} ({error})")
            continue
        path = work / "lab" / (identifier + ".lab")
        path.write_text("#\n" + "".join(f"{end:.6f} 100 {phone}\n" for end, phone in labels), encoding="ascii")
        # The original ClusterGen/HTS models expect state intervals within each
        # phone. MFA supplies boundaries for phones, so subdivide those intervals.
        start = 0.0
        states = ["#\n"]
        for end, phone in labels:
            numbers = (5,) if phone == "pau" else (1, 2, 3)
            for position, state in enumerate(numbers, 1):
                boundary = start + (end - start) * position / len(numbers)
                states.append(f"{boundary:.6f} 125 {state} {phone}\n")
            start = end
        path.with_suffix(".sl").write_text("".join(states), encoding="ascii")
        retained.append(identifier)
        aligned_phones.update(phone for _, phone in labels)
    if len(retained) < 15 or len(aligned_phones - {"pau"}) < 15:
        raise ValueError(f"MFA aligned too little usable speech. Missing clips include: {', '.join(missing[:5])}")
    if missing:
        emit("Skipping clips without usable MFA phone timings", aligned=len(retained), skipped=len(missing),
             examples=missing[:5])
        prompts = work / "etc/txt.done.data"
        keep = set(retained)
        staging = prompts.with_suffix(".part")
        staging.write_text("".join(line for line in prompts.read_text(encoding="ascii").splitlines(keepends=True)
                                   if line.split()[1] in keep), encoding="ascii")
        staging.replace(prompts)
    source["files"] = retained
    (work / "etc/statenames").write_text("pau pau_5\n" + "".join(
        f"{phone} {phone}_1 {phone}_2 {phone}_3\n" for phone in sorted(inventory)
    ), encoding="ascii")
    record_json(source_path, source)


def build_utterances(work, files, heap):
    # Festival predicts a trailing silence even when the recording ends in
    # speech. FestVox normally stops merging as soon as the last MFA label
    # is consumed, leaving the predicted pause with an unrelated end time.
    script = work / "festvox/build_clunits.scm"
    original = "(while (and segments actual-segments)\n      (cond"
    aligned = """(while (and segments
                (or actual-segments (string-equal (item.name (car segments)) silence)))
      (cond
       ((not actual-segments)
        (item.delete (car segments))
        (set! segments (cdr segments)))"""
    if aligned not in script.read_text(encoding="utf-8"):
        replace(script, original, aligned)
    prompt_batches(work, "build_utts", files, "festival/utts/%s.utt", heap)


def align_mfa(work, manifest, wav_directory, language):
    work.mkdir(parents=True, exist_ok=True)
    checkpoint(work, "Preparing shared Festival pronunciation data",
               lambda: initialize_alignment(work, manifest, wav_directory, language))
    checkpoint(work, "Training and aligning phones with Montreal Forced Aligner", lambda: run_mfa(work))
    checkpoint(work, "Importing Montreal Forced Aligner phone timings", lambda: import_labels(work))
    files = load_json(work / "source.json")["files"]
    heap = max(4000000, min(len(files) * 9500, 36000000))
    checkpoint(work, "Generating Festival phone and syllable sequences",
               lambda: prompt_batches(work, "build_prompts", files, "prompt-utt/%s.utt", heap))
    checkpoint(work, "Saving aligned Festival utterances", lambda: build_utterances(work, files, heap))
