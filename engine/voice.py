"""Build and validate voices using Festival, FestVox and Edinburgh Speech Tools."""

import argparse
from array import array
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import wave

from linguistics import Pronouncer, encode, lexicon, phone_id, phoneset, scheme_string

BASE = Path(os.environ.get("FVB_ENGINE_DATA", "/var/lib/fvb"))
FESTVOX = Path("/opt/fvb/festvox")
EHMM = FESTVOX / "src/ehmm/bin/do_ehmm"
PREFIX = "fvb_custom_recorded"
RATE = 22050
VOICE_ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,89}\Z")
CLUNIT_PROFILES = {"basic": 48, "standard": 30, "high": 20, "maximum": 12}
CLUSTER_PROFILES = {"basic": (100, 320, 3), "standard": (55, 220, 5),
                    "high": (30, 150, 8), "maximum": (15, 105, 12)}
VERIFY_TEXT = {"sv": "Det är dags att börja. Här kommer en ny mening att lyssna på.",
               "en": "It is time to begin. Here is a new sentence to listen to."}
ENVIRONMENT = {**os.environ, "ESTDIR": "/opt/fvb/est", "FESTVOXDIR": str(FESTVOX),
               "PATH": "/opt/fvb/est/bin:/usr/bin:/bin", "LC_ALL": "C.UTF-8"}
TRAINING_PROGRESS = ContextVar("training_progress", default=None)


class TrainingProgress:
    def __init__(self, total):
        self.total = total
        self.completed = 0
        self.in_checkpoint = False
        self.fraction = 0

    def percent(self, done, total):
        if self.in_checkpoint and total and done is not None:
            # Checkpoints can report several batches. Leave room for saving
            # and validating the checkpoint before crediting its completion.
            self.fraction = max(self.fraction, min(0.9, done / total))
        return 100 * (self.completed + self.fraction) / self.total

    def advance(self):
        self.completed += 1
        self.fraction = 0


def emit(stage, **fields):
    training = TRAINING_PROGRESS.get()
    if training is not None and "percent" not in fields:
        fields["percent"] = training.percent(fields.get("done"), fields.get("total"))
    print(json.dumps({"stage": stage, **fields}, ensure_ascii=True), flush=True)


def record_json(path, value):
    temp = path.with_suffix(path.suffix + ".part")
    temp.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    temp.replace(path)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def append(path, text):
    with path.open("a", encoding="utf-8") as file:
        file.write("\n" + text + "\n")


def replace(path, before, after):
    text = path.read_text(encoding="utf-8")
    if before not in text:
        raise RuntimeError(f"Unsupported FestVox version: expected {before!r} in {path.name}.")
    path.write_text(text.replace(before, after), encoding="utf-8")


def tool(work, name, *args, data=None, heap=4000000, workers=None):
    log_dir = work / ".logs"
    log_dir.mkdir(exist_ok=True)
    environment = {**ENVIRONMENT, "SIODHEAPSIZE": str(heap)}
    if workers is not None:
        environment["FESTVOX_NUM_CPUS"] = str(workers)
    output = log_dir / f"{name}.txt"
    began = time.monotonic()
    with output.open("wb") as log:
        result = subprocess.run(args, cwd=work, input=data, stderr=subprocess.STDOUT,
                                stdout=log, env=environment)
    with output.open("rb") as log:
        log.seek(max(0, output.stat().st_size - 32768))
        tail = log.read().decode("utf-8", errors="replace")
    if re.search(r"^\s*Killed\s*$|:\s+\d+\s+Killed\s{2,}", tail, re.M):
        raise RuntimeError(f"{name} was stopped by the Linux engine. Free memory and resume from the last checkpoint.")
    if result.returncode or re.search(r"SIOD ERROR|festival: fatal|Segmentation fault", tail, re.I):
        raise RuntimeError(f"{name} failed ({result.returncode}):\n{tail[-3500:]}")
    emit(name, seconds=round(time.monotonic() - began, 3))


def require_files(work, relative, prefix=None):
    if prefix is None:
        missing = [file for file in relative if not (work / file).is_file() or not (work / file).stat().st_size]
    else:
        missing = [item for item in relative if not (work / (prefix % item)).is_file()
                   or not (work / (prefix % item)).stat().st_size]
    if missing:
        raise RuntimeError(f"{len(missing)} required files are missing in {work.name}: {', '.join(missing[:8])}")


def source_entries(manifest):
    with manifest.open(encoding="utf-8") as handle:
        for line in handle:
            item = json.loads(line)
            identifier = item["id"]
            if not VOICE_ID.fullmatch(identifier):
                raise ValueError(f"Invalid prepared clip identifier {identifier!r}.")
            yield item


def initialize_alignment(work, manifest, wav_directory, language):
    work.mkdir(parents=True, exist_ok=True)
    if not (work / "bin/do_clustergen").exists():
        tool(work, "set-up-festvox", FESTVOX / "src/clustergen/setup_cg", "fvb", "custom", "recorded",
             data=b"y\n")
    require_files(work, ["festvox/build_clunits.scm", "bin/do_clustergen"])
    files = []
    identifiers = set()
    inventory = {}
    entries = {}
    prompts = []
    lookup = Pronouncer(language)
    for item in source_entries(manifest):
        name = item["id"]
        text, current, phones = encode(item["text"], lookup)
        if not current:
            continue
        if name in identifiers:
            raise ValueError(f"Duplicate prepared clip {name}.")
        original = wav_directory / (name + ".wav")
        target = work / "wav" / original.name
        if not target.is_file() or target.stat().st_size != original.stat().st_size:
            temporary = target.with_suffix(".part")
            with original.open("rb") as reader, temporary.open("wb") as writer:
                shutil.copyfileobj(reader, writer, length=256 * 1024)
            temporary.replace(target)
        entries.update(current)
        inventory.update({phone: phone_id(phone) for phone in phones})
        prompts.append(f'( {name} {scheme_string(text)} )')
        files.append(name)
        identifiers.add(name)
        if len(files) % 500 == 0:
            emit("Copying prepared WAV clips into the Festival store", done=len(files))
    if len(files) < 15 or len(inventory) < 15:
        raise ValueError("Training needs at least 15 speech clips and a usable pronunciation inventory.")
    (work / "etc/txt.done.data").write_text("\n".join(prompts) + "\n", encoding="ascii")
    (work / f"festvox/{PREFIX}_phoneset.scm").write_text(phoneset(PREFIX, inventory), encoding="ascii")
    (work / f"festvox/{PREFIX}_lexicon.scm").write_text(lexicon(PREFIX), encoding="ascii")
    (work / "festvox/recorded-lexicon.scm").write_text("\n".join(entries.values()) + "\n", encoding="ascii")
    build = work / "festvox/build_clunits.scm"
    bootstrap = f"""(define (voice_kal_diphone_custom)
      (set! {PREFIX}::clunits_prompting_stage t)
      (voice_{PREFIX}_clunits)
      (Parameter.set 'Synth_Method 'None))"""
    if "(define (voice_kal_diphone_custom)" not in build.read_text(encoding="utf-8"):
        append(build, bootstrap)
    define_rate = work / "festvox/clustergen.scm"
    settings = define_rate.read_text(encoding="utf-8")
    settings = re.sub(r"\((set!|defvar) framerate (?:16000|22050)\)",
                      lambda match: f"({match[1]} framerate {RATE})", settings)
    define_rate.write_text(settings, encoding="utf-8")
    (work / "etc/silence").write_text("pau\n", encoding="ascii")
    record_json(work / "source.json", {"language": language, "inventory": inventory, "files": files})
    return files


def checkpoint(work, step, operation, *, already_done=False):
    path = work / f".done-{step}"
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        training = TRAINING_PROGRESS.get()
        outer = training is not None and not training.in_checkpoint
        if not (already_done or path.exists()):
            emit(step)
            if outer:
                training.in_checkpoint = True
            try:
                operation()
                path.touch()
            finally:
                if outer:
                    training.in_checkpoint = False
        if outer:
            training.advance()
            emit(step)


def prompt_batches(work, operation, files, destination, heap):
    prompts = work / "etc/txt.done.data"
    if len(files) <= 1200:
        tool(work, operation, "sh", "bin/do_build", operation, heap=heap)
        require_files(work, files, destination)
        return
    with prompts.open(encoding="ascii") as source:
        for offset in range(0, len(files), 1200):
            batch = files[offset:offset + 1200]
            name = f"etc/{operation}-{offset // 1200 + 1}.data"
            with (work / name).open("w", encoding="ascii") as target:
                target.writelines(next(source) for _ in batch)
            checkpoint(work, f"{operation} batch {offset // 1200 + 1}",
                       lambda: tool(work, operation + "-" + str(offset), "sh", "bin/do_build", operation,
                                    name, heap=14000000))
            require_files(work, batch, destination)
            emit("Saving Festival utterances", done=offset + len(batch), total=len(files), step=operation)


def train_ehmm(work, files):
    if len(files) <= 1600:
        tool(work, "EHMM", "sh", EHMM, "bw")
        return
    sequences = work / "ehmm/etc/txt.phseq.data.int"
    selected = set()
    phones = set()
    with sequences.open(encoding="ascii") as source:
        actual = int(next(source))
        for index, line in enumerate(source):
            present = set(line.split()[2:])
            if not present.issubset(phones):
                selected.add(index)
                phones.update(present)
    selected.update((index * actual) // 1600 for index in range(1600))
    sample = work / "ehmm/etc/alignment-training.int"
    with sequences.open(encoding="ascii") as source, sample.open("w", encoding="ascii") as target:
        next(source)
        target.write(f"{len(selected)}\n")
        target.writelines(line for index, line in enumerate(source) if index in selected)
    nproc = subprocess.check_output(["./bin/find_num_available_cpu"], cwd=work, text=True, env=ENVIRONMENT).strip()
    emit("Fitting the shared phone aligner on a representative, phone-complete subset",
         training_clips=len(selected), decode_clips=actual)
    tool(work, "EHMM-large-corpus", EHMM.with_name("ehmm"), "ehmm/etc/ph_list.int",
         "ehmm/etc/alignment-training.int", "1", "0", "ehmm/binfeat", "scaledft",
         "ehmm/mod", "0", "0", "0", "30", nproc)


def extract_ehmm(work, files):
    if len(files) <= 1600:
        tool(work, "acoustic-features-for-alignment", "sh", EHMM, "feats")
        return
    with (work / "ehmm/etc/mywavelist").open(encoding="ascii") as names:
        next(names)
        identifiers = [line.strip() for line in names if line.strip()]
    if len(identifiers) != len(files) or not all(VOICE_ID.fullmatch(item) for item in identifiers):
        raise ValueError("The Festival pronunciation and waveform inventories do not match.")
    (work / "ehmm/binfeat").mkdir(exist_ok=True)
    ncpu = int(subprocess.check_output(["./bin/find_num_available_cpu"], cwd=work, text=True, env=ENVIRONMENT).strip())
    stages = max(1, ncpu)
    batch_size = stages * 32

    def extract_batch(batch, sequence):
        def part(slot):
            part_names = batch[slot::stages]
            if not part_names:
                return
            listing = f"ehmm/etc/waves-{sequence}-{slot}"
            (work / listing).write_text(f"NoOfFiles: {len(part_names)}\n" + "\n".join(part_names) + "\n",
                                        encoding="ascii")
            tool(work, f"feature-extraction-{slot}", EHMM.with_name("FeatureExtraction"),
                 "ehmm/etc/mysp_settings", listing)
            for name in part_names:
                command = [str(EHMM.with_name("ConvertFeatsFileToBinaryFormat")),
                           f"ehmm/feat/{name}.mfcc", f"ehmm/binfeat/{name}.ft"]
                result = subprocess.run(command, cwd=work, capture_output=True, env=ENVIRONMENT)
                if result.returncode:
                    raise ValueError(f"Could not convert acoustic features for {name}: "
                                     + (result.stderr or result.stdout).decode(errors="replace")[-600:])
                for suffix in (".mfcc", ".txt"):
                    (work / "ehmm/feat" / (name + suffix)).unlink(missing_ok=True)

        with ThreadPoolExecutor(max_workers=stages) as pool:
            list(pool.map(part, range(stages)))
        require_files(work, batch, "ehmm/binfeat/%s.ft")

    for offset in range(0, len(identifiers), batch_size):
        batch = identifiers[offset:offset + batch_size]
        sequence = offset // batch_size + 1
        checkpoint(work, f"Preparing alignment batch {sequence}", lambda: extract_batch(batch, sequence))
        emit("Extracting acoustic features in bounded batches", done=offset + len(batch), total=len(identifiers))
    tool(work, "scale-acoustic-features", EHMM.with_name("ScaleBinaryFeats"), "ehmm/etc/mywavelist", "4", str(stages))
    require_files(work, identifiers, "ehmm/binfeat/%s.scaledft")
    tool(work, "encode-phone-sequences", "perl", EHMM.with_name("seqproc.pl"),
         "ehmm/etc/txt.phseq.data", "ehmm/etc/ph_list", "2", "2", "13")


def align(work, manifest, wav_directory, language):
    work.mkdir(parents=True, exist_ok=True)
    checkpoint(work, "Preparing shared Festival pronunciation data",
               lambda: initialize_alignment(work, manifest, wav_directory, language))
    files = load_json(work / "source.json")["files"]
    heap = max(4000000, min(len(files) * 9500, 36000000))

    def prompts():
        prompt_batches(work, "build_prompts", files, "prompt-utt/%s.utt", heap)

    def label():
        tool(work, "prepare-labeler", "sh", EHMM, "setup")
        tool(work, "extract-phone-sequences", "sh", EHMM, "phseq")
        require_files(work, ["ehmm/etc/txt.phseq.data", "ehmm/etc/ph_list"])

    def extract():
        extract_ehmm(work, files)
        require_files(work, ["ehmm/etc/ph_list.int", "ehmm/etc/txt.phseq.data.int"])

    def decode():
        tool(work, "decode-alignment", "sh", EHMM, "align")
        tool(work, "standardize-state-labels", "sh", EHMM, "standardize_statenames")
        require_files(work, files, "lab/%s.lab")

    def utterances():
        prompt_batches(work, "build_utts", files, "festival/utts/%s.utt", heap)

    def cleanup():
        for scratch in ("ehmm/feat", "ehmm/binfeat"):
            directory = work / scratch
            if directory.is_dir():
                shutil.rmtree(directory)

    checkpoint(work, "Generating phone and syllable sequences", prompts)
    checkpoint(work, "Preparing forced alignment", label)
    checkpoint(work, "Extracting alignment features", extract)
    checkpoint(work, "Training the EHMM alignment model", lambda: train_ehmm(work, files))
    checkpoint(work, "Aligning phones to the recorded signal", decode)
    checkpoint(work, "Saving aligned utterances", utterances)
    checkpoint(work, "Releasing temporary EHMM feature files", cleanup)


def pitch_features(work):
    files = load_json(work / "source.json")["files"]

    def pitch():
        tool(work, "pitchmarks", "sh", "bin/do_build", "parallel", "do_pm")
        require_files(work, files, "pm/%s.pm")

    checkpoint(work, "Extracting pitchmarks from the recordings", pitch,
               already_done=(work / ".done-Extracting pitchmarks and unit-selection features").is_file())


def unit_features(work):
    files = load_json(work / "source.json")["files"]
    pitch_features(work)

    def features():
        tool(work, "mel-cepstra-for-joins", "sh", "bin/do_build", "parallel", "do_mcep")
        require_files(work, files, "mcep/%s.mcep")

    checkpoint(work, "Extracting pitchmarks and unit-selection features", features)


def matching_acoustic_inputs(work, files):
    """Share combined tracks only when all of Festival's inputs match exactly."""
    representatives = {}
    duplicates = {}
    inputs = (("wav", "wav"), ("lab", "lab"), ("f0", "f0"), ("v", "v"))
    for identifier in files:
        signature = []
        for directory, extension in inputs:
            path = work / directory / f"{identifier}.{extension}"
            with path.open("rb") as file:
                signature.append(hashlib.file_digest(file, "sha256").digest())
        representative = representatives.setdefault(tuple(signature), identifier)
        if representative != identifier:
            duplicates[identifier] = representative
    return list(representatives.values()), duplicates


def cg_features(aligned):
    files = load_json(aligned / "source.json")["files"]
    work = aligned / "cluster-features-22050"
    work.mkdir(exist_ok=True)
    pitch_features(aligned)

    def features():
        for directory in ("bin", "etc", "festvox"):
            shutil.copytree(aligned / directory, work / directory, dirs_exist_ok=True)
        for directory in ("f0", "pm_unfilled"):
            (work / directory).mkdir(exist_ok=True)
        for directory in ("wav", "lab", "pm", "festival/utts", "ehmm"):
            link(work, aligned, directory)
        script = work / "bin/do_clustergen"
        replace(script, "analysis -nmsg -mcep", "analysis -fftl 1024 -nmsg -mcep")
        for step in ("generate_statenames", "generate_filters"):
            tool(work, step, "sh", "bin/do_clustergen", step)
        steps = ("f0", "mcep", "voicing", "combine_coeffs_v")
        if len(files) <= 1600:
            for step in steps:
                tool(work, step, "sh", "bin/do_clustergen", "parallel", step)
        else:
            for step in ("f0", "voicing"):
                checkpoint(work, f"Preparing the corpus-wide {step} track",
                           lambda: tool(work, step, "sh", "bin/do_clustergen", "parallel", step))
            emit("Comparing the WAV, alignment, F0 and voicing inputs")
            selected, duplicates = matching_acoustic_inputs(work, files)
            if duplicates:
                emit("Reusing acoustic tracks for identical inputs", unique_clips=len(selected),
                     repeated_clips=len(duplicates))

            def batch_features(batch, prompt):
                for step in ("mcep", "combine_coeffs_v"):
                    tool(work, step, "sh", "bin/do_clustergen", "parallel", step, prompt)
                require_files(work, batch, "ccoefs/%s.mcep")
                for identifier in batch:
                    (work / "mcep_deltas" / (identifier + ".mcep")).unlink(missing_ok=True)

            with (work / "etc/txt.done.data").open(encoding="ascii") as prompts:
                lines = {line.split(maxsplit=2)[1]: line for line in prompts if line.strip()}
            for offset in range(0, len(selected), 1200):
                batch = selected[offset:offset + 1200]
                name = f"etc/cluster-inputs-{offset // 1200 + 1}.data"
                (work / name).write_text("".join(lines[id_] for id_ in batch), encoding="ascii")
                checkpoint(work, f"Extracting ClusterGen input batch {offset // 1200 + 1}",
                           lambda: batch_features(batch, name))
                emit("Saving the acoustic observations", done=offset + len(batch), total=len(selected))
            for duplicate, representative in duplicates.items():
                track = work / "ccoefs" / f"{duplicate}.mcep"
                original = work / "ccoefs" / f"{representative}.mcep"
                if track.is_file() and track.samefile(original):
                    continue
                staged = track.with_suffix(".link")
                staged.unlink(missing_ok=True)
                os.link(original, staged)
                staged.replace(track)
        require_files(work, files, "ccoefs/%s.mcep")
        for id_ in files:
            track = work / "ccoefs" / (id_ + ".mcep")
            with track.open("rb") as file:
                header = file.read(4096).split(b"EST_Header_End", 1)[0]
            if not re.search(rb"^NumChannels\s+52\r?$", header, re.M):
                raise ValueError(f"ClusterGen expects F0, 50 cepstral features and voicing for {id_}.")

    checkpoint(work, "Extracting and validating ClusterGen acoustic features", features)
    return work


def make_model_tree(work, aligned, method, acoustics=None):
    work.mkdir(parents=True, exist_ok=True)
    for directory in ("bin", "etc", "festvox"):
        shutil.copytree((acoustics or aligned) / directory, work / directory, dirs_exist_ok=True)
    for relative in ("wav", "lab", "prompt-utt", "festival/utts", "ehmm"):
        link(work, aligned, relative)
    for relative in ("festival/clunits", "festival/dur"):
        if (aligned / relative).is_dir():
            shutil.copytree(aligned / relative, work / relative, dirs_exist_ok=True)
    for relative in ("festival/feats", "festival/disttabs", "festival/trees", "festival/coeffs",
                     "festival/utts_hmm", "festival/cg", "test", "tmpdir", "versions"):
        (work / relative).mkdir(parents=True, exist_ok=True)
    if method == "clunits":
        for directory in ("pm", "mcep"):
            link(work, aligned, directory)
    else:
        for directory in ("f0", "ccoefs", "mcep", "mcep_static", "v"):
            if acoustics and (acoustics / directory).exists():
                link(work, acoustics, directory)


def link(work, source, relative):
    link_path = work / relative
    link_path.parent.mkdir(parents=True, exist_ok=True)
    if not link_path.is_symlink():
        link_path.symlink_to(source / relative, target_is_directory=True)


def build_clunits(work, aligned, profile):
    unit_features(aligned)

    def train():
        make_model_tree(work, aligned, "clunits")
        script = work / "festvox/build_clunits.scm"
        replace(script, "(wagon_cluster_size 20)", f"(wagon_cluster_size {CLUNIT_PROFILES[profile]})")
        tool(work, "train-CLUNITS-CARTs", "sh", "bin/do_build", "build_clunits", heap=14000000)
        require_files(work, [f"festival/clunits/{PREFIX}.catalogue", f"festival/trees/{PREFIX}.tree"])

    checkpoint(work, "Building the CLUNITS catalogue and selection trees", train)


def cluster_worker_count(heap):
    with open("/proc/meminfo", encoding="ascii") as statistics:
        available = next(int(line.split()[1]) * 1024 for line in statistics if line.startswith("MemAvailable:"))
    # Each worker allocates its own SIOD heap. Leave space for the parent and Linux.
    worker_memory = heap * 64 + 64 * 1024**2
    headroom = worker_memory + 256 * 1024**2
    return max(1, min(len(os.sched_getaffinity(0)), (available - headroom) // worker_memory))


def build_cg(work, aligned, method, profile):
    acoustics = cg_features(aligned)
    spectral, f0, number = CLUSTER_PROFILES[profile]

    def initialize():
        make_model_tree(work, aligned, method, acoustics)
        settings = work / "festvox/clustergen.scm"
        replace(settings, "(set! cg:mcep_clustersize 50)", f"(set! cg:mcep_clustersize {spectral})")
        replace(settings, "(set! cg:f0_clustersize 200)", f"(set! cg:f0_clustersize {f0})")

    def train():
        for dirname in ("coeffs", "utts_hmm"):
            (work / "festival" / dirname).mkdir(exist_ok=True)
        (work / "versions").mkdir(exist_ok=True)
        backend = work / f"festvox/{PREFIX}_cg.scm"
        front_end = f'(load "festvox/{PREFIX}_clunits.scm") (set! {PREFIX}::clunits_prompting_stage t)'
        if front_end in backend.read_text(encoding="utf-8"):
            replace(backend, front_end, f"(set! {PREFIX}::clunits_prompting_stage t)")
        if "(voice_kal_diphone)" in backend.read_text(encoding="utf-8"):
            replace(backend, "(voice_kal_diphone)",
                    f'(begin (set! {PREFIX}::clunits_prompting_stage t) (voice_{PREFIX}_clunits) '
                    "(Parameter.set 'Synth_Method 'None))")
        if method == "cluster-rf":
            settings = work / "festvox/clustergen.scm"
            text = settings.read_text(encoding="utf-8")
            if "(set! cg:rfs nil)" in text:
                replace(settings, "(set! cg:rfs nil)", f"(set! cg:rfs {number})")
            random_forest_scripts(work, number)
        heap = 14000000
        workers = cluster_worker_count(heap)
        emit("Fitting ClusterGen with available memory", workers=workers)
        tool(work, "fit-acoustic-trees", "sh", "bin/do_clustergen", "parallel", "cluster", heap=heap, workers=workers)
        if method == "cluster-rf":
            tool(work, "package-random-forest", "sh", "bin/build_rfs", "rf_post_build", heap=heap, workers=workers)
            for index in range(1, number + 1):
                require_files(work, [f"rf_models/trees_{index:02d}/{PREFIX}_mcep.tree",
                                     f"rf_models/trees_{index:02d}/{PREFIX}_mcep.params",
                                     f"rf_models/trees_{index:02d}/{PREFIX}_f0.tree"])
            for file in ("mlist", "mlistf0"):
                (work / "rf_models" / file).write_text(" ".join(str(i) for i in range(1, number + 1)) + "\n",
                                                       encoding="ascii")
        else:
            require_files(work, [f"festival/trees/{PREFIX}_mcep.tree", f"festival/trees/{PREFIX}_mcep.params",
                                 f"festival/trees/{PREFIX}_f0.tree"])

    def duration():
        backup = f"festvox/{PREFIX}_durdata_cg.scm"
        shutil.copyfile(aligned / backup, work / backup)
        tool(work, "fit-duration-model", "sh", "bin/do_clustergen", "dur", heap=10000000)
        require_files(work, [backup, "festival/dur/tree/dur.S25.tree"])

    checkpoint(work, "Preparing ClusterGen variant", initialize)
    checkpoint(work, "Training acoustic model", train)
    checkpoint(work, "Training the duration model", duration)


def random_forest_scripts(work, number):
    for executable in ("wagon_rf", "wagon_rf_f0"):
        target = work / "bin" / executable
        source = FESTVOX / "src/clustergen" / executable
        text = source.read_text(encoding="utf-8")
        text = re.sub(r"(?m)^Ntimes=20\s*$", f"# Festival Voice Builder: profile-specific forest size.\nNtimes={number}\n", text)
        rotate_seed = '''   # Festival Voice Builder: keep every per-tree seed positive and nonempty.
   printf '%s\\n' "$(( (SSEED * 73 + 2531) % 9973 + 2 ))" > "$WD/seed"

   awk -v seed="$SSEED" 'BEGIN {srand(seed)} {examples[NR]=$0}
       END {for (i=0; i<NR; i++) print examples[1+int(rand()*NR)]}' "$WD/data" > "$WD/bootstrap.data"
'''
        text, changes = re.subn(r"(?m)^[ \t]*echo \$SSEED \|\n[ \t]*awk '[\s\S]*?print n}' >\$WD/seed",
                                lambda _match: rotate_seed, text, count=1)
        if changes != 1:
            raise RuntimeError(f"Unsupported FestVox bootstrap script {executable}.")
        text = text.replace("$WGN_data $WD/data $WGN_test $WD/data",
                            "$WGN_data $WD/bootstrap.data $WGN_test $WD/data")
        target.write_text(text, encoding="utf-8")


def voice_settings(work, method, profile):
    if method == "clunits":
        return [f"(load \"festvox/{PREFIX}_clunits.scm\")", f"(voice_{PREFIX}_clunits)"]
    if method in {"cluster", "cluster-rf"}:
        return [f"(load \"festvox/{PREFIX}_cg.scm\")", f"(voice_{PREFIX}_cg)"]
    if method == "multisyn":
        from multisyn import runtime_scheme
        return runtime_scheme(work, profile)
    raise ValueError(f"No usable training or synthesis backend for {method}.")


def chunks(text):
    for paragraph in text.splitlines():
        paragraph = " ".join(paragraph.strip().split())
        for part in re.split(r"(?<=[.!?…])\s+", paragraph):
            words = part.split()
            for start in range(0, len(words), 34):
                yield " ".join(words[start:start + 34])


def synthesize(work, method, profile, text, destination, language, inventory):
    if method == "hybrid":
        from hybrid import speak_hybrid
        return speak_hybrid(work, profile, text, destination, language, inventory)
    if method == "hts":
        from hts_voice import speak_hts
        return speak_hts(work, profile, text, destination, language, inventory)
    start = time.monotonic()
    voice = voice_settings(work, method, profile)
    lookup = Pronouncer(language)
    with tempfile.TemporaryDirectory(prefix="talk-", dir=work) as temporary:
        temporary = Path(temporary)
        paths = []
        script = list(voice)
        for phrase in chunks(text):
            encoded, entries, _ = encode(phrase, lookup, inventory)
            if not entries:
                continue
            path = temporary / f"{len(paths):05d}.wav"
            paths.append(path)
            script.extend(entries.values())
            script.append(f"(utt.save.wave (utt.synth (Utterance Text {scheme_string(encoded)})) "
                          f"{scheme_string(str(path))} 'riff)")
        if not paths:
            raise ValueError("Enter text with at least one pronounceable word.")
        code = temporary / "speak.scm"
        code.write_text("\n".join(script) + "\n", encoding="ascii")
        tool(work, f"synthesize-{temporary.name}", "festival", "--heap", "14000000", "-b", code)
        temporary_wav = temporary / "combined.wav"
        with wave.open(str(temporary_wav), "wb") as writer:
            writer.setparams((1, 2, RATE, 0, 'NONE', 'not compressed'))
            for index, path in enumerate(paths):
                with wave.open(str(path), "rb") as reader:
                    if reader.getnchannels() != 1 or reader.getsampwidth() != 2 or reader.getframerate() != RATE:
                        converted = path.with_name(path.stem + "-converted.wav")
                        subprocess.run(["sox", str(path), "-r", str(RATE), "-c", "1", "-b", "16",
                                        "-e", "signed-integer", str(converted)], check=True)
                        with wave.open(str(converted), "rb") as normalized:
                            writer.writeframes(normalized.readframes(normalized.getnframes()))
                    else:
                        writer.writeframes(reader.readframes(reader.getnframes()))
                if index + 1 < len(paths):
                    writer.writeframes(b"\0" * (RATE // 12 * 2))
        metrics = check_wave(temporary_wav)
        destination.parent.mkdir(exist_ok=True, parents=True)
        staged = destination.with_suffix(".part")
        shutil.copyfile(temporary_wav, staged)
        staged.replace(destination)
    return {**metrics, "elapsed": round(time.monotonic() - start, 3), "sentences": len(paths)}


def check_wave(path, minimum_frames=RATE // 4):
    with wave.open(str(path), "rb") as file:
        if (file.getframerate(), file.getnchannels(), file.getsampwidth()) != (RATE, 1, 2):
            raise ValueError("The synthesizer did not produce 22050 Hz mono PCM16.")
        frames = file.getnframes()
        voiced = 0
        peak = 0
        energy = 0
        while data := file.readframes(RATE):
            samples = array("h", data)
            if sys.byteorder != "little":
                samples.byteswap()
            peak = max(peak, max(map(abs, samples)))
            voiced += sum(abs(sample) > 150 for sample in samples)
            energy += sum(sample * sample for sample in samples)
    if frames < minimum_frames or voiced < min(RATE // 10, max(1, frames // 40)):
        raise RuntimeError("The synthesized WAV is empty, silent or too short.")
    return {"seconds": round(frames / RATE, 4), "peak": peak,
            "rms_dbfs": round(20 * math.log10(math.sqrt(energy / frames) / 32768), 2)}


def project_address(identifier):
    if not VOICE_ID.fullmatch(identifier):
        raise ValueError("Invalid internal project identifier.")
    return BASE / "voices" / identifier


def train(args):
    # Eight shared alignment checkpoints, method-specific checkpoints,
    # and final speech validation. Count cached checkpoints when resuming.
    method_steps = {"clunits": 3, "cluster": 5, "cluster-rf": 5, "multisyn": 5, "hybrid": 4, "hts": 2}
    if args.method not in method_steps:
        raise ValueError("This training method is blocked.")
    training = TrainingProgress(8 + bool(args.alignment) + method_steps[args.method] + 1)
    token = TRAINING_PROGRESS.set(training)
    try:
        train_variant(args, training)
    finally:
        TRAINING_PROGRESS.reset(token)


def train_variant(args, training):
    address = project_address(args.voice)
    aligned = address / "alignment"
    work = variant_address(address, args.method, args.profile, args.generation)
    work.mkdir(parents=True, exist_ok=True)
    align(aligned, args.clips, args.wavs, args.language)
    if args.alignment:
        emit("Saving phone alignment timestamps")
        export_alignment(aligned, args.alignment)
        training.advance()
    if args.method == "clunits":
        build_clunits(work, aligned, args.profile)
    elif args.method in {"cluster", "cluster-rf"}:
        build_cg(work, aligned, args.method, args.profile)
    elif args.method == "multisyn":
        from multisyn import build_multisyn
        build_multisyn(work, aligned, args.profile)
    elif args.method == "hybrid":
        from hybrid import build_hybrid
        build_hybrid(work, aligned, args.profile)
    elif args.method == "hts":
        from hts_voice import build_hts
        build_hts(work, aligned, args.profile)
    source = load_json(aligned / "source.json")
    sentence = args.check_text or VERIFY_TEXT.get(args.language)
    if not sentence:
        raise ValueError("This language requires a new validation sentence in the target language.")
    emit("Validating speech from new text")
    metrics = synthesize(work, args.method, args.profile, sentence, work / "verified.wav", args.language,
                         source["inventory"])
    if args.proof:
        shutil.copyfile(work / "verified.wav", args.proof)
    record_json(work / "model.json", {"method": args.method, "profile": args.profile,
                "language": args.language, "metrics": metrics, "clips": len(source["files"])})
    emit("Trained voice produced a valid WAV", **metrics, clips=len(source["files"]), percent=100)


def export_alignment(aligned, destination):
    target = destination.with_suffix(".part")
    with target.open("w", encoding="utf-8") as file:
        for id_ in load_json(aligned / "source.json")["files"]:
            labels = read_labels(aligned / "lab" / (id_ + ".lab"))
            file.write(json.dumps({"id": id_, "labels": labels}) + "\n")
    target.replace(destination)


def read_labels(path):
    labels = []
    start = 0.0
    for line in path.read_text().splitlines():
        items = line.split()
        if len(items) >= 3 and re.fullmatch(r"\d+(?:\.\d+)?", items[0]):
            end = float(items[0])
            if end > start:
                labels.append((items[2], start, end))
            start = end
    return labels


def variant_address(project, method, profile, generation):
    work = project / method / profile
    if generation:
        if not VOICE_ID.fullmatch(generation):
            raise ValueError("Invalid internal model generation identifier.")
        return work / "versions" / generation
    return work


def remove_project(project, recorded_ids):
    if not re.fullmatch(r"[a-f0-9]{32}", project):
        raise ValueError("Invalid voice project identifier.")
    store = BASE / "voices"
    revisions = (path for path in store.glob(project + "-*") if path.name.removeprefix(project + "-").isdigit())
    candidates = {project_address(identifier) for identifier in recorded_ids}.union(revisions)
    for path in candidates:
        if path.is_symlink() or path.resolve().parent != store.resolve():
            raise ValueError("The voice storage folder cannot be removed safely.")
    for path in candidates:
        if path.is_dir():
            shutil.rmtree(path)
    emit("Project model files removed")


def command_line():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="action", required=True)
    import_htk = commands.add_parser("install-htk")
    import_htk.add_argument("archive", type=Path)
    remove_all = commands.add_parser("remove-project")
    remove_all.add_argument("project")
    remove_all.add_argument("recorded_ids", nargs="*")
    for name in ("train", "speak", "units", "remove"):
        command = commands.add_parser(name)
        command.add_argument("voice")
        command.add_argument("method", choices=("clunits", "multisyn", "hybrid", "cluster", "cluster-rf", "hts"))
        command.add_argument("profile", choices=("maximum",) if name == "train" else CLUNIT_PROFILES)
        command.add_argument("--generation")
        if name == "train":
            command.add_argument("language")
            command.add_argument("clips", type=Path)
            command.add_argument("wavs", type=Path)
            command.add_argument("--proof", type=Path)
            command.add_argument("--alignment", type=Path)
            command.add_argument("--check-text")
        elif name == "speak":
            command.add_argument("text", type=Path)
            command.add_argument("output", type=Path)
        elif name == "units":
            command.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.action == "install-htk":
        from htk_import import install
        install(args.archive, BASE / "htk", emit)
        return
    if args.action == "train":
        train(args)
        return
    if args.action == "remove-project":
        remove_project(args.project, args.recorded_ids)
        return
    address = project_address(args.voice)
    work = variant_address(address, args.method, args.profile, args.generation)
    if args.action == "remove":
        parent = (address / args.method / args.profile).resolve()
        if not work.resolve().is_relative_to(parent) or not parent.is_relative_to(address.resolve()):
            raise ValueError("The variant storage address cannot be removed safely.")
        if work.is_dir():
            if not args.generation and (work / "versions").is_dir():
                for file in work.iterdir():
                    if file.name == "versions":
                        continue
                    if file.is_dir() and not file.is_symlink():
                        shutil.rmtree(file)
                    else:
                        file.unlink()
            else:
                shutil.rmtree(work)
        emit("Variant files removed")
        return
    source = load_json(address / "alignment/source.json")
    if not (work / "model.json").is_file():
        raise ValueError("This voice variant has not passed synthesis validation.")
    if args.action == "units":
        if args.method not in {"clunits", "multisyn", "hybrid"}:
            raise ValueError("This synthesis method has no recorded audio units.")
        from unit_index import unit_index
        count = unit_index(work, address / "alignment", args.method, args.output)
        emit("Indexed recorded Festival audio units", count=count)
        return
    result = synthesize(work, args.method, args.profile, args.text.read_text(encoding="utf-8-sig"), args.output,
                        source["language"], source["inventory"])
    emit("Synthesis complete", **result)


if __name__ == "__main__":
    try:
        command_line()
    except (ValueError, RuntimeError, OSError) as exc:
        sys.exit(str(exc))
