"""Build and validate voices using Festival, FestVox and Edinburgh Speech Tools."""

import argparse
from array import array
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextvars import ContextVar
import fcntl
from functools import partial
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import wave

from linguistics import WORD, Pronouncer, encode, lexicon, phone_id, phoneset, scheme_string
from resources import MIB, cpu_threads, festival_heap_memory, worker_count

BASE = Path(os.environ.get("FVB_ENGINE_DATA", "/var/lib/fvb"))
FESTVOX = Path("/opt/fvb/festvox")
PREFIX = "fvb_custom_recorded"
RATE = 22050
MFA_ALIGNMENT = "alignment-mfa-3state"
VOICE_ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,89}\Z")
CLUNIT_CLUSTER_SIZE = {"basic": 48, "standard": 30, "high": 20, "maximum": 12}
CLUSTER_PROFILES = {"basic": (100, 320, 3), "standard": (55, 220, 5),
                    "high": (30, 150, 8), "maximum": (15, 105, 12)}
UNIT_METHODS = ("clunits", "multisyn", "hybrid")
CLUSTER_METHODS = ("cluster", "cluster-rf")
PARAMETRIC_METHODS = (*CLUSTER_METHODS, "hts")
CLUSTER_INPUTS = ("festival/utts_hmm", "festival/feats", "festival/disttabs")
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

    def percent(self, done, total, fraction=None):
        if self.in_checkpoint and total and done is not None:
            # Checkpoints can report several batches. Leave room for saving
            # and validating the checkpoint before crediting its completion.
            self.fraction = max(self.fraction, min(0.9, done / total if fraction is None else fraction))
        return 100 * (self.completed + self.fraction) / self.total

    def advance(self):
        self.completed += 1
        self.fraction = 0


def emit(stage, **fields):
    training = TRAINING_PROGRESS.get()
    fraction = fields.pop("checkpoint_fraction", None)
    if training is not None and "percent" not in fields:
        fields["percent"] = training.percent(fields.get("done"), fields.get("total"), fraction)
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


def tool(work, name, *args, data=None, heap=4000000, workers=None, environment=None,
         watch_trees=False, observe=None, quiet=False, log_dir=None):
    log_dir = log_dir or work / ".logs"
    log_dir.mkdir(exist_ok=True)
    if workers is None:
        workers = cpu_threads()
        if args[:2] in {("sh", "bin/do_build"), ("sh", "bin/do_clustergen")} and args[2:3] == ("parallel",):
            operation = args[3]
            memory = festival_heap_memory(heap) if operation in {"build_prompts", "build_utts"} else 32 * MIB
            workers = worker_count(workers, memory_per_worker=memory)
    environment = {**ENVIRONMENT, "SIODHEAPSIZE": str(heap), "FESTVOX_NUM_CPUS": str(workers),
                   "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", **(environment or {})}
    if args[:2] in {("sh", "bin/do_build"), ("sh", "bin/do_clustergen")} and args[2:3] == ("parallel",):
        scale_festvox_partitions(work / args[1])
    output = log_dir / f"{name}.txt"
    began = time.monotonic()
    with output.open("wb") as log:
        if watch_trees:
            status = run_tree_tool(args, work, log, environment, observe)
        elif observe is not None:
            with output.open(encoding="utf-8", errors="replace") as trace:
                status = run_monitored(args, work, log, environment, lambda: observe(trace))
        else:
            status = subprocess.run(args, cwd=work, input=data, stderr=subprocess.STDOUT,
                                    stdout=log, env=environment).returncode
    with output.open("rb") as log:
        log.seek(max(0, output.stat().st_size - 32768))
        tail = log.read().decode("utf-8", errors="replace")
    if re.search(r"^\s*Killed\s*$|:\s+\d+\s+Killed\s{2,}", tail, re.M):
        raise RuntimeError(f"{name} was stopped by the Linux engine. Free memory and resume from the last checkpoint.")
    if status or re.search(r"SIOD ERROR|festival: fatal|Segmentation fault|Festival tree training failed", tail, re.I):
        raise RuntimeError(f"{name} failed ({status}):\n{tail[-3500:]}")
    if not quiet:
        emit(name, seconds=round(time.monotonic() - began, 3))


def scale_festvox_partitions(script):
    text = script.read_text(encoding="utf-8")
    if "NR%16==" not in text:
        return
    text = text.replace("seq 0 15 | xargs", 'seq 0 "$((num_cpus - 1))" | xargs')
    text = text.replace("NR%16==", 'NR%$FESTVOX_NUM_CPUS==')
    text = text.replace("    $0 $ACTION $SPLITPROMPTFILE",
                        '    if [ "$ACTION" = "process_utts" ]; then\n'
                        '        export SIODHEAPSIZE="${FVB_PROCESS_UTTS_HEAP:-$SIODHEAPSIZE}"\n'
                        '    fi\n'
                        '    $0 $ACTION $SPLITPROMPTFILE')
    script.write_text(text, encoding="utf-8")


def run_tree_tool(args, work, log, environment, observe):
    with tempfile.NamedTemporaryFile(mode="r", encoding="ascii", dir=work / ".logs") as events:
        environment["FVB_TREE_PROGRESS"] = events.name
        reporting_trees = False

        def updates():
            nonlocal reporting_trees
            latest = {}
            for line in events:
                item = json.loads(line)
                latest[item["stage"]] = item
            reporting_trees = reporting_trees or bool(latest)
            if observe is not None and not reporting_trees:
                observe(None)
            for item in latest.values():
                emit(item.pop("stage"), **item)

        return run_monitored(args, work, log, environment, updates)


def run_monitored(args, work, log, environment, update):
    with subprocess.Popen(args, cwd=work, stderr=subprocess.STDOUT, stdout=log, env=environment) as process:
        while True:
            try:
                status = process.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                update()
            else:
                update()
                return status


def require_files(work, relative, prefix=None):
    if prefix is None:
        missing = [file for file in relative if not (work / file).is_file() or not (work / file).stat().st_size]
    else:
        missing = [item for item in relative if not (work / (prefix % item)).is_file()
                   or not (work / (prefix % item)).stat().st_size]
    if missing:
        raise RuntimeError(f"{len(missing)} required files are missing in {work.name}: {', '.join(missing[:8])}")


def clip_output_progress(work, relative, files, stage, start=0, end=0.9):
    template = work / relative
    names = {template.name % identifier for identifier in files}
    complete = set()
    last = -1

    def update(_trace):
        nonlocal last
        if template.parent.is_dir():
            with os.scandir(template.parent) as entries:
                complete.update(entry.name for entry in entries if entry.name in names and entry.name not in complete
                                and entry.stat().st_size)
        if len(complete) != last:
            last = len(complete)
            emit(stage, done=last, total=len(names), unit="clips",
                 checkpoint_fraction=start + (end - start) * last / len(names))

    return update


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
    dictionary = {}
    corpus = work / "mfa-corpus"
    corpus.mkdir(exist_ok=True)
    lookup = Pronouncer(language)
    for item in source_entries(manifest):
        name = item["id"]
        text, current, phones = encode(item["text"], lookup, dictionary=dictionary)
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
        corpus_wav = corpus / original.name
        if not corpus_wav.is_symlink():
            corpus_wav.symlink_to(target)
        tokens = [word for word in WORD.findall(text) if word in current]
        (corpus / (name + ".lab")).write_text(" ".join(tokens) + "\n", encoding="ascii")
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
    (work / "mfa.dict").write_text(
        "".join(f"{word}\t{sounds}\n" for word, sounds in sorted(dictionary.items())), encoding="ascii"
    )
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
        tool(work, operation, "sh", "bin/do_build", "parallel", operation, heap=heap)
        require_files(work, files, destination)
        return
    with prompts.open(encoding="ascii") as source:
        for offset in range(0, len(files), 1200):
            batch = files[offset:offset + 1200]
            name = f"etc/{operation}-{offset // 1200 + 1}.data"
            with (work / name).open("w", encoding="ascii") as target:
                target.writelines(next(source) for _ in batch)
            checkpoint(work, f"{operation} batch {offset // 1200 + 1}",
                       lambda: tool(work, operation + "-" + str(offset), "sh", "bin/do_build", "parallel", operation,
                                    name, heap=14000000))
            require_files(work, batch, destination)
            emit("Saving Festival utterances", done=offset + len(batch), total=len(files), step=operation)


def pitch_features(work):
    files = load_json(work / "source.json")["files"]

    def pitch():
        tool(work, "pitchmarks", "sh", "bin/do_build", "parallel", "do_pm",
             observe=clip_output_progress(work, "pm/%s.pm", files, "Extracting pitchmarks"))
        require_files(work, files, "pm/%s.pm")

    checkpoint(work, "Extracting pitchmarks from the recordings", pitch,
               already_done=(work / ".done-Extracting pitchmarks and unit-selection features").is_file())


def unit_features(work):
    files = load_json(work / "source.json")["files"]
    pitch_features(work)

    def features():
        tool(work, "mel-cepstra-for-joins", "sh", "bin/do_build", "parallel", "do_mcep",
             observe=clip_output_progress(work, "mcep/%s.mcep", files, "Measuring join spectra"))
        require_files(work, files, "mcep/%s.mcep")

    checkpoint(work, "Extracting pitchmarks and unit-selection features", features)


def f0_features(work, files):
    def extract():
        # FestVox otherwise creates this shared file from several overlapping
        # prompt partitions at once. Calculate it once using the whole corpus.
        tool(work, "pitch statistics", "sh", "bin/find_f0_stats", "etc/txt.done.data")
        tool(work, "pitch contours", "sh", "bin/do_clustergen", "parallel", "f0",
             observe=clip_output_progress(work, "f0/%s.f0", files, "Measuring pitch contours", end=0.4))
        require_files(work, files, "f0/%s.f0")

    checkpoint(work, "Extracting shared pitch contours", extract)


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
        f0_features(aligned, files)
        for directory in ("bin", "etc", "festvox"):
            shutil.copytree(aligned / directory, work / directory, dirs_exist_ok=True)
        for directory in ("wav", "lab", "pm", "festival/utts"):
            link(work, aligned, directory)
        if (work / "f0").is_dir() and not (work / "f0").is_symlink():
            # Older partial checkpoints may already contain the previous F0
            # outputs. Finish those in the same directory.
            tool(work, "pitch contours", "sh", "bin/do_clustergen", "parallel", "f0")
        else:
            link(work, aligned, "f0")
        (work / "pm_unfilled").mkdir(exist_ok=True)
        script = work / "bin/do_clustergen"
        replace(script, "analysis -nmsg -mcep", "analysis -fftl 1024 -nmsg -mcep")
        for step in ("generate_statenames", "generate_filters"):
            tool(work, step, "sh", "bin/do_clustergen", step)
        steps = ("mcep", "voicing", "combine_coeffs_v")
        if len(files) <= 1600:
            stages = (("mcep_deltas/%s.mcep", "Measuring spectra", 0.05, 0.7),
                      ("v/%s.v", "Measuring voicing", 0.7, 0.75),
                      ("ccoefs/%s.mcep", "Combining acoustic tracks", 0.75, 0.9))
            for step, (output, stage, start, end) in zip(steps, stages, strict=True):
                tool(work, step, "sh", "bin/do_clustergen", "parallel", step,
                     observe=clip_output_progress(work, output, files, stage, start, end))
        else:
            checkpoint(work, "Preparing the corpus-wide voicing track",
                       lambda: tool(work, "voicing", "sh", "bin/do_clustergen", "parallel", "voicing"))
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
    for relative in ("wav", "lab", "prompt-utt", "festival/utts"):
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
    from clunits import build_index

    unit_features(aligned)

    def train():
        make_model_tree(work, aligned, "clunits")
        script = work / "festvox/build_clunits.scm"
        # The wagon size controls tree growth. FestVox separately truncates
        # the resulting leaves when collecting them into the voice tree.
        replace(script, "(wagon_cluster_size 20)", f"(wagon_cluster_size {CLUNIT_CLUSTER_SIZE[profile]})")
        replace(script, "(cluster_prune_limit 40)", "(cluster_prune_limit 0)")
        heap = 14000000
        files = load_json(aligned / "source.json")["files"]
        tracks = sum((aligned / "mcep" / (name + ".mcep")).stat().st_size for name in files)
        workers = worker_count(len(files), memory_per_worker=festival_heap_memory(heap) + 4 * tracks)
        if workers == 1:
            tool(work, "train-CLUNITS-CARTs", "sh", "bin/do_build", "build_clunits", heap=heap)
        else:
            parallel_clunits(work, workers, heap)
        require_files(work, [f"festival/clunits/{PREFIX}.catalogue", f"festival/trees/{PREFIX}.tree"])

    checkpoint(work, "Building the CLUNITS catalogue and selection trees", train)
    build_index(work, aligned)


def parallel_clunits(work, workers, heap):
    with tempfile.TemporaryDirectory(prefix="clunits-", dir=work) as temporary:
        scratch = Path(temporary)
        prepare = scratch / "prepare.scm"
        prepare.write_text('''(load "festvox/build_clunits.scm")
(build_clunits_init "etc/txt.done.data")
(do_init)
''', encoding="ascii")
        plan = scratch / "units.txt"
        command = ("festival", "--heap", str(heap), "-b", prepare)
        tool(work, "Plan CLUNITS distances", *command,
             f'(let ((out (fopen {scheme_string(str(plan))} "w"))) '
             '(mapcar (lambda (unit) '
             '(format out "%s %d\\n" (car unit) (length (cdr unit)))) unittypes) (fclose out))')
        units = [(name, int(count)) for name, count in (line.split() for line in plan.read_text().splitlines())]
        groups = [[] for _ in range(min(workers, len(units)))]
        costs = [0] * len(groups)
        for name, count in sorted(units, key=lambda unit: -unit[1]):
            index = min(range(len(groups)), key=costs.__getitem__)
            groups[index].append(name)
            costs[index] += count**2

        def train(group, number):
            part = scratch / f"part-{number}.scm"
            names = " ".join(map(scheme_string, group))
            part.write_text(f'''(set! fvb_units nil)
(mapcar (lambda (unit) (if (member_string (car unit) '({names}))
                        (set! fvb_units (cons unit fvb_units)))) unittypes)
(acost:dump_features fvb_units utterances clunits_params)
(acost:utts_load_coeffs utterances)
(acost:disttabs_and_clusters fvb_units clunits_params)
''', encoding="ascii")
            tool(work, f"fit-CLUNITS-trees-{number}", *command, part, quiet=True)
            require_files(work, group, "festival/trees/%s.tree")
            return len(group)

        emit("Fitting selection trees", done=0, total=len(units), unit="trees")
        done = 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for future in as_completed(pool.submit(train, group, i) for i, group in enumerate(groups)):
                done += future.result()
                emit("Fitting selection trees", done=done, total=len(units), unit="trees")
        tool(work, "Saving the CLUNITS catalogue", *command,
             "(begin (acost:utts_load_coeffs utterances) "
             "(acost:collect_trees (mapcar car unittypes) clunits_params) "
             "(acost:save_catalogue utterances clunits_params))")


def configure_cluster_trees(work):
    runner = shlex.quote(str(Path(__file__).with_name("wagon_tasks.py").resolve()))
    script = work / "bin/fvb-wagon"
    script.write_text(f'#!/bin/sh\nexec /usr/bin/python3 {runner} wagon "$@"\n', encoding="ascii")
    script.chmod(0o755)
    builder = work / "festvox/clustergen_build.scm"
    text = builder.read_text(encoding="utf-8")
    if ".reuse-cluster-inputs" not in text:
        dump = """(if cg:parallel_tree_build
        (clustergen::parallel_process_utts numbered_files clustergen_params)
        (clustergen::process_utts numbered_files))"""
        collect = "(clustergen::extract_unittype_all_files datafile cg::unittypes)"
        text = text.replace(dump, f'(if (not (probe_file ".reuse-cluster-inputs"))\n        {dump})', 1)
        text = text.replace(collect, f'(if (not (probe_file ".reuse-cluster-inputs"))\n        {collect})', 1)
    start = text.index("(define (parallelSystemFlush)")
    end = text.index("(define (do_clustergen datafile)", start)
    command = scheme_string(f"/usr/bin/python3 {runner} fit '%s' && touch '%s'")
    flush = f'''(define (parallelSystemFlush)
  (let ((tfn (make_tmp_filename)))
    (set! psfd (fopen tfn "w"))
    (mapcar (lambda (s) (format psfd "%s\\n" s)) cg:parallelSystemCommandList)
    (fclose psfd)
    (let ((success (string-append tfn ".ok")))
      (actualSystem (format nil {command} tfn success))
      (delete-file tfn)
      (set! cg:parallelSystemCommandList nil)
      (if (probe_file success)
          (delete-file success)
          (error "Festival tree training failed"))))
  t)

'''
    builder.write_text(text[:start] + flush + text[end:], encoding="utf-8")


def share_cluster_inputs(work, cache):
    """Keep the per-state training data once, alongside the shared alignment."""
    for relative in CLUSTER_INPUTS:
        target = work / relative
        if target.is_symlink():
            if target.resolve() != cache / relative:
                return False
        elif any(target.iterdir()):
            return False
    for relative in CLUSTER_INPUTS:
        target = work / relative
        if not target.is_symlink():
            (cache / relative).mkdir(parents=True, exist_ok=True)
            target.rmdir()
            link(work, cache, relative)
    return True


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
        # The model tree starts with FestVox's descriptor templates. Wagon
        # needs the actual MFA phone and state inventories before fitting.
        tool(work, "prepare-ClusterGen-descriptors", "sh", "bin/do_clustergen", "generate_statenames")
        description = (work / "festival/clunits/mcep.desc").read_text(encoding="ascii")
        if "state names" in description or "phone names" in description:
            raise RuntimeError("FestVox did not populate the acoustic feature description from the MFA phones.")
        heap = 14000000
        files = load_json(aligned / "source.json")["files"]
        clips = len(files)
        workers = min(cpu_threads(), clips)
        while True:
            worker_heap = min(heap, max(4000000, math.ceil(clips / workers) * 9500))
            if workers <= worker_count(clips, memory_per_worker=festival_heap_memory(worker_heap),
                                       headroom=festival_heap_memory(heap) + 256 * MIB):
                break
            workers -= 1
        configure_cluster_trees(work)
        cache = aligned / "cluster-tree-inputs"
        cache.mkdir(exist_ok=True)
        with (cache / ".lock").open("a") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            shared = share_cluster_inputs(work, cache)
            ready = cache / ".ready"
            reuse = work / ".reuse-cluster-inputs"
            if shared and ready.is_file():
                reuse.touch()
                emit("Reusing prepared acoustic observations")
                observe = None
            else:
                reuse.unlink(missing_ok=True)
                emit("Preparing acoustic observations")
                observe = clip_output_progress(work, "festival/utts_hmm/%s.utt", files,
                                               "Preparing acoustic observations", end=0.12)
            tool(work, "fit-acoustic-trees", "sh", "bin/do_clustergen", "parallel", "cluster", heap=heap,
                 workers=workers, watch_trees=True, observe=observe,
                 environment={"FVB_PROCESS_UTTS_HEAP": str(worker_heap),
                              "FVB_SHARED_CLUSTER_READY": str(ready) if shared else "",
                              "FVB_FOREST_MEMBERS": str(number if method == "cluster-rf" else 1)})
        require_files(work, files, "festival/utts_hmm/%s.utt")
        if method == "cluster-rf":
            def report_packaging(trace):
                members = re.findall(r"^Iteration (\d+)\s*$", trace.read(), re.M)
                if members:
                    emit("Saving the random forest", done=int(members[-1]) - 1, total=number, unit="models")

            emit("Saving the random forest", done=0, total=number, unit="models")
            tool(work, "package-random-forest", "sh", "bin/build_rfs", "rf_post_build", heap=heap,
                 workers=workers, observe=report_packaging)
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
        runner = shlex.quote(str(Path(__file__).with_name("wagon_tasks.py").resolve()))
        wagon = work / "bin/fvb-duration-wagon"
        wagon.write_text(f'#!/bin/sh\nexec /usr/bin/python3 {runner} duration "$@"\n', encoding="ascii")
        wagon.chmod(0o755)
        script = work / "bin/make_dur_model_mcep"
        if "WAGON=$ESTDIR/bin/wagon\n" in script.read_text(encoding="utf-8"):
            replace(script, "WAGON=$ESTDIR/bin/wagon\n", "WAGON=./bin/fvb-duration-wagon\n")
        files = load_json(aligned / "source.json")["files"]
        clips = clip_output_progress(work, "festival/dur/feats/%s.feats", files,
                                     "Extracting duration features", end=0.4)
        fitting = False

        def report_duration(trace):
            nonlocal fitting
            lines = trace.read()
            if "Reused an identical duration tree" in lines:
                fitting = True
                emit("Reusing the identical duration tree", done=1, total=1, unit="trees")
            elif not fitting and "Build the duration model itself" in lines:
                fitting = True
                emit("Fitting the duration tree", done=0, total=1, unit="trees", checkpoint_fraction=0.4)
            elif not fitting:
                clips(trace)

        tool(work, "fit-duration-model", "sh", "bin/do_clustergen", "dur", heap=10000000, observe=report_duration,
             environment={"FVB_DURATION_CACHE": str(aligned / "cluster-duration-trees")})
        require_files(work, [backup, "festival/dur/tree/dur.S25.tree"])

    checkpoint(work, "Preparing ClusterGen variant", initialize)
    checkpoint(work, "Training acoustic model", train)
    checkpoint(work, "Training the duration model", duration)


def random_forest_scripts(work, number):
    for scratch in (work / "tmpdir").glob("fvb-rf.*"):
        if scratch.is_dir() and not scratch.is_symlink():
            shutil.rmtree(scratch)
    packager = work / "bin/rf_post_build"
    contents = packager.read_text(encoding="utf-8")
    contents, changes = re.subn(r"(?m)^Ntimes=\d+$", f"Ntimes={number}", contents)
    if changes != 1:
        raise RuntimeError("Unsupported FestVox random forest packager.")
    packager.write_text(contents, encoding="utf-8")
    for executable in ("wagon_rf", "wagon_rf_f0"):
        target = work / "bin" / executable
        source = FESTVOX / "src/clustergen" / executable
        text = source.read_text(encoding="utf-8")
        text = text.replace("WAGON=$ESTDIR/bin/wagon", "WAGON=./bin/fvb-wagon")
        start = text.index("# Stuff\n")
        body = text.index("   RRR=40", start)
        text = text[:start] + f'''# Festival Voice Builder: fit one independently scheduled member.
set -e
i="$FVB_RF_INDEX"
WD=$(mktemp -d tmpdir/fvb-rf.XXXXXX)
trap 'rm -rf -- "$WD"' EXIT
cp "$WGN_descv" "$WD/desc.base"
SSEED=$(printf '%s:%s\\n' "$WGN_treev" "$i" | cksum | awk '{{print $1 % 9973 + 2}}')
''' + text[body:]
        bootstrap = '''   awk -v seed="$SSEED" 'BEGIN {srand(seed)} {examples[NR]=$0}
       END {for (i=0; i<NR; i++) print examples[1+int(rand()*NR)]}' "$WD/data" > "$WD/bootstrap.data"
'''
        text, changes = re.subn(r"(?m)^[ \t]*echo \$SSEED \|\n[ \t]*awk '[\s\S]*?print n}' >\$WD/seed",
                                lambda _match: bootstrap, text, count=1)
        if changes != 1:
            raise RuntimeError(f"Unsupported FestVox bootstrap script {executable}.")
        text = text.replace("$WD/data", "$WGN_datav")
        text = text.replace("$WGN_data $WGN_datav $WGN_test $WGN_datav",
                            '$WGN_data "$WD/bootstrap.data" $WGN_test "$WGN_datav"')
        tail = text.index("    if [ ! -d rf_models/trees_$i ]")
        target.write_text(text[:tail] + f'''
test -s "$WD/tree.$i"
mkdir -p "rf_models/trees_$i"
mv "$WD/tree.$i" "rf_models/trees_$i/${{WGN_treev##*/}}"
if [ "$i" = "{number:02d}" ]; then
    cp "rf_models/trees_$i/${{WGN_treev##*/}}" "$WGN_treev"
fi
''', encoding="utf-8")


def voice_settings(work, method, profile):
    if method == "clunits":
        from clunits import settings
        return [f'(load "festvox/{PREFIX}_clunits.scm")', f"(voice_{PREFIX}_clunits)", *settings()]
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


def synthesize(work, method, profile, text, destination, language, inventory, *, loaded=None, frontend=None,
               lookup=None):
    if method == "hybrid":
        from hybrid import speak_hybrid
        return speak_hybrid(work, profile, text, destination, language, inventory,
                            loaded=loaded, frontend=frontend, lookup=lookup)
    if method == "hts":
        from hts_voice import speak_hts
        return speak_hts(work, profile, text, destination, language, inventory, frontend=frontend, lookup=lookup)
    if method in CLUSTER_METHODS:
        from cluster_voice import speak_cluster
        return speak_cluster(work, method, profile, text, destination, language, inventory,
                             frontend=frontend, lookup=lookup)
    start = time.monotonic()
    lookup = lookup or Pronouncer(language)
    if method == "clunits":
        from clunits import load_clunits, render as render_clunits
        loaded = loaded or load_clunits(work)
        inventory = {ipa: symbol for ipa, symbol in inventory.items() if symbol in loaded["groups"]}
        render = partial(render_clunits, loaded)
    elif method == "multisyn":
        from multisyn import render
    else:
        raise ValueError(f"No usable synthesis backend for {method}.")
    with tempfile.TemporaryDirectory(prefix="talk-", dir=work) as temporary:
        temporary = Path(temporary)

        def run(forms):
            if frontend:
                frontend(forms, timeout=9)
                return
            script = voice_settings(work, method, profile) + forms
            code = temporary / "speak.scm"
            code.write_text("\n".join(script) + "\n", encoding="ascii")
            tool(work, f"synthesize-{temporary.name}", "festival", "--heap", "14000000", "-b", code,
                 log_dir=temporary)

        phrases = []
        for phrase in chunks(text):
            encoded, entries, _ = encode(phrase, lookup, inventory)
            if entries:
                phrases.append((encoded, entries, temporary / f"{len(phrases):05d}.wav"))
        if not phrases:
            raise ValueError("Enter text with at least one pronounceable word.")
        stats = render(phrases, run)
        temporary_wav = temporary / "combined.wav"
        with wave.open(str(temporary_wav), "wb") as writer:
            writer.setparams((1, 2, RATE, 0, 'NONE', 'not compressed'))
            for index, (_, _, path) in enumerate(phrases):
                with wave.open(str(path), "rb") as reader:
                    if reader.getnchannels() != 1 or reader.getsampwidth() != 2 or reader.getframerate() != RATE:
                        converted = path.with_name(path.stem + "-converted.wav")
                        subprocess.run(["sox", str(path), "-r", str(RATE), "-c", "1", "-b", "16",
                                        "-e", "signed-integer", str(converted)], check=True)
                        with wave.open(str(converted), "rb") as normalized:
                            writer.writeframes(normalized.readframes(normalized.getnframes()))
                    else:
                        writer.writeframes(reader.readframes(reader.getnframes()))
                if not frontend and index + 1 < len(phrases):
                    writer.writeframes(b"\0" * (RATE // 12 * 2))
        metrics = check_wave(temporary_wav, minimum_frames=RATE // (100 if frontend else 4))
        destination.parent.mkdir(exist_ok=True, parents=True)
        staged = destination.with_suffix(".part")
        shutil.copyfile(temporary_wav, staged)
        staged.replace(destination)
    return {**metrics, **stats, "elapsed": round(time.monotonic() - start, 3), "sentences": len(phrases)}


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


def model_alignment(address, work):
    model = load_json(work / "model.json")
    if model.get("alignment_states") == 3:
        return address / MFA_ALIGNMENT
    return address / ("alignment-mfa" if model.get("aligner") == "mfa" else "alignment")


def train(args):
    method_steps = {"clunits": 4, "multisyn": 5, "hybrid": 4, "cluster": 5, "cluster-rf": 5, "hts": 2}
    if args.method not in method_steps:
        raise ValueError("This training method is unavailable for the selected alignment backend.")
    training = TrainingProgress(5 + bool(args.alignment) + method_steps[args.method] + 1)
    token = TRAINING_PROGRESS.set(training)
    try:
        train_variant(args, training)
    finally:
        TRAINING_PROGRESS.reset(token)


def train_variant(args, training):
    address = project_address(args.voice)
    from mfa_alignment import align_mfa

    aligned = address / MFA_ALIGNMENT
    work = variant_address(address, args.method, args.profile, args.generation)
    work.mkdir(parents=True, exist_ok=True)
    if (work / "lab").is_symlink():
        # A resumed generation must keep the alignment its checkpoints used.
        aligned = (work / "lab").resolve().parent
        if aligned not in (address / MFA_ALIGNMENT, address / "alignment-mfa"):
            raise ValueError("Use a new --generation to retrain an existing Festival-aligned voice with MFA.")
    align_mfa(aligned, args.clips, args.wavs, args.language)
    if args.alignment:
        emit("Saving phone alignment timestamps")
        export_alignment(aligned, args.alignment)
        training.advance()
    training_metrics = {}
    if args.method == "clunits":
        build_clunits(work, aligned, args.profile)
    elif args.method in CLUSTER_METHODS:
        build_cg(work, aligned, args.method, args.profile)
    elif args.method == "multisyn":
        from multisyn import build_multisyn
        build_multisyn(work, aligned, args.profile)
    elif args.method == "hybrid":
        from hybrid import build_hybrid
        training_metrics["hybrid_training"] = build_hybrid(work, aligned, args.profile)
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
    metrics.update(training_metrics)
    if args.proof:
        shutil.copyfile(work / "verified.wav", args.proof)
    model = {"method": args.method, "profile": args.profile, "aligner": "mfa",
             "language": args.language, "metrics": metrics, "clips": len(source["files"])}
    if aligned.name == MFA_ALIGNMENT:
        model["alignment_states"] = 3
    if args.method in PARAMETRIC_METHODS:
        model["vocoder"] = "vocos"
    record_json(work / "model.json", model)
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
        command.add_argument("method", choices=(*UNIT_METHODS, *PARAMETRIC_METHODS))
        command.add_argument("profile", choices=("maximum",) if name == "train" else tuple(CLUNIT_CLUSTER_SIZE))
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
    if not (work / "model.json").is_file():
        raise ValueError("This voice variant has not passed synthesis validation.")
    aligned = model_alignment(address, work)
    source = load_json(aligned / "source.json")
    if args.action == "units":
        if args.method not in UNIT_METHODS:
            raise ValueError("This synthesis method has no recorded audio units.")
        from unit_index import unit_index
        count = unit_index(work, aligned, args.method, args.output)
        emit("Indexed recorded Festival audio units", count=count)
        return
    result = synthesize(work, args.method, args.profile, args.text.read_text(encoding="utf-8-sig"), args.output,
                        source["language"], source["inventory"])
    emit("Synthesis complete", **result)


if __name__ == "__main__":
    sys.modules["voice"] = sys.modules[__name__]
    try:
        command_line()
    except (ValueError, RuntimeError, OSError) as exc:
        sys.exit(str(exc))
