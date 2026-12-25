"""Fit independent Festival trees within the guest's CPU and memory budgets."""

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import fcntl
import hashlib
from itertools import islice
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile

from resources import MIB, available_memory, cpu_threads


def event(stage, done, total, spectral):
    fraction = 0.26 + 0.64 * done / total if spectral else 0.12 + 0.14 * done / total
    with open(os.environ["FVB_TREE_PROGRESS"], "a", encoding="ascii") as output:
        output.write(json.dumps({"stage": stage, "done": done, "total": total, "unit": "trees",
                                 "checkpoint_fraction": fraction}) + "\n")


def forest_signature(tasks, members):
    digest = hashlib.sha256(f"fvb-forest-v1:{members}\n".encode("ascii"))
    inputs = {Path("rrr"), Path("rrf"), Path(os.environ["ESTDIR"]) / "bin/wagon"}
    for args in sorted(tasks):
        digest.update(json.dumps(args).encode("utf-8"))
        inputs.add(Path(args[0]))
        for option in ("-data", "-desc", "-track", "-test"):
            if option in args:
                inputs.add(Path(args[args.index(option) + 1]))
    for path in sorted(inputs):
        if path.is_file():
            with path.open("rb") as file:
                digest.update(hashlib.file_digest(file, "sha256").digest())
    return digest.hexdigest()


def forest_tree(args, index):
    name = Path(args[args.index("-output") + 1]).name
    return Path(f"rf_models/trees_{index:02d}") / name


def prepare_forest_checkpoint(tasks, members, spectral):
    name = "spectral" if spectral else "pitch"
    marker = Path("rf_models") / f".{name}-training-inputs"
    marker.parent.mkdir(exist_ok=True)
    signature = forest_signature(tasks, members)
    if marker.is_file() and marker.read_text(encoding="ascii") == signature:
        return
    for args in tasks:
        for index in range(1, members + 1):
            forest_tree(args, index).unlink(missing_ok=True)
    staged = marker.with_suffix(".part")
    staged.write_text(signature, encoding="ascii")
    staged.replace(marker)


def fit_trees(command_file):
    cpus = cpu_threads()
    members = int(os.environ.get("FVB_FOREST_MEMBERS", "1"))
    pending = []
    for command in Path(command_file).read_text(encoding="utf-8").splitlines():
        args = shlex.split(command)
        if not args:
            continue
        examples = Path(args[args.index("-data") + 1]).stat().st_size
        spectral = "-track" in args
        track = Path(args[args.index("-track") + 1]).stat().st_size if spectral else 0
        # Larger trees benefit from parallel split scoring. Small trees use
        # one thread so several can fit side by side.
        size = track // (3 * MIB) if spectral else examples // (8 * MIB)
        threads = min(cpus, 4 if members > 1 else 6, size + 1)
        # Allow for the parsed feature objects, a bootstrap sample and the
        # in-memory copy of the binary acoustic track.
        memory = 96 * MIB + 6 * examples + 3 * track
        pending.extend((memory, threads, args, index) for index in range(1, members + 1))
    if not pending:
        return
    tasks = [args for _, _, args, _ in pending[::members]]
    total = len(pending)
    if members > 1:
        prepare_forest_checkpoint(tasks, members, spectral)
        remaining = []
        for task in pending:
            _, _, args, index = task
            tree = forest_tree(args, index)
            if not tree.is_file() or not tree.stat().st_size:
                remaining.append(task)
            elif index == members:
                # The native collector also reads the last member's tree
                # from the ordinary per-state tree filename.
                shutil.copyfile(tree, args[args.index("-output") + 1])
        pending = remaining
    if (marker := os.environ.get("FVB_SHARED_CLUSTER_READY")) and not spectral:
        for line in Path("etc/txt.done.data").read_text(encoding="ascii").splitlines():
            utterance = Path("festival/utts_hmm") / (line.split()[1] + ".utt")
            if not utterance.is_file() or not utterance.stat().st_size:
                raise RuntimeError(f"Missing ClusterGen training utterance {utterance.name}.")
        for args in tasks:
            features = Path(args[args.index("-data") + 1])
            state = features.name.removesuffix("_f0.feats")
            for path in (features.with_name(f"{state}.feats"), Path(f"festival/disttabs/{state}.mcep")):
                if not path.is_file() or not path.stat().st_size:
                    raise RuntimeError(f"Missing ClusterGen training data {path}.")
        Path(marker).touch()
    stage = "Fitting spectra" if spectral else "Fitting pitch"
    pending.sort(key=lambda task: task[0], reverse=True)
    headroom = 384 * MIB
    budget = max(1, available_memory() - headroom)
    done = total - len(pending)
    event(stage, done, total, spectral)
    used_threads = used_memory = 0

    def run(args, index, threads):
        environment = {**os.environ, "FVB_WAGON_THREADS": str(threads), "FVB_RF_INDEX": f"{index:02d}"}
        if members > 1:
            command = ["sh", *args]
        else:
            # Some Festival voices supply a Wagon executable in their CLUNITS
            # parameters, so the Scheme fallback is not always selected.
            command = ["./bin/fvb-wagon", *args[1:]]
        subprocess.run(command, env=environment, check=True)
        if members == 1:
            output = Path(args[args.index("-output") + 1])
            if not output.is_file() or not output.stat().st_size:
                raise RuntimeError(f"Wagon produced no tree at {output}.")

    with ThreadPoolExecutor(max_workers=cpus) as pool:
        running = {}
        while pending or running:
            while pending and used_threads < cpus:
                available = available_memory() - headroom
                budget = max(budget, available)
                free = min(budget - used_memory, available)
                choice = next((i for i, (memory, threads, _, _) in enumerate(pending)
                               if used_threads + threads <= cpus and memory <= free), None)
                if choice is None:
                    if running:
                        break
                    choice = len(pending) - 1
                memory, threads, args, index = pending.pop(choice)
                running[pool.submit(run, args, index, threads)] = memory, threads
                used_threads += threads
                used_memory += memory
            timeout = 2 if pending and used_threads < cpus else None
            finished, _ = wait(running, timeout=timeout, return_when=FIRST_COMPLETED)
            for future in finished:
                memory, threads = running.pop(future)
                future.result()
                used_memory -= memory
                used_threads -= threads
                done += 1
            if finished:
                event(stage, done, total, spectral)


def wagon(args):
    binary = Path(os.environ["ESTDIR"]) / "bin/wagon"
    threads = os.environ.get("FVB_WAGON_THREADS", "1")
    args = ["-omp_nthreads", threads, *args]
    pause_spectra = "-track" in args and Path(args[args.index("-track") + 1]).name == "pau_5.mcep"
    if pause_spectra and "-test" in args and "-stepwise" not in args and "-dlist" not in args:
        # The test set is read only for native Wagon's diagnostic score.
        # Keep the existing shorter diagnostic for the pause spectrum.
        index = args.index("-test") + 1
        with open(args[index], "rb") as source, tempfile.NamedTemporaryFile() as report:
            report.writelines(islice(source, 64))
            report.flush()
            args[index] = report.name
            return subprocess.run([binary, *args]).returncode
    os.execv(binary, [binary, *args])


def duration_tree(args):
    binary = Path(os.environ["ESTDIR"]) / "bin/wagon"
    output = args.index("-output")
    target = Path(args[output + 1])
    digest = hashlib.sha256(json.dumps(args[:output] + args[output + 2:]).encode("utf-8"))
    inputs = [binary, *(Path(args[args.index(option) + 1]) for option in ("-data", "-desc", "-test"))]
    for path in inputs:
        with path.open("rb") as file:
            digest.update(hashlib.file_digest(file, "sha256").digest())
    cache = Path(os.environ["FVB_DURATION_CACHE"])
    cache.mkdir(exist_ok=True)
    tree = cache / f"{digest.hexdigest()}.tree"
    with (cache / ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if tree.is_file() and tree.stat().st_size:
            shutil.copyfile(tree, target)
            print("Reused an identical duration tree", flush=True)
            return
        subprocess.run([binary, *args], check=True)
        if target.is_file() and target.stat().st_size:
            staged = tree.with_suffix(".part")
            shutil.copyfile(target, staged)
            staged.replace(tree)


if __name__ == "__main__":
    if sys.argv[1] == "wagon":
        sys.exit(wagon(sys.argv[2:]))
    try:
        if sys.argv[1] == "duration":
            duration_tree(sys.argv[2:])
        else:
            fit_trees(sys.argv[2])
    except Exception as error:
        sys.exit(f"Festival tree training failed: {error}")
