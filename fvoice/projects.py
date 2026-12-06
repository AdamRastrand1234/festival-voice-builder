"""Voice project state, shared preparation, training, synthesis and exports."""

from collections import Counter
from contextlib import ExitStack
import json
import os
from pathlib import Path
import re
import shutil
import sys
from tempfile import TemporaryDirectory
from threading import RLock
from uuid import uuid4

from .jobs import JobInterrupted, now
from .media import (ENGINE, FORMATS, RUNTIME, audio_conversion, engine_command, export_ljspeech, import_ljspeech,
                    linux_path, load_output_folder, store_output_folder)
from .processes import JobProcess, run_progress
from .transcribe import LANGUAGES, MODEL_REVISION, RATE, identify_language, read_json, write_json
from .vocoder import RECORDING_MODEL_VERSION, acoustic_path

MAXIMUM_PROFILE = "maximum"
QUALITY = {"basic": "Fast / Basic", "standard": "Standard", "high": "High Quality", MAXIMUM_PROFILE: "Maximum Quality"}
METHODS = {
    "clunits": {"name": "CLUNITS / Cluster Unit Selection", "family": "Unit Selection", "units": True},
    "multisyn": {"name": "Multisyn Unit Selection", "family": "Unit Selection", "units": True},
    "hybrid": {"name": "Hybrid Unit Selection", "family": "Unit Selection", "units": True},
    "neural": {"name": "Neural Unit Selection", "family": "Unit Selection", "units": True},
    "cluster": {"name": "Standard ClusterGen", "family": "ClusterGen", "units": False},
    "cluster-rf": {"name": "Random Forest ClusterGen", "family": "ClusterGen", "units": False},
    "hts": {"name": "HMM / HTS", "family": "HMM / HTS", "units": False},
}
LANGUAGE_CHECKS = {
    "bg": "Сега започваме. Това е ново изречение, което можете да чуете.",
    "hr": "Vrijeme je da počnemo. Evo nove rečenice za slušanje.",
    "cs": "Je čas začít. Tady je nová věta k poslechu.",
    "da": "Nu skal vi begynde. Her er en ny sætning at lytte til.",
    "nl": "Het is tijd om te beginnen. Hier is een nieuwe zin om naar te luisteren.",
    "en": "It is time to begin. Here is a new sentence to listen to.",
    "et": "On aeg alustada. Siin on uus lause kuulamiseks.",
    "fi": "On aika aloittaa. Tässä on uusi lause kuunneltavaksi.",
    "fr": "Il est temps de commencer. Voici une nouvelle phrase à écouter.",
    "de": "Es ist Zeit anzufangen. Hier ist ein neuer Satz zum Anhören.",
    "el": "Ήρθε η ώρα να ξεκινήσουμε. Ακούστε μια καινούρια πρόταση.",
    "hu": "Ideje elkezdeni. Itt egy új mondat, amit meghallgathatunk.",
    "it": "È ora di cominciare. Ecco una nuova frase da ascoltare.",
    "lv": "Ir laiks sākt. Lūk, jauns teikums, ko noklausīties.",
    "lt": "Laikas pradėti. Štai naujas sakinys, kurio galima pasiklausyti.",
    "mt": "Wasal iż-żmien li nibdew. Hawn sentenza ġdida biex nisimgħuha.",
    "pl": "Czas zacząć. Oto nowe zdanie do posłuchania.",
    "pt": "Está na hora de começar. Aqui está uma nova frase para ouvir.",
    "ro": "Este timpul să începem. Iată o propoziție nouă de ascultat.",
    "sk": "Je čas začať. Tu je nová veta na vypočutie.",
    "sl": "Čas je, da začnemo. Tukaj je nov stavek za poslušanje.",
    "es": "Ha llegado el momento de empezar. Escucha esta nueva frase.",
    "sv": "Det är dags att börja. Här kommer en ny mening att lyssna på.",
    "ru": "Пора начинать. Вот новое предложение, которое можно послушать.",
    "uk": "Час починати. Ось нове речення, яке можна послухати.",
}
ID = re.compile(r"[a-f0-9]{32}\Z")
DEFAULT_MODEL = RUNTIME / "parakeet-v3"
MIN_PROOF_AGREEMENT = 0.65


def new_id():
    return uuid4().hex


def entries(path):
    with path.open(encoding="utf-8") as file:
        for line in file:
            yield json.loads(line)


def record_entries(path, values):
    staging = path.with_suffix(".part")
    with staging.open("w", encoding="utf-8") as file:
        for value in values:
            file.write(json.dumps(value, ensure_ascii=False) + "\n")
    os.replace(staging, path)


def check_id(value):
    if not isinstance(value, str) or not ID.fullmatch(value):
        raise ValueError("Invalid project, source or sample identifier.")
    return value


def build_variant_keys(selections):
    keys = {}
    for selection in selections:
        # Older combinations and queued jobs store method/profile keys.
        method = selection.partition("/")[0] if isinstance(selection, str) else None
        if method not in METHODS:
            raise ValueError("Choose a known training method.")
        keys[f"{method}/{MAXIMUM_PROFILE}"] = None
    return list(keys)


def file_label(text):
    sanitized = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "-", text).strip(" .")
    return sanitized[:70] or "Voice"


def output_directory(folder, label):
    parent = Path(folder)
    if not parent.is_absolute() or not parent.is_dir():
        raise ValueError("Choose an existing absolute output folder.")
    for number in range(1, 100000):
        path = parent / (label if number == 1 else f"{label} ({number})")
        try:
            path.mkdir()
            return path
        except FileExistsError:
            continue
    raise ValueError("This folder already contains too many exports with the same name.")


def transcript_file(project, wav_manifest, aligned, destination, levels, check):
    sources = {source["id"]: source["name"] for source in project["sources"]}
    alignment = {row["id"]: row["labels"] for row in entries(aligned)} if aligned.is_file() and "phone" in levels else {}
    source_id = None
    with destination.open("x", encoding="utf-8", newline="\n") as output:
        if levels:
            output.write("Times for recordings refer to the original source. Times for LJSpeech refer to each original clip.\n")
        for row in entries(wav_manifest):
            check()
            if not levels:
                output.write(row["text"] + "\n")
                continue
            if row["source"] != source_id:
                source_id = row["source"]
                output.write(f"\nSource: {sources[source_id]}\n")
            if row.get("dataset_id"):
                output.write(f"Original clip: {row['dataset_id']}\n")
            offset = row["start_sample"] / RATE
            end = row["end_sample"] / RATE
            window = f" [{offset:.3f}–{end:.3f} s]" if "segment" in levels else ""
            output.write(f"{row['id']}{window} {row['text']}\n")
            for word in row.get("words", []):
                if "word" in levels:
                    output.write(f"  Word [{word['start']:.3f}–{word['end']:.3f} s] {word['text']}\n")
                if "token" in levels:
                    for token in word["tokens"]:
                        output.write(f"    Token [{token['start']:.3f}–{token['end']:.3f} s] {token['text']}\n")
            for name, first, last in alignment.get(row["id"], []):
                if offset + last <= end + 0.02 and first < last:
                    if name.startswith("p") and re.fullmatch(r"(?:[0-9a-f]{6})+", name[1:]):
                        name = "".join(chr(int(name[index:index + 6], 16)) for index in range(1, len(name), 6))
                    output.write(f"  Phone [{offset + first:.3f}–{min(end, offset + last):.3f} s] {name}\n")
    return str(destination)


class Projects:
    def __init__(self, directory):
        self.store = Path(directory).resolve()
        self.store.mkdir(exist_ok=True, parents=True)
        self.lock = RLock()

    def directory(self, id_):
        return self.store / check_id(id_)

    def get(self, id_):
        path = self.directory(id_) / "project.json"
        if not path.is_file():
            raise ValueError("Voice project does not exist.")
        return self._project_paths(read_json(path), saving=False)

    def list(self):
        return sorted((self.get(path.parent.name) for path in self.store.glob("*/project.json")),
                      key=lambda project: (project["name"].casefold(), project["id"]))

    def create(self, name):
        name = self.name(name)
        id_ = new_id()
        path = self.directory(id_)
        (path / "sources").mkdir(parents=True)
        state = {"id": id_, "name": name, "created": now(), "language": "auto", "device": "auto",
                 "vad": True, "sources": [], "revision": 0, "prepared": None, "variants": {},
                 "presets": {}, "default": None, "autoExport": None}
        self.save(state)
        return state

    def save(self, data):
        write_json(self.directory(data["id"]) / "project.json", self._project_paths(data, saving=True))

    def _project_paths(self, data, saving):
        project = self.directory(data["id"])

        def map_path(value):
            path = Path(value)
            if path.is_absolute():
                if path.is_relative_to(project):
                    path = path.relative_to(project)
                elif not saving:
                    # Releases before portable storage saved absolute paths below this project ID.
                    parts = path.parts
                    try:
                        project_place = parts.index(data["id"])
                    except ValueError as exc:
                        raise ValueError("An existing voice file has an invalid project path.") from exc
                    path = Path(*parts[project_place + 1:])
            if path.is_absolute() or ".." in path.parts or not path.parts:
                raise ValueError("Voice files must remain within their project folder.")
            return path.as_posix() if saving else str(project / path)

        updated = dict(data)
        if data["prepared"]:
            prepared = dict(data["prepared"])
            for key in ("directory", "wav_directory"):
                if prepared.get(key):
                    prepared[key] = map_path(prepared[key])
            updated["prepared"] = prepared
        updated["variants"] = {key: {**variant, "proof": map_path(variant["proof"])} if variant.get("proof") else variant
                               for key, variant in data["variants"].items()}
        if settings := data.get("autoExport"):
            output_folder = store_output_folder if saving else load_output_folder
            updated["autoExport"] = {**settings, "folder": output_folder(settings["folder"])}
        return updated

    @staticmethod
    def name(name):
        if not isinstance(name, str) or not name.strip() or len(name.strip()) > 120:
            raise ValueError("Enter a name between 1 and 120 characters.")
        return name.strip()

    def change(self, id_, **updates):
        with self.lock:
            data = self.get(id_)
            if "name" in updates:
                data["name"] = self.name(updates["name"])
            for field in ("language", "device", "vad", "autoExport"):
                if field in updates and updates[field] != data[field]:
                    if field in {"language", "device", "vad"}:
                        if not data.pop("_revised", False):
                            self.invalidate(data)
                            data["_revised"] = True
                    data[field] = updates[field]
            data.pop("_revised", None)
            self.save(data)
            return data

    @staticmethod
    def invalidate(project):
        project["revision"] += 1
        project["prepared"] = None
        for stored in project["variants"].values():
            if stored["state"] in {"ready", "review"}:
                stored["state"] = "outdated"

    def add_source(self, id_, name, length, fingerprint=None):
        if not isinstance(name, str):
            raise ValueError("Choose a supported audio, video or LJSpeech ZIP file.")
        name = Path(name).name.replace("\\", "/").rpartition("/")[2]
        suffix = Path(name).suffix.casefold()
        if not name or not isinstance(length, int) or length <= 0 or suffix not in FORMATS | {".zip"}:
            raise ValueError("Choose a supported audio, video or LJSpeech ZIP file.")
        if fingerprint is not None and (not isinstance(fingerprint, str) or
                                        not re.fullmatch(r"[a-f0-9]{64}", fingerprint)):
            raise ValueError("The upload fingerprint is invalid.")
        with self.lock:
            project = self.get(id_)
            for source in project["sources"]:
                if (not source["complete"] and source["name"] == name and source["length"] == length and
                        source.get("fingerprint") == fingerprint):
                    remaining = length - self.upload_offset(id_, source["id"])
                    if remaining > shutil.disk_usage(self.directory(id_)).free:
                        raise ValueError("Insufficient space for the rest of the original file.")
                    return source
            if length > shutil.disk_usage(self.directory(id_)).free:
                raise ValueError("Insufficient space for the original file.")
            source = {"id": new_id(), "name": name, "length": length, "suffix": suffix,
                      "complete": False, "dataset": suffix == ".zip", "fingerprint": fingerprint}
            project["sources"].append(source)
            self.save(project)
            return source

    def source_file(self, project, source):
        return self.directory(project) / "sources" / (check_id(source["id"]) + source["suffix"])

    def upload(self, id_, source_id, offset, data):
        with self.lock:
            project = self.get(id_)
            source = next((item for item in project["sources"] if item["id"] == source_id), None)
            if source is None:
                raise ValueError("Unknown upload.")
            path = self.source_file(id_, source)
            staging = path.with_suffix(".part")
            if source["complete"]:
                return source["length"]
            if path.exists() and path.stat().st_size == source["length"]:
                size = source["length"]
            else:
                size = staging.stat().st_size if staging.is_file() else 0
                if offset != size:
                    return size
                if size + len(data) > source["length"]:
                    raise ValueError("Upload exceeds the declared file size.")
                with staging.open("ab") as output:
                    output.write(data)
                size += len(data)
                if size == source["length"]:
                    staging.replace(path)
            if size == source["length"]:
                self.invalidate(project)
                source["complete"] = True
                self.save(project)
            return size

    def upload_offset(self, id_, source_id):
        project = self.get(id_)
        source = next((item for item in project["sources"] if item["id"] == source_id), None)
        if source is None:
            raise ValueError("Unknown upload.")
        staging = self.source_file(id_, source).with_suffix(".part")
        return source["length"] if source["complete"] else staging.stat().st_size if staging.is_file() else 0

    def prepare(self, project, check, report):
        id_ = project["id"]
        path = self.directory(id_)
        if project["prepared"] is not None:
            return self.finish_automatic_transcript(project, check, report)
        sources = [item for item in project["sources"] if item["complete"]]
        if not sources:
            raise ValueError("Upload at least one complete recording or LJSpeech dataset.")
        directory = path / "prepared" / str(project["revision"])
        directory.mkdir(parents=True, exist_ok=True)
        wavs = directory / "wavs"
        wavs.mkdir(exist_ok=True)
        manifests = []
        languages = Counter()
        asr_settings = None
        for index, source in enumerate(sources, 1):
            check()
            source_id = source["id"]
            original = self.source_file(id_, source)
            report(f"Preparing source {index} of {len(sources)}", index - 1, len(sources), name=source["name"])
            if source["dataset"]:
                native = path / "datasets" / source_id
                manifest = import_ljspeech(original, native, source_id, project["language"], check, report)
            else:
                data = path / "recordings" / source_id
                data.mkdir(parents=True, exist_ok=True)
                normalized = audio_conversion(original, data / "audio.wav", check, report)
                asr = data / f"asr-{project['device']}-{MODEL_REVISION[:8]}"
                key = source_id + "-clips"
                native = directory / key
                manifest = native / "clips.jsonl"
                try:
                    if not manifest.is_file():
                        command = [sys.executable, "-m", "fvoice.transcribe", normalized, asr, "--model",
                                   DEFAULT_MODEL, "--device", project["device"], "--clips", native,
                                   "--source-id", source_id, "--language", project["language"]]
                        if not project["vad"]:
                            command.append("--no-vad")
                        run_progress(command, check, report)
                finally:
                    if (asr / "asr.json").is_file():
                        asr_settings = read_json(asr / "asr.json")
            count = 0
            for row in entries(manifest):
                check()
                name = row["id"] + ".wav"
                target = wavs / name
                if not target.is_file():
                    try:
                        os.link(native / "wavs" / name, target)
                    except OSError:
                        shutil.copyfile(native / "wavs" / name, target)
                count += 1
            row_language = next(entries(manifest))["language"]
            if row_language == "auto" or project["language"] == "auto" and source["dataset"]:
                from itertools import islice
                row_language = identify_language([[{"text": row["text"]}] for row in islice(entries(manifest), 40)])
            languages[row_language] += count
            manifests.append(manifest)
        language = project["language"] if project["language"] != "auto" else languages.most_common(1)[0][0]
        if len(languages) > 1 and project["language"] == "auto":
            raise ValueError("The sources have different detected languages. Choose a language explicitly or use separate voices.")
        record_entries(directory / "clips.jsonl", (dict(row, language=language)
                       for manifest in manifests for row in entries(manifest)))
        project["prepared"] = {"directory": str(directory), "language": language,
                               "clips": sum(languages.values()), "asr": asr_settings,
                               "engine_id": id_ + "-" + str(project["revision"])}
        if project["autoExport"]:
            project["prepared"]["automatic_transcript_pending"] = True
        self.save(project)
        return self.finish_automatic_transcript(project, check, report)

    def finish_automatic_transcript(self, project, check, report):
        prepared = project["prepared"]
        if prepared.get("automatic_transcript_pending"):
            if settings := project["autoExport"]:
                report("Saving the automatic transcript export")
                self.export(project["id"], settings["folder"], "transcript", settings["levels"], check)
            prepared.pop("automatic_transcript_pending")
            self.save(project)
        return project

    def revise_clips(self, id_, edits, revision=None):
        if not isinstance(edits, list) or not edits:
            raise ValueError("Edit at least one clip before saving.")
        corrections = {}
        for edit in edits:
            if not isinstance(edit, dict) or not isinstance(edit.get("clip"), str):
                raise ValueError("Each correction needs a clip identifier.")
            clip, text = edit["clip"], edit.get("text")
            if clip in corrections:
                raise ValueError("Each clip can be corrected once per save.")
            if not isinstance(text, str) or not (normalized := " ".join(text.split())):
                raise ValueError("The clip text must not be empty.")
            corrections[clip] = normalized
        with self.lock:
            current = self.get(id_)
            if revision is not None and revision != current["revision"]:
                raise ValueError("The transcript has changed. Reload the page before saving your corrections.")
            prepared = current["prepared"]
            if prepared is None:
                raise ValueError("Prepare the audio first.")
            original_manifest = Path(prepared["directory"]) / "clips.jsonl"
            original = {row["id"]: row["text"] for row in entries(original_manifest) if row["id"] in corrections}
            if corrections.keys() != original.keys():
                raise ValueError("One of the clips is not in this project's transcript.")
            corrections = {clip: text for clip, text in corrections.items() if text != original[clip]}
            if not corrections:
                return current
            self.invalidate(current)
            destination = self.directory(id_) / "prepared" / str(current["revision"])
            destination.mkdir(parents=True, exist_ok=True)
            record_entries(destination / "clips.jsonl", (dict(row, text=corrections[row["id"]], words=[])
                           if row["id"] in corrections else row for row in entries(original_manifest)))
            current["prepared"] = {**prepared, "directory": str(destination),
                                   "wav_directory": str(prepared_wavs(prepared)),
                                   "engine_id": id_ + "-" + str(current["revision"])}
            self.save(current)
            return current

    def build(self, project, variants, check, report, force=(), job_id=None):
        variants = build_variant_keys(variants)
        force = set(build_variant_keys(force))
        project = self.prepare(project, check, report)
        data = project["prepared"]
        directory = Path(data["directory"])
        completed = []
        review = []
        failures = {}
        recognizer = None
        reference = LANGUAGE_CHECKS[data["language"]]
        with ExitStack() as processes:
            processes.callback(refresh_nvda, self)
            for index, key in enumerate(variants, 1):
                check()
                method, quality = key.split("/")
                old = project["variants"].get(key)
                previous = old if old and old["state"] in {"ready", "review"} else None
                trained_acoustic = acoustic_path(previous) if method == "neural" and previous else None
                upgrade = method == "neural" and previous and (
                    not trained_acoustic or not trained_acoustic.is_file() or
                    (previous.get("metrics") or {}).get("acoustic_model") != RECORDING_MODEL_VERSION)
                if key not in force and not upgrade and previous and previous["engine_id"] == data["engine_id"]:
                    (completed if previous["state"] == "ready" else review).append(key)
                    continue
                label = METHODS[method]["name"]
                report(f"Training {label}", index - 1, len(variants), variant=key)
                variant = {"state": "running", "engine_id": data["engine_id"], "method": method, "profile": quality,
                           "language": data["language"], "installed": bool(old and old.get("installed"))}
                if key in force or upgrade:
                    variant["generation"] = job_id or new_id()
                project["variants"][key] = variant
                self.save(project)
                generation = variant_args(variant)
                suffix = f"-{variant['generation'][:8]}" if generation else ""
                proof = directory / f"{method}-{quality}{suffix}-proof.wav"
                files = ExitStack()
                try:
                    args = ("train", data["engine_id"], method, quality, data["language"],
                            linux_path(directory / "clips.jsonl"), linux_path(prepared_wavs(data)),
                            "--alignment", linux_path(directory / "phones.jsonl"), "--check-text", reference, *generation)
                    if method == "neural":
                        staging = Path(files.enter_context(TemporaryDirectory(prefix="neural-proof-", dir=directory)))
                        features, corpus = staging / "proof.npz", staging / "corpus.npz"
                        acoustic, rendered = staging / "acoustic.safetensors", staging / "proof.wav"
                        hybrid = project["variants"].get("hybrid/" + quality, {})
                        if hybrid.get("engine_id") == data["engine_id"] and hybrid.get("generation"):
                            args += ("--hybrid-generation", hybrid["generation"])
                        result = run_engine(*args, "--proof", linux_path(features), "--corpus", linux_path(corpus),
                                            "--keep-source-runs",
                                            check=check, report=report)
                        report("Learning speech timing from the original recordings", variant=key)
                        command = [sys.executable, "-m", "fvoice.recording_voice", str(corpus), str(acoustic)]
                        if project["device"] != "auto":
                            command += ["--device", project["device"]]
                        if trained_acoustic and trained_acoustic.is_file() and previous["engine_id"] == data["engine_id"]:
                            command += ["--timing-from", str(trained_acoustic)]
                        result.update(run_progress(command, check, report))
                        report("Rendering the validation speech from the selected recordings", variant=key)
                        result.update(run_progress([sys.executable, "-m", "fvoice.vocoder", "--render",
                                                    str(features), str(rendered), "--acoustic", str(acoustic)],
                                                   check, report))
                    else:
                        rendered = proof
                        result = run_engine(*args, "--proof", linux_path(proof), check=check, report=report)
                    if not rendered.is_file():
                        raise RuntimeError("The newly trained voice did not pass WAV validation.")
                    report(f"Checking intelligibility of {label}", variant=key)
                    try:
                        if recognizer is None:
                            command = [sys.executable, "-m", "fvoice.transcribe", "--proof-session",
                                       "--model", DEFAULT_MODEL, "--device", project["device"]]
                            recognizer = processes.enter_context(JobProcess(command, input_pipe=True))
                        reading = read_proof(recognizer, rendered, reference, check)
                        result["intelligibility"] = reading
                        accepted = reading["agreement"] >= MIN_PROOF_AGREEMENT
                        result["listening_check"] = "passed" if accepted else "review"
                    except (RuntimeError, ValueError, OSError) as exc:
                        accepted = False
                        result["listening_check"] = "unavailable"
                        variant["detail"] = f"The automatic listening check did not run: {exc}"
                    check()
                    if method == "neural":
                        weights = proof.with_suffix(".safetensors")
                        acoustic.replace(weights)
                        try:
                            rendered.replace(proof)
                        except OSError:
                            weights.unlink(missing_ok=True)
                            raise
                    variant.update(state="ready" if accepted else "review", metrics=result, created=now(), proof=str(proof))
                    (completed if accepted else review).append(key)
                except JobInterrupted as exc:
                    if previous:
                        project["variants"][key] = previous
                    else:
                        variant["state"] = "paused" if str(exc) == "pausing" else "cancelled"
                    self.save(project)
                    raise
                except Exception as exc:
                    detail = str(exc)[-4000:]
                    if method == "neural" and previous:
                        project["variants"][key] = previous
                    else:
                        variant.update(state="failed", detail=detail)
                    failures[key] = detail
                finally:
                    files.close()
                self.save(project)
        if failures and not (completed or review):
            raise RuntimeError("\n".join(f"{key}: {detail}" for key, detail in failures.items()))
        return {"completed": completed, "review": review, "failed": failures}

    def ready_variant(self, project, key, allow_review=False):
        variant = project["variants"].get(key)
        if not variant or (variant["state"] != "ready" and not (allow_review and variant["state"] == "review")):
            raise ValueError("Select a trained, current variant.")
        return variant

    def speak(self, project, key, text, destination=None, *, realtime=False):
        if not isinstance(text, str) or not text.strip() or len(text) > 25000 or "\0" in text:
            raise ValueError("Enter between 1 and 25,000 characters of text.")
        variant = self.ready_variant(project, key, allow_review=destination is None)
        directory = self.directory(project["id"]) / "samples"
        directory.mkdir(exist_ok=True)
        sample = new_id()
        document = directory / f"{sample}.txt"
        path = destination or directory / f"{sample}.wav"
        try:
            document.write_text(text, encoding="utf-8")
            args = ("speak", variant["engine_id"], variant["method"], variant["profile"], linux_path(document))
            if variant["method"] == "neural":
                from .vocoder import render

                with TemporaryDirectory(prefix="vocos-speech-", dir=directory) as temporary:
                    features = Path(temporary) / "speech.npz"
                    stats = run_engine(*args, linux_path(features), *variant_args(variant))
                    staged = features.with_suffix(".wav")
                    stats.update(render(features, staged, acoustic=acoustic_path(variant), realtime=realtime))
                    staged.replace(path)
            else:
                stats = run_engine(*args, linux_path(path), *variant_args(variant))
        finally:
            document.unlink(missing_ok=True)
        if destination is None:
            write_json(directory / f"{sample}.json", {"engine_id": variant["engine_id"], "variant": key,
                                                     "generation": variant.get("generation")})
        return path, stats

    def export(self, id_, folder, kind, levels, check):
        project = self.get(id_)
        if not project["prepared"]:
            raise ValueError("There is no prepared transcript for this voice.")
        data = project["prepared"]
        directory = Path(data["directory"])
        output = output_directory(folder, file_label(project["name"]) + " - " +
                                  ("LJSpeech" if kind == "dataset" else "Transcript"))
        destination = output / ("LJSpeech.zip" if kind == "dataset" else
                                "transcript-timed.txt" if levels else "transcript.txt")
        try:
            if kind == "transcript":
                transcript_file(project, directory / "clips.jsonl", directory / "phones.jsonl",
                                destination, levels, check)
            else:
                export_ljspeech(destination, entries(directory / "clips.jsonl"), prepared_wavs(data), check)
        except JobInterrupted:
            destination.unlink(missing_ok=True)
            output.rmdir()
            raise
        return str(destination)

    def work(self, job, check, report):
        project = self.get(job["project"])
        settings = job["settings"]
        if settings.get("revision", project["revision"]) != project["revision"]:
            raise ValueError("This job belongs to an older project revision. Start a new job.")
        if job["action"] == "prepare":
            return self.prepare(project, check, report)["prepared"]
        if job["action"] == "build":
            return self.build(project, settings["variants"], check, report, settings.get("retrain", []), job["id"])
        if job["action"] == "export":
            return self.export(project["id"], load_output_folder(settings["folder"]), settings["kind"],
                               settings["levels"], check)
        if job["action"] == "units":
            from .units import export_units
            return export_units(self, project, load_output_folder(settings["folder"]), check, report, job["id"])
        raise ValueError("Unknown job type.")


def prepared_wavs(data):
    return Path(data.get("wav_directory") or Path(data["directory"]) / "wavs")


def variant_args(variant):
    generation = variant.get("generation")
    return ("--generation", generation) if generation else ()


def read_proof(recognizer, proof, reference, check):
    check()
    stream = recognizer.process.stdin
    try:
        stream.write(json.dumps([str(proof), reference]) + "\n")
        stream.flush()
    except BrokenPipeError:
        pass
    messages = []
    while line := recognizer.read(check):
        try:
            reply = json.loads(line)
        except ValueError:
            messages = [*messages[-8:], line.strip()]
            continue
        if isinstance(reply, dict):
            if "proof" in reply:
                return reply["proof"]
            if "proof_error" in reply:
                raise RuntimeError(reply["proof_error"])
    raise RuntimeError("\n".join(messages) or "The local speech recognizer exited.")


def run_engine(*args, check=None, report=None):
    controlled = check is not None
    command = engine_command("/usr/bin/nice", "-n", "5", "/usr/bin/python3", linux_path(ENGINE), *args,
                             stop_on_eof=controlled, check=check)
    return run_progress(command, check, report, stop_on_eof=controlled)


def refresh_nvda(projects):
    config = projects.store.parent / "nvda-voices.json"
    installed = {}
    for project in projects.list():
        for key, variant in project["variants"].items():
            if variant["state"] != "ready" or not variant["installed"]:
                continue
            choice = METHODS[variant["method"]]["name"]
            if variant["profile"] != MAXIMUM_PROFILE:
                choice = f"{choice} ({QUALITY[variant['profile']]})"
            installed[f"{project['id']}/{key}"] = {
                "name": f"{project['name']} — {choice}", "voice_name": project["name"],
                "variant_name": choice, "language": variant["language"], "default": key == project["default"],
                "version": f"{variant['engine_id']}/{variant.get('generation', '')}/{variant['created']}",
            }
    write_json(config, installed)
