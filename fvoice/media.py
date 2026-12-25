"""Local media conversion and safe, streaming LJSpeech import and export."""

import csv
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import zipfile

from .processes import JobProcess
from .transcribe import RATE, progress

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / ".runtime"
DATA = Path(os.environ.get("FVB_DATA", ROOT / "data")).resolve()
ENGINE = ROOT / "engine/voice.py"
ENGINE_PYTHON = "/opt/fvb/speech-v1/bin/python"
# Audio-only media demuxing, including large RIFF and RF64 recordings.
FORMATS = {".wav", ".flac", ".mp3", ".m4a", ".aac", ".ogg", ".opus", ".wma", ".aiff",
           ".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}
COPY_BUFFER = 2 * 1024**2


def linux_path(path):
    value = Path(path).resolve()
    if os.name != "nt":
        return str(value)
    for label, base in (("engine", ROOT / "engine"), ("data", DATA)):
        if value.is_relative_to(base):
            return f"/mnt/fvb/{label}/" + value.relative_to(base).as_posix()
    raise ValueError("The Festival engine can use files within the app's data and engine folders.")


def engine_command(*args, stop_on_eof=False, check=None):
    if stop_on_eof:
        args = ("/usr/bin/python3", linux_path(ENGINE.with_name("job.py")), *args)
    if os.name == "nt":
        from .guest import command
        return command(*args, check=check)
    return [str(value) for value in args]


def store_output_folder(value):
    folder = Path(value).resolve()
    return folder.relative_to(ROOT).as_posix() if folder.is_relative_to(ROOT) else str(folder)


def load_output_folder(value):
    return str(ROOT / value)


def wave_information(path):
    import soundfile as sf

    info = sf.info(str(path))
    if info.frames <= 0 or info.samplerate <= 0:
        raise ValueError("This WAV contains no audio samples.")
    if info.samplerate == RATE and info.channels == 1 and info.subtype == "PCM_16" and info.format in {"WAV", "RF64", "WAVEX"}:
        return info.frames
    raise ValueError("This WAV is not mono signed PCM16 at 22,050 Hz.")


def audio_conversion(source, target, cancel=None, report=None):
    try:
        if source.suffix.lower() == ".wav":
            wave_information(source)
            if target == source:
                return source
            if not target.exists():
                try:
                    os.link(source, target)
                    if report:
                        report("Using the original 22,050 Hz PCM WAV", source.stat().st_size, source.stat().st_size)
                    return target
                except OSError:
                    pass
                if shutil.disk_usage(target.parent).free < source.stat().st_size:
                    raise ValueError("Insufficient space for prepared audio.")
                staging = target.with_suffix(".part")
                with source.open("rb") as reader, staging.open("wb") as writer:
                    copied = 0
                    while block := reader.read(COPY_BUFFER):
                        if cancel:
                            cancel()
                        writer.write(block)
                        copied += len(block)
                        if report:
                            report("Copying 22,050 Hz PCM WAV", copied, source.stat().st_size)
                os.replace(staging, target)
            return target
    except (ValueError, RuntimeError) as exc:
        if "Insufficient space" in str(exc) or "no audio samples" in str(exc):
            raise

    binary = shutil.which("ffmpeg") if os.name != "nt" else None
    controlled = not binary and cancel is not None
    temporary = target.with_suffix(".part.wav")
    if target.is_file():
        wave_information(target)
        return target
    if binary:
        command = [binary]
        paths = [str(source), str(temporary)]
    else:
        command = engine_command("/usr/bin/ffmpeg", stop_on_eof=controlled, check=cancel)
        paths = [linux_path(source), linux_path(temporary)]
    args = [*command, "-hide_banner", "-nostdin", "-loglevel", "error", "-y", "-protocol_whitelist",
            "file,pipe", "-progress", "pipe:1", "-i", paths[0], "-map", "0:a:0", "-vn", "-ac", "1",
            "-ar", str(RATE), "-c:a", "pcm_s16le", "-rf64", "auto", paths[1]]
    with JobProcess(args, stop_on_eof=controlled, background=True) as process:
        failure = []
        while line := process.read(cancel):
            if line.startswith("out_time_us=") and report:
                microseconds = line.partition("=")[2].strip()
                if microseconds.isdigit():
                    report(f"Decoded {int(microseconds) // 1_000_000} seconds of audio", None, None)
            elif "=" not in line:
                failure.append(line.strip())
                failure = failure[-12:]
        if process.wait(cancel):
            raise ValueError(f"Could not decode {source.name}: {' '.join(failure)}")
    wave_information(temporary)
    os.replace(temporary, target)
    return target


def inspect_zip(archive):
    paths = {}
    normal_names = set()
    for member in archive.infolist():
        name = member.filename
        parts = name.rstrip("/").split("/")
        if ("\\" in name or ":" in name or not all(parts) or
                any(part in {".", ".."} for part in parts) or
                stat.S_ISLNK(member.external_attr >> 16) or member.flag_bits & 1):
            raise ValueError(f"Unsafe or encrypted ZIP member {name!r}.")
        if name.rstrip("/").casefold() in normal_names:
            raise ValueError(f"The ZIP contains a duplicate path {name!r}.")
        normal_names.add(name.rstrip("/").casefold())
        if not member.is_dir():
            paths[PurePosixPath(name)] = member
    manifests = [path for path in paths if path.name == "metadata.csv"]
    if len(manifests) != 1:
        raise ValueError("The ZIP must contain a single metadata.csv with wavs next to it.")
    return paths, manifests[0]


def import_ljspeech(source, destination, source_id, language, cancel=None, report=None):
    destination.mkdir(parents=True, exist_ok=True)
    wav_dir = destination / "wavs"
    staging = destination / "archive-audio"
    staging.mkdir(exist_ok=True)
    wav_dir.mkdir(exist_ok=True)
    manifest_path = destination / "clips.jsonl"
    if manifest_path.exists():
        return manifest_path
    with zipfile.ZipFile(source) as archive:
        paths, metadata = inspect_zip(archive)
        root = metadata.parent
        with archive.open(paths[metadata]) as raw:
            rows = list(csv.reader(io.TextIOWrapper(raw, encoding="utf-8-sig", newline=""), delimiter="|"))
        members = []
        ids = set()
        for line, row in enumerate(rows, 1):
            if not row:
                continue
            if len(row) not in {2, 3}:
                raise ValueError(f"metadata.csv row {line} needs 2 or 3 columns.")
            source_clip, written = row[0].strip(), (row[2].strip() if len(row) == 3 else "") or row[1].strip()
            if (not source_clip or source_clip in {".", ".."} or
                    any(ch in source_clip for ch in '\\/:*?"<>|\0')):
                raise ValueError(f"Invalid clip identifier at metadata.csv row {line}.")
            if source_clip.casefold() in ids or not written:
                raise ValueError(f"Duplicate ID or empty transcription at metadata.csv row {line}.")
            ids.add(source_clip.casefold())
            path = root / "wavs" / f"{source_clip}.wav"
            if path not in paths:
                raise ValueError(f"Audio file missing for metadata.csv row {line}: {path.name}.")
            members.append((source_clip, written, paths[path]))
        if not members:
            raise ValueError("The LJSpeech dataset contains no labelled clips.")
        unlisted = [path for path in paths if path.parent == root / "wavs" and
                    path.suffix.casefold() == ".wav" and path.stem.casefold() not in ids]
        if unlisted:
            raise ValueError(f"The archive has WAV files without metadata, including {unlisted[0].name}.")
        expected = sum(member.file_size for _, _, member in members)
        existing = sum(path.stat().st_size for path in wav_dir.glob("*.wav"))
        if expected > shutil.disk_usage(destination).free + existing:
            raise ValueError("Insufficient disk space for the LJSpeech archive's uncompressed audio.")
        temporary = manifest_path.with_suffix(".part")
        with temporary.open("w", encoding="utf-8") as manifest:
            for index, (id_, written, member) in enumerate(members, 1):
                if cancel:
                    cancel()
                clip_id = f"{source_id}-{index:07d}"
                clip = wav_dir / f"{clip_id}.wav"
                if not clip.exists():
                    original = staging / clip.name
                    with archive.open(member) as reader, original.open("wb") as output:
                        while block := reader.read(COPY_BUFFER):
                            if cancel:
                                cancel()
                            output.write(block)
                    audio_conversion(original, clip, cancel=cancel)
                    original.unlink()
                frames = wave_information(clip)
                manifest.write(json.dumps({"id": clip_id, "text": written, "source": source_id,
                                           "dataset_id": id_, "start_sample": 0, "end_sample": frames,
                                           "language": language, "words": []}, ensure_ascii=False) + "\n")
                if report:
                    report("Validating LJSpeech clips", index, len(members))
        os.replace(temporary, manifest_path)
    return manifest_path


def export_ljspeech(destination, entries, wav_dir, check):
    temporary = destination.with_suffix(".part")
    filenames = []
    try:
        with zipfile.ZipFile(temporary, "w", allowZip64=True) as archive:
            with io.TextIOWrapper(archive.open("metadata.csv", "w", force_zip64=True), encoding="utf-8",
                                  newline="") as handle:
                writer = csv.writer(handle, delimiter="|", lineterminator="\n")
                for entry in entries:
                    check()
                    writer.writerow((entry["id"], entry["text"], entry["text"]))
                    filenames.append(entry["id"] + ".wav")
            for name in filenames:
                with (wav_dir / name).open("rb") as source, archive.open(f"wavs/{name}", "w", force_zip64=True) as output:
                    while block := source.read(COPY_BUFFER):
                        check()
                        output.write(block)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
