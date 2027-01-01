"""Listen to or export the real, indexed source recordings used by unit selection."""

import csv
import io
from itertools import islice
import math
from pathlib import Path
import shutil
from threading import Lock
import wave

from .media import linux_path
from .projects import METHODS, QUALITY, entries, file_label, prepared_wavs, run_engine, variant_args
from .transcribe import RATE, read_json, write_json

_index_lock = Lock()
# Previous lists included ignored CLUNITS rows and missed split MultiSyn pauses.
UNIT_INDEX_VERSION = 2


def variant_index(project, key, check=None):
    data = project["prepared"]
    variant = project["variants"].get(key)
    if not data or not variant or variant["state"] != "ready" or not METHODS[variant["method"]].get("units"):
        raise ValueError("Choose a current trained variant with recorded audio units.")
    directory = Path(data["directory"])
    suffix = f"-{variant['generation'][:8]}" if variant.get("generation") else ""
    index = directory / f"units-{variant['method']}-{variant['profile']}{suffix}.jsonl"
    count = index.with_suffix(".json")
    with _index_lock:
        metadata = read_json(count) if count.is_file() else {}
        if not index.is_file() or metadata.get("version") != UNIT_INDEX_VERSION:
            result = run_engine("units", variant["engine_id"], variant["method"], variant["profile"],
                                linux_path(index), *variant_args(variant), check=check)
            metadata = {"version": UNIT_INDEX_VERSION, "count": result["count"]}
            write_json(count, metadata)
    return index, metadata["count"]


def unit_page(project, key, query, offset):
    index, _ = variant_index(project, key)
    search = query.casefold().strip()
    filtered = (row for row in entries(index) if search in row["label"].casefold() or search in row["id"].casefold())
    rows = list(islice(filtered, offset, offset + 31))
    clips = clip_metadata(project)
    for row in rows:
        location = clips.get(row["clip"])
        row["source"] = location["source"] if location else row["clip"]
    return {"units": rows[:30], "more": len(rows) > 30}


def clip_metadata(project):
    original = {item["id"]: item["name"] for item in project["sources"]}
    manifest = Path(project["prepared"]["directory"]) / "clips.jsonl"
    return {item["id"]: {"source": original[item["source"]] + (" / " + item["dataset_id"] if item.get("dataset_id") else ""),
                          "offset": item["start_sample"] / RATE} for item in entries(manifest)}


def write_unit(project, row, output):
    source = prepared_wavs(project["prepared"]) / f"{row['clip']}.wav"
    with wave.open(str(source), "rb") as reader:
        if (reader.getframerate(), reader.getnchannels(), reader.getsampwidth()) != (RATE, 1, 2):
            raise ValueError("The recorded unit source is not PCM16 mono at 22,050 Hz.")
        first = max(0, min(reader.getnframes() - 1, round(row["first"] * RATE)))
        last = min(reader.getnframes(), max(first + 1, round(row["last"] * RATE)))
        reader.setpos(first)
        with wave.open(output, "wb") as writer:
            writer.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
            writer.writeframes(reader.readframes(last - first))
    return first / RATE, last / RATE


def unit_audio(project, key, number):
    index, _ = variant_index(project, key)
    if number < 1:
        raise ValueError("Unknown unit number.")
    unit = next(islice(entries(index), number - 1, number), None)
    if unit is None:
        raise ValueError("The recorded unit is no longer available.")
    buffer = io.BytesIO()
    write_unit(project, unit, buffer)
    return buffer.getvalue()


def export_units(_projects, project, folder, check, report, job_id=None):
    methods = [(key, variant) for key, variant in project["variants"].items()
               if variant["state"] == "ready" and METHODS[variant["method"]].get("units")]
    if not methods:
        raise ValueError("There are no ready variants with recorded audio units.")
    root = Path(folder)
    if not root.is_dir() or not root.is_absolute():
        raise ValueError("Choose an existing Windows output folder.")
    suffix = f" ({job_id[:8]})" if job_id else ""
    destination = root / (file_label(project["name"]) + " - Audio Units" + suffix)
    destination.mkdir(exist_ok=bool(job_id))
    indexes = []
    estimate = 0
    for key, variant in methods:
        check()
        report("Reading the recorded unit database", variant=key)
        index, count = variant_index(project, key, check)
        duration = sum(row["last"] - row["first"] for row in entries(index))
        estimate += count * 4096 + math.ceil(duration * RATE * 2)
        indexes.append((variant, index, count))
    if shutil.disk_usage(destination).free < estimate:
        raise ValueError(f"The recorded unit export needs about {estimate / 1024**3:.2f} GiB including file overhead.")
    total = sum(count for _, _, count in indexes)
    done = 0
    clips = clip_metadata(project)
    for variant, index, _ in indexes:
        meta = METHODS[variant["method"]]
        directory = destination / meta["family"] / file_label(meta["name"]) / file_label(QUALITY[variant["profile"]])
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "units.csv.part").open("w", newline="", encoding="utf-8-sig") as file:
            listing = csv.writer(file)
            listing.writerow(("Filename", "Voice", "Method", "Quality", "Unit ID", "IPA", "Context",
                              "Original source", "Start (s)", "End (s)", "Prepared clip"))
            for row in entries(index):
                check()
                file_name = f"{row['index']:08d}-{file_label(row['id'])}.wav"
                path = directory / file_name
                if not path.exists():
                    temporary = path.with_suffix(".part")
                    first, last = write_unit(project, row, str(temporary))
                    temporary.replace(path)
                else:
                    first = max(0, round(row["first"] * RATE)) / RATE
                    with wave.open(str(path), "rb") as file_in:
                        last = first + file_in.getnframes() / RATE
                original = clips[row["clip"]]
                first += original["offset"]
                last += original["offset"]
                listing.writerow((file_name, project["name"], meta["name"], QUALITY[variant["profile"]],
                                  row["id"], row["label"], " ".join(row["context"]), original["source"],
                                  f"{first:.6f}", f"{last:.6f}", row["clip"]))
                done += 1
                if done % 100 == 1 or done == total:
                    report("Exporting recorded WAV units", done, total, folder=str(destination))
        (directory / "units.csv.part").replace(directory / "units.csv")
    return {"folder": str(destination), "count": done, "estimated_bytes": estimate}
