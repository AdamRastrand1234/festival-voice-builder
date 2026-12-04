"""Download and validate the official, unquantized NVIDIA Parakeet checkpoint."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import shutil
import subprocess
import time

from .transcribe import MODEL_ID, MODEL_REVISION

SIZE = 2508311120
SHA256 = "3a2026366188c8c68598edbbff92f8d11590a08e0ae2e6775544e7b07d6a5e11"
BLOCK_SIZE = 32 * 1024**2
FILES = ("config.json", "generation_config.json", "processor_config.json", "tokenizer.json",
         "tokenizer_config.json", "README.md")


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def download(url, destination, expected=None, bounds=None):
    temporary = destination.with_suffix(destination.suffix + ".part")
    if destination.is_file() and (expected is None or destination.stat().st_size == expected):
        return
    cmd = ["curl.exe" if shutil.which("curl.exe") else "curl", "--fail", "--silent", "--show-error", "--location",
           "--connect-timeout", "15", "--max-time", "150", "--speed-limit", "1024", "--speed-time", "30",
           "--output", str(temporary)]
    if bounds:
        cmd += ["--range", f"{bounds[0]}-{bounds[1]}", "--max-filesize", str(expected)]
    for attempt in range(4):
        result = subprocess.run([*cmd, url], capture_output=True)
        if result.returncode == 0 and (expected is None or temporary.stat().st_size == expected):
            temporary.replace(destination)
            return
        time.sleep(2**attempt)
    raise RuntimeError(f"Download failed for {destination.name}: "
                       f"{result.stderr.decode(errors='replace').strip()}")


def install(directory, seed=None):
    directory.mkdir(parents=True, exist_ok=True)
    temporary_dir = directory / "download"
    checkpoint = directory / "model.safetensors"
    address = f"https://huggingface.co/{MODEL_ID}/resolve/{MODEL_REVISION}"
    for name in FILES:
        download(f"{address}/{name}", directory / name)
    if checkpoint.is_file() and checkpoint.stat().st_size == SIZE and sha256(checkpoint) == SHA256:
        print(f"Verified {MODEL_ID} at {checkpoint}", flush=True)
        return
    if shutil.disk_usage(directory).free < SIZE * 2 + 512 * 1024**2:
        raise RuntimeError("Free at least 5.2 GB to download and verify Parakeet.")
    temporary_dir.mkdir(exist_ok=True)
    entries = [(start, min(SIZE, start + BLOCK_SIZE) - 1,
                temporary_dir / f"{start:012d}.chunk") for start in range(0, SIZE, BLOCK_SIZE)]
    if seed and seed.is_file():
        with seed.open("rb") as source:
            for first, last, name in entries:
                chunk = source.read(last - first + 1)
                if len(chunk) != last - first + 1:
                    break
                if not name.exists():
                    name.write_bytes(chunk)

    def fetch(entry):
        first, last, name = entry
        download(f"{address}/model.safetensors?download=true&fvb_range={first}", name,
                 last - first + 1, (first, last))

    with ThreadPoolExecutor(max_workers=6) as pool:
        for done, _ in enumerate(pool.map(fetch, entries), 1):
            if done % 4 == 0 or done == len(entries):
                print(f"Downloaded {done} of {len(entries)} checkpoint blocks", flush=True)
    assembled = temporary_dir / "combined.part"
    with assembled.open("wb") as target:
        for _, _, path in entries:
            with path.open("rb") as block:
                shutil.copyfileobj(block, target, 4 * 1024**2)
    if sha256(assembled) != SHA256:
        assembled.unlink(missing_ok=True)
        for _, _, path in entries:
            path.unlink(missing_ok=True)
        raise RuntimeError("The assembled NVIDIA checkpoint failed SHA-256 verification. Run installation again.")
    assembled.replace(checkpoint)
    for _, _, path in entries:
        path.unlink()
    temporary_dir.rmdir()
    print(f"Verified {MODEL_ID} at {checkpoint}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("destination", type=Path)
    parser.add_argument("--seed", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    install(args.destination, args.seed)
