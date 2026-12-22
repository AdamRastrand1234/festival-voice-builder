"""Download and verify the official Klang Pianissimo ONNX export."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import shutil
import subprocess
import time

from .pianissimo import CUDA_MODEL_FILES, MODEL_EXPORT, MODEL_FILES, MODEL_REVISION

BLOCK_SIZE = 32 * 1024**2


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


def download_checkpoint(url, checkpoint, size, digest):
    temporary_dir = checkpoint.with_suffix(".download")
    temporary_dir.mkdir(exist_ok=True)
    entries = [(start, min(size, start + BLOCK_SIZE) - 1,
                temporary_dir / f"{start:012d}.chunk") for start in range(0, size, BLOCK_SIZE)]
    remaining = sum(last - first + 1 for first, last, path in entries
                    if not path.is_file() or path.stat().st_size != last - first + 1)
    if shutil.disk_usage(checkpoint.parent).free < size + remaining:
        raise RuntimeError("Free more disk space to download and verify Pianissimo.")

    def fetch(entry):
        first, last, name = entry
        download(f"{url}?download=true&fvb_range={first}", name,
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
    if sha256(assembled) != digest:
        assembled.unlink(missing_ok=True)
        for _, _, path in entries:
            path.unlink(missing_ok=True)
        raise RuntimeError(f"{checkpoint.name} failed SHA-256 verification. Run installation again.")
    assembled.replace(checkpoint)
    for _, _, path in entries:
        path.unlink()
    temporary_dir.rmdir()


def install(directory, cuda=False):
    directory.mkdir(parents=True, exist_ok=True)
    address = f"https://huggingface.co/{MODEL_EXPORT}/resolve/{MODEL_REVISION}"
    files = MODEL_FILES | CUDA_MODEL_FILES if cuda else MODEL_FILES
    for name, (size, digest) in files.items():
        target = directory / name
        if target.is_file() and target.stat().st_size == size and sha256(target) == digest:
            continue
        url = f"{address}/{name}"
        if size > BLOCK_SIZE:
            download_checkpoint(url, target, size, digest)
        else:
            staging = target.with_suffix(target.suffix + ".unverified")
            download(url, staging, size)
            if sha256(staging) != digest:
                staging.unlink(missing_ok=True)
                raise RuntimeError(f"{name} failed SHA-256 verification. Run installation again.")
            staging.replace(target)
    print(f"Verified {MODEL_EXPORT} at {directory}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("destination", type=Path)
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    install(args.destination, args.cuda)
