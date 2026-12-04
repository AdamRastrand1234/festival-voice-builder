"""Build a user-supplied Cambridge HTK source archive in the private Linux engine."""

import hashlib
import os
from pathlib import Path, PurePosixPath
import pwd
import re
import shutil
import subprocess
import tarfile
from tempfile import TemporaryDirectory

TOOLS = ("HCopy", "HCompV", "HInit", "HRest", "HERest", "HHEd", "HVite")
MAX_SOURCE_BYTES = 128 * 1024**2


def extract_source(archive, directory):
    directory.mkdir()
    remaining = MAX_SOURCE_BYTES
    try:
        with tarfile.open(archive, "r|*") as source:
            for number, member in enumerate(source):
                name = PurePosixPath(member.name)
                if (name.is_absolute() or ".." in name.parts or "\\" in member.name
                        or not (member.isdir() or member.isfile())):
                    raise ValueError("The HTK archive contains an unsafe entry.")
                if number >= 10000 or member.size > remaining:
                    raise ValueError("The HTK source archive exceeds the expected size.")
                path = directory.joinpath(*name.parts)
                if member.isdir():
                    path.mkdir(parents=True, exist_ok=True)
                    continue
                remaining -= member.size
                path.parent.mkdir(parents=True, exist_ok=True)
                with source.extractfile(member) as original, path.open("xb") as extracted:
                    shutil.copyfileobj(original, extracted)
                path.chmod(0o755 if member.mode & 0o111 else 0o644)
    except (tarfile.TarError, EOFError, FileExistsError) as exc:
        raise ValueError("Choose the HTK 3.4.1 Linux/Unix source archive from Cambridge.") from exc
    for candidate in (directory, *(path for path in directory.iterdir() if path.is_dir())):
        if all((candidate / file).is_file()
               for file in ("configure", "HTKLib/HShell.c", "HTKTools/HCopy.c", "HTKTools/HVite.c")):
            return candidate
    raise ValueError("The archive does not contain HTK 3.4.1 Linux/Unix build sources.")


def validate_tools(prefix, restricted, log):
    for directory in (prefix / "bin.linux", prefix / "bin"):
        if all((directory / tool).is_file() for tool in TOOLS):
            for tool in ("HCopy", "HVite"):
                version = subprocess.run([*restricted, directory / tool, "-V"], cwd="/", capture_output=True,
                                         text=True, errors="replace", timeout=10, check=False)
                log.write(version.stdout + version.stderr)
                if not re.search(rf"\b{tool}\s+3\.4\.1\b", version.stdout + version.stderr):
                    raise ValueError(f"{tool} did not report Cambridge HTK version 3.4.1.")
            return directory
    raise ValueError("The HTK build did not install all required acoustic tools.")


def install(archive, storage, report):
    account = pwd.getpwnam("nobody")
    storage.mkdir(mode=0o711, parents=True, exist_ok=True)
    with archive.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    installed = storage / digest
    with TemporaryDirectory(prefix=".build-", dir=storage) as name:
        staging = Path(name)
        staging.chmod(0o711)
        work = staging / "work"
        work.mkdir()
        restricted = ["/usr/sbin/runuser", "-u", account.pw_name, "--", "/usr/bin/env", "-i",
                      "PATH=/usr/bin:/bin", f"HOME={work}", "LC_ALL=C"]
        log_path = storage / (digest + ".log")
        with log_path.open("a", encoding="utf-8") as log:
            if installed.is_dir():
                binaries = validate_tools(installed, restricted, log)
            else:
                report("Opening the local Cambridge HTK source archive")
                source = extract_source(archive, work / "source")
                configure = source / "configure"
                script = configure.read_text(encoding="latin-1")
                configure.write_text(re.sub(r"(?<![\w-])-m32(?![\w-])", "-m64", script), encoding="latin-1")
                for path in (work, *work.rglob("*")):
                    os.chown(path, account.pw_uid, account.pw_gid)
                prefix = work / "installation"
                commands = (
                    ("Configuring Cambridge HTK for 64-bit Linux",
                     ["/bin/sh", "./configure", f"--prefix={prefix}", "--without-x", "--disable-hslab",
                      "--disable-hlmtools", "CC=gcc -fcommon -fgnu89-inline"]),
                    ("Compiling Cambridge HTK acoustic tools", ["/usr/bin/make", "all"]),
                    ("Installing Cambridge HTK locally", ["/usr/bin/make", "install"]),
                )
                for stage, command in commands:
                    report(stage)
                    try:
                        subprocess.run([*restricted, *command], cwd=source, stdout=log, stderr=subprocess.STDOUT,
                                       timeout=900, check=True)
                    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
                        with log_path.open("rb") as detail:
                            detail.seek(max(0, log_path.stat().st_size - 4000))
                            message = detail.read().decode("utf-8", errors="replace")
                        raise RuntimeError(f"{stage} failed.\n{message}") from exc
                binaries = validate_tools(prefix, restricted, log)
                prefix.rename(installed)
                binaries = installed / binaries.name
    report("Cambridge HTK 3.4.1 acoustic tools installed", version="3.4.1", tools=list(TOOLS),
           location=str(binaries), sha256=digest)
