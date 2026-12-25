"""Run Festival in a private, folder-local Ubuntu virtual machine."""

import argparse
import atexit
import ctypes
from ctypes import wintypes
import io
import json
import logging
import os
from pathlib import Path
import shlex
import shutil
import socket
import subprocess
import sys
from threading import RLock, Thread
import time

import paramiko
import pycdlib

from .guest_files import FolderShare

ROOT = Path(__file__).resolve().parents[1]
VM = ROOT / ".runtime" / "vm"
DATA = Path(os.environ.get("FVB_DATA", ROOT / "data")).resolve()
READY = VM / "ready"
SPEECH_READY = VM / "speech-v2"
SHARE_IP = "10.0.2.100"
SHARE_PORT = 2222
MOUNT = "/mnt/fvb"
logging.getLogger("festival.guest.ssh").setLevel(logging.CRITICAL)


def key(name):
    return paramiko.RSAKey.from_private_key_file(str(VM / (name + ".key")))


def public_key(value):
    return f"{value.get_name()} {value.get_base64()}"


def make_seed():
    for name in ("control", "guest-host", "share-host"):
        destination = VM / (name + ".key")
        if not destination.exists():
            paramiko.RSAKey.generate(2048).write_private_key_file(str(destination))
    control = key("control")
    host = key("guest-host")
    share = key("share-host")
    cloud = {
        "ssh_pwauth": False,
        "disable_root": True,
        "ssh_deletekeys": True,
        "ssh_keys": {"rsa_private": (VM / "guest-host.key").read_text(),
                     "rsa_public": public_key(host)},
        "users": [{"name": "festival", "shell": "/bin/bash", "lock_passwd": True,
                   "sudo": "ALL=(ALL) NOPASSWD:ALL", "ssh_authorized_keys": [public_key(control)]}],
        "write_files": [
            {"path": "/etc/fvb/share.key", "permissions": "0600", "content": (VM / "control.key").read_text()},
            {"path": "/etc/fvb/share.known", "permissions": "0644",
             "content": f"[{SHARE_IP}]:{SHARE_PORT} {public_key(share)}\n"},
        ],
    }
    image = pycdlib.PyCdlib()
    image.new(interchange_level=3, joliet=3, rock_ridge="1.09", vol_ident="cidata")
    data = {"meta-data": "instance-id: festival-voice-builder\nlocal-hostname: festival-engine\n",
            "user-data": "#cloud-config\n" + json.dumps(cloud) + "\n"}
    for name, content in data.items():
        payload = content.encode()
        image.add_fp(io.BytesIO(payload), len(payload), iso_path="/" + name.replace("-", "").upper() + ".;1",
                     rr_name=name, joliet_path="/" + name)
    image.write(str(VM / "seed.iso"))
    image.close()


def acceleration():
    try:
        api = ctypes.WinDLL("WinHvPlatform.dll")
        result = ctypes.c_uint32()
        size = ctypes.c_uint32()
        status = api.WHvGetCapability(0, ctypes.byref(result), ctypes.sizeof(result), ctypes.byref(size))
        if status == 0 and result.value:
            return "whpx"
    except (OSError, AttributeError):
        pass
    return "tcg,thread=multi"


def guest_memory():
    status = (ctypes.c_uint64 * 8)()
    ctypes.cast(status, ctypes.POINTER(ctypes.c_uint32))[0] = ctypes.sizeof(status)
    if ctypes.WinDLL("kernel32").GlobalMemoryStatusEx(ctypes.byref(status)):
        total, available = (value // 1024**2 for value in status[1:3])
        reserve = max(2048, total // 8)
        return max(2048, min(total // 2, available - reserve))
    return 4096


def port_number():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


def check_base_image():
    image = VM / "base.img"
    try:
        with image.open("rb"):
            pass
    except OSError as exc:
        raise RuntimeError(
            f"The portable engine cannot read {image}: {exc.strerror}. "
            "Run install.bat from the Windows account that owns the installation folder."
        ) from exc


def flags():
    return subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0


def lifetime_job(pid):
    class BasicLimits(ctypes.Structure):
        _fields_ = [("user_time", ctypes.c_int64 * 2), ("flags", wintypes.DWORD),
                    ("working_set", ctypes.c_size_t * 2), ("active_processes", wintypes.DWORD),
                    ("affinity", ctypes.c_size_t), ("priority", wintypes.DWORD),
                    ("scheduling", wintypes.DWORD)]

    class ExtendedLimits(ctypes.Structure):
        _fields_ = [("basic", BasicLimits), ("io_counters", ctypes.c_uint64 * 6),
                    ("memory_limits", ctypes.c_size_t * 4)]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = wintypes.HANDLE
    kernel.OpenProcess.restype = wintypes.HANDLE
    job = kernel.CreateJobObjectW(None, None)
    if not job:
        return None
    limits = ExtendedLimits()
    limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    configured = kernel.SetInformationJobObject(wintypes.HANDLE(job), 9, ctypes.byref(limits), ctypes.sizeof(limits))
    process = kernel.OpenProcess(0x0101, False, pid) if configured else None
    if process:
        assigned = kernel.AssignProcessToJobObject(wintypes.HANDLE(job), wintypes.HANDLE(process))
        kernel.CloseHandle(wintypes.HANDLE(process))
        if assigned:
            return job
    kernel.CloseHandle(wintypes.HANDLE(job))
    return None


def ssh(port, timeout=2):
    client = paramiko.SSHClient()
    client.set_log_channel("festival.guest.ssh")
    host = "127.0.0.1"
    client.get_host_keys().add(f"[{host}]:{port}", "ssh-rsa", key("guest-host"))
    try:
        client.connect(host, port=port, username="festival", pkey=key("control"), look_for_keys=False,
                       allow_agent=False, timeout=timeout, banner_timeout=timeout, auth_timeout=timeout)
    except Exception:
        client.close()
        raise
    return client


def connect_command(port):
    for _ in range(2):
        try:
            return ssh(port, timeout=6)
        except (paramiko.BadHostKeyException, paramiko.AuthenticationException):
            raise
        except (OSError, paramiko.SSHException):
            time.sleep(0.35)
    return ssh(port, timeout=6)


def run_remote(client, args, stdin=None, stdout=None, stderr=None, deadline=None):
    def input_copy():
        try:
            if stdin is not None:
                # The command can exit while the control pipe is still open.
                # Keep the daemon reader off Python's buffered stdin lock.
                while block := os.read(stdin.fileno(), 65536):
                    channel.sendall(block)
        except (OSError, EOFError):
            pass
        finally:
            channel.shutdown_write()

    with client.get_transport().open_session(timeout=5) as channel:
        channel.exec_command(shlex.join(str(arg) for arg in args))
        Thread(target=input_copy, daemon=True).start()
        while True:
            activity = False
            for ready, receive, target in ((channel.recv_ready, channel.recv, stdout),
                                           (channel.recv_stderr_ready, channel.recv_stderr, stderr)):
                if ready():
                    data = receive(65536)
                    if data and target is not None:
                        target.write(data)
                        target.flush()
                    activity = True
            if not activity and channel.exit_status_ready():
                return channel.recv_exit_status()
            if deadline is not None and time.monotonic() > deadline:
                raise TimeoutError("The Festival guest command timed out.")
            if not activity:
                time.sleep(0.01)


class Guest:
    def __init__(self, *, online=False, check=None):
        check_base_image()
        DATA.mkdir(parents=True, exist_ok=True)
        self.online = online
        self.port = port_number()
        self.share = FolderShare(key("share-host"), key("control"), {"engine": ROOT / "engine", "data": DATA})
        self.process = None
        self.job = None
        cpu = acceleration()
        try:
            self.start(cpu)
            self.wait_for_ssh(check)
        except BaseException:
            self.close()
            raise

    def start(self, cpu):
        threads = ctypes.WinDLL("kernel32").GetActiveProcessorCount(0xffff) or os.cpu_count() or 1
        network = (f"user,id=net,ipv6=off,hostfwd=tcp:127.0.0.1:{self.port}-:22,"
                   f"guestfwd=tcp:{SHARE_IP}:{SHARE_PORT}-chardev:files")
        if not self.online:
            network += ",restrict=on"
        command = [
            str(VM / "qemu/qemu-system-x86_64.exe"), "-L", "qemu/share", "-machine", "q35", "-accel", cpu,
            "-cpu", "Nehalem",
            "-m", str(guest_memory()), "-smp", str(threads), "-display", "none",
            "-monitor", "none", "-serial", "file:boot.log", "-no-reboot",
            "-drive", "if=pflash,unit=0,format=raw,readonly=on,file=qemu/share/edk2-x86_64-code.fd",
            "-drive", "if=pflash,unit=1,format=raw,file=uefi-vars.fd",
            "-drive", "file=disk.qcow2,if=virtio,format=qcow2,discard=unmap",
            "-drive", "file=seed.iso,if=virtio,readonly=on,format=raw",
            "-chardev", f"socket,id=files,host=127.0.0.1,port={self.share.port},reconnect-ms=250",
            "-netdev", network, "-device", "virtio-net-pci,netdev=net",
        ]
        with (VM / "qemu.log").open("ab") as log:
            self.process = subprocess.Popen(command, cwd=VM, stdin=subprocess.DEVNULL,
                                            stdout=log, stderr=log,
                                            creationflags=flags() | subprocess.BELOW_NORMAL_PRIORITY_CLASS)
        self.job = lifetime_job(self.process.pid)

    def wait_for_ssh(self, check=None):
        failure = "Ubuntu has not started yet."
        deadline = time.monotonic() + (200 if self.online else 85)
        while time.monotonic() < deadline:
            if check:
                check()
            if self.process.poll() is not None:
                raise RuntimeError(f"The portable engine stopped. See {VM / 'qemu.log'}.")
            try:
                with ssh(self.port):
                    return
            except (OSError, paramiko.SSHException) as exc:
                failure = str(exc)
            time.sleep(0.35)
        raise RuntimeError(f"The portable engine did not start: {failure}. See {VM / 'boot.log'}.")

    def connect_share(self):
        self.run("/usr/bin/mkdir", "-p", MOUNT)
        self.run("/usr/bin/sshfs", f"fvb@{SHARE_IP}:/", MOUNT,
                 "-p", str(SHARE_PORT), "-o", "IdentityFile=/etc/fvb/share.key",
                 "-o", "UserKnownHostsFile=/etc/fvb/share.known", "-o", "StrictHostKeyChecking=yes",
                 "-o", "reconnect,ServerAliveInterval=5,ServerAliveCountMax=2")
        self.run("/usr/bin/test", "-r", MOUNT + "/engine/voice.py")

    def run(self, *args, timeout=None, show=False):
        deadline = None if timeout is None else time.monotonic() + timeout
        with ssh(self.port) as client:
            output = sys.stdout.buffer if show else io.BytesIO()
            errors = sys.stderr.buffer if show else io.BytesIO()
            status = run_remote(client, ("/usr/bin/sudo", "-n", *args), stdout=output, stderr=errors,
                                deadline=deadline)
            if status:
                detail = "" if show else errors.getvalue().decode(errors="replace").strip()
                raise RuntimeError(detail or f"{args[0]} exited with status {status} in the portable engine.")

    def close(self):
        try:
            if self.process and self.process.poll() is None:
                try:
                    with ssh(self.port) as client:
                        run_remote(client, ("/usr/bin/sudo", "-n", "/usr/bin/systemctl", "poweroff"),
                                   deadline=time.monotonic() + 6)
                    self.process.wait(timeout=12)
                except (OSError, paramiko.SSHException, subprocess.TimeoutExpired):
                    self.process.terminate()
                    self.process.wait(timeout=5)
        finally:
            if self.job:
                ctypes.WinDLL("kernel32").CloseHandle(wintypes.HANDLE(self.job))
                self.job = None
            self.share.close()


def prepare_disk():
    make_seed()
    if not (VM / "disk.qcow2").is_file():
        subprocess.run([str(VM / "qemu/qemu-img.exe"), "create", "-f", "qcow2", "-F", "qcow2",
                        "-b", "base.img", "disk.qcow2", "192G"], cwd=VM, check=True, creationflags=flags())
    if not (VM / "uefi-vars.fd").is_file():
        shutil.copyfile(VM / "qemu/share/edk2-i386-vars.fd", VM / "uefi-vars.fd")


def provision():
    prepare_disk()
    install = not READY.is_file()
    SPEECH_READY.unlink(missing_ok=True)
    guest = Guest(online=True)
    try:
        if install:
            guest.run("/usr/bin/cloud-init", "status", "--wait", timeout=190, show=True)
        with ssh(guest.port) as client, client.open_sftp() as files:
            files.put(str(ROOT / "engine/provision.sh"), "/tmp/fvb-provision.sh")
        option = "--install-packages" if install else "--speech-runtime-only"
        guest.run("/bin/bash", "/tmp/fvb-provision.sh", option, timeout=3600, show=True)
        guest.run("/usr/bin/rm", "-f", "/tmp/fvb-provision.sh")
        guest.connect_share()
        guest.run("/usr/bin/festival", "--version", show=True)
    finally:
        guest.close()
    READY.touch()
    SPEECH_READY.touch()


_guest = None
_lock = RLock()


def running_guest(check=None):
    global _guest
    with _lock:
        if check:
            check()
        if not READY.is_file():
            raise RuntimeError("Run install.bat to prepare the portable Festival engine.")
        if _guest is None or _guest.process.poll() is not None:
            close_guest()
            guest = Guest(check=check)
            try:
                guest.connect_share()
            except BaseException:
                guest.close()
                raise
            _guest = guest
        return _guest


def close_guest():
    global _guest
    with _lock:
        if _guest is not None:
            try:
                _guest.close()
            finally:
                _guest = None


atexit.register(close_guest)


def command(*args, check=None):
    port = running_guest(check).port
    return [sys.executable, "-m", "fvoice.guest", "exec", str(port), *map(str, args)]


def main():
    parser = argparse.ArgumentParser()
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("prepare")
    remote = actions.add_parser("exec")
    remote.add_argument("port", type=int)
    remote.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.action == "prepare":
        provision()
        return
    with connect_command(args.port) as client:
        return run_remote(client, ("/usr/bin/sudo", "-n", "/usr/bin/env", "PYTHONDONTWRITEBYTECODE=1", *args.args),
                          stdin=sys.stdin.buffer, stdout=sys.stdout.buffer, stderr=sys.stderr.buffer)


if __name__ == "__main__":
    sys.exit(main())
