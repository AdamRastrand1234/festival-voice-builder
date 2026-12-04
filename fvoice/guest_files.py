"""Expose only the app's engine sources and data to its local Linux guest."""

import errno
import os
from pathlib import Path, PurePosixPath
import posixpath
import socket
from threading import Event, Lock, Thread
import time

import paramiko


def set_attributes(path, attrs, stream=None):
    try:
        if attrs.st_size is not None:
            if stream is None:
                with path.open("r+b") as output:
                    output.truncate(attrs.st_size)
            else:
                stream.truncate(attrs.st_size)
        if attrs.st_mode is not None:
            path.chmod(attrs.st_mode)
        if attrs.st_atime is not None and attrs.st_mtime is not None:
            os.utime(path, (attrs.st_atime, attrs.st_mtime))
        return paramiko.SFTP_OK
    except OSError as exc:
        return paramiko.SFTPServer.convert_errno(exc.errno)


class SharedHandle(paramiko.SFTPHandle):
    def __init__(self, path, flags, stream):
        super().__init__(flags)
        self.path = path
        self.stream = stream
        access = flags & (os.O_WRONLY | os.O_RDWR)
        if access != os.O_WRONLY:
            self.readfile = stream
        if access != os.O_RDONLY:
            self.writefile = stream

    def stat(self):
        try:
            return paramiko.SFTPAttributes.from_stat(os.fstat(self.stream.fileno()))
        except OSError as exc:
            return paramiko.SFTPServer.convert_errno(exc.errno)

    def chattr(self, attrs):
        if getattr(self, "writefile", None) is None:
            return paramiko.SFTP_PERMISSION_DENIED
        return set_attributes(self.path, attrs, self.stream)


class Files(paramiko.SFTPServerInterface):
    def __init__(self, server, *, roots):
        super().__init__(server)
        self.roots = roots

    def canonicalize(self, path):
        return posixpath.normpath("/" + path.lstrip("/"))

    def path(self, name, writing=False):
        parts = PurePosixPath(name).parts
        if parts and parts[0] == "/":
            parts = parts[1:]
        if not parts or ".." in parts or any("\\" in part or ":" in part for part in parts):
            raise PermissionError(errno.EACCES, "An absolute application path is required.")
        if parts[0] not in self.roots or (writing and parts[0] != "data"):
            raise PermissionError(errno.EACCES, "This location is outside the guest's data share.")
        base = self.roots[parts[0]]
        result = base.joinpath(*parts[1:]).resolve()
        if not result.is_relative_to(base):
            raise PermissionError(errno.EACCES, "This location is outside the guest's data share.")
        return result

    def list_folder(self, path):
        try:
            children = (self.roots.items() if path in {"/", "."}
                        else ((child.name, child) for child in self.path(path).iterdir() if not child.is_symlink()))
            return [paramiko.SFTPAttributes.from_stat(child.stat(), name) for name, child in children]
        except OSError as exc:
            return paramiko.SFTPServer.convert_errno(exc.errno)

    def stat(self, path):
        try:
            if path in {"/", "."}:
                root = next(iter(self.roots.values()))
                return paramiko.SFTPAttributes.from_stat(root.stat())
            return paramiko.SFTPAttributes.from_stat(self.path(path).stat())
        except OSError as exc:
            return paramiko.SFTPServer.convert_errno(exc.errno)

    lstat = stat

    def open(self, path, flags, attr):
        try:
            writing = bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
            file = self.path(path, writing)
            descriptor = os.open(file, flags | getattr(os, "O_BINARY", 0), 0o666)
            access = flags & (os.O_WRONLY | os.O_RDWR)
            mode = "r+b" if access == os.O_RDWR else "wb" if access == os.O_WRONLY else "rb"
            stream = os.fdopen(descriptor, mode)
            return SharedHandle(file, flags, stream)
        except OSError as exc:
            return paramiko.SFTPServer.convert_errno(exc.errno)

    def rename(self, oldpath, newpath):
        try:
            self.path(oldpath, writing=True).replace(self.path(newpath, writing=True))
            return paramiko.SFTP_OK
        except OSError as exc:
            return paramiko.SFTPServer.convert_errno(exc.errno)

    posix_rename = rename

    def chattr(self, path, attrs):
        try:
            return set_attributes(self.path(path, writing=True), attrs)
        except OSError as exc:
            return paramiko.SFTPServer.convert_errno(exc.errno)

    def mkdir(self, path, attr):
        try:
            self.path(path, writing=True).mkdir()
            return paramiko.SFTP_OK
        except OSError as exc:
            return paramiko.SFTPServer.convert_errno(exc.errno)

    def remove(self, path):
        try:
            self.path(path, writing=True).unlink()
            return paramiko.SFTP_OK
        except OSError as exc:
            return paramiko.SFTPServer.convert_errno(exc.errno)

    def rmdir(self, path):
        try:
            self.path(path, writing=True).rmdir()
            return paramiko.SFTP_OK
        except OSError as exc:
            return paramiko.SFTPServer.convert_errno(exc.errno)


class ShareLogin(paramiko.ServerInterface):
    def __init__(self, client_key):
        self.client_key = client_key

    def check_auth_publickey(self, username, key):
        if username == "fvb" and key == self.client_key:
            return paramiko.AUTH_SUCCESSFUL
        return paramiko.AUTH_FAILED

    def get_allowed_auths(self, username):
        return "publickey"

    def check_channel_request(self, kind, chanid):
        return paramiko.OPEN_SUCCEEDED if kind == "session" else paramiko.OPEN_FAILED_ADMINISTRATIVELY_PROHIBITED


class FolderShare:
    def __init__(self, host_key, client_key, roots):
        self.host_key = host_key
        self.client_key = client_key
        self.roots = {name: Path(path).resolve() for name, path in roots.items()}
        self.connections = set()
        self.connection_lock = Lock()
        self.ending = Event()
        self.listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.listener.bind(("127.0.0.1", 0))
        self.listener.listen(4)
        self.listener.settimeout(0.5)
        self.port = self.listener.getsockname()[1]
        Thread(target=self.serve, name="Festival guest files", daemon=True).start()

    def serve(self):
        while not self.ending.is_set():
            try:
                connection, _ = self.listener.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            Thread(target=self.connection, args=(connection,), daemon=True).start()

    def connection(self, connection):
        # QEMU opens its forwarding socket before SSHFS connects inside the guest.
        # Wait for the client's identification so the server banner is delivered.
        connection.settimeout(0.5)
        while not self.ending.is_set():
            try:
                if not connection.recv(1, socket.MSG_PEEK):
                    connection.close()
                    return
                break
            except TimeoutError:
                continue
            except OSError:
                connection.close()
                return
        else:
            connection.close()
            return
        transport = paramiko.Transport(connection)
        with self.connection_lock:
            self.connections.add(transport)
        try:
            transport.add_server_key(self.host_key)
            transport.set_subsystem_handler("sftp", paramiko.SFTPServer, Files, roots=self.roots)
            transport.start_server(server=ShareLogin(self.client_key))
            while transport.is_active() and not self.ending.is_set():
                time.sleep(0.2)
        except (OSError, EOFError, paramiko.SSHException):
            pass
        finally:
            transport.close()
            with self.connection_lock:
                self.connections.discard(transport)

    def close(self):
        self.ending.set()
        self.listener.close()
        with self.connection_lock:
            for connection in self.connections:
                connection.close()
