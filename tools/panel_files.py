"""Local, read-only transfers for artifacts enumerated by the training panel."""
from collections import OrderedDict
import hmac
import json
import math
import os
from pathlib import Path
import re
import secrets
import stat
import subprocess
import threading
from urllib.parse import quote


_TYPES = {".mp4": "video/mp4", ".webm": "video/webm", ".json": "application/json",
          ".jsonl": "application/x-ndjson", ".pt": "application/octet-stream",
          ".safetensors": "application/octet-stream"}


def _local(root, relative):
    path = Path(relative)
    if (len(path.parts) < 2 or path.parts[0] not in ("models", "outputs") or ".." in path.parts
            or any(c in str(path) for c in ("\0", "\n", "\r", "\\", ":"))):
        raise ValueError("路径不在实验目录内。")
    return root/path


def open_folder(root, relative):
    """Only for an explicit, authorized open request with a server-selected path."""
    try:
        folder = _local(Path(root).resolve(), relative)
        if folder.resolve(strict=True) != folder or not folder.is_dir():
            raise ValueError("未找到实验目录。")
        if os.getenv("WSL_DISTRO_NAME"):
            windows = subprocess.run(["wslpath", "-w", str(folder)], text=True, capture_output=True,
                                     check=True, timeout=5).stdout.strip()
            if not windows:
                raise ValueError("找不到对应的 Windows 目录。")
            command = ["explorer.exe", windows]
        elif os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY"):
            command = ["xdg-open", str(folder)]
        else:
            raise ValueError("没有可用的桌面，请按面板中的路径查看文件。")
        subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, start_new_session=True)
    except (OSError, RuntimeError, TypeError, subprocess.SubprocessError) as exc:
        raise ValueError("无法打开目录，请按面板中的路径查看文件。") from exc


def _signature(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _regular(fd, full):
    # On Linux/WSL the kernel gives us the actual path of this opened file.
    # Check it against the expected path to reject links in any parent component.
    info = os.fstat(fd)
    if (not stat.S_ISREG(info.st_mode) or not info.st_size
            or os.readlink(f"/proc/self/fd/{fd}") != str(full)):
        raise ValueError("文件不可用。")
    return info


def _number(text):
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("报告含有非有限数值。")
    return value


def _range(value, size):
    """Return an inclusive byte interval, or None for an unsatisfiable request."""
    match = re.fullmatch(r"bytes=([0-9]{0,20})-([0-9]{0,20})", value.strip(), re.I)
    if not match:
        return None
    start, end = match.groups()
    if not start:
        return (max(0, size-int(end)), size-1) if end and int(end) else None
    first = int(start)
    last = min(int(end), size-1) if end else size-1
    return (first, last) if first <= last else None


class FileStore:
    """Issue session-local URLs. No URL segment is ever interpreted as a filesystem path."""
    def __init__(self, root):
        self.root = Path(root).resolve()
        self._key = secrets.token_bytes(32)
        self._files = OrderedDict()
        self._lock = threading.Lock()

    def info(self, path):
        try:
            full = _local(self.root, path)
            if full.suffix not in _TYPES:
                return None
            fd = os.open(full, os.O_PATH | os.O_NOFOLLOW)
            try:
                info = _regular(fd, full)
            finally:
                os.close(fd)
        except (OSError, TypeError, ValueError):
            return None
        signature = _signature(info)
        key = hmac.digest(self._key, os.fsencode(full) + repr(signature).encode(), "sha256").hex()
        url = "/api/file/" + key
        with self._lock:
            self._files[url] = (full, signature)
            self._files.move_to_end(url)
            if len(self._files) > 4096:
                self._files.popitem(last=False)
        return dict(name=full.name, size=info.st_size, mtime=info.st_mtime, url=url)

    def _open(self, url):
        with self._lock:
            entry = self._files.get(url)
        if not entry:
            raise ValueError("文件尚未登记。")
        full, signature = entry
        fd = os.open(full, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
        try:
            # A checkpoint may have been atomically replaced after the page was rendered.
            info = _regular(fd, full)
            if _signature(info) != signature:
                raise ValueError("文件已更新。")
            return os.fdopen(fd, "rb"), full, info.st_size
        except (OSError, ValueError):
            os.close(fd)
            raise

    def read_json(self, info):
        limit = 4 * 1024**2
        if not isinstance(info, dict):
            return {}
        try:
            stream, path, size = self._open(info.get("url"))
            with stream:
                if path.suffix != ".json" or size > limit:
                    return {}
                data = stream.read(limit+1)
            if len(data) != size:
                return {}
            result = json.loads(data, parse_float=_number, parse_constant=_number)
            return result if isinstance(result, dict) else {}
        except (OSError, ValueError, TypeError, RecursionError):
            return {}

    @staticmethod
    def _headers(handler, code, length=0, content_range=None, file=None):
        handler.send_response(code)
        handler.send_header("Cache-Control", "no-store")
        handler.send_header("Cross-Origin-Resource-Policy", "same-origin")
        handler.send_header("X-Content-Type-Options", "nosniff")
        handler.send_header("Content-Security-Policy", "default-src 'none'; media-src 'self'; frame-ancestors 'none'")
        handler.send_header("Content-Length", str(length))
        handler.send_header("Accept-Ranges", "bytes")
        if content_range:
            handler.send_header("Content-Range", "bytes " + content_range)
        if file:
            mime = _TYPES[file.suffix]
            kind = "inline" if mime.startswith("video/") else "attachment"
            name = re.sub(r"[^a-zA-Z0-9._-]", "_", file.name)
            handler.send_header("Content-Type", mime)
            handler.send_header("Content-Disposition",
                                f"""{kind}; filename="{name}"; filename*=UTF-8''{quote(file.name)}""")
        handler.end_headers()

    def send(self, handler):
        if handler.command not in ("GET", "HEAD"):
            return self._headers(handler, 404)
        try:
            stream, full, size = self._open(handler.path)
        except (OSError, ValueError):
            return self._headers(handler, 404)
        with stream:
            requests = handler.headers.get_all("Range", [])
            interval = _range(",".join(requests), size) if requests else (0, size-1)
            if not interval:
                return self._headers(handler, 416, content_range=f"*/{size}")
            first, last = interval
            remaining = last-first+1
            self._headers(handler, 206 if requests else 200, remaining,
                          f"{first}-{last}/{size}" if requests else None, full)
            if handler.command == "HEAD":
                return
            stream.seek(first)
            while remaining:
                data = stream.read(min(256*1024, remaining))
                if not data:
                    break
                handler.wfile.write(data)
                remaining -= len(data)
