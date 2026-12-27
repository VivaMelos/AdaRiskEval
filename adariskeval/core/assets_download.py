"""Fetch pinned public files, with checksums, resumable staging and no credentials."""
import hashlib
import http.client
import os
import shutil
import time
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

HUB = "https://huggingface.co"
MIB = 1024 * 1024


def status(message):
    print("setup:", message, flush=True)


def endpoint(url):
    base = os.environ.get("HF_ENDPOINT", HUB).rstrip("/")
    parsed = urlsplit(base)
    if (parsed.scheme != "https" or not parsed.hostname or parsed.username is not None
            or parsed.query or parsed.fragment or not url.startswith(HUB + "/")):
        raise ValueError("HF_ENDPOINT 需要使用 HTTPS，且不能包含凭据或查询参数")
    return base + url[len(HUB):]


def matches(path, expected, size=None, git_blob=False):
    if not path.is_file() or (size is not None and path.stat().st_size != size):
        return False
    with path.open("rb") as f:
        if git_blob:
            h = hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
            for chunk in iter(lambda: f.read(MIB), b""):
                h.update(chunk)
        else:
            h = hashlib.file_digest(f, "sha256")
    return h.hexdigest() == expected


def fetch(url, dest, expected, size=None, git_blob=False):
    """Only promote a complete verified file. Preserve the installed file on failure."""
    if matches(dest, expected, size, git_blob):
        return
    if os.environ.get("SML_OFFLINE") == "1":
        raise RuntimeError(f"离线模式下文件缺失或校验失败，请先联网准备 {dest.name}")
    url = endpoint(url)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    if dest.is_symlink() or part.is_symlink():
        raise ValueError(f"拒绝写入链接文件 {dest.name}")
    for attempt in range(3):
        try:
            offset = part.stat().st_size if part.exists() else 0
            if size is not None and offset >= size:
                if matches(part, expected, size, git_blob):
                    part.replace(dest)
                    return
                offset = 0
            if size is None:
                offset = 0
            if size and shutil.disk_usage(dest.parent).free < size - offset:
                raise RuntimeError(f"磁盘空间不足，无法下载 {dest.name}")
            status(f"下载 {dest.name}" + (f" · 从 {offset // MIB} MiB 继续" if offset else ""))
            headers = {"Accept-Encoding": "identity", "User-Agent": "AdaRiskEval/1.0"}
            if offset:
                headers["Range"] = f"bytes={offset}-"
            with urlopen(Request(url, headers=headers), timeout=60) as response:
                if response.status == 200:
                    offset = 0
                elif response.status != 206 or not response.headers.get("Content-Range", "").startswith(
                        f"bytes {offset}-"):
                    raise OSError("服务器返回了不匹配的文件范围")
                with part.open("ab" if offset else "wb") as out:
                    last = time.monotonic()
                    while chunk := response.read(MIB):
                        out.write(chunk)
                        if size and time.monotonic() - last >= 2:
                            status(f"下载 {dest.name} · {out.tell()/size:.1%} ({out.tell()//MIB}/{size//MIB} MiB)")
                            last = time.monotonic()
            if not matches(part, expected, size, git_blob):
                if size is None or part.stat().st_size >= size:
                    part.write_bytes(b"")
                raise OSError("文件不完整或校验值不符")
            part.replace(dest)
            return
        except (OSError, http.client.HTTPException) as exc:
            if attempt == 2:
                raise RuntimeError(f"{dest.name} 下载失败，请检查网络或 HF_ENDPOINT 后重试。{exc}") from exc
            time.sleep(1 + attempt)

