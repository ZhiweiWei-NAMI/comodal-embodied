#!/usr/bin/env bash
set -euo pipefail

# Hardened local static HTTP server for inspecting HTML Acceptance Dashboards.
# Supports RFC 9110 Byte Ranges (206/416) for <video> scrubbing, on-the-fly gzip
# for text assets (.html/.js/.json/.css/.svg), explicit media MIME types, and
# strict symlink/traversal/containment protections (403).
# Forward to your local browser via SSH: ssh -L 18080:127.0.0.1:18080 zhiweiw@bld
PORT="${PORT:-18080}"
if [[ ! "${PORT}" =~ ^[0-9]+$ ]] || (( PORT < 1024 || PORT > 65535 )); then
    echo "[ERROR] PORT must be an integer in [1024, 65535], got '${PORT}'" >&2
    exit 1
fi

BIND_HOST="${BIND_HOST:-127.0.0.1}"
if [[ ! "${BIND_HOST}" =~ ^(127\.0\.0\.1|0\.0\.0\.0|10\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3})$ ]]; then
    echo "[ERROR] BIND_HOST '${BIND_HOST}' is not an allowed bind address." >&2
    exit 1
fi

REPORTS_DIR="${REPORTS_DIR:-/mnt/nas/zhiweiw/reports}"
BASE_REPORTS_ROOT="/mnt/nas/zhiweiw/reports"

PY_BIN="/mnt/nas/zhiweiw/envs/conda/viz_web/bin/python"
if [[ ! -x "${PY_BIN}" ]]; then
    PY_BIN="/mnt/nas/zhiweiw/envs/conda/mujoco332_cpu/bin/python"
fi
if [[ ! -x "${PY_BIN}" ]]; then
    PY_BIN="python3"
fi

exec "${PY_BIN}" - "${REPORTS_DIR}" "${BASE_REPORTS_ROOT}" "${BIND_HOST}" "${PORT}" <<'PY'
import errno
import gzip
import http.server
import os
import re
import stat
import sys
import urllib.parse
from pathlib import Path
from typing import Optional, Tuple

raw_dir, raw_base, bind_host, raw_port = sys.argv[1:5]
port = int(raw_port)
nas_root = Path("/mnt/nas/zhiweiw").resolve()
base_root = Path(raw_base).resolve()

if base_root != (nas_root / "reports").resolve():
    print(f"[ERROR] Invalid base reports root: '{base_root}'", file=sys.stderr)
    sys.exit(1)

cur = Path(raw_dir)
if cur.is_symlink():
    print(f"[ERROR] REPORTS_DIR must not be a symlink: '{cur}'", file=sys.stderr)
    sys.exit(1)
for part in [cur, *cur.parents]:
    if part == nas_root:
        break
    if part.is_symlink():
        print(f"[ERROR] REPORTS_DIR contains symlink component: '{part}'", file=sys.stderr)
        sys.exit(1)

real_reports_dir = cur.resolve()
is_allowed_root = real_reports_dir == base_root or (
    real_reports_dir.parent == base_root
    and bool(re.fullmatch(r"[A-Za-z0-9_-]+", real_reports_dir.name))
)
if not is_allowed_root or not real_reports_dir.is_dir():
    print(
        f"[ERROR] REPORTS_DIR must be '{base_root}' or a direct non-symlink child directory "
        f"(got '{real_reports_dir}')",
        file=sys.stderr,
    )
    sys.exit(1)

EXPLICIT_MIME_MAP = {
    ".mp4": "video/mp4",
    ".webp": "image/webp",
    ".js": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".html": "text/html; charset=utf-8",
    ".htm": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".gif": "image/gif",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".ico": "image/x-icon",
}
GZIP_SUFFIXES = frozenset({".html", ".js", ".json", ".css", ".svg"})
MAX_GZIP_BYTES = 32 * 1024 * 1024
STREAM_CHUNK_BYTES = 64 * 1024


def _is_safe_path_under_root(target: Path, root: Path) -> bool:
    """Return True iff `target` has zero symlink components below `root` and resolves inside `root`."""
    try:
        probe = Path(os.path.abspath(str(target)))
        if probe != root and root not in probe.parents:
            return False
        cur_p = probe
        while True:
            if cur_p.is_symlink():
                return False
            if cur_p == root:
                break
            parent = cur_p.parent
            if parent == cur_p:
                return False
            cur_p = parent
        resolved = probe.resolve()
        return resolved == root or root in resolved.parents
    except Exception:
        return False


def _client_accepts_gzip(accept_encoding: str) -> bool:
    """Parse RFC 9110 Accept-Encoding for `gzip` with non-zero quality weight."""
    if not accept_encoding:
        return False
    for raw_item in accept_encoding.split(","):
        parts = [p.strip() for p in raw_item.split(";") if p.strip()]
        if not parts:
            continue
        coding = parts[0].lower()
        if coding not in ("gzip", "x-gzip"):
            continue
        q_val = 1.0
        for param in parts[1:]:
            if param.lower().startswith("q="):
                try:
                    q_val = float(param[2:].strip())
                except ValueError:
                    q_val = 0.0
        if q_val > 0.0:
            return True
    return False


def _parse_single_byte_range(range_header: str, file_size: int) -> Tuple[str, Optional[Tuple[int, int]]]:
    """Parse RFC 9110 `Range: bytes=...` header.

    Returns:
      - `("ignore", None)` for non-`bytes` units or unsupported multi-range lists (RFC fallback to 200).
      - `("unsatisfiable", None)` for malformed or out-of-bounds `bytes=` ranges (-> 416).
      - `("ok", (start, end))` for a valid inclusive byte range (-> 206).
    """
    hdr = range_header.strip()
    if "=" not in hdr:
        return "ignore", None
    unit, spec = hdr.split("=", 1)
    if unit.strip().lower() != "bytes":
        return "ignore", None
    spec = spec.strip()
    if not spec:
        return "unsatisfiable", None
    if "," in spec:
        # Multi-range requests: ignore per RFC 9110 §14.2 and serve full 200 (never gzipped)
        return "ignore", None
    if "-" not in spec:
        return "unsatisfiable", None
    if file_size <= 0:
        return "unsatisfiable", None

    start_s, end_s = [s.strip() for s in spec.split("-", 1)]
    if start_s == "" and end_s == "":
        return "unsatisfiable", None

    if start_s == "":
        # Suffix range: bytes=-N
        if not end_s.isdigit():
            return "unsatisfiable", None
        suffix_len = int(end_s)
        if suffix_len <= 0:
            return "unsatisfiable", None
        start = max(0, file_size - suffix_len)
        end = file_size - 1
        return "ok", (start, end)

    if not start_s.isdigit():
        return "unsatisfiable", None
    start = int(start_s)
    if start >= file_size:
        return "unsatisfiable", None

    if end_s == "":
        return "ok", (start, file_size - 1)

    if not end_s.isdigit():
        return "unsatisfiable", None
    end = int(end_s)
    if end < start:
        return "unsatisfiable", None
    return "ok", (start, min(end, file_size - 1))


class HardenedReportHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(real_reports_dir), **kwargs)

    def _raw_request_has_traversal(self) -> bool:
        parsed = urllib.parse.urlsplit(self.path)
        decoded = urllib.parse.unquote(parsed.path)
        if "\x00" in decoded or "\\" in decoded:
            return True
        segs = decoded.split("/")
        return any(seg == ".." for seg in segs)

    def _resolve_target_file(self) -> Tuple[Optional[Path], Optional[int], Optional[str]]:
        """Validate request security and return `(target_file, err_code, redirect_url)`."""
        if self._raw_request_has_traversal():
            return None, 403, None
        local_path = Path(self.translate_path(self.path))
        if not _is_safe_path_under_root(local_path, real_reports_dir):
            return None, 403, None

        if local_path.is_dir():
            index_target: Optional[Path] = None
            for idx_name in ("index.html", "index.htm"):
                cand = local_path / idx_name
                if cand.is_symlink():
                    return None, 403, None
                if cand.exists():
                    if not _is_safe_path_under_root(cand, real_reports_dir) or not cand.is_file():
                        return None, 403, None
                    index_target = cand
                    break
            if index_target is None:
                return None, 403, None

            parts = urllib.parse.urlsplit(self.path)
            if not parts.path.endswith("/"):
                safe_path = "/" + parts.path.lstrip("/") + "/"
                redir = urllib.parse.urlunsplit(("", "", safe_path, parts.query, ""))
                return None, 301, redir
            return index_target, None, None

        if local_path.is_symlink():
            return None, 403, None
        if not local_path.exists():
            return None, 404, None
        if not local_path.is_file():
            return None, 403, None
        return local_path, None, None

    def _mime_for_path(self, target: Path) -> str:
        suffix = target.suffix.lower()
        if suffix in EXPLICIT_MIME_MAP:
            return EXPLICIT_MIME_MAP[suffix]
        return self.guess_type(str(target))

    def _serve_request(self, send_body: bool) -> None:
        target, status_code, redirect_url = self._resolve_target_file()
        if status_code == 301 and redirect_url is not None:
            self.send_response(301)
            self.send_header("Location", redirect_url)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if status_code == 403:
            self.send_error(403, "Forbidden: symlink, traversal, or directory listing denied")
            return
        if status_code == 404 or target is None:
            self.send_error(404, "File not found")
            return

        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(str(target), flags)
        except OSError as exc:
            if exc.errno in (errno.ELOOP, errno.EACCES, errno.EPERM):
                self.send_error(403, "Forbidden: symlink or permission denied")
            elif exc.errno == errno.ENOENT:
                self.send_error(404, "File not found")
            else:
                self.send_error(500, f"Open failed: {exc.strerror}")
            return

        try:
            with os.fdopen(fd, "rb") as fobj:
                st = os.fstat(fobj.fileno())
                if not stat.S_ISREG(st.st_mode):
                    self.send_error(403, "Forbidden: non-regular file")
                    return

                file_size = int(st.st_size)
                ctype = self._mime_for_path(target)
                suffix = target.suffix.lower()
                is_compressible = suffix in GZIP_SUFFIXES
                last_mod = self.date_time_string(st.st_mtime)
                range_hdr = self.headers.get("Range")

                if range_hdr:
                    r_status, r_bounds = _parse_single_byte_range(range_hdr, file_size)
                    if r_status == "unsatisfiable":
                        self.send_response(416)
                        self.send_header("Content-Range", f"bytes */{file_size}")
                        self.send_header("Accept-Ranges", "bytes")
                        self.send_header("Content-Length", "0")
                        if is_compressible:
                            self.send_header("Vary", "Accept-Encoding")
                        self.end_headers()
                        return
                    if r_status == "ok" and r_bounds is not None:
                        start, end = r_bounds
                        length = end - start + 1
                        self.send_response(206)
                        self.send_header("Content-Type", ctype)
                        self.send_header("Accept-Ranges", "bytes")
                        self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
                        self.send_header("Content-Length", str(length))
                        self.send_header("Last-Modified", last_mod)
                        if is_compressible:
                            self.send_header("Vary", "Accept-Encoding")
                        self.end_headers()
                        if send_body:
                            fobj.seek(start)
                            remaining = length
                            while remaining > 0:
                                chunk = fobj.read(min(STREAM_CHUNK_BYTES, remaining))
                                if not chunk:
                                    break
                                self.wfile.write(chunk)
                                remaining -= len(chunk)
                        return

                use_gzip = (
                    not range_hdr
                    and is_compressible
                    and file_size <= MAX_GZIP_BYTES
                    and _client_accepts_gzip(self.headers.get("Accept-Encoding", ""))
                )
                if use_gzip:
                    gz_payload = gzip.compress(fobj.read(), compresslevel=6)
                    self.send_response(200)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Content-Encoding", "gzip")
                    self.send_header("Vary", "Accept-Encoding")
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Length", str(len(gz_payload)))
                    self.send_header("Last-Modified", last_mod)
                    self.end_headers()
                    if send_body:
                        self.wfile.write(gz_payload)
                    return

                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(file_size))
                self.send_header("Last-Modified", last_mod)
                if is_compressible:
                    self.send_header("Vary", "Accept-Encoding")
                self.end_headers()
                if send_body:
                    while True:
                        chunk = fobj.read(STREAM_CHUNK_BYTES)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self) -> None:
        self._serve_request(send_body=True)

    def do_HEAD(self) -> None:
        self._serve_request(send_body=False)

    def list_directory(self, path):
        self.send_error(403, "Forbidden: directory listing disabled")
        return None


class ReusableThreadingHTTPServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = True


print(
    f"[INFO] Serving {real_reports_dir} on http://{bind_host}:{port}/ "
    "(symlink-hardened, Range 206/416, gzip text)",
    flush=True,
)
print(f"[INFO] Example report URL: http://{bind_host}:{port}/realistic_v1/index.html", flush=True)
with ReusableThreadingHTTPServer((bind_host, port), HardenedReportHandler) as httpd:
    httpd.serve_forever()
PY
