#!/usr/bin/env python3
"""Persistent background daemon for requesting Google Colab >= A100 40GB GPUs & mounting Google Drive.

Key guarantees:
  1. STRICT GPU floor: ONLY requests H100 (80GB), G4 (RTX PRO 6000 96GB), or A100 (40GB/80GB).
     NEVER requests T4 / L4 / V100 / CPU; hard-enforces min_vram_mib >= 38,000 and confirms
     release before creating any replacement session.
  2. Zero writes to `/` or `$HOME`:
     - Validates EVERY writable path strictly under `/mnt/nas/zhiweiw/scratch`.
     - Gives every session (including default) an explicit scratch `--config` sessions JSON,
       and redirects `HOME`, `XDG_CONFIG_HOME`, and `XDG_DATA_HOME` to scratch for both
       in-process `colab_cli`/keyring calls and child `colab` subprocesses (with one-time
       read-only migration of existing credentials/sessions from real `$HOME`).
  3. A100 retry robustness & orphan safety:
     - Tries plain `--gpu A100` FIRST (240s timeout) + `--gpu A100 --high-mem` fallback (240s).
     - Cools down HTTP 403-rejected tiers (including A100, H100, G4) for 30 min (1800s).
     - Tracks assigned endpoints in a locked scratch `endpoint_registry.json` across pool
       branches; after any timeout, reconciles `colab sessions` and PAUSES new allocations
       whenever unresolved `[?]` server-side assignments exist.
     - Distinguishes absent sessions vs. transient probe failures vs. confirmed downgrades;
       confirms `stop` succeeded before ever calling `new` under the same session name.
  4. Concurrency & signal safety:
     - Per-session `flock` prevents concurrent double-provisioning or PID overwrite.
     - Shared `oauth_login.lock` elects a single OAuth login owner across parallel pool branches.
     - Signal handlers only set an in-memory shutdown flag (zero I/O inside signal handlers).
     - Atomic unique-tempfile status persistence (`NamedTemporaryFile` + `os.replace`).
     - `--safe-restart` verifies exact NUL-delimited `/proc/<pid>/cmdline` argv + `/proc/<pid>/stat`
       starttime ticks + per-session restart lock before signaling.
"""

from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

# Capture real user home before any scratch HOME redirection (for read-only migration & proxy script)
REAL_HOME = Path(os.environ.get("U_PHYSREUSE_REAL_HOME") or os.path.expanduser("~")).resolve()
SCRATCH_ROOT = Path("/mnt/nas/zhiweiw/scratch").resolve()
PROJECT_ROOT = Path("/mnt/nas/zhiweiw/projects/embodied_sim").resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Force headless-safe plaintext keyring so Linux D-Bus SecretService never blocks/hangs
os.environ.setdefault("PYTHON_KEYRING_BACKEND", "keyrings.alt.file.PlaintextKeyring")

from u_physreuse.colab.error_classifier import (
    ClassifiedEvent,
    classify_colab_error,
    is_gpu_a100_or_stronger,
)

DEFAULT_CONFIG_YAML = PROJECT_ROOT / "configs" / "u_physreuse" / "colab_compute.yaml"
DEFAULT_TIER_403_COOLDOWN_S = 1800  # 30 minutes cooldown for HTTP 403 entitlement-rejected tiers
DEFAULT_GDRIVE_CONSENT_WAIT_S = 15  # Non-blocking unattended cap before yielding A100 GPU to workers
HARD_MIN_VRAM_MIB = 38000  # Strictly >= A100 40GB (~40536 MiB)
SESSION_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def local_now_str() -> str:
    return dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def validate_session_name(name: str) -> str:
    """Strictly validate session name (collision-free; rejects '.', '..', '/', whitespace)."""
    if not isinstance(name, str) or not SESSION_NAME_RE.fullmatch(name):
        raise ValueError(
            f"Invalid session_name {name!r}: must match ^[A-Za-z0-9_-]{{1,64}}$ (no dots/slashes/spaces)"
        )
    return name


def require_under_scratch(path: Path, label: str, base_cwd: Optional[Path] = None) -> Path:
    """Resolve path (against base_cwd if relative) and enforce it lies within /mnt/nas/zhiweiw/scratch."""
    expanded = path.expanduser()
    if not expanded.is_absolute() and base_cwd is not None:
        expanded = base_cwd / expanded
    resolved = expanded.resolve(strict=False)
    if resolved != SCRATCH_ROOT and SCRATCH_ROOT not in resolved.parents:
        raise ValueError(
            f"Refusing writable path {label} outside scratch root {SCRATCH_ROOT}: {resolved}"
        )
    return resolved


def atomic_write_text(target: Path, content: str, mode: Optional[int] = None) -> None:
    """Write text atomically using a unique temp file in the target directory."""
    safe_target = require_under_scratch(target, label=str(target.name))
    safe_target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(safe_target.parent),
            prefix=f".{safe_target.name}.",
            suffix=".tmp",
            delete=False,
        ) as tf:
            tmp_path = Path(tf.name)
            tf.write(content)
            tf.flush()
            os.fsync(tf.fileno())
        if mode is not None:
            os.chmod(tmp_path, mode)
        os.replace(tmp_path, safe_target)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink()
            except OSError:
                pass


def resolve_session_paths(
    cfg: Dict[str, Any],
    session_name: Optional[str] = None,
    colab_config_path: Optional[Path] = None,
    base_cwd: Optional[Path] = None,
) -> Dict[str, Any]:
    """Resolve & validate all scratch paths for default or isolated parallel pool sessions.

    Pure function (creates no directories or files); validates EVERY writable path under
    `/mnt/nas/zhiweiw/scratch`. Relative paths resolve against `base_cwd` when provided.
    """
    default_session = validate_session_name(str(cfg["session_name"]))
    target_session = validate_session_name(session_name if session_name is not None else default_session)
    rr = cfg["retry_and_reporting"]

    base_status = require_under_scratch(Path(rr["status_file"]), "status_file", base_cwd=base_cwd)
    base_events = require_under_scratch(Path(rr["events_jsonl"]), "events_jsonl", base_cwd=base_cwd)
    base_alerts = require_under_scratch(Path(rr["alerts_log"]), "alerts_log", base_cwd=base_cwd)
    base_oauth_inbox = require_under_scratch(Path(rr["oauth_inbox_file"]), "oauth_inbox_file", base_cwd=base_cwd)
    base_dir = require_under_scratch(base_status.parent, "base_dir", base_cwd=base_cwd)

    # Shared scratch runtime directories for colab_cli logs/history/keyring (zero writes to /)
    colab_home = require_under_scratch(base_dir / "colab_home", "colab_home")
    xdg_config_home = require_under_scratch(colab_home / ".config", "xdg_config_home")
    xdg_data_home = require_under_scratch(colab_home / ".local" / "share", "xdg_data_home")
    oauth_lock = require_under_scratch(base_dir / "oauth_login.lock", "oauth_login_lock")
    registry_file = require_under_scratch(base_dir / "endpoint_registry.json", "endpoint_registry")
    registry_lock = require_under_scratch(base_dir / "endpoint_registry.lock", "endpoint_registry_lock")

    is_default = target_session == default_session and colab_config_path is None
    if is_default:
        session_dir = base_dir
        cfg_file = require_under_scratch(base_dir / "colab_sessions.json", "colab_config_path")
        status_file = base_status
        events_jsonl = base_events
        alerts_log = base_alerts
    else:
        session_dir = require_under_scratch(base_dir / "pool" / target_session, "pool_session_dir")
        cfg_file = require_under_scratch(
            colab_config_path if colab_config_path is not None else (session_dir / "colab_sessions.json"),
            "colab_config_path",
            base_cwd=base_cwd,
        )
        status_file = require_under_scratch(session_dir / "status.json", "status_file")
        events_jsonl = require_under_scratch(session_dir / "events.jsonl", "events_jsonl")
        alerts_log = require_under_scratch(session_dir / "alerts.log", "alerts_log")

    return {
        "session_name": target_session,
        "is_default": is_default,
        "base_dir": base_dir,
        "session_dir": session_dir,
        "status_file": status_file,
        "events_jsonl": events_jsonl,
        "alerts_log": alerts_log,
        "oauth_inbox": base_oauth_inbox,
        "oauth_url_file": require_under_scratch(base_dir / "oauth_url.txt", "oauth_url_file"),
        "oauth_lock_file": oauth_lock,
        "gdrive_url_file": require_under_scratch(session_dir / "gdrive_auth_url.txt", "gdrive_url_file"),
        "gdrive_confirm_file": require_under_scratch(session_dir / "gdrive_auth_confirmed.txt", "gdrive_confirm_file"),
        "pid_file": require_under_scratch(session_dir / "daemon.pid", "pid_file"),
        "meta_file": require_under_scratch(session_dir / "daemon.meta.json", "meta_file"),
        "daemon_lock_file": require_under_scratch(session_dir / "daemon.lock", "daemon_lock_file"),
        "restart_lock_file": require_under_scratch(session_dir / "restart.lock", "restart_lock_file"),
        "stdout_log": require_under_scratch(session_dir / "daemon_stdout.log", "stdout_log"),
        "colab_config_path": cfg_file,
        "colab_home": colab_home,
        "xdg_config_home": xdg_config_home,
        "xdg_data_home": xdg_data_home,
        "registry_file": registry_file,
        "registry_lock_file": registry_lock,
    }


def _bootstrap_scratch_colab_env(paths: Dict[str, Any]) -> Dict[str, str]:
    """Prepare scratch HOME/XDG dirs & perform one-time read-only migration from REAL_HOME."""
    colab_home: Path = paths["colab_home"]
    xdg_config: Path = paths["xdg_config_home"]
    xdg_data: Path = paths["xdg_data_home"]
    colab_cfg_file: Path = paths["colab_config_path"]

    for d in (
        colab_home,
        xdg_config / "colab-cli" / "history",
        xdg_data / "python_keyring",
        colab_cfg_file.parent,
    ):
        require_under_scratch(d, "runtime_dir").mkdir(parents=True, exist_ok=True)

    # One-time read-only migration of existing OAuth keyring from real $HOME into scratch
    scratch_keyring = xdg_data / "python_keyring" / "keyring_pass.cfg"
    legacy_keyring = REAL_HOME / ".local" / "share" / "python_keyring" / "keyring_pass.cfg"
    if not scratch_keyring.exists() and legacy_keyring.is_file():
        try:
            atomic_write_text(scratch_keyring, legacy_keyring.read_text(encoding="utf-8"), mode=0o600)
        except OSError:
            pass

    # One-time read-only migration of legacy sessions.json for the default session only
    if paths["is_default"] and not colab_cfg_file.exists():
        legacy_sessions = REAL_HOME / ".config" / "colab-cli" / "sessions.json"
        if legacy_sessions.is_file():
            try:
                atomic_write_text(colab_cfg_file, legacy_sessions.read_text(encoding="utf-8"), mode=0o600)
            except OSError:
                pass

    # One-time read-only copy of settings.json if present
    scratch_settings = xdg_config / "colab-cli" / "settings.json"
    legacy_settings = REAL_HOME / ".config" / "colab-cli" / "settings.json"
    if not scratch_settings.exists() and legacy_settings.is_file():
        try:
            atomic_write_text(scratch_settings, legacy_settings.read_text(encoding="utf-8"), mode=0o600)
        except OSError:
            pass

    env_updates = {
        "U_PHYSREUSE_REAL_HOME": str(REAL_HOME),
        "HOME": str(colab_home),
        "XDG_CONFIG_HOME": str(xdg_config),
        "XDG_DATA_HOME": str(xdg_data),
        "PYTHON_KEYRING_BACKEND": "keyrings.alt.file.PlaintextKeyring",
    }
    return env_updates


def _read_proc_argv(pid: int) -> Optional[List[str]]:
    cmdline_path = Path(f"/proc/{pid}/cmdline")
    try:
        raw = cmdline_path.read_bytes()
    except OSError:
        return None
    if not raw:
        return None
    return [part.decode("utf-8", errors="replace") for part in raw.split(b"\x00") if part]


def _read_proc_starttime_ticks(pid: int) -> Optional[int]:
    stat_path = Path(f"/proc/{pid}/stat")
    try:
        raw = stat_path.read_text(encoding="utf-8")
    except OSError:
        return None
    rparen = raw.rfind(")")
    if rparen < 0:
        return None
    fields = raw[rparen + 2 :].split()
    # Field 22 in /proc/<pid>/stat is starttime; after ') ' (field 2), index is 19
    if len(fields) <= 19:
        return None
    try:
        return int(fields[19])
    except ValueError:
        return None


def _read_proc_cwd(pid: int) -> Optional[Path]:
    try:
        return Path(os.readlink(f"/proc/{pid}/cwd")).resolve(strict=False)
    except OSError:
        return None


def _read_proc_exe(pid: int) -> Optional[Path]:
    try:
        return Path(os.readlink(f"/proc/{pid}/exe")).resolve(strict=False)
    except OSError:
        return None


def _parse_daemon_argv_identity(
    argv: List[str],
    proc_cwd: Optional[Path] = None,
) -> Optional[Tuple[Path, Path, Optional[str], Optional[Path]]]:
    """Parse exact (script_path, cfg_path, session_name_arg, colab_config_arg) ONLY from
    the Python interpreter execution slot, using the exact same `parse_args()` CLI parser
    as `main()` and rejecting any non-daemon action flags.
    """
    if len(argv) < 2 or proc_cwd is None:
        return None

    # Walk Python interpreter flags after argv[0] to locate the exact script execution slot
    i = 1
    while i < len(argv):
        tok = argv[i]
        if tok == "-":
            return None
        if tok == "--":
            i += 1
            break
        if tok.startswith("--"):
            if tok.startswith("--check-hash-based-pycs="):
                i += 1
                continue
            return None
        if tok.startswith("-"):
            flags = tok[1:]
            if not flags:
                return None
            if "c" in flags or "m" in flags:
                return None
            if flags in ("W", "X"):
                i += 2
                continue
            if flags[0] in ("W", "X"):
                i += 1
                continue
            if all(ch in "uBEIOPsSvqbdix" for ch in flags):
                i += 1
                continue
            return None
        break

    if i >= len(argv):
        return None

    def _resolve_arg_path(p: Path) -> Path:
        expanded = p.expanduser()
        if not expanded.is_absolute():
            return (proc_cwd / expanded).resolve(strict=False)
        return expanded.resolve(strict=False)

    script_path = _resolve_arg_path(Path(argv[i]))
    rest = argv[i + 1 :]
    try:
        parsed_args = parse_args(rest)
    except (SystemExit, argparse.ArgumentError):
        return None

    # Reject non-daemon one-shot CLI action invocations (cannot be a long-running daemon)
    if (
        parsed_args.safe_restart
        or parsed_args.spawn_pool is not None
        or parsed_args.submit_oauth_code is not None
    ):
        return None

    cfg_path = _resolve_arg_path(parsed_args.cfg)
    colab_cfg_arg = _resolve_arg_path(parsed_args.colab_config) if parsed_args.colab_config is not None else None
    return script_path, cfg_path, parsed_args.session_name, colab_cfg_arg


def _verify_daemon_pid_identity(
    pid: int,
    expected_script: Path,
    expected_python_exe: Path,
    target_paths: Dict[str, Any],
    recorded_starttime: Optional[int] = None,
    allow_legacy_without_meta: bool = False,
) -> Optional[int]:
    """Verify exact process identity via `/proc/<pid>/exe`, interpreter execution slot,
    `/proc/<pid>/cwd`, target process's own YAML cfg + resolved paths, and `/proc/<pid>/stat` starttime.
    """
    if pid <= 1 or pid == os.getpid():
        return None
    if recorded_starttime is None and not allow_legacy_without_meta:
        return None

    proc_exe = _read_proc_exe(pid)
    if proc_exe is None or proc_exe != expected_python_exe.resolve(strict=False):
        return None

    argv = _read_proc_argv(pid)
    if not argv:
        return None
    proc_cwd = _read_proc_cwd(pid)
    if proc_cwd is None:
        return None

    parsed = _parse_daemon_argv_identity(argv, proc_cwd=proc_cwd)
    if parsed is None:
        return None
    script_path, proc_cfg_path, sess_arg, colab_cfg_arg = parsed
    if script_path != expected_script.resolve():
        return None

    # Strictly load the target process's own config (explicit --cfg or DEFAULT_CONFIG_YAML); fail closed
    if not proc_cfg_path.is_file():
        return None
    try:
        proc_cfg = yaml.safe_load(proc_cfg_path.read_text(encoding="utf-8"))
        if not isinstance(proc_cfg, dict):
            return None
        proc_paths = resolve_session_paths(
            proc_cfg,
            session_name=sess_arg,
            colab_config_path=colab_cfg_arg,
            base_cwd=proc_cwd,
        )
    except Exception:
        return None

    if proc_paths["session_name"] != target_paths["session_name"]:
        return None
    if proc_paths["session_dir"] != target_paths["session_dir"]:
        return None
    if proc_paths["colab_config_path"] != target_paths["colab_config_path"]:
        return None

    starttime = _read_proc_starttime_ticks(pid)
    if starttime is None:
        return None
    if recorded_starttime is not None and starttime != recorded_starttime:
        return None
    return starttime


def submit_oauth_code_atomically(inbox_path: Path, code: str) -> Path:
    """Write an OAuth authorization code atomically (mode 0600 temp file + rename) into scratch inbox."""
    cleaned = (code or "").strip()
    if not cleaned:
        raise ValueError("OAuth authorization code must not be empty")
    safe_inbox = require_under_scratch(inbox_path, label="oauth_inbox")
    atomic_write_text(safe_inbox, cleaned + "\n", mode=0o600)
    return safe_inbox


def _wait_for_lock_free(lock_path: Path, timeout_s: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fd, fcntl.LOCK_UN)
            return True
        except BlockingIOError:
            time.sleep(0.25)
        finally:
            os.close(fd)
    return False


def safe_restart_daemon(
    cfg_path: Path = DEFAULT_CONFIG_YAML,
    session_name: Optional[str] = None,
    colab_config_path: Optional[Path] = None,
    wait_stop_s: float = 15.0,
    allow_legacy_without_meta: bool = False,
) -> int:
    """Verify syntax in-memory, serialize via restart lock, verify exact PID+starttime, stop, and relaunch."""
    this_file = Path(__file__).resolve()
    # In-memory syntax verification (never writes __pycache__ bytecode files)
    compile(this_file.read_bytes(), str(this_file), "exec")

    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    configured_min_vram = int(cfg["gpu_policy"]["min_vram_mib"])
    if configured_min_vram < HARD_MIN_VRAM_MIB:
        raise ValueError(
            f"Configured gpu_policy.min_vram_mib={configured_min_vram} violates hard >= A100 40GB floor ({HARD_MIN_VRAM_MIB} MiB)"
        )
    default_session = validate_session_name(str(cfg["session_name"]))
    paths = resolve_session_paths(cfg, session_name=session_name, colab_config_path=colab_config_path)
    target_session = paths["session_name"]
    is_default = paths["is_default"]
    paths["session_dir"].mkdir(parents=True, exist_ok=True)

    # Serialize concurrent --safe-restart calls for the same session
    restart_lock_fd = os.open(str(paths["restart_lock_file"]), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(restart_lock_fd, fcntl.LOCK_EX)

        pid_file: Path = paths["pid_file"]
        meta_file: Path = paths["meta_file"]
        recorded_starttime: Optional[int] = None
        old_pid = -1

        if meta_file.exists():
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
                if isinstance(meta, dict) and isinstance(meta.get("pid"), int):
                    old_pid = meta["pid"]
                if isinstance(meta, dict) and isinstance(meta.get("starttime_ticks"), int):
                    recorded_starttime = meta["starttime_ticks"]
            except Exception:
                pass
        if old_pid <= 0 and pid_file.exists():
            try:
                old_pid = int(pid_file.read_text(encoding="utf-8").strip())
            except ValueError:
                old_pid = -1

        expected_py_exe = Path(cfg["conda_env_bin"]) / "python"
        verified_start = _verify_daemon_pid_identity(
            pid=old_pid,
            expected_script=this_file,
            expected_python_exe=expected_py_exe,
            target_paths=paths,
            recorded_starttime=recorded_starttime,
            allow_legacy_without_meta=allow_legacy_without_meta,
        )
        if verified_start is not None:
            print(
                f"[safe-restart] Stopping verified daemon PID={old_pid} (session={target_session}, starttime={verified_start})...",
                flush=True,
            )
            use_pg = False
            try:
                old_pgid = os.getpgid(old_pid)
                use_pg = (old_pgid == old_pid) and (old_pgid != os.getpgrp())
            except OSError:
                use_pg = False

            def _safe_signal(sig: int) -> None:
                # Re-verify PID + exe + argv + starttime right before every signal to defeat PID reuse
                cur_start = _verify_daemon_pid_identity(
                    pid=old_pid,
                    expected_script=this_file,
                    expected_python_exe=expected_py_exe,
                    target_paths=paths,
                    recorded_starttime=verified_start,
                )
                if cur_start != verified_start:
                    return
                try:
                    if use_pg:
                        os.killpg(old_pid, sig)
                    else:
                        os.kill(old_pid, sig)
                except ProcessLookupError:
                    pass

            _safe_signal(signal.SIGTERM)
            deadline = time.monotonic() + wait_stop_s
            while time.monotonic() < deadline:
                if _read_proc_starttime_ticks(old_pid) != verified_start:
                    break
                time.sleep(0.5)
            if _read_proc_starttime_ticks(old_pid) == verified_start:
                print(
                    f"[safe-restart] PID={old_pid} still alive after {wait_stop_s}s; sending SIGKILL.",
                    flush=True,
                )
                _safe_signal(signal.SIGKILL)
                time.sleep(0.5)
        elif old_pid > 0:
            print(
                f"[safe-restart] Refusing to signal unverified PID {old_pid} for session={target_session} (missing/mismatched meta starttime or argv).",
                flush=True,
            )

        # Wait for per-session daemon.lock to be fully released before launching replacement
        if not _wait_for_lock_free(paths["daemon_lock_file"], timeout_s=10.0):
            print(
                f"[safe-restart] ERROR: daemon lock {paths['daemon_lock_file']} is still held; aborting restart.",
                file=sys.stderr,
            )
            return 1

        py_bin = str(Path(cfg["conda_env_bin"]) / "python")
        # Preserve implicit default classification for default session (do NOT pass --colab-config for default!)
        if is_default:
            py_cmd = [py_bin, str(this_file), "--cfg", str(cfg_path)]
        else:
            py_cmd = [
                py_bin,
                str(this_file),
                "--cfg",
                str(cfg_path),
                "--session-name",
                target_session,
                "--colab-config",
                str(paths["colab_config_path"]),
            ]

        stdout_log: Path = paths["stdout_log"]
        stdout_log.parent.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env["U_PHYSREUSE_REAL_HOME"] = str(REAL_HOME)
        env["PYTHON_KEYRING_BACKEND"] = "keyrings.alt.file.PlaintextKeyring"
        env["PYTHONUNBUFFERED"] = "1"

        proxy_script_raw = str(cfg.get("proxy_env_script", "")).strip()
        proxy_script = Path(proxy_script_raw) if proxy_script_raw else Path()
        if proxy_script_raw.startswith("~"):
            proxy_script = REAL_HOME / proxy_script_raw[2:]
        if proxy_script_raw and proxy_script.is_file() and not (env.get("https_proxy") or env.get("HTTPS_PROXY")):
            quoted_cmd = " ".join(shlex.quote(c) for c in py_cmd)
            launch_cmd = [
                "bash",
                "-lc",
                f"source {shlex.quote(str(proxy_script))} && proxy_on && exec {quoted_cmd}",
            ]
        else:
            launch_cmd = py_cmd

        with open(stdout_log, "a", encoding="utf-8") as log_f:
            proc = subprocess.Popen(
                launch_cmd,
                stdout=log_f,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
                env=env,
            )

        # Verify the newly spawned child writes its own PID + starttime into the expected directory
        verify_deadline = time.monotonic() + 10.0
        verified_child = False
        while time.monotonic() < verify_deadline:
            if proc.poll() is not None:
                print(
                    f"[safe-restart] ERROR: new daemon exited immediately rc={proc.returncode}. Check {stdout_log}",
                    file=sys.stderr,
                )
                return 1
            if meta_file.exists() and pid_file.exists():
                try:
                    m = json.loads(meta_file.read_text(encoding="utf-8"))
                    p_txt = int(pid_file.read_text(encoding="utf-8").strip())
                    if (
                        isinstance(m, dict)
                        and m.get("pid") == proc.pid
                        and p_txt == proc.pid
                        and isinstance(m.get("starttime_ticks"), int)
                        and _read_proc_starttime_ticks(proc.pid) == m.get("starttime_ticks")
                    ):
                        verified_child = True
                        break
                except Exception:
                    pass
            time.sleep(0.25)

        if not verified_child:
            print(
                f"[safe-restart] ERROR: child PID={proc.pid} did not write verified PID+starttime to {meta_file} within 10s.",
                file=sys.stderr,
            )
            return 1

        print(f"[safe-restart] Started and verified session={target_session} PID={proc.pid} (log={stdout_log})", flush=True)
        return 0
    finally:
        try:
            fcntl.flock(restart_lock_fd, fcntl.LOCK_UN)
        finally:
            os.close(restart_lock_fd)


class ColabA100Daemon:
    def __init__(
        self,
        cfg_path: Path = DEFAULT_CONFIG_YAML,
        session_name: Optional[str] = None,
        colab_config_path: Optional[Path] = None,
    ) -> None:
        self.cfg_path = cfg_path
        self.cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        paths = resolve_session_paths(self.cfg, session_name=session_name, colab_config_path=colab_config_path)

        configured_min_vram = int(self.cfg["gpu_policy"]["min_vram_mib"])
        if configured_min_vram < HARD_MIN_VRAM_MIB:
            raise ValueError(
                f"Configured gpu_policy.min_vram_mib={configured_min_vram} violates hard >= A100 40GB floor ({HARD_MIN_VRAM_MIB} MiB)"
            )

        self.paths = paths
        self.session_name: str = paths["session_name"]
        self.colab_config_path: Path = paths["colab_config_path"]
        self.colab_bin: str = str(Path(self.cfg["conda_env_bin"]) / "colab")
        self.python_bin: str = str(Path(self.cfg["conda_env_bin"]) / "python")
        self.preferred_gpus: List[str] = list(self.cfg["gpu_policy"]["preferred_gpus"])
        self.min_vram_mib: int = max(HARD_MIN_VRAM_MIB, configured_min_vram)
        self.mount_point: str = self.cfg["gdrive"]["mount_point"]
        self.workspace_subdir: str = self.cfg["gdrive"]["workspace_subdir"]

        rr = self.cfg["retry_and_reporting"]
        self.base_interval_s: int = int(rr["base_interval_s"])
        self.max_backoff_s: int = int(rr["max_backoff_s"])
        self.keepalive_interval_s: int = int(rr["keepalive_interval_s"])
        self.tier_403_cooldown_s: int = int(rr.get("tier_403_cooldown_s", DEFAULT_TIER_403_COOLDOWN_S))
        self.gdrive_consent_wait_s: int = max(
            1,
            min(60, int(rr.get("gdrive_consent_wait_s", DEFAULT_GDRIVE_CONSENT_WAIT_S))),
        )

        self.status_file: Path = paths["status_file"]
        self.events_jsonl: Path = paths["events_jsonl"]
        self.alerts_log: Path = paths["alerts_log"]
        self.oauth_inbox: Path = paths["oauth_inbox"]
        self.oauth_url_file: Path = paths["oauth_url_file"]
        self.oauth_lock_file: Path = paths["oauth_lock_file"]
        self.gdrive_url_file: Path = paths["gdrive_url_file"]
        self.gdrive_confirm_file: Path = paths["gdrive_confirm_file"]
        self.pid_file: Path = paths["pid_file"]
        self.meta_file: Path = paths["meta_file"]
        self.daemon_lock_file: Path = paths["daemon_lock_file"]
        self.registry_file: Path = paths["registry_file"]
        self.registry_lock_file: Path = paths["registry_lock_file"]

        for p in (
            self.status_file,
            self.events_jsonl,
            self.alerts_log,
            self.pid_file,
            self.meta_file,
            self.daemon_lock_file,
            self.colab_config_path,
            self.oauth_lock_file,
            self.registry_file,
        ):
            require_under_scratch(p, str(p.name)).parent.mkdir(parents=True, exist_ok=True)

        # Acquire exclusive per-session flock BEFORE writing PID/status or provisioning
        self._lock_fd = os.open(str(self.daemon_lock_file), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(self._lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            os.close(self._lock_fd)
            self._lock_fd = -1
            raise RuntimeError(
                f"Another ColabA100Daemon instance already holds lock for session '{self.session_name}' ({self.daemon_lock_file})"
            ) from exc

        # Redirect HOME/XDG to scratch for both in-process colab_cli/keyring and subprocesses
        self._scratch_env = _bootstrap_scratch_colab_env(paths)
        for k, v in self._scratch_env.items():
            os.environ[k] = v

        self.running = True
        self._stop_signal: Optional[int] = None
        self.attempt_count = 0
        self.error_counts: Dict[str, int] = {}
        self.last_error_code: Optional[str] = None
        # Cooldown map keyed by uppercase GPU tier ("H100", "G4", "A100") or variant ("A100_HIGH_MEM")
        self.tier_403_cooldown_until: Dict[str, float] = {}
        self.state: Dict[str, Any] = {
            "pid": os.getpid(),
            "session_name": self.session_name,
            "colab_config_path": str(self.colab_config_path),
            "state": "STARTING",
            "preferred_gpus": self.preferred_gpus,
            "min_vram_mib": self.min_vram_mib,
            "allocated_gpu": None,
            "allocated_vram_mib": None,
            "allocated_endpoint": None,
            "gdrive_mounted": False,
            "gdrive_workspace": None,
            "oauth_url": None,
            "gdrive_auth_url": None,
            "attempt_count": 0,
            "last_event": None,
            "error_counts": {},
            "tier_403_cooldown_until_utc": {},
            "orphan_sessions": [],
            "unresolved_orphan_sessions": [],
            "updated_at_local": local_now_str(),
            "updated_at_utc": utc_now_iso(),
        }

        atomic_write_text(self.pid_file, f"{os.getpid()}\n")
        atomic_write_text(
            self.meta_file,
            json.dumps(
                {
                    "pid": os.getpid(),
                    "starttime_ticks": _read_proc_starttime_ticks(os.getpid()),
                    "script": str(Path(__file__).resolve()),
                    "session_name": self.session_name,
                    "colab_config_path": str(self.colab_config_path),
                    "started_at_utc": utc_now_iso(),
                },
                indent=2,
            )
            + "\n",
        )

    def close(self) -> None:
        if getattr(self, "_lock_fd", -1) >= 0:
            try:
                fcntl.flock(self._lock_fd, fcntl.LOCK_UN)
            except OSError:
                pass
            try:
                os.close(self._lock_fd)
            except OSError:
                pass
            self._lock_fd = -1

    def _emit_alert(self, code: str, severity: str, message: str, extra: Optional[Dict[str, Any]] = None) -> None:
        ts = local_now_str()
        line = f"[{ts}] [{severity}] [{code}] {message}"
        print(line, flush=True)
        with open(self.alerts_log, "a", encoding="utf-8") as f:
            f.write(line + "\n")
        rec = {
            "ts_local": ts,
            "ts_utc": utc_now_iso(),
            "code": code,
            "severity": severity,
            "message": message,
            "extra": extra or {},
        }
        with open(self.events_jsonl, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.state["last_event"] = rec
        self._flush_status()

    def _flush_status(self) -> None:
        self.state["attempt_count"] = self.attempt_count
        self.state["error_counts"] = dict(self.error_counts)
        now_wall = time.time()
        self.state["tier_403_cooldown_until_utc"] = {
            tier: dt.datetime.fromtimestamp(ts, tz=dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            for tier, ts in self.tier_403_cooldown_until.items()
            if ts > now_wall
        }
        self.state["updated_at_local"] = local_now_str()
        self.state["updated_at_utc"] = utc_now_iso()
        atomic_write_text(
            self.status_file,
            json.dumps(self.state, indent=2, ensure_ascii=False) + "\n",
        )

    def _update_endpoint_registry(
        self,
        add_endpoint: Optional[str] = None,
        remove_endpoint: Optional[str] = None,
    ) -> Dict[str, Dict[str, Any]]:
        """Atomically read/update shared scratch endpoint ownership registry across pool branches."""
        fd = os.open(str(self.registry_lock_file), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            reg: Dict[str, Dict[str, Any]] = {}
            if self.registry_file.exists():
                try:
                    raw = json.loads(self.registry_file.read_text(encoding="utf-8"))
                    if isinstance(raw, dict):
                        reg = raw
                except Exception:
                    reg = {}

            changed = False
            if remove_endpoint and remove_endpoint in reg:
                reg.pop(remove_endpoint, None)
                changed = True
            if add_endpoint:
                reg[add_endpoint] = {
                    "session_name": self.session_name,
                    "colab_config_path": str(self.colab_config_path),
                    "pid": os.getpid(),
                    "updated_at_utc": utc_now_iso(),
                }
                changed = True
            if changed:
                atomic_write_text(self.registry_file, json.dumps(reg, indent=2, ensure_ascii=False) + "\n")
            return reg
        finally:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)

    def _has_valid_oauth_token(self) -> bool:
        try:
            from colab_cli import auth as cauth
            from google.auth.transport.requests import Request
            from google.oauth2.credentials import Credentials

            raw = cauth._get_token_from_keyring()
            if not raw:
                return False
            creds = Credentials.from_authorized_user_info(json.loads(raw), cauth.PUBLIC_SCOPES)
            if creds.valid:
                return True
            if creds.expired and creds.refresh_token:
                creds.refresh(Request())
                cauth._save_token_to_keyring(creds.to_json())
                return True
            return False
        except Exception as exc:
            self._emit_alert("OAUTH_CHECK_ERROR", "WARN", f"检查本地 OAuth 凭证时出现异常: {exc}")
            return False

    def _claim_oauth_inbox_code(self) -> Optional[str]:
        """Atomically claim oauth_inbox via rename so no two readers can race on the code."""
        if not self.oauth_inbox.exists():
            return None
        claimed = self.oauth_inbox.with_name(f".oauth_code_claimed_{os.getpid()}_{time.time_ns()}.txt")
        try:
            os.replace(self.oauth_inbox, claimed)
        except FileNotFoundError:
            return None
        except OSError:
            return None
        try:
            code = claimed.read_text(encoding="utf-8").strip()
            return code or None
        finally:
            try:
                claimed.unlink()
            except OSError:
                pass

    def _ensure_oauth_login(self) -> bool:
        """Ensure valid Google OAuth2 credentials exist; elect single login owner via flock."""
        if self._has_valid_oauth_token():
            self.state["oauth_url"] = None
            return True

        while self.running:
            if self._has_valid_oauth_token():
                self.state["oauth_url"] = None
                return True

            oauth_fd = os.open(str(self.oauth_lock_file), os.O_CREAT | os.O_RDWR, 0o600)
            is_owner = False
            try:
                try:
                    fcntl.flock(oauth_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    is_owner = True
                except BlockingIOError:
                    is_owner = False

                if not is_owner:
                    if self.state.get("state") != "WAITING_FOR_SHARED_OAUTH":
                        self.state["state"] = "WAITING_FOR_SHARED_OAUTH"
                        self._flush_status()
                    time.sleep(2.0)
                    continue

                # Re-check token after acquiring lock in case previous owner just finished
                if self._has_valid_oauth_token():
                    self.state["oauth_url"] = None
                    return True

                from importlib import resources
                from colab_cli import auth as cauth
                from google_auth_oauthlib.flow import InstalledAppFlow

                cfg_res = resources.files("colab_cli").joinpath("oauth_config.json")
                client_config = json.loads(cfg_res.read_text(encoding="utf-8"))
                flow = InstalledAppFlow.from_client_config(client_config, cauth.PUBLIC_SCOPES)
                flow.redirect_uri = cauth.REMOTE_REDIRECT_URI
                auth_url, _ = flow.authorization_url(prompt="consent", token_usage="remote")

                self.state["state"] = "AWAITING_OAUTH_LOGIN"
                self.state["oauth_url"] = auth_url
                atomic_write_text(self.oauth_url_file, auth_url + "\n")
                self._emit_alert(
                    "OAUTH_LOGIN_REQUIRED",
                    "ACTION_REQUIRED",
                    f"请用户在浏览器打开下方 Google OAuth 链接完成登陆，并通过原子命令提交授权码: python u_physreuse/colab/colab_a100_daemon.py --submit-oauth-code <授权码>（或原子重命名至 {self.oauth_inbox}）:\n{auth_url}",
                    {"oauth_url": auth_url, "inbox_file": str(self.oauth_inbox)},
                )

                while self.running:
                    if self._has_valid_oauth_token():
                        self.state["oauth_url"] = None
                        self._emit_alert("OAUTH_LOGIN_DETECTED", "INFO", "检测到已有有效 Google OAuth 凭证，继续申请高阶显卡。")
                        return True

                    code = self._claim_oauth_inbox_code()
                    if code:
                        try:
                            flow.fetch_token(code=code)
                            creds = flow.credentials
                            cauth._save_token_to_keyring(creds.to_json())
                            self.state["oauth_url"] = None
                            self._emit_alert("OAUTH_LOGIN_SUCCESS", "INFO", "Google OAuth2 登陆成功并已持久化凭证！立即开始申请 >= A100 40GB 显卡。")
                            return True
                        except Exception as exc:
                            ev = classify_colab_error(str(exc), 1)
                            self._emit_alert(
                                f"OAUTH_EXCHANGE_FAILED_{ev.code}",
                                "ERROR",
                                f"授权码兑换失败（可能已过期或网络错误）: {exc}；已重新生成新 OAuth 链接，请重新登陆。",
                            )
                            flow = InstalledAppFlow.from_client_config(client_config, cauth.PUBLIC_SCOPES)
                            flow.redirect_uri = cauth.REMOTE_REDIRECT_URI
                            auth_url, _ = flow.authorization_url(prompt="consent", token_usage="remote")
                            self.state["oauth_url"] = auth_url
                            atomic_write_text(self.oauth_url_file, auth_url + "\n")
                            self._emit_alert("OAUTH_LOGIN_REQUIRED", "ACTION_REQUIRED", f"新授权链接:\n{auth_url}", {"oauth_url": auth_url})
                    time.sleep(2.0)
                return False
            finally:
                if is_owner:
                    try:
                        fcntl.flock(oauth_fd, fcntl.LOCK_UN)
                    except OSError:
                        pass
                os.close(oauth_fd)
        return False

    def _run_colab_cmd(
        self,
        args: List[str],
        timeout_s: int = 120,
        input_text: Optional[str] = None,
    ) -> Tuple[int, str]:
        cmd = [
            self.colab_bin,
            "--auth=oauth2",
            "--config",
            str(self.colab_config_path),
        ] + args
        env = os.environ.copy()
        env.update(self._scratch_env)
        try:
            run_kwargs: Dict[str, Any] = {
                "capture_output": True,
                "text": True,
                "timeout": timeout_s,
                "env": env,
            }
            if input_text is not None:
                run_kwargs["input"] = input_text
            else:
                run_kwargs["stdin"] = subprocess.DEVNULL
            proc = subprocess.run(cmd, **run_kwargs)
            combined = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
            return proc.returncode, combined.strip()
        except subprocess.TimeoutExpired as exc:
            out = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
            err = (exc.stderr or "") if isinstance(exc.stderr, str) else ""
            return 124, f"Command timed out after {timeout_s}s: {' '.join(cmd)}\n{out}\n{err}".strip()
        except Exception as exc:
            return 1, f"Subprocess execution error: {exc}"

    def _run_colab_exec_structured(self, code: str, timeout_s: int = 60) -> Tuple[int, str, str]:
        """Run code in self.session_name via `colab exec -s <session>` stdin, returning (rc, stdout, stderr)."""
        cmd = [
            self.colab_bin,
            "--auth=oauth2",
            "--config",
            str(self.colab_config_path),
            "exec",
            "-s",
            self.session_name,
        ]
        env = os.environ.copy()
        env.update(self._scratch_env)
        try:
            proc = subprocess.run(
                cmd,
                input=code,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                env=env,
            )
            return proc.returncode, (proc.stdout or ""), (proc.stderr or "")
        except subprocess.TimeoutExpired as exc:
            out = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
            err = (exc.stderr or "") if isinstance(exc.stderr, str) else ""
            return 124, out, f"Command timed out after {timeout_s}s: {' '.join(cmd)}\n{err}".strip()
        except Exception as exc:
            return 1, "", f"Subprocess execution error: {exc}"

    def _get_local_session_endpoint(self) -> Optional[str]:
        """Read locally persisted endpoint for self.session_name from scratch sessions JSON."""
        if not self.colab_config_path.exists():
            return None
        try:
            data = json.loads(self.colab_config_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                sess = data.get(self.session_name)
                if isinstance(sess, dict) and isinstance(sess.get("endpoint"), str):
                    return sess["endpoint"]
        except Exception:
            return None
        return None

    def _verify_allocated_gpu(self) -> Tuple[bool, Optional[str], int, str]:
        """Run nvidia-smi inside the allocated Colab session and strictly enforce >= A100 40GB.

        Requires a valid positive numeric MiB reading before classifying a GPU downgrade;
        unreadable measurements (e.g. 'N/A') return (False, None, 0, payload) so the
        caller preserves the session rather than destructively stopping it.
        """
        code = (
            "import subprocess\n"
            "out = subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total','--format=csv,noheader'], text=True).strip()\n"
            "print('GPU_VERIFY::' + out)\n"
        )
        rc, out = self._run_colab_cmd(["exec", "-s", self.session_name], timeout_s=60, input_text=code)
        if rc != 0:
            return False, None, 0, out
        floor_mib = max(HARD_MIN_VRAM_MIB, self.min_vram_mib)
        for line in out.splitlines():
            if "GPU_VERIFY::" in line:
                payload = line.split("GPU_VERIFY::", 1)[1].strip()
                parts = [p.strip() for p in payload.split(",")]
                if len(parts) >= 2:
                    gpu_name = parts[0]
                    if not gpu_name or gpu_name.upper() in ("N/A", "UNKNOWN", "[N/A]", "[NOT SUPPORTED]"):
                        return False, None, 0, payload
                    # Full-match positive integer MiB (rejects '-1 MiB', 'N/A', '0 MiB', etc.)
                    m = re.fullmatch(r"(\d+)(?:\s*MiB)?", parts[1], re.IGNORECASE)
                    if not m:
                        return False, None, 0, payload
                    vram_mib = int(m.group(1))
                    if vram_mib <= 0:
                        return False, None, 0, payload
                    ok = is_gpu_a100_or_stronger(gpu_name, vram_mib, floor_mib)
                    return ok, gpu_name, vram_mib, payload
        return False, None, 0, out

    def _list_colab_sessions(self) -> Tuple[bool, List[Dict[str, str]], str]:
        """Call `cstate.client.list_assignments()` directly so auth/HTTP/network errors
        always propagate (never swallowed on an empty local store) and join against local store.
        """
        probe_script = (
            "import json, sys\n"
            "from colab_cli.auth import AuthProvider\n"
            "from colab_cli.common import state as cstate\n"
            "from colab_cli.state import StateStore\n"
            "cstate.auth_provider = AuthProvider.OAUTH2\n"
            "cstate.config_path = sys.argv[1]\n"
            "store = StateStore(sys.argv[1])\n"
            "cstate._store = store\n"
            "assignments = cstate.client.list_assignments()\n"
            "local_sessions = store.list()\n"
            "name_by_ep = {s.endpoint: s.name for s in local_sessions.values()}\n"
            "rows = [\n"
            "    {\n"
            "        'name': name_by_ep.get(a.endpoint, '?'),\n"
            "        'endpoint': str(a.endpoint),\n"
            "        'hardware': 'CPU' if str(a.accelerator.value) == 'NONE' else str(a.accelerator.value),\n"
            "        'shape': str(a.machine_shape.name),\n"
            "        'variant': str(a.variant.name),\n"
            "    }\n"
            "    for a in assignments\n"
            "]\n"
            "print('SESSIONS_JSON::' + json.dumps(rows))\n"
        )
        env = os.environ.copy()
        env.update(self._scratch_env)
        try:
            proc = subprocess.run(
                [self.python_bin, "-c", probe_script, str(self.colab_config_path)],
                capture_output=True,
                text=True,
                stdin=subprocess.DEVNULL,
                timeout=45,
                env=env,
            )
        except subprocess.TimeoutExpired as exc:
            return False, [], f"Authenticated session list timed out after 45s: {exc}"
        except Exception as exc:
            return False, [], f"Authenticated session list execution error: {exc}"

        combined = ((proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")).strip()
        if proc.returncode != 0:
            return False, [], combined

        for line in (proc.stdout or "").splitlines():
            if line.startswith("SESSIONS_JSON::"):
                raw_json = line.split("SESSIONS_JSON::", 1)[1]
                try:
                    rows = json.loads(raw_json)
                    if isinstance(rows, list):
                        return True, rows, combined
                except Exception as exc:
                    return False, [], f"Failed to decode SESSIONS_JSON: {exc} | {combined[:240]}"
        return False, [], f"Missing SESSIONS_JSON marker in response: {combined[:240]}"

    def _stop_session_and_confirm(self, reason: str, expected_endpoint: Optional[str] = None) -> bool:
        """Stop self.session_name and confirm via `colab sessions` that it is released."""
        ep_before = expected_endpoint or self._get_local_session_endpoint()
        rc, out = self._run_colab_cmd(["stop", "-s", self.session_name], timeout_s=60)
        if rc != 0:
            self._emit_alert(
                "SESSION_STOP_FAILED",
                "ERROR",
                f"释放会话 `{self.session_name}` 失败（原因: {reason}, rc={rc}），暂停重新申请以避免泄漏 VM: {out[:240]}",
                {"reason": reason, "rc": rc, "endpoint": ep_before},
            )
            return False

        ok_list, sessions, raw_sess = self._list_colab_sessions()
        if not ok_list:
            self._emit_alert(
                "SESSION_STOP_VERIFY_FAILED",
                "ERROR",
                f"执行 stop 后无法通过 `colab sessions` 确认释放 `{self.session_name}`: {raw_sess[:240]}",
                {"reason": reason, "endpoint": ep_before},
            )
            return False

        still_present = [
            s
            for s in sessions
            if s["name"] == self.session_name or (ep_before is not None and s["endpoint"] == ep_before)
        ]
        if still_present:
            self._emit_alert(
                "SESSION_STILL_ACTIVE_AFTER_STOP",
                "ERROR",
                f"执行 stop 后服务端仍存在 `{self.session_name}` / {ep_before}: {still_present}，拒绝创建新会话。",
                {"reason": reason, "still_present": still_present},
            )
            return False

        if ep_before:
            self._update_endpoint_registry(remove_endpoint=ep_before)
        self.state["allocated_gpu"] = None
        self.state["allocated_vram_mib"] = None
        self.state["allocated_endpoint"] = None
        return True

    def _probe_gdrive_consent_dryrun(self, sess: Any, cstate: Any, silent: bool = False) -> Tuple[Optional[bool], Optional[str]]:
        """Run Colab's dryrun=true Drive credential propagation check BEFORE touching the remote kernel.

        Returns:
          (True, None)        - Drive consent is already granted; safe to run drive.mount().
          (False, auth_url)   - Extra user browser consent is required (kernel remains 100% idle).
          (None, None)        - Transient HTTP/network error during pre-check.
        """
        from colab_cli.auth import AuthProvider, get_credentials
        from colab_cli.utils import get_status_code

        url = f"{cstate.client.colab_domain}/tun/m/credentials-propagation/{sess.endpoint}"
        params = {
            "authuser": "0",
            "authtype": "dfs_ephemeral",
            "version": "2",
            "dryrun": "true",
            "propagate": "true",
            "record": "false",
        }
        creds = get_credentials(cstate.client_oauth_config, provider=AuthProvider.OAUTH2)
        resp = creds.request("GET", url, params=params)
        sc = get_status_code(resp)
        if sc != 200:
            if not silent:
                ev = classify_colab_error(f"HTTP {sc} {resp.text}", 1)
                self._emit_alert(f"GDRIVE_PROPAGATE_GET_{ev.code}", "ERROR", f"Drive 挂载预检失败 ({sc}): {ev.summary_zh}")
            return None, None
        token = json.loads(resp.text.split("\n", 1)[-1]).get("token")
        headers = {"x-goog-colab-token": token}
        resp2 = creds.request("POST", url, params=params, headers=headers, files={"file_id": (None, "empty.ipynb")})
        sc2 = get_status_code(resp2)
        if sc2 != 200:
            if not silent:
                ev = classify_colab_error(f"HTTP {sc2} {resp2.text}", 1)
                self._emit_alert(f"GDRIVE_PROPAGATE_DRYRUN_{ev.code}", "ERROR", f"Drive 授权检测失败 ({sc2}): {ev.summary_zh}")
            return None, None
        data = json.loads(resp2.text.split("\n", 1)[-1])
        if data.get("success"):
            return True, None
        return False, str(data.get("unauthorized_redirect_uri", "") or "")

    def _wait_bounded_gdrive_consent(self, uri: str, emit_alert: bool = True) -> bool:
        """Persist gdrive_auth_url cleanly and wait at most self.gdrive_consent_wait_s (default 15s)
        for gdrive_auth_confirmed.txt. Never blocks indefinitely when user is away.
        """
        prev_url = self.state.get("gdrive_auth_url")
        self.state["state"] = "AWAITING_GDRIVE_CONSENT"
        self.state["gdrive_auth_url"] = uri
        atomic_write_text(self.gdrive_url_file, uri + "\n")
        if emit_alert or uri != prev_url:
            self._emit_alert(
                "GDRIVE_AUTH_REQUIRED",
                "ACTION_REQUIRED",
                f"Google Drive 挂载需要额外授权（最多等待 {self.gdrive_consent_wait_s}s，若用户暂离将立即释放 GPU 进入 GPU_READY_GDRIVE_MOUNT_PENDING 保活待命）。请打开下方链接授权后创建 {self.gdrive_confirm_file}:\n{uri}",
                {"gdrive_auth_url": uri, "max_wait_s": self.gdrive_consent_wait_s},
            )
        else:
            self._flush_status()

        deadline = time.monotonic() + self.gdrive_consent_wait_s
        while self.running and time.monotonic() < deadline:
            if self.gdrive_confirm_file.exists():
                try:
                    self.gdrive_confirm_file.unlink()
                except OSError:
                    pass
                return True
            time.sleep(1.0)
        return False

    def _check_keepalive_rest(self) -> Tuple[bool, str]:
        """Verify the allocated Colab VM is still assigned via REST `list_assignments()` ONLY.

        Never executes code on the Jupyter kernel, so long-running (>60s) worker training
        cells never cause keepalive timeouts or false `SESSION_LOST` resets.
        """
        expected_ep = self.state.get("allocated_endpoint") or self._get_local_session_endpoint()
        ok_list, sessions, raw_out = self._list_colab_sessions()
        if not ok_list:
            # Transient network/proxy failure: preserve active state until server confirms loss
            self._emit_alert(
                "KEEPALIVE_REST_TRANSIENT_WARN",
                "WARN",
                f"REST 保活查询临时异常，保留当前活跃 GPU 会话 `{self.session_name}` ({expected_ep}): {raw_out[:200]}",
                {"endpoint": expected_ep},
            )
            return True, raw_out

        still_assigned = any(
            (expected_ep is not None and s["endpoint"] == expected_ep) or s["name"] == self.session_name
            for s in sessions
        )
        if still_assigned:
            return True, raw_out
        if expected_ep:
            self._update_endpoint_registry(remove_endpoint=expected_ep)
        return False, f"Assignment {expected_ep or self.session_name} no longer present in server list_assignments(): {sessions}"

    def _attempt_gdrive_mount(self, silent_if_still_unconsented: bool = False) -> bool:
        """Attempt mounting Google Drive on the active Colab session without blocking unattended runs
        or contending with busy worker kernels while unconsented.
        """
        ws = f"{self.mount_point}/{self.workspace_subdir}"
        exact_marker = f"GDRIVE_MOUNTED_OK::{ws}"

        try:
            from colab_cli.auth import AuthProvider, get_credentials
            from colab_cli.common import state as cstate
            from colab_cli.history import HistoryLogger
            from colab_cli.runtime import ColabRuntime
            from colab_cli.state import StateStore
            from colab_cli.utils import get_status_code

            cstate.auth_provider = AuthProvider.OAUTH2
            cstate.config_path = str(self.colab_config_path)
            cstate._store = StateStore(str(self.colab_config_path))
            cstate._history = HistoryLogger(str(self.paths["xdg_config_home"] / "colab-cli" / "history"))

            sess = cstate.get_session(self.session_name)

            # On silent keepalive retries, probe REST dryrun FIRST (zero Jupyter kernel contention!)
            prechecked_consented: Optional[bool] = None
            prechecked_uri: Optional[str] = None
            if silent_if_still_unconsented and not self.gdrive_confirm_file.exists():
                prechecked_consented, prechecked_uri = self._probe_gdrive_consent_dryrun(sess, cstate, silent=True)
                if prechecked_consented is None:
                    self.state["state"] = "GPU_READY_GDRIVE_MOUNT_PENDING"
                    self._flush_status()
                    return False
                if not prechecked_consented:
                    if prechecked_uri:
                        self.state["gdrive_auth_url"] = prechecked_uri
                        atomic_write_text(self.gdrive_url_file, prechecked_uri + "\n")
                    self.state["state"] = "GPU_READY_GDRIVE_MOUNT_PENDING"
                    self._flush_status()
                    return False

            if not silent_if_still_unconsented:
                self.state["state"] = "MOUNTING_GDRIVE"
                self._flush_status()

            check_and_prepare_code = (
                "import os\n"
                f"if os.path.isdir({self.mount_point + '/MyDrive'!r}):\n"
                f"    ws = {ws!r}\n"
                "    os.makedirs(ws, exist_ok=True)\n"
                "    if os.path.isdir(ws):\n"
                "        print('GDRIVE_MOUNTED_OK::' + ws)\n"
                "else:\n"
                "    print('GDRIVE_NOT_MOUNTED')\n"
            )
            rc, stdout_txt, stderr_txt = self._run_colab_exec_structured(check_and_prepare_code, timeout_s=45)
            stdout_lines = [ln.strip() for ln in stdout_txt.splitlines()]
            if rc == 0 and any(ln == exact_marker for ln in stdout_lines):
                self.state["gdrive_mounted"] = True
                self.state["gdrive_workspace"] = ws
                self.state["gdrive_auth_url"] = None
                self._emit_alert("GDRIVE_ALREADY_MOUNTED", "INFO", f"Google Drive 已挂载至 {self.mount_point}，工作区 {ws} 就绪。")
                return True
            if rc != 0:
                self._emit_alert(
                    "GDRIVE_CHECK_FAILED",
                    "WARN",
                    f"Google Drive 预检执行失败（可能内核繁忙，保留 GPU 待下轮重试, rc={rc}）: {(stderr_txt or stdout_txt).strip()[:220]}",
                )
                return False

            # Pre-check consent via REST BEFORE launching drive.mount() on the remote kernel
            if prechecked_consented is True:
                consented, auth_uri = True, None
            else:
                consented, auth_uri = self._probe_gdrive_consent_dryrun(sess, cstate, silent=silent_if_still_unconsented)
            if consented is None:
                return False
            if not consented:
                if silent_if_still_unconsented and not self.gdrive_confirm_file.exists():
                    if auth_uri:
                        self.state["gdrive_auth_url"] = auth_uri
                        atomic_write_text(self.gdrive_url_file, auth_uri + "\n")
                    self.state["state"] = "GPU_READY_GDRIVE_MOUNT_PENDING"
                    self._flush_status()
                    return False

                confirmed = self._wait_bounded_gdrive_consent(auth_uri or "", emit_alert=not silent_if_still_unconsented)
                if not confirmed:
                    self.state["state"] = "GPU_READY_GDRIVE_MOUNT_PENDING"
                    self._emit_alert(
                        "GDRIVE_CONSENT_DEFERRED_GPU_READY",
                        "INFO",
                        f"等待 Drive 授权超过 {self.gdrive_consent_wait_s}s，已非阻塞转入 GPU_READY_GDRIVE_MOUNT_PENDING：当前 GPU（{self.state.get('allocated_gpu')}）保持活跃可供研究任务立即调用；待用户授权并创建 {self.gdrive_confirm_file} 后自动补挂 Drive。",
                        {"gdrive_auth_url": self.state.get("gdrive_auth_url")},
                    )
                    return False

                # User confirmed; re-verify dryrun before touching kernel
                consented2, auth_uri2 = self._probe_gdrive_consent_dryrun(sess, cstate, silent=False)
                if not consented2:
                    if auth_uri2:
                        self.state["gdrive_auth_url"] = auth_uri2
                        atomic_write_text(self.gdrive_url_file, auth_uri2 + "\n")
                    self.state["state"] = "GPU_READY_GDRIVE_MOUNT_PENDING"
                    self._emit_alert(
                        "GDRIVE_CONSENT_NOT_YET_EFFECTIVE",
                        "WARN",
                        "检测到确认标记但 Google Drive 授权尚未生效，继续保持 GPU_READY_GDRIVE_MOUNT_PENDING。",
                    )
                    return False

            runtime = ColabRuntime(sess.url, sess.token, session_name=sess.name, history=cstate.history)
            consent_aborted = False

            def nonblocking_drivefs_hook(deserialize_msg, wsclient):
                nonlocal consent_aborted
                content = deserialize_msg.get("content", {})
                if content.get("request", {}).get("authType") != "dfs_ephemeral":
                    return False
                msg_id = deserialize_msg.get("metadata", {}).get("colab_msg_id")

                def _send_hook_reply(error_msg: Optional[str] = None) -> None:
                    val: Dict[str, Any] = {"type": "colab_reply", "colab_msg_id": msg_id}
                    if error_msg is not None:
                        val["error"] = error_msg
                    reply = wsclient.session.msg("input_reply", {"value": val})
                    if "header" in deserialize_msg:
                        reply["parent_header"] = deserialize_msg["header"]
                    try:
                        wsclient.stdin_channel.send(reply)
                    except Exception:
                        pass

                try:
                    url = f"{cstate.client.colab_domain}/tun/m/credentials-propagation/{sess.endpoint}"
                    params = {
                        "authuser": "0",
                        "authtype": "dfs_ephemeral",
                        "version": "2",
                        "dryrun": "true",
                        "propagate": "true",
                        "record": "false",
                    }
                    creds = get_credentials(cstate.client_oauth_config, provider=AuthProvider.OAUTH2)
                    resp = creds.request("GET", url, params=params)
                    sc = get_status_code(resp)
                    if sc != 200:
                        ev = classify_colab_error(f"HTTP {sc} {resp.text}", 1)
                        self._emit_alert(f"GDRIVE_PROPAGATE_GET_{ev.code}", "ERROR", f"Drive 挂载预检失败 ({sc}): {ev.summary_zh}")
                        _send_hook_reply(f"Propagation GET failed ({sc})")
                        return True
                    token = json.loads(resp.text.split("\n", 1)[-1]).get("token")
                    headers = {"x-goog-colab-token": token}
                    resp = creds.request("POST", url, params=params, headers=headers, files={"file_id": (None, "empty.ipynb")})
                    sc2 = get_status_code(resp)
                    if sc2 != 200:
                        ev = classify_colab_error(f"HTTP {sc2} {resp.text}", 1)
                        self._emit_alert(f"GDRIVE_PROPAGATE_DRYRUN_{ev.code}", "ERROR", f"Drive 授权检测失败 ({sc2}): {ev.summary_zh}")
                        _send_hook_reply(f"Propagation dryrun failed ({sc2})")
                        return True
                    data = json.loads(resp.text.split("\n", 1)[-1])
                    if not data.get("success"):
                        uri = str(data.get("unauthorized_redirect_uri", "") or "")
                        confirmed_inner = self._wait_bounded_gdrive_consent(uri, emit_alert=True)
                        if not confirmed_inner:
                            consent_aborted = True
                            _send_hook_reply("User consent deferred")
                            return True

                    params["dryrun"] = "false"
                    resp = creds.request("POST", url, params=params, headers=headers, files={"file_id": (None, "empty.ipynb")})
                    sc3 = get_status_code(resp)
                    if sc3 == 200:
                        _send_hook_reply(None)
                        self._emit_alert("GDRIVE_CREDS_PROPAGATED", "INFO", "Google Drive 凭证已下发至 Colab VM，等待挂载完成...")
                    else:
                        ev = classify_colab_error(f"HTTP {sc3} {resp.text}", 1)
                        self._emit_alert(f"GDRIVE_PROPAGATE_FAIL_{ev.code}", "ERROR", f"Google Drive 凭证下发失败 ({sc3}): {ev.summary_zh}")
                        _send_hook_reply(f"Propagation POST failed ({sc3})")
                    return True
                except Exception as hook_exc:
                    _send_hook_reply(f"Drive hook exception: {hook_exc}")
                    self._emit_alert("GDRIVE_HOOK_EXCEPTION", "ERROR", f"Drive 凭证回调异常: {hook_exc}")
                    return True

            runtime.colab_request_hook = nonblocking_drivefs_hook
            try:
                mount_code = (
                    f"from google.colab import drive\n"
                    f"import os\n"
                    f"drive.mount({self.mount_point!r}, force_remount=False)\n"
                    f"ws = {ws!r}\n"
                    f"os.makedirs(ws, exist_ok=True)\n"
                    f"if not os.path.isdir(ws):\n"
                    f"    raise RuntimeError('Workspace directory missing after makedirs: ' + ws)\n"
                    f"print('GDRIVE_MOUNTED_OK::' + ws)\n"
                )
                outputs = runtime.execute_code(mount_code, allow_stdin=True, timeout=120)
            finally:
                runtime.stop()

            if consent_aborted:
                self.state["state"] = "GPU_READY_GDRIVE_MOUNT_PENDING"
                self._flush_status()
                return False

            has_exec_error = any(
                isinstance(o, dict) and (o.get("output_type") == "error" or o.get("type") == "error" or "traceback" in o or "evalue" in o)
                for o in outputs
            )
            stdout_lines: List[str] = []
            for o in outputs:
                if isinstance(o, dict) and o.get("output_type") == "stream" and o.get("name") == "stdout":
                    stdout_lines.extend(ln.strip() for ln in str(o.get("text", "")).splitlines())
            joined = "\n".join(str(o.get("text", o)) for o in outputs)
            if (not has_exec_error) and any(ln == exact_marker for ln in stdout_lines):
                self.state["gdrive_mounted"] = True
                self.state["gdrive_workspace"] = ws
                self.state["gdrive_auth_url"] = None
                self._emit_alert("GDRIVE_MOUNTED", "INFO", f"Google Drive 成功挂载至 {self.mount_point}，持久化工作区: {ws}")
                return True
            ev = classify_colab_error(joined, 1)
            self._emit_alert(f"GDRIVE_MOUNT_FAILED_{ev.code}", "ERROR", f"Google Drive 挂载未确认成功: {ev.summary_zh} | {ev.raw_excerpt[:240]}")
            return False
        except Exception as exc:
            ev = classify_colab_error(str(exc), 1)
            self._emit_alert(f"GDRIVE_MOUNT_EXCEPTION_{ev.code}", "ERROR", f"Google Drive 挂载异常: {ev.summary_zh} | {exc}")
            return False

    def _is_tier_in_403_cooldown(self, key: str, now_wall: Optional[float] = None) -> bool:
        now = time.time() if now_wall is None else now_wall
        until = self.tier_403_cooldown_until.get(key.upper(), 0.0)
        return now < until

    def _mark_tier_403_cooldown(self, key: str, now_wall: Optional[float] = None) -> None:
        now = time.time() if now_wall is None else now_wall
        self.tier_403_cooldown_until[key.upper()] = now + self.tier_403_cooldown_s

    def _get_assign_variants(self, gpu_tier: str) -> List[Tuple[str, List[str], int]]:
        """Return (label, cli_args, timeout_s) assign attempts for a GPU tier.

        For A100: try plain `--gpu A100` FIRST (240s timeout), then fallback to
        `--gpu A100 --high-mem` (240s timeout).
        """
        if gpu_tier.upper() == "A100":
            return [
                (
                    "A100",
                    ["new", "-s", self.session_name, "--gpu", gpu_tier],
                    240,
                ),
                (
                    "A100_HIGH_MEM",
                    ["new", "-s", self.session_name, "--gpu", gpu_tier, "--high-mem"],
                    240,
                ),
            ]
        return [
            (
                gpu_tier,
                ["new", "-s", self.session_name, "--gpu", gpu_tier, "--high-mem"],
                120,
            )
        ]

    @staticmethod
    def _parse_colab_sessions_output(output: str) -> List[Dict[str, str]]:
        """Parse lines from `colab sessions` formatted as:
        `[name] endpoint | Hardware: X | Shape: Y | Variant: Z`.
        """
        pattern = re.compile(
            r"^\[(?P<name>[^\]]+)\]\s+(?P<endpoint>\S+)\s+\|\s+Hardware:\s*(?P<hardware>[^|]+?)"
            r"(?:\s*\|\s*Shape:\s*(?P<shape>[^|]+?))?"
            r"(?:\s*\|\s*Variant:\s*(?P<variant>[^|]+?))?\s*$"
        )
        parsed: List[Dict[str, str]] = []
        for raw_line in (output or "").splitlines():
            m = pattern.match(raw_line.strip())
            if m:
                parsed.append(
                    {
                        "name": m.group("name").strip(),
                        "endpoint": m.group("endpoint").strip(),
                        "hardware": m.group("hardware").strip(),
                        "shape": (m.group("shape") or "").strip(),
                        "variant": (m.group("variant") or "").strip(),
                    }
                )
        return parsed

    def _reconcile_sessions_and_orphans(self, context_label: str) -> Tuple[str, Optional[Dict[str, str]]]:
        """Inspect `colab sessions` and shared registry to reconcile ownership.

        Returns one of:
          ("OK_CLEAR", None)                  - No named session, no unresolved orphans; safe to allocate.
          ("RECOVERED_NAMED", named_entry)    - Named session exists on server & local config.
          ("PAUSED_ORPHAN", None)             - Unresolved `[?]` orphan exists; MUST pause new allocations.
          ("CHECK_FAILED", None)              - `colab sessions` failed; do NOT blindly allocate.
        """
        ok_list, sessions, raw_out = self._list_colab_sessions()
        if not ok_list:
            self._emit_alert(
                "SESSIONS_RECONCILE_FAILED",
                "WARN",
                f"[{context_label}] 无法执行 `colab sessions` 核对服务端会话，本轮暂停创建新会话: {raw_out[:240]}",
                {"context": context_label},
            )
            return "CHECK_FAILED", None

        reg = self._update_endpoint_registry()
        named = [s for s in sessions if s["name"] == self.session_name]
        all_orphans = [s for s in sessions if s["name"] == "?"]
        # Exclude `[?]` endpoints that are explicitly registered to a known sibling pool branch
        unresolved_orphans = [
            s
            for s in all_orphans
            if s["endpoint"] not in reg or reg[s["endpoint"]].get("session_name") == self.session_name
        ]

        self.state["orphan_sessions"] = all_orphans
        self.state["unresolved_orphan_sessions"] = unresolved_orphans
        self._flush_status()

        if named:
            return "RECOVERED_NAMED", named[0]

        if unresolved_orphans:
            self.state["state"] = "PAUSED_UNRESOLVED_ORPHAN"
            self._emit_alert(
                "PAUSED_UNRESOLVED_ORPHAN",
                "ACTION_REQUIRED",
                f"[{context_label}] 检测到 {len(unresolved_orphans)} 个未归属服务端孤儿会话 `[?]`，已暂停发起新的 `colab new` 以防泄漏/超额配额: {unresolved_orphans}",
                {"context": context_label, "unresolved_orphans": unresolved_orphans, "raw_sessions": raw_out[:400]},
            )
            return "PAUSED_ORPHAN", None

        return "OK_CLEAR", None

    def _try_adopt_or_clean_named_session(self, context_label: str, endpoint: Optional[str]) -> Tuple[bool, bool]:
        """Verify an existing named session.

        Returns (allocated_ready, safe_to_proceed_new).
        NEVER allows falling through to `new` if probe failed transiently or stop could not be confirmed!
        """
        ok, gname, vram, detail = self._verify_allocated_gpu()
        if ok and gname:
            ep = endpoint or self._get_local_session_endpoint()
            if ep:
                self._update_endpoint_registry(add_endpoint=ep)
            self.state["allocated_gpu"] = gname
            self.state["allocated_vram_mib"] = vram
            self.state["allocated_endpoint"] = ep
            self.state["state"] = "GPU_ALLOCATED"
            self._emit_alert(
                "GPU_ALLOCATED_VERIFIED",
                "INFO",
                f"[{context_label}] 复用/校验活跃高阶显卡成功！会话 `{self.session_name}` -> {gname} ({vram} MiB >= {self.min_vram_mib} MiB)。",
                {"context": context_label, "gpu_name": gname, "vram_mib": vram, "endpoint": ep},
            )
            return True, False

        if gname is not None:
            # Confirmed hardware downgrade (< A100 40GB) — must stop and confirm release before any retry
            self.error_counts["GPU_DOWNGRADE_REJECTED"] = self.error_counts.get("GPU_DOWNGRADE_REJECTED", 0) + 1
            self._emit_alert(
                "GPU_DOWNGRADE_REJECTED",
                "WARN",
                f"[{context_label}] 检测到显卡低于 >= A100 40GB 红线（实测: {gname} / {vram} MiB），正在停止并确认释放！",
                {"context": context_label, "gpu_name": gname, "vram_mib": vram, "endpoint": endpoint},
            )
            stopped = self._stop_session_and_confirm(reason=f"downgrade_{gname}", expected_endpoint=endpoint)
            if not stopped:
                return False, False
            # Re-verify post-stop server state (must be OK_CLEAR with zero unresolved orphans before new)
            post_state, _ = self._reconcile_sessions_and_orphans(f"POST_STOP_{context_label}")
            return False, (post_state == "OK_CLEAR")

        # Probe failed without identifying a GPU (transient network/timeout/kernel boot error):
        # Preserve existing session mapping; do NOT call `new -s` and overwrite endpoint!
        self._emit_alert(
            "SESSION_PROBE_FAILED_PRESERVED",
            "WARN",
            f"[{context_label}] 现有会话 `{self.session_name}` (endpoint={endpoint}) 探针失败，保留原会话映射并等待下轮重试（绝不覆写）: {detail[:220]}",
            {"context": context_label, "endpoint": endpoint},
        )
        return False, False

    def _provision_a100_or_stronger(self) -> bool:
        """Reconcile existing/orphan sessions, then request eligible GPU >= A100 40GB."""
        self.state["state"] = "PROVISIONING_GPU"
        self._flush_status()

        # Step 1: Reconcile server-side & local sessions before any allocation
        rec_state, named_entry = self._reconcile_sessions_and_orphans("PRE_PROVISION")
        if rec_state in ("PAUSED_ORPHAN", "CHECK_FAILED"):
            return False
        if rec_state == "RECOVERED_NAMED" and named_entry is not None:
            adopted, safe_new = self._try_adopt_or_clean_named_session("EXISTING_SESSION", named_entry["endpoint"])
            if adopted:
                return True
            if not safe_new:
                return False

        # Step 2: Iterate preferred GPU tiers respecting 30-min HTTP 403 cooldown
        for gpu_tier in self.preferred_gpus:
            if self._is_tier_in_403_cooldown(gpu_tier):
                continue

            for attempt_label, cli_args, assign_timeout_s in self._get_assign_variants(gpu_tier):
                if not self.running:
                    return False
                if self._is_tier_in_403_cooldown(attempt_label):
                    continue

                self.attempt_count += 1
                self.state["state"] = f"REQUESTING_{attempt_label}"
                self._flush_status()

                rc, out = self._run_colab_cmd(cli_args, timeout_s=assign_timeout_s)
                if rc != 0:
                    ev = classify_colab_error(out, rc)
                    self.error_counts[ev.code] = self.error_counts.get(ev.code, 0) + 1
                    self.last_error_code = ev.code
                    cooldown_note = ""
                    if ev.code == "HTTP_403_QUOTA_OR_TIER":
                        if attempt_label.upper() == gpu_tier.upper():
                            # Base tier (H100, G4, or plain A100) is entitlement-rejected -> cool down whole tier
                            self._mark_tier_403_cooldown(gpu_tier)
                            cooldown_note = f"（已对该档位 {gpu_tier} 冷却 {self.tier_403_cooldown_s}s / 30min 再探测）"
                        else:
                            # Variant-specific 403 (e.g. A100_HIGH_MEM) -> cool down that variant
                            self._mark_tier_403_cooldown(attempt_label)
                            cooldown_note = f"（已对变体 {attempt_label} 冷却 {self.tier_403_cooldown_s}s / 30min 再探测）"

                    self._emit_alert(
                        ev.code,
                        ev.severity,
                        f"[第 {self.attempt_count} 次 | 申请 {attempt_label} (timeout={assign_timeout_s}s)] {ev.summary_zh}{cooldown_note} | HTTP={ev.http_status} | 详情: {ev.raw_excerpt[:260]}",
                        {
                            "gpu_requested": gpu_tier,
                            "attempt_label": attempt_label,
                            "timeout_s": assign_timeout_s,
                            "http_status": ev.http_status,
                            "rc": rc,
                        },
                    )

                    if ev.code in ("HTTP_401_AUTH_EXPIRED", "OAUTH_LOGIN_REQUIRED"):
                        return False

                    # Always reconcile server assignments after ANY failed `new` before issuing
                    # another allocation (catches local disk-quota/write failures post-assignment too).
                    post_state, post_named = self._reconcile_sessions_and_orphans(f"POST_FAIL_{attempt_label}")
                    if post_state == "RECOVERED_NAMED" and post_named is not None:
                        adopted, safe_new = self._try_adopt_or_clean_named_session(
                            f"POST_FAIL_{attempt_label}", post_named["endpoint"]
                        )
                        if adopted:
                            return True
                        if not safe_new:
                            return False
                    elif post_state in ("PAUSED_ORPHAN", "CHECK_FAILED"):
                        return False

                    if ev.code == "HTTP_403_QUOTA_OR_TIER" and attempt_label.upper() == gpu_tier.upper():
                        break
                    continue

                # Allocation command succeeded -> register endpoint & strictly verify >= A100 40GB
                ep = self._get_local_session_endpoint()
                if ep:
                    self._update_endpoint_registry(add_endpoint=ep)
                adopted, safe_new = self._try_adopt_or_clean_named_session(attempt_label, ep)
                if adopted:
                    return True
                if not safe_new:
                    return False

        return False

    def run_forever(self) -> None:
        # Signal handler ONLY mutates in-memory flags (zero I/O inside signal handler)
        def _stop_handler(signum, _frame):
            self._stop_signal = signum
            self.running = False

        signal.signal(signal.SIGTERM, _stop_handler)
        signal.signal(signal.SIGINT, _stop_handler)

        try:
            self._emit_alert(
                "DAEMON_STARTED",
                "INFO",
                f"Colab >= A100 40GB 持久化申请守护进程已启动（PID={os.getpid()}，会话={self.session_name}，配置={self.colab_config_path}，优先队列={self.preferred_gpus}，显存红线>={self.min_vram_mib} MiB，403冷却={self.tier_403_cooldown_s}s）。",
            )

            backoff = self.base_interval_s
            while self.running:
                if not self._ensure_oauth_login():
                    break

                if self._provision_a100_or_stronger():
                    backoff = self.base_interval_s
                    require_gdrive = bool(self.cfg["gdrive"].get("attempt_mount_on_connect", True))
                    if require_gdrive:
                        mounted = self._attempt_gdrive_mount()
                        self.state["state"] = "ACTIVE_READY" if mounted else "GPU_READY_GDRIVE_MOUNT_PENDING"
                    else:
                        self.state["state"] = "ACTIVE_READY"
                    self._flush_status()

                    # Keepalive monitoring loop while GPU session is healthy (non-blocking Drive consent watch)
                    while self.running:
                        user_confirmed_drive = False
                        for _ in range(self.keepalive_interval_s):
                            if not self.running:
                                break
                            if require_gdrive and not self.state.get("gdrive_mounted", False) and self.gdrive_confirm_file.exists():
                                user_confirmed_drive = True
                                break
                            time.sleep(1.0)
                        if not self.running:
                            break
                        alive_rest, raw_rest = self._check_keepalive_rest()
                        if not alive_rest:
                            self.error_counts["SESSION_LOST_SERVER_UNASSIGNED"] = (
                                self.error_counts.get("SESSION_LOST_SERVER_UNASSIGNED", 0) + 1
                            )
                            self.state["allocated_gpu"] = None
                            self.state["allocated_vram_mib"] = None
                            self.state["allocated_endpoint"] = None
                            self.state["gdrive_mounted"] = False
                            self._emit_alert(
                                "SESSION_LOST_SERVER_UNASSIGNED",
                                "WARN",
                                f"REST 保活检查确认服务端已释放会话 `{self.session_name}`（{raw_rest[:200]}），转入会话核对与重新申请流程！",
                            )
                            break
                        if require_gdrive and not self.state.get("gdrive_mounted", False):
                            if self._attempt_gdrive_mount(silent_if_still_unconsented=not user_confirmed_drive):
                                self.state["state"] = "ACTIVE_READY"
                            else:
                                self.state["state"] = "GPU_READY_GDRIVE_MOUNT_PENDING"
                        self._flush_status()
                else:
                    sleep_s = min(self.max_backoff_s, backoff)
                    if self.state.get("state") != "PAUSED_UNRESOLVED_ORPHAN":
                        self.state["state"] = f"BACKOFF_RETRY_{sleep_s}s"
                    self._flush_status()
                    for _ in range(sleep_s):
                        if not self.running:
                            break
                        time.sleep(1.0)
                    backoff = min(self.max_backoff_s, int(backoff * 1.35))

            if self._stop_signal is not None:
                self.state["state"] = "STOPPED"
                self._emit_alert("DAEMON_STOPPING", "INFO", f"收到信号 {self._stop_signal}，守护进程正常退出。")
        finally:
            self.close()


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Persistent Colab >= A100 40GB GPU + Google Drive daemon.",
        allow_abbrev=False,
    )
    p.add_argument("--cfg", type=Path, default=DEFAULT_CONFIG_YAML, help="Path to colab_compute.yaml")
    p.add_argument("--session-name", type=str, default=None, help="Override session name (strict [A-Za-z0-9_-]{1,64})")
    p.add_argument("--colab-config", type=Path, default=None, help="Isolated colab-cli --config sessions.json path under scratch")
    p.add_argument(
        "--spawn-pool",
        nargs="*",
        metavar="SESSION",
        default=None,
        help="Safely launch/restart a parallel pool of isolated A100+ daemon sessions (defaults to session_names in yaml if omitted)",
    )
    p.add_argument(
        "--safe-restart",
        action="store_true",
        help="Verify syntax in-memory, verify exact daemon PID+starttime, stop matching daemon, and relaunch detached",
    )
    p.add_argument(
        "--allow-legacy-pid-without-meta",
        action="store_true",
        help="One-time migration flag allowing --safe-restart to stop a pre-hardening daemon lacking daemon.meta.json",
    )
    p.add_argument(
        "--submit-oauth-code",
        type=str,
        default=None,
        help="Atomically write a Google OAuth authorization code (mode 0600 + rename) into the scratch inbox",
    )
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    if args.submit_oauth_code is not None:
        cfg = yaml.safe_load(args.cfg.read_text(encoding="utf-8"))
        paths = resolve_session_paths(cfg, session_name=args.session_name, colab_config_path=args.colab_config)
        dst = submit_oauth_code_atomically(paths["oauth_inbox"], args.submit_oauth_code)
        print(f"[oauth] Atomically submitted OAuth code to {dst}")
        return 0
    if args.spawn_pool is not None:
        cfg = yaml.safe_load(args.cfg.read_text(encoding="utf-8"))
        pool_sessions = args.spawn_pool or list(cfg.get("session_names", []))
        if not pool_sessions:
            print("[spawn-pool] No session names provided via --spawn-pool or config session_names.", file=sys.stderr)
            return 1
        rc = 0
        for sname in pool_sessions:
            rc = max(rc, safe_restart_daemon(cfg_path=args.cfg, session_name=sname))
        return rc
    if args.safe_restart:
        return safe_restart_daemon(
            cfg_path=args.cfg,
            session_name=args.session_name,
            colab_config_path=args.colab_config,
            allow_legacy_without_meta=args.allow_legacy_pid_without_meta,
        )
    daemon = ColabA100Daemon(
        cfg_path=args.cfg,
        session_name=args.session_name,
        colab_config_path=args.colab_config,
    )
    daemon.run_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
