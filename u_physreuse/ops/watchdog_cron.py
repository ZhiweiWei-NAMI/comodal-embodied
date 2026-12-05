#!/usr/bin/env python3
"""bld resource safety & Colab A100 daemon watchdog (cron-friendly).

Monitors all mandatory local bld safety guardrails and remote Colab daemon health:
  1. Root filesystem (`/`) free space >= 25.0 GB (hard floor, cannot be weakened by config).
  2. Omniverse / Isaac hot cache (`/tmp/zhiweiw_ov_cache`) size <= 8.0 GB (hard ceiling;
     unreadable subtrees are flagged, never silently counted as 0 B).
  3. Host RAM availability and utilization (warn < 24 GB free or >= 90% used;
     critical < 12 GB free or >= 95% used).
  4. NVIDIA GPU free VRAM >= 4.0 GB (4096 MiB hard floor): checks every GPU, verifies at
     least one eligible GPU meets >= 4096 MiB free, and recommends only an eligible GPU.
  5. Colab A100 daemon health (`/mnt/nas/zhiweiw/scratch/logs/colab_daemon/status.json`):
     strict JSON schema validation, PID liveness, heartbeat staleness, GPU allocation /
     GDrive mount, unresolved orphans, and ACTION_REQUIRED alerts.
  6. NAS storage (`/mnt/nas/zhiweiw`) free space advisory check.

All outputs, status snapshots, and alert logs MUST reside strictly under
`/mnt/nas/zhiweiw/scratch` (NEVER writes to `/`).

Exit codes (in one-shot mode):
  0 = OK
  1 = WARN
  2 = CRITICAL
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path("/mnt/nas/zhiweiw/projects/embodied_sim")
SCRATCH_ROOT = Path("/mnt/nas/zhiweiw/scratch").resolve()
DEFAULT_BUDGETS_YAML = PROJECT_ROOT / "configs" / "budgets.yaml"
DEFAULT_COLAB_STATUS = Path("/mnt/nas/zhiweiw/scratch/logs/colab_daemon/status.json")
DEFAULT_WATCHDOG_DIR = Path("/mnt/nas/zhiweiw/scratch/logs/watchdog")
DEFAULT_HOT_CACHE = Path("/tmp/zhiweiw_ov_cache")
DEFAULT_NAS_ROOT = Path("/mnt/nas/zhiweiw")

# Hard safety floors/ceilings that configuration overrides are forbidden from weakening
HARD_MIN_ROOT_FREE_GB = 25.0
HARD_MAX_HOT_CACHE_GB = 8.0
HARD_MIN_FREE_VRAM_MIB = 4096

SEVERITY_ORDER = {"OK": 0, "WARN": 1, "CRITICAL": 2}


def utc_now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def utc_now_iso() -> str:
    return utc_now().strftime("%Y-%m-%dT%H:%M:%SZ")


def local_now_str() -> str:
    return dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def require_under_scratch(path: Path, label: str = "path") -> Path:
    """Resolve path and strictly require it to be inside /mnt/nas/zhiweiw/scratch."""
    resolved = path.expanduser().resolve(strict=False)
    if resolved != SCRATCH_ROOT and SCRATCH_ROOT not in resolved.parents:
        raise ValueError(
            f"Refusing to write {label} outside scratch root {SCRATCH_ROOT}: {resolved}"
        )
    return resolved


def load_budgets(budgets_path: Path) -> Dict[str, Any]:
    """Load guardrail thresholds from budgets.yaml and enforce hard safety bounds."""
    defaults: Dict[str, Any] = {
        "min_root_free_gb": HARD_MIN_ROOT_FREE_GB,
        "max_hot_cache_gb": HARD_MAX_HOT_CACHE_GB,
        "hot_cache_base": str(DEFAULT_HOT_CACHE),
        "nas_root": str(DEFAULT_NAS_ROOT),
        "min_free_vram_mib": HARD_MIN_FREE_VRAM_MIB,
        "min_ram_warn_gb": 24.0,
        "min_ram_crit_gb": 12.0,
        "max_ram_warn_pct": 90.0,
        "max_ram_crit_pct": 95.0,
        "min_nas_warn_gb": 100.0,
        "min_nas_crit_gb": 30.0,
        "colab_stale_warn_s": 600,
        "colab_stale_crit_s": 1200,
    }
    if budgets_path.exists():
        try:
            import yaml  # type: ignore

            raw = yaml.safe_load(budgets_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                storage = raw.get("storage") if isinstance(raw.get("storage"), dict) else {}
                gpu = raw.get("gpu") if isinstance(raw.get("gpu"), dict) else {}
                if "min_root_free_gb" in storage:
                    val = float(storage["min_root_free_gb"])
                    if math.isfinite(val):
                        defaults["min_root_free_gb"] = val
                if "max_hot_cache_gb" in storage:
                    val = float(storage["max_hot_cache_gb"])
                    if math.isfinite(val) and val > 0.0:
                        defaults["max_hot_cache_gb"] = val
                if "hot_cache_base" in storage and isinstance(storage["hot_cache_base"], str):
                    defaults["hot_cache_base"] = storage["hot_cache_base"]
                if "nas_root" in storage and isinstance(storage["nas_root"], str):
                    defaults["nas_root"] = storage["nas_root"]
                if "min_prelaunch_free_vram_mib" in gpu:
                    defaults["min_free_vram_mib"] = int(gpu["min_prelaunch_free_vram_mib"])
                elif "min_free_vram_gb" in gpu:
                    val = float(gpu["min_free_vram_gb"])
                    if math.isfinite(val):
                        defaults["min_free_vram_mib"] = int(val * 1024)
        except Exception:
            # Keep safe defaults if PyYAML is unavailable or file is malformed
            pass

    # Strictly clamp overrides so budgets.yaml can never weaken bld hard guardrails
    defaults["min_root_free_gb"] = max(HARD_MIN_ROOT_FREE_GB, float(defaults["min_root_free_gb"]))
    defaults["max_hot_cache_gb"] = min(HARD_MAX_HOT_CACHE_GB, max(0.1, float(defaults["max_hot_cache_gb"])))
    defaults["min_free_vram_mib"] = max(HARD_MIN_FREE_VRAM_MIB, int(defaults["min_free_vram_mib"]))
    return defaults


def _elevate(current: str, candidate: str) -> str:
    return candidate if SEVERITY_ORDER[candidate] > SEVERITY_ORDER[current] else current


def check_root_disk(min_root_free_gb: float = HARD_MIN_ROOT_FREE_GB) -> Dict[str, Any]:
    effective_min = max(HARD_MIN_ROOT_FREE_GB, float(min_root_free_gb))
    usage = shutil.disk_usage("/")
    free_gb = usage.free / (1024 ** 3)
    total_gb = usage.total / (1024 ** 3)
    used_pct = (usage.used / usage.total * 100.0) if usage.total > 0 else 100.0

    status = "OK"
    reasons: List[str] = []
    if free_gb < effective_min:
        status = "CRITICAL"
        reasons.append(
            f"Root '/' free space {free_gb:.2f} GB < hard guardrail {effective_min:.1f} GB"
        )
    elif free_gb < effective_min + 10.0:
        status = "WARN"
        reasons.append(
            f"Root '/' free space {free_gb:.2f} GB is approaching guardrail {effective_min:.1f} GB"
        )

    return {
        "check": "root_disk",
        "status": status,
        "path": "/",
        "free_gb": round(free_gb, 2),
        "total_gb": round(total_gb, 2),
        "used_pct": round(used_pct, 2),
        "threshold_min_free_gb": effective_min,
        "reasons": reasons,
    }


def _dir_size_bytes(path: Path) -> Tuple[int, int, List[str], bool, bool]:
    """Compute directory size in bytes.

    Resolves a symlinked root target (so symlinked hot-cache roots cannot bypass
    the 8 GB cap), while still skipping nested symlinks inside the tree.
    Returns (total_bytes, file_count, scan_errors, root_unreadable, exists).
    """
    try:
        root_lstat = path.lstat()
    except FileNotFoundError:
        return 0, 0, [], False, False
    except OSError as exc:
        return 0, 0, [f"{path}: {exc}"], True, True

    # If the configured root itself is a symlink, resolve and measure its real target
    target = path
    if os.path.islink(path):
        try:
            target = path.resolve(strict=True)
            target_stat = target.stat()
        except OSError as exc:
            return 0, 0, [f"Symlinked root {path} could not be resolved: {exc}"], True, True
    else:
        target_stat = root_lstat

    import stat as stat_mod

    if stat_mod.S_ISREG(target_stat.st_mode):
        return target_stat.st_size, 1, [], False, True
    if not stat_mod.S_ISDIR(target_stat.st_mode):
        return target_stat.st_size, 1, [], False, True

    total_bytes = 0
    file_count = 0
    errors: List[str] = []
    root_unreadable = False
    stack = [target]
    while stack:
        cur = stack.pop()
        try:
            with os.scandir(cur) as it:
                for entry in it:
                    try:
                        if entry.is_symlink():
                            total_bytes += entry.stat(follow_symlinks=False).st_size
                            file_count += 1
                        elif entry.is_dir(follow_symlinks=False):
                            stack.append(Path(entry.path))
                        else:
                            total_bytes += entry.stat(follow_symlinks=False).st_size
                            file_count += 1
                    except OSError as exc:
                        errors.append(f"{entry.path}: {exc}")
        except OSError as exc:
            if cur == target:
                root_unreadable = True
            errors.append(f"{cur}: {exc}")
    return total_bytes, file_count, errors, root_unreadable, True


def check_hot_cache(hot_cache_path: Path, max_hot_cache_gb: float = HARD_MAX_HOT_CACHE_GB) -> Dict[str, Any]:
    effective_max = min(HARD_MAX_HOT_CACHE_GB, max(0.1, float(max_hot_cache_gb)))
    size_bytes, file_count, scan_errors, root_unreadable, exists = _dir_size_bytes(hot_cache_path)
    size_gb = size_bytes / (1024 ** 3)

    status = "OK"
    reasons: List[str] = []
    if size_gb > effective_max:
        status = _elevate(status, "CRITICAL")
        reasons.append(
            f"Hot cache {hot_cache_path} size {size_gb:.2f} GB > guardrail {effective_max:.1f} GB"
        )
    elif size_gb > effective_max * 0.85:
        status = _elevate(status, "WARN")
        reasons.append(
            f"Hot cache {hot_cache_path} size {size_gb:.2f} GB > 85% of {effective_max:.1f} GB guardrail"
        )

    if root_unreadable:
        status = _elevate(status, "CRITICAL")
        reasons.append(
            f"Hot cache root {hot_cache_path} is unreadable (cannot verify <= {effective_max:.1f} GB): {scan_errors[0]}"
        )
    elif scan_errors:
        status = _elevate(status, "WARN")
        reasons.append(
            f"Hot cache {hot_cache_path} had {len(scan_errors)} unreadable entry/entries (size is a lower bound): {scan_errors[0]}"
        )

    return {
        "check": "hot_cache",
        "status": status,
        "path": str(hot_cache_path),
        "exists": exists,
        "size_gb": round(size_gb, 3),
        "file_count": file_count,
        "scan_error_count": len(scan_errors),
        "scan_errors": scan_errors[:10],
        "threshold_max_gb": effective_max,
        "reasons": reasons,
    }


def check_nas_disk(
    nas_root: Path,
    min_nas_warn_gb: float = 100.0,
    min_nas_crit_gb: float = 30.0,
) -> Dict[str, Any]:
    target = nas_root if nas_root.exists() else Path("/mnt/nas")
    if not target.exists():
        return {
            "check": "nas_disk",
            "status": "CRITICAL",
            "path": str(target),
            "reasons": [f"NAS path {target} is not mounted or inaccessible"],
        }
    usage = shutil.disk_usage(target)
    free_gb = usage.free / (1024 ** 3)
    total_gb = usage.total / (1024 ** 3)
    used_pct = (usage.used / usage.total * 100.0) if usage.total > 0 else 100.0

    status = "OK"
    reasons: List[str] = []
    if free_gb < min_nas_crit_gb:
        status = "CRITICAL"
        reasons.append(f"NAS {target} free space {free_gb:.2f} GB < {min_nas_crit_gb:.1f} GB")
    elif free_gb < min_nas_warn_gb:
        status = "WARN"
        reasons.append(f"NAS {target} free space {free_gb:.2f} GB < {min_nas_warn_gb:.1f} GB")

    return {
        "check": "nas_disk",
        "status": status,
        "path": str(target),
        "free_gb": round(free_gb, 2),
        "total_gb": round(total_gb, 2),
        "used_pct": round(used_pct, 2),
        "reasons": reasons,
    }


def check_ram(
    min_ram_warn_gb: float = 24.0,
    min_ram_crit_gb: float = 12.0,
    max_ram_warn_pct: float = 90.0,
    max_ram_crit_pct: float = 95.0,
) -> Dict[str, Any]:
    meminfo: Dict[str, int] = {}
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if ":" not in line:
                    continue
                k, v = line.split(":", 1)
                parts = v.strip().split()
                if parts and parts[0].isdigit():
                    meminfo[k.strip()] = int(parts[0])  # KiB
    except OSError as exc:
        return {
            "check": "host_ram",
            "status": "CRITICAL",
            "reasons": [f"Failed to read /proc/meminfo: {exc}"],
        }

    total_kib = meminfo.get("MemTotal", 0)
    avail_kib = meminfo.get("MemAvailable", meminfo.get("MemFree", 0))
    used_kib = max(0, total_kib - avail_kib)
    total_gb = total_kib / (1024 ** 2)
    avail_gb = avail_kib / (1024 ** 2)
    used_pct = (used_kib / total_kib * 100.0) if total_kib > 0 else 100.0

    status = "OK"
    reasons: List[str] = []
    if avail_gb < min_ram_crit_gb or used_pct >= max_ram_crit_pct:
        status = "CRITICAL"
        reasons.append(
            f"Host RAM critically low: available={avail_gb:.2f} GB ({used_pct:.1f}% used)"
        )
    elif avail_gb < min_ram_warn_gb or used_pct >= max_ram_warn_pct:
        status = "WARN"
        reasons.append(
            f"Host RAM pressure: available={avail_gb:.2f} GB ({used_pct:.1f}% used)"
        )

    return {
        "check": "host_ram",
        "status": status,
        "total_gb": round(total_gb, 2),
        "available_gb": round(avail_gb, 2),
        "used_pct": round(used_pct, 2),
        "thresholds": {
            "min_ram_warn_gb": min_ram_warn_gb,
            "min_ram_crit_gb": min_ram_crit_gb,
            "max_ram_warn_pct": max_ram_warn_pct,
            "max_ram_crit_pct": max_ram_crit_pct,
        },
        "reasons": reasons,
    }


def check_gpus(min_free_vram_mib: int = HARD_MIN_FREE_VRAM_MIB) -> Dict[str, Any]:
    effective_min_mib = max(HARD_MIN_FREE_VRAM_MIB, int(min_free_vram_mib))
    cmd = [
        "nvidia-smi",
        "--query-gpu=index,name,memory.total,memory.used,memory.free,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
    except FileNotFoundError:
        return {
            "check": "gpu_vram",
            "status": "CRITICAL",
            "gpus": [],
            "eligible_gpu_indices": [],
            "recommended_cuda_visible_device": None,
            "reasons": ["nvidia-smi not found in PATH"],
        }
    except subprocess.TimeoutExpired:
        return {
            "check": "gpu_vram",
            "status": "CRITICAL",
            "gpus": [],
            "eligible_gpu_indices": [],
            "recommended_cuda_visible_device": None,
            "reasons": ["nvidia-smi timed out after 15s (possible GPU driver hang)"],
        }
    except Exception as exc:
        return {
            "check": "gpu_vram",
            "status": "CRITICAL",
            "gpus": [],
            "eligible_gpu_indices": [],
            "recommended_cuda_visible_device": None,
            "reasons": [f"nvidia-smi error: {exc}"],
        }

    if proc.returncode != 0:
        return {
            "check": "gpu_vram",
            "status": "CRITICAL",
            "gpus": [],
            "eligible_gpu_indices": [],
            "recommended_cuda_visible_device": None,
            "reasons": [
                f"nvidia-smi exited rc={proc.returncode}: {(proc.stderr or proc.stdout).strip()[:200]}"
            ],
        }

    gpus: List[Dict[str, Any]] = []
    eligible_gpus: List[Dict[str, Any]] = []
    low_vram: List[int] = []
    for line in (proc.stdout or "").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue
        try:
            idx = int(parts[0])
            name = parts[1]
            total_mib = int(float(parts[2]))
            used_mib = int(float(parts[3]))
            free_mib = int(float(parts[4]))
            util_pct = int(float(parts[5])) if len(parts) > 5 and parts[5].isdigit() else None
        except ValueError:
            continue
        meets = free_mib >= effective_min_mib
        entry = {
            "index": idx,
            "name": name,
            "total_mib": total_mib,
            "used_mib": used_mib,
            "free_mib": free_mib,
            "utilization_pct": util_pct,
            "meets_min_free_vram": meets,
        }
        gpus.append(entry)
        if meets:
            eligible_gpus.append(entry)
        else:
            low_vram.append(idx)

    eligible_indices = [g["index"] for g in eligible_gpus]
    status = "OK"
    reasons: List[str] = []
    if not gpus:
        status = "CRITICAL"
        reasons.append("No NVIDIA GPUs detected by nvidia-smi")
    elif not eligible_gpus:
        status = "CRITICAL"
        reasons.append(
            f"NO GPU has >= {effective_min_mib} MiB free VRAM (all {len(gpus)} GPUs below guardrail)"
        )
    elif low_vram:
        status = "WARN"
        reasons.append(
            f"GPU(s) {low_vram} have < {effective_min_mib} MiB free VRAM; eligible GPUs for single-GPU launch: {eligible_indices}"
        )

    # Recommend ONLY from eligible GPUs; return None when no GPU meets the >=4096 MiB guardrail
    best_gpu = max(eligible_gpus, key=lambda g: g["free_mib"])["index"] if eligible_gpus else None
    return {
        "check": "gpu_vram",
        "status": status,
        "min_free_vram_mib": effective_min_mib,
        "gpu_count": len(gpus),
        "eligible_gpu_indices": eligible_indices,
        "recommended_cuda_visible_device": best_gpu,
        "gpus": gpus,
        "reasons": reasons,
    }


MAX_LINUX_PID = 4194304  # Linux PID_MAX_LIMIT (and strictly within signed 32-bit int)


def _pid_is_alive(pid: Optional[int]) -> bool:
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0 or pid > MAX_LINUX_PID:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except (OSError, OverflowError):
        return False


def _parse_utc_iso(ts_str: Any) -> Optional[dt.datetime]:
    if not ts_str or not isinstance(ts_str, str):
        return None
    try:
        if ts_str.endswith("Z"):
            return dt.datetime.strptime(ts_str, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)
        parsed = dt.datetime.fromisoformat(ts_str)
        if parsed.tzinfo is None:
            return parsed.replace(tzinfo=dt.timezone.utc)
        return parsed.astimezone(dt.timezone.utc)
    except ValueError:
        return None


def check_colab_daemon(
    status_file: Path,
    stale_warn_s: int = 600,
    stale_crit_s: int = 1200,
) -> Dict[str, Any]:
    if not status_file.exists():
        return {
            "check": "colab_daemon",
            "status": "WARN",
            "status_file": str(status_file),
            "exists": False,
            "reasons": [f"Colab daemon status file not found: {status_file}"],
        }

    try:
        data = json.loads(status_file.read_text(encoding="utf-8"))
    except Exception as exc:
        return {
            "check": "colab_daemon",
            "status": "CRITICAL",
            "status_file": str(status_file),
            "exists": True,
            "reasons": [f"Failed to parse Colab daemon status.json: {exc}"],
        }

    # Strict schema validation so malformed JSON structures never crash watchdog
    schema_errors: List[str] = []
    if not isinstance(data, dict):
        return {
            "check": "colab_daemon",
            "status": "CRITICAL",
            "status_file": str(status_file),
            "exists": True,
            "reasons": [
                f"Invalid Colab status.json schema: root must be JSON object, got {type(data).__name__}"
            ],
        }

    pid = data.get("pid")
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0 or pid > MAX_LINUX_PID:
        schema_errors.append(f"field 'pid' must be int in [1, {MAX_LINUX_PID}], got {pid!r}")
        pid = None

    raw_state = data.get("state")
    if not isinstance(raw_state, str) or not raw_state.strip():
        schema_errors.append(f"field 'state' must be non-empty str, got {raw_state!r}")
        raw_state = None

    updated_utc = _parse_utc_iso(data.get("updated_at_utc"))
    if updated_utc is None:
        schema_errors.append(
            f"field 'updated_at_utc' must be valid ISO-8601 UTC string, got {data.get('updated_at_utc')!r}"
        )

    raw_gdrive_mounted = data.get("gdrive_mounted")
    if not isinstance(raw_gdrive_mounted, bool):
        schema_errors.append(
            f"field 'gdrive_mounted' must be bool, got {type(raw_gdrive_mounted).__name__}"
        )

    raw_allocated_gpu = data.get("allocated_gpu")
    if raw_allocated_gpu is not None and not isinstance(raw_allocated_gpu, str):
        schema_errors.append(
            f"field 'allocated_gpu' must be str or null, got {type(raw_allocated_gpu).__name__}"
        )

    raw_allocated_vram = data.get("allocated_vram_mib")
    if raw_allocated_vram is not None and (isinstance(raw_allocated_vram, bool) or not isinstance(raw_allocated_vram, int)):
        schema_errors.append(
            f"field 'allocated_vram_mib' must be int or null, got {type(raw_allocated_vram).__name__}"
        )

    raw_attempt_count = data.get("attempt_count")
    if raw_attempt_count is not None and (isinstance(raw_attempt_count, bool) or not isinstance(raw_attempt_count, int)):
        schema_errors.append(
            f"field 'attempt_count' must be int or null, got {type(raw_attempt_count).__name__}"
        )

    raw_last_event = data.get("last_event")
    if raw_last_event is not None:
        if not isinstance(raw_last_event, dict):
            schema_errors.append(
                f"field 'last_event' must be object or null, got {type(raw_last_event).__name__}"
            )
            raw_last_event = None
        else:
            if raw_last_event.get("code") is not None and not isinstance(raw_last_event.get("code"), str):
                schema_errors.append("field 'last_event.code' must be str or null")
            if raw_last_event.get("severity") is not None and not isinstance(raw_last_event.get("severity"), str):
                schema_errors.append("field 'last_event.severity' must be str or null")

    raw_orphans = data.get("orphan_sessions")
    if raw_orphans is not None and not isinstance(raw_orphans, list):
        schema_errors.append(
            f"field 'orphan_sessions' must be list or null, got {type(raw_orphans).__name__}"
        )
        raw_orphans = None

    raw_unresolved = data.get("unresolved_orphan_sessions")
    if raw_unresolved is not None and not isinstance(raw_unresolved, list):
        schema_errors.append(
            f"field 'unresolved_orphan_sessions' must be list or null, got {type(raw_unresolved).__name__}"
        )
        raw_unresolved = None

    if schema_errors:
        return {
            "check": "colab_daemon",
            "status": "CRITICAL",
            "status_file": str(status_file),
            "exists": True,
            "reasons": [f"Invalid Colab status.json schema: {'; '.join(schema_errors)}"],
        }

    pid_alive = _pid_is_alive(pid)
    daemon_state = raw_state.strip()
    age_s = max(0.0, (utc_now() - updated_utc).total_seconds())

    last_event = raw_last_event or {}
    last_code = last_event.get("code")
    last_sev = last_event.get("severity")
    orphans = raw_orphans or []
    unresolved_orphans = raw_unresolved or []

    status = "OK"
    reasons: List[str] = []

    if not pid_alive:
        status = _elevate(status, "CRITICAL")
        reasons.append(f"Colab daemon PID {pid} is NOT running (last state={daemon_state})")

    if age_s is None:
        status = _elevate(status, "WARN")
        reasons.append("Colab daemon status.json missing valid updated_at_utc timestamp")
    elif age_s > stale_crit_s:
        status = _elevate(status, "CRITICAL")
        reasons.append(f"Colab daemon heartbeat stale for {int(age_s)}s (> {stale_crit_s}s)")
    elif age_s > stale_warn_s:
        status = _elevate(status, "WARN")
        reasons.append(f"Colab daemon heartbeat stale for {int(age_s)}s (> {stale_warn_s}s)")

    if daemon_state in ("AWAITING_OAUTH_LOGIN", "AWAITING_GDRIVE_CONSENT", "PAUSED_UNRESOLVED_ORPHAN", "GPU_READY_GDRIVE_MOUNT_PENDING") or last_sev == "ACTION_REQUIRED":
        status = _elevate(status, "WARN")
        reasons.append(
            f"Colab daemon requires attention: state={daemon_state}, last_code={last_code}"
        )

    if unresolved_orphans:
        status = _elevate(status, "WARN")
        reasons.append(f"Colab daemon paused on {len(unresolved_orphans)} unresolved orphan session(s)")
    elif orphans:
        status = _elevate(status, "WARN")
        reasons.append(f"Colab daemon detected {len(orphans)} orphan server-side session(s)")

    return {
        "check": "colab_daemon",
        "status": status,
        "status_file": str(status_file),
        "exists": True,
        "pid": pid,
        "pid_alive": pid_alive,
        "daemon_state": daemon_state,
        "allocated_gpu": raw_allocated_gpu,
        "allocated_vram_mib": raw_allocated_vram,
        "gdrive_mounted": raw_gdrive_mounted,
        "attempt_count": raw_attempt_count,
        "heartbeat_age_s": round(age_s, 1),
        "last_event_code": last_code,
        "last_event_severity": last_sev,
        "orphan_session_count": len(orphans),
        "unresolved_orphan_count": len(unresolved_orphans),
        "reasons": reasons,
    }


def run_all_checks(
    budgets_path: Path = DEFAULT_BUDGETS_YAML,
    colab_status_path: Path = DEFAULT_COLAB_STATUS,
) -> Dict[str, Any]:
    cfg = load_budgets(budgets_path)
    checks = [
        check_root_disk(min_root_free_gb=float(cfg["min_root_free_gb"])),
        check_hot_cache(
            hot_cache_path=Path(cfg["hot_cache_base"]),
            max_hot_cache_gb=float(cfg["max_hot_cache_gb"]),
        ),
        check_ram(
            min_ram_warn_gb=float(cfg["min_ram_warn_gb"]),
            min_ram_crit_gb=float(cfg["min_ram_crit_gb"]),
            max_ram_warn_pct=float(cfg["max_ram_warn_pct"]),
            max_ram_crit_pct=float(cfg["max_ram_crit_pct"]),
        ),
        check_gpus(min_free_vram_mib=int(cfg["min_free_vram_mib"])),
        check_colab_daemon(
            status_file=colab_status_path,
            stale_warn_s=int(cfg["colab_stale_warn_s"]),
            stale_crit_s=int(cfg["colab_stale_crit_s"]),
        ),
        check_nas_disk(
            nas_root=Path(cfg["nas_root"]),
            min_nas_warn_gb=float(cfg["min_nas_warn_gb"]),
            min_nas_crit_gb=float(cfg["min_nas_crit_gb"]),
        ),
    ]

    overall = "OK"
    alerts: List[Dict[str, str]] = []
    for c in checks:
        c_status = c.get("status", "OK")
        overall = _elevate(overall, c_status)
        for reason in c.get("reasons", []):
            alerts.append({"check": c["check"], "severity": c_status, "message": reason})

    return {
        "host": os.uname().nodename,
        "timestamp_utc": utc_now_iso(),
        "timestamp_local": local_now_str(),
        "overall_status": overall,
        "alerts": alerts,
        "checks": {c["check"]: c for c in checks},
    }


def persist_report(report: Dict[str, Any], out_dir: Path) -> None:
    """Persist latest watchdog snapshot and alert stream strictly inside scratch."""
    safe_dir = require_under_scratch(out_dir, label="out_dir")
    safe_dir.mkdir(parents=True, exist_ok=True)
    status_path = safe_dir / "watchdog_status.json"

    payload = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(safe_dir),
            prefix=".watchdog_status_",
            suffix=".tmp",
            delete=False,
        ) as tf:
            tmp_path = Path(tf.name)
            tf.write(payload)
            tf.flush()
            os.fsync(tf.fileno())
        os.replace(tmp_path, status_path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink()
            except OSError:
                pass

    if report.get("alerts"):
        alerts_jsonl = safe_dir / "watchdog_alerts.jsonl"
        if alerts_jsonl.is_symlink():
            raise ValueError(f"Refusing to append alerts to symlink: {alerts_jsonl}")
        require_under_scratch(alerts_jsonl, label="watchdog_alerts.jsonl")
        rec = {
            "timestamp_utc": report["timestamp_utc"],
            "timestamp_local": report["timestamp_local"],
            "overall_status": report["overall_status"],
            "alerts": report["alerts"],
        }
        line_bytes = (json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8")
        flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(str(alerts_jsonl), flags, 0o644)
        try:
            os.write(fd, line_bytes)
        finally:
            os.close(fd)


def format_human_summary(report: Dict[str, Any]) -> str:
    c = report["checks"]
    root = c["root_disk"]
    cache = c["hot_cache"]
    ram = c["host_ram"]
    gpu = c["gpu_vram"]
    colab = c["colab_daemon"]
    nas = c["nas_disk"]

    lines = [
        f"[{report['timestamp_local']}] U-PhysReuse bld Watchdog | OVERALL={report['overall_status']}",
        f"  - Root '/':         {root['status']} | free={root.get('free_gb')} GB (min >= {root.get('threshold_min_free_gb')} GB)",
        f"  - Hot cache:        {cache['status']} | {cache.get('path')} = {cache.get('size_gb')} GB (max <= {cache.get('threshold_max_gb')} GB, errors={cache.get('scan_error_count')})",
        f"  - Host RAM:         {ram['status']} | avail={ram.get('available_gb')} / {ram.get('total_gb')} GB ({ram.get('used_pct')}% used)",
        f"  - GPU VRAM (>=4GB): {gpu['status']} | eligible={gpu.get('eligible_gpu_indices')} | best_gpu={gpu.get('recommended_cuda_visible_device')}",
        f"  - Colab daemon:     {colab['status']} | pid={colab.get('pid')} (alive={colab.get('pid_alive')}) | state={colab.get('daemon_state')} | gpu={colab.get('allocated_gpu')} | gdrive={colab.get('gdrive_mounted')} | age={colab.get('heartbeat_age_s')}s",
        f"  - NAS storage:      {nas['status']} | {nas.get('path')} free={nas.get('free_gb')} GB ({nas.get('used_pct')}% used)",
    ]
    if report["alerts"]:
        lines.append("  Alerts:")
        for a in report["alerts"]:
            lines.append(f"    * [{a['severity']}] ({a['check']}) {a['message']}")
    return "\n".join(lines)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="U-PhysReuse bld resource & Colab daemon watchdog.")
    p.add_argument("--budgets-yaml", type=Path, default=DEFAULT_BUDGETS_YAML, help="Path to configs/budgets.yaml")
    p.add_argument("--colab-status", type=Path, default=DEFAULT_COLAB_STATUS, help="Path to Colab daemon status.json")
    p.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_WATCHDOG_DIR,
        help="Scratch directory under /mnt/nas/zhiweiw/scratch for watchdog logs/status",
    )
    p.add_argument("--no-write", action="store_true", help="Do not persist status/alert files")
    p.add_argument("--json", action="store_true", help="Print full JSON report to stdout")
    p.add_argument("--loop", action="store_true", help="Run continuously instead of one-shot cron check")
    p.add_argument("--interval", type=int, default=300, help="Seconds between checks in --loop mode")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    if not args.no_write:
        try:
            args.out_dir = require_under_scratch(args.out_dir, label="--out-dir")
        except ValueError as exc:
            print(f"[watchdog] ERROR: {exc}", file=sys.stderr)
            return 2

    while True:
        report = run_all_checks(
            budgets_path=args.budgets_yaml,
            colab_status_path=args.colab_status,
        )
        if not args.no_write:
            persist_report(report, args.out_dir)

        if args.json:
            print(json.dumps(report, indent=2, ensure_ascii=False))
        else:
            print(format_human_summary(report), flush=True)

        if not args.loop:
            return SEVERITY_ORDER.get(report["overall_status"], 2)
        time.sleep(max(5, args.interval))


if __name__ == "__main__":
    sys.exit(main())
