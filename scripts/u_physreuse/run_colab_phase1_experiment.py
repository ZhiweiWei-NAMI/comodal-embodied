#!/usr/bin/env python3
"""Remote Colab A100-80GB / Hybrid Local Phase 1 Multi-Backbone Experiment Orchestrator.

Orchestrates REAL (non-synthetic) Phase 1 Go/No-Go Gates 1-3 evaluation across multiple
frozen pretrained backbones (`dinov2_b14`, `dinov2_l14`, `clip_vit_b32`, `convnext_s_lwir`)
x 3 depths (`shallow` 0-25%, `mid` 55-75%, `final` 100%) x identical-topology `untrained_random`
controls x >=3 distinct seeds, plus LFM, Self-Stitch, 10 KB / 7 KB fused JPEG, and 5-Arm Causal Audit.

Key capabilities:
  1. Reads `/mnt/nas/zhiweiw/scratch/logs/colab_daemon/status.json` (and optional multi-session
     pool status files via `--sessions s1,s2`) to discover live Colab >= A100 40GB/80GB sessions.
  2. Packages a compact tarball (`u_physreuse/`, `configs/u_physreuse/`, `run_phase1_gates.py`,
     real independent-sensor cache `.npz` + multi-view frames) strictly inside NAS scratch and
     uploads directly to `/content/u_physreuse` on Colab (zero Google Drive required).
  3. Runs parallel multi-backbone extraction & Gates 1-3 evaluation across one or more Colab
     sessions (`ThreadPoolExecutor`), downloading structured JSON + CSV + comparison PNG back
     to `/mnt/nas/zhiweiw/projects/embodied_sim/assets/u_physreuse/reports/`.
  4. Supports `--local-fallback` obeying strict `bld` guardrails (single GPU <=12 GB VRAM cap
     with >=4 GB free reserve, or CPU with `os.nice >= 10`, zero writes outside `/mnt/nas/zhiweiw`).
  5. Supports `--dry-run` and `--probe-only` for non-destructive validation & live GPU probing.
"""

from __future__ import annotations

import os

# Capture real home before any scratch HOME redirection (for ~/.config/proxy/env.sh)
REAL_HOME = os.path.realpath(os.environ.get("U_PHYSREUSE_REAL_HOME") or os.path.expanduser("~"))

# Guardrail: prevent any writes to root partition / (including /tmp & TorchInductor caches)
os.environ["HF_HOME"] = "/mnt/nas/zhiweiw/scratch/hf_cache"
os.environ["HF_HUB_CACHE"] = "/mnt/nas/zhiweiw/scratch/hf_cache/hub"
os.environ["HUGGINGFACE_HUB_CACHE"] = "/mnt/nas/zhiweiw/scratch/hf_cache/hub"
os.environ["TORCH_HOME"] = "/mnt/nas/zhiweiw/scratch/torch_cache"
os.environ["TIMM_CACHE_DIR"] = "/mnt/nas/zhiweiw/scratch/timm_cache"
os.environ["OPENCLIP_CACHE_DIR"] = "/mnt/nas/zhiweiw/scratch/openclip_cache"
os.environ["TMPDIR"] = "/mnt/nas/zhiweiw/scratch/tmp"
os.environ["TEMP"] = "/mnt/nas/zhiweiw/scratch/tmp"
os.environ["TMP"] = "/mnt/nas/zhiweiw/scratch/tmp"
os.environ["TORCHINDUCTOR_CACHE_DIR"] = "/mnt/nas/zhiweiw/scratch/torchinductor_cache"
for _nas_tmp_d in ("/mnt/nas/zhiweiw/scratch/tmp", "/mnt/nas/zhiweiw/scratch/torchinductor_cache"):
    try:
        os.makedirs(_nas_tmp_d, exist_ok=True)
    except OSError:
        pass
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import argparse
import concurrent.futures
import csv
import datetime as dt
import hashlib
import json
import math
import re
import shlex
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

PROJECT_ROOT = Path("/home/zhiweiw/nas/projects/embodied_sim").resolve()
NAS_ROOT = Path("/mnt/nas/zhiweiw").resolve()
SCRATCH_ROOT = Path("/mnt/nas/zhiweiw/scratch").resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "scripts" / "u_physreuse") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "u_physreuse"))

DEFAULT_COLAB_BIN = Path("/mnt/nas/zhiweiw/envs/conda/colab_py312/bin/colab")
DEFAULT_DAEMON_DIR = SCRATCH_ROOT / "logs" / "colab_daemon"
DEFAULT_STATUS_JSON = DEFAULT_DAEMON_DIR / "status.json"
DEFAULT_COLAB_CONFIG = DEFAULT_DAEMON_DIR / "colab_sessions.json"
DEFAULT_COLAB_HOME = DEFAULT_DAEMON_DIR / "colab_home"
DEFAULT_PROXY_SCRIPT = Path(REAL_HOME) / ".config" / "proxy" / "env.sh"

DEFAULT_CACHE_PATH = NAS_ROOT / "data" / "u_physreuse_caches" / "phase1_clip_lwir_cache.npz"
DEFAULT_FRAMES_DIR = NAS_ROOT / "data" / "u_physreuse_caches" / "phase1_multiview_frames"
DEFAULT_STAGING_DIR = SCRATCH_ROOT / "colab_staging"
DEFAULT_REPORT_DIR = PROJECT_ROOT / "assets" / "u_physreuse" / "reports"
DEFAULT_REPORT_JSON = DEFAULT_REPORT_DIR / "phase1_real_a100_report.json"

HARD_MIN_COLAB_VRAM_MIB = 38000
SESSION_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
SUPPORTED_BACKBONES: Tuple[str, ...] = (
    "dinov2_b14",
    "dinov2_l14",
    "clip_vit_b32",
    "convnext_s_lwir",
    "cached_clip_lwir",
)
LIVE_SESSION_STATES = frozenset({"ACTIVE_READY", "GPU_READY_GDRIVE_MOUNT_PENDING"})


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def require_under_allowed_root(path: Path, allowed_root: Path, label: str) -> Path:
    """Resolve path and enforce it lies strictly inside `allowed_root` (zero writes to `/`)."""
    resolved = path.expanduser().resolve(strict=False)
    root_res = allowed_root.expanduser().resolve(strict=False)
    try:
        if os.path.commonpath([str(resolved), str(root_res)]) != str(root_res):
            raise ValueError(f"Refusing {label} path outside {root_res}: {resolved}")
    except ValueError as exc:
        raise ValueError(f"Refusing {label} path outside {root_res}: {resolved}") from exc
    return resolved


def validate_session_name(name: str) -> str:
    if not isinstance(name, str) or not SESSION_NAME_RE.fullmatch(name):
        raise ValueError(f"Invalid Colab session name {name!r}: must match ^[A-Za-z0-9_-]{{1,64}}$")
    return name


def validate_distinct_seeds(seeds: Sequence[int]) -> List[int]:
    seed_list = [int(s) for s in seeds]
    if len(set(seed_list)) != len(seed_list):
        raise ValueError(f"Seeds must be distinct (got duplicates: {seed_list})")
    if len(seed_list) < 3:
        raise ValueError(f"Phase 1 Go/No-Go Gates require >= 3 distinct seeds, got {len(seed_list)}")
    return seed_list


def atomic_write_text(target: Path, text: str, allowed_root: Path = NAS_ROOT) -> Path:
    safe_target = require_under_allowed_root(target, allowed_root, label=target.name)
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
            tf.write(text)
            tf.flush()
            os.fsync(tf.fileno())
        os.replace(tmp_path, safe_target)
        tmp_path = None
        return safe_target
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink()
            except OSError:
                pass


@dataclass
class ColabSessionTarget:
    session_name: str
    colab_config_path: Path
    status_json_path: Path
    state: str
    allocated_gpu: Optional[str]
    allocated_vram_mib: int
    allocated_endpoint: Optional[str]

    @property
    def is_live_a100_or_stronger(self) -> bool:
        return (
            self.state in LIVE_SESSION_STATES
            and self.allocated_vram_mib >= HARD_MIN_COLAB_VRAM_MIB
        )


def load_session_target(
    status_json_path: Path,
    override_session_name: Optional[str] = None,
    override_colab_config: Optional[Path] = None,
) -> ColabSessionTarget:
    """Parse a colab_a100_daemon status.json into a validated ColabSessionTarget."""
    if not status_json_path.is_file():
        raise FileNotFoundError(f"Colab daemon status.json not found: {status_json_path}")
    data = json.loads(status_json_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {status_json_path}, got {type(data).__name__}")

    sess_name = validate_session_name(
        override_session_name if override_session_name is not None else str(data.get("session_name", ""))
    )
    cfg_raw = override_colab_config or Path(str(data.get("colab_config_path") or DEFAULT_COLAB_CONFIG))
    cfg_path = require_under_allowed_root(Path(cfg_raw), SCRATCH_ROOT, label="colab_config_path")
    state = str(data.get("state", "UNKNOWN"))
    gpu = data.get("allocated_gpu")
    vram_raw = data.get("allocated_vram_mib")
    vram_mib = int(vram_raw) if isinstance(vram_raw, (int, float)) and not isinstance(vram_raw, bool) else 0
    endpoint = data.get("allocated_endpoint")
    return ColabSessionTarget(
        session_name=sess_name,
        colab_config_path=cfg_path,
        status_json_path=status_json_path,
        state=state,
        allocated_gpu=str(gpu) if gpu is not None else None,
        allocated_vram_mib=vram_mib,
        allocated_endpoint=str(endpoint) if endpoint is not None else None,
    )


def discover_colab_sessions(
    status_json: Path = DEFAULT_STATUS_JSON,
    sessions_arg: Optional[str] = None,
    colab_config_override: Optional[Path] = None,
) -> List[ColabSessionTarget]:
    """Discover default or multi-session parallel pool Colab targets from daemon status files."""
    daemon_dir = status_json.parent
    if not sessions_arg:
        return [
            load_session_target(
                status_json,
                override_colab_config=colab_config_override,
            )
        ]

    requested = [validate_session_name(tok.strip()) for tok in sessions_arg.split(",") if tok.strip()]
    if not requested:
        raise ValueError("--sessions produced an empty session list")

    targets: List[ColabSessionTarget] = []
    default_target: Optional[ColabSessionTarget] = None
    if status_json.is_file():
        try:
            default_target = load_session_target(status_json, override_colab_config=colab_config_override)
        except Exception:
            default_target = None

    for sess_name in requested:
        pool_status = daemon_dir / "pool" / sess_name / "status.json"
        legacy_pool_status = daemon_dir / "sessions" / sess_name / "status.json"
        chosen_status = pool_status if pool_status.is_file() else legacy_pool_status
        if chosen_status.is_file():
            targets.append(
                load_session_target(
                    chosen_status,
                    override_session_name=sess_name,
                    override_colab_config=colab_config_override,
                )
            )
        elif default_target is not None and default_target.session_name == sess_name:
            targets.append(default_target)
        else:
            # Explicit pool session fallback using isolated scratch config if present
            pool_cfg = colab_config_override or (daemon_dir / "pool" / sess_name / "colab_sessions.json")
            if not pool_cfg.is_file():
                alt_cfg = daemon_dir / "sessions" / sess_name / "colab_sessions.json"
                pool_cfg = alt_cfg if alt_cfg.is_file() else DEFAULT_COLAB_CONFIG
            targets.append(
                ColabSessionTarget(
                    session_name=sess_name,
                    colab_config_path=require_under_allowed_root(pool_cfg, SCRATCH_ROOT, label="colab_config_path"),
                    status_json_path=chosen_status,
                    state="UNKNOWN",
                    allocated_gpu=None,
                    allocated_vram_mib=0,
                    allocated_endpoint=None,
                )
            )
    return targets


def build_colab_subprocess_env(colab_home: Path = DEFAULT_COLAB_HOME) -> Dict[str, str]:
    """Construct scratch-isolated env for `colab` CLI calls (zero writes to `/` or real `$HOME`)."""
    safe_home = require_under_allowed_root(colab_home, SCRATCH_ROOT, label="colab_home")
    xdg_cfg = safe_home / ".config"
    xdg_data = safe_home / ".local" / "share"
    for d in (safe_home, xdg_cfg, xdg_data):
        d.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["U_PHYSREUSE_REAL_HOME"] = REAL_HOME
    env["HOME"] = str(safe_home)
    env["XDG_CONFIG_HOME"] = str(xdg_cfg)
    env["XDG_DATA_HOME"] = str(xdg_data)
    env["PYTHON_KEYRING_BACKEND"] = "keyrings.alt.file.PlaintextKeyring"
    env["PYTHONUNBUFFERED"] = "1"
    return env


def run_colab_cli(
    target: ColabSessionTarget,
    subcommand_args: Sequence[str],
    colab_bin: Path = DEFAULT_COLAB_BIN,
    proxy_script: Path = DEFAULT_PROXY_SCRIPT,
    input_text: Optional[str] = None,
    timeout_s: float = 300.0,
) -> subprocess.CompletedProcess:
    """Execute a `colab` CLI command through the configured proxy and scratch keyring env."""
    if not colab_bin.is_file():
        raise FileNotFoundError(f"Colab CLI binary not found: {colab_bin}")
    cmd = [
        str(colab_bin),
        "--config",
        str(target.colab_config_path),
        "--auth=oauth2",
        *subcommand_args,
    ]
    env = build_colab_subprocess_env()
    hard_timeout = max(15, int(math.ceil(timeout_s)))
    timeout_prefix = ["timeout", "-k", "10", str(hard_timeout)]
    has_proxy = bool(env.get("https_proxy") or env.get("HTTPS_PROXY"))
    if (not has_proxy) and proxy_script.is_file():
        quoted = " ".join(shlex.quote(c) for c in cmd)
        full_cmd = [
            *timeout_prefix,
            "bash",
            "-lc",
            f"source {shlex.quote(str(proxy_script))} && proxy_on && exec {quoted}",
        ]
    else:
        full_cmd = [*timeout_prefix, *cmd]
    proc = subprocess.Popen(
        full_cmd,
        stdin=subprocess.PIPE if input_text is not None else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(input=input_text, timeout=hard_timeout + 15.0)
        rc = proc.returncode
        if rc == 124:
            raise subprocess.TimeoutExpired(full_cmd, hard_timeout, output=stdout, stderr=stderr)
        return subprocess.CompletedProcess(full_cmd, rc, stdout, stderr)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            proc.kill()
        try:
            proc.wait(timeout=5.0)
        except Exception:
            pass
        raise


def probe_colab_session(
    target: ColabSessionTarget,
    colab_bin: Path = DEFAULT_COLAB_BIN,
    proxy_script: Path = DEFAULT_PROXY_SCRIPT,
    timeout_s: float = 45.0,
) -> Dict[str, Any]:
    """Run live nvidia-smi + PyTorch/timm/transformers probe on a Colab session."""
    probe_code = """
import json, subprocess, torch
out = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"],
    text=True,
).strip().splitlines()[0]
parts = [p.strip() for p in out.split(",")]
pkgs = {}
for mod in ("torch", "timm", "transformers", "scipy", "PIL", "matplotlib"):
    try:
        m = __import__(mod)
        pkgs[mod] = getattr(m, "__version__", "installed")
    except Exception:
        pkgs[mod] = None
print("COLAB_PROBE_JSON::" + json.dumps({
    "gpu_name": parts[0],
    "memory_total_mib": int(parts[1]),
    "memory_free_mib": int(parts[2]),
    "torch_cuda_available": bool(torch.cuda.is_available()),
    "packages": pkgs,
}))
"""
    try:
        res = run_colab_cli(
            target,
            ["exec", "-s", target.session_name, "--timeout", str(int(timeout_s))],
            colab_bin=colab_bin,
            proxy_script=proxy_script,
            input_text=probe_code,
            timeout_s=timeout_s + 20.0,
        )
    except subprocess.TimeoutExpired:
        return {
            "session_name": target.session_name,
            "status_json_state": target.state,
            "probe_ok": False,
            "returncode": -1,
            "probe": None,
            "stderr_tail": f"probe timed out after {timeout_s + 20.0:.0f}s",
        }
    marker = "COLAB_PROBE_JSON::"
    parsed: Optional[Dict[str, Any]] = None
    for line in (res.stdout or "").splitlines():
        if marker in line:
            parsed = json.loads(line.split(marker, 1)[1].strip())
            break
    ok = (
        res.returncode == 0
        and parsed is not None
        and parsed.get("torch_cuda_available") is True
        and int(parsed.get("memory_total_mib", 0)) >= HARD_MIN_COLAB_VRAM_MIB
    )
    return {
        "session_name": target.session_name,
        "status_json_state": target.state,
        "probe_ok": ok,
        "returncode": res.returncode,
        "probe": parsed,
        "stderr_tail": (res.stderr or "")[-400:],
    }


# ---------------------------------------------------------------------------
# Self-contained remote/local multi-backbone Phase 1 worker script
# ---------------------------------------------------------------------------

REMOTE_WORKER_SCRIPT = r'''#!/usr/bin/env python3
"""Remote Colab A100 / Local Fallback Phase 1 Multi-Backbone Evaluation Worker.

Executes REAL (non-synthetic) Phase 1 Go/No-Go Gates 1-3 across:
  - Backbones: dinov2_b14, dinov2_l14, clip_vit_b32, convnext_s_lwir (+ optional cached_clip_lwir)
  - Depths: shallow (0-25%), mid (55-75%), final (100%)
  - Identical-topology untrained_random control (anti-RandViT shallow linear illusion)
  - >= 3 distinct seeds, LFM, Self-Stitch, 10 KB / 7 KB fused JPEG, and 5-Arm Causal Audit.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Guardrail: route temp & TorchInductor caches off `/` BEFORE importing torch on local host runs
if "--colab-mode" not in sys.argv:
    for _env_k, _env_p in (
        ("TMPDIR", "/mnt/nas/zhiweiw/scratch/tmp"),
        ("TEMP", "/mnt/nas/zhiweiw/scratch/tmp"),
        ("TMP", "/mnt/nas/zhiweiw/scratch/tmp"),
        ("TORCHINDUCTOR_CACHE_DIR", "/mnt/nas/zhiweiw/scratch/torchinductor_cache"),
    ):
        os.environ[_env_k] = _env_p
        try:
            os.makedirs(_env_p, exist_ok=True)
        except OSError:
            pass

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter


def _enforce_cpu_niceness(min_nice: int = 10) -> int:
    """Fail-closed CPU niceness guardrail: ensure `os.nice(0) >= min_nice` before local CPU work."""
    try:
        cur = int(os.nice(0))
        if cur < min_nice:
            cur = int(os.nice(min_nice - cur))
    except OSError as exc:
        raise RuntimeError(
            f"Fail-closed CPU niceness guardrail: unable to raise process niceness to >= {min_nice}: {exc}"
        ) from exc
    final_nice = int(os.nice(0))
    if final_nice < min_nice:
        raise RuntimeError(
            f"Fail-closed CPU niceness guardrail: process niceness {final_nice} < required {min_nice}"
        )
    return final_nice


def _configure_runtime_env(is_colab: bool, work_root: Path) -> None:
    if is_colab:
        scratch = work_root / "scratch"
        for sub in ("hf_cache", "hf_cache/hub", "torch_cache", "timm_cache", "openclip_cache", "xdg_cache", "tmp", "torchinductor_cache"):
            (scratch / sub).mkdir(parents=True, exist_ok=True)
        os.environ["HF_HOME"] = str(scratch / "hf_cache")
        os.environ["HF_HUB_CACHE"] = str(scratch / "hf_cache" / "hub")
        os.environ["HUGGINGFACE_HUB_CACHE"] = str(scratch / "hf_cache" / "hub")
        os.environ["TORCH_HOME"] = str(scratch / "torch_cache")
        os.environ["TIMM_CACHE_DIR"] = str(scratch / "timm_cache")
        os.environ["OPENCLIP_CACHE_DIR"] = str(scratch / "openclip_cache")
        os.environ["XDG_CACHE_HOME"] = str(scratch / "xdg_cache")
        os.environ["TMPDIR"] = str(scratch / "tmp")
        os.environ["TEMP"] = str(scratch / "tmp")
        os.environ["TMP"] = str(scratch / "tmp")
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(scratch / "torchinductor_cache")
    else:
        for _d in (
            "/mnt/nas/zhiweiw/scratch/hf_cache/hub",
            "/mnt/nas/zhiweiw/scratch/torch_cache",
            "/mnt/nas/zhiweiw/scratch/timm_cache",
            "/mnt/nas/zhiweiw/scratch/openclip_cache",
            "/mnt/nas/zhiweiw/scratch/tmp",
            "/mnt/nas/zhiweiw/scratch/torchinductor_cache",
        ):
            Path(_d).mkdir(parents=True, exist_ok=True)
        os.environ["HF_HOME"] = "/mnt/nas/zhiweiw/scratch/hf_cache"
        os.environ["HF_HUB_CACHE"] = "/mnt/nas/zhiweiw/scratch/hf_cache/hub"
        os.environ["HUGGINGFACE_HUB_CACHE"] = "/mnt/nas/zhiweiw/scratch/hf_cache/hub"
        os.environ["TORCH_HOME"] = "/mnt/nas/zhiweiw/scratch/torch_cache"
        os.environ["TIMM_CACHE_DIR"] = "/mnt/nas/zhiweiw/scratch/timm_cache"
        os.environ["OPENCLIP_CACHE_DIR"] = "/mnt/nas/zhiweiw/scratch/openclip_cache"
        os.environ["TMPDIR"] = "/mnt/nas/zhiweiw/scratch/tmp"
        os.environ["TEMP"] = "/mnt/nas/zhiweiw/scratch/tmp"
        os.environ["TMP"] = "/mnt/nas/zhiweiw/scratch/tmp"
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = "/mnt/nas/zhiweiw/scratch/torchinductor_cache"
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")


def _compute_erank(feats: np.ndarray) -> float:
    x = np.asarray(feats, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 2:
        return 0.0
    xc = x - np.mean(x, axis=0, keepdims=True)
    try:
        s = np.linalg.svd(xc, compute_uv=False)
    except np.linalg.LinAlgError:
        return 0.0
    p = s ** 2
    tot = float(np.sum(p))
    if tot <= 1e-18:
        return 0.0
    p = p / tot
    p = p[p > 1e-18]
    return float(math.exp(-float(np.sum(p * np.log(p)))))


def _crop_centered(img: np.ndarray, uv: Tuple[float, float], size_hw: Tuple[int, int]) -> np.ndarray:
    h_img, w_img = img.shape[0], img.shape[1]
    ch, cw = int(size_hw[0]), int(size_hw[1])
    cu, cv = int(round(float(uv[0]))), int(round(float(uv[1])))
    x0 = cu - cw // 2
    y0 = cv - ch // 2
    x1 = x0 + cw
    y1 = y0 + ch
    out_shape = (ch, cw) + img.shape[2:]
    out = np.zeros(out_shape, dtype=img.dtype)
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(w_img, x1), min(h_img, y1)
    if sx1 > sx0 and sy1 > sy0:
        dx0, dy0 = sx0 - x0, sy0 - y0
        out[dy0 : dy0 + (sy1 - sy0), dx0 : dx0 + (sx1 - sx0)] = img[sy0:sy1, sx0:sx1]
    return out


def _locate_crop_center_in_frame(full_rgb: np.ndarray, crop_rgb: np.ndarray) -> Tuple[float, float]:
    """Locate exact (u, v) center of a lossless aerial roi_crop inside its source RGB frame."""
    h_f, w_f = full_rgb.shape[:2]
    h_c, w_c = crop_rgb.shape[:2]
    # Fast coarse-to-fine SAD search using interior non-border subpatch (handles edge-padded crops)
    pad = min(8, h_c // 4, w_c // 4)
    tpl = crop_rgb[pad : h_c - pad, pad : w_c - pad].astype(np.int32)
    th, tw = tpl.shape[:2]
    best_err = 10**18
    best_yx = (h_f // 2, w_f // 2)
    full_i = full_rgb.astype(np.int32)
    step = 4
    for y in range(0, max(1, h_f - th + 1), step):
        for x in range(0, max(1, w_f - tw + 1), step):
            err = int(np.abs(full_i[y : y + th, x : x + tw] - tpl).sum())
            if err < best_err:
                best_err = err
                best_yx = (y, x)
                if err == 0:
                    break
        if best_err == 0:
            break
    by, bx = best_yx
    for y in range(max(0, by - step), min(h_f - th + 1, by + step + 1)):
        for x in range(max(0, bx - step), min(w_f - tw + 1, bx + step + 1)):
            err = int(np.abs(full_i[y : y + th, x : x + tw] - tpl).sum())
            if err < best_err:
                best_err = err
                best_yx = (y, x)
    top_y = best_yx[0] - pad
    left_x = best_yx[1] - pad
    return float(left_x + w_c / 2.0), float(top_y + h_c / 2.0)


def _lwir_u16_to_3ch_fixed_ref(patch_u16: np.ndarray, ref_temp_c: float = 22.0) -> np.ndarray:
    """Sensor-only 16-bit centi-Kelvin LWIR -> 3ch radiometric uint8 using fixed calibration ref (no frame-median coupling)."""
    temp_c = patch_u16.astype(np.float32) / 100.0 - 273.15
    ch0 = np.clip((temp_c - 10.0) / 25.0, 0.0, 1.0)
    local_base = gaussian_filter(temp_c, sigma=5.0)
    ch1 = np.clip((temp_c - ref_temp_c + 6.0) / 12.0, 0.0, 1.0)
    anom = temp_c - local_base
    gy, gx = np.gradient(temp_c)
    grad = np.hypot(gx, gy)
    ch2 = np.clip(0.5 * np.clip(grad / 1.5, 0.0, 1.0) + 0.5 * np.clip((anom + 2.0) / 4.0, 0.0, 1.0), 0.0, 1.0)
    return np.clip(np.stack([ch0, ch1, ch2], axis=-1) * 255.0, 0.0, 255.0).astype(np.uint8)


def _resolve_frame_path(raw_path: str, frames_root: Path) -> Path:
    p = Path(raw_path)
    if p.is_file():
        return p
    # Rebase NAS path like .../phase1_multiview_frames/<site>/<run>/<file> onto local/remote frames_root
    parts = p.parts
    if "phase1_multiview_frames" in parts:
        idx = parts.index("phase1_multiview_frames")
        cand = frames_root.joinpath(*parts[idx + 1 :])
        if cand.is_file():
            return cand
    if len(parts) >= 3:
        cand = frames_root.joinpath(*parts[-3:])
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"Could not locate sensor frame {raw_path!r} under {frames_root}")


def _materialize_sensor_patches(
    batch_dict: Dict[str, Any],
    frames_root: Path,
    crop_hw: Tuple[int, int] = (96, 96),
) -> Tuple[List[np.ndarray], List[np.ndarray], np.ndarray, np.ndarray]:
    """Reconstruct exact per-row sensor patches (UAV LWIR u16 & UGV RGB u8) from real multi-view frames."""
    from u_physreuse.data.dataset_loader import project_world_point_to_image
    from u_physreuse.perception.midlayer_extractor import CameraExtrinsicsIntrinsics

    n = int(batch_dict["region_feat"].shape[0])
    mods = np.asarray(batch_dict["modality"]).astype(str)
    anchors = np.asarray(batch_dict["anchor_xyz"], dtype=np.float32)
    roi_crops = np.asarray(batch_dict["roi_crop"], dtype=np.uint8)
    uav_rgb_paths = np.asarray(batch_dict.get("uav_rgb_path", [""] * n), dtype=object)
    uav_lwir_paths = np.asarray(batch_dict.get("uav_lwir_path", [""] * n), dtype=object)
    ugv_paths = np.asarray(batch_dict.get("ugv_fpv_rgb_path", [""] * n), dtype=object)
    uav_uvs = batch_dict.get("uav_lwir_uv", batch_dict.get("uav_rgb_uv", None))
    ugv_uvs = batch_dict.get("ugv_fpv_uv", None)

    img_cache: Dict[str, np.ndarray] = {}

    def _load(p_str: str) -> np.ndarray:
        if p_str not in img_cache:
            rp = _resolve_frame_path(p_str, frames_root)
            with Image.open(rp) as im:
                img_cache[p_str] = np.asarray(im)
        return img_cache[p_str]

    uav_idx = np.where(mods == "uav_lwir")[0]
    ugv_idx = np.where(mods == "ugv_rgb")[0]

    uav_lwir_patches: List[np.ndarray] = []
    for i in uav_idx.tolist():
        lwir_full = _load(str(uav_lwir_paths[i]))
        if uav_uvs is not None:
            uv = (float(uav_uvs[i][0]), float(uav_uvs[i][1]))
        else:
            rgb_full = _load(str(uav_rgb_paths[i]))
            uv = _locate_crop_center_in_frame(rgb_full, roi_crops[i])
        uav_lwir_patches.append(_crop_centered(lwir_full, uv, crop_hw))

    ugv_rgb_patches: List[np.ndarray] = []
    trap_centers_x = (12.0, 28.0, 46.0)
    for i in ugv_idx.tolist():
        ugv_full = _load(str(ugv_paths[i]))
        h_f, w_f = ugv_full.shape[:2]
        if ugv_uvs is not None:
            uv = (float(ugv_uvs[i][0]), float(ugv_uvs[i][1]))
        else:
            # Geometric projection from measured 3D anchor_xyz onto approaching UGV FPV camera
            ax, ay, az = float(anchors[i, 0]), float(anchors[i, 1]), float(anchors[i, 2])
            tx = min(trap_centers_x, key=lambda cx: abs(ax - cx))
            ugv_cam = CameraExtrinsicsIntrinsics(
                pos_xyz=(tx - 6.5, 0.0, 1.35),
                lookat_xyz=(tx, 0.0, 0.15),
                up_xyz=(0.0, 0.0, 1.0),
                width=w_f,
                height=h_f,
                hfov_deg=86.0,
            )
            u, v, _d, _vis = project_world_point_to_image((ax, ay, az), ugv_cam)
            uv = (float(np.clip(u, 0.0, w_f - 1.0)), float(np.clip(v, 0.0, h_f - 1.0)))
        ugv_rgb_patches.append(_crop_centered(ugv_full, uv, crop_hw))

    return uav_lwir_patches, ugv_rgb_patches, uav_idx, ugv_idx


def _extract_backbone_multidepth_features(
    backbone_name: str,
    uav_lwir_u16: Sequence[np.ndarray],
    ugv_rgb_u8: Sequence[np.ndarray],
    is_colab: bool,
    device_str: str,
    untrained_random: bool = False,
    random_seed: int = 819,
) -> Tuple[Dict[str, Tuple[np.ndarray, np.ndarray]], Dict[str, Any]]:
    """Extract shallow (0-25%), mid (55-75%), and final (100%) frozen features for one backbone."""
    from u_physreuse.perception.midlayer_extractor import FrozenMidLayerExtractor

    is_lwir_only_arch = backbone_name in ("convnext_s_lwir", "vit_lwir")
    rgb_backbone = "convnext_small" if is_lwir_only_arch else backbone_name
    lwir_backbone = backbone_name

    # Local read-only CLIP path on bld; on Colab allow HuggingFace/timm download into /content/u_physreuse/scratch
    allow_dl = bool(is_colab) and (not untrained_random)
    max_vram = 70.0 if is_colab else 12.0

    # On Colab A100, clip_vit_b32 has no /mnt/nas local dir -> snapshot openai/clip-vit-base-patch32 into scratch once
    colab_clip_dir: Optional[Path] = None
    if is_colab and (lwir_backbone == "clip_vit_b32" or rgb_backbone == "clip_vit_b32"):
        colab_clip_dir = Path(os.environ["HF_HOME"]) / "local_openai_clip_vit_b32"
        pt_bin = colab_clip_dir / "pytorch_model.bin"
        need_save = not ((colab_clip_dir / "config.json").is_file() and pt_bin.is_file())
        if not need_save:
            try:
                _chk = torch.load(str(pt_bin), map_location="cpu", weights_only=True)
                if not ("vision_model.embeddings.position_ids" in _chk or "embeddings.position_ids" in _chk):
                    need_save = True
            except Exception:
                need_save = True
        if need_save:
            from transformers import CLIPVisionModel
            colab_clip_dir.mkdir(parents=True, exist_ok=True)
            _m = CLIPVisionModel.from_pretrained("openai/clip-vit-base-patch32", cache_dir=os.environ["HF_HOME"])
            _m.save_pretrained(str(colab_clip_dir))
            # Materialize pytorch_model.bin directly (transformers 5.x defaults to safetensors-only
            # and omits non-persistent position_ids) so both transformers_local and PureCLIPVisionModel load cleanly.
            _sd = {k: v.detach().cpu() for k, v in _m.state_dict().items()}
            for _pref in ("vision_model.", ""):
                _pe_k = f"{_pref}embeddings.position_embedding.weight"
                _pid_k = f"{_pref}embeddings.position_ids"
                if _pe_k in _sd and _pid_k not in _sd:
                    _n_pos = int(_sd[_pe_k].shape[0])
                    _sd[_pid_k] = torch.arange(_n_pos, dtype=torch.long).unsqueeze(0)
            torch.save(_sd, str(pt_bin))
            del _sd, _m

    def _make_extractor(bname: str) -> FrozenMidLayerExtractor:
        return FrozenMidLayerExtractor(
            backbone_name=bname,
            depth_band="mid",
            untrained_random=untrained_random,
            random_seed=random_seed,
            device=device_str,
            local_clip_dir=colab_clip_dir if (colab_clip_dir is not None and bname == "clip_vit_b32") else None,
            allow_remote_download=allow_dl,
            max_vram_gb=max_vram,
        )

    ext_lwir = _make_extractor(lwir_backbone)
    ext_rgb = ext_lwir if rgb_backbone == lwir_backbone else _make_extractor(rgb_backbone)

    def _pool_map(fmap: torch.Tensor) -> np.ndarray:
        # fmap: (1, C, H, W) -> concat(mean, std) = 2C
        flat = fmap.squeeze(0).reshape(fmap.shape[1], -1)
        mu = flat.mean(dim=-1)
        sd = flat.std(dim=-1, unbiased=False)
        return torch.cat([mu, sd], dim=0).detach().cpu().numpy().astype(np.float32)

    depths = ("shallow", "mid", "final")
    uav_by_depth: Dict[str, List[np.ndarray]] = {d: [] for d in depths}
    ugv_by_depth: Dict[str, List[np.ndarray]] = {d: [] for d in depths}

    try:
        for patch_u16 in uav_lwir_u16:
            if ext_lwir.spec.modality == "lwir":
                inp = patch_u16
                lwir_enc = "centikelvin_uint16"
            else:
                inp = _lwir_u16_to_3ch_fixed_ref(patch_u16)
                lwir_enc = "auto"
            maps = ext_lwir.extract_multidepth(inp, lwir_encoding=lwir_enc)
            for d in depths:
                uav_by_depth[d].append(_pool_map(maps[d]))

        for patch_rgb in ugv_rgb_u8:
            maps = ext_rgb.extract_multidepth(patch_rgb)
            for d in depths:
                ugv_by_depth[d].append(_pool_map(maps[d]))

        meta = {
            "lwir_backbone": lwir_backbone,
            "rgb_backbone": rgb_backbone,
            "lwir_source": ext_lwir.backend_source,
            "rgb_source": ext_rgb.backend_source,
            "lwir_depth_fractions": dict(ext_lwir.depth_fractions_actual),
            "rgb_depth_fractions": dict(ext_rgb.depth_fractions_actual),
            "device": str(ext_lwir.compute_device),
        }
    finally:
        ext_lwir.close()
        if ext_rgb is not ext_lwir:
            ext_rgb.close()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    out = {
        d: (np.stack(uav_by_depth[d], axis=0), np.stack(ugv_by_depth[d], axis=0))
        for d in depths
    }
    return out, meta


def _attach_lossless_lwir_obs(
    base_dict: Dict[str, Any],
    uav_lwir_u16: Sequence[np.ndarray],
    uav_idx: np.ndarray,
    grid_hw: Tuple[int, int] = (24, 24),
) -> Dict[str, Any]:
    """Attach lossless sender LWIR observations (`lwir_crop`) for Arm 1 Oracle modality upper bound."""
    n = int(base_dict["region_feat"].shape[0])
    lwir_arr = np.zeros((n, grid_hw[0], grid_hw[1]), dtype=np.float32)
    for pos, row_i in enumerate(uav_idx.tolist()):
        temp_c = uav_lwir_u16[pos].astype(np.float32) / 100.0 - 273.15
        # Downsample cleanly via PIL BILINEAR float mode
        im_f = Image.fromarray(temp_c, mode="F").resize((grid_hw[1], grid_hw[0]), Image.Resampling.BILINEAR)
        lwir_arr[row_i] = np.asarray(im_f, dtype=np.float32)
    out = dict(base_dict)
    out["lwir_crop"] = lwir_arr
    return out


def _assemble_split_dict(
    base_dict: Dict[str, Any],
    uav_feats: np.ndarray,
    ugv_feats: np.ndarray,
    uav_idx: np.ndarray,
    ugv_idx: np.ndarray,
) -> Tuple[Dict[str, Any], Dict[str, int]]:
    d_uav = int(uav_feats.shape[1])
    d_ugv = int(ugv_feats.shape[1])
    max_d = max(d_uav, d_ugv)
    n = int(base_dict["region_feat"].shape[0])
    mat = np.zeros((n, max_d), dtype=np.float32)
    mat[uav_idx, :d_uav] = uav_feats
    mat[ugv_idx, :d_ugv] = ugv_feats
    out = dict(base_dict)
    out["region_feat"] = mat
    return out, {"uav_lwir": d_uav, "ugv_rgb": d_ugv}


def _evaluate_depth_ffm_standalone(
    train_batch: Any,
    eval_batch: Any,
    modality_dims: Dict[str, int],
    latent_dim: int,
    epochs: int,
    seed: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Train FFM+PQ8 on a given depth band (e.g., final 100%) and report same-semantic AUC & R^2."""
    from u_physreuse.alignment.ffm_pq8_aligner import train_ffm_aligner
    from u_physreuse.eval.go_no_go_gates import _evaluate_same_semantic_auc_and_r2, derive_hazard_labels

    model, info = train_ffm_aligner(
        train_batch=train_batch,
        modality_dims=modality_dims,
        latent_dim=latent_dim,
        epochs=epochs,
        use_pq8=True,
        seed=seed,
        device=device,
    )
    with torch.no_grad():
        x_ev = torch.from_numpy(eval_batch.region_feat).to(device)
        enc_c = model.encode(x_ev, eval_batch.modality, quantize=False)
        enc_q = model.encode(x_ev, eval_batch.modality, quantize=True)
        pred_c = model.predict_physics(enc_c["z_phys"]).cpu().numpy()
        pred_q = model.predict_physics(enc_q["z_phys"]).cpu().numpy()
    h_ev = derive_hazard_labels(eval_batch)
    disp_c, _, _ = _evaluate_same_semantic_auc_and_r2(
        eval_batch.latent_phys_targets, pred_c, h_ev, eval_batch.oracle_semantic, eval_batch.latent_phys_valid_mask
    )
    disp_q, _, _ = _evaluate_same_semantic_auc_and_r2(
        eval_batch.latent_phys_targets, pred_q, h_ev, eval_batch.oracle_semantic, eval_batch.latent_phys_valid_mask
    )
    return {"cont": disp_c, "pq8": disp_q, "train_info": info}


def run_worker(args: argparse.Namespace) -> Dict[str, Any]:
    work_root = Path(args.work_root).resolve()
    _configure_runtime_env(is_colab=args.colab_mode, work_root=work_root)

    if str(work_root) not in sys.path:
        sys.path.insert(0, str(work_root))
    scripts_dir = work_root / "scripts" / "u_physreuse"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))

    from u_physreuse.alignment.ffm_pq8_aligner import StandardFeatureBatch, select_safe_device, verify_bandwidth_envelope
    from u_physreuse.eval.go_no_go_gates import (
        evaluate_gate1_shallow_vs_midlayer,
        evaluate_gate2_crossview_retrieval,
        evaluate_gate3_causal_and_jpeg,
        verify_leak_free_split,
    )
    import run_phase1_gates as p1_runner

    # Re-apply Colab scratch env AFTER importing run_phase1_gates (which sets NAS HF_HOME at module top)
    if args.colab_mode:
        import functools
        import u_physreuse.perception.midlayer_extractor as me_mod
        _configure_runtime_env(is_colab=True, work_root=work_root)
        colab_scratch = work_root / "scratch"
        colab_scratch.mkdir(parents=True, exist_ok=True)
        me_mod.DEFAULT_NAS_SCRATCH = colab_scratch
        _orig_get = me_mod.get_validated_cache_dir
        _orig_req = me_mod.require_safe_cache_dir
        me_mod.get_validated_cache_dir = functools.partial(_orig_get, scratch_root=colab_scratch)
        me_mod.require_safe_cache_dir = functools.partial(_orig_req, scratch_root=colab_scratch)
        me_mod.configure_safe_cache_env(colab_scratch)

    cache_path = Path(args.cache_path).resolve()
    frames_dir = Path(args.frames_dir).resolve()
    seeds = [int(s) for s in args.seeds]
    backbones = [b.strip() for b in args.backbones.split(",") if b.strip()]

    # Resolve compute device & enforce fail-closed local CPU niceness BEFORE loading data or training
    if args.colab_mode and torch.cuda.is_available():
        device = torch.device("cuda:0")
        device_str = "cuda:0"
    else:
        device = select_safe_device(prefer_gpu=args.prefer_gpu)
        device_str = str(device)
        if device.type == "cpu":
            _enforce_cpu_niceness(min_nice=10)

    # Validate base real-sensor cache first (must be GO-eligible, never synthetic)
    base_bundle = p1_runner._load_cache_bundle(cache_path)
    go_eligible, go_reason = p1_runner._is_go_eligible_bundle(base_bundle, from_cache_path=True)
    if not go_eligible:
        raise RuntimeError(f"Refusing non-GO-eligible cache {cache_path}: {go_reason}")

    gpu_info: Dict[str, Any] = {"device": str(device), "cuda_available": bool(torch.cuda.is_available())}
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        gpu_info["gpu_name"] = props.name
        gpu_info["total_vram_gb"] = round(props.total_memory / (1024 ** 3), 2)

    base_tr_dict = base_bundle["mid_train"].to_dict()
    base_ev_dict = base_bundle["mid_eval"].to_dict()

    # Pre-materialize real sensor patches & lossless LWIR obs whenever frames_dir is available
    # (also covers cached_clip_lwir so Arm 1 Oracle has lossless sender LWIR observations).
    need_frames = any(b != "cached_clip_lwir" for b in backbones)
    tr_patches = ev_patches = None
    if need_frames or frames_dir.is_dir():
        t_mat = time.time()
        tr_patches = _materialize_sensor_patches(base_tr_dict, frames_dir, crop_hw=(96, 96))
        ev_patches = _materialize_sensor_patches(base_ev_dict, frames_dir, crop_hw=(96, 96))
        # Attach lossless sender 16-bit LWIR observations for Arm 1 Oracle modality upper bound
        base_tr_dict = _attach_lossless_lwir_obs(base_tr_dict, tr_patches[0], tr_patches[2])
        base_ev_dict = _attach_lossless_lwir_obs(base_ev_dict, ev_patches[0], ev_patches[2])
        print(f"[Worker] Materialized real sensor patches + lossless LWIR obs in {time.time() - t_mat:.1f}s", flush=True)

    bw_audit = verify_bandwidth_envelope(num_regions_pq8=50, num_regions_int8=64, latent_dim=args.latent_dim, broadcast_hz=5.0)
    results_by_backbone: Dict[str, Any] = {}

    for bname in backbones:
        t_b = time.time()
        print(f"[Worker] === Running backbone: {bname} (epochs={args.epochs}, seeds={seeds}) ===", flush=True)
        try:
            if bname == "cached_clip_lwir":
                mid_tr = StandardFeatureBatch.from_dict(base_tr_dict)
                mid_ev = StandardFeatureBatch.from_dict(base_ev_dict)
                sh_tr = base_bundle["shallow_train"]
                sh_ev = base_bundle["shallow_eval"]
                rnd_tr = base_bundle["random_train"]
                rnd_ev = base_bundle["random_eval"]
                mdims = base_bundle["modality_dims"]
                final_res = None
                extract_meta = {"source": f"pre_extracted:{cache_path.name}"}
                eranks = {
                    "shallow_eval": round(_compute_erank(sh_ev.region_feat), 2),
                    "mid_eval": round(_compute_erank(mid_ev.region_feat), 2),
                    "random_eval": round(_compute_erank(rnd_ev.region_feat), 2),
                }
            else:
                assert tr_patches is not None and ev_patches is not None
                uav_tr_p, ugv_tr_p, uav_tr_idx, ugv_tr_idx = tr_patches
                uav_ev_p, ugv_ev_p, uav_ev_idx, ugv_ev_idx = ev_patches

                tr_feats, meta_pre = _extract_backbone_multidepth_features(
                    bname, uav_tr_p, ugv_tr_p, is_colab=args.colab_mode, device_str=device_str, untrained_random=False
                )
                ev_feats, _ = _extract_backbone_multidepth_features(
                    bname, uav_ev_p, ugv_ev_p, is_colab=args.colab_mode, device_str=device_str, untrained_random=False
                )
                tr_rand, meta_rnd = _extract_backbone_multidepth_features(
                    bname, uav_tr_p, ugv_tr_p, is_colab=args.colab_mode, device_str=device_str, untrained_random=True, random_seed=819
                )
                ev_rand, _ = _extract_backbone_multidepth_features(
                    bname, uav_ev_p, ugv_ev_p, is_colab=args.colab_mode, device_str=device_str, untrained_random=True, random_seed=819
                )

                sh_tr_d, _ = _assemble_split_dict(base_tr_dict, tr_feats["shallow"][0], tr_feats["shallow"][1], uav_tr_idx, ugv_tr_idx)
                sh_ev_d, _ = _assemble_split_dict(base_ev_dict, ev_feats["shallow"][0], ev_feats["shallow"][1], uav_ev_idx, ugv_ev_idx)
                mid_tr_d, mdims = _assemble_split_dict(base_tr_dict, tr_feats["mid"][0], tr_feats["mid"][1], uav_tr_idx, ugv_tr_idx)
                mid_ev_d, _ = _assemble_split_dict(base_ev_dict, ev_feats["mid"][0], ev_feats["mid"][1], uav_ev_idx, ugv_ev_idx)
                fin_tr_d, fin_dims = _assemble_split_dict(base_tr_dict, tr_feats["final"][0], tr_feats["final"][1], uav_tr_idx, ugv_tr_idx)
                fin_ev_d, _ = _assemble_split_dict(base_ev_dict, ev_feats["final"][0], ev_feats["final"][1], uav_ev_idx, ugv_ev_idx)
                rnd_tr_d, _ = _assemble_split_dict(base_tr_dict, tr_rand["mid"][0], tr_rand["mid"][1], uav_tr_idx, ugv_tr_idx)
                rnd_ev_d, _ = _assemble_split_dict(base_ev_dict, ev_rand["mid"][0], ev_rand["mid"][1], uav_ev_idx, ugv_ev_idx)

                sh_tr = StandardFeatureBatch.from_dict(sh_tr_d)
                sh_ev = StandardFeatureBatch.from_dict(sh_ev_d)
                mid_tr = StandardFeatureBatch.from_dict(mid_tr_d)
                mid_ev = StandardFeatureBatch.from_dict(mid_ev_d)
                fin_tr = StandardFeatureBatch.from_dict(fin_tr_d)
                fin_ev = StandardFeatureBatch.from_dict(fin_ev_d)
                rnd_tr = StandardFeatureBatch.from_dict(rnd_tr_d)
                rnd_ev = StandardFeatureBatch.from_dict(rnd_ev_d)

                extract_meta = {"pretrained": meta_pre, "random_control": meta_rnd, "modality_dims": mdims}
                eranks = {
                    "shallow_eval": round(_compute_erank(sh_ev.region_feat), 2),
                    "mid_eval": round(_compute_erank(mid_ev.region_feat), 2),
                    "final_eval": round(_compute_erank(fin_ev.region_feat), 2),
                    "random_eval": round(_compute_erank(rnd_ev.region_feat), 2),
                }
                final_res = _evaluate_depth_ffm_standalone(
                    fin_tr, fin_ev, fin_dims, latent_dim=args.latent_dim, epochs=args.epochs, seed=seeds[0], device=device
                )

            leak_audit = verify_leak_free_split(mid_tr, mid_ev)
            gate1 = evaluate_gate1_shallow_vs_midlayer(
                mid_train=mid_tr,
                mid_eval=mid_ev,
                shallow_train=sh_tr,
                shallow_eval=sh_ev,
                random_train=rnd_tr,
                random_eval=rnd_ev,
                modality_dims=mdims,
                latent_dim=args.latent_dim,
                epochs=args.epochs,
                seed=seeds[0],
                device=device,
            )
            ffm_model = gate1.pop("ffm_model")
            gate2 = evaluate_gate2_crossview_retrieval(
                ffm_model=ffm_model,
                mid_eval=mid_ev,
                shallow_eval=sh_ev,
                query_modality="uav_lwir",
                gallery_modality="ugv_rgb",
                seed=seeds[0],
                device=device,
            )
            gate3 = evaluate_gate3_causal_and_jpeg(
                mid_train=mid_tr,
                mid_eval=mid_ev,
                modality_dims=mdims,
                sender_modality="uav_lwir",
                receiver_modality="ugv_rgb",
                latent_dim=args.latent_dim,
                epochs=args.epochs,
                seeds=seeds,
                crops_per_frame=8,
                device=device,
            )

            all_passed = bool(
                bw_audit["within_target_envelope"]
                and leak_audit["leak_free"]
                and gate1["passed"]
                and gate2["passed"]
                and gate3["passed"]
            )
            results_by_backbone[bname] = {
                "status": "OK",
                "go_eligible": True,
                "overall_go_decision": "GO" if all_passed else "NO_GO",
                "all_gates_passed": all_passed,
                "elapsed_sec": round(time.time() - t_b, 2),
                "extract_meta": extract_meta,
                "eranks": eranks,
                "leak_audit": leak_audit,
                "gate1_shallow_vs_midlayer": gate1,
                "final_100pct_depth_ffm": final_res,
                "gate2_crossview_retrieval": gate2,
                "gate3_causal_audit_and_jpeg": gate3,
            }
            print(
                f"[Worker] {bname}: decision={results_by_backbone[bname]['overall_go_decision']} "
                f"G1={gate1['passed']} (margins={gate1['margins_pp']}) "
                f"G2={gate2['passed']} (90-120 ratio={gate2['observed_90_120_recall5_ratio']}x) "
                f"G3={gate3['passed']} (Delta_causal={gate3['mean_delta_causal_pp']} pp) "
                f"[{results_by_backbone[bname]['elapsed_sec']}s]",
                flush=True,
            )
        except Exception as exc:
            results_by_backbone[bname] = {
                "status": "ERROR",
                "error": f"{type(exc).__name__}: {exc}",
                "elapsed_sec": round(time.time() - t_b, 2),
                "go_eligible": True,
                "overall_go_decision": "NO_GO",
                "all_gates_passed": False,
            }
            print(f"[Worker] {bname}: ERROR {type(exc).__name__}: {exc}", flush=True)

    payload = {
        "worker_mode": "colab_a100" if args.colab_mode else "local_fallback",
        "gpu_info": gpu_info,
        "cache_provenance": str(base_bundle.get("data_provenance", "")),
        "go_eligible": True,
        "latent_dim": args.latent_dim,
        "epochs": args.epochs,
        "seeds": seeds,
        "bandwidth_ledger_audit": bw_audit,
        "backbones": results_by_backbone,
    }
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[Worker] Wrote results to {out_path}", flush=True)
    return payload


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--work-root", type=str, required=True)
    p.add_argument("--cache-path", type=str, required=True)
    p.add_argument("--frames-dir", type=str, required=True)
    p.add_argument("--backbones", type=str, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--latent-dim", type=int, default=96)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--out-json", type=str, required=True)
    p.add_argument("--colab-mode", action="store_true")
    p.add_argument("--prefer-gpu", action="store_true")
    args = p.parse_args()
    run_worker(args)


if __name__ == "__main__":
    main()
'''


def _write_lean_metadata_cache(
    bundle: Dict[str, Any],
    out_npz: Path,
) -> Path:
    """Write a compact metadata+roi_crop skeleton .npz (stripping heavy 1536-D cached region_feat)
    for fast Colab upload when backbones are re-extracted from real frames on A100."""
    import run_phase1_gates as p1_runner

    lean: Dict[str, Any] = {
        "modality_dims": {"uav_lwir": 4, "ugv_rgb": 4},
        "data_provenance": bundle.get("data_provenance", ""),
        "independent_sensor_observations": bundle.get("independent_sensor_observations", False),
        "is_synthetic": bundle.get("is_synthetic", True),
        "sensor_domain": bundle.get("sensor_domain", "sim_rendered_sensor"),
        "is_real_world_field_data": bool(bundle.get("is_real_world_field_data", False)),
    }
    for idx, split_name in enumerate(p1_runner.REQUIRED_CACHE_SPLITS):
        d = bundle[split_name].to_dict()
        n = int(d["region_feat"].shape[0])
        # Distinct tiny placeholder matrices so _load_cache_bundle anti-aliasing check passes
        d["region_feat"] = np.full((n, 4), float(idx + 1), dtype=np.float32)
        lean[split_name] = d
    return p1_runner.save_cache_bundle(lean, out_npz)


def build_upload_tarball(
    cache_path: Path,
    frames_dir: Path,
    staging_dir: Path,
    include_cached_features: bool = False,
) -> Tuple[Path, Dict[str, Any]]:
    """Build compact tarball of u_physreuse/, configs/, run_phase1_gates.py, cache & frames in NAS scratch."""
    safe_staging = require_under_allowed_root(staging_dir, SCRATCH_ROOT, label="staging_dir")
    safe_staging.mkdir(parents=True, exist_ok=True)
    if not cache_path.is_file():
        raise FileNotFoundError(f"Real-sensor cache not found: {cache_path}")
    if not frames_dir.is_dir():
        raise FileNotFoundError(f"Multi-view frames directory not found: {frames_dir}")

    # Validate cache is GO-eligible (never upload synthetic smoke cache as real Phase 1)
    import run_phase1_gates as p1_runner
    bundle = p1_runner._load_cache_bundle(cache_path)
    go_ok, go_reason = p1_runner._is_go_eligible_bundle(bundle, from_cache_path=True)
    if not go_ok:
        raise ValueError(f"Cache {cache_path} is not GO-eligible ({go_reason}); refusing real Phase 1 launch")

    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    tar_path = safe_staging / f"u_physreuse_phase1_bundle_{ts}_{os.getpid()}.tar.gz"
    worker_tmp = safe_staging / f"remote_phase1_worker_{os.getpid()}.py"
    worker_tmp.write_text(REMOTE_WORKER_SCRIPT, encoding="utf-8")
    lean_npz_tmp: Optional[Path] = None
    if include_cached_features:
        cache_to_pack = cache_path
    else:
        lean_npz_tmp = safe_staging / f"lean_phase1_cache_{os.getpid()}.npz"
        cache_to_pack = _write_lean_metadata_cache(bundle, lean_npz_tmp)

    file_count = 0

    def _add_tree(tf: tarfile.TarFile, src_dir: Path, arc_prefix: str, py_only: bool = False) -> None:
        nonlocal file_count
        for root, dirs, files in os.walk(src_dir):
            dirs[:] = sorted(d for d in dirs if d != "__pycache__" and not d.startswith("."))
            for fname in sorted(files):
                if fname.endswith((".pyc", ".pyo")):
                    continue
                if py_only and not fname.endswith((".py", ".yaml", ".yml", ".json")):
                    continue
                fpath = Path(root) / fname
                rel = fpath.relative_to(src_dir)
                tf.add(fpath, arcname=str(Path(arc_prefix) / rel))
                file_count += 1

    try:
        with tarfile.open(tar_path, "w:gz", compresslevel=6) as tf:
            _add_tree(tf, PROJECT_ROOT / "u_physreuse", "u_physreuse", py_only=True)
            _add_tree(tf, PROJECT_ROOT / "configs" / "u_physreuse", "configs/u_physreuse", py_only=True)
            tf.add(
                PROJECT_ROOT / "scripts" / "u_physreuse" / "run_phase1_gates.py",
                arcname="scripts/u_physreuse/run_phase1_gates.py",
            )
            tf.add(worker_tmp, arcname="remote_phase1_worker.py")
            tf.add(cache_to_pack, arcname="data/phase1_cache.npz")
            file_count += 3
            _add_tree(tf, frames_dir, "data/phase1_multiview_frames", py_only=False)
    finally:
        for tmp_f in (worker_tmp, lean_npz_tmp):
            if tmp_f is not None:
                try:
                    tmp_f.unlink()
                except OSError:
                    pass

    size_mb = round(tar_path.stat().st_size / (1024 * 1024), 2)
    return tar_path, {
        "tarball_path": str(tar_path),
        "size_mb": size_mb,
        "include_cached_features": include_cached_features,
        "file_count": file_count,
        "cache_provenance": str(bundle.get("data_provenance", "")),
        "train_rows": int(bundle["mid_train"].num_samples),
        "eval_rows": int(bundle["mid_eval"].num_samples),
    }


def _upload_file_chunked(
    target: ColabSessionTarget,
    local_path: Path,
    remote_path: str,
    staging_dir: Path,
    colab_bin: Path,
    proxy_script: Path,
    chunk_bytes: int = 2 * 1024 * 1024,
) -> None:
    """Upload a file in <=2 MiB chunks via `colab upload` and reassemble remotely to avoid proxy timeouts."""
    total_size = local_path.stat().st_size
    if total_size <= chunk_bytes:
        up_res = run_colab_cli(
            target,
            ["upload", "-s", target.session_name, str(local_path), remote_path],
            colab_bin=colab_bin,
            proxy_script=proxy_script,
            timeout_s=120.0,
        )
        if up_res.returncode != 0:
            raise RuntimeError(
                f"[{target.session_name}] colab upload failed rc={up_res.returncode}: {(up_res.stderr or up_res.stdout)[-500:]}"
            )
        return

    safe_staging = require_under_allowed_root(staging_dir, SCRATCH_ROOT, label="chunk_staging_dir")
    chunk_paths: List[Path] = []
    remote_chunks: List[str] = []
    try:
        with open(local_path, "rb") as src:
            idx = 0
            while True:
                buf = src.read(chunk_bytes)
                if not buf:
                    break
                cpath = safe_staging / f".upload_part_{target.session_name}_{os.getpid()}_{threading.get_ident()}_{idx:03d}.bin"
                cpath.write_bytes(buf)
                chunk_paths.append(cpath)
                rpath = f"{remote_path}.part{idx:03d}"
                remote_chunks.append(rpath)
                last_err = ""
                uploaded = False
                for _attempt in range(2):
                    res = run_colab_cli(
                        target,
                        ["upload", "-s", target.session_name, str(cpath), rpath],
                        colab_bin=colab_bin,
                        proxy_script=proxy_script,
                        timeout_s=120.0,
                    )
                    if res.returncode == 0:
                        uploaded = True
                        break
                    last_err = (res.stderr or res.stdout)[-400:]
                if not uploaded:
                    raise RuntimeError(f"[{target.session_name}] chunk {idx} upload failed: {last_err}")
                idx += 1

        reassemble_code = f"""
import os
parts = {remote_chunks!r}
out_path = {remote_path!r}
with open(out_path, "wb") as dst:
    for p in parts:
        with open(p, "rb") as f:
            dst.write(f.read())
        os.remove(p)
actual = os.path.getsize(out_path)
assert actual == {int(total_size)}, f"Size mismatch: {{actual}} != {int(total_size)}"
print("COLAB_REASSEMBLE_OK::" + str(actual))
"""
        r_res = _exec_colab_with_retry(
            target,
            reassemble_code,
            colab_bin=colab_bin,
            proxy_script=proxy_script,
            exec_timeout_s=120.0,
        )
        if r_res.returncode != 0 or "COLAB_REASSEMBLE_OK::" not in (r_res.stdout or ""):
            raise RuntimeError(
                f"[{target.session_name}] remote reassembly failed rc={r_res.returncode}: {(r_res.stderr or r_res.stdout)[-500:]}"
            )
    finally:
        for cp in chunk_paths:
            try:
                cp.unlink()
            except OSError:
                pass


def _exec_colab_with_retry(
    target: ColabSessionTarget,
    code: str,
    colab_bin: Path,
    proxy_script: Path,
    exec_timeout_s: float = 120.0,
    max_attempts: int = 2,
) -> subprocess.CompletedProcess:
    """Run `colab exec` with automatic retry on transient WebSocket/proxy timeout."""
    last_exc: Optional[Exception] = None
    for attempt in range(max_attempts):
        try:
            res = run_colab_cli(
                target,
                ["exec", "-s", target.session_name, "--timeout", str(int(exec_timeout_s))],
                colab_bin=colab_bin,
                proxy_script=proxy_script,
                input_text=code,
                timeout_s=exec_timeout_s + 45.0,
            )
            if res.returncode == 0 or attempt + 1 >= max_attempts:
                return res
        except subprocess.TimeoutExpired as exc:
            last_exc = exc
            if attempt + 1 >= max_attempts:
                raise
            time.sleep(2.0)
    if last_exc is not None:
        raise last_exc
    raise RuntimeError("Unexpected retry exit")


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run_shard_on_colab_session(
    target: ColabSessionTarget,
    tar_path: Path,
    backbones: Sequence[str],
    seeds: Sequence[int],
    latent_dim: int,
    epochs: int,
    staging_dir: Path,
    colab_bin: Path = DEFAULT_COLAB_BIN,
    proxy_script: Path = DEFAULT_PROXY_SCRIPT,
    exec_timeout_s: float = 900.0,
) -> Dict[str, Any]:
    """Upload bundle once to /content/u_physreuse (skipping if SHA-256 already matches), run each
    backbone in its own bounded `colab exec` cell, and download JSON results."""
    remote_tar = "/content/u_physreuse_bundle.tar.gz"
    remote_root = "/content/u_physreuse"
    local_sha = _file_sha256(tar_path)

    # 0. Check if remote /content/u_physreuse already has identical bundle SHA-256
    sha_check_code = f"""
import pathlib
p = pathlib.Path({remote_root!r}) / ".bundle_sha256"
print("REMOTE_SHA::" + (p.read_text().strip() if p.is_file() else "NONE"))
"""
    already_synced = False
    try:
        chk_res = _exec_colab_with_retry(
            target, sha_check_code, colab_bin=colab_bin, proxy_script=proxy_script, exec_timeout_s=45.0
        )
        for line in (chk_res.stdout or "").splitlines():
            if line.strip() == f"REMOTE_SHA::{local_sha}":
                already_synced = True
                break
    except Exception:
        already_synced = False

    if not already_synced:
        # 1. Upload compact tarball once in <=2 MiB chunks
        _upload_file_chunked(
            target=target,
            local_path=tar_path,
            remote_path=remote_tar,
            staging_dir=staging_dir,
            colab_bin=colab_bin,
            proxy_script=proxy_script,
        )

        # 2. Unpack & verify required packages in one short setup cell
        setup_code = f"""
import os, pathlib, shutil, subprocess, sys, tarfile
remote_root = {remote_root!r}
if os.path.exists(remote_root):
    shutil.rmtree(remote_root)
os.makedirs(remote_root, exist_ok=True)
with tarfile.open({remote_tar!r}, "r:gz") as tf:
    tf.extractall(remote_root)
missing = []
for pkg in ("timm", "transformers"):
    try:
        __import__(pkg)
    except Exception:
        missing.append(pkg)
if missing:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])
(pathlib.Path(remote_root) / ".bundle_sha256").write_text({local_sha!r})
print("COLAB_SETUP_DONE::" + remote_root)
"""
        setup_res = _exec_colab_with_retry(
            target, setup_code, colab_bin=colab_bin, proxy_script=proxy_script, exec_timeout_s=180.0
        )
        if setup_res.returncode != 0 or "COLAB_SETUP_DONE::" not in (setup_res.stdout or ""):
            raise RuntimeError(
                f"[{target.session_name}] remote unpack/setup failed rc={setup_res.returncode}.\n"
                f"STDOUT:\n{(setup_res.stdout or '')[-800:]}\nSTDERR:\n{(setup_res.stderr or '')[-800:]}"
            )

    # 3. Execute one bounded `colab exec` cell per backbone & download its JSON immediately
    seeds_args = ", ".join(repr(str(int(s))) for s in seeds)
    merged_backbones: Dict[str, Any] = {}
    gpu_info: Optional[Dict[str, Any]] = None
    bw_audit: Optional[Dict[str, Any]] = None
    cache_prov = ""

    for bname in backbones:
        remote_out = f"/content/u_physreuse/phase1_bb_{bname}.json"
        per_bb_timeout = max(30.0, float(exec_timeout_s))
        exec_code = f"""
import os, subprocess, sys
remote_root = {remote_root!r}
remote_out = {remote_out!r}
if os.path.exists(remote_out):
    os.remove(remote_out)
cmd = [
    sys.executable, "-B",
    os.path.join(remote_root, "remote_phase1_worker.py"),
    "--work-root", remote_root,
    "--cache-path", os.path.join(remote_root, "data", "phase1_cache.npz"),
    "--frames-dir", os.path.join(remote_root, "data", "phase1_multiview_frames"),
    "--backbones", {bname!r},
    "--seeds", {seeds_args},
    "--latent-dim", str({int(latent_dim)}),
    "--epochs", str({int(epochs)}),
    "--out-json", remote_out,
    "--colab-mode",
]
proc = subprocess.run(cmd, text=True, capture_output=True)
print(proc.stdout)
if proc.stderr:
    print(proc.stderr, file=sys.stderr)
if proc.returncode != 0:
    raise SystemExit(proc.returncode)
if not os.path.isfile(remote_out):
    raise RuntimeError(f"Expected remote output missing: {{remote_out}}")
print("COLAB_BB_DONE::" + remote_out)
"""
        try:
            ex_res = _exec_colab_with_retry(
                target, exec_code, colab_bin=colab_bin, proxy_script=proxy_script, exec_timeout_s=per_bb_timeout
            )
        except subprocess.TimeoutExpired:
            merged_backbones[bname] = {
                "status": "ERROR",
                "error": f"remote exec timed out after {per_bb_timeout:.0f}s",
                "go_eligible": True,
                "overall_go_decision": "NO_GO",
                "all_gates_passed": False,
            }
            continue
        if (
            ex_res.returncode != 0
            or "COLAB_BB_DONE::" not in (ex_res.stdout or "")
            or "Traceback (most recent call last):" in (ex_res.stdout or "")
            or "Traceback (most recent call last):" in (ex_res.stderr or "")
        ):
            merged_backbones[bname] = {
                "status": "ERROR",
                "error": f"remote exec failed rc={ex_res.returncode}: {(ex_res.stderr or ex_res.stdout)[-600:]}",
                "go_eligible": True,
                "overall_go_decision": "NO_GO",
                "all_gates_passed": False,
            }
            continue

        local_bb_json = require_under_allowed_root(
            staging_dir / f"phase1_bb_{target.session_name}_{bname}_{os.getpid()}.json",
            SCRATCH_ROOT,
            label="local_bb_json",
        )
        dl_res = run_colab_cli(
            target,
            ["download", "-s", target.session_name, remote_out, str(local_bb_json)],
            colab_bin=colab_bin,
            proxy_script=proxy_script,
            timeout_s=120.0,
        )
        if dl_res.returncode != 0 or not local_bb_json.is_file():
            merged_backbones[bname] = {
                "status": "ERROR",
                "error": f"colab download failed rc={dl_res.returncode}: {(dl_res.stderr or dl_res.stdout)[-400:]}",
                "go_eligible": True,
                "overall_go_decision": "NO_GO",
                "all_gates_passed": False,
            }
            continue

        bb_data = json.loads(local_bb_json.read_text(encoding="utf-8"))
        try:
            local_bb_json.unlink()
        except OSError:
            pass
        gpu_info = gpu_info or bb_data.get("gpu_info")
        bw_audit = bw_audit or bb_data.get("bandwidth_ledger_audit")
        cache_prov = cache_prov or str(bb_data.get("cache_provenance", ""))
        merged_backbones.update(bb_data.get("backbones", {}))

    return {
        "colab_session_name": target.session_name,
        "colab_endpoint": target.allocated_endpoint,
        "gpu_info": gpu_info,
        "bandwidth_ledger_audit": bw_audit,
        "cache_provenance": cache_prov,
        "backbones": merged_backbones,
    }


def run_local_fallback(
    cache_path: Path,
    frames_dir: Path,
    backbones: Sequence[str],
    seeds: Sequence[int],
    latent_dim: int,
    epochs: int,
    staging_dir: Path,
    prefer_gpu: bool = True,
) -> Dict[str, Any]:
    """Execute Phase 1 sweep locally obeying strict bld guardrails (<=12 GB single GPU / >=4 GB reserve or nice>=10 CPU)."""
    safe_staging = require_under_allowed_root(staging_dir, SCRATCH_ROOT, label="staging_dir")
    safe_staging.mkdir(parents=True, exist_ok=True)
    worker_py = safe_staging / f"local_phase1_worker_{os.getpid()}.py"
    out_json = safe_staging / f"local_phase1_result_{os.getpid()}.json"
    worker_py.write_text(REMOTE_WORKER_SCRIPT, encoding="utf-8")
    try:
        cmd = [
            sys.executable,
            "-B",
            str(worker_py),
            "--work-root",
            str(PROJECT_ROOT),
            "--cache-path",
            str(cache_path),
            "--frames-dir",
            str(frames_dir),
            "--backbones",
            ",".join(backbones),
            "--seeds",
            *[str(int(s)) for s in seeds],
            "--latent-dim",
            str(int(latent_dim)),
            "--epochs",
            str(int(epochs)),
            "--out-json",
            str(out_json),
        ]
        if prefer_gpu:
            cmd.append("--prefer-gpu")
        proc = subprocess.run(cmd, check=False)
        if proc.returncode != 0 or not out_json.is_file():
            raise RuntimeError(f"Local fallback worker exited rc={proc.returncode}")
        return json.loads(out_json.read_text(encoding="utf-8"))
    finally:
        for p in (worker_py, out_json):
            try:
                if p.exists():
                    p.unlink()
            except OSError:
                pass


def write_metrics_csv_and_plots(
    merged_report: Dict[str, Any],
    csv_path: Path,
    plot_path: Path,
) -> Dict[str, Optional[str]]:
    """Persist structured comparison CSV and 3-panel matplotlib PNG strictly under NAS."""
    safe_csv = require_under_allowed_root(csv_path, NAS_ROOT, label="metrics_csv")
    safe_plot = require_under_allowed_root(plot_path, NAS_ROOT, label="plot_png")
    safe_csv.parent.mkdir(parents=True, exist_ok=True)
    safe_plot.parent.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, Any]] = []
    for bname, res in merged_report.get("backbones", {}).items():
        if res.get("status") != "OK":
            rows.append({"backbone": bname, "status": res.get("status", "ERROR"), "decision": "NO_GO", "error": res.get("error", "")})
            continue
        g1 = res["gate1_shallow_vs_midlayer"]
        g2 = res["gate2_crossview_retrieval"]
        g3 = res["gate3_causal_audit_and_jpeg"]
        m = g1["methods"]
        fin = res.get("final_100pct_depth_ffm")
        fin_auc = fin["pq8"]["same_semantic_macro_auc"] if isinstance(fin, dict) else None
        g2_ext = g2.get("by_view_angle", {}).get("90-120_deg", {})
        arms = g3.get("arms_summary", {})
        rows.append({
            "backbone": bname,
            "status": "OK",
            "decision": res["overall_go_decision"],
            "erank_shallow": res.get("eranks", {}).get("shallow_eval"),
            "erank_mid": res.get("eranks", {}).get("mid_eval"),
            "erank_final": res.get("eranks", {}).get("final_eval"),
            "erank_random": res.get("eranks", {}).get("random_eval"),
            "g1_mid_ffm_pq8_auc": m["mid_layer_ffm_pq8"]["same_semantic_macro_auc"],
            "g1_shallow_auc": m["shallow_0_25_pct"]["same_semantic_macro_auc"],
            "g1_final_ffm_pq8_auc": fin_auc,
            "g1_random_auc": m["untrained_random_encoder"]["same_semantic_macro_auc"],
            "g1_lfm_auc": m["mid_layer_lfm"]["same_semantic_macro_auc"],
            "g1_self_stitch_auc": m["self_stitch_capacity_control"]["same_semantic_macro_auc"],
            "g1_margin_vs_shallow_pp": g1["margins_pp"]["ffm_pq8_minus_shallow"],
            "g1_margin_vs_random_pp": g1["margins_pp"]["ffm_pq8_minus_random"],
            "g1_passed": g1["passed"],
            "g2_90_120_pq8_r5": g2_ext.get("anchored_fcf_pq8", {}).get("recall@5"),
            "g2_90_120_anchor_r5": g2_ext.get("anchor_only_control", {}).get("recall@5"),
            "g2_90_120_shallow_r5": g2_ext.get("pure_2d_shallow_proj", {}).get("recall@5"),
            "g2_90_120_ratio": g2.get("observed_90_120_recall5_ratio"),
            "g2_passed": g2["passed"],
            "g3_arm1_oracle": arms.get("arm1_oracle_modality_upper_bound", {}).get("mean"),
            "g3_arm2_true": arms.get("arm2_true_aligned", {}).get("mean"),
            "g3_arm3_mismatch": arms.get("arm3_mismatched_audit", {}).get("mean"),
            "g3_arm4_mean": arms.get("arm4_intact_no_private_mean", {}).get("mean"),
            "g3_arm5_zero": arms.get("arm5_zeroed_local_only", {}).get("mean"),
            "g3_jpeg_10kb": g3.get("jpeg_10kb_summary", {}).get("mean_score"),
            "g3_jpeg_7kb": g3.get("jpeg_7kb_summary", {}).get("mean_score"),
            "g3_delta_causal_pp": g3.get("mean_delta_causal_pp"),
            "g3_arm2_minus_jpeg10kb_pp": g3.get("arm2_minus_jpeg10kb_pp"),
            "g3_passed": g3["passed"],
            "elapsed_sec": res.get("elapsed_sec"),
        })

    if rows:
        fieldnames = list(dict.fromkeys(k for r in rows for k in r.keys()))
        tmp_csv = safe_csv.with_suffix(".csv.tmp")
        with open(tmp_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(tmp_csv, safe_csv)

    saved_plot: Optional[str] = None
    ok_rows = [r for r in rows if r.get("status") == "OK"]
    if ok_rows:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            names = [r["backbone"] for r in ok_rows]
            x = np.arange(len(names))
            fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=140)

            # Panel 1: Gate 1 Same-Semantic Macro AUC
            w = 0.2
            axes[0].bar(x - 1.5 * w, [r["g1_mid_ffm_pq8_auc"] or 0.0 for r in ok_rows], w, label="Mid FFM+PQ8")
            axes[0].bar(x - 0.5 * w, [r["g1_shallow_auc"] or 0.0 for r in ok_rows], w, label="Shallow 0-25%")
            axes[0].bar(x + 0.5 * w, [r["g1_random_auc"] or 0.0 for r in ok_rows], w, label="Random Ctrl")
            axes[0].bar(x + 1.5 * w, [r["g1_lfm_auc"] or 0.0 for r in ok_rows], w, label="Mid LFM")
            axes[0].set_title("Gate 1: Same-Semantic Macro AUC")
            axes[0].set_xticks(x)
            axes[0].set_xticklabels(names, rotation=20, ha="right")
            axes[0].set_ylim(0.0, 1.05)
            axes[0].grid(axis="y", alpha=0.3)
            axes[0].legend(fontsize=8)

            # Panel 2: Gate 2 Extreme 90-120 deg Recall@5
            w2 = 0.25
            axes[1].bar(x - w2, [r["g2_90_120_pq8_r5"] or 0.0 for r in ok_rows], w2, label="3D FCF/PQ8")
            axes[1].bar(x, [r["g2_90_120_anchor_r5"] or 0.0 for r in ok_rows], w2, label="Anchor-Only")
            axes[1].bar(x + w2, [r["g2_90_120_shallow_r5"] or 0.0 for r in ok_rows], w2, label="2D Shallow")
            axes[1].set_title("Gate 2: 90-120 deg Recall@5")
            axes[1].set_xticks(x)
            axes[1].set_xticklabels(names, rotation=20, ha="right")
            axes[1].set_ylim(0.0, 1.05)
            axes[1].grid(axis="y", alpha=0.3)
            axes[1].legend(fontsize=8)

            # Panel 3: Gate 3 Causal Audit & Fused JPEG
            w3 = 0.16
            axes[2].bar(x - 2 * w3, [r["g3_arm1_oracle"] or 0.0 for r in ok_rows], w3, label="Arm 1 Oracle")
            axes[2].bar(x - w3, [r["g3_arm2_true"] or 0.0 for r in ok_rows], w3, label="Arm 2 True PQ8")
            axes[2].bar(x, [r["g3_arm3_mismatch"] or 0.0 for r in ok_rows], w3, label="Arm 3 Mismatch")
            axes[2].bar(x + w3, [r["g3_arm4_mean"] or 0.0 for r in ok_rows], w3, label="Arm 4 Scene Mean")
            axes[2].bar(x + 2 * w3, [r["g3_jpeg_10kb"] or 0.0 for r in ok_rows], w3, label="Fused 10KB JPEG")
            axes[2].set_title("Gate 3: 5-Arm Causal & 10KB JPEG")
            axes[2].set_xticks(x)
            axes[2].set_xticklabels(names, rotation=20, ha="right")
            axes[2].set_ylim(0.0, 1.05)
            axes[2].grid(axis="y", alpha=0.3)
            axes[2].legend(fontsize=7)

            gpu_labels = sorted({
                str(s.get("gpu_info", {}).get("gpu_name") or "").strip()
                for s in (merged_report.get("compute_sessions") or [])
                if isinstance(s, dict) and s.get("gpu_info")
            })
            gpu_tag = " + ".join(g for g in gpu_labels if g) or str(merged_report.get("execution_mode", "Colab A100"))
            fig.suptitle(f"U-PhysReuse Phase 1 Real-Sensor Multi-Backbone Diagnostics ({gpu_tag})", fontsize=12)
            fig.tight_layout()
            fig.savefig(safe_plot)
            plt.close(fig)
            saved_plot = str(safe_plot)
        except Exception:
            # Pure-PIL fallback comparison bar-chart when matplotlib is absent in minimal CPU envs
            try:
                from PIL import Image, ImageDraw

                gpu_labels = sorted({
                    str(s.get("gpu_info", {}).get("gpu_name") or "").strip()
                    for s in (merged_report.get("compute_sessions") or [])
                    if isinstance(s, dict) and s.get("gpu_info")
                })
                gpu_tag = " + ".join(g for g in gpu_labels if g) or str(merged_report.get("execution_mode", "Colab A100"))
                w_img, h_img = 1560, 520
                im = Image.new("RGB", (w_img, h_img), (250, 251, 253))
                draw = ImageDraw.Draw(im)
                draw.text((48, 14), f"U-PhysReuse Phase 1 Real-Sensor Multi-Backbone Diagnostics ({gpu_tag})", fill=(20, 25, 35))
                panels = [
                    ("Gate 1: Same-Semantic AUC", [("Mid FFM+PQ8", "g1_mid_ffm_pq8_auc", (31, 119, 180)), ("Shallow", "g1_shallow_auc", (255, 127, 14)), ("Random", "g1_random_auc", (214, 39, 40)), ("Mid LFM", "g1_lfm_auc", (148, 103, 189))]),
                    ("Gate 2: 90-120 deg Recall@5", [("3D FCF/PQ8", "g2_90_120_pq8_r5", (44, 160, 44)), ("Anchor-Only", "g2_90_120_anchor_r5", (127, 127, 127)), ("2D Shallow", "g2_90_120_shallow_r5", (255, 127, 14))]),
                    ("Gate 3: 5-Arm Causal & JPEG", [("Arm1 Oracle", "g3_arm1_oracle", (23, 190, 207)), ("Arm2 True", "g3_arm2_true", (31, 119, 180)), ("Arm3 Mism", "g3_arm3_mismatch", (214, 39, 40)), ("Arm4 Mean", "g3_arm4_mean", (140, 86, 75)), ("10KB JPEG", "g3_jpeg_10kb", (255, 127, 14))]),
                ]
                pw = 460
                for p_idx, (title, series) in enumerate(panels):
                    ox = 48 + p_idx * 504
                    oy, ph = 70, 320
                    draw.rectangle([ox, oy, ox + pw, oy + ph], outline=(180, 185, 195), width=1)
                    draw.text((ox + 8, oy - 22), title, fill=(30, 35, 45))
                    for g in range(0, 5):
                        frac = g * 0.25
                        gy = oy + ph - int(ph * frac)
                        if g > 0:
                            draw.line([(ox, gy), (ox + pw, gy)], fill=(230, 232, 236), width=1)
                        draw.text((ox - 34, gy - 6), f"{frac:.2f}", fill=(90, 95, 105))
                    n_bb = len(ok_rows)
                    grp_w = pw / max(n_bb, 1)
                    bar_w = max(8, int((grp_w * 0.78) / max(len(series), 1)))
                    for b_i, row in enumerate(ok_rows):
                        gx0 = ox + int(b_i * grp_w + grp_w * 0.08)
                        draw.text((gx0, oy + ph + 8), str(row["backbone"])[:16], fill=(40, 45, 55))
                        for s_i, (_lbl, key, col) in enumerate(series):
                            val = float(row.get(key) or 0.0)
                            bh = int(max(0.0, min(1.0, val)) * ph)
                            bx0 = gx0 + s_i * (bar_w + 2)
                            draw.rectangle([bx0, oy + ph - bh, bx0 + bar_w, oy + ph], fill=col)
                    for s_i, (lbl, _k, col) in enumerate(series):
                        lx = ox + (s_i % 3) * 150
                        ly = oy + ph + 34 + (s_i // 3) * 18
                        draw.rectangle([lx, ly + 2, lx + 10, ly + 12], fill=col)
                        draw.text((lx + 15, ly), lbl, fill=(40, 45, 55))
                im.save(safe_plot)
                saved_plot = str(safe_plot)
            except Exception as exc2:
                print(f"[Warn] Plot generation skipped: {exc2}", file=sys.stderr)

    return {"metrics_csv": str(safe_csv), "comparison_plot": saved_plot}


def orchestrate_phase1_experiment(
    backbones: Sequence[str],
    seeds: Sequence[int],
    latent_dim: int,
    epochs: int,
    cache_path: Path,
    frames_dir: Path,
    report_json: Path,
    status_json: Path = DEFAULT_STATUS_JSON,
    sessions_arg: Optional[str] = None,
    colab_config_override: Optional[Path] = None,
    colab_bin: Path = DEFAULT_COLAB_BIN,
    proxy_script: Path = DEFAULT_PROXY_SCRIPT,
    staging_dir: Path = DEFAULT_STAGING_DIR,
    local_fallback: bool = False,
    prefer_local_gpu: bool = True,
    dry_run: bool = False,
    probe_only: bool = False,
    keep_tarball: bool = False,
    exec_timeout_s: float = 1800.0,
) -> Dict[str, Any]:
    """Top-level orchestration for Colab A100-80GB (single or parallel pool) + safe local fallback."""
    t0 = time.time()
    seed_list = validate_distinct_seeds(seeds)
    bb_list = [b.strip() for b in backbones if b.strip()]
    if not bb_list:
        raise ValueError("At least one backbone must be specified")
    unknown = [b for b in bb_list if b not in SUPPORTED_BACKBONES]
    if unknown:
        raise ValueError(f"Unsupported backbones {unknown}; supported: {SUPPORTED_BACKBONES}")

    safe_report = require_under_allowed_root(report_json, NAS_ROOT, label="report_json")
    safe_csv = safe_report.with_name(safe_report.stem.replace("_report", "") + "_metrics.csv")
    safe_plot = safe_report.with_name(safe_report.stem.replace("_report", "") + "_comparison.png")
    safe_staging = require_under_allowed_root(staging_dir, SCRATCH_ROOT, label="staging_dir")

    targets: List[ColabSessionTarget] = []
    if not local_fallback:
        try:
            targets = discover_colab_sessions(
                status_json=status_json,
                sessions_arg=sessions_arg,
                colab_config_override=colab_config_override,
            )
        except Exception as exc:
            if dry_run:
                targets = []
            else:
                raise RuntimeError(f"Failed to discover Colab sessions: {exc}") from exc

    if dry_run:
        import run_phase1_gates as p1_runner
        cache_exists = cache_path.is_file()
        frames_exists = frames_dir.is_dir()
        go_ok, go_reason = (False, "cache_missing")
        if cache_exists:
            b = p1_runner._load_cache_bundle(cache_path)
            go_ok, go_reason = p1_runner._is_go_eligible_bundle(b, from_cache_path=True)
        plan = {
            "mode": "dry_run",
            "timestamp_utc": utc_now_iso(),
            "local_fallback": local_fallback,
            "backbones": bb_list,
            "seeds": seed_list,
            "latent_dim": latent_dim,
            "epochs": epochs,
            "cache_path": str(cache_path),
            "cache_exists": cache_exists,
            "cache_go_eligible": go_ok,
            "cache_go_reason": go_reason,
            "frames_dir": str(frames_dir),
            "frames_exists": frames_exists,
            "staging_dir": str(safe_staging),
            "report_json": str(safe_report),
            "metrics_csv": str(safe_csv),
            "comparison_plot": str(safe_plot),
            "colab_targets": [
                {
                    "session_name": t.session_name,
                    "state": t.state,
                    "allocated_gpu": t.allocated_gpu,
                    "allocated_vram_mib": t.allocated_vram_mib,
                    "live_a100_or_stronger": t.is_live_a100_or_stronger,
                    "colab_config_path": str(t.colab_config_path),
                }
                for t in targets
            ],
        }
        return plan

    if probe_only:
        if not targets:
            raise RuntimeError("No Colab sessions discovered for --probe-only")
        probes = [probe_colab_session(t, colab_bin=colab_bin, proxy_script=proxy_script) for t in targets]
        return {
            "mode": "probe_only",
            "timestamp_utc": utc_now_iso(),
            "probes": probes,
            "any_live_a100": any(p["probe_ok"] for p in probes),
        }

    # Probe live Colab sessions if not forced to local_fallback
    live_targets: List[ColabSessionTarget] = []
    probe_results: List[Dict[str, Any]] = []
    if not local_fallback:
        for t in targets:
            pr = probe_colab_session(t, colab_bin=colab_bin, proxy_script=proxy_script)
            probe_results.append(pr)
            if pr["probe_ok"]:
                live_targets.append(t)

    if live_targets:
        tar_path, tar_info = build_upload_tarball(
            cache_path,
            frames_dir,
            safe_staging,
            include_cached_features=("cached_clip_lwir" in bb_list),
        )
        try:
            # Shard backbones across live parallel Colab sessions round-robin
            shards: Dict[str, Tuple[ColabSessionTarget, List[str]]] = {
                t.session_name: (t, []) for t in live_targets
            }
            for idx, bname in enumerate(bb_list):
                t = live_targets[idx % len(live_targets)]
                shards[t.session_name][1].append(bname)
            active_shards = [(t, bbs) for t, bbs in shards.values() if bbs]

            shard_outputs: List[Dict[str, Any]] = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(active_shards)) as pool:
                futs = {
                    pool.submit(
                        run_shard_on_colab_session,
                        target=t,
                        tar_path=tar_path,
                        backbones=bbs,
                        seeds=seed_list,
                        latent_dim=latent_dim,
                        epochs=epochs,
                        staging_dir=safe_staging,
                        colab_bin=colab_bin,
                        proxy_script=proxy_script,
                        exec_timeout_s=exec_timeout_s,
                    ): t.session_name
                    for t, bbs in active_shards
                }
                for fut in concurrent.futures.as_completed(futs):
                    shard_outputs.append(fut.result())

            merged_backbones: Dict[str, Any] = {}
            sessions_meta: List[Dict[str, Any]] = []
            bw_audit = None
            cache_prov = ""
            for so in shard_outputs:
                bw_audit = bw_audit or so.get("bandwidth_ledger_audit")
                cache_prov = cache_prov or str(so.get("cache_provenance", ""))
                sessions_meta.append({
                    "session_name": so.get("colab_session_name"),
                    "endpoint": so.get("colab_endpoint"),
                    "gpu_info": so.get("gpu_info"),
                })
                merged_backbones.update(so.get("backbones", {}))

            execution_mode = "colab_a100_parallel_pool" if len(active_shards) > 1 else "colab_a100"
        finally:
            if not keep_tarball:
                try:
                    tar_path.unlink()
                except OSError:
                    pass
    elif local_fallback:
        tar_info = None
        local_out = run_local_fallback(
            cache_path=cache_path,
            frames_dir=frames_dir,
            backbones=bb_list,
            seeds=seed_list,
            latent_dim=latent_dim,
            epochs=epochs,
            staging_dir=safe_staging,
            prefer_gpu=prefer_local_gpu,
        )
        merged_backbones = local_out.get("backbones", {})
        bw_audit = local_out.get("bandwidth_ledger_audit")
        cache_prov = str(local_out.get("cache_provenance", ""))
        sessions_meta = [{"mode": "local_fallback", "gpu_info": local_out.get("gpu_info")}]
        execution_mode = "local_fallback"
    else:
        raise RuntimeError(
            "No live Colab >= A100 40GB/80GB session passed live GPU probe (pass --local-fallback to run locally). "
            f"Probe summary: {json.dumps(probe_results)}"
        )

    # Order merged backbones according to requested order
    ordered_backbones = {b: merged_backbones[b] for b in bb_list if b in merged_backbones}
    any_go = any(res.get("overall_go_decision") == "GO" for res in ordered_backbones.values())
    go_backbones = [b for b, res in ordered_backbones.items() if res.get("overall_go_decision") == "GO"]

    report = {
        "phase": "U-PhysReuse Phase 1 Real Independent-Sensor Multi-Backbone Diagnostics",
        "timestamp_utc": utc_now_iso(),
        "execution_mode": execution_mode,
        "cache_path": str(cache_path),
        "frames_dir": str(frames_dir),
        "cache_provenance": cache_prov,
        "go_eligible": True,
        "overall_go_decision": "GO" if any_go else "NO_GO",
        "go_backbones": go_backbones,
        "seeds": seed_list,
        "latent_dim": latent_dim,
        "epochs": epochs,
        "elapsed_sec": round(time.time() - t0, 2),
        "tarball_info": tar_info,
        "compute_sessions": sessions_meta,
        "colab_probes": probe_results,
        "bandwidth_ledger_audit": bw_audit,
        "backbones": ordered_backbones,
    }

    artifacts = write_metrics_csv_and_plots(report, csv_path=safe_csv, plot_path=safe_plot)
    report["artifacts"] = {"report_json": str(safe_report), **artifacts}
    atomic_write_text(safe_report, json.dumps(report, indent=2), allowed_root=NAS_ROOT)
    return report


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run U-PhysReuse Phase 1 Real-Sensor Multi-Backbone Diagnostics on Colab A100-80GB (or local fallback)"
    )
    p.add_argument(
        "--backbones",
        type=str,
        default="dinov2_b14,dinov2_l14,clip_vit_b32,convnext_s_lwir",
        help="Comma-separated backbones from: dinov2_b14,dinov2_l14,clip_vit_b32,convnext_s_lwir,cached_clip_lwir",
    )
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help=">=3 distinct random seeds")
    p.add_argument("--latent-dim", type=int, default=96, help="Sub-semantic latent dim (64..96)")
    p.add_argument("--epochs", type=int, default=80, help="FFM/LFM/Self-Stitch training epochs")
    p.add_argument("--cache-path", type=Path, default=DEFAULT_CACHE_PATH, help="GO-eligible real-sensor .npz cache")
    p.add_argument("--frames-dir", type=Path, default=DEFAULT_FRAMES_DIR, help="Multi-view sensor frames dir")
    p.add_argument("--report-json", type=Path, default=DEFAULT_REPORT_JSON, help="Output JSON report path on NAS")
    p.add_argument("--status-json", type=Path, default=DEFAULT_STATUS_JSON, help="Colab daemon status.json")
    p.add_argument("--sessions", type=str, default=None, help="Optional comma-separated parallel Colab session pool")
    p.add_argument("--colab-config", type=Path, default=None, help="Optional override colab_sessions.json path")
    p.add_argument("--colab-bin", type=Path, default=DEFAULT_COLAB_BIN, help="Path to colab CLI binary")
    p.add_argument("--proxy-script", type=Path, default=DEFAULT_PROXY_SCRIPT, help="Proxy env script (~/.config/proxy/env.sh)")
    p.add_argument("--staging-dir", type=Path, default=DEFAULT_STAGING_DIR, help="Scratch staging dir under /mnt/nas/zhiweiw/scratch")
    p.add_argument("--local-fallback", action="store_true", help="Run locally under strict bld single-GPU <=12GB / CPU nice>=10 guardrails")
    p.add_argument("--cpu-only", action="store_true", help="With --local-fallback, force CPU nice>=10")
    p.add_argument("--dry-run", action="store_true", help="Validate inputs, provenance, paths, and Colab status without running")
    p.add_argument("--probe-only", action="store_true", help="Probe live Colab A100 nvidia-smi & packages only")
    p.add_argument("--keep-tarball", action="store_true", help="Keep staged upload tarball under scratch")
    p.add_argument("--exec-timeout-s", type=float, default=300.0, help="Per-backbone remote Colab exec timeout in seconds")
    return p.parse_args(argv)


def main() -> None:
    args = parse_args()
    out = orchestrate_phase1_experiment(
        backbones=[b.strip() for b in args.backbones.split(",") if b.strip()],
        seeds=args.seeds,
        latent_dim=args.latent_dim,
        epochs=args.epochs,
        cache_path=args.cache_path,
        frames_dir=args.frames_dir,
        report_json=args.report_json,
        status_json=args.status_json,
        sessions_arg=args.sessions,
        colab_config_override=args.colab_config,
        colab_bin=args.colab_bin,
        proxy_script=args.proxy_script,
        staging_dir=args.staging_dir,
        local_fallback=args.local_fallback,
        prefer_local_gpu=not args.cpu_only,
        dry_run=args.dry_run,
        probe_only=args.probe_only,
        keep_tarball=args.keep_tarball,
        exec_timeout_s=args.exec_timeout_s,
    )
    if args.dry_run or args.probe_only:
        print(json.dumps(out, indent=2))
        return

    summary = {
        "overall_go_decision": out["overall_go_decision"],
        "execution_mode": out["execution_mode"],
        "go_backbones": out["go_backbones"],
        "elapsed_sec": out["elapsed_sec"],
        "artifacts": out["artifacts"],
        "backbone_summary": {
            b: (
                {
                    "decision": r["overall_go_decision"],
                    "eranks": r.get("eranks"),
                    "g1_passed": r["gate1_shallow_vs_midlayer"]["passed"],
                    "g1_margins_pp": r["gate1_shallow_vs_midlayer"]["margins_pp"],
                    "g2_passed": r["gate2_crossview_retrieval"]["passed"],
                    "g2_90_120_ratio": r["gate2_crossview_retrieval"]["observed_90_120_recall5_ratio"],
                    "g3_passed": r["gate3_causal_audit_and_jpeg"]["passed"],
                    "g3_delta_causal_pp": r["gate3_causal_audit_and_jpeg"]["mean_delta_causal_pp"],
                    "g3_arm2_minus_jpeg10kb_pp": r["gate3_causal_audit_and_jpeg"]["arm2_minus_jpeg10kb_pp"],
                }
                if r.get("status") == "OK"
                else {"status": r.get("status"), "error": r.get("error")}
            )
            for b, r in out["backbones"].items()
        },
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
