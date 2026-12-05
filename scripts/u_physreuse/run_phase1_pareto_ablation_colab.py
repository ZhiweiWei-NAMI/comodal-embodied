#!/usr/bin/env python3
"""Phase 1 Rate-Distortion Pareto Frontier & Alignment Component Ablation Runner (Colab A100 / Local).

Produces `/mnt/nas/zhiweiw/projects/embodied_sim/assets/u_physreuse/reports/phase1_pareto_ablation_a100.json`
on the `#120` clean 4-trap real-sensor cache (`3` seeds `0, 1, 2`, `100` epochs) covering:
  1. Bandwidth Rate-Distortion Pareto Frontier (`convnext_s_lwir` & `clip_vit_b32`):
     - `PQ-4` (40 bits code + 10 B anchor = 15 B/reg -> 0.75 KB/frame @ 50 reg, 0.25 KB code-only)
     - `PQ-8` (80 bits code + 10 B anchor = 20 B/reg -> 1.00 KB/frame @ 50 reg, 0.50 KB code-only)
     - `PQ-16` (160 bits code + 10 B anchor = 30 B/reg -> 1.50 KB/frame @ 50 reg, 1.00 KB code-only)
     - `INT8` (96 B code + 10 B anchor = 106 B/reg -> 5.30 KB/frame @ 50 reg, 6.78 KB @ 64 reg)
     - `FP16 Continuous` (192 B code + 10 B anchor = 202 B/reg -> 10.10 KB/frame @ 50 reg)
     vs Equal-FOV 8-crop run-isolated JPEG mosaics at `1, 2, 7, 10, 20, 50 KB/frame`
     (both official RGB `roi_crop` and diagnostic thermal LWIR crops), with exact measured wire bytes.
  2. Alignment Component Ablation (`convnext_s_lwir` & `clip_vit_b32`, 3 seeds):
     - `full_asymmetric_stopgrad_log1p` (Ours)
     - `symmetric_pair_mse_ffm` (symmetric two-way pair MSE, uniform weights, no stop-grad)
     - `no_log1p_std_ffm` (raw unstandardized N/m targets without log1p/expm1)
     - `shallow_0_25_pct` (shallow 0-25% frozen features)
     - `lfm_mid_layer` (mid-layer late feature matching without physics anchor)
     - `untrained_random_encoder` (identical-topology untrained random control)
     reporting `uav_lwir` AUC, pooled AUC, `stiffness R^2`, `mean R^2`, Gate 2 `90-120 deg R@5`,
     and Gate 3 `Arm 2` accuracy & `Delta_causal`.

Guardrails:
  - Strictly zero writes to `/` (`HF_HOME`, `TORCH_HOME`, `TIMM_CACHE_DIR`, `TMPDIR`,
    `TORCHINDUCTOR_CACHE_DIR` all under `/mnt/nas/zhiweiw/scratch`).
  - Fail-closed local CPU `os.nice(0) >= 10` before loading data or training.
  - Reuses Astra-PASS `#192` Colab transport (`timeout -k 10`, `start_new_session=True`,
    session/thread-scoped chunked upload, stale remote JSON deletion, traceback checks).
"""

from __future__ import annotations

import os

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
for _nas_d in ("/mnt/nas/zhiweiw/scratch/tmp", "/mnt/nas/zhiweiw/scratch/torchinductor_cache"):
    try:
        os.makedirs(_nas_d, exist_ok=True)
    except OSError:
        pass
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import argparse
import datetime as dt
import hashlib
import json
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path("/home/zhiweiw/nas/projects/embodied_sim").resolve()
NAS_ROOT = Path("/mnt/nas/zhiweiw").resolve()
SCRATCH_ROOT = Path("/mnt/nas/zhiweiw/scratch").resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
SCRIPTS_DIR = PROJECT_ROOT / "scripts" / "u_physreuse"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_colab_phase1_experiment as colab_ops

DEFAULT_CACHE_PATH = Path("/mnt/nas/zhiweiw/data/u_physreuse_caches/phase1_clip_lwir_cache.npz")
DEFAULT_FRAMES_DIR = Path("/mnt/nas/zhiweiw/data/u_physreuse_caches/phase1_multiview_frames")
DEFAULT_REPORT_JSON = Path("/mnt/nas/zhiweiw/projects/embodied_sim/assets/u_physreuse/reports/phase1_pareto_ablation_a100.json")
DEFAULT_STAGING_DIR = Path("/mnt/nas/zhiweiw/scratch/colab_staging")
DEFAULT_BACKBONES = ("convnext_s_lwir", "clip_vit_b32")
DEFAULT_JPEG_BUDGETS_KB = (1, 2, 7, 10, 20, 50)


# ---------------------------------------------------------------------------
# Self-contained remote/local worker script for Pareto + Ablation evaluation
# ---------------------------------------------------------------------------
REMOTE_PARETO_WORKER_SCRIPT = r'''#!/usr/bin/env python3
"""Remote Colab A100 / Local Worker for Phase 1 Rate-Distortion Pareto & Alignment Ablation."""

from __future__ import annotations

import argparse
import functools
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Guardrail: route temp & TorchInductor caches off `/` BEFORE importing torch on local runs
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
import torch.nn as nn
import torch.nn.functional as F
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


def _crop_centered(img: np.ndarray, uv: Tuple[float, float], size_hw: Tuple[int, int]) -> np.ndarray:
    h_img, w_img = img.shape[0], img.shape[1]
    ch, cw = int(size_hw[0]), int(size_hw[1])
    cu, cv = int(round(float(uv[0]))), int(round(float(uv[1])))
    x0 = cu - cw // 2
    y0 = cv - ch // 2
    x1, y1 = x0 + cw, y0 + ch
    px0, py0 = max(0, -x0), max(0, -y0)
    px1, py1 = max(0, x1 - w_img), max(0, y1 - h_img)
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(w_img, x1), min(h_img, y1)
    patch = img[sy0:sy1, sx0:sx1]
    if px0 or px1 or py0 or py1:
        pad_width = ((py0, py1), (px0, px1)) + (((0, 0),) if img.ndim == 3 else ())
        patch = np.pad(patch, pad_width, mode="edge")
    return np.ascontiguousarray(patch[:ch, :cw])


def _lwir_u16_to_3ch_fixed_ref(patch_u16: np.ndarray, ref_temp_c: float = 22.0) -> np.ndarray:
    """Convert 16-bit centikelvin LWIR crop to 3-ch uint8 with fixed radiometric scale (no scene leakage)."""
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


def _locate_crop_center_in_frame(frame_rgb: np.ndarray, crop_rgb: np.ndarray) -> Tuple[float, float]:
    """Exact full-range [0..W-1, 0..H-1] search matching edge-clamped `_crop_patch_rgb` pixel-for-pixel."""
    from numpy.lib.stride_tricks import sliding_window_view

    h_f, w_f = int(frame_rgb.shape[0]), int(frame_rgb.shape[1])
    ph, pw = int(crop_rgb.shape[0]), int(crop_rgb.shape[1])
    pt, pl = ph // 2, pw // 2
    pb, pr = ph - pt - 1, pw - pl - 1
    # Edge-pad frame once so padded[cv : cv + ph, cu : cu + pw] == _crop_centered(frame, (cu, cv), (ph, pw))
    # for EVERY (cu, cv) in [0..W-1] x [0..H-1], including edge-clamped crops!
    pad_w = ((pt, pb), (pl, pr)) + (((0, 0),) if frame_rgb.ndim == 3 else ())
    padded = np.pad(frame_rgb, pad_w, mode="edge")

    # Stage 1: coarse stride=4 search on 4x downsampled grayscale across full [0..W-1] x [0..H-1]
    f_gray = padded.astype(np.float32).mean(axis=-1) if padded.ndim == 3 else padded.astype(np.float32)
    c_gray = crop_rgb.astype(np.float32).mean(axis=-1) if crop_rgb.ndim == 3 else crop_rgb.astype(np.float32)
    ds = 4
    c_sub = c_gray[::ds, ::ds]
    best_err = float("inf")
    best_u, best_v = w_f // 2, h_f // 2
    # Vectorized over all coarse centers (cv in range(0, h_f, ds), cu in range(0, w_f, ds))
    win_all = sliding_window_view(f_gray, (ph, pw))  # shape (h_f, w_f, ph, pw)
    coarse_v = np.arange(0, h_f, ds)
    coarse_u = np.arange(0, w_f, ds)
    sub_wins = win_all[np.ix_(coarse_v, coarse_u)][:, :, ::ds, ::ds]
    coarse_err = np.mean(np.abs(sub_wins - c_sub[None, None, :, :]), axis=(-2, -1))
    bi_v, bi_u = np.unravel_index(int(np.argmin(coarse_err)), coarse_err.shape)
    cu0, cv0 = int(coarse_u[bi_u]), int(coarse_v[bi_v])

    # Stage 2: exact 1-pixel refinement in [cu0-4..cu0+4] x [cv0-4..cv0+4] on full RGB
    crop_f = crop_rgb.astype(np.float32)
    for cv in range(max(0, cv0 - ds), min(h_f, cv0 + ds + 1)):
        for cu in range(max(0, cu0 - ds), min(w_f, cu0 + ds + 1)):
            cand = padded[cv : cv + ph, cu : cu + pw].astype(np.float32)
            err = float(np.mean(np.abs(cand - crop_f)))
            if err < best_err:
                best_err = err
                best_u, best_v = cu, cv
                if err == 0.0:
                    return (float(best_u), float(best_v))
    return (float(best_u), float(best_v))


def _materialize_sensor_patches(
    split_dict: Dict[str, Any],
    frames_dir: Path,
    crop_hw: Tuple[int, int] = (96, 96),
) -> Tuple[List[np.ndarray], List[np.ndarray], np.ndarray, np.ndarray]:
    from u_physreuse.data.dataset_loader import project_world_point_to_image
    from u_physreuse.perception.midlayer_extractor import CameraExtrinsicsIntrinsics

    n = int(split_dict["region_feat"].shape[0])
    mods = np.asarray(split_dict["modality"]).astype(str)
    uav_idx = np.where(mods == "uav_lwir")[0]
    ugv_idx = np.where(mods == "ugv_rgb")[0]

    uav_rgb_paths = np.asarray(split_dict.get("uav_rgb_path", [""] * n), dtype=object)
    uav_lwir_paths = np.asarray(split_dict.get("uav_lwir_path", [""] * n), dtype=object)
    ugv_paths = np.asarray(split_dict.get("ugv_fpv_rgb_path", [""] * n), dtype=object)
    roi_crops = np.asarray(split_dict["roi_crop"], dtype=np.uint8)
    anchors = np.asarray(split_dict["anchor_xyz"], dtype=np.float32)
    uav_uvs = split_dict.get("uav_lwir_uv", split_dict.get("uav_rgb_uv", None))
    ugv_uvs = split_dict.get("ugv_fpv_uv", None)

    img_cache: Dict[str, np.ndarray] = {}

    def _load(p_str: str) -> np.ndarray:
        if p_str not in img_cache:
            rp = _resolve_frame_path(p_str, frames_dir)
            with Image.open(rp) as im:
                img_cache[p_str] = np.asarray(im)
        return img_cache[p_str]

    uav_lwir_patches: List[np.ndarray] = []
    for i in uav_idx.tolist():
        lwir_full = _load(str(uav_lwir_paths[i]))
        if uav_uvs is not None:
            uv = (float(uav_uvs[i][0]), float(uav_uvs[i][1]))
        else:
            rgb_full = _load(str(uav_rgb_paths[i]))
            uv = _locate_crop_center_in_frame(rgb_full, roi_crops[i])
        uav_lwir_patches.append(_crop_centered(lwir_full, uv, crop_hw))

    import re as _re
    altitudes = np.asarray(split_dict.get("altitude_m", np.full((n,), 1.15, dtype=np.float32)), dtype=np.float32)

    # Optional per-frame camera specs from render_metrics.json in frames_dir if present
    cam_spec_by_fname: Dict[str, Dict[str, Any]] = {}
    for _rm_p in frames_dir.rglob("render_metrics.json"):
        try:
            _rm = json.loads(_rm_p.read_text(encoding="utf-8"))
            for _entry in (_rm.get("frames") or _rm.get("cameras") or []):
                if isinstance(_entry, dict) and _entry.get("filename") and _entry.get("pos_xyz"):
                    cam_spec_by_fname[str(_entry["filename"])] = _entry
        except Exception:
            pass

    ugv_rgb_patches: List[np.ndarray] = []
    trap_centers_x = (12.0, 28.0, 46.0)
    for i in ugv_idx.tolist():
        p_str = str(ugv_paths[i])
        ugv_full = _load(p_str)
        h_f, w_f = ugv_full.shape[:2]
        if ugv_uvs is not None:
            uv = (float(ugv_uvs[i][0]), float(ugv_uvs[i][1]))
        else:
            ax, ay, az = float(anchors[i, 0]), float(anchors[i, 1]), float(anchors[i, 2])
            fname = Path(p_str).name
            if fname in cam_spec_by_fname:
                cs = cam_spec_by_fname[fname]
                ugv_cam = CameraExtrinsicsIntrinsics(
                    pos_xyz=tuple(float(v) for v in cs["pos_xyz"]),
                    lookat_xyz=tuple(float(v) for v in cs.get("lookat_xyz", (min(trap_centers_x, key=lambda cx: abs(ax - cx)), 0.0, 0.15))),
                    up_xyz=(0.0, 0.0, 1.0),
                    width=w_f,
                    height=h_f,
                    hfov_deg=float(cs.get("hfov_deg", 86.0)),
                )
            else:
                # Reconstruct exact per-view UGV camera pose from stored altitude_m (eye_z) and ugv_v{v}_trap{t} index
                m_vt = _re.search(r"ugv_v(\d+)_trap(\d+)", fname)
                v_idx = int(m_vt.group(1)) if m_vt else 1
                t_idx = (int(m_vt.group(2)) - 1) if m_vt else int(np.argmin([abs(ax - cx) for cx in trap_centers_x]))
                tx = trap_centers_x[max(0, min(len(trap_centers_x) - 1, t_idx))]
                approach_d = 5.4 + 0.55 * v_idx
                lat_y = -0.9 + 0.6 * v_idx
                eye_z = float(altitudes[i]) if np.isfinite(altitudes[i]) and altitudes[i] > 0.1 else (0.85 + 0.18 * v_idx)
                ugv_cam = CameraExtrinsicsIntrinsics(
                    pos_xyz=(tx - approach_d, lat_y, eye_z),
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


def _attach_lossless_lwir_obs_and_3ch(
    base_dict: Dict[str, Any],
    uav_lwir_u16: Sequence[np.ndarray],
    uav_idx: np.ndarray,
    grid_hw: Tuple[int, int] = (24, 24),
) -> Dict[str, Any]:
    """Attach lossless `lwir_crop` (Arm 1 Oracle) and 96x96 3-ch thermal `lwir_rgb_crop` (LWIR-JPEG diag)."""
    n = int(base_dict["region_feat"].shape[0])
    lwir_arr = np.zeros((n, grid_hw[0], grid_hw[1]), dtype=np.float32)
    h96, w96 = uav_lwir_u16[0].shape[:2]
    lwir_rgb = np.zeros((n, h96, w96, 3), dtype=np.uint8)
    for pos, row_i in enumerate(uav_idx.tolist()):
        temp_c = uav_lwir_u16[pos].astype(np.float32) / 100.0 - 273.15
        im_f = Image.fromarray(temp_c, mode="F").resize((grid_hw[1], grid_hw[0]), Image.Resampling.BILINEAR)
        lwir_arr[row_i] = np.asarray(im_f, dtype=np.float32)
        lwir_rgb[row_i] = _lwir_u16_to_3ch_fixed_ref(uav_lwir_u16[pos])
    out = dict(base_dict)
    out["lwir_crop"] = lwir_arr
    out["lwir_rgb_crop"] = lwir_rgb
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


def _extract_backbone_multidepth_features(
    backbone_name: str,
    uav_lwir_u16: Sequence[np.ndarray],
    ugv_rgb_u8: Sequence[np.ndarray],
    is_colab: bool,
    device_str: str,
    untrained_random: bool = False,
    random_seed: int = 819,
) -> Tuple[Dict[str, Tuple[np.ndarray, np.ndarray]], Dict[str, Any]]:
    from u_physreuse.perception.midlayer_extractor import FrozenMidLayerExtractor

    is_lwir_only_arch = backbone_name in ("convnext_s_lwir", "vit_lwir")
    rgb_backbone = "convnext_small" if is_lwir_only_arch else backbone_name
    lwir_backbone = backbone_name
    allow_dl = bool(is_colab) and (not untrained_random)
    max_vram = 70.0 if is_colab else 12.0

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
            "device": str(ext_lwir.compute_device),
        }
    finally:
        ext_lwir.close()
        if ext_rgb is not ext_lwir:
            ext_rgb.close()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return {d: (np.stack(uav_by_depth[d], axis=0), np.stack(ugv_by_depth[d], axis=0)) for d in depths}, meta


# ---------------------------------------------------------------------------
# Bit-exact generalized PQ-S / INT8 / FP16 wire codecs & Pareto evaluation
# ---------------------------------------------------------------------------
def pack_pq_indices_generic(indices: np.ndarray, num_subspaces: int) -> bytes:
    """Bit-pack (N, S) 10-bit PQ indices [0..1023] into exact ceil(10*S/8) bytes per region."""
    idx = np.asarray(indices, dtype=np.uint32)
    if idx.ndim != 2 or idx.shape[1] != num_subspaces:
        raise ValueError(f"Expected PQ-{num_subspaces} shape (N, {num_subspaces}), got {idx.shape}")
    if np.any((idx < 0) | (idx >= 1024)):
        raise ValueError("PQ indices must lie in [0, 1023]")
    bpr = (10 * num_subspaces + 7) // 8
    out = bytearray(idx.shape[0] * bpr)
    for row_i in range(idx.shape[0]):
        val = 0
        for s in range(num_subspaces):
            val |= int(idx[row_i, s]) << (10 * s)
        out[row_i * bpr : (row_i + 1) * bpr] = val.to_bytes(bpr, byteorder="little", signed=False)
    return bytes(out)


def unpack_pq_indices_generic(code_bytes: bytes, num_regions: int, num_subspaces: int) -> np.ndarray:
    bpr = (10 * num_subspaces + 7) // 8
    if len(code_bytes) != num_regions * bpr:
        raise ValueError(f"Expected {num_regions * bpr} bytes, got {len(code_bytes)}")
    out = np.zeros((num_regions, num_subspaces), dtype=np.int64)
    mv = memoryview(code_bytes)
    for row_i in range(num_regions):
        val = int.from_bytes(mv[row_i * bpr : (row_i + 1) * bpr], byteorder="little", signed=False)
        for s in range(num_subspaces):
            out[row_i, s] = (val >> (10 * s)) & 0x3FF
    return out


def verify_and_measure_codec_wire(
    codec_name: str,
    z_cont: torch.Tensor,
    model: Any,
    anchor_xyz: np.ndarray,
    anchor_radius: np.ndarray,
    num_regions_frame: int = 50,
    broadcast_hz: float = 5.0,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Quantize/pack/unpack latents through exact wire representation and return decoded z + byte ledger."""
    from u_physreuse.alignment.ffm_pq8_aligner import (
        CodecPacketizer,
        pack_anchor_metadata,
        unpack_anchor_metadata,
    )

    n = int(z_cont.shape[0])
    d = int(z_cont.shape[1])
    device = z_cont.device
    meta_bytes = pack_anchor_metadata(anchor_xyz, anchor_radius)
    xyz_u, rad_u, _flg_u = unpack_anchor_metadata(meta_bytes, n)
    assert np.array_equal(xyz_u, anchor_xyz.astype(np.float16).astype(np.float32))
    assert np.array_equal(rad_u, anchor_radius.astype(np.float16).astype(np.float32))

    if codec_name in ("pq4", "pq8", "pq16"):
        ns = int(codec_name[2:])
        assert model.codebook is not None and model.codebook.num_subspaces == ns
        with torch.no_grad():
            _z_ste, indices, _vq = model.codebook(z_cont)
            idx_np = indices.detach().cpu().numpy()
        code_bytes = pack_pq_indices_generic(idx_np, num_subspaces=ns)
        idx_dec = unpack_pq_indices_generic(code_bytes, n, num_subspaces=ns)
        assert np.array_equal(idx_dec, idx_np), f"{codec_name} bit-exact index roundtrip failed"
        with torch.no_grad():
            z_dec = model.codebook.decode_indices(torch.from_numpy(idx_dec).to(device))
            z_exp = model.codebook.decode_indices(torch.from_numpy(idx_np).to(device))
            assert torch.equal(z_dec, z_exp), f"{codec_name} decoded latent roundtrip mismatch"
        code_bpr = len(code_bytes) // n
        meta_bpr = len(meta_bytes) // n
    elif codec_name == "int8":
        packetizer = CodecPacketizer(latent_dim=d, int8_clip=2.0, broadcast_hz=broadcast_hz)
        z_np = z_cont.detach().cpu().numpy().astype(np.float32)
        raw_pkt, _stats = packetizer.encode_int8_frame(z_np, anchor_xyz, anchor_radius)
        z_dec_np, xyz_d, rad_d, _flg_d = packetizer.decode_int8_frame(raw_pkt, n)
        assert np.array_equal(xyz_d, anchor_xyz.astype(np.float16).astype(np.float32))
        assert np.array_equal(rad_d, anchor_radius.astype(np.float16).astype(np.float32))
        exp_q = np.rint(np.clip(z_np / packetizer.int8_clip, -1.0, 1.0) * 127.0).astype(np.int8)
        exp_z = (exp_q.astype(np.float32) / 127.0) * packetizer.int8_clip
        assert np.array_equal(z_dec_np, exp_z), "int8 wire quantized/dequantized latent roundtrip mismatch"
        z_dec = torch.from_numpy(z_dec_np).to(device=device, dtype=z_cont.dtype)
        code_bpr = d
        meta_bpr = 10
        assert len(raw_pkt) == n * (code_bpr + meta_bpr)
    elif codec_name == "fp16_cont":
        z_fp16 = z_cont.detach().cpu().numpy().astype(np.float16)
        raw_code = z_fp16.tobytes()
        z_rec = np.frombuffer(raw_code, dtype=np.float16).reshape(n, d).astype(np.float32)
        assert np.array_equal(z_rec, z_fp16.astype(np.float32))
        z_dec = torch.from_numpy(z_rec).to(device=device, dtype=z_cont.dtype)
        code_bpr = 2 * d
        meta_bpr = 10
        assert len(raw_code) == n * code_bpr
    else:
        raise ValueError(f"Unsupported codec: {codec_name}")

    total_bpr = code_bpr + meta_bpr
    frame_bytes_50 = total_bpr * num_regions_frame
    code_only_bytes_50 = code_bpr * num_regions_frame
    return z_dec, {
        "codec": codec_name,
        "code_bytes_per_region": int(code_bpr),
        "anchor_meta_bytes_per_region": int(meta_bpr),
        "total_bytes_per_region": int(total_bpr),
        "code_only_bytes_50reg": int(code_only_bytes_50),
        "code_only_kb_50reg": round(code_only_bytes_50 / 1000.0, 3),
        "wire_bytes_50reg": int(frame_bytes_50),
        "wire_kb_50reg": round(frame_bytes_50 / 1000.0, 3),
        "wire_kbps_5hz_50reg": round(frame_bytes_50 * 8.0 * broadcast_hz / 1000.0, 2),
        "wire_roundtrip_verified": True,
    }


def train_ffm_configurable(
    train_batch: Any,
    modality_dims: Dict[str, int],
    latent_dim: int = 96,
    hidden_dim: int = 192,
    epochs: int = 100,
    batch_size: int = 256,
    lr: float = 2e-3,
    use_pq: bool = True,
    pq_subspaces: int = 8,
    asymmetric_stopgrad: bool = True,
    use_log1p_target_std: bool = True,
    seed: int = 0,
    device: Optional[torch.device] = None,
) -> Tuple[Any, Dict[str, Any]]:
    """Configurable FFM aligner supporting PQ-4/8/16/Continuous AND exact ablation toggles."""
    from u_physreuse.alignment.ffm_pq8_aligner import (
        FFMAligner,
        PQ8Codebook,
        PhysicsProbeHead,
        _compute_intra_semantic_separation_loss,
        _estimate_modality_generalization_mse,
        extract_cross_modal_pairs,
        select_safe_device,
    )

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    dev = device if device is not None else select_safe_device(prefer_gpu=True)

    # When exact standard PQ-8 + asymmetric + log1p is requested, delegate directly to Astra-PASS train_ffm_aligner
    if use_pq and pq_subspaces == 8 and asymmetric_stopgrad and use_log1p_target_std:
        from u_physreuse.alignment.ffm_pq8_aligner import train_ffm_aligner
        return train_ffm_aligner(
            train_batch=train_batch,
            modality_dims=modality_dims,
            latent_dim=latent_dim,
            hidden_dim=hidden_dim,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            use_pq8=True,
            seed=seed,
            device=dev,
        )

    model = FFMAligner(
        modality_dims=modality_dims,
        latent_dim=latent_dim,
        hidden_dim=hidden_dim,
        use_pq8=False,
        dropout=0.10,
    ).to(dev)
    if use_pq:
        model.codebook = PQ8Codebook(latent_dim=latent_dim, num_subspaces=pq_subspaces, num_codewords=1024).to(dev)
        model.use_pq8 = True

    x_all = torch.from_numpy(train_batch.region_feat).to(dev)
    y_all = torch.from_numpy(train_batch.latent_phys_targets).to(dev)
    mask_all = torch.from_numpy(train_batch.latent_phys_valid_mask).to(dev)
    mods_all = train_batch.modality
    sems_all = train_batch.oracle_semantic

    if use_log1p_target_std:
        y_internal_all = PhysicsProbeHead.raw_to_internal_targets(y_all)
        y_mean = torch.zeros(4, device=dev)
        y_std = torch.ones(4, device=dev)
        stiffness_log_max = 12.0
        for col in range(4):
            valid_col = y_internal_all[mask_all[:, col], col]
            if valid_col.numel() > 0:
                y_mean[col] = valid_col.mean()
                y_std[col] = valid_col.std(unbiased=False).clamp_min(1e-4)
                if col == PhysicsProbeHead.STIFFNESS_COL_IDX:
                    stiffness_log_max = float(valid_col.max().item()) + 0.25
        model.probe_head.set_target_stats(y_mean, y_std, stiffness_log_max=stiffness_log_max)
        y_norm_all_np = model.probe_head.normalize_targets(y_all).detach().cpu().numpy()
    else:
        # Ablation: NO log1p transform & NO internal target standardization (raw physical units directly)
        model.probe_head.set_target_stats(torch.zeros(4, device=dev), torch.ones(4, device=dev), stiffness_log_max=20.0)
        # Override raw_to_internal / internal_to_raw on this instance ONLY for raw-unit ablation
        model.probe_head.normalize_targets = lambda yr: yr  # type: ignore[method-assign]
        model.probe_head.denormalize_preds = lambda yn: yn  # type: ignore[method-assign]
        y_norm_all_np = y_all.detach().cpu().numpy()

    if asymmetric_stopgrad:
        mod_cv_mse = _estimate_modality_generalization_mse(
            train_batch=train_batch,
            modality_dims=modality_dims,
            y_norm_np=y_norm_all_np,
            valid_mask_np=train_batch.latent_phys_valid_mask,
        )
        best_cv = max(min(mod_cv_mse.values()) if mod_cv_mse else 1.0, 1e-4)
        mod_probe_weight = {
            m: float(np.clip((best_cv / max(v, 1e-4)) ** 2, 0.08, 1.0))
            for m, v in mod_cv_mse.items()
        }
    else:
        present = sorted(set(mods_all.tolist()))
        mod_cv_mse = {m: 1.0 for m in present}
        mod_probe_weight = {m: 1.0 for m in present}

    pairs_arr = np.asarray(extract_cross_modal_pairs(train_batch), dtype=np.int64)
    n = train_batch.num_samples
    if use_pq:
        # Identical warmup schedule to train_ffm_aligner across ALL PQ codecs and ablation arms
        warmup_epochs = min(max(5, epochs // 4), epochs - 1) if epochs >= 6 else max(1, epochs // 2)
        warmup_epochs = min(warmup_epochs, epochs - 1)
    else:
        warmup_epochs = epochs + 1
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-3)
    pairs_per_batch = max(1, batch_size // 2)

    final_loss = 0.0
    for epoch in range(epochs):
        if use_pq and epoch == warmup_epochs and model.codebook is not None:
            model.eval()
            with torch.no_grad():
                z_warm = model.encode(x_all, mods_all, quantize=False)["z_cont"]
                model.codebook.init_from_latents(z_warm, seed=seed)
            for p in model.probe_head.parameters():
                p.requires_grad_(False)
            model.train()

        model.train()
        use_q = use_pq and (epoch >= warmup_epochs)
        epoch_loss = 0.0
        steps = 0

        pair_perm = rng.permutation(len(pairs_arr))
        for start in range(0, len(pairs_arr), pairs_per_batch):
            batch_pairs = pairs_arr[pair_perm[start : start + pairs_per_batch]]
            k = len(batch_pairs)
            idx = np.concatenate([batch_pairs[:, 0], batch_pairs[:, 1]], axis=0)
            idx_t = torch.from_numpy(idx).to(dev)
            xb = x_all[idx_t]
            yb_norm = model.probe_head.normalize_targets(y_all[idx_t])
            mb_valid = mask_all[idx_t]
            mb = mods_all[idx]
            sb = sems_all[idx]

            enc = model.encode(xb, mb, quantize=use_q)
            z_cont = enc["z_cont"]
            z_phys = enc["z_phys"]
            pred_cont = model.probe_head(z_cont)

            row_mod_w = torch.tensor(
                [mod_probe_weight.get(str(m), 1.0) for m in mb.tolist()],
                dtype=pred_cont.dtype,
                device=dev,
            ).unsqueeze(-1)
            eff_w = mb_valid.to(dtype=pred_cont.dtype) * row_mod_w
            denom_phys = eff_w.sum()
            if denom_phys.item() > 0.0:
                loss_phys = (F.smooth_l1_loss(pred_cont, yb_norm, reduction="none") * eff_w).sum() / denom_phys
            else:
                loss_phys = (pred_cont * 0.0).sum()

            if use_q:
                pred_q = model.probe_head(z_phys)
                if denom_phys.item() > 0.0:
                    loss_fcf_sup = (F.smooth_l1_loss(pred_q, yb_norm, reduction="none") * eff_w).sum() / denom_phys
                else:
                    loss_fcf_sup = (pred_q * 0.0).sum()
                loss_fcf = loss_fcf_sup + 0.5 * F.mse_loss(pred_q, pred_cont.detach())
            else:
                loss_fcf = (z_cont * 0.0).sum()

            pred_a, pred_b = pred_cont[:k], pred_cont[k:]
            z_a, z_b = z_cont[:k], z_cont[k:]
            if asymmetric_stopgrad:
                mods_a, mods_b = mb[:k], mb[k:]
                a_is_anchor = np.array(
                    [mod_cv_mse.get(str(ma), 1.0) <= mod_cv_mse.get(str(m_b), 1.0) for ma, m_b in zip(mods_a, mods_b)],
                    dtype=np.bool_,
                )
                a_anchor_t = torch.from_numpy(a_is_anchor).to(dev).unsqueeze(-1)
                z_anchor = torch.where(a_anchor_t, z_a, z_b).detach()
                z_weak = torch.where(a_anchor_t, z_b, z_a)
                pred_anchor = torch.where(a_anchor_t, pred_a, pred_b).detach()
                pred_weak = torch.where(a_anchor_t, pred_b, pred_a)
                loss_ffm_pair = F.mse_loss(pred_weak, pred_anchor) + 0.25 * (
                    1.0 - F.cosine_similarity(z_weak, z_anchor, dim=-1).mean()
                )
                loss_sep = _compute_intra_semantic_separation_loss(
                    z_cont, yb_norm, sb, valid_mask=mb_valid, modalities=mb
                )
            else:
                # Symmetric two-way pair MSE (strictly isolates removing stop-grad + modality CV weights;
                # keeps identical within-modality separation `modalities=mb` as Full).
                loss_ffm_pair = F.mse_loss(pred_a, pred_b) + 0.25 * (
                    1.0 - F.cosine_similarity(z_a, z_b, dim=-1).mean()
                )
                loss_sep = _compute_intra_semantic_separation_loss(
                    z_cont, yb_norm, sb, valid_mask=mb_valid, modalities=mb
                )

            total_loss = (
                loss_phys
                + 0.6 * loss_fcf
                + 0.4 * loss_ffm_pair
                + 0.35 * loss_sep
                + 0.25 * enc["vq_loss"]
            )
            optimizer.zero_grad(set_to_none=True)
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            epoch_loss += float(total_loss.item())
            steps += 1
        final_loss = epoch_loss / max(steps, 1)

    for p in model.probe_head.parameters():
        p.requires_grad_(True)
    model.eval()
    return model, {
        "final_loss": round(final_loss, 5),
        "mod_cv_mse": {k: round(float(v), 4) for k, v in mod_cv_mse.items()},
        "asymmetric_stopgrad": asymmetric_stopgrad,
        "use_log1p_target_std": use_log1p_target_std,
        "use_pq": use_pq,
        "pq_subspaces": pq_subspaces if use_pq else 0,
    }


def _score_gate3_from_sender_latents(
    z_local_tr: torch.Tensor,
    z_msg_tr: torch.Tensor,
    haz_tr: np.ndarray,
    z_local_ev: torch.Tensor,
    z_msg_ev: torch.Tensor,
    haz_ev: np.ndarray,
    sem_ev: np.ndarray,
    site_ev: np.ndarray,
    run_ev: np.ndarray,
    seed: int,
    device: torch.device,
) -> Dict[str, float]:
    """Train exact Gate 3 receiver head on (z_local, z_msg) and evaluate Arms 2, 3, 4, 5 & Delta_causal."""
    from u_physreuse.eval.go_no_go_gates import (
        _ReceiverDecisionHead,
        _compute_per_scene_mean_comm,
        _find_same_semantic_opposite_physics_cohort,
    )

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n_tr = int(z_local_tr.shape[0])
    head = _ReceiverDecisionHead(local_dim=int(z_local_tr.shape[1]), comm_dim=int(z_msg_tr.shape[1])).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=3e-3, weight_decay=1e-4)
    y_tr = torch.from_numpy(haz_tr.astype(np.float32)).to(device)
    bsz = min(64, max(8, n_tr))
    head.train()
    for _ in range(30):
        perm = rng.permutation(n_tr)
        for s in range(0, n_tr, bsz):
            idx_t = torch.from_numpy(perm[s : s + bsz]).to(device)
            logits = head(z_local_tr[idx_t], z_msg_tr[idx_t])
            loss = F.binary_cross_entropy_with_logits(logits, y_tr[idx_t])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    head.eval()
    elig_mask, swap_idx = _find_same_semantic_opposite_physics_cohort(sem_ev, haz_ev, rng)
    elig_idx = np.where(elig_mask)[0]
    elig_t = torch.from_numpy(elig_idx).to(device)
    swap_elig_t = torch.from_numpy(swap_idx[elig_idx]).to(device)
    y_elig = haz_ev[elig_idx]

    z_mean_ev = _compute_per_scene_mean_comm(z_msg_ev, site_ev, run_ev, z_msg_tr.mean(dim=0))
    z_zero_ev = torch.zeros_like(z_msg_ev)

    with torch.no_grad():
        def _acc(z_m: torch.Tensor) -> float:
            p = torch.sigmoid(head(z_local_ev[elig_t], z_m)).cpu().numpy()
            return float(np.mean((p >= 0.5).astype(np.int64) == y_elig))

        arm2 = _acc(z_msg_ev[elig_t])
        arm3 = _acc(z_msg_ev[swap_elig_t])
        arm4 = _acc(z_mean_ev[elig_t])
        arm5 = _acc(z_zero_ev[elig_t])

    return {
        "arm2_true": arm2,
        "arm3_mismatch": arm3,
        "arm4_mean": arm4,
        "arm5_zero": arm5,
        "delta_causal_pp": (arm2 - arm3) * 100.0,
    }


def _evaluate_jpeg_mosaic_budget(
    z_local_tr: torch.Tensor,
    tr_crops: np.ndarray,
    tr_runs: np.ndarray,
    haz_tr: np.ndarray,
    z_local_ev: torch.Tensor,
    ev_crops: np.ndarray,
    ev_runs: np.ndarray,
    haz_ev: np.ndarray,
    elig_mask: np.ndarray,
    max_bytes_per_frame: int,
    crops_per_frame: int,
    seed: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Compress run-isolated 8-crop equal-FOV 2x4 frame mosaics strictly <= max_bytes_per_frame."""
    from u_physreuse.alignment.ffm_pq8_aligner import EqualByteJPEGBaseline
    from u_physreuse.eval.go_no_go_gates import _FusedJPEGReceiverProbe

    if crops_per_frame != 8:
        raise ValueError(f"Expected 2x4 mosaic crops_per_frame=8, got {crops_per_frame}")
    compressor = EqualByteJPEGBaseline()
    ch, cw = int(tr_crops.shape[1]), int(tr_crops.shape[2])

    def _compress_run_isolated(crops: np.ndarray, runs: np.ndarray) -> Tuple[torch.Tensor, List[int], List[int], List[float]]:
        n = int(crops.shape[0])
        dec_out = np.zeros((n, ch, cw, 3), dtype=np.float32)
        frame_bytes: List[int] = []
        qualities: List[int] = []
        scales: List[float] = []
        for r_val in sorted(set(runs.tolist())):
            r_idxs = np.where(runs == r_val)[0]
            for s in range(0, len(r_idxs), 8):
                grp = r_idxs[s : s + 8]
                # Assemble 2x4 mosaic strictly within the same run_id (zero cross-run / train-eval mixing)
                mosaic = np.zeros((2 * ch, 4 * cw, 3), dtype=np.uint8)
                for slot in range(8):
                    src_i = int(grp[slot]) if slot < len(grp) else int(grp[-1])
                    rr, cc = divmod(slot, 4)
                    mosaic[rr * ch : (rr + 1) * ch, cc * cw : (cc + 1) * cw] = crops[src_i]
                res = compressor.compress_to_budget(mosaic, max_bytes=max_bytes_per_frame)
                if res.byte_count > max_bytes_per_frame:
                    raise AssertionError(f"JPEG mosaic exceeded budget: {res.byte_count} > {max_bytes_per_frame}")
                frame_bytes.append(int(res.byte_count))
                qualities.append(int(res.quality_used))
                scales.append(float(res.scale_used))
                dec_m = res.decoded_rgb.astype(np.float32) / 255.0
                for slot in range(len(grp)):
                    rr, cc = divmod(slot, 4)
                    dec_out[int(grp[slot])] = dec_m[rr * ch : (rr + 1) * ch, cc * cw : (cc + 1) * cw]
        return torch.from_numpy(dec_out.transpose(0, 3, 1, 2)).to(device), frame_bytes, qualities, scales

    x_tr, _tr_b, _tr_q, _tr_s = _compress_run_isolated(tr_crops, tr_runs)
    x_ev, ev_b, ev_q, ev_s = _compress_run_isolated(ev_crops, ev_runs)

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    y_tr = torch.from_numpy(haz_tr.astype(np.float32)).to(device)
    probe = _FusedJPEGReceiverProbe(local_dim=int(z_local_tr.shape[1])).to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=2e-3, weight_decay=1e-4)
    n_tr = int(x_tr.shape[0])
    bsz = min(64, max(8, n_tr))
    probe.train()
    for _ in range(25):
        perm = rng.permutation(n_tr)
        for s in range(0, n_tr, bsz):
            idx_t = torch.from_numpy(perm[s : s + bsz]).to(device)
            logits = probe(z_local_tr[idx_t], x_tr[idx_t])
            loss = F.binary_cross_entropy_with_logits(logits, y_tr[idx_t])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    probe.eval()
    elig_idx = np.where(elig_mask)[0]
    elig_t = torch.from_numpy(elig_idx).to(device)
    with torch.no_grad():
        probs = torch.sigmoid(probe(z_local_ev[elig_t], x_ev[elig_t])).cpu().numpy()
    acc = float(np.mean((probs >= 0.5).astype(np.int64) == haz_ev[elig_idx]))
    return {
        "accuracy": acc,
        "target_max_frame_bytes": int(max_bytes_per_frame),
        "target_kb": round(max_bytes_per_frame / 1000.0, 2),
        "mean_measured_frame_bytes": round(float(np.mean(ev_b)), 1),
        "max_measured_frame_bytes": int(np.max(ev_b)),
        "mean_quality": round(float(np.mean(ev_q)), 2),
        "mean_scale": round(float(np.mean(ev_s)), 3),
        "strictly_within_budget": int(np.max(ev_b)) <= int(max_bytes_per_frame),
        "packing_mode": "run_isolated_2x4_8crop_equal_fov_mosaic",
    }


def _agg_mean_std(vals: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": round(float(np.mean(arr)), 4),
        "std": round(float(np.std(arr)), 4),
    }


def run_backbone_pareto_and_ablation(
    bname: str,
    base_tr_dict: Dict[str, Any],
    base_ev_dict: Dict[str, Any],
    tr_patches: Tuple[List[np.ndarray], List[np.ndarray], np.ndarray, np.ndarray],
    ev_patches: Tuple[List[np.ndarray], List[np.ndarray], np.ndarray, np.ndarray],
    seeds: Sequence[int],
    latent_dim: int,
    epochs: int,
    jpeg_budgets_kb: Sequence[int],
    is_colab: bool,
    device: torch.device,
) -> Dict[str, Any]:
    from u_physreuse.alignment.ffm_pq8_aligner import StandardFeatureBatch, train_lfm_baseline
    from u_physreuse.eval.go_no_go_gates import (
        _OracleModalityReceiverHead,
        _crops_to_lossless_bchw,
        _evaluate_same_semantic_auc_and_r2,
        _extract_lossless_sender_raw_obs,
        _find_same_semantic_opposite_physics_cohort,
        _strict_pair_sender_receiver,
        derive_hazard_labels,
        evaluate_gate2_crossview_retrieval,
        verify_leak_free_split,
    )

    t0 = time.time()
    uav_tr_p, ugv_tr_p, uav_tr_idx, ugv_tr_idx = tr_patches
    uav_ev_p, ugv_ev_p, uav_ev_idx, ugv_ev_idx = ev_patches
    device_str = str(device)

    tr_feats, meta_pre = _extract_backbone_multidepth_features(
        bname, uav_tr_p, ugv_tr_p, is_colab=is_colab, device_str=device_str, untrained_random=False
    )
    ev_feats, _ = _extract_backbone_multidepth_features(
        bname, uav_ev_p, ugv_ev_p, is_colab=is_colab, device_str=device_str, untrained_random=False
    )
    tr_rnd_feats, meta_rnd = _extract_backbone_multidepth_features(
        bname, uav_tr_p, ugv_tr_p, is_colab=is_colab, device_str=device_str, untrained_random=True, random_seed=819
    )
    ev_rnd_feats, _ = _extract_backbone_multidepth_features(
        bname, uav_ev_p, ugv_ev_p, is_colab=is_colab, device_str=device_str, untrained_random=True, random_seed=819
    )

    mid_tr_d, mdims_mid = _assemble_split_dict(base_tr_dict, tr_feats["mid"][0], tr_feats["mid"][1], uav_tr_idx, ugv_tr_idx)
    mid_ev_d, _ = _assemble_split_dict(base_ev_dict, ev_feats["mid"][0], ev_feats["mid"][1], uav_ev_idx, ugv_ev_idx)
    sh_tr_d, mdims_sh = _assemble_split_dict(base_tr_dict, tr_feats["shallow"][0], tr_feats["shallow"][1], uav_tr_idx, ugv_tr_idx)
    sh_ev_d, _ = _assemble_split_dict(base_ev_dict, ev_feats["shallow"][0], ev_feats["shallow"][1], uav_ev_idx, ugv_ev_idx)
    rnd_tr_d, mdims_rnd = _assemble_split_dict(base_tr_dict, tr_rnd_feats["mid"][0], tr_rnd_feats["mid"][1], uav_tr_idx, ugv_tr_idx)
    rnd_ev_d, _ = _assemble_split_dict(base_ev_dict, ev_rnd_feats["mid"][0], ev_rnd_feats["mid"][1], uav_ev_idx, ugv_ev_idx)

    mid_tr = StandardFeatureBatch.from_dict(mid_tr_d)
    mid_ev = StandardFeatureBatch.from_dict(mid_ev_d)
    sh_tr = StandardFeatureBatch.from_dict(sh_tr_d)
    sh_ev = StandardFeatureBatch.from_dict(sh_ev_d)
    rnd_tr = StandardFeatureBatch.from_dict(rnd_tr_d)
    rnd_ev = StandardFeatureBatch.from_dict(rnd_ev_d)

    leak_audit = verify_leak_free_split(mid_tr, mid_ev)
    if not leak_audit["leak_free"]:
        raise RuntimeError(f"Split leakage detected for {bname}: {leak_audit}")

    # Strict sender-receiver joined splits for Gate 3 Pareto + Ablation
    s_tr, r_tr = _strict_pair_sender_receiver(mid_tr, "uav_lwir", "ugv_rgb", split_label="train")
    s_ev, r_ev = _strict_pair_sender_receiver(mid_ev, "uav_lwir", "ugv_rgb", split_label="eval")
    haz_tr = derive_hazard_labels(s_tr)
    haz_ev = derive_hazard_labels(s_ev)
    elig_mask, _swap_ref = _find_same_semantic_opposite_physics_cohort(
        s_ev.oracle_semantic, haz_ev, np.random.default_rng(0)
    )
    if not np.any(elig_mask):
        raise RuntimeError(f"No eligible same-semantic hazard pairs in eval for {bname}")

    # Receiver & sender raw descriptors for Arm 1 & receiver local features
    z_local_tr_raw = torch.from_numpy(r_tr.region_feat[:, : mdims_mid["ugv_rgb"]]).to(device)
    z_local_ev_raw = torch.from_numpy(r_ev.region_feat[:, : mdims_mid["ugv_rgb"]]).to(device)
    z_sender_tr_raw = torch.from_numpy(s_tr.region_feat[:, : mdims_mid["uav_lwir"]]).to(device)
    z_sender_ev_raw = torch.from_numpy(s_ev.region_feat[:, : mdims_mid["uav_lwir"]]).to(device)
    crops_tr_bchw = _crops_to_lossless_bchw(np.asarray(s_tr.extras["roi_crop"], dtype=np.uint8), device)
    crops_ev_bchw = _crops_to_lossless_bchw(np.asarray(s_ev.extras["roi_crop"], dtype=np.uint8), device)

    # Arm 1 Lossless Sender Modality Upper Bound (exact go_no_go_gates _OracleModalityReceiverHead + lwir_crop)
    raw_tr, raw_ev, raw_dim = _extract_lossless_sender_raw_obs(s_tr, s_ev, device)
    assert raw_tr is not None and raw_ev is not None and raw_dim > 0
    arm1_per_seed: List[float] = []
    for seed in seeds:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        o_head = _OracleModalityReceiverHead(
            local_in_dim=int(z_local_tr_raw.shape[1]),
            sender_in_dim=int(z_sender_tr_raw.shape[1]),
            raw_obs_dim=int(raw_dim),
        ).to(device)
        o_opt = torch.optim.AdamW(o_head.parameters(), lr=2e-3, weight_decay=1e-4)
        y_t = torch.from_numpy(haz_tr.astype(np.float32)).to(device)
        n_tr = int(z_local_tr_raw.shape[0])
        bsz = min(64, max(8, n_tr))
        o_head.train()
        for _ in range(30):
            perm = rng.permutation(n_tr)
            for s in range(0, n_tr, bsz):
                it = torch.from_numpy(perm[s : s + bsz]).to(device)
                logits = o_head(z_local_tr_raw[it], z_sender_tr_raw[it], crops_tr_bchw[it], raw_tr[it])
                loss = F.binary_cross_entropy_with_logits(logits, y_t[it])
                o_opt.zero_grad(set_to_none=True)
                loss.backward()
                o_opt.step()
        o_head.eval()
        elig_t = torch.from_numpy(np.where(elig_mask)[0]).to(device)
        with torch.no_grad():
            p1 = torch.sigmoid(
                o_head(z_local_ev_raw[elig_t], z_sender_ev_raw[elig_t], crops_ev_bchw[elig_t], raw_ev[elig_t])
            ).cpu().numpy()
        arm1_per_seed.append(float(np.mean((p1 >= 0.5).astype(np.int64) == haz_ev[elig_mask])))

    # -----------------------------------------------------------------------
    # TABLE 1: Bandwidth Rate-Distortion Pareto Frontier
    # -----------------------------------------------------------------------
    codec_specs = [
        ("pq4", True, 4),
        ("pq8", True, 8),
        ("pq16", True, 16),
        ("int8", False, 0),
        ("fp16_cont", False, 0),
    ]
    pareto_codecs: Dict[str, Any] = {}
    cached_full_models: Dict[int, Any] = {}

    for cname, use_pq_c, ns_c in codec_specs:
        arm2_l, arm3_l, dc_l, arm4_l, arm5_l = [], [], [], [], []
        wire_ledger: Optional[Dict[str, Any]] = None
        for seed in seeds:
            model_c, _info_c = train_ffm_configurable(
                train_batch=mid_tr,
                modality_dims=mdims_mid,
                latent_dim=latent_dim,
                epochs=epochs,
                use_pq=use_pq_c,
                pq_subspaces=ns_c if use_pq_c else 8,
                asymmetric_stopgrad=True,
                use_log1p_target_std=True,
                seed=seed,
                device=device,
            )
            if cname == "pq8":
                cached_full_models[seed] = model_c

            with torch.no_grad():
                x_s_tr = torch.from_numpy(s_tr.region_feat).to(device)
                x_s_ev = torch.from_numpy(s_ev.region_feat).to(device)
                z_s_tr_c = model_c.encode(x_s_tr, s_tr.modality, quantize=False)["z_cont"]
                z_s_ev_c = model_c.encode(x_s_ev, s_ev.modality, quantize=False)["z_cont"]

            z_s_tr_wire, _ = verify_and_measure_codec_wire(
                cname, z_s_tr_c, model_c, s_tr.anchor_xyz, s_tr.anchor_radius
            )
            z_s_ev_wire, ledger_ev = verify_and_measure_codec_wire(
                cname, z_s_ev_c, model_c, s_ev.anchor_xyz, s_ev.anchor_radius
            )
            wire_ledger = wire_ledger or ledger_ev

            g3_s = _score_gate3_from_sender_latents(
                z_local_tr=z_local_tr_raw,
                z_msg_tr=z_s_tr_wire,
                haz_tr=haz_tr,
                z_local_ev=z_local_ev_raw,
                z_msg_ev=z_s_ev_wire,
                haz_ev=haz_ev,
                sem_ev=s_ev.oracle_semantic,
                site_ev=s_ev.site_id,
                run_ev=s_ev.run_id,
                seed=seed,
                device=device,
            )
            arm2_l.append(g3_s["arm2_true"])
            arm3_l.append(g3_s["arm3_mismatch"])
            arm4_l.append(g3_s["arm4_mean"])
            arm5_l.append(g3_s["arm5_zero"])
            dc_l.append(g3_s["delta_causal_pp"])

        pareto_codecs[cname] = {
            "wire_ledger": wire_ledger,
            "arm1_lossless_oracle": _agg_mean_std(arm1_per_seed),
            "arm2_true_acc": _agg_mean_std(arm2_l),
            "arm3_mismatch_acc": _agg_mean_std(arm3_l),
            "arm4_mean_acc": _agg_mean_std(arm4_l),
            "arm5_zero_acc": _agg_mean_std(arm5_l),
            "delta_causal_pp": _agg_mean_std(dc_l),
            "arm2_pct_of_arm1": round(100.0 * float(np.mean(arm2_l)) / max(float(np.mean(arm1_per_seed)), 1e-6), 2),
        }

    # Equal-FOV JPEG curves across 1, 2, 7, 10, 20, 50 KB (official RGB roi_crop + diagnostic LWIR crop)
    jpeg_rgb_curve: Dict[str, Any] = {}
    jpeg_lwir_curve: Dict[str, Any] = {}
    tr_rgb_crops = np.asarray(s_tr.extras["roi_crop"], dtype=np.uint8)
    ev_rgb_crops = np.asarray(s_ev.extras["roi_crop"], dtype=np.uint8)
    tr_lwir_crops = np.asarray(s_tr.extras["lwir_rgb_crop"], dtype=np.uint8)
    ev_lwir_crops = np.asarray(s_ev.extras["lwir_rgb_crop"], dtype=np.uint8)

    for kb in jpeg_budgets_kb:
        max_b = int(kb) * 1000
        rgb_accs, lwir_accs = [], []
        rgb_meta: Optional[Dict[str, Any]] = None
        lwir_meta: Optional[Dict[str, Any]] = None
        for seed in seeds:
            r_rgb = _evaluate_jpeg_mosaic_budget(
                z_local_tr=z_local_tr_raw,
                tr_crops=tr_rgb_crops,
                tr_runs=s_tr.run_id,
                haz_tr=haz_tr,
                z_local_ev=z_local_ev_raw,
                ev_crops=ev_rgb_crops,
                ev_runs=s_ev.run_id,
                haz_ev=haz_ev,
                elig_mask=elig_mask,
                max_bytes_per_frame=max_b,
                crops_per_frame=8,
                seed=seed,
                device=device,
            )
            rgb_accs.append(r_rgb["accuracy"])
            rgb_meta = rgb_meta or {k: v for k, v in r_rgb.items() if k != "accuracy"}

            r_lw = _evaluate_jpeg_mosaic_budget(
                z_local_tr=z_local_tr_raw,
                tr_crops=tr_lwir_crops,
                tr_runs=s_tr.run_id,
                haz_tr=haz_tr,
                z_local_ev=z_local_ev_raw,
                ev_crops=ev_lwir_crops,
                ev_runs=s_ev.run_id,
                haz_ev=haz_ev,
                elig_mask=elig_mask,
                max_bytes_per_frame=max_b,
                crops_per_frame=8,
                seed=seed,
                device=device,
            )
            lwir_accs.append(r_lw["accuracy"])
            lwir_meta = lwir_meta or {k: v for k, v in r_lw.items() if k != "accuracy"}

        pq8_acc = pareto_codecs["pq8"]["arm2_true_acc"]["mean"]
        jpeg_rgb_curve[f"{int(kb)}kb"] = {
            **(rgb_meta or {}),
            "accuracy": _agg_mean_std(rgb_accs),
            "pq8_minus_jpeg_pp": round((pq8_acc - float(np.mean(rgb_accs))) * 100.0, 2),
        }
        jpeg_lwir_curve[f"{int(kb)}kb"] = {
            **(lwir_meta or {}),
            "accuracy": _agg_mean_std(lwir_accs),
            "pq8_minus_jpeg_pp": round((pq8_acc - float(np.mean(lwir_accs))) * 100.0, 2),
        }

    # -----------------------------------------------------------------------
    # TABLE 2: Alignment Component Ablation (6 variants x 3 seeds)
    # -----------------------------------------------------------------------
    h_ev_all = derive_hazard_labels(mid_ev)
    ablation_variants = [
        "full_asymmetric_stopgrad_log1p",
        "symmetric_pair_mse_ffm",
        "no_log1p_std_ffm",
        "shallow_0_25_pct",
        "lfm_mid_layer",
        "untrained_random_encoder",
    ]
    ablation_table: Dict[str, Any] = {}

    for vname in ablation_variants:
        uav_aucs, pooled_aucs, stiff_r2s, mean_r2s, g2_r5s, g2_anc_r5s, g3_arm2s, g3_dcs = [], [], [], [], [], [], [], []
        for seed in seeds:
            if vname == "full_asymmetric_stopgrad_log1p":
                tr_b, ev_b, mdims_v = mid_tr, mid_ev, mdims_mid
                model_v = cached_full_models[seed]
                use_q_eval = True
            elif vname == "symmetric_pair_mse_ffm":
                tr_b, ev_b, mdims_v = mid_tr, mid_ev, mdims_mid
                model_v, _ = train_ffm_configurable(
                    tr_b, mdims_v, latent_dim=latent_dim, epochs=epochs,
                    use_pq=True, pq_subspaces=8, asymmetric_stopgrad=False,
                    use_log1p_target_std=True, seed=seed, device=device,
                )
                use_q_eval = True
            elif vname == "no_log1p_std_ffm":
                tr_b, ev_b, mdims_v = mid_tr, mid_ev, mdims_mid
                model_v, _ = train_ffm_configurable(
                    tr_b, mdims_v, latent_dim=latent_dim, epochs=epochs,
                    use_pq=True, pq_subspaces=8, asymmetric_stopgrad=True,
                    use_log1p_target_std=False, seed=seed, device=device,
                )
                use_q_eval = True
            elif vname == "shallow_0_25_pct":
                tr_b, ev_b, mdims_v = sh_tr, sh_ev, mdims_sh
                model_v, _ = train_ffm_configurable(
                    tr_b, mdims_v, latent_dim=latent_dim, epochs=epochs,
                    use_pq=True, pq_subspaces=8, asymmetric_stopgrad=True,
                    use_log1p_target_std=True, seed=seed, device=device,
                )
                use_q_eval = True
            elif vname == "lfm_mid_layer":
                tr_b, ev_b, mdims_v = mid_tr, mid_ev, mdims_mid
                ref_mod = "ugv_rgb" if "ugv_rgb" in mdims_v else sorted(mdims_v.keys())[0]
                model_v = train_lfm_baseline(
                    train_batch=tr_b,
                    modality_dims=mdims_v,
                    ref_modality=ref_mod,
                    latent_dim=latent_dim,
                    epochs=epochs,
                    seed=seed,
                    device=device,
                )
                use_q_eval = False
            elif vname == "untrained_random_encoder":
                tr_b, ev_b, mdims_v = rnd_tr, rnd_ev, mdims_rnd
                model_v, _ = train_ffm_configurable(
                    tr_b, mdims_v, latent_dim=latent_dim, epochs=epochs,
                    use_pq=True, pq_subspaces=8, asymmetric_stopgrad=True,
                    use_log1p_target_std=True, seed=seed, device=device,
                )
                use_q_eval = True
            else:
                raise ValueError(vname)

            def _enc_variant(m_obj: Any, x_t: torch.Tensor, mods_arr: np.ndarray, q_flag: bool) -> torch.Tensor:
                if hasattr(m_obj, "codebook"):
                    return m_obj.encode(x_t, mods_arr, quantize=q_flag)["z_phys"]
                out_z = m_obj.encode(x_t, mods_arr)
                return out_z["z_phys"] if isinstance(out_z, dict) else out_z

            # Gate 1 metrics: uav_lwir AUC, pooled AUC, stiffness R^2, mean R^2
            with torch.no_grad():
                x_ev_t = torch.from_numpy(ev_b.region_feat).to(device)
                z_ev_v = _enc_variant(model_v, x_ev_t, ev_b.modality, use_q_eval)
                pred_ev_v = model_v.predict_physics(z_ev_v).cpu().numpy()

            g1_disp, _, _ = _evaluate_same_semantic_auc_and_r2(
                ev_b.latent_phys_targets,
                pred_ev_v,
                h_ev_all,
                ev_b.oracle_semantic,
                ev_b.latent_phys_valid_mask,
                modalities=ev_b.modality,
            )
            uav_aucs.append(float(g1_disp["per_modality_same_semantic_auc"].get("uav_lwir", float("nan"))))
            pooled_aucs.append(float(g1_disp["same_semantic_macro_auc"]))
            stiff_r2s.append(float(g1_disp["r2"]["stiffness"]))
            mean_r2s.append(float(g1_disp["r2"]["mean_r2"]))

            # Gate 2 90-120 deg Recall@5
            if use_q_eval and getattr(model_v, "codebook", None) is not None:
                g2_v = evaluate_gate2_crossview_retrieval(
                    ffm_model=model_v,
                    mid_eval=ev_b,
                    shallow_eval=sh_ev,
                    seed=seed,
                    device=device,
                )
                b90_v = g2_v["by_view_angle"]["90-120_deg"]
                g2_r5s.append(float(b90_v["anchored_fcf_pq8"]["recall@5"]))
                g2_anc_r5s.append(float(b90_v["anchor_only_control"]["recall@5"]))
            else:
                # Continuous LFM (no PQ-8 codebook): exact same 3D-anchored MAP retrieval formula
                from u_physreuse.alignment.ffm_pq8_aligner import pack_anchor_metadata, unpack_anchor_metadata
                from u_physreuse.eval.go_no_go_gates import _extract_scoped_correspondence_keys, _recall_at_k

                q_b = ev_b.subset(ev_b.modality == "uav_lwir")
                g_b = ev_b.subset(ev_b.modality == "ugv_rgb")
                with torch.no_grad():
                    zq = F.normalize(_enc_variant(model_v, torch.from_numpy(q_b.region_feat).to(device), q_b.modality, False), p=2, dim=-1).cpu().numpy()
                    zg = F.normalize(_enc_variant(model_v, torch.from_numpy(g_b.region_feat).to(device), g_b.modality, False), p=2, dim=-1).cpu().numpy()
                xyz_q_dec, _, _ = unpack_anchor_metadata(pack_anchor_metadata(q_b.anchor_xyz, q_b.anchor_radius), q_b.num_samples)
                q_keys = _extract_scoped_correspondence_keys(q_b, role="lfm_g2.query")
                g_keys = _extract_scoped_correspondence_keys(g_b, role="lfm_g2.gallery")
                gt_match = np.array([[qk == gk for gk in g_keys] for qk in q_keys], dtype=np.bool_)
                dist_3d = np.linalg.norm(xyz_q_dec[:, None, :] - g_b.anchor_xyz[None, :, :], axis=-1)
                sim_anc = -0.5 * ((dist_3d / 2.0) ** 2)
                sim_comb = sim_anc + 0.35 * (zq @ zg.T)
                m90 = (q_b.view_angle_deg >= 90.0) & (q_b.view_angle_deg <= 120.01)
                rows_idx = np.arange(q_b.num_samples)[:, None]
                r5_comb = _recall_at_k(gt_match[rows_idx, np.argsort(-sim_comb, axis=1)][m90], 5)
                r5_anc = _recall_at_k(gt_match[rows_idx, np.argsort(-sim_anc, axis=1)][m90], 5)
                g2_r5s.append(float(r5_comb))
                g2_anc_r5s.append(float(r5_anc))

            # Gate 3 Arm 2 & Delta_causal using variant's sender message representation
            s_tr_v, r_tr_v = _strict_pair_sender_receiver(tr_b, "uav_lwir", "ugv_rgb", split_label="train")
            s_ev_v, r_ev_v = _strict_pair_sender_receiver(ev_b, "uav_lwir", "ugv_rgb", split_label="eval")
            with torch.no_grad():
                z_s_tr_v = _enc_variant(model_v, torch.from_numpy(s_tr_v.region_feat).to(device), s_tr_v.modality, use_q_eval)
                z_s_ev_v = _enc_variant(model_v, torch.from_numpy(s_ev_v.region_feat).to(device), s_ev_v.modality, use_q_eval)
                z_r_tr_v = torch.from_numpy(r_tr_v.region_feat[:, : mdims_v["ugv_rgb"]]).to(device)
                z_r_ev_v = torch.from_numpy(r_ev_v.region_feat[:, : mdims_v["ugv_rgb"]]).to(device)
            g3_v = _score_gate3_from_sender_latents(
                z_local_tr=z_r_tr_v,
                z_msg_tr=z_s_tr_v,
                haz_tr=haz_tr,
                z_local_ev=z_r_ev_v,
                z_msg_ev=z_s_ev_v,
                haz_ev=haz_ev,
                sem_ev=s_ev_v.oracle_semantic,
                site_ev=s_ev_v.site_id,
                run_ev=s_ev_v.run_id,
                seed=seed,
                device=device,
            )
            g3_arm2s.append(g3_v["arm2_true"])
            g3_dcs.append(g3_v["delta_causal_pp"])

        ablation_table[vname] = {
            "uav_lwir_auc": _agg_mean_std(uav_aucs),
            "pooled_auc": _agg_mean_std(pooled_aucs),
            "stiffness_r2": _agg_mean_std(stiff_r2s),
            "mean_r2": _agg_mean_std(mean_r2s),
            "gate2_90_120_r5": _agg_mean_std(g2_r5s),
            "gate2_anchor_only_r5": _agg_mean_std(g2_anc_r5s),
            "gate3_arm2_acc": _agg_mean_std(g3_arm2s),
            "gate3_delta_causal_pp": _agg_mean_std(g3_dcs),
        }

    return {
        "status": "OK",
        "backbone": bname,
        "elapsed_sec": round(time.time() - t0, 2),
        "extract_meta": {"pretrained": meta_pre, "untrained_random": meta_rnd},
        "leak_audit": leak_audit,
        "pareto_frontier": {
            "arm1_lossless_lwir_oracle": _agg_mean_std(arm1_per_seed),
            "codecs": pareto_codecs,
            "jpeg_rgb_equal_fov": jpeg_rgb_curve,
            "jpeg_lwir_diagnostic": jpeg_lwir_curve,
        },
        "alignment_ablation": ablation_table,
    }


def run_worker(args: argparse.Namespace) -> Dict[str, Any]:
    work_root = Path(args.work_root).resolve()
    _configure_runtime_env(is_colab=args.colab_mode, work_root=work_root)

    if str(work_root) not in sys.path:
        sys.path.insert(0, str(work_root))
    scripts_dir = work_root / "scripts" / "u_physreuse"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))

    from u_physreuse.alignment.ffm_pq8_aligner import select_safe_device
    import run_phase1_gates as p1_runner

    if args.colab_mode:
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

    if args.colab_mode and torch.cuda.is_available():
        device = torch.device("cuda:0")
    else:
        device = select_safe_device(prefer_gpu=args.prefer_gpu)
        if device.type == "cpu":
            _enforce_cpu_niceness(min_nice=10)

    cache_path = Path(args.cache_path).resolve()
    frames_dir = Path(args.frames_dir).resolve()
    seeds = [int(s) for s in args.seeds]
    backbones = [b.strip() for b in args.backbones.split(",") if b.strip()]
    jpeg_budgets_kb = [int(x) for x in args.jpeg_budgets_kb.split(",") if x.strip()]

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

    t_mat = time.time()
    tr_patches = _materialize_sensor_patches(base_tr_dict, frames_dir, crop_hw=(96, 96))
    ev_patches = _materialize_sensor_patches(base_ev_dict, frames_dir, crop_hw=(96, 96))
    base_tr_dict = _attach_lossless_lwir_obs_and_3ch(base_tr_dict, tr_patches[0], tr_patches[2])
    base_ev_dict = _attach_lossless_lwir_obs_and_3ch(base_ev_dict, ev_patches[0], ev_patches[2])
    print(f"[ParetoWorker] Materialized patches + lossless LWIR in {time.time() - t_mat:.1f}s", flush=True)

    results: Dict[str, Any] = {}
    for bname in backbones:
        print(f"[ParetoWorker] === Running {bname} (seeds={seeds}, epochs={args.epochs}) ===", flush=True)
        res_b = run_backbone_pareto_and_ablation(
            bname=bname,
            base_tr_dict=base_tr_dict,
            base_ev_dict=base_ev_dict,
            tr_patches=tr_patches,
            ev_patches=ev_patches,
            seeds=seeds,
            latent_dim=int(args.latent_dim),
            epochs=int(args.epochs),
            jpeg_budgets_kb=jpeg_budgets_kb,
            is_colab=args.colab_mode,
            device=device,
        )
        results[bname] = res_b
        pq8_a2 = res_b["pareto_frontier"]["codecs"]["pq8"]["arm2_true_acc"]["mean"]
        pq8_dc = res_b["pareto_frontier"]["codecs"]["pq8"]["delta_causal_pp"]["mean"]
        print(f"[ParetoWorker] {bname} DONE in {res_b['elapsed_sec']}s | PQ-8 Arm2={pq8_a2:.4f} Delta_causal={pq8_dc:+.2f}pp", flush=True)

    payload = {
        "gpu_info": gpu_info,
        "cache_provenance": str(base_bundle.get("data_provenance", "")),
        "seeds": seeds,
        "latent_dim": int(args.latent_dim),
        "epochs": int(args.epochs),
        "jpeg_budgets_kb": jpeg_budgets_kb,
        "backbones": results,
    }
    out_p = Path(args.out_json).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[ParetoWorker] Wrote {out_p}", flush=True)
    return payload


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--work-root", type=str, required=True)
    p.add_argument("--cache-path", type=str, required=True)
    p.add_argument("--frames-dir", type=str, required=True)
    p.add_argument("--backbones", type=str, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--latent-dim", type=int, default=96)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--jpeg-budgets-kb", type=str, default="1,2,7,10,20,50")
    p.add_argument("--out-json", type=str, required=True)
    p.add_argument("--colab-mode", action="store_true")
    p.add_argument("--prefer-gpu", action="store_true")
    run_worker(p.parse_args())


if __name__ == "__main__":
    main()
'''


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_pareto_bundle(
    cache_path: Path,
    frames_dir: Path,
    staging_dir: Path,
) -> Tuple[Path, Dict[str, Any]]:
    """Build compact upload tarball strictly under NAS scratch with lean metadata cache + frames."""
    safe_staging = colab_ops.require_under_allowed_root(staging_dir, SCRATCH_ROOT, label="staging_dir")
    safe_staging.mkdir(parents=True, exist_ok=True)
    if not cache_path.is_file():
        raise FileNotFoundError(f"Real-sensor cache not found: {cache_path}")
    if not frames_dir.is_dir():
        raise FileNotFoundError(f"Multi-view frames directory not found: {frames_dir}")

    import run_phase1_gates as p1_runner
    bundle = p1_runner._load_cache_bundle(cache_path)
    go_ok, go_reason = p1_runner._is_go_eligible_bundle(bundle, from_cache_path=True)
    if not go_ok:
        raise ValueError(f"Cache {cache_path} is not GO-eligible ({go_reason})")

    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    tar_path = safe_staging / f"u_physreuse_pareto_bundle_{ts}_{os.getpid()}.tar.gz"
    worker_tmp = safe_staging / f"remote_pareto_worker_{os.getpid()}.py"
    lean_npz_tmp = safe_staging / f"lean_pareto_cache_{os.getpid()}.npz"
    worker_tmp.write_text(REMOTE_PARETO_WORKER_SCRIPT, encoding="utf-8")
    colab_ops._write_lean_metadata_cache(bundle, lean_npz_tmp)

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
                tf.add(fpath, arcname=str(Path(arc_prefix) / fpath.relative_to(src_dir)))
                file_count += 1

    try:
        with tarfile.open(tar_path, "w:gz", compresslevel=6) as tf:
            _add_tree(tf, PROJECT_ROOT / "u_physreuse", "u_physreuse", py_only=True)
            _add_tree(tf, PROJECT_ROOT / "configs" / "u_physreuse", "configs/u_physreuse", py_only=True)
            tf.add(
                PROJECT_ROOT / "scripts" / "u_physreuse" / "run_phase1_gates.py",
                arcname="scripts/u_physreuse/run_phase1_gates.py",
            )
            tf.add(worker_tmp, arcname="remote_pareto_worker.py")
            tf.add(lean_npz_tmp, arcname="data/phase1_cache.npz")
            file_count += 3
            _add_tree(tf, frames_dir, "data/phase1_multiview_frames", py_only=False)
    finally:
        for tmp_f in (worker_tmp, lean_npz_tmp):
            try:
                if tmp_f.exists():
                    tmp_f.unlink()
            except OSError:
                pass

    return tar_path, {
        "tarball_path": str(tar_path),
        "size_mb": round(tar_path.stat().st_size / (1024 * 1024), 2),
        "file_count": file_count,
        "cache_provenance": str(bundle.get("data_provenance", "")),
    }


def run_on_colab_session(
    target: colab_ops.ColabSessionTarget,
    tar_path: Path,
    backbones: Sequence[str],
    seeds: Sequence[int],
    latent_dim: int,
    epochs: int,
    jpeg_budgets_kb: Sequence[int],
    staging_dir: Path,
    exec_timeout_s: float = 360.0,
) -> Dict[str, Any]:
    remote_root = "/content/u_physreuse_pareto"
    remote_tar = "/content/u_physreuse_pareto_bundle.tar.gz"
    local_sha = _file_sha256(tar_path)

    sha_chk = colab_ops._exec_colab_with_retry(
        target,
        f"import pathlib\np=pathlib.Path({remote_root!r})/'.bundle_sha256'\nprint('REMOTE_SHA::'+(p.read_text().strip() if p.is_file() else 'NONE'))\n",
        colab_bin=colab_ops.DEFAULT_COLAB_BIN,
        proxy_script=colab_ops.DEFAULT_PROXY_SCRIPT,
        exec_timeout_s=45.0,
    )
    already_synced = any(line.strip() == f"REMOTE_SHA::{local_sha}" for line in (sha_chk.stdout or "").splitlines())

    if not already_synced:
        colab_ops._upload_file_chunked(
            target=target,
            local_path=tar_path,
            remote_path=remote_tar,
            staging_dir=staging_dir,
            colab_bin=colab_ops.DEFAULT_COLAB_BIN,
            proxy_script=colab_ops.DEFAULT_PROXY_SCRIPT,
        )
        setup_code = f"""
import os, pathlib, shutil, tarfile
remote_root = {remote_root!r}
if os.path.exists(remote_root):
    shutil.rmtree(remote_root)
os.makedirs(remote_root, exist_ok=True)
with tarfile.open({remote_tar!r}, "r:gz") as tf:
    tf.extractall(remote_root)
(pathlib.Path(remote_root) / ".bundle_sha256").write_text({local_sha!r})
print("PARETO_SETUP_DONE::" + remote_root)
"""
        s_res = colab_ops._exec_colab_with_retry(
            target,
            setup_code,
            colab_bin=colab_ops.DEFAULT_COLAB_BIN,
            proxy_script=colab_ops.DEFAULT_PROXY_SCRIPT,
            exec_timeout_s=120.0,
        )
        if s_res.returncode != 0 or "PARETO_SETUP_DONE::" not in (s_res.stdout or ""):
            raise RuntimeError(f"Remote setup failed rc={s_res.returncode}: {(s_res.stderr or s_res.stdout)[-600:]}")

    seeds_args = ", ".join(repr(str(int(s))) for s in seeds)
    jpeg_arg = ",".join(str(int(k)) for k in jpeg_budgets_kb)
    per_bb_timeout = max(60.0, float(exec_timeout_s))

    merged_backbones: Dict[str, Any] = {}
    gpu_info: Optional[Dict[str, Any]] = None
    cache_prov = ""

    for bname in backbones:
        remote_out = f"{remote_root}/pareto_bb_{bname}.json"
        exec_code = f"""
import os, subprocess, sys
remote_root = {remote_root!r}
remote_out = {remote_out!r}
if os.path.exists(remote_out):
    os.remove(remote_out)
cmd = [
    sys.executable, "-B",
    os.path.join(remote_root, "remote_pareto_worker.py"),
    "--work-root", remote_root,
    "--cache-path", os.path.join(remote_root, "data", "phase1_cache.npz"),
    "--frames-dir", os.path.join(remote_root, "data", "phase1_multiview_frames"),
    "--backbones", {bname!r},
    "--seeds", {seeds_args},
    "--latent-dim", str({int(latent_dim)}),
    "--epochs", str({int(epochs)}),
    "--jpeg-budgets-kb", {jpeg_arg!r},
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
print("PARETO_BB_DONE::" + remote_out)
"""
        ex_res = colab_ops._exec_colab_with_retry(
            target,
            exec_code,
            colab_bin=colab_ops.DEFAULT_COLAB_BIN,
            proxy_script=colab_ops.DEFAULT_PROXY_SCRIPT,
            exec_timeout_s=per_bb_timeout,
        )
        if (
            ex_res.returncode != 0
            or "PARETO_BB_DONE::" not in (ex_res.stdout or "")
            or "Traceback (most recent call last):" in (ex_res.stdout or "")
            or "Traceback (most recent call last):" in (ex_res.stderr or "")
        ):
            raise RuntimeError(
                f"[{target.session_name}] backbone {bname} failed rc={ex_res.returncode}: "
                f"{(ex_res.stderr or ex_res.stdout)[-800:]}"
            )

        local_json = colab_ops.require_under_allowed_root(
            staging_dir / f"pareto_bb_{target.session_name}_{bname}_{os.getpid()}.json",
            SCRATCH_ROOT,
            label="local_pareto_json",
        )
        bb_data: Optional[Dict[str, Any]] = None
        last_dl_err = ""
        for _dl_attempt in range(2):
            try:
                dl_res = colab_ops.run_colab_cli(
                    target,
                    ["download", "-s", target.session_name, remote_out, str(local_json)],
                    colab_bin=colab_ops.DEFAULT_COLAB_BIN,
                    proxy_script=colab_ops.DEFAULT_PROXY_SCRIPT,
                    timeout_s=60.0,
                )
                if dl_res.returncode == 0 and local_json.is_file():
                    bb_data = json.loads(local_json.read_text(encoding="utf-8"))
                    break
                last_dl_err = (dl_res.stderr or dl_res.stdout)[-400:]
            except subprocess.TimeoutExpired as exc:
                last_dl_err = f"download timeout: {exc}"
        if bb_data is None:
            # Base64 stdout fallback over exec (fast & immune to colab download WS stalls)
            import base64 as _b64
            b64_res = colab_ops._exec_colab_with_retry(
                target,
                f"import base64, pathlib\nprint('B64_JSON::' + base64.b64encode(pathlib.Path({remote_out!r}).read_bytes()).decode('ascii'))\n",
                colab_bin=colab_ops.DEFAULT_COLAB_BIN,
                proxy_script=colab_ops.DEFAULT_PROXY_SCRIPT,
                exec_timeout_s=60.0,
            )
            for line in (b64_res.stdout or "").splitlines():
                if line.strip().startswith("B64_JSON::"):
                    raw_b = _b64.b64decode(line.strip()[len("B64_JSON::"):])
                    bb_data = json.loads(raw_b.decode("utf-8"))
                    break
        if bb_data is None:
            raise RuntimeError(f"Download failed for {bname}: {last_dl_err}")
        try:
            if local_json.exists():
                local_json.unlink()
        except OSError:
            pass
        gpu_info = gpu_info or bb_data.get("gpu_info")
        cache_prov = cache_prov or str(bb_data.get("cache_provenance", ""))
        merged_backbones.update(bb_data.get("backbones", {}))

    return {
        "colab_session_name": target.session_name,
        "colab_endpoint": target.allocated_endpoint,
        "gpu_info": gpu_info,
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
    jpeg_budgets_kb: Sequence[int],
    staging_dir: Path,
    prefer_gpu: bool = False,
) -> Dict[str, Any]:
    safe_staging = colab_ops.require_under_allowed_root(staging_dir, SCRATCH_ROOT, label="staging_dir")
    safe_staging.mkdir(parents=True, exist_ok=True)
    worker_py = safe_staging / f"local_pareto_worker_{os.getpid()}.py"
    out_json = safe_staging / f"local_pareto_result_{os.getpid()}.json"
    worker_py.write_text(REMOTE_PARETO_WORKER_SCRIPT, encoding="utf-8")
    try:
        cmd = [
            sys.executable,
            "-B",
            str(worker_py),
            "--work-root", str(PROJECT_ROOT),
            "--cache-path", str(cache_path),
            "--frames-dir", str(frames_dir),
            "--backbones", ",".join(backbones),
            "--seeds", *[str(int(s)) for s in seeds],
            "--latent-dim", str(int(latent_dim)),
            "--epochs", str(int(epochs)),
            "--jpeg-budgets-kb", ",".join(str(int(k)) for k in jpeg_budgets_kb),
            "--out-json", str(out_json),
        ]
        if prefer_gpu:
            cmd.append("--prefer-gpu")
        proc = subprocess.run(cmd, check=False)
        if proc.returncode != 0 or not out_json.is_file():
            raise RuntimeError(f"Local pareto worker failed rc={proc.returncode}")
        return json.loads(out_json.read_text(encoding="utf-8"))
    finally:
        for fp in (worker_py, out_json):
            try:
                if fp.exists():
                    fp.unlink()
            except OSError:
                pass


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run Phase 1 Bandwidth Rate-Distortion Pareto & Alignment Ablation on Colab A100"
    )
    p.add_argument("--colab-session", type=str, default="u_physreuse_a100_b2", help="Live Colab session name")
    p.add_argument("--backbones", type=str, default=",".join(DEFAULT_BACKBONES))
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--latent-dim", type=int, default=96)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--jpeg-budgets-kb", type=str, default=",".join(str(k) for k in DEFAULT_JPEG_BUDGETS_KB))
    p.add_argument("--cache-path", type=Path, default=DEFAULT_CACHE_PATH)
    p.add_argument("--frames-dir", type=Path, default=DEFAULT_FRAMES_DIR)
    p.add_argument("--report-json", type=Path, default=DEFAULT_REPORT_JSON)
    p.add_argument("--staging-dir", type=Path, default=DEFAULT_STAGING_DIR)
    p.add_argument("--exec-timeout-s", type=float, default=360.0)
    p.add_argument("--local-fallback", action="store_true")
    p.add_argument("--cpu-only", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    t0 = time.time()
    backbones = [b.strip() for b in args.backbones.split(",") if b.strip()]
    seeds = [int(s) for s in args.seeds]
    if len(set(seeds)) < 3:
        raise ValueError(f"Expected >=3 distinct seeds, got {seeds}")
    jpeg_budgets_kb = [int(k) for k in args.jpeg_budgets_kb.split(",") if k.strip()]

    safe_report = colab_ops.require_under_allowed_root(args.report_json, NAS_ROOT, label="report_json")
    safe_staging = colab_ops.require_under_allowed_root(args.staging_dir, SCRATCH_ROOT, label="staging_dir")
    targets = colab_ops.discover_colab_sessions(sessions_arg=args.colab_session)
    target = targets[0]

    if args.dry_run:
        import run_phase1_gates as p1_runner
        bundle = p1_runner._load_cache_bundle(args.cache_path)
        go_ok, go_reason = p1_runner._is_go_eligible_bundle(bundle, from_cache_path=True)
        out = {
            "mode": "dry_run",
            "backbones": backbones,
            "seeds": seeds,
            "epochs": int(args.epochs),
            "latent_dim": int(args.latent_dim),
            "jpeg_budgets_kb": jpeg_budgets_kb,
            "cache_path": str(args.cache_path),
            "cache_go_eligible": go_ok,
            "cache_go_reason": go_reason,
            "frames_exists": args.frames_dir.is_dir(),
            "report_json": str(safe_report),
            "colab_target": {
                "session_name": target.session_name,
                "state": target.state,
                "allocated_gpu": target.allocated_gpu,
                "allocated_vram_mib": target.allocated_vram_mib,
                "live_a100_or_stronger": target.is_live_a100_or_stronger,
                "colab_config_path": str(target.colab_config_path),
            },
        }
        print(json.dumps(out, indent=2))
        return

    if args.local_fallback:
        run_res = run_local_fallback(
            cache_path=args.cache_path,
            frames_dir=args.frames_dir,
            backbones=backbones,
            seeds=seeds,
            latent_dim=args.latent_dim,
            epochs=args.epochs,
            jpeg_budgets_kb=jpeg_budgets_kb,
            staging_dir=safe_staging,
            prefer_gpu=not args.cpu_only,
        )
        exec_mode = "local_fallback"
        tar_info = None
        probe_res = None
    else:
        probe_res = colab_ops.probe_colab_session(target)
        if not probe_res.get("probe_ok"):
            raise RuntimeError(f"Colab session {target.session_name} failed live probe: {probe_res}")
        tar_path, tar_info = build_pareto_bundle(args.cache_path, args.frames_dir, safe_staging)
        try:
            run_res = run_on_colab_session(
                target=target,
                tar_path=tar_path,
                backbones=backbones,
                seeds=seeds,
                latent_dim=args.latent_dim,
                epochs=args.epochs,
                jpeg_budgets_kb=jpeg_budgets_kb,
                staging_dir=safe_staging,
                exec_timeout_s=args.exec_timeout_s,
            )
        finally:
            try:
                if tar_path.exists():
                    tar_path.unlink()
            except OSError:
                pass
        exec_mode = f"colab_a100:{target.session_name}"

    report = {
        "experiment": "phase1_pareto_frontier_and_alignment_ablation_a100",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "execution_mode": exec_mode,
        "cache_path": str(args.cache_path),
        "frames_dir": str(args.frames_dir),
        "cache_provenance": run_res.get("cache_provenance", ""),
        "go_eligible": True,
        "seeds": seeds,
        "latent_dim": int(args.latent_dim),
        "epochs": int(args.epochs),
        "jpeg_budgets_kb": jpeg_budgets_kb,
        "elapsed_sec": round(time.time() - t0, 2),
        "gpu_info": run_res.get("gpu_info"),
        "colab_probe": probe_res,
        "tarball_info": tar_info,
        "backbones": {b: run_res["backbones"][b] for b in backbones if b in run_res.get("backbones", {})},
    }

    safe_report.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = safe_report.with_suffix(safe_report.suffix + f".tmp.{os.getpid()}")
    tmp_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    os.replace(tmp_out, safe_report)

    compact = {
        "report_json": str(safe_report),
        "execution_mode": exec_mode,
        "elapsed_sec": report["elapsed_sec"],
        "gpu_info": report["gpu_info"],
        "backbones": {
            b: {
                "pareto_codecs": {
                    ck: {
                        "wire_kb_50reg": cv["wire_ledger"]["wire_kb_50reg"],
                        "code_kb_50reg": cv["wire_ledger"]["code_only_kb_50reg"],
                        "arm2_acc": cv["arm2_true_acc"]["mean"],
                        "delta_causal_pp": cv["delta_causal_pp"]["mean"],
                    }
                    for ck, cv in bv["pareto_frontier"]["codecs"].items()
                },
                "jpeg_rgb": {
                    jk: {"kb": jv["target_kb"], "measured_b": jv["mean_measured_frame_bytes"], "acc": jv["accuracy"]["mean"]}
                    for jk, jv in bv["pareto_frontier"]["jpeg_rgb_equal_fov"].items()
                },
                "ablation": {
                    ak: {
                        "uav_lwir_auc": av["uav_lwir_auc"]["mean"],
                        "stiffness_r2": av["stiffness_r2"]["mean"],
                        "mean_r2": av["mean_r2"]["mean"],
                        "g2_r5": av["gate2_90_120_r5"]["mean"],
                        "g3_dc_pp": av["gate3_delta_causal_pp"]["mean"],
                    }
                    for ak, av in bv["alignment_ablation"].items()
                },
            }
            for b, bv in report["backbones"].items()
        },
    }
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
