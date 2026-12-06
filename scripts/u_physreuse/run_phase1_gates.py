#!/usr/bin/env python3
"""Phase 1 End-to-End Diagnostic Runner for U-PhysReuse Go/No-Go Gates (1-3).

Runs:
1. BandwidthLedger & bit-exact PQ-8 / INT8 / Equal-Byte JPEG verification
2. Gate 1: Defeat Shallow Linear Illusion (Mid-layer FFM vs Shallow vs LFM vs Random vs Self-Stitch)
3. Gate 2: Extreme Cross-View (0-120 deg) & Altitude (25/40/55 m) LWIR->RGB Retrieval
4. Gate 3: Equal-Bandwidth vs Fused Local+JPEG (<=10 KB, <=7 KB) & 5-Arm Causal Audit across >=3 distinct seeds
5. Writes JSON report to /mnt/nas/zhiweiw/projects/embodied_sim/assets/u_physreuse/reports/

IMPORTANT:
- The built-in synthetic descriptor path is strictly `SMOKE_ONLY` and can NEVER issue a Phase 1 `GO`.
- Issuing a Phase 1 `GO` strictly requires a validated pre-extracted feature cache derived from
  independent sensor observations (`is_synthetic=False`, `independent_sensor_observations=True`,
  and non-synthetic `data_provenance`) with all 6 splits (`mid`/`shallow`/`random` x `train`/`eval`)
  and attached aerial `roi_crop` patches.
"""

from __future__ import annotations

import os

# Guardrail: prevent any writes to root partition /
os.environ["HF_HOME"] = "/mnt/nas/zhiweiw/scratch/hf_cache"
os.environ["TORCH_HOME"] = "/mnt/nas/zhiweiw/scratch/torch_cache"
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path("/mnt/nas/zhiweiw/projects/embodied_sim").resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from u_physreuse.alignment.ffm_pq8_aligner import (
    EqualByteJPEGBaseline,
    PHYS_SCHEMA_VERSION,
    PHYS_TARGET_NAMES,
    PHYS_TARGET_UNITS,
    StandardFeatureBatch,
    concat_feature_batches,
    select_safe_device,
    verify_bandwidth_envelope,
)
from u_physreuse.eval.go_no_go_gates import (
    align_batch_by_identity,
    evaluate_gate1_shallow_vs_midlayer,
    evaluate_gate2_crossview_retrieval,
    evaluate_gate3_causal_and_jpeg,
    verify_leak_free_split,
)

DEFAULT_REPORT_DIR = PROJECT_ROOT / "assets" / "u_physreuse" / "reports"
REQUIRED_CACHE_SPLITS: Tuple[str, ...] = (
    "mid_train",
    "mid_eval",
    "shallow_train",
    "shallow_eval",
    "random_train",
    "random_eval",
)

VALID_SENSOR_DOMAINS: Tuple[str, ...] = (
    "real_world_sensor",
    "sim_rendered_sensor",
    "random_mock",
)


def infer_sensor_domain(data_provenance: str, is_synthetic: bool, explicit_domain: Optional[str] = None) -> str:
    """Classify sensor domain explicitly so simulator-rendered pixels are never conflated with field captures."""
    if explicit_domain is not None and str(explicit_domain).strip() in VALID_SENSOR_DOMAINS:
        return str(explicit_domain).strip()
    if bool(is_synthetic):
        return "random_mock"
    prov_l = str(data_provenance).strip().lower()
    if any(tok in prov_l for tok in ("mujoco", "osmesa", "isaac", "blender", "chrono", "sim")):
        return "sim_rendered_sensor"
    if any(tok in prov_l for tok in ("agtcv", "ga3t", "m2p2", "go_great_outdoors", "tartandrive", "goose", "real_field")):
        return "real_world_sensor"
    return "sim_rendered_sensor"


# Ground-truth trap regimes aligned with configs/u_physreuse/scene_100x100_traps.yaml
TRAP_PROFILES: Tuple[Dict[str, Any], ...] = (
    # Trap 1: tall_grass
    {
        "semantic": "tall_grass",
        "hazard": 0,
        "mu": 0.72,
        "stiffness": 18.0,
        "moisture": 0.25,
        "slip_risk": 0.14,
        "thermal_delta_c": -0.6,
        "canopy_transmittance": 0.65,
        "rgb_base": (72, 118, 54),
    },
    {
        "semantic": "tall_grass",
        "hazard": 1,
        "mu": 0.65,
        "stiffness": 1800.0,
        "moisture": 0.15,
        "slip_risk": 0.84,
        "thermal_delta_c": 1.8,
        "canopy_transmittance": 0.18,
        "rgb_base": (74, 116, 56),  # Visually isomorphic to Zone A
    },
    # Trap 2: mud
    {
        "semantic": "mud",
        "hazard": 0,
        "mu": 0.78,
        "stiffness": 420.0,
        "moisture": 0.08,
        "slip_risk": 0.10,
        "thermal_delta_c": 3.8,
        "canopy_transmittance": 1.0,
        "rgb_base": (104, 78, 54),
    },
    {
        "semantic": "mud",
        "hazard": 1,
        "mu": 0.24,
        "stiffness": 45.0,
        "moisture": 0.85,
        "slip_risk": 0.92,
        "thermal_delta_c": -3.5,
        "canopy_transmittance": 1.0,
        "rgb_base": (101, 76, 52),  # Under canopy shadow RGB looks nearly identical
    },
    # Trap 3: gravel_slope
    {
        "semantic": "gravel_slope",
        "hazard": 0,
        "mu": 0.76,
        "stiffness": 850.0,
        "moisture": 0.05,
        "slip_risk": 0.16,
        "thermal_delta_c": 2.6,
        "canopy_transmittance": 0.95,
        "rgb_base": (122, 118, 112),
    },
    {
        "semantic": "gravel_slope",
        "hazard": 1,
        "mu": 0.26,
        "stiffness": 110.0,
        "moisture": 0.04,
        "slip_risk": 0.89,
        "thermal_delta_c": 4.8,
        "canopy_transmittance": 0.95,
        "rgb_base": (120, 117, 110),  # Visually isomorphic granular slope
    },
)


def _render_synthetic_roi_crop(
    rgb_base: Tuple[int, int, int],
    hazard: int,
    rng: np.random.Generator,
    size_hw: int = 64,
) -> np.ndarray:
    """Generate a synthetic aerial ROI crop where Zone A & Zone B are shadowed/visually isomorphic."""
    yy, xx = np.mgrid[0:size_hw, 0:size_hw].astype(np.float32) / float(size_hw)
    phase = rng.uniform(0.0, 2.0 * math.pi)
    shadow = 0.78 + 0.16 * np.sin(4.5 * xx + 3.2 * yy + phase)
    grain = rng.normal(0.0, 7.5, size=(size_hw, size_hw, 3)).astype(np.float32)

    img = np.zeros((size_hw, size_hw, 3), dtype=np.float32)
    for c in range(3):
        img[:, :, c] = float(rgb_base[c]) * shadow
    if hazard == 1:
        img[:, :, 0] += 1.5 * np.cos(14.0 * xx)
    img = np.clip(img + grain, 0.0, 255.0).astype(np.uint8)
    return img


def _crop_rgb_around_uv(
    image_rgb: np.ndarray,
    uv: Sequence[float],
    crop_size_hw: Tuple[int, int] = (64, 64),
) -> np.ndarray:
    """Extract a centered RGB crop of size (H, W, 3) uint8 around (u, v) pixel coordinates."""
    arr = np.asarray(image_rgb)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.ndim == 3 and arr.shape[2] > 3:
        arr = arr[:, :, :3]
    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating) and float(np.nanmax(arr)) <= 1.0:
            arr = np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8)
        else:
            arr = np.clip(arr, 0, 255).astype(np.uint8)

    img_h, img_w = arr.shape[0], arr.shape[1]
    ch, cw = int(crop_size_hw[0]), int(crop_size_hw[1])
    cu = int(round(float(uv[0])))
    cv = int(round(float(uv[1])))
    x0 = cu - cw // 2
    y0 = cv - ch // 2
    x1 = x0 + cw
    y1 = y0 + ch

    out = np.zeros((ch, cw, 3), dtype=np.uint8)
    src_x0 = max(0, x0)
    src_y0 = max(0, y0)
    src_x1 = min(img_w, x1)
    src_y1 = min(img_h, y1)
    if src_x1 > src_x0 and src_y1 > src_y0:
        dst_x0 = src_x0 - x0
        dst_y0 = src_y0 - y0
        out[dst_y0 : dst_y0 + (src_y1 - src_y0), dst_x0 : dst_x0 + (src_x1 - src_x0)] = arr[
            src_y0:src_y1, src_x0:src_x1
        ]
    return out


def _normalize_crops_to_uint8(crops_arr: np.ndarray) -> np.ndarray:
    """Normalize float [0, 1], uint16, or [0, 255] image crops safely into uint8 without zeroing [0, 1] floats."""
    arr = np.asarray(crops_arr)
    if arr.dtype == np.uint8:
        return arr
    if np.issubdtype(arr.dtype, np.floating):
        if not np.all(np.isfinite(arr)):
            raise ValueError("roi_crop contains non-finite float values")
        if arr.size > 0 and float(np.max(arr)) <= 1.0 and float(np.min(arr)) >= 0.0:
            return np.clip(np.rint(arr * 255.0), 0.0, 255.0).astype(np.uint8)
        return np.clip(np.rint(arr), 0.0, 255.0).astype(np.uint8)
    if np.issubdtype(arr.dtype, np.unsignedinteger):
        max_val = float(np.iinfo(arr.dtype).max)
        return np.clip(np.rint(arr.astype(np.float32) * (255.0 / max_val)), 0.0, 255.0).astype(np.uint8)
    return np.clip(arr, 0, 255).astype(np.uint8)


def _infer_aerial_sender_mask(batch_dict: Dict[str, Any], n: int, sender_modality: Optional[str]) -> np.ndarray:
    """Identify aerial sender rows so receiver rows are never forced to open aerial image paths.

    Returns all-True only when `modality` is absent; when `modality` is explicitly present,
    non-aerial/UGV-only batches return all-False rather than materializing aerial crops on UGV rows.
    """
    raw_mod = batch_dict.get("modality", None)
    if raw_mod is None:
        return np.ones(n, dtype=np.bool_)
    if isinstance(raw_mod, str) or (np.asarray(raw_mod).ndim == 0):
        mod_val = str(raw_mod) if isinstance(raw_mod, str) else str(np.asarray(raw_mod).item())
        mod_arr = np.array([mod_val] * n, dtype=str)
    else:
        mod_arr = np.asarray(raw_mod).astype(str).reshape(-1)
        if mod_arr.shape[0] == 1 and n > 1:
            mod_arr = np.array([str(mod_arr[0])] * n, dtype=str)
    if mod_arr.shape[0] != n:
        raise ValueError(f"modality length {mod_arr.shape[0]} != N={n}")

    if sender_modality is not None and np.any(mod_arr == sender_modality):
        return (mod_arr == sender_modality).astype(np.bool_)
    return np.isin(mod_arr, ["uav_lwir", "uav_rgb"]).astype(np.bool_)


def attach_aerial_roi_crops(
    batch_dict: Dict[str, Any],
    roi_crops: Optional[np.ndarray] = None,
    crop_size_hw: Tuple[int, int] = (64, 64),
    sender_modality: Optional[str] = "uav_lwir",
) -> Dict[str, Any]:
    """Attach and validate aerial RGB `roi_crop` (N, H, W, 3) uint8 + `roi_crop_valid_mask` on a batch dict.

    Supports:
    - Direct `roi_crops` array argument or existing `batch_dict["roi_crop"]` (scaling [0, 1] floats by 255)
    - Materializing from `roi_crop_path` strictly on aerial sender rows (receiver rows marked invalid)
    - Materializing from full-frame `uav_rgb_path` + required `uav_rgb_uv` strictly on aerial sender rows
      (never substituting frame center when UV is missing/invalid/out-of-bounds)
    """
    out = dict(batch_dict)
    n = int(np.asarray(out["region_feat"]).shape[0])
    ch, cw = int(crop_size_hw[0]), int(crop_size_hw[1])
    sender_mask = _infer_aerial_sender_mask(out, n, sender_modality=sender_modality)
    valid_mask: Optional[np.ndarray] = None

    if roi_crops is not None:
        crops_arr = np.asarray(roi_crops)
    elif "roi_crop" in out and out["roi_crop"] is not None:
        crops_arr = np.asarray(out["roi_crop"])
        if "roi_crop_valid_mask" in out and out["roi_crop_valid_mask"] is not None:
            valid_mask = np.asarray(out["roi_crop_valid_mask"], dtype=np.bool_).reshape(-1)
            if valid_mask.shape[0] != n:
                raise ValueError(f"roi_crop_valid_mask length {valid_mask.shape[0]} != N={n}")
    elif "roi_crop_path" in out and out["roi_crop_path"] is not None:
        paths = np.asarray(out["roi_crop_path"], dtype=object).reshape(-1)
        if len(paths) != n:
            raise ValueError(f"roi_crop_path length {len(paths)} != N={n}")
        crops_arr = np.zeros((n, ch, cw, 3), dtype=np.uint8)
        valid_mask = np.zeros(n, dtype=np.bool_)
        for idx in range(n):
            if not sender_mask[idx]:
                continue
            raw_p = paths[idx]
            p_str = "" if raw_p is None else str(raw_p).strip()
            if not p_str or p_str.lower() in ("none", "nan"):
                continue
            p = Path(p_str)
            if not p.is_file():
                raise FileNotFoundError(f"Missing aerial roi_crop_path at sender row {idx}: {p}")
            with Image.open(p) as im:
                im_rgb = im.convert("RGB").resize((cw, ch), Image.Resampling.BILINEAR)
                crops_arr[idx] = np.asarray(im_rgb, dtype=np.uint8)
                valid_mask[idx] = True
    elif "uav_rgb_path" in out and out["uav_rgb_path"] is not None:
        paths = np.asarray(out["uav_rgb_path"], dtype=object).reshape(-1)
        if len(paths) != n:
            raise ValueError(f"uav_rgb_path length {len(paths)} != N={n}")
        raw_uvs = out.get("uav_rgb_uv", None)
        if raw_uvs is None:
            raise ValueError(
                "Materializing aerial roi_crop from 'uav_rgb_path' strictly requires 'uav_rgb_uv' pixel coordinates "
                "(frame-center fallback is forbidden)"
            )
        uvs = np.asarray(raw_uvs, dtype=np.float32)
        if uvs.shape != (n, 2):
            raise ValueError(f"uav_rgb_uv must have shape ({n}, 2), got {uvs.shape}")

        img_cache: Dict[str, np.ndarray] = {}
        crops_arr = np.zeros((n, ch, cw, 3), dtype=np.uint8)
        valid_mask = np.zeros(n, dtype=np.bool_)
        for idx in range(n):
            if not sender_mask[idx]:
                continue
            raw_p = paths[idx]
            p_str = "" if raw_p is None else str(raw_p).strip()
            if not p_str or p_str.lower() in ("none", "nan"):
                continue
            if p_str not in img_cache:
                p = Path(p_str)
                if not p.is_file():
                    raise FileNotFoundError(f"Missing aerial uav_rgb_path at sender row {idx}: {p}")
                with Image.open(p) as im:
                    img_cache[p_str] = np.asarray(im.convert("RGB"), dtype=np.uint8)
            full_img = img_cache[p_str]
            u, v = float(uvs[idx, 0]), float(uvs[idx, 1])
            img_h, img_w = full_img.shape[0], full_img.shape[1]
            if not (math.isfinite(u) and math.isfinite(v) and 0.0 <= u < float(img_w) and 0.0 <= v < float(img_h)):
                # Invalid / out-of-bounds UV: mark invalid without fabricating center pixels
                valid_mask[idx] = False
                continue
            crops_arr[idx] = _crop_rgb_around_uv(full_img, (u, v), crop_size_hw=(ch, cw))
            valid_mask[idx] = True
    else:
        raise ValueError(
            "Batch is missing 'roi_crop' (and no 'roi_crop_path' or 'uav_rgb_path' fallback) "
            "required for Gate 3 equal-byte JPEG evaluation; attach aerial RGB crops during cache construction"
        )

    if crops_arr.ndim not in (3, 4) or crops_arr.shape[0] != n:
        raise ValueError(f"Invalid roi_crop shape {crops_arr.shape}; expected ({n}, H, W, 3) or ({n}, H, W)")
    if crops_arr.shape[1] < 8 or crops_arr.shape[2] < 8:
        raise ValueError(f"roi_crop spatial size too small: {crops_arr.shape[1:3]}")
    if crops_arr.ndim == 3:
        crops_arr = np.stack([crops_arr, crops_arr, crops_arr], axis=-1)
    if crops_arr.shape[3] != 3:
        raise ValueError(f"roi_crop must have 3 RGB channels, got shape {crops_arr.shape}")

    out["roi_crop"] = _normalize_crops_to_uint8(crops_arr)
    if valid_mask is not None:
        out["roi_crop_valid_mask"] = valid_mask
    return out


def build_phase1_cache_bundle(
    mid_train: Dict[str, Any],
    mid_eval: Dict[str, Any],
    shallow_train: Dict[str, Any],
    shallow_eval: Dict[str, Any],
    random_train: Dict[str, Any],
    random_eval: Dict[str, Any],
    modality_dims: Dict[str, int],
    data_provenance: str,
    independent_sensor_observations: bool,
    is_synthetic: bool = False,
    sensor_domain: Optional[str] = None,
    is_real_world_field_data: Optional[bool] = None,
    crop_size_hw: Tuple[int, int] = (64, 64),
    sender_modality: Optional[str] = "uav_lwir",
) -> Dict[str, Any]:
    """Construct and validate a complete Phase 1 cache bundle with attached aerial ROI crops."""
    if not isinstance(independent_sensor_observations, (bool, np.bool_)):
        raise TypeError("independent_sensor_observations must be a bool")
    if not isinstance(is_synthetic, (bool, np.bool_)):
        raise TypeError("is_synthetic must be a bool")
    resolved_domain = infer_sensor_domain(data_provenance, bool(is_synthetic), sensor_domain)
    if resolved_domain not in VALID_SENSOR_DOMAINS:
        raise ValueError(f"sensor_domain must be one of {VALID_SENSOR_DOMAINS}, got {resolved_domain!r}")
    resolved_real_field = (
        bool(is_real_world_field_data)
        if is_real_world_field_data is not None
        else (resolved_domain == "real_world_sensor")
    )

    mid_tr_with_crops = attach_aerial_roi_crops(
        mid_train, crop_size_hw=crop_size_hw, sender_modality=sender_modality
    )
    mid_ev_with_crops = attach_aerial_roi_crops(
        mid_eval, crop_size_hw=crop_size_hw, sender_modality=sender_modality
    )

    raw_bundle: Dict[str, Any] = {
        "mid_train": mid_tr_with_crops,
        "mid_eval": mid_ev_with_crops,
        "shallow_train": dict(shallow_train),
        "shallow_eval": dict(shallow_eval),
        "random_train": dict(random_train),
        "random_eval": dict(random_eval),
        "modality_dims": {str(k): int(v) for k, v in modality_dims.items()},
        "data_provenance": str(data_provenance),
        "independent_sensor_observations": bool(independent_sensor_observations),
        "is_synthetic": bool(is_synthetic),
        "sensor_domain": resolved_domain,
        "is_real_world_field_data": resolved_real_field,
    }
    return _validate_loaded_bundle(raw_bundle, sender_modality=sender_modality)


def save_cache_bundle(bundle: Dict[str, Any], cache_path: Path) -> Path:
    """Persist a validated Phase 1 cache bundle to `.pt` or `.npz`."""
    payload: Dict[str, Any] = {}
    for split_name in REQUIRED_CACHE_SPLITS:
        val = bundle[split_name]
        payload[split_name] = val.to_dict() if isinstance(val, StandardFeatureBatch) else dict(val)
    payload["modality_dims"] = {str(k): int(v) for k, v in bundle["modality_dims"].items()}
    payload["data_provenance"] = bundle.get("data_provenance", "")
    payload["independent_sensor_observations"] = bundle.get("independent_sensor_observations", False)
    payload["is_synthetic"] = bundle.get("is_synthetic", True)
    payload["sensor_domain"] = bundle.get(
        "sensor_domain",
        infer_sensor_domain(payload["data_provenance"], bool(payload["is_synthetic"])),
    )
    payload["is_real_world_field_data"] = bool(
        bundle.get("is_real_world_field_data", payload["sensor_domain"] == "real_world_sensor")
    )

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.suffix == ".pt":
        torch.save(payload, cache_path)
    elif cache_path.suffix == ".npz":
        np.savez(cache_path, **{k: np.array(v, dtype=object) if isinstance(v, dict) else v for k, v in payload.items()})
    else:
        raise ValueError(f"Unsupported cache format: {cache_path}")
    return cache_path


def generate_synthetic_cross_umwelt_dataset(
    seed: int = 0,
    num_train_runs: int = 8,
    num_eval_runs: int = 6,
    patches_per_run: int = 48,
    dim_lwir: int = 384,
    dim_ugv: int = 512,
    dim_shallow: int = 128,
) -> Dict[str, Any]:
    """Generate a strictly SMOKE_ONLY leak-free synthetic cross-view bundle (cannot issue Phase 1 GO)."""
    rng = np.random.default_rng(seed)
    max_dim = max(dim_lwir, dim_ugv)

    w_lwir_phys = rng.normal(0.0, 1.0, size=(6, dim_lwir)).astype(np.float32) / math.sqrt(6.0)
    w_lwir_sem = rng.normal(0.0, 0.45, size=(3, dim_lwir)).astype(np.float32) / math.sqrt(3.0)
    w_ugv_phys = rng.normal(0.0, 1.0, size=(6, dim_ugv)).astype(np.float32) / math.sqrt(6.0)
    w_ugv_sem = rng.normal(0.0, 1.25, size=(3, dim_ugv)).astype(np.float32) / math.sqrt(3.0)
    w_ugv_nuisance = rng.normal(0.0, 1.10, size=(12, dim_ugv)).astype(np.float32) / math.sqrt(12.0)

    w_sh_sem = rng.normal(0.0, 1.0, size=(3, dim_shallow)).astype(np.float32) / math.sqrt(3.0)
    w_sh_view = rng.normal(0.0, 1.0, size=(6, dim_shallow)).astype(np.float32) / math.sqrt(6.0)
    w_rand_proj = rng.normal(0.0, 1.0, size=(24, dim_shallow)).astype(np.float32) / math.sqrt(24.0)

    sem_to_idx = {"tall_grass": 0, "mud": 1, "gravel_slope": 2}
    angle_choices = [
        (0.0, 30.0),
        (30.0, 60.0),
        (60.0, 90.0),
        (90.0, 120.0),
    ]
    alt_choices = [25.0, 40.0, 55.0]

    def _build_split(site_names: Sequence[str], run_names: Sequence[str]) -> Tuple[
        StandardFeatureBatch, StandardFeatureBatch, StandardFeatureBatch
    ]:
        mid_feats, sh_feats, rand_feats = [], [], []
        anchors, radii, mods, sems, targets, valid_masks = [], [], [], [], [], []
        angles, alts, runs, sites, pair_ids, sample_ids, hazards, crops = [], [], [], [], [], [], [], []

        for r_idx, run_id in enumerate(run_names):
            site_id = site_names[r_idx % len(site_names)]
            for p_idx in range(patches_per_run):
                prof = TRAP_PROFILES[(p_idx + r_idx) % len(TRAP_PROFILES)]
                sem = prof["semantic"]
                haz = int(prof["hazard"])
                sem_oh = np.zeros(3, dtype=np.float32)
                sem_oh[sem_to_idx[sem]] = 1.0

                # Continuous latent physics in raw physical units [mu, stiffness_N_m, moisture, slip_risk]
                mu = float(np.clip(prof["mu"] + rng.normal(0.0, 0.03), 0.05, 0.98))
                stiff_raw = float(np.clip(prof["stiffness"] * rng.uniform(0.85, 1.15), 5.0, 2500.0))
                stiff_log = float(np.log10(stiff_raw) / 3.5)
                moist = float(np.clip(prof["moisture"] + rng.normal(0.0, 0.03), 0.01, 0.99))
                slip = float(np.clip(prof["slip_risk"] + rng.normal(0.0, 0.04), 0.01, 0.99))
                therm = float(prof["thermal_delta_c"] + rng.normal(0.0, 0.25)) / 5.0
                trans = float(np.clip(prof["canopy_transmittance"] + rng.normal(0.0, 0.04), 0.05, 1.0))

                phys_vec = np.array([mu, stiff_log, moist, slip, therm, trans], dtype=np.float32)
                target_4d = np.array([mu, stiff_raw, moist, slip], dtype=np.float32)
                valid_4d = np.array([True, True, True, True], dtype=np.bool_)

                base_x = 8.0 + (p_idx // 2) * 3.5 + rng.uniform(-0.8, 0.8)
                base_y = (-3.5 if haz == 0 else 3.5) + rng.uniform(-1.1, 1.1)
                base_z = 0.35 if sem == "tall_grass" else (0.25 * (p_idx % 3) if sem == "gravel_slope" else 0.0)
                anchor_true = np.array([base_x, base_y, base_z], dtype=np.float32)
                # Canonical anchor radius (2-5 m)
                rad = float(rng.uniform(2.0, 5.0))

                a_lo, a_hi = angle_choices[p_idx % len(angle_choices)]
                uav_angle = float(rng.uniform(a_lo, a_hi))
                uav_alt = float(alt_choices[(p_idx // len(angle_choices)) % len(alt_choices)])
                patch_pair_id = f"{site_id}__{run_id}__p{p_idx:03d}"

                crop_rgb = _render_synthetic_roi_crop(prof["rgb_base"], haz, rng, size_hw=64)

                # Modality 1: UAV LWIR (synthetic smoke-only descriptor)
                uav_phys_nl = np.tanh(phys_vec) + 0.35 * np.sin(1.7 * phys_vec)
                lwir_raw = (
                    0.90 * (uav_phys_nl @ w_lwir_phys)
                    + sem_oh @ w_lwir_sem
                    + rng.normal(0.0, 0.55, size=dim_lwir).astype(np.float32)
                )
                lwir_pad = np.zeros(max_dim, dtype=np.float32)
                lwir_pad[:dim_lwir] = lwir_raw

                # Modality 2: UGV RGB (synthetic smoke-only descriptor)
                ugv_phys_signal = np.array(
                    [0.22 * mu, 0.12 * stiff_log, 0.05 * moist, 0.14 * slip, 0.04 * therm, 0.18 * trans],
                    dtype=np.float32,
                )
                lighting_nuisance = rng.normal(0.0, 1.0, size=12).astype(np.float32)
                ugv_raw = (
                    0.28 * (np.tanh(ugv_phys_signal) @ w_ugv_phys)
                    + sem_oh @ w_ugv_sem
                    + lighting_nuisance @ w_ugv_nuisance
                    + rng.normal(0.0, 0.90, size=dim_ugv).astype(np.float32)
                )
                ugv_pad = np.zeros(max_dim, dtype=np.float32)
                ugv_pad[:dim_ugv] = ugv_raw

                # Shallow (0%-25%) features
                rad_ang = math.radians(uav_angle)
                alt_scale = 40.0 / uav_alt
                view_vec_uav = np.array(
                    [
                        math.cos(rad_ang),
                        math.sin(rad_ang),
                        alt_scale,
                        math.cos(2.0 * rad_ang),
                        0.10 * mu,
                        0.05 * moist,
                    ],
                    dtype=np.float32,
                )
                view_vec_ugv = np.array([1.0, 0.0, 1.5, 1.0, 0.10 * mu, 0.05 * moist], dtype=np.float32)

                sh_uav = (
                    1.2 * (sem_oh @ w_sh_sem)
                    + 1.35 * (view_vec_uav @ w_sh_view)
                    + rng.normal(0.0, 0.30, size=dim_shallow).astype(np.float32)
                )
                sh_ugv = (
                    1.2 * (sem_oh @ w_sh_sem)
                    + 1.35 * (view_vec_ugv @ w_sh_view)
                    + rng.normal(0.0, 0.30, size=dim_shallow).astype(np.float32)
                )

                # Untrained random encoder
                crop_flat = (
                    crop_rgb.reshape(4, 16, 4, 16, 3).mean(axis=(1, 3)).reshape(-1)[:24].astype(np.float32) / 255.0
                )
                if crop_flat.shape[0] < 24:
                    crop_flat = np.pad(crop_flat, (0, 24 - crop_flat.shape[0]))
                rand_feat_uav = np.tanh(crop_flat @ w_rand_proj + rng.normal(0.0, 0.15, size=dim_shallow)).astype(np.float32)
                rand_feat_ugv = np.tanh(crop_flat @ w_rand_proj + rng.normal(0.0, 0.15, size=dim_shallow)).astype(np.float32)

                uav_anchor = anchor_true + rng.normal(0.0, 0.35, size=3).astype(np.float32)
                ugv_anchor = anchor_true + rng.normal(0.0, 0.20, size=3).astype(np.float32)

                # Append UAV LWIR sample
                mid_feats.append(lwir_pad)
                sh_feats.append(sh_uav)
                rand_feats.append(rand_feat_uav)
                anchors.append(uav_anchor)
                radii.append(rad)
                mods.append("uav_lwir")
                sems.append(sem)
                targets.append(target_4d)
                valid_masks.append(valid_4d)
                angles.append(uav_angle)
                alts.append(uav_alt)
                runs.append(run_id)
                sites.append(site_id)
                pair_ids.append(patch_pair_id)
                sample_ids.append(f"{patch_pair_id}::uav_lwir")
                hazards.append(haz)
                crops.append(crop_rgb)

                # Append UGV RGB sample
                mid_feats.append(ugv_pad)
                sh_feats.append(sh_ugv)
                rand_feats.append(rand_feat_ugv)
                anchors.append(ugv_anchor)
                radii.append(rad)
                mods.append("ugv_rgb")
                sems.append(sem)
                targets.append(target_4d)
                valid_masks.append(valid_4d)
                angles.append(0.0)
                alts.append(1.0)
                runs.append(run_id)
                sites.append(site_id)
                pair_ids.append(patch_pair_id)
                sample_ids.append(f"{patch_pair_id}::ugv_rgb")
                hazards.append(haz)
                crops.append(crop_rgb)

        common = {
            "anchor_xyz": np.stack(anchors, axis=0),
            "anchor_radius": np.asarray(radii, dtype=np.float32),
            "modality": np.asarray(mods, dtype=str),
            "oracle_semantic": np.asarray(sems, dtype=str),
            "latent_phys_targets": np.stack(targets, axis=0),
            "latent_phys_valid_mask": np.stack(valid_masks, axis=0),
            "phys_target_names": list(PHYS_TARGET_NAMES),
            "phys_target_units": dict(PHYS_TARGET_UNITS),
            "phys_schema_version": PHYS_SCHEMA_VERSION,
            "view_angle_deg": np.asarray(angles, dtype=np.float32),
            "altitude_m": np.asarray(alts, dtype=np.float32),
            "run_id": np.asarray(runs, dtype=str),
            "site_id": np.asarray(sites, dtype=str),
            "patch_pair_id": np.asarray(pair_ids, dtype=str),
            "sample_id": np.asarray(sample_ids, dtype=str),
            "hazard_label": np.asarray(hazards, dtype=np.int64),
            "roi_crop": np.stack(crops, axis=0),
        }
        b_mid = StandardFeatureBatch.from_dict({**common, "region_feat": np.stack(mid_feats, axis=0)})
        b_sh = StandardFeatureBatch.from_dict({**common, "region_feat": np.stack(sh_feats, axis=0)})
        b_rnd = StandardFeatureBatch.from_dict({**common, "region_feat": np.stack(rand_feats, axis=0)})
        return b_mid, b_sh, b_rnd

    train_sites = ["site_forest_alpha", "site_meadow_beta"]
    eval_sites = ["site_quarry_gamma", "site_marsh_delta"]
    train_runs = [f"run_tr_{i:02d}" for i in range(num_train_runs)]
    eval_runs = [f"run_ev_{i:02d}" for i in range(num_eval_runs)]

    mid_tr, sh_tr, rnd_tr = _build_split(train_sites, train_runs)
    mid_ev, sh_ev, rnd_ev = _build_split(eval_sites, eval_runs)
    return {
        "mid_train": mid_tr,
        "mid_eval": mid_ev,
        "shallow_train": sh_tr,
        "shallow_eval": sh_ev,
        "random_train": rnd_tr,
        "random_eval": rnd_ev,
        "modality_dims": {"uav_lwir": dim_lwir, "ugv_rgb": dim_ugv},
        "data_provenance": "synthetic_smoke_only_direct_projection",
        "independent_sensor_observations": False,
        "is_synthetic": True,
        "sensor_domain": "random_mock",
        "is_real_world_field_data": False,
    }


def _unwrap_npz_value(val: Any) -> Any:
    """Recursively unwrap 0-D object numpy arrays produced when loading nested dicts from `.npz`."""
    while isinstance(val, np.ndarray) and val.ndim == 0 and val.dtype == object:
        val = val.item()
    if isinstance(val, dict):
        return {k: _unwrap_npz_value(v) for k, v in val.items()}
    if isinstance(val, np.ndarray) and val.ndim == 0 and val.dtype.kind in ("b", "i", "u", "f", "U", "S"):
        return val.item()
    return val


def _validate_modality_dims(
    raw_modality_dims: Any,
    mid_train: StandardFeatureBatch,
    mid_eval: StandardFeatureBatch,
) -> Dict[str, int]:
    """Validate unwrapped modality_dims dict against present modalities and feature dimensions."""
    unwrapped = _unwrap_npz_value(raw_modality_dims)
    if not isinstance(unwrapped, dict) or not unwrapped:
        raise ValueError(f"modality_dims must be a non-empty dict, got {type(unwrapped).__name__}")
    modality_dims: Dict[str, int] = {}
    for k, v in unwrapped.items():
        dim = int(v)
        if dim <= 0:
            raise ValueError(f"modality_dims['{k}'] must be > 0, got {dim}")
        modality_dims[str(k)] = dim

    for split_name, batch in (("mid_train", mid_train), ("mid_eval", mid_eval)):
        for mod in sorted(set(batch.modality.tolist())):
            if mod not in modality_dims:
                raise KeyError(f"Modality '{mod}' in {split_name} missing from modality_dims {list(modality_dims.keys())}")
            if modality_dims[mod] > batch.feat_dim:
                raise ValueError(
                    f"modality_dims['{mod}']={modality_dims[mod]} exceeds {split_name}.feat_dim={batch.feat_dim}"
                )
    return modality_dims


def _validate_loaded_bundle(
    raw: Dict[str, Any],
    sender_modality: Optional[str] = "uav_lwir",
) -> Dict[str, Any]:
    """Unwrap, validate, and identity-verify a loaded Phase 1 cache bundle."""
    missing_keys = [k for k in (*REQUIRED_CACHE_SPLITS, "modality_dims") if k not in raw]
    if missing_keys:
        raise KeyError(
            f"Phase 1 cache is missing required keys {missing_keys}; "
            f"all 6 splits {REQUIRED_CACHE_SPLITS} and 'modality_dims' are strictly required"
        )

    unwrapped_splits: Dict[str, Dict[str, Any]] = {}
    for split_name in REQUIRED_CACHE_SPLITS:
        val = _unwrap_npz_value(raw[split_name])
        if isinstance(val, StandardFeatureBatch):
            val = val.to_dict()
        if not isinstance(val, dict):
            raise TypeError(
                f"Cache split '{split_name}' must unwrap to a dict, got {type(val).__name__}"
            )
        unwrapped_splits[split_name] = val

    # P0 #6 + P1 #11/#12/#13: Materialize & validate aerial RGB roi_crop strictly on sender rows
    unwrapped_splits["mid_train"] = attach_aerial_roi_crops(
        unwrapped_splits["mid_train"], sender_modality=sender_modality
    )
    unwrapped_splits["mid_eval"] = attach_aerial_roi_crops(
        unwrapped_splits["mid_eval"], sender_modality=sender_modality
    )

    batches: Dict[str, StandardFeatureBatch] = {
        split_name: StandardFeatureBatch.from_dict(unwrapped_splits[split_name])
        for split_name in REQUIRED_CACHE_SPLITS
    }
    modality_dims = _validate_modality_dims(
        raw["modality_dims"], batches["mid_train"], batches["mid_eval"]
    )

    # P1 #12: Verify exact sample-identity + GT parity across mid / shallow / random splits
    batches["shallow_train"] = align_batch_by_identity(
        batches["mid_train"], batches["shallow_train"], target_name="shallow_train"
    )
    batches["random_train"] = align_batch_by_identity(
        batches["mid_train"], batches["random_train"], target_name="random_train"
    )
    batches["shallow_eval"] = align_batch_by_identity(
        batches["mid_eval"], batches["shallow_eval"], target_name="shallow_eval"
    )
    batches["random_eval"] = align_batch_by_identity(
        batches["mid_eval"], batches["random_eval"], target_name="random_eval"
    )

    # Guard against accidentally aliasing mid-layer features under baseline names
    for base_name in ("shallow", "random"):
        for part in ("train", "eval"):
            mid_b = batches[f"mid_{part}"]
            base_b = batches[f"{base_name}_{part}"]
            if (
                base_b.region_feat.shape == mid_b.region_feat.shape
                and np.array_equal(base_b.region_feat, mid_b.region_feat)
            ):
                raise ValueError(
                    f"Baseline split '{base_name}_{part}' has identical region_feat to 'mid_{part}'; "
                    "reusing mid-layer features as shallow/random baseline is forbidden"
                )

    # Verify leak-free splits within each representation AND across pooled {mid,shallow,random} train vs eval
    verify_leak_free_split(batches["mid_train"], batches["mid_eval"])
    verify_leak_free_split(batches["shallow_train"], batches["shallow_eval"])
    verify_leak_free_split(batches["random_train"], batches["random_eval"])
    pooled_train = concat_feature_batches([batches["mid_train"], batches["shallow_train"], batches["random_train"]])
    pooled_eval = concat_feature_batches([batches["mid_eval"], batches["shallow_eval"], batches["random_eval"]])
    verify_leak_free_split(pooled_train, pooled_eval)

    # Preserve raw unwrapped provenance types (never coerce non-bool strings via bool())
    raw_prov = _unwrap_npz_value(raw.get("data_provenance", ""))
    raw_indep = _unwrap_npz_value(raw.get("independent_sensor_observations", False))
    raw_synth = _unwrap_npz_value(raw.get("is_synthetic", True))
    raw_domain = _unwrap_npz_value(raw.get("sensor_domain", None))
    resolved_domain = infer_sensor_domain(
        str(raw_prov) if isinstance(raw_prov, str) else "",
        bool(raw_synth) if isinstance(raw_synth, (bool, np.bool_)) else True,
        str(raw_domain) if isinstance(raw_domain, str) else None,
    )
    raw_real_field = _unwrap_npz_value(raw.get("is_real_world_field_data", None))
    resolved_real_field = (
        bool(raw_real_field)
        if isinstance(raw_real_field, (bool, np.bool_))
        else (resolved_domain == "real_world_sensor")
    )

    if resolved_domain == "random_mock" or (isinstance(raw_synth, (bool, np.bool_)) and raw_synth):
        if resolved_domain != "random_mock" or resolved_real_field:
            raise ValueError("Mock bundles must use sensor_domain='random_mock' and is_real_world_field_data=False")
        if isinstance(raw_indep, (bool, np.bool_)) and raw_indep:
            raise ValueError("Mock bundles cannot claim independent sensor observations")
    if resolved_real_field != (resolved_domain == "real_world_sensor"):
        raise ValueError("is_real_world_field_data must agree with sensor_domain")

    return {
        **batches,
        "modality_dims": modality_dims,
        "data_provenance": raw_prov,
        "independent_sensor_observations": raw_indep,
        "is_synthetic": raw_synth,
        "sensor_domain": resolved_domain,
        "is_real_world_field_data": resolved_real_field,
    }


def _load_cache_bundle(
    cache_path: Path,
    sender_modality: Optional[str] = "uav_lwir",
) -> Dict[str, Any]:
    """Load and strictly validate a pre-extracted feature cache (`.pt` or `.npz`)."""
    if not cache_path.is_file():
        raise FileNotFoundError(f"Cache file not found: {cache_path}")
    if cache_path.suffix == ".pt":
        raw = torch.load(cache_path, map_location="cpu", weights_only=False)
        if not isinstance(raw, dict):
            raise TypeError(f"Expected dict inside .pt cache {cache_path}, got {type(raw).__name__}")
    elif cache_path.suffix == ".npz":
        with np.load(cache_path, allow_pickle=True) as npz:
            raw = {k: npz[k] for k in npz.files}
    else:
        raise ValueError(f"Unsupported cache format: {cache_path}")

    return _validate_loaded_bundle(raw, sender_modality=sender_modality)


def _is_go_eligible_bundle(bundle: Dict[str, Any], from_cache_path: bool) -> Tuple[bool, str]:
    """Determine whether a bundle is eligible to issue a Phase 1 GO decision (strict bool checks)."""
    if not from_cache_path:
        return (
            False,
            "Built-in synthetic descriptor generator is restricted to SMOKE_ONLY; "
            "independent sensor observations cache required to issue Phase 1 GO.",
        )
    if bundle["sensor_domain"] == "random_mock":
        return False, "Mock bundles are restricted to SMOKE_ONLY."
    raw_synth = bundle.get("is_synthetic", True)
    if not (isinstance(raw_synth, (bool, np.bool_)) and bool(raw_synth) is False):
        return (
            False,
            f"Cache is_synthetic={raw_synth!r} is not strictly False (SMOKE_ONLY); "
            "independent sensor observations required for Phase 1 GO.",
        )
    raw_indep = bundle.get("independent_sensor_observations", False)
    if not (isinstance(raw_indep, (bool, np.bool_)) and bool(raw_indep) is True):
        return (
            False,
            f"Cache independent_sensor_observations={raw_indep!r} is not strictly True (SMOKE_ONLY); "
            "cannot issue Phase 1 GO.",
        )
    raw_prov = bundle.get("data_provenance", "")
    if not isinstance(raw_prov, str):
        return (
            False,
            f"Cache data_provenance={raw_prov!r} is not a valid string (SMOKE_ONLY); cannot issue Phase 1 GO.",
        )
    prov = raw_prov.strip()
    if not prov or ("synthetic" in prov.lower()):
        return (
            False,
            f"Cache data_provenance='{prov}' is empty or synthetic (SMOKE_ONLY); "
            "independent sensor observations required for Phase 1 GO.",
        )
    s_dom = bundle.get("sensor_domain", infer_sensor_domain(prov, False))
    real_flag = bool(bundle.get("is_real_world_field_data", s_dom == "real_world_sensor"))
    return (
        True,
        f"Verified sensor cache provenance: {prov} (sensor_domain={s_dom}, is_real_world_field_data={real_flag})",
    )


def run_phase1_diagnostics(
    seeds: Sequence[int] = (0, 1, 2),
    latent_dim: int = 96,
    epochs: int = 60,
    output_dir: Path = DEFAULT_REPORT_DIR,
    cache_path: Optional[Path] = None,
    prefer_gpu: bool = False,
    sender_modality: str = "uav_lwir",
    receiver_modality: str = "ugv_rgb",
) -> Dict[str, Any]:
    """Execute complete Phase 1 Go/No-Go diagnostics and persist JSON report."""
    seed_list = [int(s) for s in seeds]
    if len(set(seed_list)) != len(seed_list):
        raise ValueError(f"Phase 1 diagnostics require distinct seeds, got {seed_list}")
    if len(seed_list) < 3:
        raise ValueError(f"Phase 1 diagnostics require >= 3 distinct seeds, got {len(seed_list)}")

    if str(sender_modality).strip() == str(receiver_modality).strip():
        raise ValueError(
            f"Phase 1 cross-modal diagnostics require distinct sender_modality and receiver_modality, got '{sender_modality}'"
        )

    t0 = time.time()
    device = select_safe_device(prefer_gpu=prefer_gpu)

    if cache_path is not None:
        bundle = _load_cache_bundle(cache_path, sender_modality=sender_modality)
        data_source = f"cache:{cache_path}"
        from_cache = True
    else:
        bundle = generate_synthetic_cross_umwelt_dataset(seed=seed_list[0])
        data_source = "synthetic_smoke_only"
        from_cache = False

    go_eligible, go_reason = _is_go_eligible_bundle(bundle, from_cache_path=from_cache)

    mid_tr = bundle["mid_train"]
    mid_ev = bundle["mid_eval"]
    sh_tr = bundle["shallow_train"]
    sh_ev = bundle["shallow_eval"]
    rnd_tr = bundle["random_train"]
    rnd_ev = bundle["random_eval"]
    modality_dims = bundle["modality_dims"]

    # Upfront ROI crop validation on sender modality before running any gate
    if "roi_crop" not in mid_tr.extras or "roi_crop" not in mid_ev.extras:
        raise ValueError("Validated bundle is missing 'roi_crop' in mid_train or mid_eval")
    sender_ev_mask = mid_ev.modality == sender_modality
    if not np.any(sender_ev_mask):
        raise ValueError(f"No eval samples found for sender_modality='{sender_modality}'")
    if "roi_crop_valid_mask" in mid_ev.extras:
        crop_valid_ev = np.asarray(mid_ev.extras["roi_crop_valid_mask"], dtype=np.bool_)
        if not np.all(crop_valid_ev[sender_ev_mask]):
            raise ValueError(f"Eval sender_modality='{sender_modality}' contains invalid/missing roi_crop entries")
    sender_ev_idx = int(np.where(sender_ev_mask)[0][0])

    leak_audit = verify_leak_free_split(mid_tr, mid_ev)
    bw_audit = verify_bandwidth_envelope(
        num_regions_pq8=50,
        num_regions_int8=64,
        latent_dim=latent_dim,
        broadcast_hz=5.0,
    )

    # Verify Equal-Byte JPEG compressor directly on a sample aerial sender crop
    jpeg_check_comp = EqualByteJPEGBaseline()
    sample_crop = mid_ev.extras["roi_crop"][sender_ev_idx]
    jpeg_frame_check = jpeg_check_comp.compress_frame_10kb_and_7kb(sample_crop, decimal_kb=True)

    gate1_full = evaluate_gate1_shallow_vs_midlayer(
        mid_train=mid_tr,
        mid_eval=mid_ev,
        shallow_train=sh_tr,
        shallow_eval=sh_ev,
        random_train=rnd_tr,
        random_eval=rnd_ev,
        modality_dims=modality_dims,
        latent_dim=latent_dim,
        epochs=epochs,
        seed=seed_list[0],
        device=device,
    )
    ffm_model = gate1_full.pop("ffm_model")

    gate2_res = evaluate_gate2_crossview_retrieval(
        ffm_model=ffm_model,
        mid_eval=mid_ev,
        shallow_eval=sh_ev,
        query_modality=sender_modality,
        gallery_modality=receiver_modality,
        seed=seed_list[0],
        device=device,
    )

    gate3_res = evaluate_gate3_causal_and_jpeg(
        mid_train=mid_tr,
        mid_eval=mid_ev,
        modality_dims=modality_dims,
        sender_modality=sender_modality,
        receiver_modality=receiver_modality,
        latent_dim=latent_dim,
        epochs=epochs,
        seeds=seed_list,
        crops_per_frame=8,
        device=device,
    )

    all_passed = bool(
        bw_audit["within_target_envelope"]
        and leak_audit["leak_free"]
        and gate1_full["passed"]
        and gate2_res["passed"]
        and gate3_res["passed"]
    )

    # P0 #1: Synthetic or unverified-provenance path is strictly SMOKE_ONLY and can NEVER issue GO
    if not go_eligible:
        overall_go_decision = "SMOKE_ONLY"
    else:
        overall_go_decision = "GO" if all_passed else "NO_GO"

    report = {
        "phase": "U-PhysReuse Phase 1 Go/No-Go Diagnostic Gates",
        "data_source": data_source,
        "data_provenance": bundle.get("data_provenance", ""),
        "sensor_domain": bundle["sensor_domain"],
        "is_real_world_field_data": bundle["is_real_world_field_data"],
        "evidence_tier": {
            "real_world_sensor": "real_world_offline_prediction",
            "sim_rendered_sensor": "sim_rendered_representation_comm",
            "random_mock": "random_mock_smoke",
        }[bundle["sensor_domain"]],
        "go_eligible": go_eligible,
        "go_decision_reason": go_reason,
        "device": str(device),
        "latent_dim": latent_dim,
        "seeds": seed_list,
        "overall_go_decision": overall_go_decision,
        "all_gates_passed": all_passed,
        "elapsed_sec": round(time.time() - t0, 2),
        "leak_free_split_audit": leak_audit,
        "bandwidth_ledger_audit": bw_audit,
        "jpeg_single_frame_parity_check": {
            "jpeg_10kb_bytes": jpeg_frame_check["jpeg_10kb"].byte_count,
            "jpeg_10kb_within_10000B": jpeg_frame_check["jpeg_10kb"].within_budget,
            "jpeg_7kb_bytes": jpeg_frame_check["jpeg_7kb"].byte_count,
            "jpeg_7kb_within_7000B": jpeg_frame_check["jpeg_7kb"].within_budget,
        },
        "gate1_shallow_vs_midlayer": gate1_full,
        "gate2_crossview_retrieval": gate2_res,
        "gate3_causal_audit_and_jpeg": gate3_res,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    report_filename = "phase1_go_no_go_report.json" if go_eligible else "phase1_smoke_only_report.json"
    report_path = output_dir / report_filename
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    report["report_path"] = str(report_path)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run U-PhysReuse Phase 1 Go/No-Go Diagnostic Gates")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help=">=3 distinct random seeds")
    parser.add_argument("--latent-dim", type=int, default=96, help="Sub-semantic latent dim (64..96)")
    parser.add_argument("--epochs", type=int, default=60, help="Training epochs for adapters")
    parser.add_argument("--cache-path", type=Path, default=None, help="Pre-extracted .pt/.npz independent sensor cache")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_REPORT_DIR, help="JSON report output directory")
    parser.add_argument("--prefer-gpu", action="store_true", help="Use single capped GPU if >=4GB free VRAM available")
    args = parser.parse_args()

    report = run_phase1_diagnostics(
        seeds=args.seeds,
        latent_dim=args.latent_dim,
        epochs=args.epochs,
        output_dir=args.output_dir,
        cache_path=args.cache_path,
        prefer_gpu=args.prefer_gpu,
    )
    print(json.dumps({
        "overall_go_decision": report["overall_go_decision"],
        "go_eligible": report["go_eligible"],
        "go_decision_reason": report["go_decision_reason"],
        "all_gates_passed": report["all_gates_passed"],
        "report_path": report["report_path"],
        "bandwidth": report["bandwidth_ledger_audit"],
        "gate1_evaluable": report["gate1_shallow_vs_midlayer"]["evaluable"],
        "gate1_passed": report["gate1_shallow_vs_midlayer"]["passed"],
        "gate1_margins_pp": report["gate1_shallow_vs_midlayer"]["margins_pp"],
        "gate2_evaluable": report["gate2_crossview_retrieval"]["evaluable"],
        "gate2_passed": report["gate2_crossview_retrieval"]["passed"],
        "gate2_90_120_ratio": report["gate2_crossview_retrieval"]["observed_90_120_recall5_ratio"],
        "gate2_90_120_minus_anchor_only_r5_pp": report["gate2_crossview_retrieval"]["observed_90_120_minus_anchor_only_r5_pp"],
        "gate3_evaluable": report["gate3_causal_audit_and_jpeg"]["evaluable"],
        "gate3_passed": report["gate3_causal_audit_and_jpeg"]["passed"],
        "gate3_delta_causal_pp": report["gate3_causal_audit_and_jpeg"]["mean_delta_causal_pp"],
        "gate3_arm2_minus_arm4_pp": report["gate3_causal_audit_and_jpeg"]["arm2_minus_arm4_pp"],
        "gate3_arm2_minus_arm5_pp": report["gate3_causal_audit_and_jpeg"]["arm2_minus_arm5_pp"],
        "gate3_arm2_minus_jpeg10kb_pp": report["gate3_causal_audit_and_jpeg"]["arm2_minus_jpeg10kb_pp"],
    }, indent=2))
    if not report["all_gates_passed"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
