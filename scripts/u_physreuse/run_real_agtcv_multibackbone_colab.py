#!/usr/bin/env python3
"""Real-World AGT-CV / GA3T 4-Backbone Colab A100 + Local Runner.

Packages the verified Astra-PASS (#157/#158) 2-site 8.2 km disjoint real-world outdoor
patch bundle (`Wissahickon -> Fairmount`, 50 UTC-synced pairs, 3.5 m forward-offset
chassis-free UAV terrain crops, strictly independent Drone-GPS vs Husky-GPS anchors,
strictly causal `j < t` proprioception) into a compact `allow_pickle=False` `.npz`
(`/mnt/nas/zhiweiw/data/u_physreuse_caches/agtcv_real_patches_50.npz`), and benchmarks
4 real pretrained backbones (`dinov2_b14`, `dinov2_l14`, `clip_vit_b32`, `convnext_s_lwir`)
plus mandatory identical-topology `untrained_random` controls on:
  1. Depth sweep (`shallow` 0-25% / `mid` 55-75% / `final` 100% / `random`) zero-shot
     cross-site slip predictability (ROC-AUC, R^2, MAE) & Roy-Vetterli eRank;
  2. 1.0 KB PQ-8 `pca_residual_lowrank_ffm_pq8` (r=8) vs `pca_frozen_basis_pq8` vs
     `unconstrained_mlp_ffm_pq8` vs uncompressed raw cosine on ~90 deg pure-feature &
     independent Drone-GPS anchored retrieval;
  3. Strictly causal (`j < t`, zero frame-t proprioception) online episodic recalibration
     (`k in {0, 1, 3, 5, 8}`) via Astra-PASS `CrossEmbodimentExperienceStore` &
     `CrossEmbodimentExperienceRetriever` across all 4 backbones.

Guardrails:
- ZERO writes to / on local host `bld` (all caches/staging/outputs strictly under `/mnt/nas/zhiweiw/`).
- Unconditional `os.nice(0) >= 10` enforced & verified up front on all local CPU executions.
- Local CUDA routed through `select_compute_device(min_free_vram_gb=4.0, max_vram_gb=12.0)`.
- Remote Colab execution uses isolated `/content/u_physreuse_agtcv` (never colliding with other runs)
  and requires explicit invocation without `--dry-run` / `--build-bundle-only` / `--local-smoke`.
"""

from __future__ import annotations

import os

REAL_HOME = os.path.realpath(os.environ.get("U_PHYSREUSE_REAL_HOME") or os.path.expanduser("~"))
IS_COLAB_WORKER = os.environ.get("U_PHYSREUSE_COLAB_WORKER", "0") == "1"

if not IS_COLAB_WORKER:
    os.environ["HF_HOME"] = "/mnt/nas/zhiweiw/scratch/hf_cache"
    os.environ["HF_HUB_CACHE"] = "/mnt/nas/zhiweiw/scratch/hf_cache/hub"
    os.environ["HUGGINGFACE_HUB_CACHE"] = "/mnt/nas/zhiweiw/scratch/hf_cache/hub"
    os.environ["TORCH_HOME"] = "/mnt/nas/zhiweiw/scratch/torch_cache"
    os.environ["TIMM_CACHE_DIR"] = "/mnt/nas/zhiweiw/scratch/timm_cache"
    os.environ["OPENCLIP_CACHE_DIR"] = "/mnt/nas/zhiweiw/scratch/openclip_cache"
    os.environ["TMPDIR"] = "/mnt/nas/zhiweiw/scratch/tmp"
else:
    os.environ.setdefault("HF_HOME", "/content/u_physreuse_agtcv/cache/hf")
    os.environ.setdefault("TORCH_HOME", "/content/u_physreuse_agtcv/cache/torch")
    os.environ.setdefault("TIMM_CACHE_DIR", "/content/u_physreuse_agtcv/cache/timm")
    os.environ.setdefault("OPENCLIP_CACHE_DIR", "/content/u_physreuse_agtcv/cache/openclip")

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import argparse
import base64
import csv
import functools
import hashlib
import json
import math
import re
import shlex
import subprocess
import sys
import tarfile
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_PATH = Path(__file__).resolve()
if IS_COLAB_WORKER:
    PROJECT_ROOT = SCRIPT_PATH.parents[2]
else:
    PROJECT_ROOT = Path("/mnt/nas/zhiweiw/projects/embodied_sim").resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from u_physreuse.alignment.ffm_pq8_aligner import (
    CodecPacketizer,
    EqualByteJPEGBaseline,
    PQ8Codebook,
    PHYS_SCHEMA_VERSION,
    PHYS_TARGET_NAMES,
    PHYS_TARGET_UNITS,
    StandardFeatureBatch,
    train_ffm_aligner,
    verify_bandwidth_envelope,
)
from u_physreuse.eval.go_no_go_gates import compute_roc_auc, train_linear_or_mlp_probe
from u_physreuse.memory.experience_retriever import (
    CrossEmbodimentExperienceRetriever,
    CrossEmbodimentExperienceStore,
)
from u_physreuse.memory.proprio_dynamics import load_embodiment_mu_16d
from u_physreuse.perception.midlayer_extractor import (
    FrozenMidLayerExtractor,
    PretrainedWeightsUnavailableError,
    configure_safe_cache_env,
    select_compute_device,
)

NAS_ROOT = Path("/mnt/nas/zhiweiw").resolve()
SCRATCH_ROOT = NAS_ROOT / "scratch"
DEFAULT_GA3T_ROOT = NAS_ROOT / "data" / "public" / "ga3t"
DEFAULT_BUNDLE_PATH = NAS_ROOT / "data" / "u_physreuse_caches" / "agtcv_real_patches_50.npz"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "assets" / "u_physreuse" / "reports" / "phase1_real_agtcv_multibackbone_a100.json"
DEFAULT_SMOKE_REPORT_PATH = SCRATCH_ROOT / "u_physreuse_tmp" / "phase1_real_agtcv_multibackbone_smoke.json"
DEFAULT_DAEMON_DIR = SCRATCH_ROOT / "logs" / "colab_daemon"
DEFAULT_COLAB_BIN = Path("/mnt/nas/zhiweiw/envs/conda/colab_py312/bin/colab")
DEFAULT_PROXY_SCRIPT = Path(REAL_HOME) / ".config" / "proxy" / "env.sh"

DEFAULT_TRAIN_SITE = "agt_cv_site1_wissahickon"
DEFAULT_EVAL_SITE = "agt_cv_site2_fairmount"
DEFAULT_BACKBONES: Tuple[str, ...] = ("dinov2_b14", "dinov2_l14", "clip_vit_b32", "convnext_s_lwir")
LIVE_SESSION_STATES = frozenset({"ACTIVE_READY", "GPU_READY_GDRIVE_MOUNT_PENDING"})
HARD_MIN_COLAB_VRAM_MIB = 38000
SESSION_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
UAV_HFOV_DEG = 73.7
REMOTE_WORKDIR = os.environ.get("U_PHYSREUSE_REMOTE_WORKDIR", "/content/u_physreuse_agtcv")


def _require_nas_path(path: Path) -> Path:
    if IS_COLAB_WORKER:
        return path.expanduser().resolve()
    res = path.expanduser().resolve(strict=False)
    try:
        if os.path.commonpath([str(res), str(NAS_ROOT)]) != str(NAS_ROOT):
            raise ValueError(f"Path {res} is outside allowed NAS root {NAS_ROOT}")
    except ValueError as exc:
        raise ValueError(f"Path {res} is outside allowed NAS root {NAS_ROOT}") from exc
    return res


def _enforce_nice_ge_10() -> int:
    if IS_COLAB_WORKER:
        return os.nice(0)
    cur = os.nice(0)
    if cur < 10:
        os.nice(10 - cur)
    eff = os.nice(0)
    if eff < 10:
        raise RuntimeError(f"Failed to enforce os.nice(0) >= 10 (got {eff})")
    return eff


def _atomic_write_json(target: Path, payload: Dict[str, Any]) -> Path:
    safe = _require_nas_path(target)
    safe.parent.mkdir(parents=True, exist_ok=True)
    tmp = safe.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, safe)
    return safe


def _compute_effective_rank(x: np.ndarray) -> float:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2:
        return 0.0
    xc = arr - arr.mean(axis=0, keepdims=True)
    s = np.linalg.svd(xc, compute_uv=False)
    s = s[s > 1e-12]
    if s.size == 0:
        return 0.0
    p = s / np.sum(s)
    return float(math.exp(-float(np.sum(p * np.log(p)))))


def _safe_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> Optional[float]:
    yt = np.asarray(y_true, dtype=np.int64).reshape(-1)
    ys = np.asarray(y_score, dtype=np.float64).reshape(-1)
    if yt.size < 2 or len(np.unique(yt)) < 2 or not np.all(np.isfinite(ys)):
        return None
    return float(compute_roc_auc(yt, ys))


def _scalar_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=np.float64).reshape(-1)
    yp = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    if ss_tot <= 1e-12:
        return 0.0
    return float(1.0 - ss_res / ss_tot)


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, threshold: float) -> Dict[str, Any]:
    yt = np.asarray(y_true, dtype=np.float64).reshape(-1)
    yp = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    h = (yt >= threshold).astype(np.int64)
    auc = _safe_roc_auc(h, yp)
    return {
        "r2": round(_scalar_r2(yt, yp), 4),
        "mae": round(float(np.mean(np.abs(yp - yt))), 4),
        "rmse": round(float(np.sqrt(np.mean((yp - yt) ** 2))), 4),
        "roc_auc": round(auc, 4) if auc is not None else None,
        "bias_mean": round(float(np.mean(yp - yt)), 4),
        "n_eval": int(yt.size),
    }


def _cosine_sim_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    an = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-8)
    bn = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-8)
    return (an @ bn.T).astype(np.float64)


def _compute_retrieval_metrics(sim_matrix: np.ndarray) -> Dict[str, float]:
    n = int(sim_matrix.shape[0])
    order = np.argsort(-sim_matrix, axis=1)
    r1 = sum(1 for i in range(n) if int(np.where(order[i] == i)[0][0]) + 1 <= 1)
    r5 = sum(1 for i in range(n) if int(np.where(order[i] == i)[0][0]) + 1 <= min(5, n))
    mrr = sum(1.0 / (int(np.where(order[i] == i)[0][0]) + 1) for i in range(n))
    return {
        "recall_at_1": round(r1 / float(n), 4),
        "recall_at_5": round(r5 / float(n), 4),
        "mrr": round(mrr / float(n), 4),
    }


# ---------------------------------------------------------------------------
# Part 1: Compact Verified Patch Bundle Builder (Local Host Only)
# ---------------------------------------------------------------------------

def _load_sequence_telemetry(seq_dir: Path) -> Tuple[List[Dict[str, str]], Dict[int, Dict[str, str]], float, float]:
    with (seq_dir / "drone_synced_data.csv").open("r", encoding="utf-8", errors="ignore") as f:
        drows = [{k.strip(): v.strip() for k, v in r.items() if k is not None} for r in csv.DictReader(f)]
    hcsv = seq_dir / (
        "husky_synced_with_poses.csv"
        if (seq_dir / "husky_synced_with_poses.csv").is_file()
        else "husky_synced_data.csv"
    )
    hrows: Dict[int, Dict[str, str]] = {}
    with hcsv.open("r", encoding="utf-8", errors="ignore") as f:
        for i, r in enumerate(csv.DictReader(f)):
            c = {k.strip(): v.strip() for k, v in r.items() if k is not None}
            fi = int(float(c["frame_index"])) if c.get("frame_index") else i
            hrows[fi] = c
    first_h = hrows[min(hrows.keys())]
    lat0_s, lon0_s = first_h.get("gps_latitude", ""), first_h.get("gps_longitude", "")
    if not lat0_s or not lon0_s:
        raise ValueError(f"Missing origin Husky GPS in {hcsv}")
    return drows, hrows, float(lat0_s), float(lon0_s)


def _crop_and_resize_rgb(
    img_path: Path,
    uv: Tuple[float, float],
    raw_window_hw: Tuple[int, int],
    out_hw: Tuple[int, int],
) -> np.ndarray:
    from PIL import Image

    with Image.open(img_path) as im:
        rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
    ih, iw = rgb.shape[0], rgb.shape[1]
    rh, rw = int(raw_window_hw[0]), int(raw_window_hw[1])
    cu, cv = int(round(float(uv[0]))), int(round(float(uv[1])))
    x0, y0 = cu - rw // 2, cv - rh // 2
    x1, y1 = x0 + rw, y0 + rh
    patch = np.zeros((rh, rw, 3), dtype=np.uint8)
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(iw, x1), min(ih, y1)
    if sx1 > sx0 and sy1 > sy0:
        patch[sy0 - y0 : sy0 - y0 + (sy1 - sy0), sx0 - x0 : sx0 - x0 + (sx1 - sx0)] = rgb[sy0:sy1, sx0:sx1]
    oh, ow = int(out_hw[0]), int(out_hw[1])
    if (rh, rw) != (oh, ow):
        patch = np.asarray(Image.fromarray(patch).resize((ow, oh), Image.Resampling.BILINEAR), dtype=np.uint8)
    return np.ascontiguousarray(patch)


def build_agtcv_patch_bundle(
    ga3t_root: Path = DEFAULT_GA3T_ROOT,
    out_bundle: Path = DEFAULT_BUNDLE_PATH,
    train_site: str = DEFAULT_TRAIN_SITE,
    eval_site: str = DEFAULT_EVAL_SITE,
    lookahead_m: float = 3.5,
    crop_hw: Tuple[int, int] = (96, 96),
    raw_window_hw: Tuple[int, int] = (224, 224),
) -> Dict[str, Any]:
    """Build compact, leak-free `allow_pickle=False` `.npz` bundle from verified AGT-CV sites."""
    from PIL import Image
    from u_physreuse.data.dataset_loader import GA3TAdapter, assert_zero_data_leakage

    _enforce_nice_ge_10()
    ga3t_dir = _require_nas_path(ga3t_root)
    bundle_path = _require_nas_path(out_bundle)
    bundle_path.parent.mkdir(parents=True, exist_ok=True)

    adapter = GA3TAdapter(ga3t_dir)
    all_samples = adapter.load_samples()
    train_samples = sorted([s for s in all_samples if s.site_id == train_site], key=lambda s: (s.timestamp_s, s.frame_idx))
    eval_samples = sorted([s for s in all_samples if s.site_id == eval_site], key=lambda s: (s.timestamp_s, s.frame_idx))
    if not train_samples or not eval_samples:
        raise RuntimeError(f"Missing samples for {train_site}/{eval_site} under {ga3t_dir}")

    leak_audit = assert_zero_data_leakage(
        {"train": train_samples, "eval": eval_samples},
        check_run_isolation=True,
        check_site_isolation=True,
        check_source_frame_isolation=True,
    )

    seq_cache: Dict[str, Tuple[List[Dict[str, str]], Dict[int, Dict[str, str]], float, float]] = {}

    def pack_split(samples: Sequence[Any], prefix: str) -> Dict[str, np.ndarray]:
        uav_crops, ugv_crops = [], []
        uav_ancs, ugv_ancs = [], []
        phis, imuz, imuw = [], [], []
        slips, slip_valid = [], []
        ts_list, alts, view_angs, radii = [], [], [], []
        sems, pair_ids, run_ids, site_ids, frame_idxs = [], [], [], [], []

        for smp in samples:
            seq_name = str(smp.run_id)
            if seq_name not in seq_cache:
                seq_cache[seq_name] = _load_sequence_telemetry(ga3t_dir / seq_name)
            drows, hrows, lat0, lon0 = seq_cache[seq_name]
            fidx = int(smp.frame_idx)
            dr = drows[min(fidx, len(drows) - 1)]
            hr = hrows.get(fidx, hrows[min(hrows.keys())])

            assert smp.uav_rgb_path is not None and smp.uav_rgb_uv is not None
            assert smp.ugv_fpv_rgb_path is not None and smp.ugv_fpv_uv is not None
            with Image.open(smp.uav_rgb_path) as im_u:
                uw, uh = im_u.size

            # Forward-offset UAV terrain UV (3.5 m ahead along Husky heading; avoids robot chassis)
            drone_hdg = float(dr.get("gimbal_heading(degrees)", dr.get("compass_heading(degrees)", "0")) or 0.0)
            husky_hdg = float(hr.get("track_true_deg", str(drone_hdg)) or drone_hdg)
            alt_m = max(2.0, float(smp.altitude_m))
            fx = (uw / 2.0) / math.tan(math.radians(UAV_HFOV_DEG / 2.0))
            px_per_m = fx / alt_m
            rel_rad = math.radians(husky_hdg - drone_hdg)
            u_fwd = float(np.clip(float(smp.uav_rgb_uv[0]) + lookahead_m * math.sin(rel_rad) * px_per_m, 112.0, uw - 113.0))
            v_fwd = float(np.clip(float(smp.uav_rgb_uv[1]) - lookahead_m * math.cos(rel_rad) * px_per_m, 112.0, uh - 113.0))

            # Fail-closed independent Drone GPS & Husky GPS parsing (#156 P1 #2)
            dlat_s, dlon_s = dr.get("latitude", ""), dr.get("longitude", "")
            hlat_s, hlon_s = hr.get("gps_latitude", ""), hr.get("gps_longitude", "")
            if not dlat_s or not dlon_s or not hlat_s or not hlon_s:
                raise ValueError(f"Missing Drone/Husky GPS in {seq_name} frame {fidx}")
            dlat, dlon, hlat, hlon = float(dlat_s), float(dlon_s), float(hlat_s), float(hlon_s)
            if not all(math.isfinite(v) for v in (dlat, dlon, hlat, hlon)):
                raise ValueError(f"Non-finite GPS in {seq_name} frame {fidx}")

            uav_ancs.append([(dlon - lon0) * 111320.0 * math.cos(math.radians(lat0)), (dlat - lat0) * 110540.0, 0.0])
            ugv_ancs.append([(hlon - lon0) * 111320.0 * math.cos(math.radians(lat0)), (hlat - lat0) * 110540.0, 0.0])

            uav_crops.append(_crop_and_resize_rgb(smp.uav_rgb_path, (u_fwd, v_fwd), raw_window_hw, crop_hw))
            ugv_crops.append(_crop_and_resize_rgb(smp.ugv_fpv_rgb_path, smp.ugv_fpv_uv, raw_window_hw, crop_hw))

            ax = float(hr.get("imu_linear_acceleration_x", "0") or 0.0)
            ay = float(hr.get("imu_linear_acceleration_y", "0") or 0.0)
            az = float(hr.get("imu_linear_acceleration_z", "9.81") or 9.81) - 9.81
            gx = float(hr.get("imu_angular_velocity_x", "0") or 0.0)
            gy = float(hr.get("imu_angular_velocity_y", "0") or 0.0)
            gz = float(hr.get("imu_angular_velocity_z", "0") or 0.0)
            spd = float(hr.get("speed_mps", "0") or 0.0)
            cvx = float(hr.get("cmd_vel_linear_x", "0") or 0.0)
            raw_prop = np.array([ax, ay, az, gx, gy, gz, spd, cvx], dtype=np.float32)
            phi_32 = np.tile(raw_prop, 4).astype(np.float32)
            pnorm = float(np.linalg.norm(phi_32))
            if pnorm > 1e-6:
                phi_32 = phi_32 / pnorm
            phis.append(phi_32)
            imuz.append(abs(az))
            imuw.append(math.sqrt(gx * gx + gy * gy + gz * gz))

            has_slip = smp.slip_risk is not None and math.isfinite(float(smp.slip_risk))
            slips.append(float(smp.slip_risk) if has_slip else 0.0)
            slip_valid.append(bool(has_slip))
            ts_list.append(float(smp.timestamp_s))
            alts.append(float(smp.altitude_m))
            view_angs.append(float(smp.view_angle_deg))
            radii.append(float(smp.anchor_radius_m))
            sems.append(str(smp.oracle_semantic))
            pair_ids.append(str(smp.patch_pair_id))
            run_ids.append(str(smp.run_id))
            site_ids.append(str(smp.site_id))
            frame_idxs.append(fidx)

        ts_arr = np.asarray(ts_list, dtype=np.float64)
        if np.any(np.diff(ts_arr) <= 0.0):
            raise AssertionError(f"Non-strictly-monotonic timestamps in split {prefix}")
        uav_anc_arr = np.asarray(uav_ancs, dtype=np.float32)
        ugv_anc_arr = np.asarray(ugv_ancs, dtype=np.float32)
        sep = np.linalg.norm(uav_anc_arr[:, :2] - ugv_anc_arr[:, :2], axis=1)
        if float(np.median(sep)) <= 0.5:
            raise AssertionError(f"Independent UAV/UGV GPS separation too small in {prefix}: {np.median(sep)}")

        return {
            f"{prefix}_uav_crops": np.stack(uav_crops, axis=0).astype(np.uint8),
            f"{prefix}_ugv_crops": np.stack(ugv_crops, axis=0).astype(np.uint8),
            f"{prefix}_uav_anchor_xyz": uav_anc_arr,
            f"{prefix}_ugv_anchor_xyz": ugv_anc_arr,
            f"{prefix}_phi_32": np.stack(phis, axis=0).astype(np.float32),
            f"{prefix}_imu_mz": np.asarray(imuz, dtype=np.float32),
            f"{prefix}_imu_mw": np.asarray(imuw, dtype=np.float32),
            f"{prefix}_slip_risk": np.asarray(slips, dtype=np.float32),
            f"{prefix}_slip_valid": np.asarray(slip_valid, dtype=np.bool_),
            f"{prefix}_timestamp_s": ts_arr,
            f"{prefix}_altitude_m": np.asarray(alts, dtype=np.float32),
            f"{prefix}_view_angle_deg": np.asarray(view_angs, dtype=np.float32),
            f"{prefix}_anchor_radius": np.asarray(radii, dtype=np.float32),
            f"{prefix}_oracle_semantic": np.asarray(sems, dtype="<U32"),
            f"{prefix}_patch_pair_id": np.asarray(pair_ids, dtype="<U96"),
            f"{prefix}_run_id": np.asarray(run_ids, dtype="<U64"),
            f"{prefix}_site_id": np.asarray(site_ids, dtype="<U64"),
            f"{prefix}_frame_idx": np.asarray(frame_idxs, dtype=np.int64),
        }

    tr_d = pack_split(train_samples, "train")
    ev_d = pack_split(eval_samples, "eval")

    tr_slips_valid = tr_d["train_slip_risk"][tr_d["train_slip_valid"]]
    train_median_thresh = float(np.median(tr_slips_valid))
    train_q75_thresh = float(np.quantile(tr_slips_valid, 0.75))

    meta_dict = {
        "provenance": "real_world_field_agt_cv_drexel_20260318_20260320",
        "is_synthetic": False,
        "independent_sensor_observations": True,
        "train_site": train_site,
        "eval_site": eval_site,
        "train_pairs": int(len(train_samples)),
        "eval_pairs": int(len(eval_samples)),
        "lookahead_m": float(lookahead_m),
        "crop_hw": list(crop_hw),
        "raw_window_hw": list(raw_window_hw),
        "train_only_median_threshold": round(train_median_thresh, 4),
        "train_only_q75_threshold": round(train_q75_thresh, 4),
        "leakage_audit": leak_audit,
    }

    arrays: Dict[str, Any] = {
        **tr_d,
        **ev_d,
        "train_only_median_threshold": np.array(train_median_thresh, dtype=np.float64),
        "train_only_q75_threshold": np.array(train_q75_thresh, dtype=np.float64),
        "meta_json": np.array(json.dumps(meta_dict), dtype="<U4096"),
    }
    tmp_npz = bundle_path.parent / f".{bundle_path.stem}.tmp.npz"
    np.savez_compressed(tmp_npz, **arrays)
    os.replace(tmp_npz, bundle_path)

    # Verify allow_pickle=False clean reload
    with np.load(bundle_path, allow_pickle=False) as zchk:
        assert "train_uav_crops" in zchk.files and "eval_uav_crops" in zchk.files
        assert tuple(zchk["train_uav_crops"].shape[1:]) == (crop_hw[0], crop_hw[1], 3)
        assert tuple(zchk["eval_uav_crops"].shape[1:]) == (crop_hw[0], crop_hw[1], 3)

    meta_dict["bundle_path"] = str(bundle_path)
    meta_dict["bundle_size_mb"] = round(bundle_path.stat().st_size / 1e6, 3)
    meta_dict["bundle_sha256"] = hashlib.sha256(bundle_path.read_bytes()).hexdigest()
    _atomic_write_json(bundle_path.with_suffix(".meta.json"), meta_dict)
    return meta_dict


# ---------------------------------------------------------------------------
# Part 2: Pure Tensor Multi-Backbone Evaluator (Colab A100 or Local CPU/GPU)
# ---------------------------------------------------------------------------

def _pool_patch_grid_diag(spatial_bchw: torch.Tensor) -> np.ndarray:
    arr = spatial_bchw.detach().cpu().numpy().astype(np.float32)
    flat = arr.reshape(arr.shape[0], arr.shape[1], -1)
    return np.concatenate([flat.mean(axis=-1), flat.std(axis=-1)], axis=-1).astype(np.float32)


def _extract_depth_features(
    extractor: FrozenMidLayerExtractor,
    patches_rgb: np.ndarray,
    batch_size: int = 16,
) -> Dict[str, np.ndarray]:
    buckets: Dict[str, List[np.ndarray]] = {"shallow": [], "mid": [], "final": []}
    for start in range(0, patches_rgb.shape[0], batch_size):
        res = extractor.extract_multidepth(patches_rgb[start : start + batch_size])
        for k in ("shallow", "mid", "final"):
            arr = _pool_patch_grid_diag(res[k])
            if not np.all(np.isfinite(arr)):
                raise RuntimeError(f"Non-finite feature in {k}")
            buckets[k].append(arr)
    return {k: np.concatenate(v, axis=0).astype(np.float32) for k, v in buckets.items()}


def _build_batch_from_bundle(
    bundle: Dict[str, np.ndarray],
    prefix: str,
    uav_feats: np.ndarray,
    ugv_feats: np.ndarray,
    slip_threshold: float,
) -> StandardFeatureBatch:
    n = int(uav_feats.shape[0])
    total = 2 * n
    feat_dim = int(uav_feats.shape[1])

    region_feat = np.empty((total, feat_dim), dtype=np.float32)
    region_feat[0::2] = uav_feats
    region_feat[1::2] = ugv_feats

    anchor_xyz = np.empty((total, 3), dtype=np.float32)
    anchor_xyz[0::2] = bundle[f"{prefix}_uav_anchor_xyz"]
    anchor_xyz[1::2] = bundle[f"{prefix}_ugv_anchor_xyz"]

    anchor_radius = np.repeat(bundle[f"{prefix}_anchor_radius"], 2).astype(np.float32)
    modality = np.array(["uav_rgb" if i % 2 == 0 else "ugv_rgb" for i in range(total)], dtype=str)
    oracle_semantic = np.repeat(bundle[f"{prefix}_oracle_semantic"].astype(str), 2)
    view_angle_deg = np.repeat(bundle[f"{prefix}_view_angle_deg"], 2).astype(np.float32)
    altitude_m = np.repeat(bundle[f"{prefix}_altitude_m"], 2).astype(np.float32)
    run_id = np.repeat(bundle[f"{prefix}_run_id"].astype(str), 2)
    site_id = np.repeat(bundle[f"{prefix}_site_id"].astype(str), 2)
    patch_pair_id = np.repeat(bundle[f"{prefix}_patch_pair_id"].astype(str), 2)
    sample_id = np.array([f"{patch_pair_id[i]}__{modality[i]}" for i in range(total)], dtype=str)

    slips = np.repeat(bundle[f"{prefix}_slip_risk"], 2).astype(np.float32)
    svalid = np.repeat(bundle[f"{prefix}_slip_valid"], 2).astype(np.bool_)
    latent_phys_targets = np.zeros((total, 4), dtype=np.float32)
    latent_phys_valid_mask = np.zeros((total, 4), dtype=np.bool_)
    latent_phys_targets[svalid, 3] = slips[svalid]
    latent_phys_valid_mask[svalid, 3] = True
    hazard_label = np.zeros((total,), dtype=np.int64)
    hazard_label[svalid] = (slips[svalid] >= slip_threshold).astype(np.int64)

    return StandardFeatureBatch.from_dict(
        {
            "anchor_xyz": anchor_xyz,
            "anchor_radius": anchor_radius,
            "region_feat": region_feat,
            "modality": modality,
            "oracle_semantic": oracle_semantic,
            "latent_phys_targets": latent_phys_targets,
            "latent_phys_valid_mask": latent_phys_valid_mask,
            "hazard_label": hazard_label,
            "hazard_label_mask": svalid,
            "view_angle_deg": view_angle_deg,
            "altitude_m": altitude_m,
            "run_id": run_id,
            "site_id": site_id,
            "sample_id": sample_id,
            "patch_pair_id": patch_pair_id,
            "phys_schema_version": PHYS_SCHEMA_VERSION,
            "phys_target_names": list(PHYS_TARGET_NAMES),
            "phys_target_units": dict(PHYS_TARGET_UNITS),
        }
    )


def _fit_site1_svd_basis(x_uav_tr: np.ndarray, x_ugv_tr: np.ndarray, latent_dim: int = 96) -> Tuple[np.ndarray, np.ndarray]:
    x_all = np.concatenate([x_uav_tr, x_ugv_tr], axis=0).astype(np.float64)
    mu = x_all.mean(axis=0, keepdims=True)
    xc = x_all - mu
    _u, _s, vt = np.linalg.svd(xc, full_matrices=False)
    k_avail = min(latent_dim, vt.shape[0])
    basis = np.zeros((latent_dim, x_all.shape[1]), dtype=np.float64)
    basis[:k_avail] = vt[:k_avail]
    if k_avail < latent_dim:
        rng = np.random.default_rng(2026)
        extra = rng.standard_normal((latent_dim - k_avail, x_all.shape[1]))
        extra = extra - (extra @ basis[:k_avail].T) @ basis[:k_avail]
        q, _ = np.linalg.qr(extra.T)
        basis[k_avail:] = q.T[: (latent_dim - k_avail)]
    return mu.astype(np.float32).reshape(-1), basis.astype(np.float32)


def _ridge_fit_predict(z_tr: np.ndarray, y_tr: np.ndarray, z_ev: np.ndarray, reg_lambda: float = 10.0) -> Tuple[np.ndarray, np.ndarray]:
    zt = np.asarray(z_tr, dtype=np.float64)
    ze = np.asarray(z_ev, dtype=np.float64)
    yt = np.asarray(y_tr, dtype=np.float64)
    mu_z = zt.mean(axis=0)
    sd_z = np.maximum(zt.std(axis=0), 1e-6)
    ztn = (zt - mu_z) / sd_z
    zen = (ze - mu_z) / sd_z
    mu_y = float(yt.mean())
    w = np.linalg.solve(ztn.T @ ztn + float(reg_lambda) * np.eye(ztn.shape[1]), ztn.T @ (yt - mu_y))
    return (ztn @ w + mu_y).astype(np.float32), (zen @ w + mu_y).astype(np.float32)


class PCAResidualLowRankFFM(nn.Module):
    def __init__(self, mu_pca: np.ndarray, basis_pca: np.ndarray, rank: int = 8, init_gamma: float = 0.15) -> None:
        super().__init__()
        latent_dim, in_dim = basis_pca.shape
        self.latent_dim = int(latent_dim)
        self.register_buffer("mu_pca", torch.from_numpy(mu_pca.astype(np.float32)))
        self.register_buffer("basis_pca", torch.from_numpy(basis_pca.astype(np.float32)))
        self.adapters_a = nn.ModuleDict({"uav_rgb": nn.Linear(in_dim, rank, bias=False), "ugv_rgb": nn.Linear(in_dim, rank, bias=False)})
        self.adapters_b = nn.ModuleDict({"uav_rgb": nn.Linear(rank, latent_dim, bias=False), "ugv_rgb": nn.Linear(rank, latent_dim, bias=False)})
        for mod in ("uav_rgb", "ugv_rgb"):
            nn.init.normal_(self.adapters_a[mod].weight, std=0.02)
            nn.init.zeros_(self.adapters_b[mod].weight)
        self.gamma = nn.Parameter(torch.tensor(float(init_gamma), dtype=torch.float32))
        self.slip_head = nn.Linear(latent_dim, 1)
        self.codebook = PQ8Codebook(latent_dim=latent_dim, num_subspaces=8, num_codewords=1024)

    def encode_mod(self, x: torch.Tensor, modality: str, quantize: bool = False) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        xc = x - self.mu_pca
        base_n = F.normalize(F.linear(xc, self.basis_pca), dim=-1)
        delta = self.adapters_b[modality](self.adapters_a[modality](xc))
        z_cont = F.normalize(base_n + self.gamma * delta, dim=-1)
        if quantize:
            z_q, pq_idx, _ = self.codebook(z_cont)
            return z_cont, z_q, pq_idx
        return z_cont, z_cont, torch.zeros((x.shape[0], 8), dtype=torch.long, device=x.device)


def _train_pca_residual_lowrank_ffm(
    x_uav_tr: np.ndarray,
    x_ugv_tr: np.ndarray,
    y_tr: np.ndarray,
    valid_tr: np.ndarray,
    mu_pca: np.ndarray,
    basis_pca: np.ndarray,
    rank: int,
    epochs: int,
    seed: int,
    device: torch.device,
) -> Tuple[PCAResidualLowRankFFM, float, float]:
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    model = PCAResidualLowRankFFM(mu_pca=mu_pca, basis_pca=basis_pca, rank=rank, init_gamma=0.15).to(device)
    xu = torch.from_numpy(x_uav_tr.astype(np.float32)).to(device)
    xg = torch.from_numpy(x_ugv_tr.astype(np.float32)).to(device)
    vm = torch.from_numpy(valid_tr.astype(np.bool_)).to(device)
    mu_y = float(np.mean(y_tr[valid_tr]))
    sd_y = max(float(np.std(y_tr[valid_tr])), 1e-4)
    yn = torch.from_numpy(((y_tr - mu_y) / sd_y).astype(np.float32)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=5e-2)
    labels = torch.arange(xu.shape[0], device=device)

    model.train()
    for _ in range(epochs):
        zu, _, _ = model.encode_mod(xu, "uav_rgb", quantize=False)
        zg, _, _ = model.encode_mod(xg, "ugv_rgb", quantize=False)
        logits = (zu @ zg.T) / 0.20
        loss_nce = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
        loss_phys = F.mse_loss(model.slip_head(zu[vm]).squeeze(-1), yn[vm])
        du = model.adapters_b["uav_rgb"](model.adapters_a["uav_rgb"](xu - model.mu_pca))
        dg = model.adapters_b["ugv_rgb"](model.adapters_a["ugv_rgb"](xg - model.mu_pca))
        loss_res = 0.5 * (du.pow(2).mean() + dg.pow(2).mean())
        loss = loss_nce + 1.0 * loss_phys + 0.5 * loss_res
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        zu_all, _, _ = model.encode_mod(xu, "uav_rgb", quantize=False)
        zg_all, _, _ = model.encode_mod(xg, "ugv_rgb", quantize=False)
        model.codebook.init_from_latents(torch.cat([zu_all, zg_all], dim=0))
    return model, mu_y, sd_y


def _run_causal_online_recalibration(
    z_tr_uav: np.ndarray,
    y_tr: np.ndarray,
    valid_tr: np.ndarray,
    tr_phi: np.ndarray,
    tr_imuz: np.ndarray,
    tr_imuw: np.ndarray,
    z_ev_uav: np.ndarray,
    y_ev: np.ndarray,
    pred_ev_0: np.ndarray,
    ev_phi: np.ndarray,
    ev_imuz: np.ndarray,
    ev_imuw: np.ndarray,
    ev_ts: np.ndarray,
    mu_16d: np.ndarray,
    k_values: Sequence[int],
    train_median_thresh: float,
    train_q75_thresh: float,
    tau_shrinkage: float = 2.0,
) -> Dict[str, Any]:
    """Strictly causal (`j < t`) online episodic recalibration; NEVER reads frame-`t` proprioception."""
    n_ev = int(y_ev.shape[0])
    for t in range(1, n_ev):
        assert ev_ts[t] > ev_ts[t - 1], f"Non-monotonic eval timestamps at {t}"

    prior_phi_32 = tr_phi[valid_tr].mean(axis=0).astype(np.float32)
    pnorm = float(np.linalg.norm(prior_phi_32))
    if pnorm > 1e-6:
        prior_phi_32 = prior_phi_32 / pnorm
    train_y_mean = float(np.mean(y_tr[valid_tr]))

    def make_seeded_store(ep_cap: int) -> CrossEmbodimentExperienceStore:
        st = CrossEmbodimentExperienceStore(long_term_capacity=2048, episodic_capacity=max(1, ep_cap))
        for i in range(z_tr_uav.shape[0]):
            if not valid_tr[i]:
                continue
            y4 = np.array([float(y_tr[i]), float(tr_imuz[i]), float(tr_imuw[i]), float(y_tr[i] >= train_median_thresh)], dtype=np.float32)
            st.add_long_term(z_tr_uav[i].astype(np.float32), mu_16d, tr_phi[i].astype(np.float32), y4)
        return st

    k_max = max(int(k) for k in k_values)
    by_k: Dict[str, Any] = {}
    lat_ms: List[float] = []

    for k in k_values:
        ki = int(k)
        p_store = np.zeros((n_ev,), dtype=np.float64)
        p_epres = np.zeros((n_ev,), dtype=np.float64)
        p_bias = np.zeros((n_ev,), dtype=np.float64)
        p_blind = np.zeros((n_ev,), dtype=np.float64)

        for t in range(n_ev):
            past_idxs = list(range(max(0, t - ki), t)) if ki > 0 else []
            if past_idxs:
                assert max(past_idxs) < t and float(np.max(ev_ts[past_idxs])) < float(ev_ts[t])

            store = make_seeded_store(max(1, ki))
            for j in past_idxs:
                y4_j = np.array([float(y_ev[j]), float(ev_imuz[j]), float(ev_imuw[j]), float(y_ev[j] >= train_median_thresh)], dtype=np.float32)
                store.add_episodic(z_ev_uav[j].astype(np.float32), mu_16d, ev_phi[j].astype(np.float32), y4_j)

            # Strictly causal query phi_hat: past_idxs (j < t) or Site-1 prior when empty
            if past_idxs:
                cphi = ev_phi[past_idxs].mean(axis=0).astype(np.float32)
                cn = float(np.linalg.norm(cphi))
                query_phi_hat = (cphi / cn) if cn > 1e-6 else prior_phi_32
            else:
                query_phi_hat = prior_phi_32

            retriever = CrossEmbodimentExperienceRetriever(
                store=store,
                k_long_term=min(16, max(1, store.active_long_term_count)),
                k_episodic=max(0, min(ki, len(past_idxs))),
            )
            rp, _ = retriever.query_and_predict(z_ev_uav[t].astype(np.float32), mu_16d, query_phi_hat, apply_learned_residual=False)
            p_store[t] = float(rp.y_hat_phys[0])
            lat_ms.append(float(rp.query_latency_ms))

            if past_idxs:
                alpha = float(len(past_idxs)) / float(len(past_idxs) + tau_shrinkage)
                zc = z_ev_uav[t].astype(np.float64)
                zcn = zc / max(float(np.linalg.norm(zc)), 1e-8)
                zp = z_ev_uav[past_idxs].astype(np.float64)
                zpn = zp / np.maximum(np.linalg.norm(zp, axis=1, keepdims=True), 1e-8)
                sims = zpn @ zcn
                w = np.exp((sims - float(np.max(sims))) / 0.25)
                w = w / np.maximum(np.sum(w), 1e-12)
                res = y_ev[past_idxs] - pred_ev_0[past_idxs]
                p_epres[t] = float(pred_ev_0[t] + alpha * float(np.sum(w * res)))
                p_bias[t] = float(pred_ev_0[t] + alpha * float(np.mean(res)))
                p_blind[t] = float((1.0 - alpha) * train_y_mean + alpha * float(np.mean(y_ev[past_idxs])))
            else:
                p_epres[t] = float(pred_ev_0[t])
                p_bias[t] = float(pred_ev_0[t])
                p_blind[t] = train_y_mean

        by_k[f"k_{ki}"] = {
            "full_causal_stream_n26": {
                "experience_store_retriever": _compute_metrics(y_ev, p_store, train_median_thresh),
                "ffm_plus_episodic_residual": _compute_metrics(y_ev, p_epres, train_median_thresh),
                "ffm_plus_online_mean_bias": _compute_metrics(y_ev, p_bias, train_median_thresh),
                "blind_running_mean_control": _compute_metrics(y_ev, p_blind, train_median_thresh),
            },
            "shared_full_history_cohort_t8_25_n18": {
                "experience_store_retriever": _compute_metrics(y_ev[k_max:], p_store[k_max:], train_q75_thresh),
                "ffm_plus_episodic_residual": _compute_metrics(y_ev[k_max:], p_epres[k_max:], train_q75_thresh),
                "ffm_plus_online_mean_bias": _compute_metrics(y_ev[k_max:], p_bias[k_max:], train_q75_thresh),
                "blind_running_mean_control": _compute_metrics(y_ev[k_max:], p_blind[k_max:], train_q75_thresh),
            },
        }
    return {
        "causal_ordering_verified": True,
        "retriever_median_latency_ms": round(float(np.median(lat_ms)), 4) if lat_ms else 0.0,
        "by_k": by_k,
    }


def _eval_equal_byte_jpeg_slip(
    train_crops: np.ndarray,
    y_tr: np.ndarray,
    eval_crops: np.ndarray,
    y_ev: np.ndarray,
    thresh: float,
    max_bytes: int,
    seeds: Sequence[int],
    device: torch.device,
) -> Dict[str, Any]:
    comp = EqualByteJPEGBaseline()
    tr_dec, ev_dec, ev_b = [], [], []
    for i in range(train_crops.shape[0]):
        r = comp.compress_to_budget(train_crops[i], max_bytes=max_bytes)
        assert r.byte_count <= max_bytes
        tr_dec.append(r.decoded_rgb.astype(np.float32) / 255.0)
    for i in range(eval_crops.shape[0]):
        r = comp.compress_to_budget(eval_crops[i], max_bytes=max_bytes)
        assert r.byte_count <= max_bytes
        ev_dec.append(r.decoded_rgb.astype(np.float32) / 255.0)
        ev_b.append(r.byte_count)
    x_tr = torch.from_numpy(np.stack(tr_dec, axis=0).transpose(0, 3, 1, 2)).to(device)
    x_ev = torch.from_numpy(np.stack(ev_dec, axis=0).transpose(0, 3, 1, 2)).to(device)
    mu_y, sd_y = float(np.mean(y_tr)), max(float(np.std(y_tr)), 1e-4)
    y_tr_t = torch.from_numpy(((y_tr - mu_y) / sd_y).astype(np.float32)).to(device)

    aucs, r2s, maes = [], [], []
    for sd in seeds:
        torch.manual_seed(int(sd))
        net = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.GELU(),
            nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(),
            nn.Linear(32 * 16, 48), nn.GELU(), nn.Linear(48, 1),
        ).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-3)
        for _ in range(60):
            loss = F.mse_loss(net(x_tr).squeeze(-1), y_tr_t)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            pred = net(x_ev).squeeze(-1).cpu().numpy() * sd_y + mu_y
        m = _compute_metrics(y_ev, pred, thresh)
        if m["roc_auc"] is not None:
            aucs.append(m["roc_auc"])
        r2s.append(m["r2"])
        maes.append(m["mae"])
    return {
        "max_bytes_budget": int(max_bytes),
        "actual_eval_bytes_max": int(max(ev_b)),
        "roc_auc_mean": round(float(np.mean(aucs)), 4) if aucs else None,
        "roc_auc_std": round(float(np.std(aucs)), 4) if aucs else None,
        "r2_mean": round(float(np.mean(r2s)), 4),
        "mae_mean": round(float(np.mean(maes)), 4),
    }


def evaluate_agtcv_multibackbone_bundle(
    bundle_path: Path,
    out_report: Path,
    backbones: Sequence[str] = DEFAULT_BACKBONES,
    seeds: Sequence[int] = (0, 1, 2),
    epochs: int = 80,
    allow_remote_download: bool = False,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """Run full 4-backbone real-world AGT-CV benchmark on `agtcv_real_patches_50.npz`."""
    t0 = time.perf_counter()
    if not IS_COLAB_WORKER:
        configure_safe_cache_env()
        eff_nice = _enforce_nice_ge_10()
        compute_dev = select_compute_device(prefer_gpu=True, min_free_vram_gb=4.0, max_vram_gb=12.0, requested_device=device)
        max_vram_gb = 12.0
    else:
        # Reuse existing Colab /content/u_physreuse/scratch cache if present (avoids re-downloading weights), else isolated workdir cache
        import u_physreuse.perception.midlayer_extractor as _me

        shared_cache = Path("/content/u_physreuse/scratch")
        colab_cache = shared_cache if shared_cache.is_dir() else Path(f"{REMOTE_WORKDIR}/cache")
        colab_cache.mkdir(parents=True, exist_ok=True)
        # Rebind midlayer_extractor's NAS_SCRATCH defaults strictly on remote Colab worker where /mnt/nas is absent
        _me.DEFAULT_NAS_SCRATCH = colab_cache
        _orig_cfg = _me.configure_safe_cache_env
        _orig_get = _me.get_validated_cache_dir
        _orig_req = _me.require_safe_cache_dir
        _me.configure_safe_cache_env = functools.partial(_orig_cfg, scratch_root=colab_cache)
        _me.get_validated_cache_dir = functools.partial(_orig_get, scratch_root=colab_cache)
        _me.require_safe_cache_dir = functools.partial(_orig_req, scratch_root=colab_cache)
        resolved_cache = _me.configure_safe_cache_env()
        if resolved_cache is None:
            raise RuntimeError(f"Failed to configure Colab cache directory under {colab_cache}")
        eff_nice = os.nice(0)
        compute_dev = torch.device("cuda:0" if (device != "cpu" and torch.cuda.is_available()) else "cpu")
        max_vram_gb = 70.0

    with np.load(bundle_path, allow_pickle=False) as z:
        bundle = {k: z[k] for k in z.files}
    meta = json.loads(str(bundle["meta_json"].item()))

    tr_uav_crops = bundle["train_uav_crops"]
    tr_ugv_crops = bundle["train_ugv_crops"]
    ev_uav_crops = bundle["eval_uav_crops"]
    ev_ugv_crops = bundle["eval_ugv_crops"]
    tr_slips = bundle["train_slip_risk"].astype(np.float64)
    tr_valid = bundle["train_slip_valid"].astype(np.bool_)
    ev_slips = bundle["eval_slip_risk"].astype(np.float64)
    ev_ts = bundle["eval_timestamp_s"].astype(np.float64)
    train_med = float(bundle["train_only_median_threshold"].item())
    train_q75 = float(bundle["train_only_q75_threshold"].item())

    anc_q = bundle["eval_uav_anchor_xyz"].astype(np.float64)
    anc_g = bundle["eval_ugv_anchor_xyz"].astype(np.float64)
    gps_sep_diag = np.linalg.norm(anc_q[:, :2] - anc_g[:, :2], axis=1)
    assert float(np.median(gps_sep_diag)) > 0.5
    s_anc_indep = np.exp(-np.linalg.norm(anc_q[:, None, :2] - anc_g[None, :, :2], axis=-1) / 10.0)
    indep_anchor_only = _compute_retrieval_metrics(s_anc_indep)

    mu_16d = load_embodiment_mu_16d(
        "sc2i_agv_4wd4ws",
        cohort_yaml=PROJECT_ROOT / "configs" / "u_physreuse" / "embodiment_cohort.yaml",
    ).astype(np.float32)
    k_values = (0, 1, 3, 5, 8)

    backbone_reports: Dict[str, Any] = {}
    for bb_name in backbones:
        tb0 = time.perf_counter()
        # On RGB-only AGT-CV, map LWIR-only `convnext_s_lwir` to matched 3-channel RGB `convnext_small`
        resolved_arch = "convnext_small" if bb_name == "convnext_s_lwir" else bb_name
        colab_clip_dir: Optional[Path] = None
        if IS_COLAB_WORKER and allow_remote_download and resolved_arch == "clip_vit_b32":
            colab_clip_dir = Path(os.environ["HF_HOME"]) / "local_openai_clip_vit_b32"
            pt_bin = colab_clip_dir / "pytorch_model.bin"
            need_clip_save = not ((colab_clip_dir / "config.json").is_file() and pt_bin.is_file())
            if not need_clip_save:
                _existing = torch.load(str(pt_bin), map_location="cpu", weights_only=True)
                if not any(k.endswith("embeddings.position_ids") for k in _existing.keys()):
                    need_clip_save = True
            if need_clip_save:
                from transformers import CLIPVisionModel

                colab_clip_dir.mkdir(parents=True, exist_ok=True)
                _m = CLIPVisionModel.from_pretrained("openai/clip-vit-base-patch32", cache_dir=os.environ["HF_HOME"])
                _m.save_pretrained(str(colab_clip_dir))
                _sd = {k: v.detach().cpu() for k, v in _m.state_dict().items()}
                for pref in ("vision_model.", ""):
                    emb_k = f"{pref}embeddings.position_embedding.weight"
                    pid_k = f"{pref}embeddings.position_ids"
                    if emb_k in _sd and pid_k not in _sd:
                        _n_pos = int(_sd[emb_k].shape[0])
                        _sd[pid_k] = torch.arange(_n_pos, dtype=torch.long).unsqueeze(0)
                torch.save(_sd, str(pt_bin))
                del _sd, _m

        # Fail closed on backbone loading errors (never silently emit all-unavailable reports!)
        ext_pre = FrozenMidLayerExtractor(
            backbone_name=resolved_arch,
            depth_band="mid",
            untrained_random=False,
            allow_remote_download=allow_remote_download,
            local_clip_dir=colab_clip_dir,
            max_vram_gb=max_vram_gb,
            device=compute_dev,
        )
        ext_rnd = FrozenMidLayerExtractor(
            backbone_name=resolved_arch,
            depth_band="mid",
            untrained_random=True,
            random_seed=777,
            local_clip_dir=colab_clip_dir,
            max_vram_gb=max_vram_gb,
            device=compute_dev,
        )
        assert type(ext_pre.model) is type(ext_rnd.model), f"Topology mismatch on {bb_name} ({resolved_arch})"

        tr_uav_f = _extract_depth_features(ext_pre, tr_uav_crops)
        tr_ugv_f = _extract_depth_features(ext_pre, tr_ugv_crops)
        ev_uav_f = _extract_depth_features(ext_pre, ev_uav_crops)
        ev_ugv_f = _extract_depth_features(ext_pre, ev_ugv_crops)

        tr_uav_rnd = _extract_depth_features(ext_rnd, tr_uav_crops)["mid"]
        tr_ugv_rnd = _extract_depth_features(ext_rnd, tr_ugv_crops)["mid"]
        ev_uav_rnd = _extract_depth_features(ext_rnd, ev_uav_crops)["mid"]
        ev_ugv_rnd = _extract_depth_features(ext_rnd, ev_ugv_crops)["mid"]

        pre_src = ext_pre.backend_source
        rnd_src = ext_rnd.backend_source
        depth_idx = dict(ext_pre.depth_indices)
        depth_frac = dict(ext_pre.depth_fractions_actual)
        ext_pre.close()
        ext_rnd.close()
        if compute_dev.type == "cuda":
            torch.cuda.empty_cache()

        batches_tr = {
            "shallow": _build_batch_from_bundle(bundle, "train", tr_uav_f["shallow"], tr_ugv_f["shallow"], train_med),
            "mid": _build_batch_from_bundle(bundle, "train", tr_uav_f["mid"], tr_ugv_f["mid"], train_med),
            "final": _build_batch_from_bundle(bundle, "train", tr_uav_f["final"], tr_ugv_f["final"], train_med),
            "random": _build_batch_from_bundle(bundle, "train", tr_uav_rnd, tr_ugv_rnd, train_med),
        }
        batches_ev = {
            "shallow": _build_batch_from_bundle(bundle, "eval", ev_uav_f["shallow"], ev_ugv_f["shallow"], train_med),
            "mid": _build_batch_from_bundle(bundle, "eval", ev_uav_f["mid"], ev_ugv_f["mid"], train_med),
            "final": _build_batch_from_bundle(bundle, "eval", ev_uav_f["final"], ev_ugv_f["final"], train_med),
            "random": _build_batch_from_bundle(bundle, "eval", ev_uav_rnd, ev_ugv_rnd, train_med),
        }

        erank = {
            k: {
                "train_erank": round(_compute_effective_rank(batches_tr[k].region_feat), 2),
                "eval_erank": round(_compute_effective_rank(batches_ev[k].region_feat), 2),
                "eval_uav_erank": round(_compute_effective_rank(batches_ev[k].region_feat[batches_ev[k].modality == "uav_rgb"]), 2),
            }
            for k in ("shallow", "mid", "final", "random")
        }

        feat_dim = int(tr_uav_f["mid"].shape[1])
        modality_dims = {"uav_rgb": feat_dim, "ugv_rgb": feat_dim}
        mu_pca, basis_pca = _fit_site1_svd_basis(tr_uav_f["mid"], tr_ugv_f["mid"], latent_dim=96)

        depth_seed_rows: Dict[str, List[Dict[str, Any]]] = {
            "mid_ffm_pq8_uav": [], "mid_ffm_cont_uav": [], "pca_frozen_basis_pq8_uav": [],
            "pca_residual_lowrank_ffm_pq8_uav": [],
            "shallow_probe_uav": [], "mid_probe_uav": [], "final_probe_uav": [], "random_probe_uav": [],
        }
        ret_seed_rows: Dict[str, List[Dict[str, Any]]] = {
            "unconstrained_mlp_ffm_pq8": [], "pca_frozen_basis_pq8": [], "pca_residual_lowrank_ffm_pq8": [],
        }
        recal_seeds: Dict[str, List[Dict[str, Any]]] = {"unconstrained_mlp_ffm_pq8": [], "pca_residual_lowrank_ffm_pq8": []}
        pq8_wire_ok = False

        for sd in seeds:
            sd_int = int(sd)
            # 1. Unconstrained MLP FFM + PQ-8
            ffm_mlp, _ = train_ffm_aligner(batches_tr["mid"], modality_dims, latent_dim=96, epochs=epochs, seed=sd_int, device=compute_dev)
            ffm_mlp.eval()
            with torch.no_grad():
                enc_tr_u = ffm_mlp.encode(torch.from_numpy(tr_uav_f["mid"]).to(compute_dev), ["uav_rgb"] * tr_uav_f["mid"].shape[0], quantize=True)
                enc_ev_u = ffm_mlp.encode(torch.from_numpy(ev_uav_f["mid"]).to(compute_dev), ["uav_rgb"] * ev_uav_f["mid"].shape[0], quantize=True)
                enc_ev_g = ffm_mlp.encode(torch.from_numpy(ev_ugv_f["mid"]).to(compute_dev), ["ugv_rgb"] * ev_ugv_f["mid"].shape[0], quantize=False)
                p_ev_pq8 = ffm_mlp.predict_physics(enc_ev_u["z_phys"]).cpu().numpy()[:, 3]
                p_ev_cont = ffm_mlp.predict_physics(enc_ev_u["z_cont"]).cpu().numpy()[:, 3]
                z_tr_mlp = enc_tr_u["z_phys"].cpu().numpy()
                z_ev_mlp_u = enc_ev_u["z_phys"].cpu().numpy()
                z_ev_mlp_g = enc_ev_g["z_cont"].cpu().numpy()

            depth_seed_rows["mid_ffm_pq8_uav"].append(_compute_metrics(ev_slips, p_ev_pq8, train_med))
            depth_seed_rows["mid_ffm_cont_uav"].append(_compute_metrics(ev_slips, p_ev_cont, train_med))
            sim_mlp = _cosine_sim_matrix(z_ev_mlp_u, z_ev_mlp_g)
            ret_seed_rows["unconstrained_mlp_ffm_pq8"].append({
                "pure_feature": _compute_retrieval_metrics(sim_mlp),
                "indep_gps_anchored": _compute_retrieval_metrics(0.5 * s_anc_indep + 0.5 * sim_mlp),
            })
            recal_seeds["unconstrained_mlp_ffm_pq8"].append(
                _run_causal_online_recalibration(
                    z_tr_mlp, tr_slips, tr_valid, bundle["train_phi_32"], bundle["train_imu_mz"], bundle["train_imu_mw"],
                    z_ev_mlp_u, ev_slips, p_ev_pq8, bundle["eval_phi_32"], bundle["eval_imu_mz"], bundle["eval_imu_mw"],
                    ev_ts, mu_16d, k_values, train_med, train_q75,
                )
            )

            # 2. Frozen SVD/PCA Basis + PQ-8 + Ridge
            torch.manual_seed(sd_int)
            def proj_pca(x: np.ndarray) -> np.ndarray:
                z = (x - mu_pca) @ basis_pca.T
                return (z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-8)).astype(np.float32)

            z_tr_pu, z_tr_pg = proj_pca(tr_uav_f["mid"]), proj_pca(tr_ugv_f["mid"])
            z_ev_pu, z_ev_pg = proj_pca(ev_uav_f["mid"]), proj_pca(ev_ugv_f["mid"])
            pq_pca = PQ8Codebook(latent_dim=96, num_subspaces=8, num_codewords=1024).to(compute_dev)
            with torch.no_grad():
                pq_pca.init_from_latents(torch.from_numpy(np.concatenate([z_tr_pu, z_tr_pg], axis=0)).to(compute_dev))
                z_tr_pq = pq_pca(torch.from_numpy(z_tr_pu).to(compute_dev))[0].cpu().numpy()
                z_ev_pq = pq_pca(torch.from_numpy(z_ev_pu).to(compute_dev))[0].cpu().numpy()
            _, p_ev_pca = _ridge_fit_predict(z_tr_pq[tr_valid], tr_slips[tr_valid], z_ev_pq, reg_lambda=10.0)
            depth_seed_rows["pca_frozen_basis_pq8_uav"].append(_compute_metrics(ev_slips, p_ev_pca, train_med))
            sim_pca = _cosine_sim_matrix(z_ev_pq, z_ev_pg)
            ret_seed_rows["pca_frozen_basis_pq8"].append({
                "pure_feature": _compute_retrieval_metrics(sim_pca),
                "indep_gps_anchored": _compute_retrieval_metrics(0.5 * s_anc_indep + 0.5 * sim_pca),
            })

            # 3. PCA-Anchored Low-Rank Residual FFM (r=8) + Bit-Exact PQ-8
            lr_m, mu_ylr, sd_ylr = _train_pca_residual_lowrank_ffm(
                tr_uav_f["mid"], tr_ugv_f["mid"], tr_slips, tr_valid, mu_pca, basis_pca, rank=8, epochs=epochs, seed=sd_int, device=compute_dev
            )
            lr_m.eval()
            with torch.no_grad():
                _, z_tr_lrq, _ = lr_m.encode_mod(torch.from_numpy(tr_uav_f["mid"]).to(compute_dev), "uav_rgb", quantize=True)
                _, z_ev_lrq, pq_idx_lr = lr_m.encode_mod(torch.from_numpy(ev_uav_f["mid"]).to(compute_dev), "uav_rgb", quantize=True)
                z_ev_lrg, _, _ = lr_m.encode_mod(torch.from_numpy(ev_ugv_f["mid"]).to(compute_dev), "ugv_rgb", quantize=False)
                if not pq8_wire_ok:
                    pkz = CodecPacketizer()
                    pb, _ = pkz.encode_pq8_frame(pq_idx_lr.cpu().numpy(), anc_q.astype(np.float32), np.full((len(ev_slips),), 1.5, dtype=np.float32))
                    zdec, _, _, _ = pkz.decode_pq8_frame(pb, len(ev_slips), lr_m.codebook)
                    assert torch.allclose(zdec.cpu(), z_ev_lrq.cpu(), atol=1e-5)
                    assert len(pb) <= 20 * len(ev_slips) + 32
                    pq8_wire_ok = True
                p_ev_lr = lr_m.slip_head(z_ev_lrq).squeeze(-1).cpu().numpy() * sd_ylr + mu_ylr
                z_tr_lr_np = z_tr_lrq.cpu().numpy()
                z_ev_lr_u_np = z_ev_lrq.cpu().numpy()
                z_ev_lr_g_np = z_ev_lrg.cpu().numpy()

            depth_seed_rows["pca_residual_lowrank_ffm_pq8_uav"].append(_compute_metrics(ev_slips, p_ev_lr, train_med))
            sim_lr = _cosine_sim_matrix(z_ev_lr_u_np, z_ev_lr_g_np)
            ret_seed_rows["pca_residual_lowrank_ffm_pq8"].append({
                "pure_feature": _compute_retrieval_metrics(sim_lr),
                "indep_gps_anchored": _compute_retrieval_metrics(0.5 * s_anc_indep + 0.5 * sim_lr),
            })
            recal_seeds["pca_residual_lowrank_ffm_pq8"].append(
                _run_causal_online_recalibration(
                    z_tr_lr_np, tr_slips, tr_valid, bundle["train_phi_32"], bundle["train_imu_mz"], bundle["train_imu_mw"],
                    z_ev_lr_u_np, ev_slips, p_ev_lr, bundle["eval_phi_32"], bundle["eval_imu_mz"], bundle["eval_imu_mw"],
                    ev_ts, mu_16d, k_values, train_med, train_q75,
                )
            )

            # 4. Equal-Estimator Depth Controls: Shallow / Mid / Final / Random Probes (identical probe architecture!)
            for dk, ok in (
                ("shallow", "shallow_probe_uav"),
                ("mid", "mid_probe_uav"),
                ("final", "final_probe_uav"),
                ("random", "random_probe_uav"),
            ):
                adp, prb = train_linear_or_mlp_probe(batches_tr[dk], latent_dim=96, epochs=epochs, seed=sd_int, device=compute_dev)
                with torch.no_grad():
                    x_ev = torch.from_numpy(batches_ev[dk].region_feat[batches_ev[dk].modality == "uav_rgb"]).to(compute_dev)
                    pr = prb(adp(x_ev))
                    if hasattr(prb, "denormalize_preds"):
                        pr = prb.denormalize_preds(pr)
                    pred_u = pr.cpu().numpy()[:, 3]
                depth_seed_rows[ok].append(_compute_metrics(ev_slips, pred_u, train_med))

        # Aggregate per-backbone metrics
        def agg_slip(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
            aucs = [r["roc_auc"] for r in rows if r["roc_auc"] is not None]
            return {
                "roc_auc_mean": round(float(np.mean(aucs)), 4) if aucs else None,
                "roc_auc_std": round(float(np.std(aucs)), 4) if aucs else None,
                "r2_mean": round(float(np.mean([r["r2"] for r in rows])), 4),
                "mae_mean": round(float(np.mean([r["mae"] for r in rows])), 4),
            }

        def agg_ret(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
            return {
                sec: {m: round(float(np.mean([r[sec][m] for r in rows])), 4) for m in ("recall_at_1", "recall_at_5", "mrr")}
                for sec in ("pure_feature", "indep_gps_anchored")
            }

        def agg_recal(seed_list: List[Dict[str, Any]]) -> Dict[str, Any]:
            out_k: Dict[str, Any] = {}
            for k in k_values:
                kk = f"k_{k}"
                out_k[kk] = {}
                for coh in ("full_causal_stream_n26", "shared_full_history_cohort_t8_25_n18"):
                    out_k[kk][coh] = {}
                    for m in ("experience_store_retriever", "ffm_plus_episodic_residual", "ffm_plus_online_mean_bias", "blind_running_mean_control"):
                        aucs = [r["by_k"][kk][coh][m]["roc_auc"] for r in seed_list if r["by_k"][kk][coh][m]["roc_auc"] is not None]
                        out_k[kk][coh][m] = {
                            "r2_mean": round(float(np.mean([r["by_k"][kk][coh][m]["r2"] for r in seed_list])), 4),
                            "mae_mean": round(float(np.mean([r["by_k"][kk][coh][m]["mae"] for r in seed_list])), 4),
                            "roc_auc_mean": round(float(np.mean(aucs)), 4) if aucs else None,
                            "bias_mean": round(float(np.mean([r["by_k"][kk][coh][m]["bias_mean"] for r in seed_list])), 4),
                        }
            return {
                "causal_ordering_verified": True,
                "retriever_median_latency_ms": round(float(np.mean([r["retriever_median_latency_ms"] for r in seed_list])), 4),
                "by_k": out_k,
            }

        raw_refs = {}
        for tag, (qu, gu) in (
            ("raw_mid_cosine", (ev_uav_f["mid"], ev_ugv_f["mid"])),
            ("raw_shallow_cosine", (ev_uav_f["shallow"], ev_ugv_f["shallow"])),
            ("raw_final_cosine", (ev_uav_f["final"], ev_ugv_f["final"])),
            ("raw_random_cosine", (ev_uav_rnd, ev_ugv_rnd)),
        ):
            s = _cosine_sim_matrix(qu, gu)
            raw_refs[tag] = {
                "pure_feature": _compute_retrieval_metrics(s),
                "indep_gps_anchored": _compute_retrieval_metrics(0.5 * s_anc_indep + 0.5 * s),
            }

        backbone_reports[bb_name] = {
            "available": True,
            "resolved_arch": resolved_arch,
            "input_mode": "rgb_3ch_matched_to_agtcv_rgb",
            "elapsed_seconds": round(time.perf_counter() - tb0, 2),
            "backend_source": pre_src,
            "random_source": rnd_src,
            "depth_indices": depth_idx,
            "depth_fractions_actual": depth_frac,
            "feature_dim": feat_dim,
            "pq8_wire_roundtrip_verified": bool(pq8_wire_ok),
            "erank_diagnostics": erank,
            "depth_sweep_zero_shot_slip": {k: agg_slip(v) for k, v in depth_seed_rows.items()},
            "crossview_retrieval_90deg": {
                **{k: agg_ret(v) for k, v in ret_seed_rows.items()},
                "uncompressed_references": raw_refs,
                "indep_gps_anchor_only_control": indep_anchor_only,
            },
            "causal_episodic_recalibration": {
                "unconstrained_mlp_ffm_pq8": agg_recal(recal_seeds["unconstrained_mlp_ffm_pq8"]),
                "pca_residual_lowrank_ffm_pq8": agg_recal(recal_seeds["pca_residual_lowrank_ffm_pq8"]),
            },
        }

    # Equal per-region JPEG baseline (16 crops/frame: 640 B & 448 B)
    jpeg_baselines = {
        "crops_per_frame_assumed": 16,
        "jpeg_10kb_per_region_640b": _eval_equal_byte_jpeg_slip(tr_uav_crops[tr_valid], tr_slips[tr_valid], ev_uav_crops, ev_slips, train_med, 10240 // 16, seeds, compute_dev),
        "jpeg_7kb_per_region_448b": _eval_equal_byte_jpeg_slip(tr_uav_crops[tr_valid], tr_slips[tr_valid], ev_uav_crops, ev_slips, train_med, 7168 // 16, seeds, compute_dev),
    }

    report = {
        "benchmark": "Phase 1 Real-World AGT-CV 4-Backbone Sweep (Depth Sweet Spot + Low-Rank PQ-8 + Causal Episodic Recalibration)",
        "provenance": meta.get("provenance"),
        "is_synthetic": False,
        "independent_sensor_observations": True,
        "execution_env": "colab_a100_worker" if IS_COLAB_WORKER else "local_bld",
        "device": str(compute_dev),
        "gpu_name": torch.cuda.get_device_name(0) if compute_dev.type == "cuda" else None,
        "effective_nice": int(eff_nice),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "seeds": [int(s) for s in seeds],
        "epochs": int(epochs),
        "bundle_meta": meta,
        "indep_uav_vs_ugv_gps_sep_m": {
            "min": round(float(np.min(gps_sep_diag)), 2),
            "median": round(float(np.median(gps_sep_diag)), 2),
            "max": round(float(np.max(gps_sep_diag)), 2),
        },
        "bandwidth_audit": verify_bandwidth_envelope(num_regions_pq8=50, num_regions_int8=64, latent_dim=96, broadcast_hz=5.0),
        "equal_byte_jpeg_baselines": jpeg_baselines,
        "backbones": backbone_reports,
    }
    _atomic_write_json(out_report, report)
    return report


# ---------------------------------------------------------------------------
# Part 3: Colab A100 Tarball Packager & Orchestrator
# ---------------------------------------------------------------------------

def _resolve_colab_session(session_name: str) -> Dict[str, Any]:
    if not SESSION_NAME_RE.fullmatch(session_name):
        raise ValueError(f"Invalid session name: {session_name!r}")
    pool_status = DEFAULT_DAEMON_DIR / "pool" / session_name / "status.json"
    default_status = DEFAULT_DAEMON_DIR / "status.json"
    status_path = pool_status if pool_status.is_file() else default_status
    if not status_path.is_file():
        raise FileNotFoundError(f"Daemon status.json not found for {session_name}: {status_path}")
    data = json.loads(status_path.read_text(encoding="utf-8"))
    if str(data.get("session_name")) != session_name:
        raise ValueError(f"Status file {status_path} belongs to {data.get('session_name')!r}, not {session_name!r}")
    state = str(data.get("state", "UNKNOWN"))
    vram = int(data.get("allocated_vram_mib") or 0)
    cfg = _require_nas_path(Path(str(data.get("colab_config_path") or (DEFAULT_DAEMON_DIR / "colab_sessions.json"))))
    return {
        "session_name": session_name,
        "status_path": str(status_path),
        "colab_config_path": str(cfg),
        "state": state,
        "allocated_gpu": data.get("allocated_gpu"),
        "allocated_vram_mib": vram,
        "ready": (state in LIVE_SESSION_STATES and vram >= HARD_MIN_COLAB_VRAM_MIB),
    }


def build_colab_upload_tarball(bundle_path: Path, out_tar_gz: Path) -> Dict[str, Any]:
    """Package lean code + compact 50-pair real AGT-CV bundle into NAS scratch tarball."""
    safe_tar = _require_nas_path(out_tar_gz)
    safe_bundle = _require_nas_path(bundle_path)
    safe_tar.parent.mkdir(parents=True, exist_ok=True)
    if not safe_bundle.is_file():
        raise FileNotFoundError(f"Patch bundle not found: {safe_bundle}")

    include_rels = [
        "u_physreuse/__init__.py",
        "u_physreuse/perception/__init__.py",
        "u_physreuse/perception/midlayer_extractor.py",
        "u_physreuse/alignment/__init__.py",
        "u_physreuse/alignment/ffm_pq8_aligner.py",
        "u_physreuse/eval/__init__.py",
        "u_physreuse/eval/go_no_go_gates.py",
        "u_physreuse/memory/__init__.py",
        "u_physreuse/memory/experience_retriever.py",
        "u_physreuse/memory/proprio_dynamics.py",
        "u_physreuse/sim/__init__.py",
        "u_physreuse/sim/universal_scene.py",
        "u_physreuse/sim/env_mesh_library.py",
        "u_physreuse/sim/robot_mesh_library.py",
        "configs/u_physreuse/embodiment_cohort.yaml",
        "scripts/u_physreuse/run_real_agtcv_multibackbone_colab.py",
    ]

    tmp_tar = safe_tar.with_suffix(".tar.gz.tmp")
    with tarfile.open(tmp_tar, "w:gz") as tf:
        for rel in include_rels:
            p = PROJECT_ROOT / rel
            if not p.is_file():
                raise FileNotFoundError(f"Required package file missing: {p}")
            tf.add(p, arcname=rel)
        tf.add(safe_bundle, arcname="data/agtcv_real_patches_50.npz")
    os.replace(tmp_tar, safe_tar)
    return {
        "tar_path": str(safe_tar),
        "size_mb": round(safe_tar.stat().st_size / 1e6, 3),
        "sha256": hashlib.sha256(safe_tar.read_bytes()).hexdigest(),
        "num_files": len(include_rels) + 1,
    }


def _run_colab_exec(session_info: Dict[str, Any], code: str, timeout_s: int = 600, max_attempts: int = 2) -> str:
    """Pipe Python code via stdin into `colab exec -s <session> --timeout <int>` with retry & traceback guard."""
    colab_home = DEFAULT_DAEMON_DIR / "colab_home"
    cmd_str = (
        f"source {shlex.quote(str(DEFAULT_PROXY_SCRIPT))} && proxy_on && "
        f"HOME={shlex.quote(str(colab_home))} "
        f"{shlex.quote(str(DEFAULT_COLAB_BIN))} --config {shlex.quote(session_info['colab_config_path'])} "
        f"exec -s {shlex.quote(session_info['session_name'])} --timeout {int(timeout_s)}"
    )
    last_err: Optional[Exception] = None
    for attempt in range(max_attempts):
        try:
            res = subprocess.run(
                ["bash", "-lc", cmd_str],
                input=code,
                capture_output=True,
                text=True,
                timeout=timeout_s + 60,
            )
            combined = (res.stdout or "") + "\n" + (res.stderr or "")
            if res.returncode != 0:
                raise RuntimeError(f"colab exec rc={res.returncode}:\n{combined[-1200:]}")
            if "Traceback (most recent call last):" in combined:
                raise RuntimeError(f"Remote Python traceback detected in colab exec:\n{combined[-1200:]}")
            return res.stdout or ""
        except Exception as exc:
            last_err = exc
            if attempt + 1 >= max_attempts:
                raise
            time.sleep(2.0)
    raise RuntimeError(f"colab exec failed after {max_attempts} attempts: {last_err}")


def orchestrate_colab_run(
    session_name: str,
    bundle_path: Path,
    out_report: Path,
    backbones: Sequence[str],
    seeds: Sequence[int],
    epochs: int,
    dry_run: bool = False,
) -> Dict[str, Any]:
    session_info = _resolve_colab_session(session_name)
    tar_path = SCRATCH_ROOT / "colab_staging" / "agtcv_multibackbone_bundle.tar.gz"
    tar_info = build_colab_upload_tarball(bundle_path, tar_path)

    if dry_run:
        return {"mode": "dry_run", "session": session_info, "tarball": tar_info, "backbones": list(backbones), "seeds": list(seeds), "epochs": int(epochs)}

    if not session_info["ready"]:
        raise RuntimeError(f"Colab session {session_name} is not ready (>=38 GiB GPU required): {session_info}")

    run_token = uuid.uuid4().hex[:12]
    remote_tar = f"{REMOTE_WORKDIR}/bundle.tar.gz"
    remote_out = f"{REMOTE_WORKDIR}/report.json"

    # 1. Clean stale remote bundle & report.json before upload (P0 #4: never read stale report!)
    init_out = _run_colab_exec(
        session_info,
        (
            f"import os\n"
            f"os.makedirs({REMOTE_WORKDIR!r}, exist_ok=True)\n"
            f"for p in ({remote_tar!r}, {remote_out!r}):\n"
            f"    if os.path.exists(p): os.remove(p)\n"
            f"print('INIT_OK:{run_token}')\n"
        ),
        timeout_s=120,
    )
    if f"INIT_OK:{run_token}" not in init_out:
        raise RuntimeError(f"Remote init token missing: {init_out[-400:]}")

    # 2. Chunked base64 upload via stdin (<=650 KB raw per chunk; ZERO argv limit!)
    raw = Path(tar_info["tar_path"]).read_bytes()
    chunk_bytes = 650 * 1024
    for idx in range(0, len(raw), chunk_bytes):
        b64 = base64.b64encode(raw[idx : idx + chunk_bytes]).decode("ascii")
        chunk_out = _run_colab_exec(
            session_info,
            (
                f"import base64\n"
                f"with open({remote_tar!r}, 'ab') as f:\n"
                f"    f.write(base64.b64decode({b64!r}))\n"
                f"print('CHUNK_OK:{idx}')\n"
            ),
            timeout_s=180,
        )
        if f"CHUNK_OK:{idx}" not in chunk_out:
            raise RuntimeError(f"Chunk {idx} confirmation missing: {chunk_out[-400:]}")

    # 3. Verify SHA-256, unpack, and execute tensor-only 4-backbone worker on A100
    exec_code = f"""
import hashlib, os, subprocess, sys, tarfile
tar_p = {remote_tar!r}
out_p = {remote_out!r}
sha = hashlib.sha256(open(tar_p, 'rb').read()).hexdigest()
assert sha == {tar_info['sha256']!r}, f'SHA mismatch: {{sha}}'
with tarfile.open(tar_p, 'r:gz') as tf:
    tf.extractall({REMOTE_WORKDIR!r})
env = dict(os.environ)
env['U_PHYSREUSE_COLAB_WORKER'] = '1'
env['PYTHONPATH'] = {REMOTE_WORKDIR!r}
cmd = [
    sys.executable, '-B', {REMOTE_WORKDIR + '/scripts/u_physreuse/run_real_agtcv_multibackbone_colab.py'!r},
    '--worker-bundle', {REMOTE_WORKDIR + '/data/agtcv_real_patches_50.npz'!r},
    '--worker-out', out_p,
    '--backbones', *{list(backbones)!r},
    '--seeds', *{list(str(int(s)) for s in seeds)!r},
    '--epochs', {str(int(epochs))!r},
    '--allow-remote-download',
]
res = subprocess.run(cmd, cwd={REMOTE_WORKDIR!r}, env=env, capture_output=True, text=True)
print(res.stdout[-2500:])
if res.returncode != 0:
    print(res.stderr[-2500:], file=sys.stderr)
    raise RuntimeError(f'Worker failed rc={{res.returncode}}')
assert os.path.isfile(out_p) and os.path.getsize(out_p) > 0, 'Worker did not produce report.json'
print('WORKER_DONE:{run_token}')
"""
    worker_out = _run_colab_exec(session_info, exec_code, timeout_s=900, max_attempts=1)
    if f"WORKER_DONE:{run_token}" not in worker_out:
        raise RuntimeError(f"Remote worker completion token missing:\n{worker_out[-1000:]}")

    # 4. Download fresh report via base64 stdout marker and atomically write to NAS
    dl_out = _run_colab_exec(
        session_info,
        (
            f"import base64\n"
            f"b = base64.b64encode(open({remote_out!r}, 'rb').read()).decode('ascii')\n"
            f"print('REPORT_B64_BEGIN:{run_token}')\n"
            f"print(b)\n"
            f"print('REPORT_B64_END:{run_token}')\n"
        ),
        timeout_s=180,
    )
    m = re.search(rf"REPORT_B64_BEGIN:{run_token}\s+([A-Za-z0-9+/=\s]+?)\s+REPORT_B64_END:{run_token}", dl_out)
    if not m:
        raise RuntimeError(f"Could not locate base64 report payload in Colab output:\n{dl_out[-600:]}")
    report_obj = json.loads(base64.b64decode("".join(m.group(1).split())).decode("utf-8"))
    report_obj["colab_session_name"] = session_name
    _atomic_write_json(out_report, report_obj)
    return report_obj


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-World AGT-CV 4-Backbone Colab A100 + Local Runner")
    parser.add_argument("--ga3t-root", type=Path, default=DEFAULT_GA3T_ROOT)
    parser.add_argument("--bundle-path", type=Path, default=DEFAULT_BUNDLE_PATH)
    parser.add_argument("--report-path", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--backbones", type=str, nargs="+", default=list(DEFAULT_BACKBONES))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--lookahead-m", type=float, default=3.5)
    parser.add_argument("--build-bundle-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--local-smoke", action="store_true", help="Run local clip_vit_b32 verification into scratch")
    parser.add_argument("--colab-session", type=str, default="u_physreuse_a100")
    parser.add_argument("--worker-bundle", type=Path, default=None, help="Internal tensor-only worker mode")
    parser.add_argument("--worker-out", type=Path, default=None)
    parser.add_argument("--allow-remote-download", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    if args.worker_bundle is not None:
        if args.worker_out is None:
            raise ValueError("--worker-out is required with --worker-bundle")
        rep = evaluate_agtcv_multibackbone_bundle(
            bundle_path=args.worker_bundle,
            out_report=args.worker_out,
            backbones=args.backbones,
            seeds=args.seeds,
            epochs=args.epochs,
            allow_remote_download=args.allow_remote_download,
            device=args.device,
        )
        print(json.dumps({"status": "ok", "device": rep["device"], "elapsed_seconds": rep["elapsed_seconds"], "backbones": list(rep["backbones"].keys())}))
        return

    meta = build_agtcv_patch_bundle(
        ga3t_root=args.ga3t_root,
        out_bundle=args.bundle_path,
        lookahead_m=args.lookahead_m,
    )
    if args.build_bundle_only:
        print(json.dumps({"mode": "build_bundle_only", "bundle": meta}, indent=2))
        return

    if args.local_smoke:
        rep = evaluate_agtcv_multibackbone_bundle(
            bundle_path=args.bundle_path,
            out_report=DEFAULT_SMOKE_REPORT_PATH,
            backbones=["clip_vit_b32"],
            seeds=args.seeds,
            epochs=min(args.epochs, 40),
            allow_remote_download=False,
            device=args.device,
        )
        print(json.dumps({"mode": "local_smoke", "bundle": meta, "smoke_report": str(DEFAULT_SMOKE_REPORT_PATH), "clip_vit_b32": rep["backbones"]["clip_vit_b32"]["depth_sweep_zero_shot_slip"]}, indent=2))
        return

    out = orchestrate_colab_run(
        session_name=args.colab_session,
        bundle_path=args.bundle_path,
        out_report=args.report_path,
        backbones=args.backbones,
        seeds=args.seeds,
        epochs=args.epochs,
        dry_run=args.dry_run,
    )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
