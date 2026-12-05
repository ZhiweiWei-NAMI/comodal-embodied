#!/usr/bin/env python3
"""Phase 1 Real-World Aha Moments Validation on Disjoint AGT-CV / GA3T Sites.

Validates two real-world field findings discovered on Wissahickon (Site 1) -> Fairmount (Site 2, 8.2 km):
1. Aha Moment #3 (Causal Online Episodic Proprioceptive Recalibration):
   On strictly timestamp-ordered Site 2 frames (frame `t` sees ONLY past contacts `j < t`,
   ZERO future leakage), feeds frozen `mid_ffm_pq8` features + `k in {0, 1, 3, 5, 8}` causal
   past Husky proprioceptive contacts into Astra-PASS `CrossEmbodimentExperienceStore` &
   `CrossEmbodimentExperienceRetriever` and online residual recalibrators, tracking the exact
   learning curve of `R^2`, `MAE`, and `ROC-AUC`.
2. Aha Moment #4 (Regularized Low-Rank / PCA-Residual FFM for Small-N Single-Site Training):
   Compares unconstrained MLP FFM vs unsupervised PCA/SVD basis PQ-8 vs PCA-anchored low-rank
   residual FFM (`r=8`, InfoNCE + standardized slip + L2 residual penalty + bit-exact PQ-8) on
   `N=24` Site-1 pairs for `~90 deg` pure-feature UAV->Husky retrieval (`R@1, R@5, MRR`),
   independent UAV-GPS anchored retrieval, and cross-site slip predictability (`ROC-AUC, R^2, MAE`).

Guardrails:
- ZERO writes to / (all caches/temp/outputs strictly under /mnt/nas/zhiweiw/).
- Unconditional `os.nice(0) >= 10` enforced & verified up front on every device path.
- Local CUDA guarded by `select_compute_device(min_free_vram_gb=4.0, max_vram_gb=12.0)`.
- Offsets UAV terrain query point 3.5 m ahead along Husky heading (avoiding robot chassis crop).
- Uses strictly independent Drone GPS ENU anchors vs Husky KISS-ICP/GPS gallery anchors.
"""

from __future__ import annotations

import os

# Enforce NAS-only cache roots before importing torch/vision libraries
os.environ["HF_HOME"] = "/mnt/nas/zhiweiw/scratch/hf_cache"
os.environ["TORCH_HOME"] = "/mnt/nas/zhiweiw/scratch/torch_cache"
os.environ["TIMM_CACHE_DIR"] = "/mnt/nas/zhiweiw/scratch/timm_cache"
os.environ["OPENCLIP_CACHE_DIR"] = "/mnt/nas/zhiweiw/scratch/openclip_cache"
os.environ["TMPDIR"] = "/mnt/nas/zhiweiw/scratch/tmp"
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

PROJECT_ROOT = Path("/mnt/nas/zhiweiw/projects/embodied_sim").resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from u_physreuse.alignment.ffm_pq8_aligner import (
    CodecPacketizer,
    PQ8Codebook,
    PHYS_SCHEMA_VERSION,
    PHYS_TARGET_NAMES,
    PHYS_TARGET_UNITS,
    StandardFeatureBatch,
    train_ffm_aligner,
    verify_bandwidth_envelope,
)
from u_physreuse.data.dataset_loader import (
    CrossViewPatchSample,
    GA3TAdapter,
    assert_zero_data_leakage,
)
from u_physreuse.eval.go_no_go_gates import compute_roc_auc
from u_physreuse.memory.experience_retriever import (
    CrossEmbodimentExperienceRetriever,
    CrossEmbodimentExperienceStore,
)
from u_physreuse.memory.proprio_dynamics import load_embodiment_mu_16d
from u_physreuse.perception.midlayer_extractor import (
    FrozenMidLayerExtractor,
    configure_safe_cache_env,
    select_compute_device,
)

ALLOWED_NAS_ROOT = Path("/mnt/nas/zhiweiw").resolve()
DEFAULT_GA3T_ROOT = Path("/mnt/nas/zhiweiw/data/public/ga3t")
DEFAULT_REPORT_PATH = PROJECT_ROOT / "assets" / "u_physreuse" / "reports" / "phase1_real_agtcv_episodic_recal.json"
DEFAULT_TRAIN_SITE = "agt_cv_site1_wissahickon"
DEFAULT_EVAL_SITE = "agt_cv_site2_fairmount"
UAV_HFOV_DEG = 73.7


def _require_nas_path(path: Path) -> Path:
    res = path.expanduser().resolve()
    try:
        if os.path.commonpath([str(res), str(ALLOWED_NAS_ROOT)]) != str(ALLOWED_NAS_ROOT):
            raise ValueError(f"Path {res} is outside allowed NAS root {ALLOWED_NAS_ROOT}")
    except ValueError as exc:
        raise ValueError(f"Path {res} is outside allowed NAS root {ALLOWED_NAS_ROOT}") from exc
    return res


def _enforce_nice_ge_10() -> int:
    cur = os.nice(0)
    if cur < 10:
        os.nice(10 - cur)
    eff = os.nice(0)
    if eff < 10:
        raise RuntimeError(f"Failed to enforce os.nice(0) >= 10 (got {eff})")
    return eff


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


def _load_sequence_telemetry(seq_dir: Path) -> Tuple[List[Dict[str, str]], Dict[int, Dict[str, str]], float, float]:
    """Load real drone & husky telemetry CSVs and reference GPS origin for independent ENU anchors."""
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
    lat0 = float(first_h.get("gps_latitude", "0") or 0.0)
    lon0 = float(first_h.get("gps_longitude", "0") or 0.0)
    return drows, hrows, lat0, lon0


def _enrich_sample_telemetry(
    samples: Sequence[CrossViewPatchSample],
    ga3t_dir: Path,
    lookahead_m: float = 3.5,
) -> List[Dict[str, Any]]:
    """Compute forward-offset UAV ground UV (avoiding robot chassis), independent UAV GPS anchor, and IMU phi."""
    seq_cache: Dict[str, Tuple[List[Dict[str, str]], Dict[int, Dict[str, str]], float, float]] = {}
    enriched: List[Dict[str, Any]] = []
    for smp in samples:
        seq_name = str(smp.run_id)
        if seq_name not in seq_cache:
            seq_cache[seq_name] = _load_sequence_telemetry(ga3t_dir / seq_name)
        drows, hrows, lat0, lon0 = seq_cache[seq_name]
        fidx = int(smp.frame_idx)
        dr = drows[min(fidx, len(drows) - 1)]
        hr = hrows.get(fidx, hrows[min(hrows.keys())])

        assert smp.uav_rgb_path is not None and smp.uav_rgb_uv is not None
        with Image.open(smp.uav_rgb_path) as im_u:
            uw, uh = im_u.size

        # Offset UAV terrain query point `lookahead_m` ahead along Husky heading to view actual terrain ahead
        drone_hdg = float(dr.get("gimbal_heading(degrees)", dr.get("compass_heading(degrees)", "0")) or 0.0)
        husky_hdg = float(hr.get("track_true_deg", str(drone_hdg)) or drone_hdg)
        alt_m = max(2.0, float(smp.altitude_m))
        fx = (uw / 2.0) / math.tan(math.radians(UAV_HFOV_DEG / 2.0))
        px_per_m = fx / alt_m
        rel_rad = math.radians(husky_hdg - drone_hdg)
        du = lookahead_m * math.sin(rel_rad) * px_per_m
        dv = -lookahead_m * math.cos(rel_rad) * px_per_m
        u_fwd = float(np.clip(float(smp.uav_rgb_uv[0]) + du, 112.0, uw - 113.0))
        v_fwd = float(np.clip(float(smp.uav_rgb_uv[1]) + dv, 112.0, uh - 113.0))

        # Strictly independent Drone GPS ENU anchor vs Husky GPS ENU anchor (fail-closed on missing GPS!)
        dlat_s, dlon_s = dr.get("latitude", ""), dr.get("longitude", "")
        if not dlat_s or not dlon_s:
            raise ValueError(f"Missing Drone GPS latitude/longitude for {seq_name} frame {fidx}")
        dlat, dlon = float(dlat_s), float(dlon_s)
        if not (math.isfinite(dlat) and math.isfinite(dlon)):
            raise ValueError(f"Non-finite Drone GPS ({dlat}, {dlon}) for {seq_name} frame {fidx}")
        uav_east = (dlon - lon0) * 111320.0 * math.cos(math.radians(lat0))
        uav_north = (dlat - lat0) * 110540.0
        uav_anchor_xyz = np.array([uav_east, uav_north, 0.0], dtype=np.float32)

        # Independent Husky GPS ENU anchor (same ENU frame as Drone GPS for honest GPS-based retrieval)
        hlat_s, hlon_s = hr.get("gps_latitude", ""), hr.get("gps_longitude", "")
        if not hlat_s or not hlon_s:
            raise ValueError(f"Missing Husky GPS latitude/longitude for {seq_name} frame {fidx}")
        hlat, hlon = float(hlat_s), float(hlon_s)
        if not (math.isfinite(hlat) and math.isfinite(hlon)):
            raise ValueError(f"Non-finite Husky GPS ({hlat}, {hlon}) for {seq_name} frame {fidx}")
        h_east = (hlon - lon0) * 111320.0 * math.cos(math.radians(lat0))
        h_north = (hlat - lat0) * 110540.0
        ugv_gps_anchor_xyz = np.array([h_east, h_north, 0.0], dtype=np.float32)

        # Real Husky IMU proprioception -> deterministic 32D phi_hat vector
        ax = float(hr.get("imu_linear_acceleration_x", "0") or 0.0)
        ay = float(hr.get("imu_linear_acceleration_y", "0") or 0.0)
        az = float(hr.get("imu_linear_acceleration_z", "9.81") or 9.81) - 9.81
        gx = float(hr.get("imu_angular_velocity_x", "0") or 0.0)
        gy = float(hr.get("imu_angular_velocity_y", "0") or 0.0)
        gz = float(hr.get("imu_angular_velocity_z", "0") or 0.0)
        spd = float(hr.get("speed_mps", "0") or 0.0)
        cvx = float(hr.get("cmd_vel_linear_x", "0") or 0.0)
        mz = abs(az)
        mw = math.sqrt(gx * gx + gy * gy + gz * gz)
        raw_prop = np.array([ax, ay, az, gx, gy, gz, spd, cvx], dtype=np.float32)
        phi_32 = np.tile(raw_prop, 4).astype(np.float32)
        phi_norm = float(np.linalg.norm(phi_32))
        if phi_norm > 1e-6:
            phi_32 = phi_32 / phi_norm

        enriched.append(
            {
                "uav_fwd_uv": (u_fwd, v_fwd),
                "uav_anchor_xyz": uav_anchor_xyz,
                "ugv_gps_anchor_xyz": ugv_gps_anchor_xyz,
                "phi_32": phi_32,
                "imu_mz": float(mz),
                "imu_mw": float(mw),
            }
        )
    return enriched


def _crop_and_resize_rgb(
    img_path: Path,
    uv: Tuple[float, float],
    raw_window_hw: Tuple[int, int],
    out_hw: Tuple[int, int],
) -> np.ndarray:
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


def _pool_patch_grid_diag(spatial_bchw: torch.Tensor) -> np.ndarray:
    arr = spatial_bchw.detach().cpu().numpy().astype(np.float32)
    flat = arr.reshape(arr.shape[0], arr.shape[1], -1)
    return np.concatenate([flat.mean(axis=-1), flat.std(axis=-1)], axis=-1).astype(np.float32)


def _extract_depth_features(
    extractor: FrozenMidLayerExtractor,
    patches_rgb: Sequence[np.ndarray],
    batch_size: int = 16,
) -> Dict[str, np.ndarray]:
    buckets: Dict[str, List[np.ndarray]] = {"shallow": [], "mid": [], "final": []}
    for start in range(0, len(patches_rgb), batch_size):
        batch_arr = np.stack(patches_rgb[start : start + batch_size], axis=0)
        res = extractor.extract_multidepth(batch_arr)
        for k in ("shallow", "mid", "final"):
            arr = _pool_patch_grid_diag(res[k])
            if not np.all(np.isfinite(arr)):
                raise RuntimeError(f"Non-finite feature in {k}")
            buckets[k].append(arr)
    return {k: np.concatenate(v, axis=0).astype(np.float32) for k, v in buckets.items()}


def _build_standard_batch(
    samples: Sequence[CrossViewPatchSample],
    enriched: Sequence[Dict[str, Any]],
    uav_feats: np.ndarray,
    ugv_feats: np.ndarray,
    slip_threshold: float,
) -> StandardFeatureBatch:
    n = len(samples)
    total = 2 * n
    feat_dim = int(uav_feats.shape[1])
    region_feat = np.empty((total, feat_dim), dtype=np.float32)
    region_feat[0::2] = uav_feats
    region_feat[1::2] = ugv_feats

    anchor_xyz = np.empty((total, 3), dtype=np.float32)
    anchor_radius = np.empty((total,), dtype=np.float32)
    modality = np.empty((total,), dtype=object)
    oracle_semantic = np.empty((total,), dtype=object)
    latent_phys_targets = np.zeros((total, 4), dtype=np.float32)
    latent_phys_valid_mask = np.zeros((total, 4), dtype=np.bool_)
    hazard_label = np.zeros((total,), dtype=np.int64)
    hazard_label_mask = np.zeros((total,), dtype=np.bool_)
    view_angle_deg = np.empty((total,), dtype=np.float32)
    altitude_m = np.empty((total,), dtype=np.float32)
    run_id = np.empty((total,), dtype=object)
    site_id = np.empty((total,), dtype=object)
    sample_id = np.empty((total,), dtype=object)
    patch_pair_id = np.empty((total,), dtype=object)
    source_frame_path = np.empty((total,), dtype=object)

    for i, (smp, enr) in enumerate(zip(samples, enriched)):
        for offset, mod_name in ((0, "uav_rgb"), (1, "ugv_rgb")):
            row = 2 * i + offset
            # Strictly independent anchors: Drone GPS ENU for UAV, Husky GPS ENU for UGV
            anchor_xyz[row] = enr["uav_anchor_xyz"] if offset == 0 else enr["ugv_gps_anchor_xyz"]
            anchor_radius[row] = float(smp.anchor_radius_m)
            modality[row] = mod_name
            oracle_semantic[row] = str(smp.oracle_semantic)
            view_angle_deg[row] = float(smp.view_angle_deg)
            altitude_m[row] = float(smp.altitude_m)
            run_id[row] = str(smp.run_id)
            site_id[row] = str(smp.site_id)
            sample_id[row] = f"{smp.sample_id}__{mod_name}"
            patch_pair_id[row] = str(smp.patch_pair_id)
            source_frame_path[row] = str(smp.uav_rgb_path if offset == 0 else smp.ugv_fpv_rgb_path)
            if smp.slip_risk is not None and math.isfinite(float(smp.slip_risk)):
                sr = float(smp.slip_risk)
                latent_phys_targets[row, 3] = sr
                latent_phys_valid_mask[row, 3] = True
                hazard_label[row] = int(sr >= slip_threshold)
                hazard_label_mask[row] = True

    return StandardFeatureBatch.from_dict(
        {
            "anchor_xyz": anchor_xyz,
            "anchor_radius": anchor_radius,
            "region_feat": region_feat,
            "modality": np.asarray(modality, dtype=str),
            "oracle_semantic": np.asarray(oracle_semantic, dtype=str),
            "latent_phys_targets": latent_phys_targets,
            "latent_phys_valid_mask": latent_phys_valid_mask,
            "hazard_label": hazard_label,
            "hazard_label_mask": hazard_label_mask,
            "view_angle_deg": view_angle_deg,
            "altitude_m": altitude_m,
            "run_id": np.asarray(run_id, dtype=str),
            "site_id": np.asarray(site_id, dtype=str),
            "sample_id": np.asarray(sample_id, dtype=str),
            "patch_pair_id": np.asarray(patch_pair_id, dtype=str),
            "source_frame_path": np.asarray(source_frame_path, dtype=str),
            "phys_schema_version": PHYS_SCHEMA_VERSION,
            "phys_target_names": list(PHYS_TARGET_NAMES),
            "phys_target_units": dict(PHYS_TARGET_UNITS),
        }
    )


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


def _fit_site1_svd_basis(x_uav_tr: np.ndarray, x_ugv_tr: np.ndarray, latent_dim: int = 96) -> Tuple[np.ndarray, np.ndarray]:
    """Fit unsupervised orthogonal SVD basis strictly on Site 1 UAV + UGV features (zero eval leakage)."""
    x_all = np.concatenate([x_uav_tr, x_ugv_tr], axis=0).astype(np.float64)
    mu = x_all.mean(axis=0, keepdims=True)
    xc = x_all - mu
    # Compact SVD; pad with random orthonormal complement if N < latent_dim so output is exact R^96
    _u, _s, vt = np.linalg.svd(xc, full_matrices=False)
    k_avail = min(latent_dim, vt.shape[0])
    basis = np.zeros((latent_dim, x_all.shape[1]), dtype=np.float64)
    basis[:k_avail] = vt[:k_avail]
    if k_avail < latent_dim:
        rng = np.random.default_rng(2026)
        extra = rng.standard_normal((latent_dim - k_avail, x_all.shape[1]))
        # Project out existing basis and QR-orthonormalize
        extra = extra - (extra @ basis[:k_avail].T) @ basis[:k_avail]
        q, _ = np.linalg.qr(extra.T)
        basis[k_avail:] = q.T[: (latent_dim - k_avail)]
    return mu.astype(np.float32).reshape(-1), basis.astype(np.float32)


def _ridge_fit_predict(
    z_tr: np.ndarray,
    y_tr: np.ndarray,
    z_ev: np.ndarray,
    reg_lambda: float = 10.0,
) -> Tuple[np.ndarray, np.ndarray]:
    zt = np.asarray(z_tr, dtype=np.float64)
    ze = np.asarray(z_ev, dtype=np.float64)
    yt = np.asarray(y_tr, dtype=np.float64)
    mu_z = zt.mean(axis=0)
    sd_z = np.maximum(zt.std(axis=0), 1e-6)
    ztn = (zt - mu_z) / sd_z
    zen = (ze - mu_z) / sd_z
    mu_y = float(yt.mean())
    a = ztn.T @ ztn + float(reg_lambda) * np.eye(ztn.shape[1], dtype=np.float64)
    w = np.linalg.solve(a, ztn.T @ (yt - mu_y))
    return (ztn @ w + mu_y).astype(np.float32), (zen @ w + mu_y).astype(np.float32)


class PCAResidualLowRankFFM(nn.Module):
    """PCA-anchored low-rank residual FFM designed to prevent small-N single-site adapter overfitting.

    z_m(x) = normalize(P_pca (x - mu_pca) + gamma * B_m @ A_m (x - mu_pca))
    At gamma=0 this reduces exactly to the frozen SVD basis of mid-layer features (preserving
    zero-shot cross-view geometry), while rank-r adapters learn only regularized cross-view
    and physical slip directions supported by small-N data.
    """

    def __init__(
        self,
        mu_pca: np.ndarray,
        basis_pca: np.ndarray,
        rank: int = 8,
        init_gamma: float = 0.15,
    ) -> None:
        super().__init__()
        latent_dim, in_dim = basis_pca.shape
        self.latent_dim = int(latent_dim)
        self.register_buffer("mu_pca", torch.from_numpy(mu_pca.astype(np.float32)))
        self.register_buffer("basis_pca", torch.from_numpy(basis_pca.astype(np.float32)))  # (96, 1536)

        self.adapters_a = nn.ModuleDict(
            {
                "uav_rgb": nn.Linear(in_dim, rank, bias=False),
                "ugv_rgb": nn.Linear(in_dim, rank, bias=False),
            }
        )
        self.adapters_b = nn.ModuleDict(
            {
                "uav_rgb": nn.Linear(rank, latent_dim, bias=False),
                "ugv_rgb": nn.Linear(rank, latent_dim, bias=False),
            }
        )
        for mod in ("uav_rgb", "ugv_rgb"):
            nn.init.normal_(self.adapters_a[mod].weight, std=0.02)
            nn.init.zeros_(self.adapters_b[mod].weight)
        self.gamma = nn.Parameter(torch.tensor(float(init_gamma), dtype=torch.float32))
        self.slip_head = nn.Linear(latent_dim, 1)
        self.codebook = PQ8Codebook(latent_dim=latent_dim, num_subspaces=8, num_codewords=1024)

    def encode_mod(self, x: torch.Tensor, modality: str, quantize: bool = False) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        xc = x - self.mu_pca
        base = F.linear(xc, self.basis_pca)
        base_n = F.normalize(base, dim=-1)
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
    valid_mask_tr: np.ndarray,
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
    vm = torch.from_numpy(valid_mask_tr.astype(np.bool_)).to(device)
    y_valid = y_tr[valid_mask_tr]
    mu_y = float(np.mean(y_valid))
    sd_y = max(float(np.std(y_valid)), 1e-4)
    yn = torch.from_numpy(((y_tr - mu_y) / sd_y).astype(np.float32)).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=5e-2)
    temp = 0.20
    n = xu.shape[0]
    labels = torch.arange(n, device=device)

    model.train()
    for _ in range(epochs):
        zu, _, _ = model.encode_mod(xu, "uav_rgb", quantize=False)
        zg, _, _ = model.encode_mod(xg, "ugv_rgb", quantize=False)
        # Symmetric InfoNCE cross-view alignment loss
        logits = (zu @ zg.T) / temp
        loss_nce = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
        # Physical slip regression on UAV sender features (standardized)
        pred_u = model.slip_head(zu[vm]).squeeze(-1)
        loss_phys = F.mse_loss(pred_u, yn[vm])
        # Explicit L2 residual penalty anchoring z near frozen SVD basis
        xc_u = xu - model.mu_pca
        xc_g = xg - model.mu_pca
        du = model.adapters_b["uav_rgb"](model.adapters_a["uav_rgb"](xc_u))
        dg = model.adapters_b["ugv_rgb"](model.adapters_a["ugv_rgb"](xc_g))
        loss_res = 0.5 * (du.pow(2).mean() + dg.pow(2).mean())

        loss = loss_nce + 1.0 * loss_phys + 0.5 * loss_res
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    # Initialize bit-exact PQ-8 codebook strictly from Site 1 training latents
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
    pred_tr_0: np.ndarray,
    enr_tr: Sequence[Dict[str, Any]],
    z_ev_uav: np.ndarray,
    y_ev: np.ndarray,
    pred_ev_0: np.ndarray,
    enr_ev: Sequence[Dict[str, Any]],
    ev_timestamps: np.ndarray,
    mu_16d: np.ndarray,
    k_values: Sequence[int],
    train_median_thresh: float,
    train_q75_thresh: float,
    tau_shrinkage: float = 2.0,
) -> Dict[str, Any]:
    """Run strictly causal online episodic recalibration on timestamp-sorted Site 2 stream.

    Guarantees ZERO future leakage: for every frame `t`, only past Site 2 contacts `j < t`
    with `ev_timestamps[j] < ev_timestamps[t]` may enter the episodic store / residual estimator.
    """
    n_ev = int(y_ev.shape[0])
    # Verify strict causal monotonic timestamps
    for t in range(1, n_ev):
        if not (ev_timestamps[t] > ev_timestamps[t - 1]):
            raise AssertionError(f"Non-monotonic eval timestamps at t={t}: {ev_timestamps[t-1]} >= {ev_timestamps[t]}")

    # Build reusable long-term memory strictly from Site 1 train contacts
    def make_seeded_store(episodic_cap: int) -> CrossEmbodimentExperienceStore:
        st = CrossEmbodimentExperienceStore(long_term_capacity=2048, episodic_capacity=max(1, episodic_cap))
        for i in range(z_tr_uav.shape[0]):
            if not valid_tr[i]:
                continue
            y4 = np.array(
                [float(y_tr[i]), float(enr_tr[i]["imu_mz"]), float(enr_tr[i]["imu_mw"]), float(y_tr[i] >= train_median_thresh)],
                dtype=np.float32,
            )
            st.add_long_term(z_tr_uav[i].astype(np.float32), mu_16d, enr_tr[i]["phi_32"], y4)
        return st

    k_max = max(int(k) for k in k_values)
    per_k_results: Dict[str, Any] = {}
    latency_ms_samples: List[float] = []

    # Strictly train-derived prior proprioceptive context phi_hat for k=0 / t=0 (ZERO frame-t proprioception!)
    tr_phis = np.stack([enr_tr[i]["phi_32"] for i in range(len(enr_tr)) if valid_tr[i]], axis=0).astype(np.float64)
    prior_phi_32 = tr_phis.mean(axis=0).astype(np.float32)
    prior_phi_norm = float(np.linalg.norm(prior_phi_32))
    if prior_phi_norm > 1e-6:
        prior_phi_32 = prior_phi_32 / prior_phi_norm

    for k in k_values:
        k_int = int(k)
        preds_store = np.zeros((n_ev,), dtype=np.float64)
        preds_ep_res = np.zeros((n_ev,), dtype=np.float64)
        preds_mean_bias = np.zeros((n_ev,), dtype=np.float64)
        preds_blind_mean = np.zeros((n_ev,), dtype=np.float64)

        train_y_mean = float(np.mean(y_tr[valid_tr]))

        for t in range(n_ev):
            # Strictly causal past window: j in [max(0, t - k_int), t)
            past_start = max(0, t - k_int)
            past_idxs = list(range(past_start, t)) if k_int > 0 else []
            if past_idxs:
                assert max(past_idxs) < t, "Causal index violation!"
                assert float(np.max(ev_timestamps[past_idxs])) < float(ev_timestamps[t]), "Causal timestamp violation!"

            # 1. Astra-PASS CrossEmbodimentExperienceStore + CrossEmbodimentExperienceRetriever
            store = make_seeded_store(episodic_cap=max(1, k_int))
            for j in past_idxs:
                y4_j = np.array(
                    [float(y_ev[j]), float(enr_ev[j]["imu_mz"]), float(enr_ev[j]["imu_mw"]), float(y_ev[j] >= train_median_thresh)],
                    dtype=np.float32,
                )
                store.add_episodic(z_ev_uav[j].astype(np.float32), mu_16d, enr_ev[j]["phi_32"], y4_j)

            retriever = CrossEmbodimentExperienceRetriever(
                store=store,
                k_long_term=min(16, max(1, store.active_long_term_count)),
                k_episodic=max(0, min(k_int, len(past_idxs))),
            )
            # Strictly causal query phi_hat: derived ONLY from past_idxs (j < t) or Site-1 prior when empty
            if past_idxs:
                causal_phi = np.mean([enr_ev[j]["phi_32"] for j in past_idxs], axis=0).astype(np.float32)
                c_norm = float(np.linalg.norm(causal_phi))
                query_phi_hat = (causal_phi / c_norm) if c_norm > 1e-6 else prior_phi_32
            else:
                query_phi_hat = prior_phi_32

            rp, ret_res = retriever.query_and_predict(
                z_phys_far=z_ev_uav[t].astype(np.float32),
                mu_b=mu_16d,
                phi_hat=query_phi_hat,
                apply_learned_residual=False,
            )
            preds_store[t] = float(rp.y_hat_phys[0])
            latency_ms_samples.append(float(rp.query_latency_ms))

            # 2. FFM + Similarity-Weighted Causal Episodic Residual (using retrieved episodic similarities)
            if past_idxs:
                n_seen = len(past_idxs)
                alpha = float(n_seen) / float(n_seen + tau_shrinkage)
                z_cur = z_ev_uav[t].astype(np.float64)
                z_cur_n = z_cur / max(float(np.linalg.norm(z_cur)), 1e-8)
                z_past = z_ev_uav[past_idxs].astype(np.float64)
                z_past_n = z_past / np.maximum(np.linalg.norm(z_past, axis=1, keepdims=True), 1e-8)
                sims = z_past_n @ z_cur_n
                w = np.exp((sims - float(np.max(sims))) / 0.25)
                w = w / np.maximum(np.sum(w), 1e-12)
                residuals = y_ev[past_idxs] - pred_ev_0[past_idxs]
                preds_ep_res[t] = float(pred_ev_0[t] + alpha * float(np.sum(w * residuals)))
                preds_mean_bias[t] = float(pred_ev_0[t] + alpha * float(np.mean(residuals)))
                preds_blind_mean[t] = float((1.0 - alpha) * train_y_mean + alpha * float(np.mean(y_ev[past_idxs])))
            else:
                preds_ep_res[t] = float(pred_ev_0[t])
                preds_mean_bias[t] = float(pred_ev_0[t])
                preds_blind_mean[t] = train_y_mean

        per_k_results[f"k_{k_int}"] = {
            "k_past_contacts": k_int,
            "full_causal_stream_n26": {
                "experience_store_retriever": _compute_metrics(y_ev, preds_store, train_median_thresh),
                "ffm_plus_episodic_residual": _compute_metrics(y_ev, preds_ep_res, train_median_thresh),
                "ffm_plus_online_mean_bias": _compute_metrics(y_ev, preds_mean_bias, train_median_thresh),
                "blind_running_mean_control": _compute_metrics(y_ev, preds_blind_mean, train_median_thresh),
            },
            "shared_full_history_cohort_t8_25_n18": {
                "threshold_train_q75": round(train_q75_thresh, 4),
                "experience_store_retriever": _compute_metrics(y_ev[k_max:], preds_store[k_max:], train_q75_thresh),
                "ffm_plus_episodic_residual": _compute_metrics(y_ev[k_max:], preds_ep_res[k_max:], train_q75_thresh),
                "ffm_plus_online_mean_bias": _compute_metrics(y_ev[k_max:], preds_mean_bias[k_max:], train_q75_thresh),
                "blind_running_mean_control": _compute_metrics(y_ev[k_max:], preds_blind_mean[k_max:], train_q75_thresh),
            },
        }

    return {
        "causal_ordering_verified": True,
        "tau_shrinkage": tau_shrinkage,
        "retriever_median_latency_ms": round(float(np.median(latency_ms_samples)), 4) if latency_ms_samples else 0.0,
        "by_k": per_k_results,
    }


def run_episodic_recal_and_lowrank_experiment(
    ga3t_root: Path = DEFAULT_GA3T_ROOT,
    report_path: Path = DEFAULT_REPORT_PATH,
    train_site: str = DEFAULT_TRAIN_SITE,
    eval_site: str = DEFAULT_EVAL_SITE,
    seeds: Sequence[int] = (0, 1, 2),
    epochs: int = 80,
    lookahead_m: float = 3.5,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    configure_safe_cache_env()
    eff_nice = _enforce_nice_ge_10()
    ga3t_dir = _require_nas_path(ga3t_root)
    out_report = _require_nas_path(report_path)
    out_report.parent.mkdir(parents=True, exist_ok=True)
    compute_dev = select_compute_device(prefer_gpu=True, min_free_vram_gb=4.0, max_vram_gb=12.0, requested_device=device)

    # 1. Load 2 geographically disjoint sites via Astra-PASS GA3TAdapter & sort strictly by timestamp
    adapter = GA3TAdapter(ga3t_dir)
    all_samples = adapter.load_samples()
    train_samples = sorted([s for s in all_samples if s.site_id == train_site], key=lambda s: (s.timestamp_s, s.frame_idx))
    eval_samples = sorted([s for s in all_samples if s.site_id == eval_site], key=lambda s: (s.timestamp_s, s.frame_idx))
    if not train_samples or not eval_samples:
        raise RuntimeError(f"Missing samples for {train_site}/{eval_site}")

    leak_audit = assert_zero_data_leakage(
        {"train": train_samples, "eval": eval_samples},
        check_run_isolation=True,
        check_site_isolation=True,
        check_source_frame_isolation=True,
    )

    tr_slips = np.array([float(s.slip_risk) if s.slip_risk is not None else float("nan") for s in train_samples], dtype=np.float64)
    tr_valid = np.isfinite(tr_slips)
    ev_slips = np.array([float(s.slip_risk) for s in eval_samples], dtype=np.float64)
    ev_ts = np.array([float(s.timestamp_s) for s in eval_samples], dtype=np.float64)

    # Strictly train-only thresholds (ZERO eval leakage)
    train_median_thresh = float(np.median(tr_slips[tr_valid]))
    train_q75_thresh = float(np.quantile(tr_slips[tr_valid], 0.75))

    # Enrich telemetry: forward-offset UAV ground UV (3.5m ahead along Husky heading) + independent Drone GPS anchors + IMU phi
    enr_tr = _enrich_sample_telemetry(train_samples, ga3t_dir, lookahead_m=lookahead_m)
    enr_ev = _enrich_sample_telemetry(eval_samples, ga3t_dir, lookahead_m=lookahead_m)

    # Crop exact 96x96 RGB terrain patches (forward-offset UAV ground patch + Husky FPV ground patch)
    crop_hw = (96, 96)
    raw_win = (224, 224)
    tr_uav_crops = np.stack([_crop_and_resize_rgb(s.uav_rgb_path, e["uav_fwd_uv"], raw_win, crop_hw) for s, e in zip(train_samples, enr_tr)], axis=0)
    tr_ugv_crops = np.stack([_crop_and_resize_rgb(s.ugv_fpv_rgb_path, s.ugv_fpv_uv, raw_win, crop_hw) for s in train_samples], axis=0)
    ev_uav_crops = np.stack([_crop_and_resize_rgb(s.uav_rgb_path, e["uav_fwd_uv"], raw_win, crop_hw) for s, e in zip(eval_samples, enr_ev)], axis=0)
    ev_ugv_crops = np.stack([_crop_and_resize_rgb(s.ugv_fpv_rgb_path, s.ugv_fpv_uv, raw_win, crop_hw) for s in eval_samples], axis=0)

    # 2. Extract frozen CLIP ViT-B/32 features (shallow, mid, final) + untrained identical-topology random control
    ext_pre = FrozenMidLayerExtractor(backbone_name="clip_vit_b32", depth_band="mid", untrained_random=False, allow_remote_download=False, device=compute_dev)
    ext_rnd = FrozenMidLayerExtractor(backbone_name="clip_vit_b32", depth_band="mid", untrained_random=True, random_seed=777, device=compute_dev)
    assert type(ext_pre.model) is type(ext_rnd.model)

    tr_uav_f = _extract_depth_features(ext_pre, tr_uav_crops)
    tr_ugv_f = _extract_depth_features(ext_pre, tr_ugv_crops)
    ev_uav_f = _extract_depth_features(ext_pre, ev_uav_crops)
    ev_ugv_f = _extract_depth_features(ext_pre, ev_ugv_crops)
    ev_uav_rnd = _extract_depth_features(ext_rnd, ev_uav_crops)["mid"]
    ev_ugv_rnd = _extract_depth_features(ext_rnd, ev_ugv_crops)["mid"]
    ext_pre.close()
    ext_rnd.close()

    mid_tr_batch = _build_standard_batch(train_samples, enr_tr, tr_uav_f["mid"], tr_ugv_f["mid"], train_median_thresh)
    mid_ev_batch = _build_standard_batch(eval_samples, enr_ev, ev_uav_f["mid"], ev_ugv_f["mid"], train_median_thresh)

    # Site-1 unsupervised SVD orthogonal basis (strictly fit on Site 1, zero eval leakage)
    mu_pca, basis_pca = _fit_site1_svd_basis(tr_uav_f["mid"], tr_ugv_f["mid"], latent_dim=96)
    mu_16d = load_embodiment_mu_16d("sc2i_agv_4wd4ws").astype(np.float32)

    # Independent UAV-GPS vs Husky-GPS distance matrix on Site 2 for honest anchored retrieval
    anc_q = np.stack([e["uav_anchor_xyz"] for e in enr_ev], axis=0).astype(np.float64)
    anc_g = np.stack([e["ugv_gps_anchor_xyz"] for e in enr_ev], axis=0).astype(np.float64)
    gps_sep_diag = np.linalg.norm(anc_q[:, :2] - anc_g[:, :2], axis=1)
    dmat_gps = np.linalg.norm(anc_q[:, None, :2] - anc_g[None, :, :2], axis=-1)
    s_anc_indep = np.exp(-dmat_gps / 10.0)
    indep_anchor_only_ret = _compute_retrieval_metrics(s_anc_indep)

    feat_dim = int(tr_uav_f["mid"].shape[1])
    modality_dims = {"uav_rgb": feat_dim, "ugv_rgb": feat_dim}
    k_values = (0, 1, 3, 5, 8)

    # Accumulators across seeds
    recal_by_seed: Dict[str, List[Dict[str, Any]]] = {"unconstrained_mlp_ffm_pq8": [], "pca_residual_lowrank_ffm_pq8": []}
    exp2_seed_rows: Dict[str, List[Dict[str, Any]]] = {
        "unconstrained_mlp_ffm_pq8": [],
        "pca_frozen_basis_pq8": [],
        "pca_residual_lowrank_ffm_pq8": [],
    }
    pq8_wire_verified = False

    for sd in seeds:
        sd_int = int(sd)

        # --- Method A: Unconstrained MLP FFM + PQ-8 (baseline from #142) ---
        ffm_mlp, _ = train_ffm_aligner(
            train_batch=mid_tr_batch,
            modality_dims=modality_dims,
            latent_dim=96,
            epochs=epochs,
            seed=sd_int,
            device=compute_dev,
        )
        ffm_mlp.eval()
        with torch.no_grad():
            enc_tr_u = ffm_mlp.encode(torch.from_numpy(tr_uav_f["mid"]).to(compute_dev), ["uav_rgb"] * len(train_samples), quantize=True)
            enc_ev_u = ffm_mlp.encode(torch.from_numpy(ev_uav_f["mid"]).to(compute_dev), ["uav_rgb"] * len(eval_samples), quantize=True)
            enc_ev_g = ffm_mlp.encode(torch.from_numpy(ev_ugv_f["mid"]).to(compute_dev), ["ugv_rgb"] * len(eval_samples), quantize=False)
            z_tr_mlp = enc_tr_u["z_phys"].cpu().numpy()
            z_ev_mlp_u = enc_ev_u["z_phys"].cpu().numpy()
            z_ev_mlp_g = enc_ev_g["z_cont"].cpu().numpy()
            p_tr_mlp = ffm_mlp.predict_physics(enc_tr_u["z_phys"]).cpu().numpy()[:, 3]
            p_ev_mlp = ffm_mlp.predict_physics(enc_ev_u["z_phys"]).cpu().numpy()[:, 3]

        sim_mlp = _cosine_sim_matrix(z_ev_mlp_u, z_ev_mlp_g)
        recal_mlp = _run_causal_online_recalibration(
            z_tr_mlp, tr_slips, tr_valid, p_tr_mlp, enr_tr,
            z_ev_mlp_u, ev_slips, p_ev_mlp, enr_ev, ev_ts,
            mu_16d, k_values, train_median_thresh, train_q75_thresh,
        )
        recal_by_seed["unconstrained_mlp_ffm_pq8"].append(recal_mlp)
        exp2_seed_rows["unconstrained_mlp_ffm_pq8"].append(
            {
                "pure_feature_retrieval": _compute_retrieval_metrics(sim_mlp),
                "indep_gps_anchored_retrieval": _compute_retrieval_metrics(0.5 * s_anc_indep + 0.5 * sim_mlp),
                "slip_zero_shot_k0": _compute_metrics(ev_slips, p_ev_mlp, train_median_thresh),
                "slip_recal_k5_stream": recal_mlp["by_k"]["k_5"]["full_causal_stream_n26"]["ffm_plus_episodic_residual"],
            }
        )

        # --- Method B: Frozen Unsupervised Site-1 SVD/PCA Basis + PQ-8 + Ridge ---
        torch.manual_seed(sd_int)
        def proj_pca_np(x: np.ndarray) -> np.ndarray:
            z = (x - mu_pca) @ basis_pca.T
            return (z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-8)).astype(np.float32)

        z_tr_pca_u = proj_pca_np(tr_uav_f["mid"])
        z_tr_pca_g = proj_pca_np(tr_ugv_f["mid"])
        z_ev_pca_u_cont = proj_pca_np(ev_uav_f["mid"])
        z_ev_pca_g_cont = proj_pca_np(ev_ugv_f["mid"])

        pq_pca = PQ8Codebook(latent_dim=96, num_subspaces=8, num_codewords=1024).to(compute_dev)
        with torch.no_grad():
            pq_pca.init_from_latents(torch.from_numpy(np.concatenate([z_tr_pca_u, z_tr_pca_g], axis=0)).to(compute_dev))
            z_tr_pca_q, _, _ = pq_pca(torch.from_numpy(z_tr_pca_u).to(compute_dev))
            z_ev_pca_q, pq_idx_pca, _ = pq_pca(torch.from_numpy(z_ev_pca_u_cont).to(compute_dev))
            z_tr_pca_q_np = z_tr_pca_q.cpu().numpy()
            z_ev_pca_q_np = z_ev_pca_q.cpu().numpy()
        _, p_ev_pca = _ridge_fit_predict(z_tr_pca_q_np[tr_valid], tr_slips[tr_valid], z_ev_pca_q_np, reg_lambda=10.0)
        sim_pca = _cosine_sim_matrix(z_ev_pca_q_np, z_ev_pca_g_cont)
        exp2_seed_rows["pca_frozen_basis_pq8"].append(
            {
                "pure_feature_retrieval": _compute_retrieval_metrics(sim_pca),
                "indep_gps_anchored_retrieval": _compute_retrieval_metrics(0.5 * s_anc_indep + 0.5 * sim_pca),
                "slip_zero_shot_k0": _compute_metrics(ev_slips, p_ev_pca, train_median_thresh),
            }
        )

        # --- Method C: PCA-Anchored Low-Rank Residual FFM (r=8) + Bit-Exact PQ-8 ---
        lr_model, mu_y_lr, sd_y_lr = _train_pca_residual_lowrank_ffm(
            tr_uav_f["mid"], tr_ugv_f["mid"], tr_slips, tr_valid,
            mu_pca, basis_pca, rank=8, epochs=epochs, seed=sd_int, device=compute_dev,
        )
        lr_model.eval()
        with torch.no_grad():
            _, z_tr_lr_q, _ = lr_model.encode_mod(torch.from_numpy(tr_uav_f["mid"]).to(compute_dev), "uav_rgb", quantize=True)
            _, z_ev_lr_q, pq_idx_lr = lr_model.encode_mod(torch.from_numpy(ev_uav_f["mid"]).to(compute_dev), "uav_rgb", quantize=True)
            z_ev_lr_g, _, _ = lr_model.encode_mod(torch.from_numpy(ev_ugv_f["mid"]).to(compute_dev), "ugv_rgb", quantize=False)

            # Bit-exact CodecPacketizer wire roundtrip verification on PQ-8 codes
            if not pq8_wire_verified:
                packetizer = CodecPacketizer()
                pkt_bytes, pkt_meta = packetizer.encode_pq8_frame(
                    indices=pq_idx_lr.cpu().numpy(),
                    anchor_xyz=anc_q.astype(np.float32),
                    anchor_radius=np.full((len(eval_samples),), 1.5, dtype=np.float32),
                )
                z_dec_wire, _, _, _ = packetizer.decode_pq8_frame(
                    packet=pkt_bytes,
                    num_regions=len(eval_samples),
                    codebook=lr_model.codebook,
                )
                assert torch.allclose(z_dec_wire.cpu(), z_ev_lr_q.cpu(), atol=1e-5), "PQ-8 wire mismatch!"
                assert len(pkt_bytes) <= 20 * len(eval_samples) + 32, (len(pkt_bytes), pkt_meta)
                pq8_wire_verified = True

            p_tr_lr = lr_model.slip_head(z_tr_lr_q).squeeze(-1).cpu().numpy() * sd_y_lr + mu_y_lr
            p_ev_lr = lr_model.slip_head(z_ev_lr_q).squeeze(-1).cpu().numpy() * sd_y_lr + mu_y_lr
            z_tr_lr_np = z_tr_lr_q.cpu().numpy()
            z_ev_lr_u_np = z_ev_lr_q.cpu().numpy()
            z_ev_lr_g_np = z_ev_lr_g.cpu().numpy()

        sim_lr = _cosine_sim_matrix(z_ev_lr_u_np, z_ev_lr_g_np)
        recal_lr = _run_causal_online_recalibration(
            z_tr_lr_np, tr_slips, tr_valid, p_tr_lr, enr_tr,
            z_ev_lr_u_np, ev_slips, p_ev_lr, enr_ev, ev_ts,
            mu_16d, k_values, train_median_thresh, train_q75_thresh,
        )
        recal_by_seed["pca_residual_lowrank_ffm_pq8"].append(recal_lr)
        exp2_seed_rows["pca_residual_lowrank_ffm_pq8"].append(
            {
                "pure_feature_retrieval": _compute_retrieval_metrics(sim_lr),
                "indep_gps_anchored_retrieval": _compute_retrieval_metrics(0.5 * s_anc_indep + 0.5 * sim_lr),
                "slip_zero_shot_k0": _compute_metrics(ev_slips, p_ev_lr, train_median_thresh),
                "slip_recal_k5_stream": recal_lr["by_k"]["k_5"]["full_causal_stream_n26"]["ffm_plus_episodic_residual"],
            }
        )

    # Aggregate Experiment 1 (Causal Online Recalibration learning curves across seeds)
    def agg_recal_curve(seed_list: List[Dict[str, Any]]) -> Dict[str, Any]:
        out_k: Dict[str, Any] = {}
        for k in k_values:
            kk = f"k_{k}"
            out_k[kk] = {}
            for cohort in ("full_causal_stream_n26", "shared_full_history_cohort_t8_25_n18"):
                out_k[kk][cohort] = {}
                for method in ("experience_store_retriever", "ffm_plus_episodic_residual", "ffm_plus_online_mean_bias", "blind_running_mean_control"):
                    vals_r2 = [r["by_k"][kk][cohort][method]["r2"] for r in seed_list]
                    vals_mae = [r["by_k"][kk][cohort][method]["mae"] for r in seed_list]
                    vals_auc = [r["by_k"][kk][cohort][method]["roc_auc"] for r in seed_list if r["by_k"][kk][cohort][method]["roc_auc"] is not None]
                    vals_bias = [r["by_k"][kk][cohort][method]["bias_mean"] for r in seed_list]
                    out_k[kk][cohort][method] = {
                        "r2_mean": round(float(np.mean(vals_r2)), 4),
                        "r2_std": round(float(np.std(vals_r2)), 4),
                        "mae_mean": round(float(np.mean(vals_mae)), 4),
                        "roc_auc_mean": round(float(np.mean(vals_auc)), 4) if vals_auc else None,
                        "bias_mean": round(float(np.mean(vals_bias)), 4),
                    }
        return {
            "causal_ordering_verified": True,
            "retriever_median_latency_ms": round(float(np.mean([r["retriever_median_latency_ms"] for r in seed_list])), 4),
            "by_k": out_k,
        }

    # Aggregate Experiment 2 (Regularized Low-Rank / PCA-Residual FFM comparison across seeds)
    def agg_exp2(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for sec in ("pure_feature_retrieval", "indep_gps_anchored_retrieval"):
            out[sec] = {
                m: round(float(np.mean([r[sec][m] for r in rows])), 4)
                for m in ("recall_at_1", "recall_at_5", "mrr")
            }
        for sec in ("slip_zero_shot_k0", "slip_recal_k5_stream"):
            if sec in rows[0]:
                aucs = [r[sec]["roc_auc"] for r in rows if r[sec]["roc_auc"] is not None]
                out[sec] = {
                    "roc_auc_mean": round(float(np.mean(aucs)), 4) if aucs else None,
                    "roc_auc_std": round(float(np.std(aucs)), 4) if aucs else None,
                    "r2_mean": round(float(np.mean([r[sec]["r2"] for r in rows])), 4),
                    "mae_mean": round(float(np.mean([r[sec]["mae"] for r in rows])), 4),
                }
        return out

    raw_mid_sim = _cosine_sim_matrix(ev_uav_f["mid"], ev_ugv_f["mid"])
    raw_sh_sim = _cosine_sim_matrix(ev_uav_f["shallow"], ev_ugv_f["shallow"])
    raw_rnd_sim = _cosine_sim_matrix(ev_uav_rnd, ev_ugv_rnd)

    bw_audit = verify_bandwidth_envelope(num_regions_pq8=50, num_regions_int8=64, latent_dim=96, broadcast_hz=5.0)

    report = {
        "benchmark": "Phase 1 Real-World Aha Moments Validation (Causal Episodic Recalibration & Low-Rank PCA-Residual FFM)",
        "provenance": "real_world_field_agt_cv_drexel_20260318_20260320",
        "is_synthetic": False,
        "independent_sensor_observations": True,
        "device": str(compute_dev),
        "effective_nice": int(eff_nice),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "seeds": [int(s) for s in seeds],
        "epochs": int(epochs),
        "uav_forward_lookahead_m": float(lookahead_m),
        "pq8_wire_roundtrip_verified": bool(pq8_wire_verified),
        "dataset_audit": {
            "train_site": train_site,
            "eval_site": eval_site,
            "train_pairs": len(train_samples),
            "eval_pairs": len(eval_samples),
            "train_only_median_threshold": round(train_median_thresh, 4),
            "train_only_q75_threshold": round(train_q75_thresh, 4),
            "indep_uav_vs_ugv_gps_sep_m": {
                "min": round(float(np.min(gps_sep_diag)), 2),
                "median": round(float(np.median(gps_sep_diag)), 2),
                "max": round(float(np.max(gps_sep_diag)), 2),
            },
            "leakage_audit": leak_audit,
        },
        "bandwidth_audit": bw_audit,
        "experiment1_causal_episodic_recalibration": {
            "unconstrained_mlp_ffm_pq8": agg_recal_curve(recal_by_seed["unconstrained_mlp_ffm_pq8"]),
            "pca_residual_lowrank_ffm_pq8": agg_recal_curve(recal_by_seed["pca_residual_lowrank_ffm_pq8"]),
        },
        "experiment2_small_n_lowrank_ffm_comparison": {
            "unconstrained_mlp_ffm_pq8": agg_exp2(exp2_seed_rows["unconstrained_mlp_ffm_pq8"]),
            "pca_frozen_basis_pq8": agg_exp2(exp2_seed_rows["pca_frozen_basis_pq8"]),
            "pca_residual_lowrank_ffm_pq8": agg_exp2(exp2_seed_rows["pca_residual_lowrank_ffm_pq8"]),
            "uncompressed_references": {
                "raw_mid_1536d_cosine": {
                    "pure_feature_retrieval": _compute_retrieval_metrics(raw_mid_sim),
                    "indep_gps_anchored_retrieval": _compute_retrieval_metrics(0.5 * s_anc_indep + 0.5 * raw_mid_sim),
                },
                "raw_shallow_1536d_cosine": {
                    "pure_feature_retrieval": _compute_retrieval_metrics(raw_sh_sim),
                    "indep_gps_anchored_retrieval": _compute_retrieval_metrics(0.5 * s_anc_indep + 0.5 * raw_sh_sim),
                },
                "raw_random_1536d_cosine": {
                    "pure_feature_retrieval": _compute_retrieval_metrics(raw_rnd_sim),
                    "indep_gps_anchored_retrieval": _compute_retrieval_metrics(0.5 * s_anc_indep + 0.5 * raw_rnd_sim),
                },
                "indep_gps_anchor_only_control": indep_anchor_only_ret,
                "chance_recall_at_5": round(min(5, len(eval_samples)) / float(len(eval_samples)), 4),
            },
        },
    }

    tmp = out_report.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    tmp.replace(out_report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Real-World AGT-CV Causal Episodic Recalibration & Low-Rank FFM Experiment")
    parser.add_argument("--ga3t-root", type=Path, default=DEFAULT_GA3T_ROOT)
    parser.add_argument("--report-path", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--lookahead-m", type=float, default=3.5)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    rep = run_episodic_recal_and_lowrank_experiment(
        ga3t_root=args.ga3t_root,
        report_path=args.report_path,
        seeds=args.seeds,
        epochs=args.epochs,
        lookahead_m=args.lookahead_m,
        device=args.device,
    )
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
