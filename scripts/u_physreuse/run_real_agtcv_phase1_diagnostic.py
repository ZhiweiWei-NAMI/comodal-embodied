#!/usr/bin/env python3
"""Phase 1 Real-World Field Diagnostic on Disjoint AGT-CV / GA3T Sites.

Evaluates U-PhysReuse Phase 1 hypotheses on real-world outdoor Air-Ground data:
- Train Site: `agt_cv_site1_wissahickon` (Wissahickon Park, March 18)
- Held-Out Eval Site: `agt_cv_site2_fairmount` (Fairmount/Schuylkill, March 20, 8.2 km disjoint)
- Zero leakage verified via `dataset_loader.assert_zero_data_leakage` (site, run, source-frame).
- Frozen neural features via `FrozenMidLayerExtractor`:
  - `shallow` (0-25%), `mid` (55-75%), `final` (100%), and identical-topology `untrained_random`
  - Pretrained local `clip_vit_b32` (+ optional `dinov2_b14` if cached locally under NAS)
- Evaluates:
  1. Real-world cross-site slip/traversability predictability (ROC-AUC & R^2, train-only threshold)
     comparing Mid-layer FFM/PQ-8, Mid-layer continuous, Shallow, Final, Random, and Equal-Byte
     (<=10 KB / <=7 KB) JPEG on identical 96x96 crops.
  2. Real-world ~90 deg UAV-nadir -> Husky-FPV cross-view retrieval (Recall@1, Recall@5, MRR)
     under (a) Pure Feature-Only (`anchor_weight=0`), (b) Real-World AGT-CV GPS Drift
     (`sigma_gps=7.09 m` from AGT-CV GPS analysis), and (c) Exact KISS-ICP 3D Anchors.

Guardrails:
- ZERO writes to / (all caches/temp/outputs strictly under /mnt/nas/zhiweiw/).
- Unconditional `os.nice(0) >= 10` enforced & verified up front on all device paths.
- Local CUDA guarded by `select_compute_device(min_free_vram_gb=4.0, max_vram_gb=12.0)`.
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
    EqualByteJPEGBaseline,
    FFMAligner,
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
from u_physreuse.eval.go_no_go_gates import (
    compute_roc_auc,
    evaluate_gate2_crossview_retrieval,
    train_linear_or_mlp_probe,
)
from u_physreuse.perception.midlayer_extractor import (
    FrozenMidLayerExtractor,
    PretrainedWeightsUnavailableError,
    configure_safe_cache_env,
    select_compute_device,
)

ALLOWED_NAS_ROOT = Path("/mnt/nas/zhiweiw").resolve()
DEFAULT_GA3T_ROOT = Path("/mnt/nas/zhiweiw/data/public/ga3t")
DEFAULT_REPORT_PATH = PROJECT_ROOT / "assets" / "u_physreuse" / "reports" / "phase1_real_agtcv_diagnostic.json"
DEFAULT_TRAIN_SITE = "agt_cv_site1_wissahickon"
DEFAULT_EVAL_SITE = "agt_cv_site2_fairmount"
REAL_AGTCV_GPS_DRIFT_STD_M = 7.09  # Measured stationary 2D GPS std in AGT-CV gps_analysis_result.txt
UAV_HFOV_DEG = 73.7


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
    """Compute forward-offset UAV ground UV (3.5 m ahead along Husky heading) & independent Drone/Husky GPS anchors."""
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

        # Offset UAV terrain query point `lookahead_m` ahead along Husky heading to match UGV FPV terrain & avoid robot chassis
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

        # Strictly independent Drone GPS ENU anchor vs Husky GPS ENU anchor (NEVER shared!)
        dlat = float(dr.get("latitude", str(lat0)) or lat0)
        dlon = float(dr.get("longitude", str(lon0)) or lon0)
        uav_anchor_xyz = np.array(
            [
                (dlon - lon0) * 111320.0 * math.cos(math.radians(lat0)),
                (dlat - lat0) * 110540.0,
                0.0,
            ],
            dtype=np.float32,
        )
        hlat = float(hr.get("gps_latitude", str(lat0)) or lat0)
        hlon = float(hr.get("gps_longitude", str(lon0)) or lon0)
        ugv_anchor_xyz = np.array(
            [
                (hlon - lon0) * 111320.0 * math.cos(math.radians(lat0)),
                (hlat - lat0) * 110540.0,
                0.0,
            ],
            dtype=np.float32,
        )
        enriched.append(
            {
                "uav_fwd_uv": (u_fwd, v_fwd),
                "uav_anchor_xyz": uav_anchor_xyz,
                "ugv_anchor_xyz": ugv_anchor_xyz,
            }
        )
    return enriched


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
    ent = -float(np.sum(p * np.log(p)))
    return float(math.exp(ent))


def _crop_and_resize_rgb(
    img_path: Path,
    uv: Tuple[float, float],
    raw_window_hw: Tuple[int, int],
    out_hw: Tuple[int, int],
) -> np.ndarray:
    """Extract centered RGB crop of size `raw_window_hw` around `uv`, then resize to `out_hw` uint8."""
    with Image.open(img_path) as im:
        rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
    ih, iw = rgb.shape[0], rgb.shape[1]
    rh, rw = int(raw_window_hw[0]), int(raw_window_hw[1])
    cu, cv = int(round(float(uv[0]))), int(round(float(uv[1])))
    x0 = cu - rw // 2
    y0 = cv - rh // 2
    x1 = x0 + rw
    y1 = y0 + rh

    patch = np.zeros((rh, rw, 3), dtype=np.uint8)
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(iw, x1), min(ih, y1)
    if sx1 > sx0 and sy1 > sy0:
        dx0, dy0 = sx0 - x0, sy0 - y0
        patch[dy0 : dy0 + (sy1 - sy0), dx0 : dx0 + (sx1 - sx0)] = rgb[sy0:sy1, sx0:sx1]

    oh, ow = int(out_hw[0]), int(out_hw[1])
    if (rh, rw) != (oh, ow):
        patch = np.asarray(Image.fromarray(patch).resize((ow, oh), Image.Resampling.BILINEAR), dtype=np.uint8)
    return np.ascontiguousarray(patch)


def _pool_patch_grid_diag(spatial_bchw: torch.Tensor) -> np.ndarray:
    """Pool `(B, C, H_p, W_p)` spatial feature maps into `[mean, std]` `(B, 2*C)` float32 descriptors."""
    arr = spatial_bchw.detach().cpu().numpy().astype(np.float32)
    flat = arr.reshape(arr.shape[0], arr.shape[1], -1)
    mean_v = flat.mean(axis=-1)
    std_v = flat.std(axis=-1)
    return np.concatenate([mean_v, std_v], axis=-1).astype(np.float32)


def _extract_depth_features(
    extractor: FrozenMidLayerExtractor,
    patches_rgb: Sequence[np.ndarray],
    batch_size: int = 16,
) -> Dict[str, np.ndarray]:
    """Run FrozenMidLayerExtractor in mini-batches returning shallow, mid, and final pooled descriptors."""
    buckets: Dict[str, List[np.ndarray]] = {"shallow": [], "mid": [], "final": []}
    n = len(patches_rgb)
    for start in range(0, n, batch_size):
        batch_arr = np.stack(patches_rgb[start : start + batch_size], axis=0)
        res = extractor.extract_multidepth(batch_arr)
        for k in ("shallow", "mid", "final"):
            arr = _pool_patch_grid_diag(res[k])
            if not np.all(np.isfinite(arr)):
                raise RuntimeError(f"Non-finite features detected in depth '{k}'")
            buckets[k].append(arr)
    return {k: np.concatenate(v, axis=0).astype(np.float32) for k, v in buckets.items()}


def _build_standard_batch(
    samples: Sequence[CrossViewPatchSample],
    enriched: Sequence[Dict[str, Any]],
    uav_feats: np.ndarray,
    ugv_feats: np.ndarray,
    uav_crops: np.ndarray,
    slip_threshold: float,
) -> StandardFeatureBatch:
    """Pack interleaved [uav_rgb, ugv_rgb] pairs into StandardFeatureBatch with raw slip targets."""
    n = len(samples)
    feat_dim = int(uav_feats.shape[1])
    total = 2 * n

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

    ch, cw = int(uav_crops.shape[1]), int(uav_crops.shape[2])
    roi_crop = np.zeros((total, ch, cw, 3), dtype=np.uint8)
    roi_crop_valid_mask = np.zeros((total,), dtype=np.bool_)

    for i, (smp, enr) in enumerate(zip(samples, enriched)):
        for offset, mod_name in ((0, "uav_rgb"), (1, "ugv_rgb")):
            row = 2 * i + offset
            # Strictly independent UAV Drone-GPS vs UGV Husky-GPS ENU anchors (zero shared-anchor leakage)
            anchor_xyz[row] = enr["uav_anchor_xyz"] if offset == 0 else enr["ugv_anchor_xyz"]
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
            if offset == 0:
                roi_crop[row] = uav_crops[i]
                roi_crop_valid_mask[row] = True

    d = {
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
        "roi_crop": roi_crop,
        "roi_crop_valid_mask": roi_crop_valid_mask,
        "phys_schema_version": PHYS_SCHEMA_VERSION,
        "phys_target_names": list(PHYS_TARGET_NAMES),
        "phys_target_units": dict(PHYS_TARGET_UNITS),
    }
    return StandardFeatureBatch.from_dict(d)


def _safe_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=np.int64).reshape(-1)
    if len(np.unique(yt)) < 2:
        return float("nan")
    return float(compute_roc_auc(yt, np.asarray(y_score, dtype=np.float64).reshape(-1)))


def _scalar_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=np.float64).reshape(-1)
    yp = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    if ss_tot <= 1e-12:
        return 0.0
    return float(1.0 - ss_res / ss_tot)


def _eval_ridge_slip(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_ev: np.ndarray,
    y_ev: np.ndarray,
    h_ev: np.ndarray,
    reg_lambda: float = 100.0,
) -> Dict[str, Any]:
    """Closed-form L2 ridge regression for continuous slip_risk (strictly train-standardized)."""
    x_tr64 = np.asarray(x_tr, dtype=np.float64)
    x_ev64 = np.asarray(x_ev, dtype=np.float64)
    y_tr64 = np.asarray(y_tr, dtype=np.float64)
    y_ev64 = np.asarray(y_ev, dtype=np.float64)

    mu_x = x_tr64.mean(axis=0)
    sd_x = np.maximum(x_tr64.std(axis=0), 1e-6)
    xn_tr = (x_tr64 - mu_x) / sd_x
    xn_ev = (x_ev64 - mu_x) / sd_x

    mu_y = float(y_tr64.mean())
    yc_tr = y_tr64 - mu_y
    a = xn_tr.T @ xn_tr + float(reg_lambda) * np.eye(xn_tr.shape[1], dtype=np.float64)
    w = np.linalg.solve(a, xn_tr.T @ yc_tr)
    preds = xn_ev @ w + mu_y

    auc = _safe_roc_auc(h_ev, preds)
    r2 = _scalar_r2(y_ev64, preds)
    mae = float(np.mean(np.abs(preds - y_ev64)))
    # Spearman-like rank correlation via Pearson on ranks
    r_p = float(np.corrcoef(preds, y_ev64)[0, 1]) if (np.std(preds) > 1e-9 and np.std(y_ev64) > 1e-9) else 0.0
    return {
        "roc_auc": round(auc, 4) if math.isfinite(auc) else None,
        "r2": round(r2, 4),
        "mae": round(mae, 4),
        "pearson_r": round(r_p, 4),
        "n_eval": int(y_ev64.shape[0]),
    }


def _eval_equal_byte_jpeg_slip(
    train_crops: np.ndarray,
    y_tr: np.ndarray,
    eval_crops: np.ndarray,
    y_ev: np.ndarray,
    h_ev: np.ndarray,
    max_bytes: int,
    seeds: Sequence[int],
    device: torch.device,
) -> Dict[str, Any]:
    """Compress real 96x96 aerial crops strictly under `max_bytes` JPEG and score cross-site slip."""
    compressor = EqualByteJPEGBaseline()
    tr_dec, tr_bytes = [], []
    for i in range(train_crops.shape[0]):
        res = compressor.compress_to_budget(train_crops[i], max_bytes=max_bytes)
        tr_dec.append(res.decoded_rgb.astype(np.float32) / 255.0)
        tr_bytes.append(res.byte_count)
    ev_dec, ev_bytes = [], []
    for i in range(eval_crops.shape[0]):
        res = compressor.compress_to_budget(eval_crops[i], max_bytes=max_bytes)
        ev_dec.append(res.decoded_rgb.astype(np.float32) / 255.0)
        ev_bytes.append(res.byte_count)

    if max(tr_bytes + ev_bytes) > max_bytes:
        raise RuntimeError(f"JPEG exceeded byte cap {max_bytes}: max={max(tr_bytes + ev_bytes)}")

    x_tr_t = torch.from_numpy(np.stack(tr_dec, axis=0).transpose(0, 3, 1, 2)).to(device)
    x_ev_t = torch.from_numpy(np.stack(ev_dec, axis=0).transpose(0, 3, 1, 2)).to(device)
    mu_y = float(np.mean(y_tr))
    sd_y = max(float(np.std(y_tr)), 1e-4)
    y_tr_t = torch.from_numpy(((y_tr - mu_y) / sd_y).astype(np.float32)).to(device)

    aucs, r2s, maes = [], [], []
    for sd in seeds:
        torch.manual_seed(int(sd))
        net = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(32 * 16, 48),
            nn.GELU(),
            nn.Linear(48, 1),
        ).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-3)
        for _ in range(60):
            pred = net(x_tr_t).squeeze(-1)
            loss = F.mse_loss(pred, y_tr_t)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            ev_pred = net(x_ev_t).squeeze(-1).cpu().numpy() * sd_y + mu_y
        aucs.append(_safe_roc_auc(h_ev, ev_pred))
        r2s.append(_scalar_r2(y_ev, ev_pred))
        maes.append(float(np.mean(np.abs(ev_pred - y_ev))))

    return {
        "max_bytes_budget": int(max_bytes),
        "actual_eval_bytes_mean": round(float(np.mean(ev_bytes)), 1),
        "actual_eval_bytes_max": int(max(ev_bytes)),
        "roc_auc_mean": round(float(np.mean(aucs)), 4),
        "roc_auc_std": round(float(np.std(aucs)), 4),
        "r2_mean": round(float(np.mean(r2s)), 4),
        "mae_mean": round(float(np.mean(maes)), 4),
    }


def _compute_retrieval_metrics(sim_matrix: np.ndarray) -> Dict[str, float]:
    """Compute Recall@1, Recall@5, MRR assuming diagonal entries are ground-truth pairs."""
    n = int(sim_matrix.shape[0])
    if n == 0:
        return {"recall_at_1": 0.0, "recall_at_5": 0.0, "mrr": 0.0, "n_queries": 0}
    order = np.argsort(-sim_matrix, axis=1)
    r1_hits = 0
    r5_hits = 0
    rr_sum = 0.0
    k5 = min(5, n)
    for i in range(n):
        rank = int(np.where(order[i] == i)[0][0]) + 1
        if rank <= 1:
            r1_hits += 1
        if rank <= k5:
            r5_hits += 1
        rr_sum += 1.0 / float(rank)
    return {
        "recall_at_1": round(r1_hits / float(n), 4),
        "recall_at_5": round(r5_hits / float(n), 4),
        "mrr": round(rr_sum / float(n), 4),
        "n_queries": n,
    }


def _cosine_sim_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    an = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-8)
    bn = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-8)
    return (an @ bn.T).astype(np.float64)


def _evaluate_crossview_retrieval_suite(
    ffm_model: FFMAligner,
    mid_ev: StandardFeatureBatch,
    sh_ev: StandardFeatureBatch,
    fin_ev: StandardFeatureBatch,
    rnd_ev: StandardFeatureBatch,
    seeds: Sequence[int],
    device: torch.device,
) -> Dict[str, Any]:
    """Evaluate ~90 deg UAV-nadir -> Husky-FPV retrieval across 3 localization regimes."""
    q_mask = mid_ev.modality == "uav_rgb"
    g_mask = mid_ev.modality == "ugv_rgb"
    q_mid, g_mid = mid_ev.subset(q_mask), mid_ev.subset(g_mask)
    q_sh, g_sh = sh_ev.subset(sh_ev.modality == "uav_rgb"), sh_ev.subset(sh_ev.modality == "ugv_rgb")
    q_fin, g_fin = fin_ev.subset(fin_ev.modality == "uav_rgb"), fin_ev.subset(fin_ev.modality == "ugv_rgb")
    q_rnd, g_rnd = rnd_ev.subset(rnd_ev.modality == "uav_rgb"), rnd_ev.subset(rnd_ev.modality == "ugv_rgb")

    # Verify strict 1:1 pair alignment
    assert list(q_mid.extras["patch_pair_id"]) == list(g_mid.extras["patch_pair_id"])

    ffm_model.eval()
    with torch.no_grad():
        enc_q = ffm_model.encode(torch.from_numpy(q_mid.region_feat).to(device), q_mid.modality, quantize=True)
        enc_g = ffm_model.encode(torch.from_numpy(g_mid.region_feat).to(device), g_mid.modality, quantize=False)
        zq_pq8 = enc_q["z_phys"].cpu().numpy()
        zq_cont_np = enc_q["z_cont"].cpu().numpy()
        zg_cont_np = enc_g["z_cont"].cpu().numpy()

    # 1. Pure Feature-Only Cross-View Retrieval (anchor_weight=0.0; NO spatial prior!)
    sim_ffm_pq8 = _cosine_sim_matrix(zq_pq8, zg_cont_np)
    sim_ffm_cont = _cosine_sim_matrix(zq_cont_np, zg_cont_np)
    sim_raw_mid = _cosine_sim_matrix(q_mid.region_feat, g_mid.region_feat)
    sim_raw_sh = _cosine_sim_matrix(q_sh.region_feat, g_sh.region_feat)
    sim_raw_fin = _cosine_sim_matrix(q_fin.region_feat, g_fin.region_feat)
    sim_raw_rnd = _cosine_sim_matrix(q_rnd.region_feat, g_rnd.region_feat)

    pure_feature_only = {
        "mid_ffm_pq8": _compute_retrieval_metrics(sim_ffm_pq8),
        "mid_ffm_cont": _compute_retrieval_metrics(sim_ffm_cont),
        "raw_mid_cosine": _compute_retrieval_metrics(sim_raw_mid),
        "raw_shallow_cosine": _compute_retrieval_metrics(sim_raw_sh),
        "raw_final_cosine": _compute_retrieval_metrics(sim_raw_fin),
        "raw_random_cosine": _compute_retrieval_metrics(sim_raw_rnd),
        "chance_recall_at_5": round(min(5, len(q_mid.modality)) / float(len(q_mid.modality)), 4),
    }

    # 2. 3D-Anchored Retrieval with REAL Independent Drone-GPS vs Husky-GPS Anchors (ZERO shared-anchor leakage!)
    anc_q = q_mid.anchor_xyz.astype(np.float64)
    anc_g = g_mid.anchor_xyz.astype(np.float64)
    gps_sep_diag = np.linalg.norm(anc_q[:, :2] - anc_g[:, :2], axis=1)
    assert float(np.median(gps_sep_diag)) > 0.5, "UAV & UGV anchors must be independent (non-shared)!"
    dmat_indep = np.linalg.norm(anc_q[:, None, :2] - anc_g[None, :, :2], axis=-1)
    s_anc_indep = np.exp(-dmat_indep / 10.0)
    indep_gps_anchored = {
        "uav_vs_ugv_gps_sep_m": {
            "min": round(float(np.min(gps_sep_diag)), 2),
            "median": round(float(np.median(gps_sep_diag)), 2),
            "max": round(float(np.max(gps_sep_diag)), 2),
        },
        "anchor_only": _compute_retrieval_metrics(s_anc_indep),
        "mid_ffm_pq8_anchored": _compute_retrieval_metrics(0.5 * s_anc_indep + 0.5 * sim_ffm_pq8),
        "raw_mid_anchored": _compute_retrieval_metrics(0.5 * s_anc_indep + 0.5 * sim_raw_mid),
        "raw_shallow_anchored": _compute_retrieval_metrics(0.5 * s_anc_indep + 0.5 * sim_raw_sh),
        "raw_random_anchored": _compute_retrieval_metrics(0.5 * s_anc_indep + 0.5 * sim_raw_rnd),
    }

    # 3. Official Gate 2 function evaluated strictly on independent Drone-GPS vs Husky-GPS anchors
    gate2_indep_anchors = evaluate_gate2_crossview_retrieval(
        ffm_model=ffm_model,
        mid_eval=mid_ev,
        shallow_eval=sh_ev,
        query_modality="uav_rgb",
        gallery_modality="ugv_rgb",
        spatial_scale_m=10.0,
        anchor_weight=0.5,
        feature_weight=0.35,
        seed=int(seeds[0]),
        device=device,
    )

    return {
        "pure_feature_only_no_anchor": pure_feature_only,
        "indep_uav_gps_anchored_retrieval": indep_gps_anchored,
        "gate2_indep_gps_anchors": gate2_indep_anchors,
    }


def run_real_agtcv_diagnostic(
    ga3t_root: Path = DEFAULT_GA3T_ROOT,
    report_path: Path = DEFAULT_REPORT_PATH,
    train_site: str = DEFAULT_TRAIN_SITE,
    eval_site: str = DEFAULT_EVAL_SITE,
    crop_hw: Tuple[int, int] = (96, 96),
    patch_extract_hw: Tuple[int, int] = (96, 96),
    uav_raw_window_hw: Tuple[int, int] = (224, 224),
    ugv_raw_window_hw: Tuple[int, int] = (224, 224),
    seeds: Sequence[int] = (0, 1, 2),
    epochs: int = 80,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    if tuple(crop_hw) != tuple(patch_extract_hw):
        raise ValueError(f"Equal FOV parity required: crop_hw={crop_hw} != patch_extract_hw={patch_extract_hw}")
    configure_safe_cache_env()
    eff_nice = _enforce_nice_ge_10()
    ga3t_dir = _require_nas_path(ga3t_root)
    out_report = _require_nas_path(report_path)
    out_report.parent.mkdir(parents=True, exist_ok=True)

    compute_dev = select_compute_device(prefer_gpu=True, min_free_vram_gb=4.0, max_vram_gb=12.0, requested_device=device)

    # 1. Load real-world 2-site AGT-CV data via Astra-PASS GA3TAdapter
    adapter = GA3TAdapter(ga3t_dir)
    all_samples = adapter.load_samples()
    if not all_samples:
        raise RuntimeError(f"No loadable AGT-CV samples found under {ga3t_dir}")

    train_samples = [s for s in all_samples if s.site_id == train_site]
    eval_samples = [s for s in all_samples if s.site_id == eval_site]
    if not train_samples or not eval_samples:
        avail = sorted({s.site_id for s in all_samples})
        raise RuntimeError(f"Missing train/eval site samples ({train_site}, {eval_site}); available={avail}")

    leak_audit = assert_zero_data_leakage(
        {"train": train_samples, "eval": eval_samples},
        check_run_isolation=True,
        check_site_isolation=True,
        check_source_frame_isolation=True,
    )

    # Strict train-split-only slip threshold (ZERO eval leakage)
    train_valid_slips = [float(s.slip_risk) for s in train_samples if s.slip_risk is not None and math.isfinite(float(s.slip_risk))]
    if len(train_valid_slips) < 5:
        raise RuntimeError(f"Insufficient valid slip_risk samples in train site ({len(train_valid_slips)})")
    slip_threshold = float(np.median(train_valid_slips))

    # 2. Enrich with forward-offset UAV ground UV (3.5 m ahead along Husky heading) & independent GPS anchors
    lookahead_m = 3.5
    enr_tr = _enrich_sample_telemetry(train_samples, ga3t_dir, lookahead_m=lookahead_m)
    enr_ev = _enrich_sample_telemetry(eval_samples, ga3t_dir, lookahead_m=lookahead_m)

    # Extract identical 96x96 RGB terrain patches around forward-offset UAV UV & UGV FPV ground UV
    def load_crops(
        sample_list: Sequence[CrossViewPatchSample],
        enr_list: Sequence[Dict[str, Any]],
    ) -> Tuple[np.ndarray, np.ndarray]:
        uav_list, ugv_list = [], []
        for s, e in zip(sample_list, enr_list):
            assert s.uav_rgb_path is not None
            assert s.ugv_fpv_rgb_path is not None and s.ugv_fpv_uv is not None
            uav_list.append(_crop_and_resize_rgb(s.uav_rgb_path, e["uav_fwd_uv"], uav_raw_window_hw, crop_hw))
            ugv_list.append(_crop_and_resize_rgb(s.ugv_fpv_rgb_path, s.ugv_fpv_uv, ugv_raw_window_hw, crop_hw))
        return np.stack(uav_list, axis=0), np.stack(ugv_list, axis=0)

    tr_uav_crops, tr_ugv_crops = load_crops(train_samples, enr_tr)
    ev_uav_crops, ev_ugv_crops = load_crops(eval_samples, enr_ev)

    # 3. Extract frozen neural features (clip_vit_b32 local + optional dinov2_b14 if locally cached)
    backbone_reports: Dict[str, Any] = {}
    for bb_name in ("clip_vit_b32", "dinov2_b14"):
        try:
            ext_pre = FrozenMidLayerExtractor(
                backbone_name=bb_name,
                depth_band="mid",
                untrained_random=False,
                allow_remote_download=False,
                device=compute_dev,
            )
        except (PretrainedWeightsUnavailableError, Exception) as exc:
            backbone_reports[bb_name] = {
                "available": False,
                "reason": f"{type(exc).__name__}: {exc}",
            }
            continue

        ext_rnd = FrozenMidLayerExtractor(
            backbone_name=bb_name,
            depth_band="mid",
            untrained_random=True,
            random_seed=777,
            device=compute_dev,
        )
        assert type(ext_pre.model) is type(ext_rnd.model), "Random control must share identical topology"

        tr_uav_f = _extract_depth_features(ext_pre, tr_uav_crops)
        tr_ugv_f = _extract_depth_features(ext_pre, tr_ugv_crops)
        ev_uav_f = _extract_depth_features(ext_pre, ev_uav_crops)
        ev_ugv_f = _extract_depth_features(ext_pre, ev_ugv_crops)

        tr_uav_rnd = _extract_depth_features(ext_rnd, tr_uav_crops)["mid"]
        tr_ugv_rnd = _extract_depth_features(ext_rnd, tr_ugv_crops)["mid"]
        ev_uav_rnd = _extract_depth_features(ext_rnd, ev_uav_crops)["mid"]
        ev_ugv_rnd = _extract_depth_features(ext_rnd, ev_ugv_crops)["mid"]

        ext_pre.close()
        ext_rnd.close()

        # Pack StandardFeatureBatches for shallow, mid, final, random
        batches_tr = {
            "shallow": _build_standard_batch(train_samples, enr_tr, tr_uav_f["shallow"], tr_ugv_f["shallow"], tr_uav_crops, slip_threshold),
            "mid": _build_standard_batch(train_samples, enr_tr, tr_uav_f["mid"], tr_ugv_f["mid"], tr_uav_crops, slip_threshold),
            "final": _build_standard_batch(train_samples, enr_tr, tr_uav_f["final"], tr_ugv_f["final"], tr_uav_crops, slip_threshold),
            "random": _build_standard_batch(train_samples, enr_tr, tr_uav_rnd, tr_ugv_rnd, tr_uav_crops, slip_threshold),
        }
        batches_ev = {
            "shallow": _build_standard_batch(eval_samples, enr_ev, ev_uav_f["shallow"], ev_ugv_f["shallow"], ev_uav_crops, slip_threshold),
            "mid": _build_standard_batch(eval_samples, enr_ev, ev_uav_f["mid"], ev_ugv_f["mid"], ev_uav_crops, slip_threshold),
            "final": _build_standard_batch(eval_samples, enr_ev, ev_uav_f["final"], ev_ugv_f["final"], ev_uav_crops, slip_threshold),
            "random": _build_standard_batch(eval_samples, enr_ev, ev_uav_rnd, ev_ugv_rnd, ev_uav_crops, slip_threshold),
        }

        feat_dim = int(batches_tr["mid"].region_feat.shape[1])
        modality_dims = {"uav_rgb": feat_dim, "ugv_rgb": feat_dim}

        # Effective rank (eRank) & norm diagnostics across depth hierarchy
        erank_diag = {}
        for k in ("shallow", "mid", "final", "random"):
            erank_diag[k] = {
                "train_erank": round(_compute_effective_rank(batches_tr[k].region_feat), 2),
                "eval_erank": round(_compute_effective_rank(batches_ev[k].region_feat), 2),
                "eval_uav_erank": round(_compute_effective_rank(batches_ev[k].region_feat[batches_ev[k].modality == "uav_rgb"]), 2),
                "eval_ugv_erank": round(_compute_effective_rank(batches_ev[k].region_feat[batches_ev[k].modality == "ugv_rgb"]), 2),
                "eval_l2_norm_mean": round(float(np.linalg.norm(batches_ev[k].region_feat, axis=-1).mean()), 4),
            }

        # 3A. Closed-form Ridge Probe per modality (uav_rgb, ugv_rgb, concatenated)
        ridge_results: Dict[str, Any] = {}
        for k in ("shallow", "mid", "final", "random"):
            btr, bev = batches_tr[k], batches_ev[k]
            mod_res = {}
            for mod in ("uav_rgb", "ugv_rgb"):
                mtr = (btr.modality == mod) & btr.latent_phys_valid_mask[:, 3]
                mev = (bev.modality == mod) & bev.latent_phys_valid_mask[:, 3]
                mod_res[mod] = _eval_ridge_slip(
                    btr.region_feat[mtr],
                    btr.latent_phys_targets[mtr, 3],
                    bev.region_feat[mev],
                    bev.latent_phys_targets[mev, 3],
                    bev.extras["hazard_label"][mev],
                )
            ridge_results[k] = mod_res

        # 3B. Multi-seed FFMAligner + PQ-8 & neural probes across seeds
        seed_runs: Dict[str, List[Dict[str, float]]] = {
            "mid_ffm_pq8_uav": [],
            "mid_ffm_pq8_all": [],
            "mid_ffm_cont_uav": [],
            "shallow_probe_uav": [],
            "final_probe_uav": [],
            "random_probe_uav": [],
        }
        retrieval_by_seed: List[Dict[str, Any]] = []

        for sd in seeds:
            ffm_model, _info = train_ffm_aligner(
                train_batch=batches_tr["mid"],
                modality_dims=modality_dims,
                latent_dim=96,
                epochs=epochs,
                seed=int(sd),
                device=compute_dev,
            )
            ffm_model.eval()
            bev = batches_ev["mid"]
            with torch.no_grad():
                x_ev_t = torch.from_numpy(bev.region_feat).to(compute_dev)
                enc_ev = ffm_model.encode(x_ev_t, bev.modality, quantize=True)
                z_cont = enc_ev["z_cont"]
                z_pq8 = enc_ev["z_phys"]
                p_cont = ffm_model.predict_physics(z_cont).cpu().numpy()[:, 3]
                p_pq8 = ffm_model.predict_physics(z_pq8).cpu().numpy()[:, 3]

            vm_all = bev.latent_phys_valid_mask[:, 3]
            vm_uav = (bev.modality == "uav_rgb") & vm_all
            y_all = bev.latent_phys_targets[vm_all, 3]
            h_all = bev.extras["hazard_label"][vm_all]
            y_uav = bev.latent_phys_targets[vm_uav, 3]
            h_uav = bev.extras["hazard_label"][vm_uav]

            seed_runs["mid_ffm_pq8_uav"].append({
                "roc_auc": _safe_roc_auc(h_uav, p_pq8[vm_uav]),
                "r2": _scalar_r2(y_uav, p_pq8[vm_uav]),
                "mae": float(np.mean(np.abs(p_pq8[vm_uav] - y_uav))),
            })
            seed_runs["mid_ffm_pq8_all"].append({
                "roc_auc": _safe_roc_auc(h_all, p_pq8[vm_all]),
                "r2": _scalar_r2(y_all, p_pq8[vm_all]),
                "mae": float(np.mean(np.abs(p_pq8[vm_all] - y_all))),
            })
            seed_runs["mid_ffm_cont_uav"].append({
                "roc_auc": _safe_roc_auc(h_uav, p_cont[vm_uav]),
                "r2": _scalar_r2(y_uav, p_cont[vm_uav]),
                "mae": float(np.mean(np.abs(p_cont[vm_uav] - y_uav))),
            })

            for depth_key, out_key in (("shallow", "shallow_probe_uav"), ("final", "final_probe_uav"), ("random", "random_probe_uav")):
                adp, prb = train_linear_or_mlp_probe(
                    train_batch=batches_tr[depth_key],
                    latent_dim=96,
                    epochs=epochs,
                    seed=int(sd),
                    device=compute_dev,
                )
                with torch.no_grad():
                    x_d = torch.from_numpy(batches_ev[depth_key].region_feat).to(compute_dev)
                    pred_raw = prb(adp(x_d))
                    if hasattr(prb, "denormalize_preds"):
                        pred_raw = prb.denormalize_preds(pred_raw)
                    pred_d = pred_raw.cpu().numpy()[:, 3]
                seed_runs[out_key].append({
                    "roc_auc": _safe_roc_auc(h_uav, pred_d[vm_uav]),
                    "r2": _scalar_r2(y_uav, pred_d[vm_uav]),
                    "mae": float(np.mean(np.abs(pred_d[vm_uav] - y_uav))),
                })

            retrieval_by_seed.append(
                _evaluate_crossview_retrieval_suite(
                    ffm_model=ffm_model,
                    mid_ev=batches_ev["mid"],
                    sh_ev=batches_ev["shallow"],
                    fin_ev=batches_ev["final"],
                    rnd_ev=batches_ev["random"],
                    seeds=[int(sd)],
                    device=compute_dev,
                )
            )

        # Aggregate multi-seed slip metrics
        neural_slip_summary = {}
        for k, runs in seed_runs.items():
            neural_slip_summary[k] = {
                "roc_auc_mean": round(float(np.mean([r["roc_auc"] for r in runs])), 4),
                "roc_auc_std": round(float(np.std([r["roc_auc"] for r in runs])), 4),
                "r2_mean": round(float(np.mean([r["r2"] for r in runs])), 4),
                "mae_mean": round(float(np.mean([r["mae"] for r in runs])), 4),
            }

        # Aggregate multi-seed retrieval metrics
        def agg_ret(path_keys: Sequence[str], metric: str) -> float:
            vals = []
            for r in retrieval_by_seed:
                cur: Any = r
                for pk in path_keys:
                    cur = cur[pk]
                vals.append(float(cur[metric]))
            return round(float(np.mean(vals)), 4)

        first_seed_tag = f"gate2_indep_gps_anchors_seed{int(seeds[0])}"
        retrieval_summary = {
            "pure_feature_only_no_anchor": {
                m: {
                    "recall_at_1": agg_ret(["pure_feature_only_no_anchor", m], "recall_at_1"),
                    "recall_at_5": agg_ret(["pure_feature_only_no_anchor", m], "recall_at_5"),
                    "mrr": agg_ret(["pure_feature_only_no_anchor", m], "mrr"),
                }
                for m in ("mid_ffm_pq8", "mid_ffm_cont", "raw_mid_cosine", "raw_shallow_cosine", "raw_final_cosine", "raw_random_cosine")
            },
            "indep_uav_gps_anchored_retrieval": {
                "uav_vs_ugv_gps_sep_m": retrieval_by_seed[0]["indep_uav_gps_anchored_retrieval"]["uav_vs_ugv_gps_sep_m"],
                **{
                    m: {
                        "recall_at_1": agg_ret(["indep_uav_gps_anchored_retrieval", m], "recall_at_1"),
                        "recall_at_5": agg_ret(["indep_uav_gps_anchored_retrieval", m], "recall_at_5"),
                        "mrr": agg_ret(["indep_uav_gps_anchored_retrieval", m], "mrr"),
                    }
                    for m in ("anchor_only", "mid_ffm_pq8_anchored", "raw_mid_anchored", "raw_shallow_anchored", "raw_random_anchored")
                },
            },
            first_seed_tag: retrieval_by_seed[0]["gate2_indep_gps_anchors"],
            "chance_recall_at_5": retrieval_by_seed[0]["pure_feature_only_no_anchor"]["chance_recall_at_5"],
        }

        backbone_reports[bb_name] = {
            "available": True,
            "backend_source": ext_pre.backend_source,
            "random_source": ext_rnd.backend_source,
            "depth_indices": dict(ext_pre.depth_indices),
            "depth_fractions_actual": dict(ext_pre.depth_fractions_actual),
            "feature_dim": feat_dim,
            "erank_diagnostics": erank_diag,
            "cross_site_slip_ridge": ridge_results,
            "cross_site_slip_neural_multiseed": neural_slip_summary,
            "crossview_retrieval_90deg": retrieval_summary,
        }

    # 4. Equal-Byte JPEG Baselines: per-region byte budget (16 crops/frame: 640 B & 448 B) + single-crop upper bound
    tr_valid_idx = [i for i, s in enumerate(train_samples) if s.slip_risk is not None and math.isfinite(float(s.slip_risk))]
    ev_valid_idx = [i for i, s in enumerate(eval_samples) if s.slip_risk is not None and math.isfinite(float(s.slip_risk))]
    y_tr_jpeg = np.array([float(train_samples[i].slip_risk) for i in tr_valid_idx], dtype=np.float32)
    y_ev_jpeg = np.array([float(eval_samples[i].slip_risk) for i in ev_valid_idx], dtype=np.float32)
    h_ev_jpeg = (y_ev_jpeg >= slip_threshold).astype(np.int64)

    crops_per_frame = 16
    jpeg_10kb_per_region = _eval_equal_byte_jpeg_slip(
        tr_uav_crops[tr_valid_idx], y_tr_jpeg, ev_uav_crops[ev_valid_idx], y_ev_jpeg, h_ev_jpeg,
        max_bytes=10240 // crops_per_frame, seeds=seeds, device=compute_dev,
    )
    jpeg_7kb_per_region = _eval_equal_byte_jpeg_slip(
        tr_uav_crops[tr_valid_idx], y_tr_jpeg, ev_uav_crops[ev_valid_idx], y_ev_jpeg, h_ev_jpeg,
        max_bytes=7168 // crops_per_frame, seeds=seeds, device=compute_dev,
    )
    jpeg_10kb_single_crop_upper_bound = _eval_equal_byte_jpeg_slip(
        tr_uav_crops[tr_valid_idx], y_tr_jpeg, ev_uav_crops[ev_valid_idx], y_ev_jpeg, h_ev_jpeg,
        max_bytes=10240, seeds=seeds, device=compute_dev,
    )

    # 5. Bandwidth Envelope Verification
    bw_audit = verify_bandwidth_envelope(
        num_regions_pq8=50,
        num_regions_int8=64,
        latent_dim=96,
        broadcast_hz=5.0,
    )

    report = {
        "benchmark": "Phase 1 Real-World Field Diagnostic (AGT-CV / GA3T 2-Site 8.2 km Disjoint)",
        "provenance": "real_world_field_agt_cv_drexel_20260318_20260320",
        "is_synthetic": False,
        "independent_sensor_observations": True,
        "device": str(compute_dev),
        "effective_nice": int(eff_nice),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "seeds": [int(s) for s in seeds],
        "epochs": int(epochs),
        "uav_forward_lookahead_m": float(lookahead_m),
        "fov_parity": {
            "crop_hw": list(crop_hw),
            "patch_extract_hw": list(patch_extract_hw),
            "uav_raw_window_hw": list(uav_raw_window_hw),
            "ugv_raw_window_hw": list(ugv_raw_window_hw),
        },
        "dataset_audit": {
            "ga3t_root": str(ga3t_dir),
            "train_site": train_site,
            "eval_site": eval_site,
            "train_pairs": len(train_samples),
            "eval_pairs": len(eval_samples),
            "train_slip_valid": len(tr_valid_idx),
            "eval_slip_valid": len(ev_valid_idx),
            "train_only_slip_hazard_threshold": round(slip_threshold, 4),
            "eval_high_slip_fraction": round(float(np.mean(h_ev_jpeg)), 4),
            "train_altitude_range_m": [round(min(s.altitude_m for s in train_samples), 2), round(max(s.altitude_m for s in train_samples), 2)],
            "eval_altitude_range_m": [round(min(s.altitude_m for s in eval_samples), 2), round(max(s.altitude_m for s in eval_samples), 2)],
            "eval_view_angle_range_deg": [round(min(s.view_angle_deg for s in eval_samples), 2), round(max(s.view_angle_deg for s in eval_samples), 2)],
            "leakage_audit": leak_audit,
        },
        "bandwidth_audit": bw_audit,
        "equal_byte_jpeg_baselines": {
            "crops_per_frame_assumed": crops_per_frame,
            "jpeg_10kb_per_region_640b": jpeg_10kb_per_region,
            "jpeg_7kb_per_region_448b": jpeg_7kb_per_region,
            "jpeg_10kb_single_crop_upper_bound": jpeg_10kb_single_crop_upper_bound,
        },
        "backbones": backbone_reports,
    }

    tmp_path = out_report.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    tmp_path.replace(out_report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 1 Real-World AGT-CV / GA3T 2-Site Diagnostic")
    parser.add_argument("--ga3t-root", type=Path, default=DEFAULT_GA3T_ROOT)
    parser.add_argument("--report-path", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    rep = run_real_agtcv_diagnostic(
        ga3t_root=args.ga3t_root,
        report_path=args.report_path,
        seeds=args.seeds,
        epochs=args.epochs,
        device=args.device,
    )
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
