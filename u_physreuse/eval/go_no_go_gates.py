"""Phase 1 Go/No-Go Diagnostic Gates (Gates 1-3) & 5-Arm Causal Audit.

Implements:
- Leak-free split enforcement by site_id, run_id, and (site_id, run_id)
- Pure-NumPy tie-aware ROC-AUC & masked/constant-aware R^2 metrics
- Gate 1: Defeat Shallow Linear Illusion (Mid-Layer FFM vs Shallow vs LFM vs Random Encoder vs Self-Stitch)
- Gate 2: Extreme Cross-View (0-120 deg) & Altitude (25/40/55 m) LWIR->RGB Retrieval (Recall@1/5)
  with independent (site_id, run_id, patch_pair_id) correspondences, anchor-only control, and
  sample-identity-aligned shallow evaluation
- Gate 3: Equal-Bandwidth vs Fused Local+JPEG (<=10 KB, <=7 KB) & 5-Arm Causal Audit across >=3 distinct seeds
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from u_physreuse.alignment.ffm_pq8_aligner import (
    CodecPacketizer,
    EqualByteJPEGBaseline,
    FFMAligner,
    PHYS_TARGET_NAMES,
    StandardFeatureBatch,
    select_safe_device,
    train_ffm_aligner,
    train_lfm_baseline,
    train_linear_or_mlp_probe,
    train_self_stitch_baseline,
)
from u_physreuse.eval import FIVE_ARM_CAUSAL_PROTOCOL


_MEDIA_PATH_EXTRA_KEYS: Tuple[str, ...] = (
    "source_frame_path",
    "source_render_path",
    "uav_rgb_path",
    "uav_lwir_path",
    "ugv_fpv_rgb_path",
    "roi_crop_path",
)
_INVALID_ID_SENTINELS = frozenset({"", "none", "nan", "null", "na", "n/a"})


def _validate_id_tokens(raw_values: Any, field_name: str, expected_n: int, role: str = "") -> List[str]:
    """Validate non-empty, non-None, non-NaN, non-sentinel ID tokens before string conversion."""
    arr = np.asarray(raw_values, dtype=object).reshape(-1)
    if arr.shape[0] != expected_n:
        prefix = f"{role} " if role else ""
        raise ValueError(f"{prefix}{field_name} length {arr.shape[0]} != N={expected_n}")
    tokens: List[str] = []
    for i, val in enumerate(arr.tolist()):
        if val is None:
            raise ValueError(f"Invalid None in {field_name} at row {i}" + (f" ({role})" if role else ""))
        if isinstance(val, (float, np.floating)) and not math.isfinite(float(val)):
            raise ValueError(f"Invalid non-finite float in {field_name} at row {i}" + (f" ({role})" if role else ""))
        tok = str(val).strip()
        if tok.lower() in _INVALID_ID_SENTINELS:
            raise ValueError(
                f"Invalid sentinel/empty token {tok!r} in {field_name} at row {i}" + (f" ({role})" if role else "")
            )
        tokens.append(tok)
    return tokens


def _collect_normalized_media_paths(batch: StandardFeatureBatch) -> set[str]:
    """Pool all non-empty media/frame path fields in a split into one normalized path set."""
    pooled: set[str] = set()
    for key in _MEDIA_PATH_EXTRA_KEYS:
        if key not in batch.extras:
            continue
        raw = np.asarray(batch.extras[key], dtype=object).reshape(-1)
        for val in raw.tolist():
            if val is None:
                continue
            if isinstance(val, (float, np.floating)) and not math.isfinite(float(val)):
                continue
            tok = str(val).strip()
            if tok.lower() in _INVALID_ID_SENTINELS:
                continue
            try:
                norm = os.path.normpath(str(Path(tok).resolve()))
            except Exception:
                norm = os.path.normpath(tok)
            pooled.add(norm)
    return pooled


def verify_leak_free_split(
    train_batch: StandardFeatureBatch,
    eval_batch: StandardFeatureBatch,
) -> Dict[str, Any]:
    """Enforce strict isolation by site_id, run_id, (site_id, run_id), and pooled media paths."""
    if train_batch.num_samples == 0 or eval_batch.num_samples == 0:
        raise ValueError(
            f"Train and eval batches must be non-empty (got train={train_batch.num_samples}, eval={eval_batch.num_samples})"
        )

    train_sites = set(train_batch.site_id.tolist())
    eval_sites = set(eval_batch.site_id.tolist())
    site_overlap = train_sites & eval_sites
    if site_overlap:
        raise ValueError(f"Data leakage detected in site_id across splits: {sorted(site_overlap)[:5]}")

    train_runs = set(train_batch.run_id.tolist())
    eval_runs = set(eval_batch.run_id.tolist())
    run_overlap = train_runs & eval_runs
    if run_overlap:
        raise ValueError(f"Data leakage detected in run_id across splits: {sorted(run_overlap)[:5]}")

    train_pairs = set(zip(train_batch.site_id.tolist(), train_batch.run_id.tolist()))
    eval_pairs = set(zip(eval_batch.site_id.tolist(), eval_batch.run_id.tolist()))
    pair_overlap = train_pairs & eval_pairs
    if pair_overlap:
        raise ValueError(f"Data leakage detected in (site_id, run_id) pairs: {sorted(pair_overlap)[:5]}")

    tr_media_paths = _collect_normalized_media_paths(train_batch)
    ev_media_paths = _collect_normalized_media_paths(eval_batch)
    media_overlap = tr_media_paths & ev_media_paths
    if media_overlap:
        raise ValueError(
            f"Data leakage detected in shared media/frame paths across splits: {sorted(media_overlap)[:5]}"
        )

    if "source_frame_id" in train_batch.extras and "source_frame_id" in eval_batch.extras:
        tr_fids = {
            str(v).strip()
            for v in np.asarray(train_batch.extras["source_frame_id"], dtype=object).reshape(-1).tolist()
            if v is not None and str(v).strip().lower() not in _INVALID_ID_SENTINELS
        }
        ev_fids = {
            str(v).strip()
            for v in np.asarray(eval_batch.extras["source_frame_id"], dtype=object).reshape(-1).tolist()
            if v is not None and str(v).strip().lower() not in _INVALID_ID_SENTINELS
        }
        fid_overlap = tr_fids & ev_fids
        if fid_overlap:
            raise ValueError(
                f"Data leakage detected in shared source_frame_id across splits: {sorted(fid_overlap)[:5]}"
            )

    return {
        "leak_free": True,
        "site_disjoint": True,
        "run_disjoint": True,
        "train_runs": len(train_runs),
        "eval_runs": len(eval_runs),
        "train_sites": len(train_sites),
        "eval_sites": len(eval_sites),
    }


def build_sample_identity_keys(batch: StandardFeatureBatch) -> List[Tuple[str, str, str, str]]:
    """Build unique per-sample identity keys (site_id, run_id, modality, id) and reject duplicates/sentinels."""
    if "sample_id" in batch.extras:
        id_field = "sample_id"
        tokens = _validate_id_tokens(batch.extras["sample_id"], id_field, batch.num_samples)
    elif "patch_pair_id" in batch.extras:
        id_field = "patch_pair_id"
        tokens = _validate_id_tokens(batch.extras["patch_pair_id"], id_field, batch.num_samples)
    else:
        raise ValueError(
            "Batch must provide 'sample_id' or 'patch_pair_id' in extras for verified sample identity alignment"
        )

    keys: List[Tuple[str, str, str, str]] = []
    seen = set()
    for i, tok in enumerate(tokens):
        key = (str(batch.site_id[i]), str(batch.run_id[i]), str(batch.modality[i]), tok)
        if key in seen:
            raise ValueError(f"Duplicate sample identity key {key} (from '{id_field}')")
        seen.add(key)
        keys.append(key)
    return keys


def align_batch_by_identity(
    reference: StandardFeatureBatch,
    target: StandardFeatureBatch,
    target_name: str = "target",
    verify_ground_truth: bool = True,
) -> StandardFeatureBatch:
    """Reindex `target` strictly by sample identity to match `reference` row-for-row and verify GT parity."""
    ref_keys = build_sample_identity_keys(reference)
    tgt_keys = build_sample_identity_keys(target)
    if len(ref_keys) != len(tgt_keys):
        raise ValueError(
            f"Sample count mismatch between reference ({len(ref_keys)}) and {target_name} ({len(tgt_keys)})"
        )
    tgt_map = {k: idx for idx, k in enumerate(tgt_keys)}
    missing = [k for k in ref_keys if k not in tgt_map]
    if missing:
        raise ValueError(
            f"Sample identity mismatch: {len(missing)} reference samples missing from {target_name} (e.g. {missing[:3]})"
        )
    order = np.array([tgt_map[k] for k in ref_keys], dtype=np.int64)
    aligned = target.subset(order)

    if verify_ground_truth:
        if not np.array_equal(reference.oracle_semantic, aligned.oracle_semantic):
            raise ValueError(f"Ground-truth oracle_semantic mismatch between reference and {target_name}")
        if not np.array_equal(reference.latent_phys_valid_mask, aligned.latent_phys_valid_mask):
            raise ValueError(f"Ground-truth latent_phys_valid_mask mismatch between reference and {target_name}")
        vm = reference.latent_phys_valid_mask
        if np.any(vm) and not np.allclose(
            reference.latent_phys_targets[vm],
            aligned.latent_phys_targets[vm],
            rtol=1e-5,
            atol=1e-5,
        ):
            raise ValueError(f"Ground-truth latent_phys_targets mismatch between reference and {target_name}")
        has_ref_haz = ("hazard_label" in reference.extras) or bool(np.all(reference.latent_phys_valid_mask[:, 3]))
        has_tgt_haz = ("hazard_label" in aligned.extras) or bool(np.all(aligned.latent_phys_valid_mask[:, 3]))
        if has_ref_haz or has_tgt_haz:
            if not (has_ref_haz and has_tgt_haz):
                raise ValueError(f"Ground-truth hazard availability mismatch between reference and {target_name}")
            if not np.array_equal(derive_hazard_labels(reference), derive_hazard_labels(aligned)):
                raise ValueError(f"Ground-truth hazard_label mismatch between reference and {target_name}")

    return aligned


def compute_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact rank-based ROC-AUC (Mann-Whitney U with average tie ranks)."""
    yt = np.asarray(y_true, dtype=np.int64).reshape(-1)
    ys = np.asarray(y_score, dtype=np.float64).reshape(-1)
    if yt.shape[0] != ys.shape[0] or yt.shape[0] == 0:
        raise ValueError("y_true and y_score must be non-empty and equal length")

    n_pos = int(np.sum(yt == 1))
    n_neg = int(np.sum(yt == 0))
    if n_pos == 0 or n_neg == 0:
        raise ValueError("ROC-AUC requires at least one positive and one negative sample")

    # Sort ascending to assign average ranks 1..N
    order = np.argsort(ys, kind="mergesort")
    ys_sorted = ys[order]
    yt_sorted = yt[order]
    n = len(ys_sorted)
    ranks = np.empty(n, dtype=np.float64)

    i = 0
    while i < n:
        j = i + 1
        while j < n and ys_sorted[j] == ys_sorted[i]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        ranks[i:j] = avg_rank
        i = j

    pos_rank_sum = float(np.sum(ranks[yt_sorted == 1]))
    auc = (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)
    return float(np.clip(auc, 0.0, 1.0))


def compute_r2(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
) -> Dict[str, Optional[float]]:
    """Compute per-dimension and mean R^2 for continuous physics targets.

    Handles:
    - per-target validity masks (unannotated targets are excluded as None)
    - exact constant targets (1.0 when perfectly predicted, 0.0 otherwise)
    - arbitrary positive variance (no fixed cutoff treating tiny nonzero variance as constant)
    """
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch in R^2: {yt.shape} vs {yp.shape}")

    if valid_mask is not None:
        vm = np.asarray(valid_mask, dtype=np.bool_)
        if vm.shape != yt.shape:
            raise ValueError(f"Shape mismatch in valid_mask: {vm.shape} vs {yt.shape}")
    else:
        vm = np.isfinite(yt) & np.isfinite(yp)

    per_target: Dict[str, Optional[float]] = {}
    vals: List[float] = []
    for idx, name in enumerate(PHYS_TARGET_NAMES):
        col_valid = vm[:, idx] & np.isfinite(yt[:, idx]) & np.isfinite(yp[:, idx])
        if not np.any(col_valid):
            per_target[name] = None
            continue
        col_t = yt[col_valid, idx]
        col_p = yp[col_valid, idx]
        ss_res = float(np.sum((col_t - col_p) ** 2))
        is_exact_constant = bool(np.all(col_t == col_t[0]))
        ss_tot = 0.0 if is_exact_constant else float(np.sum((col_t - np.mean(col_t)) ** 2))
        if is_exact_constant or ss_tot == 0.0:
            r2 = 1.0 if (ss_res == 0.0 or np.allclose(col_p, col_t, rtol=0.0, atol=1e-12)) else 0.0
        else:
            r2 = 1.0 - (ss_res / ss_tot)
        per_target[name] = float(r2)
        vals.append(float(r2))
    per_target["mean_r2"] = float(np.mean(vals)) if vals else None
    return per_target


def derive_hazard_labels(batch: StandardFeatureBatch) -> np.ndarray:
    """Return binary hazard labels (1 = hazardous/trap Zone B, 0 = safe Zone A)."""
    if "hazard_label" in batch.extras:
        haz = np.asarray(batch.extras["hazard_label"], dtype=np.int64).reshape(-1)
        if haz.shape[0] != batch.num_samples:
            raise ValueError(f"hazard_label length {haz.shape[0]} != N={batch.num_samples}")
        if "hazard_label_mask" in batch.extras:
            h_mask = np.asarray(batch.extras["hazard_label_mask"], dtype=np.bool_).reshape(-1)
            if h_mask.shape[0] != batch.num_samples:
                raise ValueError(f"hazard_label_mask length {h_mask.shape[0]} != N={batch.num_samples}")
            if np.any(h_mask) and not np.all((haz[h_mask] == 0) | (haz[h_mask] == 1)):
                raise ValueError("Valid hazard_label entries must be strictly binary {0, 1}")
            if not np.all(h_mask):
                missing = ~h_mask
                if not np.all(batch.latent_phys_valid_mask[missing, 3]):
                    raise ValueError(
                        "Unannotated hazard_label entries also lack valid slip_risk target; cannot fabricate hazard labels"
                    )
                out = haz.copy()
                out[missing] = (batch.latent_phys_targets[missing, 3] >= 0.5).astype(np.int64)
                return out
            return haz
        if not np.all((haz == 0) | (haz == 1)):
            raise ValueError("hazard_label must contain strictly binary {0, 1} entries")
        return haz
    # Fallback strictly requires valid continuous slip_risk target
    if not np.all(batch.latent_phys_valid_mask[:, 3]):
        raise ValueError(
            "Cannot derive hazard_label from latent_phys_targets[:, 3] because slip_risk is masked/unavailable"
        )
    return (batch.latent_phys_targets[:, 3] >= 0.5).astype(np.int64)


def _evaluate_same_semantic_auc_and_r2(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    hazard_true: np.ndarray,
    oracle_semantic: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    modalities: Optional[np.ndarray] = None,
) -> Tuple[Dict[str, Any], Optional[float], bool]:
    """Evaluate ROC-AUC strictly within same-semantic/opposite-physics classes plus masked R^2.

    Returns (display_dict, raw_same_semantic_macro_auc_or_None, evaluable_bool).
    Never falls back to overall AUC when no semantic class contains both hazard outcomes.
    """
    risk_score = y_pred[:, 3] - 0.5 * y_pred[:, 0] + 0.35 * y_pred[:, 2]

    has_both_overall = (np.sum(hazard_true == 1) > 0) and (np.sum(hazard_true == 0) > 0)
    overall_auc: Optional[float] = compute_roc_auc(hazard_true, risk_score) if has_both_overall else None

    per_semantic_auc: Dict[str, float] = {}
    for sem in sorted(set(oracle_semantic.tolist())):
        mask = oracle_semantic == sem
        if np.sum(hazard_true[mask] == 1) > 0 and np.sum(hazard_true[mask] == 0) > 0:
            per_semantic_auc[str(sem)] = compute_roc_auc(hazard_true[mask], risk_score[mask])

    evaluable = len(per_semantic_auc) > 0
    raw_macro_auc: Optional[float] = (
        float(np.mean(list(per_semantic_auc.values()))) if evaluable else None
    )
    per_modality_auc: Dict[str, Optional[float]] = {}
    if modalities is not None:
        mod_arr = np.asarray(modalities).astype(str)
        for mod in sorted(set(mod_arr.tolist())):
            m_mask = mod_arr == mod
            sem_aucs_m: List[float] = []
            for sem in sorted(set(oracle_semantic[m_mask].tolist())):
                sm = m_mask & (oracle_semantic == sem)
                if np.sum(hazard_true[sm] == 1) > 0 and np.sum(hazard_true[sm] == 0) > 0:
                    sem_aucs_m.append(compute_roc_auc(hazard_true[sm], risk_score[sm]))
            per_modality_auc[str(mod)] = round(float(np.mean(sem_aucs_m)), 4) if sem_aucs_m else None

    r2_dict = compute_r2(y_true, y_pred, valid_mask=valid_mask)
    display: Dict[str, Any] = {
        "evaluable": evaluable,
        "eligible_semantic_classes": sorted(per_semantic_auc.keys()),
        "same_semantic_macro_auc": round(raw_macro_auc, 4) if raw_macro_auc is not None else None,
        "overall_auc": round(overall_auc, 4) if overall_auc is not None else None,
        "per_semantic_auc": {k: round(v, 4) for k, v in per_semantic_auc.items()},
        "r2": {k: (round(v, 4) if v is not None else None) for k, v in r2_dict.items()},
    }
    if modalities is not None:
        display["per_modality_same_semantic_auc"] = per_modality_auc
    return display, raw_macro_auc, evaluable


def evaluate_gate1_shallow_vs_midlayer(
    mid_train: StandardFeatureBatch,
    mid_eval: StandardFeatureBatch,
    shallow_train: StandardFeatureBatch,
    shallow_eval: StandardFeatureBatch,
    random_train: StandardFeatureBatch,
    random_eval: StandardFeatureBatch,
    modality_dims: Dict[str, int],
    latent_dim: int = 96,
    epochs: int = 60,
    seed: int = 0,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Gate 1: Defeat Shallow Linear Illusion.

    Compares:
    - mid_layer_ffm (continuous & PQ-8 quantized)
    - shallow_0_25_pct
    - mid_layer_lfm
    - untrained_random_encoder
    - self_stitch_capacity_control (Mai et al., CVPR 2026)

    Pass criterion: evaluable (at least one semantic class has both hazard outcomes) AND
    mid-layer FFM PQ-8 beats shallow & random encoder by >= +10 pp full-precision AUC.
    """
    dev = select_safe_device(prefer_gpu=False, requested_device=device)
    split_check = verify_leak_free_split(mid_train, mid_eval)
    verify_leak_free_split(shallow_train, shallow_eval)
    verify_leak_free_split(random_train, random_eval)

    # Align shallow and random eval batches row-for-row to mid_eval by verified sample identity
    shallow_eval_aligned = align_batch_by_identity(mid_eval, shallow_eval, target_name="shallow_eval")
    random_eval_aligned = align_batch_by_identity(mid_eval, random_eval, target_name="random_eval")

    y_eval = mid_eval.latent_phys_targets
    vm_eval = mid_eval.latent_phys_valid_mask
    h_eval = derive_hazard_labels(mid_eval)
    sem_eval = mid_eval.oracle_semantic

    # 1. Mid-layer FFM (primary) + PQ-8
    ffm_model, ffm_train_info = train_ffm_aligner(
        train_batch=mid_train,
        modality_dims=modality_dims,
        latent_dim=latent_dim,
        epochs=epochs,
        use_pq8=True,
        seed=seed,
        device=dev,
    )
    with torch.no_grad():
        x_mid_eval = torch.from_numpy(mid_eval.region_feat).to(dev)
        enc_cont = ffm_model.encode(x_mid_eval, mid_eval.modality, quantize=False)
        enc_pq8 = ffm_model.encode(x_mid_eval, mid_eval.modality, quantize=True)
        pred_ffm_cont = ffm_model.predict_physics(enc_cont["z_phys"]).cpu().numpy()
        pred_ffm_pq8 = ffm_model.predict_physics(enc_pq8["z_phys"]).cpu().numpy()

    res_ffm_cont, _raw_ffm_cont_auc, eval_ffm_cont = _evaluate_same_semantic_auc_and_r2(
        y_eval, pred_ffm_cont, h_eval, sem_eval, valid_mask=vm_eval, modalities=mid_eval.modality
    )
    res_ffm_pq8, raw_ffm_pq8_auc, eval_ffm_pq8 = _evaluate_same_semantic_auc_and_r2(
        y_eval, pred_ffm_pq8, h_eval, sem_eval, valid_mask=vm_eval, modalities=mid_eval.modality
    )

    # 2. Shallow (0%-25%) baseline
    sh_adapter, sh_probe = train_linear_or_mlp_probe(
        train_batch=shallow_train,
        latent_dim=latent_dim,
        epochs=epochs,
        seed=seed,
        device=dev,
    )
    with torch.no_grad():
        x_sh = torch.from_numpy(shallow_eval_aligned.region_feat).to(dev)
        pred_sh = sh_probe.denormalize_preds(sh_probe(sh_adapter(x_sh))).cpu().numpy()
    res_shallow, raw_shallow_auc, eval_shallow = _evaluate_same_semantic_auc_and_r2(
        y_eval,
        pred_sh,
        h_eval,
        sem_eval,
        valid_mask=vm_eval,
        modalities=mid_eval.modality,
    )

    # 3. Mid-layer LFM ablation baseline
    ref_mod = "ugv_rgb" if "ugv_rgb" in modality_dims else sorted(modality_dims.keys())[0]
    lfm_model = train_lfm_baseline(
        train_batch=mid_train,
        modality_dims=modality_dims,
        ref_modality=ref_mod,
        latent_dim=latent_dim,
        epochs=epochs,
        seed=seed,
        device=dev,
    )
    with torch.no_grad():
        z_lfm = lfm_model.encode(x_mid_eval, mid_eval.modality)
        pred_lfm = lfm_model.predict_physics(z_lfm).cpu().numpy()
    res_lfm, raw_lfm_auc, eval_lfm = _evaluate_same_semantic_auc_and_r2(
        y_eval, pred_lfm, h_eval, sem_eval, valid_mask=vm_eval, modalities=mid_eval.modality
    )

    # 4. Untrained random-initialized encoder control
    rand_adapter, rand_probe = train_linear_or_mlp_probe(
        train_batch=random_train,
        latent_dim=latent_dim,
        epochs=epochs,
        seed=seed,
        device=dev,
    )
    with torch.no_grad():
        x_rand = torch.from_numpy(random_eval_aligned.region_feat).to(dev)
        pred_rand = rand_probe.denormalize_preds(rand_probe(rand_adapter(x_rand))).cpu().numpy()
    res_random, raw_random_auc, eval_random = _evaluate_same_semantic_auc_and_r2(
        y_eval,
        pred_rand,
        h_eval,
        sem_eval,
        valid_mask=vm_eval,
        modalities=mid_eval.modality,
    )

    # 5. Self-Stitch same-model capacity control (Mai et al., CVPR 2026)
    stitch_mod = "uav_lwir" if "uav_lwir" in modality_dims else sorted(modality_dims.keys())[0]
    stitch_model = train_self_stitch_baseline(
        train_batch=mid_train,
        target_modality=stitch_mod,
        in_dim=modality_dims[stitch_mod],
        latent_dim=latent_dim,
        epochs=epochs,
        seed=seed,
        device=dev,
    )
    stitch_mask = mid_eval.modality == stitch_mod
    if not np.any(stitch_mask):
        raise ValueError(f"Self-Stitch modality '{stitch_mod}' has 0 samples in mid_eval")
    stitch_eval_sub = mid_eval.subset(stitch_mask)
    with torch.no_grad():
        x_stitch_eval = torch.from_numpy(stitch_eval_sub.region_feat).to(dev)
        pred_stitch = stitch_model.predict_physics(x_stitch_eval).cpu().numpy()
    res_stitch, _raw_stitch_auc, _eval_stitch = _evaluate_same_semantic_auc_and_r2(
        stitch_eval_sub.latent_phys_targets,
        pred_stitch,
        derive_hazard_labels(stitch_eval_sub),
        stitch_eval_sub.oracle_semantic,
        valid_mask=stitch_eval_sub.latent_phys_valid_mask,
    )

    gate_evaluable = bool(
        eval_ffm_cont
        and eval_ffm_pq8
        and eval_shallow
        and eval_lfm
        and eval_random
        and raw_ffm_pq8_auc is not None
        and raw_shallow_auc is not None
        and raw_random_auc is not None
        and raw_lfm_auc is not None
    )

    if not gate_evaluable:
        return {
            "gate": "Gate 1: Defeat Shallow Linear Illusion",
            "evaluable": False,
            "passed": False,
            "reason": "no_same_semantic_class_with_both_hazard_outcomes",
            "threshold_pp": 10.0,
            "split_audit": split_check,
            "margins_pp": {
                "ffm_pq8_minus_shallow": None,
                "ffm_pq8_minus_random": None,
                "ffm_pq8_minus_lfm": None,
            },
            "methods": {
                "mid_layer_ffm_cont": res_ffm_cont,
                "mid_layer_ffm_pq8": res_ffm_pq8,
                "shallow_0_25_pct": res_shallow,
                "mid_layer_lfm": res_lfm,
                "untrained_random_encoder": res_random,
                "self_stitch_capacity_control": res_stitch,
            },
            "ffm_train_info": ffm_train_info,
            "ffm_model": ffm_model,
        }

    # Compute thresholds strictly in full precision; round only report display values
    margin_vs_shallow_pp = (float(raw_ffm_pq8_auc) - float(raw_shallow_auc)) * 100.0
    margin_vs_random_pp = (float(raw_ffm_pq8_auc) - float(raw_random_auc)) * 100.0
    margin_vs_lfm_pp = (float(raw_ffm_pq8_auc) - float(raw_lfm_auc)) * 100.0
    passed = (margin_vs_shallow_pp >= 10.0) and (margin_vs_random_pp >= 10.0)

    return {
        "gate": "Gate 1: Defeat Shallow Linear Illusion",
        "evaluable": True,
        "passed": bool(passed),
        "threshold_pp": 10.0,
        "split_audit": split_check,
        "margins_pp": {
            "ffm_pq8_minus_shallow": round(margin_vs_shallow_pp, 2),
            "ffm_pq8_minus_random": round(margin_vs_random_pp, 2),
            "ffm_pq8_minus_lfm": round(margin_vs_lfm_pp, 2),
        },
        "methods": {
            "mid_layer_ffm_cont": res_ffm_cont,
            "mid_layer_ffm_pq8": res_ffm_pq8,
            "shallow_0_25_pct": res_shallow,
            "mid_layer_lfm": res_lfm,
            "untrained_random_encoder": res_random,
            "self_stitch_capacity_control": res_stitch,
        },
        "ffm_train_info": ffm_train_info,
        "ffm_model": ffm_model,
    }


def _recall_at_k(ranked_is_match: np.ndarray, k: int) -> float:
    if ranked_is_match.shape[0] == 0:
        return 0.0
    k_eff = min(int(k), int(ranked_is_match.shape[1]))
    hits = np.any(ranked_is_match[:, :k_eff], axis=1)
    return float(np.mean(hits))


def _extract_scoped_correspondence_keys(batch: StandardFeatureBatch, role: str) -> List[Tuple[str, str, str]]:
    """Extract unique (site_id, run_id, patch_pair_id) keys, rejecting None/NaN/sentinel tokens."""
    if "patch_pair_id" not in batch.extras:
        raise ValueError(f"Gate 2/3 requires independent 'patch_pair_id' correspondences in {role} batch")
    pids = _validate_id_tokens(batch.extras["patch_pair_id"], "patch_pair_id", batch.num_samples, role=role)
    keys: List[Tuple[str, str, str]] = []
    seen = set()
    for i, pid in enumerate(pids):
        key = (str(batch.site_id[i]), str(batch.run_id[i]), pid)
        if key in seen:
            raise ValueError(f"Ambiguous duplicate correspondence key {key} in {role} batch")
        seen.add(key)
        keys.append(key)
    return keys


def evaluate_gate2_crossview_retrieval(
    ffm_model: FFMAligner,
    mid_eval: StandardFeatureBatch,
    shallow_eval: StandardFeatureBatch,
    query_modality: str = "uav_lwir",
    gallery_modality: str = "ugv_rgb",
    spatial_scale_m: float = 2.0,
    anchor_weight: float = 0.5,
    feature_weight: float = 0.35,
    seed: int = 0,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Gate 2: Extreme Cross-View (0-120 deg) & Altitude (25/40/55 m) LWIR->RGB Retrieval.

    Requires independent (site_id, run_id, patch_pair_id) correspondences, reindexes both shallow
    axes by sample identity, and includes an explicit anchor-only control.

    Pass criterion: 3D-anchored FCF/PQ-8 achieves >= 2x Recall@5 over pure 2D shallow projection
    in the 90-120 deg extreme view-angle bucket, beats semantic baseline, and does not underperform
    the anchor-only control (evaluated in full precision).
    """
    if str(query_modality).strip() == str(gallery_modality).strip():
        raise ValueError(
            f"Gate 2 cross-modal retrieval requires distinct query_modality and gallery_modality, got '{query_modality}'"
        )
    dev = select_safe_device(
        prefer_gpu=False,
        requested_device=device if device is not None else next(ffm_model.parameters()).device,
    )
    rng = np.random.default_rng(seed)

    q_batch = mid_eval.subset(mid_eval.modality == query_modality)
    g_batch = mid_eval.subset(mid_eval.modality == gallery_modality)
    q_sh_raw = shallow_eval.subset(shallow_eval.modality == query_modality)
    g_sh_raw = shallow_eval.subset(shallow_eval.modality == gallery_modality)

    if q_batch.num_samples == 0 or g_batch.num_samples == 0:
        raise ValueError(
            f"Empty query ({q_batch.num_samples}) or gallery ({g_batch.num_samples}) "
            f"for {query_modality} -> {gallery_modality}"
        )

    # P1 #13: Reindex BOTH shallow query and gallery axes by verified sample identity
    q_sh_batch = align_batch_by_identity(q_batch, q_sh_raw, target_name="shallow_eval[query]")
    g_sh_batch = align_batch_by_identity(g_batch, g_sh_raw, target_name="shallow_eval[gallery]")

    # P0 #4: Independent ground-truth correspondences strictly scoped to (site_id, run_id, patch_pair_id)
    q_corr = _extract_scoped_correspondence_keys(q_batch, role="query")
    g_corr = _extract_scoped_correspondence_keys(g_batch, role="gallery")
    g_corr_to_idx = {key: j for j, key in enumerate(g_corr)}
    gt_match = np.zeros((q_batch.num_samples, g_batch.num_samples), dtype=np.bool_)
    for i, key in enumerate(q_corr):
        j = g_corr_to_idx.get(key, None)
        if j is not None:
            gt_match[i, j] = True

    evaluable_q_mask = np.any(gt_match, axis=1)
    if not np.any(evaluable_q_mask):
        raise ValueError(
            "Gate 2 has 0 query samples with a verified (site_id, run_id, patch_pair_id) gallery match"
        )

    # Restrict query arrays cleanly to queries that have verified gallery correspondences
    if not np.all(evaluable_q_mask):
        q_batch = q_batch.subset(evaluable_q_mask)
        q_sh_batch = q_sh_batch.subset(evaluable_q_mask)
        gt_match = gt_match[evaluable_q_mask]

    # Encode query via FCF/PQ-8 & pack/unpack actual byte stream to verify 3D-anchor quantization
    with torch.no_grad():
        x_q = torch.from_numpy(q_batch.region_feat).to(dev)
        x_g = torch.from_numpy(g_batch.region_feat).to(dev)
        enc_q = ffm_model.encode(x_q, q_batch.modality, quantize=True)
        enc_g = ffm_model.encode(x_g, g_batch.modality, quantize=False)

        packetizer = CodecPacketizer(latent_dim=ffm_model.latent_dim)
        pq_idx_np = enc_q["pq_indices"].cpu().numpy()
        pq_packet, pq_stats = packetizer.encode_pq8_frame(
            indices=pq_idx_np,
            anchor_xyz=q_batch.anchor_xyz,
            anchor_radius=q_batch.anchor_radius,
        )
        z_q_dec, xyz_q_dec, _, _ = packetizer.decode_pq8_frame(
            packet=pq_packet,
            num_regions=q_batch.num_samples,
            codebook=ffm_model.codebook,
        )
        z_q_np = F.normalize(z_q_dec, p=2, dim=-1).cpu().numpy()
        z_g_np = F.normalize(enc_g["z_phys"], p=2, dim=-1).cpu().numpy()

    # Pure 2D shallow projection similarity (identity-aligned on both axes; no 3D anchors)
    sh_q = q_sh_batch.region_feat
    sh_g = g_sh_batch.region_feat
    min_d = min(sh_q.shape[1], sh_g.shape[1])
    sh_q_norm = sh_q[:, :min_d] / np.maximum(np.linalg.norm(sh_q[:, :min_d], axis=1, keepdims=True), 1e-6)
    sh_g_norm = sh_g[:, :min_d] / np.maximum(np.linalg.norm(sh_g[:, :min_d], axis=1, keepdims=True), 1e-6)
    sim_2d_shallow = sh_q_norm @ sh_g_norm.T

    # 3D-anchored FCF/PQ-8 MAP log-likelihood (Gaussian 3D anchor + vMF physics latent) + explicit anchor-only control
    sim_feat = z_q_np @ z_g_np.T
    dist_3d = np.linalg.norm(xyz_q_dec[:, None, :] - g_batch.anchor_xyz[None, :, :], axis=-1)
    sim_anchor_only = -anchor_weight * ((dist_3d / spatial_scale_m) ** 2)
    sim_anchored_pq8 = sim_anchor_only + feature_weight * sim_feat

    # Semantic-only baseline: matches oracle_semantic uniformly with small random tie-breaker
    q_sem = q_batch.oracle_semantic.reshape(-1, 1)
    g_sem = g_batch.oracle_semantic.reshape(1, -1)
    sim_semantic = (q_sem == g_sem).astype(np.float32) + rng.uniform(0.0, 0.05, size=gt_match.shape)
    sim_random = rng.uniform(0.0, 1.0, size=gt_match.shape)

    def _ranked_matches(sim_mat: np.ndarray) -> np.ndarray:
        order = np.argsort(-sim_mat, axis=1)
        rows = np.arange(sim_mat.shape[0])[:, None]
        return gt_match[rows, order]

    matches_pq8 = _ranked_matches(sim_anchored_pq8)
    matches_anchor = _ranked_matches(sim_anchor_only)
    matches_feat_only = _ranked_matches(sim_feat)
    matches_2d = _ranked_matches(sim_2d_shallow)
    matches_sem = _ranked_matches(sim_semantic)
    matches_rand = _ranked_matches(sim_random)

    angle_buckets: List[Tuple[str, float, float]] = [
        ("0-30_deg", 0.0, 30.0),
        ("30-60_deg", 30.0, 60.0),
        ("60-90_deg", 60.0, 90.0),
        ("90-120_deg", 90.0, 120.01),
    ]
    alt_buckets = [25.0, 40.0, 55.0]

    def _summarize_slice(mask: np.ndarray) -> Tuple[Dict[str, Any], Dict[str, float]]:
        cnt = int(np.sum(mask))
        if cnt == 0:
            return {"count": 0}, {}
        raw = {
            "pq8_r1": _recall_at_k(matches_pq8[mask], 1),
            "pq8_r5": _recall_at_k(matches_pq8[mask], 5),
            "anchor_r1": _recall_at_k(matches_anchor[mask], 1),
            "anchor_r5": _recall_at_k(matches_anchor[mask], 5),
            "feat_r1": _recall_at_k(matches_feat_only[mask], 1),
            "feat_r5": _recall_at_k(matches_feat_only[mask], 5),
            "sh_r1": _recall_at_k(matches_2d[mask], 1),
            "sh_r5": _recall_at_k(matches_2d[mask], 5),
            "sem_r1": _recall_at_k(matches_sem[mask], 1),
            "sem_r5": _recall_at_k(matches_sem[mask], 5),
            "rand_r1": _recall_at_k(matches_rand[mask], 1),
            "rand_r5": _recall_at_k(matches_rand[mask], 5),
        }
        disp = {
            "count": cnt,
            "anchored_fcf_pq8": {
                "recall@1": round(raw["pq8_r1"], 4),
                "recall@5": round(raw["pq8_r5"], 4),
            },
            "anchor_only_control": {
                "recall@1": round(raw["anchor_r1"], 4),
                "recall@5": round(raw["anchor_r5"], 4),
            },
            "fcf_pq8_feat_only": {
                "recall@1": round(raw["feat_r1"], 4),
                "recall@5": round(raw["feat_r5"], 4),
            },
            "pure_2d_shallow_proj": {
                "recall@1": round(raw["sh_r1"], 4),
                "recall@5": round(raw["sh_r5"], 4),
            },
            "semantic_baseline": {
                "recall@1": round(raw["sem_r1"], 4),
                "recall@5": round(raw["sem_r5"], 4),
            },
            "random_baseline": {
                "recall@1": round(raw["rand_r1"], 4),
                "recall@5": round(raw["rand_r5"], 4),
            },
        }
        return disp, raw

    by_angle: Dict[str, Any] = {}
    by_angle_raw: Dict[str, Dict[str, float]] = {}
    for label, lo, hi in angle_buckets:
        mask = (q_batch.view_angle_deg >= lo) & (q_batch.view_angle_deg < hi)
        by_angle[label], by_angle_raw[label] = _summarize_slice(mask)

    by_altitude: Dict[str, Any] = {}
    for alt in alt_buckets:
        mask = np.abs(q_batch.altitude_m - alt) <= 5.0
        by_altitude[f"{int(alt)}m"], _ = _summarize_slice(mask)

    overall, _ = _summarize_slice(np.ones(q_batch.num_samples, dtype=bool))
    extreme = by_angle["90-120_deg"]
    ext_raw = by_angle_raw["90-120_deg"]

    extreme_cnt = int(extreme.get("count", 0))
    if extreme_cnt == 0:
        return {
            "gate": "Gate 2: Extreme Cross-View (0-120 deg) & Altitude Retrieval",
            "evaluable": False,
            "passed": False,
            "reason": "no_queries_in_90_120_deg_bucket",
            "threshold_90_120_ratio": 2.0,
            "observed_90_120_recall5_ratio": None,
            "observed_90_120_minus_anchor_only_r5_pp": None,
            "pq8_packet_bytes_total": pq_stats["actual_bytes"],
            "overall": overall,
            "by_view_angle": by_angle,
            "by_altitude": by_altitude,
        }

    # Evaluate Gate 2 threshold strictly in full precision
    pq8_r5_ext = float(ext_raw["pq8_r5"])
    sh_r5_ext = float(ext_raw["sh_r5"])
    sem_r5_ext = float(ext_raw["sem_r5"])
    anchor_r5_ext = float(ext_raw["anchor_r5"])

    ratio_90_120 = pq8_r5_ext / max(sh_r5_ext, 1e-4)
    ratio_beats_2x = (pq8_r5_ext >= 2.0 * sh_r5_ext) and (pq8_r5_ext > 0.0)
    passed = (
        ratio_beats_2x
        and (pq8_r5_ext > sem_r5_ext)
        and (pq8_r5_ext >= anchor_r5_ext)
    )

    return {
        "gate": "Gate 2: Extreme Cross-View (0-120 deg) & Altitude Retrieval",
        "evaluable": True,
        "passed": bool(passed),
        "threshold_90_120_ratio": 2.0,
        "observed_90_120_recall5_ratio": round(ratio_90_120, 2),
        "observed_90_120_minus_anchor_only_r5_pp": round((pq8_r5_ext - anchor_r5_ext) * 100.0, 2),
        "pq8_packet_bytes_total": pq_stats["actual_bytes"],
        "overall": overall,
        "by_view_angle": by_angle,
        "by_altitude": by_altitude,
    }


class _ReceiverDecisionHead(nn.Module):
    """Lightweight receiver-side physical hazard policy head fusing local RGB + comm latent."""

    def __init__(self, local_dim: int, comm_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(local_dim + comm_dim, 96),
            nn.GELU(),
            nn.Linear(96, 1),
        )

    def forward(self, z_local: torch.Tensor, z_comm: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([z_local, z_comm], dim=-1)).squeeze(-1)


class _OracleModalityReceiverHead(nn.Module):
    """Arm 1 oracle receiver fusing lossless raw sender observations (uncompressed ROI crop, optional raw_obs,
    and full sender descriptor) with local receiver observations."""

    def __init__(
        self,
        local_in_dim: int,
        sender_in_dim: int,
        raw_obs_dim: int = 0,
        proj_dim: int = 96,
        vis_dim: int = 64,
    ) -> None:
        super().__init__()
        self.raw_obs_dim = int(raw_obs_dim)
        self.local_proj = nn.Sequential(
            nn.LayerNorm(local_in_dim),
            nn.Linear(local_in_dim, proj_dim),
            nn.GELU(),
        )
        self.sender_proj = nn.Sequential(
            nn.LayerNorm(sender_in_dim),
            nn.Linear(sender_in_dim, proj_dim),
            nn.GELU(),
        )
        self.crop_conv = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(32 * 16, vis_dim),
            nn.GELU(),
        )
        fused_dim = 2 * proj_dim + vis_dim
        if self.raw_obs_dim > 0:
            self.raw_obs_proj = nn.Sequential(
                nn.LayerNorm(self.raw_obs_dim),
                nn.Linear(self.raw_obs_dim, vis_dim),
                nn.GELU(),
            )
            fused_dim += vis_dim
        else:
            self.raw_obs_proj = None
        self.head = nn.Sequential(
            nn.Linear(fused_dim, 96),
            nn.GELU(),
            nn.Linear(96, 1),
        )

    def forward(
        self,
        x_local: torch.Tensor,
        x_sender: torch.Tensor,
        raw_crop_bchw: torch.Tensor,
        raw_obs: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        parts = [self.local_proj(x_local), self.sender_proj(x_sender), self.crop_conv(raw_crop_bchw)]
        if self.raw_obs_proj is not None and raw_obs is not None:
            parts.append(self.raw_obs_proj(raw_obs))
        return self.head(torch.cat(parts, dim=-1)).squeeze(-1)


def _extract_lossless_sender_raw_obs(
    s_tr: StandardFeatureBatch,
    s_ev: StandardFeatureBatch,
    device: torch.device,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], int]:
    """Extract lossless sender raw observations (`raw_obs` and/or `lwir_crop`) for Arm 1 Oracle upper bound."""
    tr_parts: List[np.ndarray] = []
    ev_parts: List[np.ndarray] = []

    if "raw_obs" in s_tr.extras and "raw_obs" in s_ev.extras:
        ro_tr = np.asarray(s_tr.extras["raw_obs"], dtype=np.float32).reshape(s_tr.num_samples, -1)
        ro_ev = np.asarray(s_ev.extras["raw_obs"], dtype=np.float32).reshape(s_ev.num_samples, -1)
        if ro_tr.shape[1] != ro_ev.shape[1]:
            raise ValueError(f"raw_obs width mismatch between train ({ro_tr.shape[1]}) and eval ({ro_ev.shape[1]})")
        if not (np.all(np.isfinite(ro_tr)) and np.all(np.isfinite(ro_ev))):
            raise ValueError("raw_obs contains non-finite values")
        tr_parts.append(ro_tr)
        ev_parts.append(ro_ev)

    if "lwir_crop" in s_tr.extras and "lwir_crop" in s_ev.extras:
        lc_tr = np.asarray(s_tr.extras["lwir_crop"], dtype=np.float32)
        lc_ev = np.asarray(s_ev.extras["lwir_crop"], dtype=np.float32)
        if lc_tr.shape[0] != s_tr.num_samples or lc_ev.shape[0] != s_ev.num_samples:
            raise ValueError("lwir_crop length mismatch with sender samples")
        if not (np.all(np.isfinite(lc_tr)) and np.all(np.isfinite(lc_ev))):
            raise ValueError("lwir_crop contains non-finite values")
        # Normalize centikelvin uint16 (~28000..31000) or raw Celsius smoothly using train stats
        lc_tr_flat = lc_tr.reshape(s_tr.num_samples, -1)
        lc_ev_flat = lc_ev.reshape(s_ev.num_samples, -1)
        if lc_tr_flat.shape[1] != lc_ev_flat.shape[1]:
            raise ValueError(f"lwir_crop width mismatch: train {lc_tr_flat.shape[1]} vs eval {lc_ev_flat.shape[1]}")
        mu = float(np.mean(lc_tr_flat))
        sd = max(float(np.std(lc_tr_flat)), 1e-4)
        tr_parts.append((lc_tr_flat - mu) / sd)
        ev_parts.append((lc_ev_flat - mu) / sd)

    if not tr_parts:
        return None, None, 0
    tr_cat = np.concatenate(tr_parts, axis=1).astype(np.float32)
    ev_cat = np.concatenate(ev_parts, axis=1).astype(np.float32)
    return torch.from_numpy(tr_cat).to(device), torch.from_numpy(ev_cat).to(device), int(tr_cat.shape[1])


def _crops_to_lossless_bchw(crops: np.ndarray, device: torch.device) -> torch.Tensor:
    """Convert raw uncompressed RGB crops (N, H, W, 3) or (N, H, W) to float32 [0, 1] BCHW tensor."""
    arr = np.asarray(crops)
    if arr.ndim == 3:
        arr = np.stack([arr, arr, arr], axis=-1)
    if arr.dtype == np.uint8:
        arr_f = arr.astype(np.float32) / 255.0
    elif np.issubdtype(arr.dtype, np.floating):
        arr_f = arr.astype(np.float32)
        if arr_f.size > 0 and float(np.nanmax(arr_f)) > 1.0:
            arr_f = np.clip(arr_f / 255.0, 0.0, 1.0)
        else:
            arr_f = np.clip(arr_f, 0.0, 1.0)
    elif np.issubdtype(arr.dtype, np.unsignedinteger):
        arr_f = arr.astype(np.float32) / float(np.iinfo(arr.dtype).max)
    else:
        arr_f = np.clip(arr.astype(np.float32) / 255.0, 0.0, 1.0)
    bchw = np.ascontiguousarray(arr_f[:, :, :, :3].transpose(0, 3, 1, 2))
    return torch.from_numpy(bchw).to(device)


class _FusedJPEGReceiverProbe(nn.Module):
    """Receiver-side fused probe combining local UGV latent with decoded <=10 KB / <=7 KB JPEG aerial crop."""

    def __init__(self, local_dim: int, visual_dim: int = 64) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.vis_proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 16, visual_dim),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(local_dim + visual_dim, 96),
            nn.GELU(),
            nn.Linear(96, 1),
        )

    def forward(self, z_local: torch.Tensor, img_bchw: torch.Tensor) -> torch.Tensor:
        vis = self.vis_proj(self.conv(img_bchw))
        return self.head(torch.cat([z_local, vis], dim=-1)).squeeze(-1)


def _find_same_semantic_opposite_physics_cohort(
    oracle_semantic: np.ndarray,
    hazard_labels: np.ndarray,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build strict Arm 3 mismatched donors within identical oracle_semantic & opposite hazard.

    Never falls back to a different semantic class or to the original packet.
    Returns (eligible_mask [N] bool, swap_idx [N] int64).
    """
    n = len(oracle_semantic)
    eligible_mask = np.zeros(n, dtype=np.bool_)
    swap_idx = np.full(n, -1, dtype=np.int64)
    for i in range(n):
        candidates = np.where(
            (oracle_semantic == oracle_semantic[i]) & (hazard_labels != hazard_labels[i])
        )[0]
        if len(candidates) > 0:
            eligible_mask[i] = True
            swap_idx[i] = int(rng.choice(candidates))
    return eligible_mask, swap_idx


def _compute_per_scene_mean_comm(
    z_eval: torch.Tensor,
    site_id: np.ndarray,
    run_id: np.ndarray,
    z_train_fallback_mean: torch.Tensor,
) -> torch.Tensor:
    """Construct Arm 4 per-scene (site_id, run_id) intact mean without cross-site pooling or singleton leakage."""
    n = z_eval.shape[0]
    out = torch.empty_like(z_eval)

    scene_groups: Dict[Tuple[str, str], List[int]] = {}
    site_groups: Dict[str, List[int]] = {}
    for i in range(n):
        sc_key = (str(site_id[i]), str(run_id[i]))
        scene_groups.setdefault(sc_key, []).append(i)
        site_groups.setdefault(str(site_id[i]), []).append(i)

    for sc_key, idxs in scene_groups.items():
        if len(idxs) >= 2:
            idx_t = torch.tensor(idxs, dtype=torch.long, device=z_eval.device)
            scene_mean = z_eval[idx_t].mean(dim=0, keepdim=True)
            out[idx_t] = scene_mean.expand(len(idxs), -1)
        else:
            # Singleton scene: strictly exclude idxs[0] so zero private signal leaks
            self_idx = idxs[0]
            other_site_idxs = [j for j in site_groups[sc_key[0]] if j != self_idx]
            if len(other_site_idxs) >= 1:
                idx_t = torch.tensor(other_site_idxs, dtype=torch.long, device=z_eval.device)
                out[self_idx] = z_eval[idx_t].mean(dim=0)
            else:
                out[self_idx] = z_train_fallback_mean
    return out


def _evaluate_jpeg_crop_arm(
    z_local_tr: torch.Tensor,
    train_crops: np.ndarray,
    train_haz: np.ndarray,
    z_local_ev: torch.Tensor,
    eval_crops: np.ndarray,
    eval_haz: np.ndarray,
    eligible_eval_mask: np.ndarray,
    max_bytes_per_frame: int,
    crops_per_frame: int,
    seed: int,
    device: torch.device,
) -> Tuple[float, Dict[str, Any]]:
    """Compress aerial ROI crops strictly under per-frame JPEG byte budget, fuse with local UGV input, and score."""
    if crops_per_frame < 1:
        raise ValueError(f"crops_per_frame must be >= 1, got {crops_per_frame}")
    per_crop_budget = max_bytes_per_frame // crops_per_frame
    if per_crop_budget < 250:
        raise ValueError(
            f"Per-crop JPEG budget {per_crop_budget}B (from {max_bytes_per_frame}B / {crops_per_frame} crops) is too small"
        )

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    compressor = EqualByteJPEGBaseline()

    def _compress_array(crops: np.ndarray) -> Tuple[torch.Tensor, List[int]]:
        decoded = []
        byte_sizes = []
        for idx in range(crops.shape[0]):
            res = compressor.compress_to_budget(crops[idx], max_bytes=per_crop_budget)
            decoded.append(res.decoded_rgb.astype(np.float32) / 255.0)
            byte_sizes.append(res.byte_count)
        arr = np.stack(decoded, axis=0).transpose(0, 3, 1, 2)  # (N, 3, H, W)
        return torch.from_numpy(arr).to(device), byte_sizes

    x_tr, _tr_bytes = _compress_array(train_crops)
    x_ev_all, ev_bytes_all = _compress_array(eval_crops)
    y_tr = torch.from_numpy(train_haz.astype(np.float32)).to(device)

    probe = _FusedJPEGReceiverProbe(local_dim=int(z_local_tr.shape[1])).to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=2e-3, weight_decay=1e-4)
    n = x_tr.shape[0]
    bsz = min(64, max(8, n))
    for _ in range(25):
        perm = rng.permutation(n)
        for s in range(0, n, bsz):
            idx_t = torch.from_numpy(perm[s : s + bsz]).to(device)
            logits = probe(z_local_tr[idx_t], x_tr[idx_t])
            loss = F.binary_cross_entropy_with_logits(logits, y_tr[idx_t])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    probe.eval()
    elig_t = torch.from_numpy(np.where(eligible_eval_mask)[0]).to(device)
    with torch.no_grad():
        probs = torch.sigmoid(probe(z_local_ev[elig_t], x_ev_all[elig_t])).cpu().numpy()
    preds = (probs >= 0.5).astype(np.int64)
    acc = float(np.mean(preds == eval_haz[eligible_eval_mask]))

    ev_bytes_elig = [ev_bytes_all[i] for i in np.where(eligible_eval_mask)[0]]
    mean_frame_bytes = float(np.mean(ev_bytes_elig)) * crops_per_frame
    max_frame_bytes = int(np.max(ev_bytes_elig)) * crops_per_frame
    if max_frame_bytes > max_bytes_per_frame:
        raise AssertionError(
            f"JPEG frame exceeded strict byte budget: {max_frame_bytes} > {max_bytes_per_frame}"
        )
    return acc, {
        "mean_bytes_per_crop": round(float(np.mean(ev_bytes_elig)), 1),
        "mean_frame_bytes": round(mean_frame_bytes, 1),
        "max_frame_bytes": max_frame_bytes,
        "target_max_frame_bytes": max_bytes_per_frame,
        "strictly_within_budget": max_frame_bytes <= max_bytes_per_frame,
    }


def _strict_pair_sender_receiver(
    batch: StandardFeatureBatch,
    sender_modality: str,
    receiver_modality: str,
    split_label: str,
) -> Tuple[StandardFeatureBatch, StandardFeatureBatch]:
    """Strictly join sender and receiver rows on verified (site_id, run_id, patch_pair_id) correspondences."""
    s_sub = batch.subset(batch.modality == sender_modality)
    r_sub = batch.subset(batch.modality == receiver_modality)
    if s_sub.num_samples == 0 or r_sub.num_samples == 0:
        raise ValueError(
            f"Gate 3 ({split_label}): empty sender ({s_sub.num_samples}) or receiver ({r_sub.num_samples}) "
            f"for {sender_modality} -> {receiver_modality}"
        )

    s_keys = _extract_scoped_correspondence_keys(s_sub, role=f"{split_label}.sender")
    r_keys = _extract_scoped_correspondence_keys(r_sub, role=f"{split_label}.receiver")
    r_map = {k: idx for idx, k in enumerate(r_keys)}
    s_map = {k: idx for idx, k in enumerate(s_keys)}

    shared_keys = sorted(set(s_map.keys()) & set(r_map.keys()))
    if not shared_keys:
        raise ValueError(
            f"Gate 3 ({split_label}): empty sender-receiver join on verified (site_id, run_id, patch_pair_id)"
        )

    keep_s = np.array([s_map[k] for k in shared_keys], dtype=np.int64)
    keep_r = np.array([r_map[k] for k in shared_keys], dtype=np.int64)
    s_joined = s_sub.subset(keep_s)
    r_joined = r_sub.subset(keep_r)

    if not np.array_equal(s_joined.oracle_semantic, r_joined.oracle_semantic):
        raise ValueError(f"Gate 3 ({split_label}): inconsistent oracle_semantic across joined sender/receiver pairs")
    if not np.array_equal(derive_hazard_labels(s_joined), derive_hazard_labels(r_joined)):
        raise ValueError(f"Gate 3 ({split_label}): inconsistent hazard labels across joined sender/receiver pairs")
    return s_joined, r_joined


def evaluate_gate3_causal_and_jpeg(
    mid_train: StandardFeatureBatch,
    mid_eval: StandardFeatureBatch,
    modality_dims: Dict[str, int],
    sender_modality: str = "uav_lwir",
    receiver_modality: str = "ugv_rgb",
    latent_dim: int = 96,
    epochs: int = 60,
    seeds: Sequence[int] = (0, 1, 2),
    crops_per_frame: int = 8,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Gate 3: Equal-Bandwidth vs Fused Local+JPEG (<=10 KB / <=7 KB) & 5-Arm Causal Audit across >= 3 distinct seeds.

    Pass criteria (computed in full precision on identical eligible cohort):
    - Evaluable (>=1 eval sample has a same-semantic opposite-physics donor for Arm 3)
    - Mean Delta_causal = Score(Arm 2) - Score(Arm 3) >= +20 pp
    - Mean Score(Arm 2) > Mean Score(Arm 4 per-scene mean)
    - Mean Score(Arm 2) > Mean Score(Arm 5 local-only)
    - Mean Score(Arm 2) > Mean Score(Fused Local + 10 KB JPEG)
    """
    seed_list = [int(s) for s in seeds]
    if len(set(seed_list)) != len(seed_list):
        raise ValueError(f"Gate 3 requires distinct seeds (got duplicates: {seed_list})")
    if len(seed_list) < 3:
        raise ValueError(f"Gate 3 requires >= 3 distinct seeds, got {len(seed_list)}")
    if str(sender_modality).strip() == str(receiver_modality).strip():
        raise ValueError(
            f"Gate 3 cross-modal causal audit requires distinct sender_modality and receiver_modality, got '{sender_modality}'"
        )

    dev = select_safe_device(prefer_gpu=False, requested_device=device)
    verify_leak_free_split(mid_train, mid_eval)

    s_tr, r_tr = _strict_pair_sender_receiver(mid_train, sender_modality, receiver_modality, split_label="train")
    s_ev, r_ev = _strict_pair_sender_receiver(mid_eval, sender_modality, receiver_modality, split_label="eval")
    haz_tr = derive_hazard_labels(s_tr)
    haz_ev = derive_hazard_labels(s_ev)

    if "roi_crop" not in s_tr.extras or "roi_crop" not in s_ev.extras:
        raise ValueError("Gate 3 requires 'roi_crop' aerial RGB image crops in sender batch extras for JPEG baseline")
    if "roi_crop_valid_mask" in s_tr.extras and not np.all(np.asarray(s_tr.extras["roi_crop_valid_mask"], dtype=np.bool_)):
        raise ValueError("Gate 3 train sender batch contains invalid/missing roi_crop entries")
    if "roi_crop_valid_mask" in s_ev.extras and not np.all(np.asarray(s_ev.extras["roi_crop_valid_mask"], dtype=np.bool_)):
        raise ValueError("Gate 3 eval sender batch contains invalid/missing roi_crop entries")
    tr_crops = s_tr.extras["roi_crop"]
    ev_crops = s_ev.extras["roi_crop"]
    if tr_crops.ndim not in (3, 4) or tr_crops.shape[0] != s_tr.num_samples:
        raise ValueError(f"Invalid train roi_crop shape {tr_crops.shape} for {s_tr.num_samples} sender samples")
    if ev_crops.ndim not in (3, 4) or ev_crops.shape[0] != s_ev.num_samples:
        raise ValueError(f"Invalid eval roi_crop shape {ev_crops.shape} for {s_ev.num_samples} sender samples")

    # P1 #14: Determine strict eligible cohort (identical across all 5 arms + JPEG baselines)
    elig_check_mask, _ = _find_same_semantic_opposite_physics_cohort(
        s_ev.oracle_semantic, haz_ev, np.random.default_rng(0)
    )
    eligible_count = int(np.sum(elig_check_mask))
    if eligible_count == 0:
        return {
            "gate": "Gate 3: Equal-Bandwidth vs JPEG & 5-Arm Causal Audit",
            "evaluable": False,
            "passed": False,
            "reason": "no_eligible_same_semantic_opposite_physics_cohort",
            "num_seeds": len(seed_list),
            "eval_total_pairs": int(len(haz_ev)),
            "eval_eligible_cohort_size": 0,
            "threshold_delta_causal_pp": 20.0,
            "mean_delta_causal_pp": None,
            "std_delta_causal_pp": None,
            "arm2_minus_arm4_pp": None,
            "arm2_minus_arm5_pp": None,
            "arm2_minus_jpeg10kb_pp": None,
            "arms_summary": {},
            "jpeg_10kb_summary": {},
            "jpeg_7kb_summary": {},
            "per_seed": [],
        }

    sender_raw_dim = int(modality_dims[sender_modality])
    receiver_raw_dim = int(modality_dims[receiver_modality])

    # Full-precision accumulators across seeds (P1 #22)
    raw_arm_scores: Dict[str, List[float]] = {arm_name: [] for arm_name in FIVE_ARM_CAUSAL_PROTOCOL}
    raw_deltas_pp: List[float] = []
    raw_j10_scores: List[float] = []
    raw_j7_scores: List[float] = []
    per_seed_records: List[Dict[str, Any]] = []

    elig_idx_np = np.where(elig_check_mask)[0]
    elig_idx_t = torch.from_numpy(elig_idx_np).to(dev)
    haz_ev_elig = haz_ev[elig_check_mask]

    for seed in seed_list:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)

        ffm_model, _ = train_ffm_aligner(
            train_batch=mid_train,
            modality_dims=modality_dims,
            latent_dim=latent_dim,
            epochs=epochs,
            use_pq8=True,
            seed=seed,
            device=dev,
        )

        # Encode training & eval streams; decode PQ-8 via actual binary packetizer for Arm 2..4
        packetizer = CodecPacketizer(latent_dim=latent_dim)
        with torch.no_grad():
            z_r_tr = ffm_model.encode(torch.from_numpy(r_tr.region_feat).to(dev), r_tr.modality, quantize=False)["z_phys"]
            z_s_tr_enc = ffm_model.encode(torch.from_numpy(s_tr.region_feat).to(dev), s_tr.modality, quantize=True)
            z_s_tr_pq8 = z_s_tr_enc["z_phys"]

            z_r_ev = ffm_model.encode(torch.from_numpy(r_ev.region_feat).to(dev), r_ev.modality, quantize=False)["z_phys"]
            z_s_ev_enc = ffm_model.encode(torch.from_numpy(s_ev.region_feat).to(dev), s_ev.modality, quantize=True)

            # Pack & unpack actual PQ-8 bytes for Arm 2..4
            pq_pkt, _ = packetizer.encode_pq8_frame(
                indices=z_s_ev_enc["pq_indices"].cpu().numpy(),
                anchor_xyz=s_ev.anchor_xyz,
                anchor_radius=s_ev.anchor_radius,
            )
            z_s_ev_pq8, _, _, _ = packetizer.decode_pq8_frame(
                packet=pq_pkt,
                num_regions=s_ev.num_samples,
                codebook=ffm_model.codebook,
            )

        y_tr_t = torch.from_numpy(haz_tr.astype(np.float32)).to(dev)
        n_tr = z_r_tr.shape[0]
        bsz = min(128, max(16, n_tr))

        # P1 #15 + #8: Arm 1 dedicated oracle receiver trained on lossless raw sender observations
        # (uncompressed roi_crop + optional raw_obs + lossless sender/local descriptors)
        x_r_tr_raw = torch.from_numpy(r_tr.region_feat[:, :receiver_raw_dim]).to(dev)
        x_s_tr_raw = torch.from_numpy(s_tr.region_feat[:, :sender_raw_dim]).to(dev)
        x_r_ev_raw = torch.from_numpy(r_ev.region_feat[:, :receiver_raw_dim]).to(dev)
        x_s_ev_raw = torch.from_numpy(s_ev.region_feat[:, :sender_raw_dim]).to(dev)
        tr_crops_lossless_t = _crops_to_lossless_bchw(tr_crops, dev)
        ev_crops_lossless_t = _crops_to_lossless_bchw(ev_crops, dev)

        raw_obs_tr_t, raw_obs_ev_t, raw_obs_dim = _extract_lossless_sender_raw_obs(s_tr, s_ev, dev)

        oracle_head = _OracleModalityReceiverHead(
            local_in_dim=receiver_raw_dim,
            sender_in_dim=sender_raw_dim,
            raw_obs_dim=raw_obs_dim,
            proj_dim=latent_dim,
        ).to(dev)
        opt_oracle = torch.optim.AdamW(oracle_head.parameters(), lr=3e-3, weight_decay=1e-4)
        for _ in range(30):
            perm = rng.permutation(n_tr)
            for s in range(0, n_tr, bsz):
                idx_t = torch.from_numpy(perm[s : s + bsz]).to(dev)
                ro_b = raw_obs_tr_t[idx_t] if raw_obs_tr_t is not None else None
                logits = oracle_head(x_r_tr_raw[idx_t], x_s_tr_raw[idx_t], tr_crops_lossless_t[idx_t], ro_b)
                loss = F.binary_cross_entropy_with_logits(logits, y_tr_t[idx_t])
                opt_oracle.zero_grad(set_to_none=True)
                loss.backward()
                opt_oracle.step()
        oracle_head.eval()
        with torch.no_grad():
            ro_ev_elig = raw_obs_ev_t[elig_idx_t] if raw_obs_ev_t is not None else None
            oracle_probs = torch.sigmoid(
                oracle_head(x_r_ev_raw[elig_idx_t], x_s_ev_raw[elig_idx_t], ev_crops_lossless_t[elig_idx_t], ro_ev_elig)
            ).cpu().numpy()
        arm1_score = float(np.mean((oracle_probs >= 0.5).astype(np.int64) == haz_ev_elig))

        # Communication-boundary receiver head for Arms 2..5
        dec_head = _ReceiverDecisionHead(local_dim=latent_dim, comm_dim=latent_dim).to(dev)
        opt = torch.optim.AdamW(dec_head.parameters(), lr=3e-3, weight_decay=1e-4)
        for _ in range(45):
            perm = rng.permutation(n_tr)
            for s in range(0, n_tr, bsz):
                idx_t = torch.from_numpy(perm[s : s + bsz]).to(dev)
                zr = z_r_tr[idx_t]
                zs = z_s_tr_pq8[idx_t]
                drop_mask = (torch.rand(len(idx_t), 1, device=dev) > 0.15).float()
                logits = dec_head(zr, zs * drop_mask)
                loss = F.binary_cross_entropy_with_logits(logits, y_tr_t[idx_t])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()

        dec_head.eval()
        z_r_ev_elig = z_r_ev[elig_idx_t]

        def _score_comm_arm(z_comm_elig: torch.Tensor) -> float:
            with torch.no_grad():
                probs = torch.sigmoid(dec_head(z_r_ev_elig, z_comm_elig)).cpu().numpy()
            preds = (probs >= 0.5).astype(np.int64)
            return float(np.mean(preds == haz_ev_elig))

        # Strictly at the communication boundary on identical eligible cohort:
        elig_seed_mask, mismatch_idx = _find_same_semantic_opposite_physics_cohort(
            s_ev.oracle_semantic, haz_ev, rng
        )
        assert np.array_equal(elig_seed_mask, elig_check_mask)

        z_arm2_true = z_s_ev_pq8[elig_idx_t]
        z_arm3_mismatch = z_s_ev_pq8[torch.from_numpy(mismatch_idx[elig_idx_np]).to(dev)]
        # P1 #16: Per-scene (site_id, run_id) mean instead of pooling across all held-out sites/runs
        z_scene_mean_all = _compute_per_scene_mean_comm(
            z_eval=z_s_ev_pq8,
            site_id=s_ev.site_id,
            run_id=s_ev.run_id,
            z_train_fallback_mean=z_s_tr_pq8.mean(dim=0),
        )
        z_arm4_mean = z_scene_mean_all[elig_idx_t]
        z_arm5_zero = torch.zeros_like(z_arm2_true)

        arm_scores = {
            FIVE_ARM_CAUSAL_PROTOCOL[0]: arm1_score,
            FIVE_ARM_CAUSAL_PROTOCOL[1]: _score_comm_arm(z_arm2_true),
            FIVE_ARM_CAUSAL_PROTOCOL[2]: _score_comm_arm(z_arm3_mismatch),
            FIVE_ARM_CAUSAL_PROTOCOL[3]: _score_comm_arm(z_arm4_mean),
            FIVE_ARM_CAUSAL_PROTOCOL[4]: _score_comm_arm(z_arm5_zero),
        }

        # P1 #17: Fused local UGV + equal-byte JPEG baselines on identical pairs & eligible cohort
        jpeg10_acc, jpeg10_stats = _evaluate_jpeg_crop_arm(
            z_local_tr=z_r_tr,
            train_crops=tr_crops,
            train_haz=haz_tr,
            z_local_ev=z_r_ev,
            eval_crops=ev_crops,
            eval_haz=haz_ev,
            eligible_eval_mask=elig_check_mask,
            max_bytes_per_frame=10_000,
            crops_per_frame=crops_per_frame,
            seed=seed,
            device=dev,
        )
        jpeg7_acc, jpeg7_stats = _evaluate_jpeg_crop_arm(
            z_local_tr=z_r_tr,
            train_crops=tr_crops,
            train_haz=haz_tr,
            z_local_ev=z_r_ev,
            eval_crops=ev_crops,
            eval_haz=haz_ev,
            eligible_eval_mask=elig_check_mask,
            max_bytes_per_frame=7_000,
            crops_per_frame=crops_per_frame,
            seed=seed,
            device=dev,
        )

        delta_causal_pp = (
            arm_scores[FIVE_ARM_CAUSAL_PROTOCOL[1]] - arm_scores[FIVE_ARM_CAUSAL_PROTOCOL[2]]
        ) * 100.0

        for arm_name in FIVE_ARM_CAUSAL_PROTOCOL:
            raw_arm_scores[arm_name].append(arm_scores[arm_name])
        raw_deltas_pp.append(delta_causal_pp)
        raw_j10_scores.append(jpeg10_acc)
        raw_j7_scores.append(jpeg7_acc)

        per_seed_records.append(
            {
                "seed": int(seed),
                "arms": {k: round(v, 4) for k, v in arm_scores.items()},
                "delta_causal_pp": round(delta_causal_pp, 2),
                "jpeg_10kb_score": round(jpeg10_acc, 4),
                "jpeg_7kb_score": round(jpeg7_acc, 4),
                "jpeg_10kb_bytes": jpeg10_stats,
                "jpeg_7kb_bytes": jpeg7_stats,
            }
        )

    # P1 #22: Aggregate statistics & evaluate gate criteria strictly in full precision
    raw_arm_means: Dict[str, float] = {}
    agg_arms: Dict[str, Dict[str, float]] = {}
    for arm_name in FIVE_ARM_CAUSAL_PROTOCOL:
        vals = raw_arm_scores[arm_name]
        m = float(np.mean(vals))
        s = float(np.std(vals, ddof=1))
        raw_arm_means[arm_name] = m
        agg_arms[arm_name] = {"mean": round(m, 4), "std": round(s, 4)}

    mean_delta_pp = float(np.mean(raw_deltas_pp))
    std_delta_pp = float(np.std(raw_deltas_pp, ddof=1))
    mean_arm2 = raw_arm_means[FIVE_ARM_CAUSAL_PROTOCOL[1]]
    mean_arm4 = raw_arm_means[FIVE_ARM_CAUSAL_PROTOCOL[3]]
    mean_arm5 = raw_arm_means[FIVE_ARM_CAUSAL_PROTOCOL[4]]
    mean_j10 = float(np.mean(raw_j10_scores))
    std_j10 = float(np.std(raw_j10_scores, ddof=1))
    mean_j7 = float(np.mean(raw_j7_scores))
    std_j7 = float(np.std(raw_j7_scores, ddof=1))

    all_j10_ok = all(r["jpeg_10kb_bytes"]["strictly_within_budget"] for r in per_seed_records)
    all_j7_ok = all(r["jpeg_7kb_bytes"]["strictly_within_budget"] for r in per_seed_records)

    passed = (
        mean_delta_pp >= 20.0
        and mean_arm2 > mean_arm4
        and mean_arm2 > mean_arm5
        and mean_arm2 > mean_j10
        and all_j10_ok
        and all_j7_ok
    )

    return {
        "gate": "Gate 3: Equal-Bandwidth vs JPEG & 5-Arm Causal Audit",
        "evaluable": True,
        "passed": bool(passed),
        "num_seeds": len(seed_list),
        "eval_total_pairs": int(len(haz_ev)),
        "eval_eligible_cohort_size": eligible_count,
        "threshold_delta_causal_pp": 20.0,
        "mean_delta_causal_pp": round(mean_delta_pp, 2),
        "std_delta_causal_pp": round(std_delta_pp, 2),
        "arm2_minus_arm4_pp": round((mean_arm2 - mean_arm4) * 100.0, 2),
        "arm2_minus_arm5_pp": round((mean_arm2 - mean_arm5) * 100.0, 2),
        "arms_summary": agg_arms,
        "jpeg_10kb_summary": {
            "mean_score": round(mean_j10, 4),
            "std_score": round(std_j10, 4),
            "all_strictly_le_10kb": all_j10_ok,
        },
        "jpeg_7kb_summary": {
            "mean_score": round(mean_j7, 4),
            "std_score": round(std_j7, 4),
            "all_strictly_le_7kb": all_j7_ok,
        },
        "arm2_minus_jpeg10kb_pp": round((mean_arm2 - mean_j10) * 100.0, 2),
        "per_seed": per_seed_records,
    }
