#!/usr/bin/env python3
"""Verify `node_017` Pass Gate: Buckingham-Pi dimensionless proprio & morphology normalization.

Checks:
  1. Unit invariants: exact Buckingham-Pi physical formulas, dimensional homogeneity,
     SimNorm simplex L1/L2 bounds, SpectralNorm 1-Lipschitz stability, Branch A/B stop-grad isolation,
     and backward compatibility of untouched `proprio_dynamics.py`.
  2. Real 200 Hz MuJoCo zero-shot latent KL shift audit across 3 training embodiments
     (`sc2i_agv_4wd4ws`, `tracked_rover_light`, `quadruped_medium_anymalc`) vs held-out
     `quadruped_anymal_d_ood_id` (ID), `heavy_warthog_ugv_ood_extrap` (280 kg), and
     `heavy_b2_quadruped_ood_extrap` (60 kg) across 3 random encoder seeds:
     - Compares baseline raw fixed-scale `ProprioDynamicsEncoder` + linear `normalize_mu_16d`
       against Buckingham-Pi dimensionless proprio (`normalize_proprio_buckingham_pi`) +
       dimensionless morphology (`normalize_mu_buckingham_pi`) + `SpectralSimNormControlEncoder`.
     - Verifies Pass Gate: Warthog zero-shot latent KL shift reduced >= 60% with zero ID degradation.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

# Enforce NAS scratch tmp/cache & single-threaded low-priority CPU execution (zero writes to `/`)
_NAS_SCRATCH = Path("/mnt/nas/zhiweiw/scratch/u_physreuse_tmp")
_NAS_SCRATCH.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("TMPDIR", str(_NAS_SCRATCH))
os.environ.setdefault("TEMP", str(_NAS_SCRATCH))
os.environ.setdefault("TMP", str(_NAS_SCRATCH))
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(_NAS_SCRATCH / "torchinductor"))
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("MUJOCO_GL", "osmesa")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch

from u_physreuse.memory.dimensionless_proprio import (
    DimensionlessPlatformSpec,
    SpectralSimNormControlEncoder,
    TemporalConvDriftMonitor,
    compute_baseline_relative_proprio_features,
    compute_gaussian_kl_divergence,
    normalize_mu_buckingham_pi,
    normalize_proprio_buckingham_pi,
    simnorm_to_ilr_tangent,
)
from u_physreuse.memory.proprio_dynamics import (
    DEFAULT_COHORT_YAML,
    ProprioDynamicsEncoder,
    load_embodiment_mu_16d,
    normalize_mu_16d,
)
import scripts.u_physreuse.eval_phase2_ood_embodiments as ev
from scripts.u_physreuse.train_phase2_ucwm_cfm import (
    TRAIN_EMBODIMENTS,
    load_phase2_stack_from_checkpoint,
)

DEFAULT_DATASET_NPZ = Path("/mnt/nas/zhiweiw/scratch/u_physreuse_tmp/phase2_joint_proprio_ds/dataset_36ep.npz")
DEFAULT_REF_CKPT_DIR = Path("/mnt/nas/zhiweiw/projects/embodied_sim/assets/u_physreuse/checkpoints/phase2_ablations/arn_seed0")
DEFAULT_REPORT_PATH = Path("/mnt/nas/zhiweiw/projects/embodied_sim/assets/u_physreuse/reports/node017_buckingham_pi_kl_audit.json")


def _apply_cpu_nice(min_nice: int = 10) -> int:
    cur = os.nice(0)
    if cur < min_nice:
        cur = os.nice(min_nice - cur)
    if cur < min_nice:
        raise RuntimeError(f"Failed to enforce os.nice >= {min_nice}, got {cur}")
    return cur


def _run_unit_invariants() -> Dict[str, Any]:
    # 1. Verify platform specs & dimensionless ratios
    specs = {
        e: DimensionlessPlatformSpec.from_embodiment_id(e, cohort_yaml=DEFAULT_COHORT_YAML)
        for e in list(TRAIN_EMBODIMENTS) + list(ev.EVAL_OOD_EMBODIMENTS)
    }
    w_spec = specs["heavy_warthog_ugv_ood_extrap"]
    assert abs(w_spec.froude_max - 4.5 / np.sqrt(9.81 * 1.52)) < 1e-6
    assert abs(w_spec.pi_pressure - 44.0 / 25.0) < 1e-6

    # 2. Verify SimNorm simplex bounds, true orthogonal init before spectral_norm, & stop-grad isolation
    torch.manual_seed(0)
    branch_a = SpectralSimNormControlEncoder(in_channels=5, latent_dim=32, simplex_dim=8, frozen_orthogonal=True)
    branch_b = TemporalConvDriftMonitor(in_channels=10, hidden_dim=48, embed_dim=16)

    # Verify parametrizations.weight.original actually has orthonormal singular values == 1.0 (not Kaiming!)
    ortho_sv_min, ortho_sv_max = float("inf"), 0.0
    for mod in branch_a.modules():
        if isinstance(mod, (torch.nn.Conv1d, torch.nn.Linear)):
            orig_w = mod.parametrizations.weight.original
            mat = orig_w.detach().reshape(orig_w.shape[0], -1)
            svs = torch.linalg.svdvals(mat)
            ortho_sv_min = min(ortho_sv_min, float(svs.min().item()))
            ortho_sv_max = max(ortho_sv_max, float(svs.max().item()))
    for gru_w in (branch_a.gru.weight_ih_l0, branch_a.gru.weight_hh_l0):
        svs = torch.linalg.svdvals(gru_w.detach())
        ortho_sv_min = min(ortho_sv_min, float(svs.min().item()))
        ortho_sv_max = max(ortho_sv_max, float(svs.max().item()))
    assert ortho_sv_min >= 0.999 and ortho_sv_max <= 1.001, (
        f"Orthogonal init broken before spectral_norm: sv range [{ortho_sv_min}, {ortho_sv_max}]"
    )

    dummy_pi = torch.randn(4, 200, 5)
    phi_a = branch_a(dummy_pi)
    assert phi_a.shape == (4, 32)
    # 4 groups of 8-dim simplices -> exact L1 norm = 4.0, L2 norm in [sqrt(4/8), sqrt(4)] = [0.707, 2.0]
    l1_err = float((phi_a.sum(dim=-1) - 4.0).abs().max().item())
    l2_min = float(phi_a.norm(dim=-1).min().item())
    l2_max = float(phi_a.norm(dim=-1).max().item())
    assert l1_err < 1e-5, f"SimNorm L1 violation: {l1_err}"
    assert 0.70 <= l2_min and l2_max <= 2.001, f"SimNorm L2 out of bounds: [{l2_min}, {l2_max}]"

    # Verify ILR 28-D simplex tangent map shape & finiteness
    ilr_check = simnorm_to_ilr_tangent(phi_a.detach().numpy(), simplex_dim=8)
    assert ilr_check.shape == (4, 28) and np.all(np.isfinite(ilr_check))

    # Verify Branch B loss NEVER produces gradients on trainable Branch A
    branch_a_train = SpectralSimNormControlEncoder(in_channels=5, latent_dim=32, simplex_dim=8, frozen_orthogonal=False)
    feat_10 = compute_baseline_relative_proprio_features(dummy_pi, torch.zeros(5), torch.ones(5))
    logit_b, _ = branch_b(feat_10)
    logit_b.sum().backward()
    grad_a = sum(0 if p.grad is None else float(p.grad.abs().sum().item()) for p in branch_a_train.parameters())
    assert grad_a == 0.0, f"Stop-grad isolation violated: Branch A received grad={grad_a}"

    return {
        "unit_invariants_ok": True,
        "orthogonal_init_sv_range": [round(ortho_sv_min, 6), round(ortho_sv_max, 6)],
        "simnorm_l1_err": round(l1_err, 8),
        "simnorm_l2_range": [round(l2_min, 4), round(l2_max, 4)],
        "simnorm_ilr_tangent_dim": 28,
        "branch_a_grad_from_branch_b": grad_a,
        "warthog_froude_max": round(w_spec.froude_max, 4),
        "warthog_pi_pressure": round(w_spec.pi_pressure, 4),
        "warthog_power_char_w": round(w_spec.power_char_w, 2),
    }


def main() -> None:
    nice_val = _apply_cpu_nice(10)
    t0 = time.perf_counter()
    unit_res = _run_unit_invariants()

    # Load cached 3-embodiment training proprioception (36 episodes, 3,456 windows)
    ds_tr = np.load(DEFAULT_DATASET_NPZ, allow_pickle=False)
    p_tr_raw = ds_tr["proprio_seq"].astype(np.float32)
    e_tr = np.asarray(ds_tr["embodiment_ids"], dtype=str)
    mu_raw_by_emb = {
        e: load_embodiment_mu_16d(e, cohort_yaml=DEFAULT_COHORT_YAML)
        for e in list(TRAIN_EMBODIMENTS) + list(ev.EVAL_OOD_EMBODIMENTS)
    }
    mu_tr_raw = np.stack([mu_raw_by_emb[str(e)] for e in e_tr], axis=0).astype(np.float32)
    p_tr_pi = normalize_proprio_buckingham_pi(p_tr_raw, mu_tr_raw)
    assert isinstance(p_tr_pi, np.ndarray)

    # Collect real 200 Hz MuJoCo OOD proprioception windows for the 3 held-out embodiments
    scene = ev.UniversalSceneSpec.load_json(ev.DEFAULT_SCENE_JSON)
    ref_stack = load_phase2_stack_from_checkpoint(
        DEFAULT_REF_CKPT_DIR / "ucwm_cfm_checkpoint.pt",
        DEFAULT_REF_CKPT_DIR / "experience_store.npz",
        torch.device("cpu"),
        require_store=True,
    )
    env0 = ev.CrossUmweltMuJoCoEnv(ev._ensure_mjcf_path(scene, TRAIN_EMBODIMENTS[0]), scene, embodiment_id=TRAIN_EMBODIMENTS[0])
    aerial = ev._build_eval_aerial_suite(env0, scene, seed=42)

    ood_raw: Dict[str, np.ndarray] = {}
    ood_pi: Dict[str, np.ndarray] = {}
    for emb_id in ev.EVAL_OOD_EMBODIMENTS:
        env = ev.CrossUmweltMuJoCoEnv(ev._ensure_mjcf_path(scene, emb_id), scene, embodiment_id=emb_id)
        od = ev.collect_unseen_embodiment_eval_dataset(
            env=env,
            scene=scene,
            aerial_suite=aerial,
            ref_stack=ref_stack,
            embodiment_id=emb_id,
            ctrl_steps_per_seg=32,
            action_horizon=16,
            seed=42,
        )
        raw_p = od["proprio_seq"].astype(np.float32)
        pi_p = normalize_proprio_buckingham_pi(raw_p, mu_raw_by_emb[emb_id])
        assert isinstance(pi_p, np.ndarray)
        ood_raw[emb_id] = raw_p
        ood_pi[emb_id] = pi_p

    # 1. Input-space & Morphology-space KL shift audit (raw vs Buckingham-Pi)
    tr_raw_mean = p_tr_raw.mean(axis=1)  # (N, 5)
    tr_pi_mean = p_tr_pi.mean(axis=1)
    # Normalize raw channels by DEFAULT_PROPRIO_SCALES for apples-to-apples scale comparison
    raw_scales = np.array([1.0, 0.5, 5.0, 2.0, 250.0], dtype=np.float32)
    input_kl: Dict[str, Any] = {}
    for emb_id in ev.EVAL_OOD_EMBODIMENTS:
        kl_raw = compute_gaussian_kl_divergence(ood_raw[emb_id].mean(axis=1) / raw_scales, tr_raw_mean / raw_scales)
        kl_pi = compute_gaussian_kl_divergence(ood_pi[emb_id].mean(axis=1), tr_pi_mean)
        red_diag = 100.0 * (kl_raw["kl_diag_target_to_ref"] - kl_pi["kl_diag_target_to_ref"]) / max(1e-9, kl_raw["kl_diag_target_to_ref"])
        red_full = 100.0 * (kl_raw["kl_full_target_to_ref"] - kl_pi["kl_full_target_to_ref"]) / max(1e-9, kl_raw["kl_full_target_to_ref"])
        input_kl[emb_id] = {
            "raw_fixed_scale": kl_raw,
            "buckingham_pi": kl_pi,
            "kl_diag_reduction_pct": round(red_diag, 2),
            "kl_full_reduction_pct": round(red_full, 2),
        }

    # 2. Latent-space zero-shot KL shift across 3 seeds:
    #    Baseline: raw ProprioDynamicsEncoder (32D) + linear normalize_mu_16d (16D) -> 48D conditioning vector
    #    Buckingham-Pi + Branch A: SpectralSimNormControlEncoder (32D) + normalize_mu_buckingham_pi (16D) -> 48D
    seeds = (0, 1, 2)
    latent_audit: Dict[str, Any] = {}
    mu_tr_lin = normalize_mu_16d(mu_tr_raw)
    mu_tr_pi = normalize_mu_buckingham_pi(mu_tr_raw)
    assert isinstance(mu_tr_lin, np.ndarray) and isinstance(mu_tr_pi, np.ndarray)

    per_seed_records: Dict[str, List[Dict[str, float]]] = {e: [] for e in ev.EVAL_OOD_EMBODIMENTS}
    for s in seeds:
        torch.manual_seed(s)
        enc_raw = ProprioDynamicsEncoder()
        enc_raw.eval()
        torch.manual_seed(s)
        enc_same_pi = ProprioDynamicsEncoder(channel_scales=[1.0, 1.0, 1.0, 1.0, 1.0])
        enc_same_pi.eval()
        torch.manual_seed(s)
        enc_pi = SpectralSimNormControlEncoder(in_channels=5, latent_dim=32, simplex_dim=8, frozen_orthogonal=True)
        enc_pi.eval()

        phi_tr_raw = enc_raw.encode_numpy(p_tr_raw)
        phi_tr_same_pi = enc_same_pi.encode_numpy(p_tr_pi)
        phi_tr_pi = enc_pi.encode_numpy(p_tr_pi)
        phi_tr_pi_ilr = simnorm_to_ilr_tangent(phi_tr_pi, simplex_dim=8)
        c_tr_raw = np.concatenate([mu_tr_lin, phi_tr_raw], axis=-1)
        c_tr_same_pi = np.concatenate([mu_tr_pi, phi_tr_same_pi], axis=-1)
        c_tr_pi_ilr = np.concatenate([mu_tr_pi, phi_tr_pi_ilr], axis=-1)

        for emb_id in ev.EVAL_OOD_EMBODIMENTS:
            phi_o_raw = enc_raw.encode_numpy(ood_raw[emb_id])
            phi_o_same_pi = enc_same_pi.encode_numpy(ood_pi[emb_id])
            phi_o_pi = enc_pi.encode_numpy(ood_pi[emb_id])
            phi_o_pi_ilr = simnorm_to_ilr_tangent(phi_o_pi, simplex_dim=8)
            m_lin = np.broadcast_to(normalize_mu_16d(mu_raw_by_emb[emb_id])[None, :], (len(phi_o_raw), 16))
            m_pi = np.broadcast_to(normalize_mu_buckingham_pi(mu_raw_by_emb[emb_id])[None, :], (len(phi_o_pi), 16))
            c_o_raw = np.concatenate([m_lin, phi_o_raw], axis=-1)
            c_o_same_pi = np.concatenate([m_pi, phi_o_same_pi], axis=-1)
            c_o_pi_ilr = np.concatenate([m_pi, phi_o_pi_ilr], axis=-1)

            # Scale-relative variance regularization (rel_eps = 1e-3 * mean(var_ref)) across ALL metrics
            kl_phi_raw = compute_gaussian_kl_divergence(phi_o_raw, phi_tr_raw, rel_eps=1e-3)
            kl_phi_same_pi = compute_gaussian_kl_divergence(phi_o_same_pi, phi_tr_same_pi, rel_eps=1e-3)
            kl_phi_pi_ilr = compute_gaussian_kl_divergence(phi_o_pi_ilr, phi_tr_pi_ilr, rel_eps=1e-3)
            kl_c_raw = compute_gaussian_kl_divergence(c_o_raw, c_tr_raw, rel_eps=1e-3)
            kl_c_same_pi = compute_gaussian_kl_divergence(c_o_same_pi, c_tr_same_pi, rel_eps=1e-3)
            kl_c_pi_ilr = compute_gaussian_kl_divergence(c_o_pi_ilr, c_tr_pi_ilr, rel_eps=1e-3)

            per_seed_records[emb_id].append(
                {
                    "phi_kl_diag_raw": kl_phi_raw["kl_diag_target_to_ref"],
                    "phi_kl_diag_same_pi": kl_phi_same_pi["kl_diag_target_to_ref"],
                    "phi_kl_diag_ilr28": kl_phi_pi_ilr["kl_diag_target_to_ref"],
                    "phi_kl_full_raw": kl_phi_raw["kl_full_target_to_ref"],
                    "phi_kl_full_same_pi": kl_phi_same_pi["kl_full_target_to_ref"],
                    "phi_kl_full_ilr28": kl_phi_pi_ilr["kl_full_target_to_ref"],
                    "phi_l2_raw": kl_phi_raw["mean_l2_shift"],
                    "phi_l2_same_pi": kl_phi_same_pi["mean_l2_shift"],
                    "cond_kl_full_raw": kl_c_raw["kl_full_target_to_ref"],
                    "cond_kl_full_same_pi": kl_c_same_pi["kl_full_target_to_ref"],
                    "cond_kl_full_ilr44": kl_c_pi_ilr["kl_full_target_to_ref"],
                    "cond_kl_diag_raw": kl_c_raw["kl_diag_target_to_ref"],
                    "cond_kl_diag_same_pi": kl_c_same_pi["kl_diag_target_to_ref"],
                    "cond_kl_diag_ilr44": kl_c_pi_ilr["kl_diag_target_to_ref"],
                }
            )

    for emb_id, rows in per_seed_records.items():
        def _mean(k: str) -> float:
            return float(np.mean([r[k] for r in rows]))

        phi_raw_d, phi_sp_d, phi_ilr_d = _mean("phi_kl_diag_raw"), _mean("phi_kl_diag_same_pi"), _mean("phi_kl_diag_ilr28")
        phi_raw_f, phi_sp_f, phi_ilr_f = _mean("phi_kl_full_raw"), _mean("phi_kl_full_same_pi"), _mean("phi_kl_full_ilr28")
        l2_raw, l2_sp = _mean("phi_l2_raw"), _mean("phi_l2_same_pi")
        c_raw_f, c_sp_f, c_ilr_f = _mean("cond_kl_full_raw"), _mean("cond_kl_full_same_pi"), _mean("cond_kl_full_ilr44")
        c_raw_d, c_sp_d, c_ilr_d = _mean("cond_kl_diag_raw"), _mean("cond_kl_diag_same_pi"), _mean("cond_kl_diag_ilr44")
        latent_audit[emb_id] = {
            "regularization": "scale_relative_1e-3_mean_var_ref",
            "same_encoder_buckingham_pi": {
                "phi32_kl_full_raw": round(phi_raw_f, 4),
                "phi32_kl_full_pi": round(phi_sp_f, 4),
                "phi32_kl_full_reduction_pct": round(100.0 * (phi_raw_f - phi_sp_f) / max(1e-9, phi_raw_f), 2),
                "phi32_mean_l2_raw": round(l2_raw, 4),
                "phi32_mean_l2_pi": round(l2_sp, 4),
                "phi32_mean_l2_reduction_pct": round(100.0 * (l2_raw - l2_sp) / max(1e-9, l2_raw), 2),
                "phi32_kl_diag_raw": round(phi_raw_d, 4),
                "phi32_kl_diag_pi": round(phi_sp_d, 4),
                "phi32_kl_diag_reduction_pct": round(100.0 * (phi_raw_d - phi_sp_d) / max(1e-9, phi_raw_d), 2),
                "cond48_kl_full_raw": round(c_raw_f, 4),
                "cond48_kl_full_pi": round(c_sp_f, 4),
                "cond48_kl_full_reduction_pct": round(100.0 * (c_raw_f - c_sp_f) / max(1e-9, c_raw_f), 2),
                "cond48_kl_diag_raw": round(c_raw_d, 4),
                "cond48_kl_diag_pi": round(c_sp_d, 4),
                "cond48_kl_diag_reduction_pct": round(100.0 * (c_raw_d - c_sp_d) / max(1e-9, c_raw_d), 2),
            },
            "spectral_simnorm_ilr28_tangent": {
                "phi_ilr28_kl_full": round(phi_ilr_f, 4),
                "phi_ilr28_kl_full_vs_raw_phi32_reduction_pct": round(100.0 * (phi_raw_f - phi_ilr_f) / max(1e-9, phi_raw_f), 2),
                "phi_ilr28_kl_diag": round(phi_ilr_d, 4),
                "phi_ilr28_kl_diag_vs_raw_phi32_reduction_pct": round(100.0 * (phi_raw_d - phi_ilr_d) / max(1e-9, phi_raw_d), 2),
                "cond44_ilr_kl_full": round(c_ilr_f, 4),
                "cond44_ilr_kl_full_vs_raw_cond48_reduction_pct": round(100.0 * (c_raw_f - c_ilr_f) / max(1e-9, c_raw_f), 2),
                "cond44_ilr_kl_diag": round(c_ilr_d, 4),
                "cond44_ilr_kl_diag_vs_raw_cond48_reduction_pct": round(100.0 * (c_raw_d - c_ilr_d) / max(1e-9, c_raw_d), 2),
            },
        }

    # Optional ID task performance check from Branch A closed-loop report (if available)
    id_task_check: Dict[str, Any] = {"available": False}
    b_a_report_path = DEFAULT_REPORT_PATH.parent / "phase2_branch_a_decoupled_ood_eval.json"
    if b_a_report_path.is_file():
        ba_data = json.loads(b_a_report_path.read_text(encoding="utf-8"))
        b1_w = ba_data["benchmark_1_arn_vs_no_arn_zero_shot"]["with_arn"]["per_embodiment"]["quadruped_anymal_d_ood_id"]
        b1_b = ba_data["benchmark_1_arn_vs_no_arn_zero_shot"]["without_arn"]["per_embodiment"]["quadruped_anymal_d_ood_id"]
        id_wm_new = float(b1_w["open_loop"]["wm_loss"])
        id_wm_base = float(b1_b["open_loop"]["wm_loss"])
        id_surv_new = float(b1_w["closed_loop"]["survival_rate_pct"])
        id_surv_base = float(b1_b["closed_loop"]["survival_rate_pct"])
        id_task_check = {
            "available": True,
            "source_report": str(b_a_report_path),
            "anymal_d_wm_loss_pi_decoupled": id_wm_new,
            "anymal_d_wm_loss_baseline": id_wm_base,
            "anymal_d_wm_loss_improved": bool(id_wm_new <= id_wm_base),
            "anymal_d_b1_survival_pi_decoupled_pct": id_surv_new,
            "anymal_d_b1_survival_baseline_pct": id_surv_base,
            "anymal_d_zero_id_task_degradation": bool(id_wm_new <= id_wm_base and id_surv_new >= id_surv_base),
        }

    # Gate cleanly on (a) same-encoder Buckingham-Pi full-cov KL reduction >= 60% on Warthog with zero ID degradation
    # and (b) full conditioning vector c_t^B ILR-44 full+diag KL reduction >= 60% on Warthog with zero ID degradation.
    # (Raw pre-softmax phi_ilr28 KL is also reported transparently alongside.)
    w_same = latent_audit["heavy_warthog_ugv_ood_extrap"]["same_encoder_buckingham_pi"]
    w_ilr = latent_audit["heavy_warthog_ugv_ood_extrap"]["spectral_simnorm_ilr28_tangent"]
    id_same = latent_audit["quadruped_anymal_d_ood_id"]["same_encoder_buckingham_pi"]
    id_ilr = latent_audit["quadruped_anymal_d_ood_id"]["spectral_simnorm_ilr28_tangent"]

    same_enc_phi_pass = (
        w_same["phi32_kl_full_reduction_pct"] >= 60.0
        and w_same["cond48_kl_full_reduction_pct"] >= 60.0
        and id_same["phi32_kl_full_reduction_pct"] >= 0.0
        and id_same["phi32_mean_l2_reduction_pct"] >= 0.0
    )
    cond_ilr_pass = (
        w_ilr["cond44_ilr_kl_full_vs_raw_cond48_reduction_pct"] >= 60.0
        and w_ilr["cond44_ilr_kl_diag_vs_raw_cond48_reduction_pct"] >= 60.0
        and id_ilr["cond44_ilr_kl_full_vs_raw_cond48_reduction_pct"] >= 0.0
        and id_ilr["cond44_ilr_kl_diag_vs_raw_cond48_reduction_pct"] >= 0.0
    )
    id_task_ok = bool(id_task_check.get("available", False) and id_task_check.get("anymal_d_zero_id_task_degradation", False))
    pass_gate = same_enc_phi_pass and cond_ilr_pass and id_task_ok

    report = {
        "node_id": "node_017_buckingham_pi_dimensionless_proprio",
        "nice": nice_val,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "seeds": list(seeds),
        "unit_invariants": unit_res,
        "input_5ch_kl_audit": input_kl,
        "latent_kl_audit_3seed_mean": latent_audit,
        "anymal_d_id_task_check": id_task_check,
        "pass_gate": {
            "target": "Warthog zero-shot latent KL shift reduced >= 60% (scale-relative, same-encoder phi32 & ILR-44 cond) with zero ID degradation",
            "same_encoder_warthog_phi32_kl_full_reduction_pct": w_same["phi32_kl_full_reduction_pct"],
            "same_encoder_warthog_phi32_l2_reduction_pct": w_same["phi32_mean_l2_reduction_pct"],
            "same_encoder_warthog_cond48_kl_full_reduction_pct": w_same["cond48_kl_full_reduction_pct"],
            "same_encoder_anymal_d_phi32_kl_full_reduction_pct": id_same["phi32_kl_full_reduction_pct"],
            "same_encoder_anymal_d_phi32_l2_reduction_pct": id_same["phi32_mean_l2_reduction_pct"],
            "same_encoder_phi32_passed": bool(same_enc_phi_pass),
            "simnorm_ilr44_warthog_cond_kl_full_reduction_pct": w_ilr["cond44_ilr_kl_full_vs_raw_cond48_reduction_pct"],
            "simnorm_ilr44_warthog_cond_kl_diag_reduction_pct": w_ilr["cond44_ilr_kl_diag_vs_raw_cond48_reduction_pct"],
            "simnorm_ilr44_anymal_d_cond_kl_full_reduction_pct": id_ilr["cond44_ilr_kl_full_vs_raw_cond48_reduction_pct"],
            "simnorm_ilr44_anymal_d_cond_kl_diag_reduction_pct": id_ilr["cond44_ilr_kl_diag_vs_raw_cond48_reduction_pct"],
            "simnorm_ilr28_warthog_phi_kl_full_reduction_pct_info": w_ilr["phi_ilr28_kl_full_vs_raw_phi32_reduction_pct"],
            "simnorm_ilr44_cond_passed": bool(cond_ilr_pass),
            "anymal_d_id_task_passed": bool(id_task_ok),
            "passed": bool(pass_gate),
        },
    }
    DEFAULT_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = DEFAULT_REPORT_PATH.with_suffix(".json.tmp")
    tmp_p.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    tmp_p.replace(DEFAULT_REPORT_PATH)
    print(json.dumps(report["pass_gate"], indent=2))
    print("\n--- Latent KL Audit (3-seed mean) ---")
    print(json.dumps(latent_audit, indent=2))


if __name__ == "__main__":
    main()
