#!/usr/bin/env python3
"""Priority-1 2x2x2 Factorial Causal & Policy-Reuse Ablation Runner (`run_factorial_8cell_ablation.py`).

Directly isolates WHERE closed-loop traversability improvements come from under strictly matched
sensing, training data budget, actuator driver, action space, and 200 Hz MuJoCo + Chrono SCM timing:

  Primary 2 x 2 x 2 Factorial Grid (8 Cells):
    1. Communication Representation (`comm_mode`):
         - `pq8_latent` (`20 B/region` bit-packed PQ-8 physical latent)
         - `webp_1500b` (`<= 1,500 B/frame` 1-MTU WebP image decoded on UGV -> frozen CLIP-ViT-B/32 -> same adapter)
    2. Experience Condition (`memory_mode`):
         - `no_retrieval_parametric` (NO explicit memory lookup; parametric MLP risk head trained on the exact same
           offline experience records `(z_phys, mu, phi_hat, a) -> y_phys`)
         - `cross_embodiment_only` (Explicit `CrossEmbodimentExperienceStore` retrieval strictly excluding target
           embodiment's own records)
    3. Controller (`controller_mode`):
         - `risk_mpc` (`MatchedInputRiskMPCPlanner`: receding-horizon unicycle planner consuming IDENTICAL lane risks)
         - `cfm_ucwm` (`ConfidenceGatedFlowGuidance`: DiT-CFM + frozen UC-WM guided ODE sampling)

  Diagnostic Companion Controls (`--include-companion-controls`):
    - `scalar_risk_wire`: Transmit 3 FP16 numbers per region (`[pred_fail, wm_fail, sigma_unc]`, `16 B/region` incl. 10 B anchor)
      (target-embodiment-aware sender upper bound) to test whether rich `96-D` physical latents add value beyond scalar hazard scores.
    - `permuted_outcomes`: Permute `(z, mu, a) <-> y_phys` in experience store to verify genuine experience grounding.
    - `permuted_morphology`: Permute `mu` across records to verify embodiment-conditioned transfer vs generic surface prior.
    - `handcoded_threshold`: Hand-coded goal-lane risk threshold controller using the parametric head.

  Cross-Embodiment Sample-Efficiency Curve (`--run-sample-efficiency`):
    - Evaluates unseen target embodiment (`heavy_warthog_ugv_ood_extrap`, `quadruped_anymal_d_ood_id`) across
      self-interaction trial budgets `N_self in {0, 1, 2, 4, 8, 16}` WITH vs WITHOUT cross-embodiment prior memory,
      reporting exact trials required to reach target arrival & zero-violation thresholds.

  Dry-Run Synthetic Validation (`--dry-run-synthetic`):
    - Runs pure-NumPy/SciPy unit & statistical pipeline verification on Environments without MuJoCo/GPU.
"""

from __future__ import annotations

import os

_NAS_ROOT = "/mnt/nas/zhiweiw"
_SCRATCH_ROOT = f"{_NAS_ROOT}/scratch"
if os.path.isdir(_SCRATCH_ROOT):
    for _k, _sub in (
        ("TMPDIR", "tmp"),
        ("TEMP", "tmp"),
        ("TMP", "tmp"),
        ("HF_HOME", "hf_cache"),
        ("TORCH_HOME", "torch_cache"),
        ("MPLCONFIGDIR", "mpl_cache"),
    ):
        _d = f"{_SCRATCH_ROOT}/{_sub}"
        os.makedirs(_d, exist_ok=True)
        os.environ.setdefault(_k, _d)
os.environ.setdefault("MUJOCO_GL", "osmesa")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import argparse
import io
import json
import math
import statistics
import struct
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
from scipy.stats import beta as scipy_beta

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

COMM_MODES: Tuple[str, ...] = ("pq8_latent", "webp_1500b")
MEMORY_MODES: Tuple[str, ...] = ("no_retrieval_parametric", "cross_embodiment_only")
CONTROLLER_MODES: Tuple[str, ...] = ("risk_mpc", "cfm_ucwm")

COMPANION_CELLS: Tuple[Tuple[str, str, str, str], ...] = (
    ("companion_scalar_wire_mpc", "scalar_risk_wire", "cross_embodiment_only", "risk_mpc"),
    ("companion_scalar_wire_cfm", "scalar_risk_wire", "cross_embodiment_only", "cfm_ucwm"),
    ("companion_permuted_outcomes", "pq8_latent", "permuted_outcomes", "cfm_ucwm"),
    ("companion_permuted_morphology", "pq8_latent", "permuted_morphology", "cfm_ucwm"),
    ("companion_handcoded_threshold_no_mem", "pq8_latent", "no_retrieval_parametric", "handcoded_threshold"),
)

SAMPLE_EFFICIENCY_TRIAL_BUDGETS: Tuple[int, ...] = (0, 1, 2, 4, 8, 16)


@dataclass
class FactorialCellSpec:
    cell_id: str
    comm_mode: str
    memory_mode: str
    controller_mode: str
    is_primary_8cell: bool = True


@dataclass(frozen=True)
class _AerialPacket:
    payload: Tuple[Any, ...]
    wire_bytes: int
    sent_timestamp_s: float


def build_8cell_factorial_grid(include_companions: bool = True) -> List[FactorialCellSpec]:
    cells: List[FactorialCellSpec] = []
    idx = 1
    for comm in COMM_MODES:
        for mem in MEMORY_MODES:
            for ctrl in CONTROLLER_MODES:
                cid = f"cell_{idx:02d}_{comm}__{mem}__{ctrl}"
                cells.append(
                    FactorialCellSpec(
                        cell_id=cid,
                        comm_mode=comm,
                        memory_mode=mem,
                        controller_mode=ctrl,
                        is_primary_8cell=True,
                    )
                )
                idx += 1
    if include_companions:
        for cid, comm, mem, ctrl in COMPANION_CELLS:
            cells.append(
                FactorialCellSpec(
                    cell_id=cid,
                    comm_mode=comm,
                    memory_mode=mem,
                    controller_mode=ctrl,
                    is_primary_8cell=False,
                )
            )
    return cells


def wilson_ci95_pct(k: int, n: int, z: float = 1.959963984540054) -> Dict[str, float]:
    if n <= 0:
        return {"k": 0, "n": 0, "rate_pct": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0, "ci95_width": 0.0}
    kk = max(0, min(int(k), int(n)))
    nn = float(n)
    p = kk / nn
    z2 = z * z
    denom = 1.0 + z2 / nn
    center = (p + z2 / (2.0 * nn)) / denom
    half = (z / denom) * math.sqrt(max(0.0, p * (1.0 - p) / nn + z2 / (4.0 * nn * nn)))
    lo = max(0.0, 100.0 * (center - half))
    hi = min(100.0, 100.0 * (center + half))
    return {
        "k": kk,
        "n": int(n),
        "rate_pct": round(100.0 * p, 2),
        "ci95_lo": round(lo, 2),
        "ci95_hi": round(hi, 2),
        "ci95_width": round(hi - lo, 2),
    }


def clopper_pearson_ci95_pct(k: int, n: int, alpha: float = 0.05) -> Dict[str, float]:
    if n <= 0:
        return {"k": 0, "n": 0, "rate_pct": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0, "ci95_width": 0.0}
    kk = max(0, min(int(k), int(n)))
    lo = 0.0 if kk == 0 else 100.0 * float(scipy_beta.ppf(alpha / 2.0, kk, n - kk + 1))
    hi = 100.0 if kk == n else 100.0 * float(scipy_beta.ppf(1.0 - alpha / 2.0, kk + 1, n - kk))
    return {
        "k": kk,
        "n": int(n),
        "rate_pct": round(100.0 * kk / float(n), 2),
        "ci95_lo": round(lo, 2),
        "ci95_hi": round(hi, 2),
        "ci95_width": round(hi - lo, 2),
    }


def pack_scalar_risk_wire(
    pred_fails: Sequence[float], wm_fails: Sequence[float], sigmas: Sequence[float], anchors_xyz: np.ndarray
) -> bytes:
    """Pack two risks and base uncertainty as FP16 plus a 10 B anchor per region."""
    anc = np.asarray(anchors_xyz, dtype=np.float32).reshape(-1, 3)
    n = anc.shape[0]
    buf = bytearray()
    for i in range(n):
        pf16 = np.float16(np.clip(pred_fails[i], 0.0, 1.0)).tobytes()
        wm16 = np.float16(np.clip(wm_fails[i], 0.0, 1.0)).tobytes()
        ax16 = np.float16(anc[i, 0]).tobytes()
        ay16 = np.float16(anc[i, 1]).tobytes()
        az16 = np.float16(anc[i, 2]).tobytes()
        buf.extend(pf16 + wm16 + ax16 + ay16 + az16 + struct.pack("<HH", 100, 0) + np.float16(sigmas[i]).tobytes())
    return bytes(buf)


def unpack_scalar_risk_wire(payload: bytes) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    stride = 16
    if len(payload) == 0 or len(payload) % stride != 0:
        raise ValueError(f"Invalid scalar wire payload length {len(payload)} (expected multiple of {stride})")
    n = len(payload) // stride
    pfs = np.zeros(n, dtype=np.float32)
    wms = np.zeros(n, dtype=np.float32)
    sigmas = np.zeros(n, dtype=np.float32)
    xyz = np.zeros((n, 3), dtype=np.float32)
    mv = memoryview(payload)
    for i in range(n):
        sl = mv[i * stride : (i + 1) * stride]
        vals = np.frombuffer(sl[:10], dtype=np.float16).astype(np.float32)
        pfs[i], wms[i], xyz[i, 0], xyz[i, 1], xyz[i, 2] = vals[0], vals[1], vals[2], vals[3], vals[4]
        sigmas[i] = np.frombuffer(sl[14:16], dtype=np.float16)[0]
    return pfs, wms, sigmas, xyz


def encode_2lane_webp_under_budget(patches_u8: np.ndarray, max_bytes: int = 1480) -> Tuple[bytes, int]:
    """Encode 2x (H, W, 3) patches side-by-side into a single <=1500 B WebP 1-MTU payload (+20 B anchors)."""
    p0, p1 = patches_u8[0], patches_u8[1]
    mosaic = np.concatenate([p0, p1], axis=1)
    for scale in (1.0, 0.75, 0.5):
        if scale < 1.0:
            nh = max(16, int(round(mosaic.shape[0] * scale)))
            nw = max(32, int(round(mosaic.shape[1] * scale)))
            im = Image.fromarray(mosaic).resize((nw, nh), Image.Resampling.BILINEAR)
        else:
            im = Image.fromarray(mosaic)
        lo_q, hi_q = 5, 92
        best_b: Optional[bytes] = None
        best_q = lo_q
        while lo_q <= hi_q:
            mid_q = (lo_q + hi_q) // 2
            bio = io.BytesIO()
            im.save(bio, format="WEBP", quality=mid_q, method=4)
            b = bio.getvalue()
            if len(b) <= max_bytes:
                best_b = b
                best_q = mid_q
                lo_q = mid_q + 1
            else:
                hi_q = mid_q - 1
        if best_b is not None:
            return best_b, best_q
    bio = io.BytesIO()
    Image.fromarray(mosaic).resize((32, 16), Image.Resampling.BILINEAR).save(bio, format="WEBP", quality=1)
    return bio.getvalue(), 1


def decode_2lane_webp_patches(webp_bytes: bytes, patch_size: int = 96) -> np.ndarray:
    with Image.open(io.BytesIO(webp_bytes)) as im:
        rgb = im.convert("RGB")
        if rgb.size != (2 * patch_size, patch_size):
            rgb = rgb.resize((2 * patch_size, patch_size), Image.Resampling.BILINEAR)
        arr = np.asarray(rgb, dtype=np.uint8)
    return np.stack([arr[:, :patch_size, :], arr[:, patch_size:, :]], axis=0)


def compute_main_effects_and_interactions(cell_summaries: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Compute exact 2x2x2 main effects (Comm, Memory, Controller) & 2-way/3-way interactions on SR and Return."""
    grid: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    for cs in cell_summaries.values():
        if cs.get("is_primary_8cell", False):
            key = (cs["comm_mode"], cs["memory_mode"], cs["controller_mode"])
            grid[key] = cs
    if len(grid) != 8:
        return {"complete_8cell": False, "num_primary_cells_present": len(grid)}

    def _val(c: int, m: int, k: int, metric: str) -> float:
        ck = COMM_MODES[c]
        mk = MEMORY_MODES[m]
        kk = CONTROLLER_MODES[k]
        return float(grid[(ck, mk, kk)][metric])

    out: Dict[str, Any] = {"complete_8cell": True}
    for metric in ("sr_pct", "return_iqm", "arrival_distance_m_mean", "safety_constraint_violation_pct"):
        # Contrast coding: -1 for baseline level (index 0 for mem/ctrl; for comm: +1 = pq8_latent, -1 = webp_1500b)
        vals = np.zeros((2, 2, 2), dtype=np.float64)
        for c in (0, 1):
            for m in (0, 1):
                for k in (0, 1):
                    vals[c, m, k] = _val(c, m, k, metric)
        # Main effects:
        # Comm: pq8_latent (0) - webp_1500b (1)
        me_comm = float(np.mean(vals[0, :, :] - vals[1, :, :]))
        # Memory: cross_embodiment_only (1) - no_retrieval_parametric (0)
        me_mem = float(np.mean(vals[:, 1, :] - vals[:, 0, :]))
        # Controller: cfm_ucwm (1) - risk_mpc (0)
        me_ctrl = float(np.mean(vals[:, :, 1] - vals[:, :, 0]))
        # 2-way interactions
        int_mem_ctrl = 0.5 * float(
            np.mean((vals[:, 1, 1] - vals[:, 1, 0]) - (vals[:, 0, 1] - vals[:, 0, 0]))
        )
        int_comm_mem = 0.5 * float(
            np.mean((vals[0, 1, :] - vals[0, 0, :]) - (vals[1, 1, :] - vals[1, 0, :]))
        )
        int_comm_ctrl = 0.5 * float(
            np.mean((vals[0, :, 1] - vals[0, :, 0]) - (vals[1, :, 1] - vals[1, :, 0]))
        )
        # 3-way interaction
        int_3way = 0.25 * float(
            ((vals[0, 1, 1] - vals[0, 1, 0]) - (vals[0, 0, 1] - vals[0, 0, 0]))
            - ((vals[1, 1, 1] - vals[1, 1, 0]) - (vals[1, 0, 1] - vals[1, 0, 0]))
        )
        out[metric] = {
            "main_effect_pq8_minus_webp1500b": round(me_comm, 3),
            "main_effect_cross_emb_memory_minus_no_retrieval": round(me_mem, 3),
            "main_effect_cfm_ucwm_minus_risk_mpc": round(me_ctrl, 3),
            "interaction_memory_x_controller": round(int_mem_ctrl, 3),
            "interaction_comm_x_memory": round(int_comm_mem, 3),
            "interaction_comm_x_controller": round(int_comm_ctrl, 3),
            "interaction_3way": round(int_3way, 3),
        }
    return out


def _fit_parametric_no_retrieval_head(store: Any, seed: int = 0) -> Any:
    """Train a direct parametric MLP `(z_phys, mu_norm, phi_hat, action_summary) -> y_phys` on the exact same store data."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from u_physreuse.memory.proprio_dynamics import normalize_mu_16d

    torch.manual_seed(int(seed) + 404)
    n_lt = store.active_long_term_count
    recs = store.memory.long_term[:n_lt]
    z = recs["z_phys"].astype(np.float32)
    mu_n = normalize_mu_16d(recs["mu"].astype(np.float32))
    has_action_summary = "action_summary" in (recs.dtype.names or ())
    phi = recs["phi_hat"].astype(np.float32)
    # Legacy outcome-only records do not establish that phi_hat is pre-action.
    if recs.dtype.itemsize == 296 and not has_action_summary:
        phi.fill(0.0)
    act = (
        recs["action_summary"].astype(np.float32)
        if has_action_summary
        else np.zeros((n_lt, 4), dtype=np.float32)
    )
    y = recs["y_phys"].astype(np.float32)
    x_in = np.concatenate([z, mu_n, phi, act], axis=-1)

    in_dim = x_in.shape[1]
    net = nn.Sequential(
        nn.Linear(in_dim, 96),
        nn.LayerNorm(96),
        nn.GELU(),
        nn.Linear(96, 64),
        nn.GELU(),
        nn.Linear(64, 5),  # 4 y_phys + 1 log_unc
    )
    if n_lt > 0:
        xt = torch.from_numpy(x_in)
        yt = torch.from_numpy(y)
        opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-3)
        for _ in range(160):
            opt.zero_grad(set_to_none=True)
            out = net(xt)
            pred_y = torch.stack(
                [
                    torch.sigmoid(out[:, 0]),
                    F.softplus(out[:, 1]),
                    F.softplus(out[:, 2]),
                    torch.sigmoid(out[:, 3]),
                ],
                dim=-1,
            )
            sq_err = 0.5 * ((pred_y[:, 0] - yt[:, 0]) ** 2 + (pred_y[:, 3] - yt[:, 3]) ** 2)
            sigma_pred = F.softplus(out[:, 4]).clamp(min=0.05, max=1.50)
            nll_unc = 0.5 * (sq_err.detach() / (sigma_pred ** 2)) + torch.log(sigma_pred)
            loss = F.mse_loss(pred_y[:, [0, 3]], yt[:, [0, 3]]) + 0.05 * F.smooth_l1_loss(pred_y[:, [1, 2]], yt[:, [1, 2]]) + 0.10 * nll_unc.mean()
            loss.backward()
            opt.step()
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net




def compute_sample_efficiency_curve(
    trials_records: Sequence[Dict[str, Any]],
    target_sr_pct: float = 85.0,
    max_safety_violation_pct: float = 10.0,
) -> Dict[str, Any]:
    """Summarize unseen-robot arrival rate & safety violation vs self-interaction budget `N_self`."""
    budgets = sorted({int(r["n_self_interactions"]) for r in trials_records})
    by_prior: Dict[str, Any] = {}
    for cond_name, has_prior in (("with_cross_embodiment_prior", True), ("without_prior_scratch", False)):
        sub = [r for r in trials_records if bool(r["has_cross_embodiment_prior"]) is has_prior]
        curve: Dict[str, Any] = {}
        min_budget_reaching_target: Optional[int] = None
        for b in budgets:
            b_eps = [r for r in sub if int(r["n_self_interactions"]) == b]
            if not b_eps:
                continue
            k_s = sum(1 for r in b_eps if r["success"])
            n_s = len(b_eps)
            sr = 100.0 * k_s / n_s
            viol = 100.0 * sum(1 for r in b_eps if r.get("safety_constraint_violation", False)) / n_s
            curve[f"N_self={b}"] = {
                "n_episodes": n_s,
                "sr_pct": round(sr, 2),
                "sr_wilson_ci95": wilson_ci95_pct(k_s, n_s),
                "safety_constraint_violation_pct": round(viol, 2),
                "meets_target": bool(sr >= target_sr_pct and viol <= max_safety_violation_pct),
            }
            if min_budget_reaching_target is None and sr >= target_sr_pct and viol <= max_safety_violation_pct:
                min_budget_reaching_target = b
        by_prior[cond_name] = {
            "min_self_interactions_to_target": min_budget_reaching_target,
            "by_budget": curve,
        }
    b_with = by_prior["with_cross_embodiment_prior"]["min_self_interactions_to_target"]
    b_without = by_prior["without_prior_scratch"]["min_self_interactions_to_target"]
    saved = (b_without - b_with) if (b_with is not None and b_without is not None) else None
    return {
        "target_sr_pct": target_sr_pct,
        "max_safety_violation_pct": max_safety_violation_pct,
        "self_interactions_saved": saved,
        **by_prior,
    }


def run_dry_synthetic_verification() -> Dict[str, Any]:
    """Pure-NumPy/SciPy verification of factorial design, ANOVA contrasts, WebP/scalar codecs, and CIs."""
    cells = build_8cell_factorial_grid(include_companions=True)
    assert sum(1 for c in cells if c.is_primary_8cell) == 8
    assert len(cells) == 13

    # Verify scalar wire round-trip (16 B/region = 32 B for 2 lanes)
    anc = np.array([[22.5, -3.5, 0.0], [22.5, 3.5, 0.0]], dtype=np.float32)
    b_sc = pack_scalar_risk_wire([0.12, 0.84], [0.05, 0.96], [0.18, 0.75], anc)
    assert len(b_sc) == 32
    pfs, wms, sigmas, xyz = unpack_scalar_risk_wire(b_sc)
    assert np.allclose(sigmas, [0.18, 0.75], atol=2e-3)
    assert np.allclose(pfs, [0.12, 0.84], atol=2e-3) and np.allclose(wms, [0.05, 0.96], atol=2e-3)
    assert np.allclose(xyz[:, :2], anc[:, :2], atol=2e-2)

    # Verify 1-MTU WebP round-trip strictly <= 1480 B
    rng = np.random.default_rng(123)
    dummy_patches = rng.integers(30, 220, size=(2, 96, 96, 3), dtype=np.uint8)
    wb, q_used = encode_2lane_webp_under_budget(dummy_patches, max_bytes=1480)
    assert len(wb) <= 1480
    dec_p = decode_2lane_webp_patches(wb, patch_size=96)
    assert dec_p.shape == (2, 96, 96, 3)

    # Verify Wilson & Clopper-Pearson intervals match exact analytical numbers for 30/30
    w30 = wilson_ci95_pct(30, 30)
    cp30 = clopper_pearson_ci95_pct(30, 30)
    assert abs(w30["ci95_lo"] - 88.65) <= 0.05, f"Unexpected Wilson lo: {w30}"
    assert abs(cp30["ci95_lo"] - 88.43) <= 0.05, f"Unexpected Clopper-Pearson lo: {cp30}"

    # Verify factorial main-effects & interaction decomposition on synthetic 8-cell response
    synth_summaries: Dict[str, Dict[str, Any]] = {}
    for c in cells:
        if not c.is_primary_8cell:
            continue
        contrast_sign = (
            (1 if c.comm_mode == "pq8_latent" else -1)
            * (1 if c.memory_mode == "cross_embodiment_only" else -1)
            * (1 if c.controller_mode == "cfm_ucwm" else -1)
        )
        sr = 55.0 + 3.0 * contrast_sign
        if c.comm_mode == "pq8_latent":
            sr += 4.0
        if c.memory_mode == "cross_embodiment_only":
            sr += 22.0
        if c.controller_mode == "cfm_ucwm":
            sr += 6.0
        if c.memory_mode == "cross_embodiment_only" and c.controller_mode == "cfm_ucwm":
            sr += 8.0
        synth_summaries[c.cell_id] = {
            **asdict(c),
            "sr_pct": sr,
            "return_iqm": -45.0 + 0.4 * sr,
            "arrival_distance_m_mean": 40.0 + 0.45 * sr,
            "safety_constraint_violation_pct": max(0.0, 80.0 - 0.8 * sr),
        }
    fx = compute_main_effects_and_interactions(synth_summaries)
    assert fx["complete_8cell"] is True
    assert abs(fx["sr_pct"]["main_effect_pq8_minus_webp1500b"] - 4.0) < 1e-6
    assert abs(fx["sr_pct"]["main_effect_cross_emb_memory_minus_no_retrieval"] - 26.0) < 1e-6
    assert abs(fx["sr_pct"]["main_effect_cfm_ucwm_minus_risk_mpc"] - 10.0) < 1e-6
    assert abs(fx["sr_pct"]["interaction_memory_x_controller"] - 4.0) < 1e-6
    assert abs(fx["sr_pct"]["interaction_3way"] - 6.0) < 1e-6

    synth_se = []
    for b in SAMPLE_EFFICIENCY_TRIAL_BUDGETS:
        for i in range(10):
            synth_se.append({
                "n_self_interactions": b,
                "has_cross_embodiment_prior": True,
                "success": (b >= 1) or (i < 7),
                "safety_constraint_violation": (b == 0 and i >= 8),
            })
            synth_se.append({
                "n_self_interactions": b,
                "has_cross_embodiment_prior": False,
                "success": (b >= 8) or (i < min(9, b + 1)),
                "safety_constraint_violation": (b < 8 and i >= b + 2),
            })
    se_summary = compute_sample_efficiency_curve(synth_se, target_sr_pct=85.0, max_safety_violation_pct=10.0)
    assert se_summary["self_interactions_saved"] == 7

    return {
        "status": "dry_run_synthetic_ok",
        "sample_efficiency_self_interactions_saved_check": se_summary["self_interactions_saved"],
        "num_total_cells": len(cells),
        "scalar_wire_2lane_bytes": len(b_sc),
        "webp_2lane_bytes": len(wb),
        "webp_quality_used": q_used,
        "wilson_30_of_30": w30,
        "clopper_pearson_30_of_30": cp30,
        "factorial_effects_check": fx["sr_pct"],
    }


def run_live_mujoco_8cell_ablation(args: argparse.Namespace) -> Dict[str, Any]:
    """Execute the full 200 Hz MuJoCo + Chrono SCM 8-cell factorial ablation + optional companions & sample-efficiency."""
    import mujoco  # type: ignore
    import torch
    from scripts.u_physreuse import run_branch_b_e2e_and_burst_eval as e2e_mod
    from scripts.u_physreuse import run_closed_loop_benchmark as base_bench
    from scripts.u_physreuse.train_phase2_ucwm_cfm import load_phase2_stack_from_checkpoint
    from u_physreuse.alignment.ffm_pq8_aligner import pack_anchor_metadata, unpack_anchor_metadata
    from u_physreuse.eval.baselines import MatchedInputRiskMPCPlanner
    from u_physreuse.eval.gilbert_elliott_channel import (
        GilbertElliottChannelBuffer,
        GilbertElliottConfig,
        compute_aoi_effective_sigma,
        compute_aoi_velocity_scale,
    )
    from u_physreuse.eval.live_vision_pq_bridge import AerialNadirImageObserver, LiveVisionPQBridge
    from u_physreuse.memory.experience_retriever import CrossEmbodimentExperienceRetriever
    from u_physreuse.memory.proprio_dynamics import (
        DualScaleEmbodimentConditioner,
        OnlineDriftDetector,
        ProprioHistoryBuffer,
        load_embodiment_mu_16d,
        normalize_mu_16d,
    )
    from u_physreuse.sim.mujoco_traps_builder import CrossUmweltMuJoCoEnv
    from u_physreuse.sim.universal_scene import UniversalSceneSpec

    e2e_mod._enforce_cpu_niceness(10)
    torch.set_num_threads(max(1, int(os.environ.get("NODE023_TORCH_THREADS", "1"))))

    train_seed = int(args.train_seed)
    eval_seeds = [int(s) for s in args.seeds]
    embodiments = list(args.embodiments)
    burst_lengths = [int(lb) for lb in args.burst_lengths]

    stack = load_phase2_stack_from_checkpoint(e2e_mod.DEFAULT_PROD_CKPT)
    pq8_ckpt = (
        e2e_mod.DEFAULT_ADAPTER_PQ8_CKPT
        if train_seed == 0
        else e2e_mod.DEFAULT_ADAPTER_PQ8_CKPT.with_name(f"clip_vit_b32_pq8_trainseed{train_seed}.pt")
    )
    pq16_ckpt = (
        e2e_mod.DEFAULT_ADAPTER_PQ16_CKPT
        if train_seed == 0
        else e2e_mod.DEFAULT_ADAPTER_PQ16_CKPT.with_name(f"clip_vit_b32_pq16_trainseed{train_seed}.pt")
    )
    pol_ckpt = (
        e2e_mod.DEFAULT_POLICY_FINETUNED_CKPT
        if train_seed == 0
        else e2e_mod.DEFAULT_POLICY_FINETUNED_CKPT.with_name(f"dit_cfm_corridor_warmstart_trainseed{train_seed}.pt")
    )
    e2e_mod.fit_and_save_disjoint_vision_adapters(
        stack=stack,
        pq8_ckpt_path=pq8_ckpt,
        pq16_ckpt_path=pq16_ckpt,
        seed=train_seed,
        force_refit=bool(args.force_refit),
    )
    guider, _ = e2e_mod.load_or_finetune_prod_policy(
        stack=stack,
        prod_ckpt_path=e2e_mod.DEFAULT_PROD_CKPT,
        policy_ckpt_path=pol_ckpt,
        seed=train_seed,
        force_refit=bool(args.force_refit),
    )

    obs_eval = AerialNadirImageObserver(split="eval", site_id=e2e_mod.EVAL_ISAAC_SITE)
    bridge_pq8 = LiveVisionPQBridge(
        backbone_name="clip_vit_b32",
        codec_mode="pq8",
        observer=obs_eval,
        modality="lwir",
        device="cpu",
        adapter_checkpoint=pq8_ckpt,
        seed=train_seed,
    )
    filtered_stores: Dict[str, Any] = {}
    param_risk_heads: Dict[str, Any] = {}

    scene = UniversalSceneSpec.load_json(e2e_mod.DEFAULT_SCENE_JSON)
    envs: Dict[str, CrossUmweltMuJoCoEnv] = {}
    for emb_id in embodiments:
        xml_path = base_bench._ensure_mjcf_path(scene, emb_id)
        envs[emb_id] = CrossUmweltMuJoCoEnv(xml_path, scene, embodiment_id=emb_id)

    cells = []
    if not args.skip_factorial:
        cells = build_8cell_factorial_grid(include_companions=bool(args.include_companion_controls))
    if args.only_cells:
        keep = set(args.only_cells)
        cells = [c for c in cells if c.cell_id in keep]

    cell_summaries: Dict[str, Dict[str, Any]] = {}
    all_episodes: List[Dict[str, Any]] = []

    vision_dt = 1.0 / args.vision_hz
    for cell in cells:
        cell_start = time.monotonic()
        cell_eps: List[Dict[str, Any]] = []
        for s in eval_seeds:
            for lb in burst_lengths:
                for emb_id in embodiments:
                    env = envs[emb_id]
                    mu_raw = load_embodiment_mu_16d(emb_id, cohort_yaml=e2e_mod.DEFAULT_COHORT_YAML)
                    mu_norm = normalize_mu_16d(mu_raw)
                    base_mass_kg = float(mu_raw[0])
                    is_quad = float(mu_raw[12]) > 0.5
                    nominal_vmax = min(2.2, max(1.3, float(mu_raw[7]) * 0.65))
                    goal_x = base_bench._compute_corridor_goal_x(scene)

                    # Configure strictly isolated memory store for this cell
                    if cell.memory_mode == "permuted_outcomes":
                        ep_store = stack.experience_store.clone_filtered_or_permuted(
                            exclude_mu=mu_raw, permute_outcomes_seed=1000 + s
                        )
                    elif cell.memory_mode == "permuted_morphology":
                        ep_store = stack.experience_store.clone_filtered_or_permuted(
                            exclude_mu=mu_raw, permute_morphology_seed=2000 + s
                        )
                    else:
                        if emb_id not in filtered_stores:
                            filtered_stores[emb_id] = stack.experience_store.clone_filtered_or_permuted(exclude_mu=mu_raw)
                        ep_store = filtered_stores[emb_id]
                    if cell.memory_mode == "no_retrieval_parametric" and emb_id not in param_risk_heads:
                        param_risk_heads[emb_id] = _fit_parametric_no_retrieval_head(ep_store, seed=train_seed)
                    retriever = CrossEmbodimentExperienceRetriever(store=ep_store, k_long_term=16, k_episodic=0)

                    cfm_ctrl = e2e_mod._E2EArmBlindController(
                        mu_raw=mu_raw,
                        retriever=retriever,
                        guider=guider,
                        goal_x=goal_x,
                        goal_y=3.5,
                        nominal_vmax=nominal_vmax,
                        control_dt=0.05,
                    )
                    mpc_ctrl = MatchedInputRiskMPCPlanner(
                        mu_raw=mu_raw,
                        goal_x=goal_x,
                        goal_y=3.5,
                        nominal_vmax=nominal_vmax,
                        control_dt=0.05,
                    )

                    ch_seed = e2e_mod._stable_seed(s, emb_id, f"L{lb}", "factorial_ch")
                    obs_seed = e2e_mod._stable_seed(s, emb_id, f"L{lb}", "factorial_obs")
                    rng_obs = np.random.default_rng(obs_seed)
                    channel = GilbertElliottChannelBuffer(
                        GilbertElliottConfig(
                            l_burst=lb,
                            target_loss_rate=float(args.loss_rate),
                            comm_latency_ms=400.0,
                            buffer_capacity=256,
                            seed=ch_seed,
                        )
                    )

                    env.reset()
                    env.data.qpos[0] = 0.0
                    env.data.qpos[1] = 3.5
                    mujoco.mj_forward(env.model, env.data)
                    driver = base_bench._MuJoCoActuatorDriver(env, mu_raw)
                    hist_buf = ProprioHistoryBuffer(window_steps=200, sample_hz=100.0)
                    conditioner = DualScaleEmbodimentConditioner(mu_raw, encoder=stack.proprio_encoder, normalize_mu=True)
                    drift_det = OnlineDriftDetector(latent_dim=32, warmup_steps=16, z_threshold=3.2, ema_alpha=0.05)

                    sim_dt = float(env.model.opt.timestep)
                    ctrl_dt = 0.05
                    tx_dt = 0.20
                    next_vision_t = next_tx_t = next_ctrl_t = 0.0
                    latest_packet = None
                    cached_capture_t = None
                    prev_pos = env.data.xpos[env.base_body_id].copy()
                    catastrophic = nat_fail = safe_viol = False
                    stall_s = 0.0
                    total_dist = energy_mp = ep_return = tel_slip = tel_mz = 0.0
                    v_cmd = w_cmd = 0.0

                    while float(env.data.time) < base_bench.EPISODE_SIM_HORIZON_S - 1e-9:
                        sim_t = float(env.data.time)
                        pos = env.data.xpos[env.base_body_id]
                        x, y, z = float(pos[0]), float(pos[1]), float(pos[2])

                        vision_due = sim_t + 1e-9 >= next_vision_t
                        ctrl_due = sim_t + 1e-9 >= next_ctrl_t
                        if ctrl_due or (vision_due and cell.comm_mode == "scalar_risk_wire"):
                            _, _, yaw = base_bench._quat_to_rpy(env.data.qpos[3:7])
                            vx, vy = float(env.data.qvel[0]), float(env.data.qvel[1])
                            _, phi_hat = conditioner.build_condition_vector(hist_buf.get_window())

                        if vision_due:
                            look_x = min(x + 10.5, e2e_mod.SITE_FOV_X_BOUNDS[1] - 0.5)
                            anchors = np.array([[look_x, -3.5, 0.0], [look_x, 3.5, 0.0]], dtype=np.float32)
                            if cell.comm_mode == "pq8_latent":
                                pkt = bridge_pq8.encode_sender_packet(
                                    causal_arm="arm2_true_aligned",
                                    noisy_anchors_xyz=anchors,
                                    sent_timestamp_s=sim_t,
                                    uav_altitude_m=35.0,
                                    rng_obs=rng_obs,
                                )
                                latest_packet = _AerialPacket(("pq8", pkt), pkt.wire_bytes, sim_t)
                            elif cell.comm_mode == "webp_1500b":
                                patches = obs_eval.crop_lwir_patches_u8(anchors, uav_altitude_m=35.0, rng=rng_obs)
                                wb, _ = encode_2lane_webp_under_budget(patches, max_bytes=1480)
                                meta_b = pack_anchor_metadata(
                                    anchors, np.full(2, 2.0, dtype=np.float32), np.zeros(2, dtype=np.uint16)
                                )
                                latest_packet = _AerialPacket(("webp", wb, meta_b), len(wb) + len(meta_b), sim_t)
                            elif cell.comm_mode == "scalar_risk_wire":
                                pkt_tmp = bridge_pq8.encode_sender_packet(
                                    causal_arm="arm2_true_aligned",
                                    noisy_anchors_xyz=anchors,
                                    sent_timestamp_s=sim_t,
                                    uav_altitude_m=35.0,
                                    rng_obs=rng_obs,
                                )
                                dec_tmp = bridge_pq8.codec.decode_frame(pkt_tmp, bridge_pq8.codebook, num_regions=2)
                                r_tups = cfm_ctrl._eval_lanes_risk_batched(
                                    y=y, z=z, yaw=yaw, vx=vx, vy=vy,
                                    z_lanes=dec_tmp.z_phys, phi_hat=phi_hat,
                                    aoi_s=0.0, is_zeroed=False,
                                )
                                pfs, wms, sigmas = zip(*r_tups)
                                sc_b = pack_scalar_risk_wire(pfs, wms, sigmas, dec_tmp.anchor_xyz)
                                latest_packet = _AerialPacket(("scalar", sc_b), len(sc_b), sim_t)
                            next_vision_t += vision_dt

                        if sim_t + 1e-9 >= next_tx_t:
                            if latest_packet is None:
                                channel.advance_markov_slot(sim_t)
                            else:
                                channel.send(sim_t, latest_packet, wire_bytes=latest_packet.wire_bytes)
                            next_tx_t += tx_dt

                        if ctrl_due:
                            drift_st = drift_det.update(phi_hat)
                            rx = channel.receive_with_aoi(sim_t)

                            if rx.payload is None:
                                z_lanes = np.zeros((2, 96), dtype=np.float32)
                                anc_rx = np.array([[x + 10.5, -3.5, 0.0], [x + 10.5, 3.5, 0.0]], dtype=np.float32)
                                is_zeroed = True
                                scalar_override = None
                            else:
                                is_zeroed = False
                                # Each capture creates one packet. The channel copies it on receipt.
                                if rx.sent_timestamp_s != cached_capture_t:
                                    payload = rx.payload.payload
                                    kind = payload[0]
                                    scalar_override = None
                                    if kind == "pq8":
                                        dec = bridge_pq8.codec.decode_frame(
                                            payload[1], bridge_pq8.codebook, num_regions=2
                                        )
                                        z_lanes, anc_rx = dec.z_phys, dec.anchor_xyz
                                    elif kind == "webp":
                                        dec_patches = decode_2lane_webp_patches(payload[1], patch_size=obs_eval.patch_size)
                                        with torch.no_grad():
                                            z_lanes = bridge_pq8._extract_z_cont(dec_patches).detach().cpu().numpy().astype(np.float32)
                                        anc_rx, _, _ = unpack_anchor_metadata(payload[2], 2)
                                    else:
                                        pfs_s, wms_s, sigmas_s, anc_rx = unpack_scalar_risk_wire(payload[1])
                                        z_lanes = np.zeros((2, 96), dtype=np.float32)
                                        scalar_override = list(zip(pfs_s, wms_s, sigmas_s))
                                    cached_observation = (z_lanes, anc_rx, scalar_override)
                                    cached_capture_t = rx.sent_timestamp_s
                                z_lanes, anc_rx, scalar_override = cached_observation

                            # Evaluate lane risks under selected memory condition
                            if is_zeroed:
                                lane_evals = [(0.15, 0.0, 0.75, float(anc_rx[i, 0]), float(anc_rx[i, 1])) for i in range(2)]
                            elif cell.memory_mode == "no_retrieval_parametric":
                                act_q = np.tile(
                                    np.array([[nominal_vmax, 0.0, 0.20, 1.0 if is_quad else 0.0]], dtype=np.float32),
                                    (2, 1),
                                )
                                if not ep_store.action_conditioned:
                                    act_q.fill(0.0)
                                phi_q = np.zeros_like(phi_hat) if ep_store.record_dtype.itemsize == 296 else phi_hat
                                x_q = np.concatenate(
                                    [z_lanes, np.tile(mu_norm[None, :], (2, 1)), np.tile(phi_q[None, :], (2, 1)), act_q],
                                    axis=-1,
                                )
                                with torch.no_grad():
                                    out_p = param_risk_heads[emb_id](torch.from_numpy(x_q))
                                    pfs_p = torch.sigmoid(out_p[:, 3]).numpy()
                                    sus_p = torch.nn.functional.softplus(out_p[:, 4]).clamp(0.05, 1.50).numpy()
                                su_effs = [
                                    float(compute_aoi_effective_sigma(float(sus_p[i]), aoi_s=rx.aoi_s, tau_grace=0.6, beta_aoi=0.22))
                                    for i in range(2)
                                ]
                                wm_fails_p = [0.0, 0.0]
                                if abs(float(pfs_p[0]) - float(pfs_p[1])) < 0.22 and any(su_v < 0.55 for su_v in su_effs):
                                    s0_b = torch.tensor(
                                        [[15.0 / 50.0, y / 10.0, z, 0.0, 0.0, yaw, max(vx, 1.0), vy, 0.0, 0.0, 0.0, 0.0]] * 2,
                                        dtype=torch.float32,
                                    )
                                    a_fast = torch.zeros(
                                        (2, guider.policy.action_horizon, guider.policy.action_dim),
                                        dtype=torch.float32,
                                    )
                                    a_fast[:, :, 0] = nominal_vmax * 0.1
                                    a_fast[:, :, 3] = nominal_vmax
                                    a_fast[:, :, 5] = 0.80
                                    with torch.no_grad():
                                        wm_out = guider.world_model.rollout(
                                            s0_b,
                                            a_fast,
                                            torch.from_numpy(z_lanes.astype(np.float32)),
                                            torch.from_numpy(np.tile(mu_norm[None, :], (2, 1)).astype(np.float32)),
                                            torch.zeros((2, 32), dtype=torch.float32),
                                        )
                                        wm_means = wm_out["pred_fail_risk"].mean(dim=1).detach().cpu().numpy()
                                    wm_fails_p = [float(np.clip(v, 0.0, 1.0)) for v in wm_means]
                                lane_evals = [
                                    (
                                        float(pfs_p[i]),
                                        wm_fails_p[i],
                                        su_effs[i],
                                        float(anc_rx[i, 0]),
                                        float(anc_rx[i, 1]),
                                    )
                                    for i in range(2)
                                ]
                            else:
                                # Both representations score with base uncertainty, then inflate it at receipt.
                                r_tups = scalar_override
                                if r_tups is None:
                                    r_tups = cfm_ctrl._eval_lanes_risk_batched(
                                        y=y, z=z, yaw=yaw, vx=vx, vy=vy,
                                        z_lanes=z_lanes, phi_hat=phi_hat, aoi_s=0.0, is_zeroed=False,
                                    )
                                lane_evals = [
                                    (
                                        float(pf), float(wm),
                                        float(compute_aoi_effective_sigma(float(su), aoi_s=rx.aoi_s, tau_grace=0.6, beta_aoi=0.22)),
                                        float(anc_rx[i, 0]), float(anc_rx[i, 1]),
                                    )
                                    for i, (pf, wm, su) in enumerate(r_tups)
                                ]

                            if cell.controller_mode == "risk_mpc":
                                v_cmd, w_cmd, _, _ = mpc_ctrl.act_from_lane_risks(
                                    x=x, y=y, yaw=yaw, nominal_vmax=nominal_vmax,
                                    drift_detected=drift_st.drift_detected, aoi_s=rx.aoi_s,
                                    is_zeroed=is_zeroed, lane_evals=lane_evals,
                                )
                            elif cell.controller_mode == "handcoded_threshold":
                                goal_idx = int(np.argmin([abs(ev[4] - 3.5) for ev in lane_evals]))
                                pf_g = lane_evals[goal_idx][0]
                                v_cmd = 0.42 if pf_g >= 0.45 else 0.90 * nominal_vmax
                                w_cmd = float(np.clip(2.0 * base_bench._wrap_angle(math.atan2(3.5 - y, 5.0) - yaw), -1.1, 1.1))
                            else:
                                # Use the same lane risks and anchors supplied to MPC.
                                from u_physreuse.eval.live_vision_pq_bridge import DecodedAerialObservation, ReceiverTickOutput

                                dec_obj = DecodedAerialObservation(
                                    z_phys=z_lanes,
                                    anchor_xyz=anc_rx,
                                    anchor_radius=np.full(2, 2.0, dtype=np.float32),
                                    flags=np.zeros(2, dtype=np.uint16),
                                    is_zeroed=is_zeroed,
                                    codec_mode="pq8",
                                    wire_bytes=0,
                                    sent_timestamp_s=rx.sent_timestamp_s,
                                )
                                rx_wrap = ReceiverTickOutput(
                                    decoded=dec_obj,
                                    aoi_s=rx.aoi_s,
                                    is_fresh=bool(rx.is_fresh),
                                    in_initial_outage=bool(rx.in_initial_outage or is_zeroed),
                                    sigma_eff=float(
                                        compute_aoi_effective_sigma(
                                            0.18, aoi_s=(None if is_zeroed else rx.aoi_s), tau_grace=0.6, beta_aoi=0.22
                                        )
                                    ),
                                    velocity_scale=compute_aoi_velocity_scale(rx.aoi_s, tau_grace=0.6) if rx.aoi_s is not None else 1.0,
                                    control_step_ms=0.1,
                                )
                                v_cmd, w_cmd, _, _, _, _ = cfm_ctrl.act(
                                    x=x, y=y, z=z, vx=vx, vy=vy, yaw=yaw,
                                    phi_hat=phi_hat, drift_detected=drift_st.drift_detected,
                                    drift_prob=drift_st.drift_prob, rx_out=rx_wrap,
                                    matched_input_mode=True,
                                    precomputed_lane_risks=[(ev[0], ev[1], ev[2]) for ev in lane_evals],
                                )
                            next_ctrl_t += ctrl_dt

                        next_ev = min(next_vision_t, next_tx_t, next_ctrl_t, base_bench.EPISODE_SIM_HORIZON_S)
                        substeps = max(1, int(round((next_ev - sim_t) / sim_dt)))
                        step_res = base_bench._step_mujoco_tick(
                            env=env, scene=scene, driver=driver, v_cmd=v_cmd, w_cmd=w_cmd,
                            substeps_per_tick=substeps, drift_enabled=True, is_quad=is_quad,
                            base_mass_kg=base_mass_kg, hist_buf=hist_buf,
                        )
                        new_pos = env.data.xpos[env.base_body_id].copy()
                        step_dx = float(new_pos[0] - prev_pos[0])
                        step_dist = math.hypot(step_dx, float(new_pos[1] - prev_pos[1]))
                        total_dist += step_dist
                        stall_s = base_bench._update_stall_duration(
                            stall_s, float(env.data.time) - sim_t, step_dist, v_cmd
                        )
                        prev_pos = new_pos
                        energy_mp += float(step_res["tick_power_j"]) / max(1.0, base_mass_kg)
                        tel_slip = max(tel_slip, float(step_res["obs_slip"]))
                        tel_mz = max(tel_mz, float(step_res["obs_mz"]))
                        nat_fail = nat_fail or bool(step_res.get("step_natural_dynamics_failure", False)) or stall_s >= 2.0
                        safe_viol = safe_viol or bool(step_res.get("step_safety_constraint_violation", False))
                        catastrophic = catastrophic or bool(step_res["step_catastrophic"])
                        ep_return += step_dx - 2.0 * float(step_res["score_slip"]) - (10.0 if catastrophic else 0.0)
                        if catastrophic or float(new_pos[0]) >= goal_x:
                            break

                    final_x = float(env.data.xpos[env.base_body_id][0])
                    success = (not catastrophic) and (final_x >= goal_x)
                    st_ch = channel.stats()
                    ep_rec = {
                        "cell_id": cell.cell_id,
                        "comm_mode": cell.comm_mode,
                        "memory_mode": cell.memory_mode,
                        "controller_mode": cell.controller_mode,
                        "train_seed": train_seed,
                        "eval_seed": s,
                        "l_burst": lb,
                        "embodiment_id": emb_id,
                        "success": bool(success),
                        "catastrophic": bool(catastrophic),
                        "natural_dynamics_failure": bool(nat_fail),
                        "timed_out": bool(
                            not success and not catastrophic
                            and float(env.data.time) >= base_bench.EPISODE_SIM_HORIZON_S - 1e-3
                        ),
                        "safety_constraint_violation": bool(safe_viol),
                        "safety_rule_terminated": bool(catastrophic and safe_viol),
                        "final_x_m": round(final_x, 3),
                        "total_distance_m": round(total_dist, 3),
                        "telemetry_peak_slip": round(tel_slip, 4),
                        "telemetry_peak_mz": round(tel_mz, 4),
                        "energy_mp": round(energy_mp, 3),
                        "episode_return": round(ep_return, 3),
                        "tx_wire_bytes_total": int(st_ch["tx_wire_bytes_total"]),
                    }
                    cell_eps.append(ep_rec)
                    all_episodes.append(ep_rec)

        n_ep = len(cell_eps)
        n_succ = sum(1 for e in cell_eps if e["success"])
        rets = sorted(float(e["episode_return"]) for e in cell_eps)
        lo_i, hi_i = int(0.25 * n_ep), max(int(0.25 * n_ep) + 1, int(0.75 * n_ep))
        iqm_ret = float(np.mean(rets[lo_i:hi_i])) if rets else 0.0
        cell_summaries[cell.cell_id] = {
            **asdict(cell),
            "num_episodes": n_ep,
            "num_successes": n_succ,
            "sr_pct": round(100.0 * n_succ / max(1, n_ep), 2),
            "sr_wilson_ci95": wilson_ci95_pct(n_succ, n_ep),
            "sr_clopper_pearson_ci95": clopper_pearson_ci95_pct(n_succ, n_ep),
            "natural_dynamics_failure_pct": round(
                100.0 * sum(1 for e in cell_eps if e["natural_dynamics_failure"]) / max(1, n_ep), 2
            ),
            "safety_constraint_violation_pct": round(
                100.0 * sum(1 for e in cell_eps if e["safety_constraint_violation"]) / max(1, n_ep), 2
            ),
            "arrival_distance_m_mean": round(float(np.mean([e["final_x_m"] for e in cell_eps])), 3),
            "telemetry_peak_slip_mean": round(float(np.mean([e["telemetry_peak_slip"] for e in cell_eps])), 4),
            "return_iqm": round(iqm_ret, 3),
            "tx_wire_bytes_mean": round(float(np.mean([e["tx_wire_bytes_total"] for e in cell_eps])), 1),
        }

        print(
            f"[factorial] {cell.cell_id} {n_succ}/{n_ep} successes ({time.monotonic() - cell_start:.1f}s)",
            file=sys.stderr, flush=True,
        )

    sample_efficiency_summary: Optional[Dict[str, Any]] = None
    if bool(args.run_sample_efficiency):
        se_records: List[Dict[str, Any]] = []
        max_b = max(SAMPLE_EFFICIENCY_TRIAL_BUDGETS)
        for emb_id in embodiments:
            env = envs[emb_id]
            mu_raw = load_embodiment_mu_16d(emb_id, cohort_yaml=e2e_mod.DEFAULT_COHORT_YAML)
            base_mass_kg = float(mu_raw[0])
            is_quad = float(mu_raw[12]) > 0.5
            nominal_vmax = min(2.2, max(1.3, float(mu_raw[7]) * 0.65))
            goal_x = base_bench._compute_corridor_goal_x(scene)
            for s in eval_seeds:
                seed_start = time.monotonic()
                for has_prior in (True, False):
                    if has_prior:
                        seq_store = stack.experience_store.clone_filtered_or_permuted(exclude_mu=mu_raw)
                    else:
                        from u_physreuse.memory.experience_retriever import CrossEmbodimentExperienceStore

                        seq_store = CrossEmbodimentExperienceStore(
                            long_term_capacity=64,
                            episodic_capacity=256,
                            action_conditioned=bool(getattr(stack.experience_store, "action_conditioned", False)),
                        )
                    for trial_idx in range(max_b + 1):
                        # Snapshot frozen performance at exact N_self = trial_idx (allow_episodic_writes=False)
                        if trial_idx in SAMPLE_EFFICIENCY_TRIAL_BUDGETS:
                            ep_se = e2e_mod.run_e2e_episode(
                                env=env, scene=scene, bridge=bridge_pq8, stack=stack, guider=guider,
                                embodiment_id=emb_id, causal_arm="arm2_true_aligned",
                                griffin_cfg=e2e_mod._griffin_config_for_name("nominal_35m", seed=e2e_mod._stable_seed(s, emb_id, "eval")),
                                seed=s, drift_enabled=True,
                                vision_hz=args.vision_hz,
                                custom_store=seq_store,
                                allow_episodic_writes=False,
                            )
                            se_records.append(
                                {
                                    "embodiment_id": emb_id,
                                    "eval_seed": s,
                                    "n_self_interactions": trial_idx,
                                    "has_cross_embodiment_prior": has_prior,
                                    "success": bool(ep_se["success"]),
                                    "safety_constraint_violation": bool(ep_se.get("safety_constraint_violation", False)),
                                    "final_x_m": float(ep_se["final_x_m"]),
                                }
                            )
                        # Execute one genuine MuJoCo interaction pass to accumulate real self-contact episodic records into seq_store
                        if trial_idx < max_b:
                            e2e_mod.run_e2e_episode(
                                env=env, scene=scene, bridge=bridge_pq8, stack=stack, guider=guider,
                                embodiment_id=emb_id, causal_arm="arm2_true_aligned",
                                griffin_cfg=e2e_mod._griffin_config_for_name("nominal_35m", seed=e2e_mod._stable_seed(s, emb_id, "interact", trial_idx)),
                                seed=s + 100 * (trial_idx + 1),
                                drift_enabled=True,
                                vision_hz=args.vision_hz,
                                custom_store=seq_store,
                                allow_episodic_writes=True,
                                record_successful_contacts=True,
                            )
                print(
                    f"[sample-efficiency] {emb_id} seed={s} done ({time.monotonic() - seed_start:.1f}s)",
                    file=sys.stderr, flush=True,
                )
        sample_efficiency_summary = compute_sample_efficiency_curve(se_records)

    effects = compute_main_effects_and_interactions(cell_summaries)
    report = {
        "experiment": "Priority-1 2x2x2 Factorial Causal & Policy-Reuse Ablation",
        "evidence_tier": "sim_closed_loop_control",
        "sensor_domain": "sim_rendered_sensor",
        "is_real_world_field_data": False,
        "train_seed": train_seed,
        "eval_seeds": eval_seeds,
        "burst_lengths": burst_lengths,
        "embodiments": embodiments,
        "factorial_effects": effects,
        "sample_efficiency_curve": sample_efficiency_summary,
        "cells": cell_summaries,
        "episodes": all_episodes,
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Priority-1 2x2x2 Factorial Ablation (Comm x Memory x Controller)")
    p.add_argument("--dry-run-synthetic", action="store_true", help="Run fast pure-Python/NumPy verification without MuJoCo/GPU.")
    p.add_argument("--train-seed", type=int, default=0, help="Independent training seed for adapters, policy & parametric risk head.")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4], help="Evaluation perturbation seeds.")
    p.add_argument("--burst-lengths", type=int, nargs="+", default=[1, 5], help="Gilbert-Elliott burst lengths.")
    p.add_argument("--loss-rate", type=float, default=0.30, help="Target packet loss rate.")
    p.add_argument(
        "--embodiments",
        type=str,
        nargs="+",
        default=["quadruped_anymal_d_ood_id", "heavy_warthog_ugv_ood_extrap"],
        help="Target unseen embodiments (excluded from cross-embodiment memory).",
    )
    p.add_argument("--include-companion-controls", action="store_true", default=True)
    p.add_argument(
        "--run-sample-efficiency",
        action="store_true",
        help="Also evaluate unseen-embodiment arrival & safety curve across N_self in {0,1,2,4,8,16} self interactions.",
    )
    p.add_argument("--no-companion-controls", dest="include_companion_controls", action="store_false")
    p.add_argument("--only-cells", type=str, nargs="*", default=None)
    p.add_argument("--force-refit", action="store_true")
    p.add_argument(
        "--out-json",
        type=str,
        default=str(PROJECT_ROOT / "assets" / "u_physreuse" / "reports" / "factorial_8cell_ablation_report.json"),
    )
    p.add_argument("--vision-hz", type=float, default=12.0, help="Aerial capture and encoding rate in Hz.")
    p.add_argument("--skip-factorial", action="store_true", help="Skip factorial and companion cells.")
    args = p.parse_args(argv)
    if not math.isfinite(args.vision_hz) or args.vision_hz <= 0.0:
        p.error("--vision-hz must be finite and positive")
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    if args.dry_run_synthetic:
        res = run_dry_synthetic_verification()
        print(json.dumps(res, indent=2, allow_nan=False))
        return 0
    rep = run_live_mujoco_8cell_ablation(args)
    print(
        json.dumps(
            {
                "status": "complete",
                "num_cells": len(rep["cells"]),
                "num_episodes": len(rep["episodes"]),
                "factorial_effects": rep["factorial_effects"],
                "out_json": args.out_json,
            },
            indent=2,
            allow_nan=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
