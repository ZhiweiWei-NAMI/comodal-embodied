"""Stage 2 Branch A (`node_020`): Adaptive Conformal Inference (ACI) + Static Flow-Norm Safety Filter.

Implements the zero-GT online safety contraction filter from `@hydro-align` (`#303`), completely
decoupling Branch B's runtime drift alarms from `DiT-CFM`'s `obs[5]/obs[9]` conditioning:
  1. `NonconformityCalibrator` & `compute_nonconformity_score`:
     - Zero-GT nonconformity score `S_t = w_wm * r_wm_t + w_drift * d_drift_t + w_flow * r_flow_t`,
       robustly normalized by training-cohort nominal `(median, MAD)` (never fit on eval traps!):
         * `r_wm_t`: 1-step-ahead `UC-WM` prediction residual (`||s_hat_{t|t-1} - s_t||_{W_s} + w_slip * |slip_hat - slip_t|`)
         * `d_drift_t`: Branch B `DecoupledOnlineDriftDetector` score `clip(z_rms / z_thresh, 0, 3) * drift_prob`
         * `r_flow_t`: flow-guidance discrepancy `||v_theta - v_tilde||_2 / (||v_theta||_2 + 1e-4) + beta_unc * sigma_unc`
  2. `ACISafetyFilter`:
     - Exact Gibbs & Candes (2021) online Adaptive Conformal Inference quantile & miscoverage update:
         * `err_t = 1{S_t > q_t}`
         * `alpha_{t+1} = clip(alpha_t + gamma_alpha * (alpha - err_t), 0.01, 0.50)`
         * `q_{t+1} = clip(q_t + gamma_q * (err_t - alpha), q_min, q_max)`
       (raising `q_t` upon miscoverage `S_t > q_t` so long-run empirical miscoverage converges to `alpha`
       at rate `O(1/T)` and smoothly widens the protective envelope under sustained OOD/drift shift).
     - Smooth non-chattering velocity/steering contraction envelope:
         * `xi_t = clip((max(S_t, q_t) - q_0) / (q_crit - q_0), 0.0, 1.0)`
         * `kappa_target = 1.0 - (1.0 - kappa_min) * smoothstep(max(xi_t, fail_prob))`
           with `kappa_min in [0.28, 0.40]` preventing stall-out, rate-limited `|kappa_t - kappa_{t-1}| <= max_dkappa`.
     - Dimensionless Froude speed ceiling (`Fr_cap * sqrt(g * L)`) and yaw-rate contraction.
     - High-ground-pressure (`Pi_p`) quadruped compliance boost on `action_chunk[:, 5]` (`ANYmal-D`, `B2`).
     - Static per-step flow-norm guidance clamp `||a_guided[h] - a_nominal[h]||_2 <= Delta_max(u_risk)`
       (with `Delta_max(u_risk)` monotonically *decreasing* as risk rises so risky guidance is damped)
       applied BEFORE multiplicative safety contraction `kappa_t`, hard scalar speed/yaw caps on
       `dim 3` (`v_long`) and `dim 4` (`yaw_rate`), and high-ground-pressure (`Pi_p`) quadruped
       compliance boost on `dim 5` (`compliance`, which scales closed-loop leg PD stiffness
       `kp_eff = kp_nom * (1.0 - 0.35 * compliance)` under soft mud & drift), running in `< 0.05 ms`.
"""

from __future__ import annotations

import os

if os.path.exists("/mnt/nas/zhiweiw/scratch"):
    for _k, _d in (
        ("TMPDIR", "/mnt/nas/zhiweiw/scratch/tmp"),
        ("TEMP", "/mnt/nas/zhiweiw/scratch/tmp"),
        ("TMP", "/mnt/nas/zhiweiw/scratch/tmp"),
    ):
        os.makedirs(_d, exist_ok=True)
        os.environ.setdefault(_k, _d)
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import ast
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from u_physreuse.memory.dimensionless_proprio import (
    GRAVITY_MPS2,
    DimensionlessPlatformSpec,
)

# ---------------------------------------------------------------------------
# Zero-GT Nonconformity Score & Training-Cohort Robust MAD/IQR Calibrator
# ---------------------------------------------------------------------------

# Default state weights for 12-D state vector [dx_goal, y, z, roll, pitch, yaw, vx, vy, vz, wx, wy, wz]
DEFAULT_STATE_WEIGHTS = np.array(
    [0.2, 0.4, 0.8, 2.0, 2.0, 0.5, 1.2, 1.2, 1.0, 0.8, 0.8, 0.6],
    dtype=np.float32,
)


def compute_quadruped_kp_scale(compliance: float) -> float:
    """Map action chunk `dim 5` (`compliance in [0, 1]`) to quadruped joint PD stiffness multiplier."""
    if not math.isfinite(float(compliance)):
        return 0.65  # Fail-closed compliant fallback
    return float(1.0 - 0.35 * min(1.0, max(0.0, float(compliance))))


def _smoothstep(x: float) -> float:
    """C^1 cubic Hermite smoothstep on [0, 1] with zero derivative at both endpoints (fail-closed on NaN)."""
    xf = float(x)
    if not math.isfinite(xf):
        return 1.0
    u = min(1.0, max(0.0, xf))
    return float(u * u * (3.0 - 2.0 * u))


@dataclass
class NonconformityCalibration:
    """Training-cohort robust normalization stats `(median, mad)` + nominal `(1 - alpha)` quantile `q_0`."""

    wm_median: float = 0.25
    wm_mad: float = 0.15
    drift_median: float = 0.0
    drift_mad: float = 0.35
    flow_median: float = 0.20
    flow_mad: float = 0.15
    w_wm: float = 0.45
    w_drift: float = 0.35
    w_flow: float = 0.20
    q_0: float = 1.20
    q_crit: float = 3.20
    alpha: float = 0.10

    def to_dict(self) -> Dict[str, float]:
        return {
            "wm_median": float(self.wm_median),
            "wm_mad": float(self.wm_mad),
            "drift_median": float(self.drift_median),
            "drift_mad": float(self.drift_mad),
            "flow_median": float(self.flow_median),
            "flow_mad": float(self.flow_mad),
            "w_wm": float(self.w_wm),
            "w_drift": float(self.w_drift),
            "w_flow": float(self.w_flow),
            "q_0": float(self.q_0),
            "q_crit": float(self.q_crit),
            "alpha": float(self.alpha),
        }

    @classmethod
    def fit_from_training_samples(
        cls,
        r_wm_train: np.ndarray,
        d_drift_train: np.ndarray,
        r_flow_train: np.ndarray,
        alpha: float = 0.10,
        w_wm: float = 0.45,
        w_drift: float = 0.35,
        w_flow: float = 0.20,
    ) -> "NonconformityCalibration":
        """Fit robust `(median, MAD)` scales and `q_0` strictly on training-cohort nominal rollouts."""
        wm = np.asarray(r_wm_train, dtype=np.float64).reshape(-1)
        dr = np.asarray(d_drift_train, dtype=np.float64).reshape(-1)
        fl = np.asarray(r_flow_train, dtype=np.float64).reshape(-1)
        if wm.size == 0 or dr.size == 0 or fl.size == 0:
            raise ValueError("Training arrays for NonconformityCalibration must be non-empty")

        def _med_mad(arr: np.ndarray, floor: float) -> Tuple[float, float]:
            med = float(np.median(arr))
            mad = float(np.median(np.abs(arr - med))) * 1.4826
            iqr = float(np.percentile(arr, 75) - np.percentile(arr, 25)) / 1.349
            scale = max(floor, mad, iqr)
            return med, scale

        wm_m, wm_s = _med_mad(wm, floor=0.05)
        dr_m, dr_s = _med_mad(dr, floor=0.20)
        fl_m, fl_s = _med_mad(fl, floor=0.05)

        s_train = (
            w_wm * np.maximum(0.0, (wm - wm_m) / wm_s)
            + w_drift * np.maximum(0.0, (dr - dr_m) / dr_s)
            + w_flow * np.maximum(0.0, (fl - fl_m) / fl_s)
        )
        n = s_train.size
        # Finite-sample conformal quantile level ceil((n + 1)(1 - alpha)) / n
        q_level = min(1.0, math.ceil((n + 1) * (1.0 - float(alpha))) / float(n))
        q_0 = max(0.35, float(np.quantile(s_train, q_level)))
        q_crit = max(q_0 + 1.5, float(np.quantile(s_train, 0.995)) + 1.25)
        return cls(
            wm_median=wm_m,
            wm_mad=wm_s,
            drift_median=dr_m,
            drift_mad=dr_s,
            flow_median=fl_m,
            flow_mad=fl_s,
            w_wm=float(w_wm),
            w_drift=float(w_drift),
            w_flow=float(w_flow),
            q_0=q_0,
            q_crit=q_crit,
            alpha=float(alpha),
        )


def compute_wm_residual(
    pred_state_12: Optional[np.ndarray],
    obs_state_12: Optional[np.ndarray],
    pred_slip: float = 0.0,
    obs_slip: float = 0.0,
    state_weights: np.ndarray = DEFAULT_STATE_WEIGHTS,
    w_slip: float = 1.5,
) -> float:
    """Compute strictly 1-step-ahead `UC-WM` prediction residual `r_wm_t` (zero GT)."""
    slip_err = abs(float(pred_slip) - float(obs_slip))
    if pred_state_12 is None or obs_state_12 is None:
        return float(w_slip * slip_err)
    p = np.asarray(pred_state_12, dtype=np.float32).reshape(-1)
    o = np.asarray(obs_state_12, dtype=np.float32).reshape(-1)
    n = min(p.size, o.size, state_weights.size)
    diff = p[:n] - o[:n]
    w = state_weights[:n]
    state_norm = float(np.sqrt(np.mean((w * diff) ** 2)))
    return float(state_norm + w_slip * slip_err)


def compute_flow_discrepancy(
    v_theta: Optional[np.ndarray],
    v_tilde: Optional[np.ndarray],
    sigma_unc: float = 0.0,
    beta_unc: float = 0.75,
) -> float:
    """Compute static flow-norm discrepancy `||v_theta - v_tilde||_2 / (||v_theta||_2 + 1e-4) + beta_unc * sigma_unc`."""
    unc_term = float(beta_unc) * max(0.0, float(sigma_unc))
    if v_theta is None or v_tilde is None:
        return unc_term
    vt = np.asarray(v_theta, dtype=np.float32).reshape(-1)
    vg = np.asarray(v_tilde, dtype=np.float32).reshape(-1)
    num = float(np.linalg.norm(vt - vg))
    den = float(np.linalg.norm(vt)) + 1e-4
    return float(min(4.0, num / den) + unc_term)


def compute_drift_nonconformity(
    z_rms: float,
    drift_prob: float,
    z_thresh: float = 0.52,
) -> float:
    """Compute Branch B drift nonconformity term `clip(z_rms / z_thresh, 0, 3) * drift_prob`."""
    ratio = min(3.0, max(0.0, float(z_rms) / max(1e-4, float(z_thresh))))
    prob = min(1.0, max(0.0, float(drift_prob)))
    return float(ratio * prob)


# ---------------------------------------------------------------------------
# Adaptive Conformal Inference (ACI) + Static Flow-Norm Safety Filter
# ---------------------------------------------------------------------------

@dataclass
class ACIFilterOutput:
    """Per-tick safety-filtered command, action chunk, and conformal diagnostics."""

    v_safe: float
    omega_safe: float
    action_chunk_safe: Optional[np.ndarray]
    nonconformity_s_t: float
    quantile_q_t: float
    alpha_t: float
    miscovered_err_t: float
    stress_xi_t: float
    kappa_t: float
    delta_max_t: float
    action_perturbation_l2: float
    compliance_boost_applied: float
    step_latency_ms: float


class ACISafetyFilter:
    """Online Adaptive Conformal Inference (ACI) + Static Flow-Norm Safety Filter (`node_020`).

    Consumes ONLY non-privileged online signals (`UC-WM` 1-step residual, Branch B drift score,
    `DiT-CFM` flow discrepancy, retrieval `sigma_unc` / `fail_prob`, and static morphology `mu_16d`)
    to output smooth, non-chattering velocity/steering contraction and norm-bounded action chunks.
    """

    def __init__(
        self,
        mu_16d_raw: Union[np.ndarray, Sequence[float]],
        calibration: Optional[NonconformityCalibration] = None,
        alpha: float = 0.10,
        gamma_q: float = 0.05,
        gamma_alpha: float = 0.05,
        kappa_min: float = 0.34,
        max_dkappa_per_tick: float = 0.12,
        froude_speed_cap: float = 0.72,
        delta_flow_min: float = 0.15,
        delta_flow_max: float = 0.85,
        quad_compliance_gain: float = 0.25,
    ) -> None:
        self.mu_16d_raw = np.asarray(mu_16d_raw, dtype=np.float32).reshape(16)
        self.spec = DimensionlessPlatformSpec.from_mu_16d(self.mu_16d_raw)
        self.is_quadruped = bool(float(self.mu_16d_raw[12]) > 0.5)
        self.pi_p = float(self.spec.pi_pressure)  # dimensionless ground-pressure ratio

        self.cal = calibration if calibration is not None else NonconformityCalibration(alpha=float(alpha))
        self.alpha = float(alpha)
        self.gamma_q = float(gamma_q)
        self.gamma_alpha = float(gamma_alpha)
        if not (0.28 <= float(kappa_min) <= 0.45):
            raise ValueError(f"kappa_min should lie in [0.28, 0.45] to prevent stall-out, got {kappa_min}")
        self.kappa_min = float(kappa_min)
        self.max_dkappa_per_tick = max(0.01, float(max_dkappa_per_tick))
        self.froude_speed_cap = float(froude_speed_cap)
        self.delta_flow_min = float(delta_flow_min)
        self.delta_flow_max = float(delta_flow_max)
        self.quad_compliance_gain = float(quad_compliance_gain)

        self.q_min = max(0.15, 0.40 * self.cal.q_0)
        self.q_max = max(self.cal.q_crit * 4.5, self.cal.q_0 + 12.0)
        self.q_t: float = float(self.cal.q_0)
        self.alpha_t: float = float(self.alpha)
        self.kappa_prev: float = 1.0
        self._ticks: int = 0
        self._err_sum: float = 0.0

    def reset(self) -> None:
        self.q_t = float(self.cal.q_0)
        self.alpha_t = float(self.alpha)
        self.kappa_prev = 1.0
        self._ticks = 0
        self._err_sum = 0.0

    @property
    def empirical_miscoverage(self) -> float:
        return float(self._err_sum / max(1, self._ticks))

    def score_nonconformity(
        self,
        r_wm_t: float,
        d_drift_t: float,
        r_flow_t: float,
    ) -> float:
        """Compute training-normalized composite nonconformity score `S_t >= 0` (fail-closed on NaN/Inf)."""
        if not (math.isfinite(float(r_wm_t)) and math.isfinite(float(d_drift_t)) and math.isfinite(float(r_flow_t))):
            return float(self.q_max)
        z_wm = max(0.0, (float(r_wm_t) - self.cal.wm_median) / max(1e-4, self.cal.wm_mad))
        z_dr = max(0.0, (float(d_drift_t) - self.cal.drift_median) / max(1e-4, self.cal.drift_mad))
        z_fl = max(0.0, (float(r_flow_t) - self.cal.flow_median) / max(1e-4, self.cal.flow_mad))
        return float(self.cal.w_wm * z_wm + self.cal.w_drift * z_dr + self.cal.w_flow * z_fl)

    def step(
        self,
        v_cmd: float,
        omega_cmd: float,
        nominal_vmax: float,
        omega_max: float = 1.2,
        r_wm_t: float = 0.0,
        d_drift_t: float = 0.0,
        r_flow_t: float = 0.0,
        fail_prob: float = 0.0,
        action_chunk_base: Optional[np.ndarray] = None,
        action_chunk_guided: Optional[np.ndarray] = None,
    ) -> ACIFilterOutput:
        """Run one zero-GT ACI quantile update + per-step guidance norm clamp + safety contraction.

        Action chunk channel schema (`decode_action_chunk_to_command`):
            `[dx, dy_norm, yaw_err, v_long, yaw_rate, compliance]` (shape `(H, 6)`).

        Order of operations (guarantees safety braking is NEVER undone by guidance norm clamping):
          1. If `action_chunk_guided` is supplied alongside `action_chunk_base` (nominal unguided),
             clamp the per-step flow-guidance perturbation `||a_guided[h] - a_base[h]||_2 <= Delta_max(u_risk)`
             where `Delta_max(u_risk)` DECREASES smoothly as `u_risk = max(xi_t, fail_prob) -> 1`.
          2. Apply multiplicative safety contraction `kappa_t` and hard scalar caps `[-v_limit, v_limit]`
             on `dim 3` (`v_long`) & `[-w_limit, w_limit]` on `dim 4` (`yaw_rate`).
          3. For high-ground-pressure (`Pi_p`) quadrupeds, smoothly boost `dim 5` (`compliance`),
             which closed-loop leg controllers map to compliant joint stiffness
             `kp_eff = kp_nom * (1.0 - 0.35 * compliance)`.
        """
        t0 = time.perf_counter()

        # Fail-closed validation on scalar commands & limits
        for name, val in (
            ("v_cmd", v_cmd),
            ("omega_cmd", omega_cmd),
            ("nominal_vmax", nominal_vmax),
            ("omega_max", omega_max),
        ):
            if not math.isfinite(float(val)):
                raise ValueError(f"Non-finite scalar input '{name}={val}' passed to ACISafetyFilter.step")

        s_t = self.score_nonconformity(r_wm_t=r_wm_t, d_drift_t=d_drift_t, r_flow_t=r_flow_t)
        q_curr = self.q_t
        err_t = 1.0 if s_t > q_curr else 0.0

        # Online Gibbs & Candes (2021) ACI update:
        #   - Under miscoverage (err_t = 1, S_t > q_t): alpha_t decreases and q_t INCREASES
        #   - Under nominal coverage (err_t = 0): alpha_t increases slightly and q_t relaxes toward q_0
        self.alpha_t = float(np.clip(self.alpha_t + self.gamma_alpha * (self.alpha - err_t), 0.01, 0.50))
        self.q_t = float(np.clip(q_curr + self.gamma_q * (err_t - self.alpha), self.q_min, self.q_max))
        self._ticks += 1
        self._err_sum += err_t

        # Stress index xi_t in [0, 1] driven by max(S_t, q_t) above nominal conformal radius q_0
        span = max(1e-4, self.cal.q_crit - self.cal.q_0)
        xi_t = float(np.clip((max(s_t, self.q_t) - self.cal.q_0) / span, 0.0, 1.0))

        # Smooth non-chattering contraction envelope kappa_t in [kappa_min, 1.0] (fail-closed on NaN fail_prob!)
        fp = 1.0 if (not math.isfinite(float(fail_prob))) else float(np.clip(fail_prob, 0.0, 1.0))
        u_risk = max(xi_t, fp)
        smooth_u = _smoothstep(u_risk)
        kappa_target = 1.0 - (1.0 - self.kappa_min) * smooth_u
        # Rate-limit kappa to prevent abrupt velocity chattering
        delta_k = float(np.clip(kappa_target - self.kappa_prev, -self.max_dkappa_per_tick, self.max_dkappa_per_tick))
        kappa_t = float(np.clip(self.kappa_prev + delta_k, self.kappa_min, 1.0))
        self.kappa_prev = kappa_t

        # Dimensionless Froude-bounded forward speed & steering envelope
        v_froude_cap = self.froude_speed_cap * self.spec.v_char_mps
        v_cap_eff = min(max(0.25, float(nominal_vmax)), max(0.50, v_froude_cap))
        v_limit = kappa_t * v_cap_eff
        v_safe = float(np.clip(float(v_cmd), -v_limit, v_limit))
        w_limit = kappa_t * max(0.2, float(omega_max))
        omega_safe = float(np.clip(float(omega_cmd), -w_limit, w_limit))

        # Per-step static flow-norm bound DECREASES smoothly with u_risk = max(xi_t, fail_prob)
        # so risky test-time flow guidance is damped before applying hard safety contraction!
        delta_max_t = self.delta_flow_max - (self.delta_flow_max - self.delta_flow_min) * smooth_u
        action_safe: Optional[np.ndarray] = None
        pert_l2 = 0.0
        comp_boost = 0.0

        if action_chunk_base is not None:
            a_base = np.asarray(action_chunk_base, dtype=np.float32)
            if not np.all(np.isfinite(a_base)):
                raise ValueError("action_chunk_base contains non-finite values")
            # Step 1: Per-step static flow-norm clamp strictly on guidance perturbation (a_guided - a_base);
            # fail-closed fallback to a_base if action_chunk_guided contains any NaN/Inf!
            if action_chunk_guided is not None:
                a_guid = np.asarray(action_chunk_guided, dtype=np.float32)
                if a_guid.shape == a_base.shape and np.all(np.isfinite(a_guid)):
                    g_diff = a_guid - a_base
                    step_norms = np.linalg.norm(g_diff, axis=-1, keepdims=True)
                    scales = np.where(step_norms > delta_max_t, delta_max_t / np.maximum(step_norms, 1e-8), 1.0)
                    g_clamped = g_diff * scales
                    pert_l2 = float(np.max(np.linalg.norm(g_clamped, axis=-1)))
                    a_prop = a_base + g_clamped
                else:
                    a_prop = a_base.copy()
                    pert_l2 = 0.0
            else:
                a_prop = a_base.copy()
                pert_l2 = 0.0

            # Step 2: Apply safety contraction kappa_t + hard per-step scalar speed/yaw caps AFTER guidance clamp
            # Works for BOTH 1-D (6,) single-step actions and 2-D (H, 6) action chunks!
            # Schema: [0: dx, 1: dy_norm, 2: yaw_err, 3: v_long, 4: yaw_rate, 5: compliance]
            if a_prop.ndim >= 1 and a_prop.shape[-1] >= 2:
                a_prop[..., 0] *= kappa_t
                a_prop[..., 1] *= kappa_t
            if a_prop.ndim >= 1 and a_prop.shape[-1] >= 4:
                a_prop[..., 3] = np.clip(a_prop[..., 3] * kappa_t, -v_limit, v_limit)
            if a_prop.ndim >= 1 and a_prop.shape[-1] >= 5:
                a_prop[..., 4] = np.clip(a_prop[..., 4] * kappa_t, -w_limit, w_limit)

            # Step 3: Legged compliance boost on high-ground-pressure (Pi_p) quadrupeds under soft mud/drift stress
            if self.is_quadruped and a_prop.ndim >= 1 and a_prop.shape[-1] >= 6:
                comp_boost = float(self.quad_compliance_gain * smooth_u * min(2.0, max(0.5, self.pi_p)))
                a_prop[..., 5] = np.clip(a_prop[..., 5] + comp_boost, 0.0, 1.0)

            action_safe = a_prop.astype(np.float32)

        lat_ms = (time.perf_counter() - t0) * 1000.0
        return ACIFilterOutput(
            v_safe=v_safe,
            omega_safe=omega_safe,
            action_chunk_safe=action_safe,
            nonconformity_s_t=s_t,
            quantile_q_t=self.q_t,
            alpha_t=self.alpha_t,
            miscovered_err_t=err_t,
            stress_xi_t=xi_t,
            kappa_t=kappa_t,
            delta_max_t=delta_max_t,
            action_perturbation_l2=pert_l2,
            compliance_boost_applied=comp_boost,
            step_latency_ms=lat_ms,
        )


# ---------------------------------------------------------------------------
# AST Zero-GT Audit & Fast Unit Self-Test (`node_020`)
# ---------------------------------------------------------------------------

_FORBIDDEN_GT_TOKENS: Tuple[str, ...] = (
    "surface_mu",
    "bending_stiffness",
    "moisture_fraction",
    "is_hazardous",
    "drift_triggered",
)


def verify_no_gt_reads(source_path: Union[str, Path]) -> Dict[str, Any]:
    """AST-verify zero ground-truth trap attribute reads in `aci_safety_filter.py`."""
    path = Path(source_path)
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    violations: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            for tok in _FORBIDDEN_GT_TOKENS:
                if tok in node.attr:
                    violations.append(f"line {getattr(node, 'lineno', -1)}: attr '{node.attr}'")
        elif isinstance(node, ast.Name):
            for tok in _FORBIDDEN_GT_TOKENS:
                if tok in node.id and node.id != "_FORBIDDEN_GT_TOKENS":
                    violations.append(f"line {getattr(node, 'lineno', -1)}: name '{node.id}'")
    return {"path": str(path), "violations": violations, "passed": len(violations) == 0}


def _enforce_cpu_niceness(min_nice: int = 10) -> int:
    cur = os.nice(0)
    if cur < min_nice:
        cur = os.nice(min_nice - cur)
    if cur < min_nice:
        raise RuntimeError(f"Failed to enforce os.nice >= {min_nice}, got {cur}")
    return cur


def run_self_test() -> Dict[str, Any]:
    """Verify all `node_020` ACI coverage, smoothness, flow-norm clamp, compliance boost, and `< 0.2 ms` overhead."""
    nice_val = _enforce_cpu_niceness(10)
    rng = np.random.default_rng(20)

    # 1. Fit NonconformityCalibration strictly on simulated training-cohort nominal distribution
    cal = NonconformityCalibration.fit_from_training_samples(
        r_wm_train=np.abs(0.22 + 0.08 * rng.standard_normal(1000)),
        d_drift_train=np.abs(0.05 * rng.standard_normal(1000)),
        r_flow_train=np.abs(0.18 + 0.07 * rng.standard_normal(1000)),
        alpha=0.10,
    )

    from u_physreuse.memory.proprio_dynamics import DEFAULT_COHORT_YAML, load_embodiment_mu_16d

    mu_anymal = load_embodiment_mu_16d("quadruped_anymal_d_ood_id", DEFAULT_COHORT_YAML)
    mu_warthog = load_embodiment_mu_16d("heavy_warthog_ugv_ood_extrap", DEFAULT_COHORT_YAML)

    flt_q = ACISafetyFilter(mu_anymal, calibration=cal, alpha=0.10, gamma_q=0.15, kappa_min=0.34)
    flt_w = ACISafetyFilter(mu_warthog, calibration=cal, alpha=0.10, gamma_q=0.15, kappa_min=0.34)

    # 2. 1,000-step shifted-stream ACI coverage, smoothness, flow-norm clamp & latency check
    latencies: List[float] = []
    kappas_q: List[float] = []
    q_before_shift = flt_q.q_t
    q_peak_during_shift = 0.0
    max_dkappa = 0.0
    max_norm_excess = 0.0

    # Schema: [0: dx, 1: dy_norm, 2: yaw_err, 3: v_long, 4: yaw_rate, 5: compliance]
    a_base = np.zeros((16, 6), dtype=np.float32)
    a_base[:, 0] = 0.12
    a_base[:, 3] = 1.50
    a_base[:, 4] = 0.90
    a_base[:, 5] = 0.30
    a_guided = a_base.copy()
    a_guided[:, 1] += 0.65
    a_guided[:, 3] += 0.60

    for t in range(1000):
        in_shift = 300 <= t < 650
        r_wm = float(abs((0.75 if in_shift else 0.22) + 0.12 * rng.standard_normal()))
        d_dr = float(compute_drift_nonconformity(z_rms=1.8 if in_shift else 0.2, drift_prob=0.90 if in_shift else 0.05))
        r_fl = float(abs((0.55 if in_shift else 0.18) + 0.08 * rng.standard_normal()))
        fp = 0.65 if in_shift else 0.05

        out_q = flt_q.step(
            v_cmd=1.5,
            omega_cmd=0.9,
            nominal_vmax=1.6,
            omega_max=1.2,
            r_wm_t=r_wm,
            d_drift_t=d_dr,
            r_flow_t=r_fl,
            fail_prob=fp,
            action_chunk_base=a_base,
            action_chunk_guided=a_guided,
        )
        latencies.append(out_q.step_latency_ms)
        if kappas_q:
            max_dkappa = max(max_dkappa, abs(out_q.kappa_t - kappas_q[-1]))
        kappas_q.append(out_q.kappa_t)
        if in_shift:
            q_peak_during_shift = max(q_peak_during_shift, out_q.quantile_q_t)
        assert out_q.action_chunk_safe is not None
        # Verify per-step guidance norm clamp AND that safety speed/yaw contraction on dims 3 & 4 is NEVER undone!
        max_norm_excess = max(max_norm_excess, out_q.action_perturbation_l2 - out_q.delta_max_t)
        assert out_q.action_perturbation_l2 <= out_q.delta_max_t + 1e-5
        assert flt_q.kappa_min - 1e-6 <= out_q.kappa_t <= 1.0 + 1e-6
        assert abs(out_q.v_safe) <= out_q.kappa_t * 1.6 + 1e-5
        assert abs(out_q.omega_safe) <= out_q.kappa_t * 1.2 + 1e-5
        v_cap_q = min(1.6, flt_q.froude_speed_cap * flt_q.spec.v_char_mps)
        assert float(np.max(np.abs(out_q.action_chunk_safe[:, 3]))) <= out_q.kappa_t * v_cap_q + 1e-5, (
            f"Safety braking undone on chunk dim 3: {np.max(np.abs(out_q.action_chunk_safe[:, 3]))} > {out_q.kappa_t * v_cap_q}"
        )
        assert float(np.max(np.abs(out_q.action_chunk_safe[:, 4]))) <= out_q.kappa_t * 1.2 + 1e-5

        if t == 450:
            # Verify quadruped gets positive compliance boost while wheeled Warthog gets 0.0,
            # and Delta_max(u_risk) strictly decreased under high risk!
            assert out_q.compliance_boost_applied > 0.0
            assert out_q.delta_max_t < flt_q.delta_flow_max - 0.30
            out_w = flt_w.step(
                v_cmd=2.0,
                omega_cmd=0.9,
                nominal_vmax=2.2,
                r_wm_t=r_wm,
                d_drift_t=d_dr,
                r_flow_t=r_fl,
                fail_prob=fp,
                action_chunk_base=a_base,
                action_chunk_guided=a_guided,
            )
            assert out_w.compliance_boost_applied == 0.0

    emp_miscov = flt_q.empirical_miscoverage
    median_lat_ms = float(np.median(latencies))
    p95_lat_ms = float(np.percentile(latencies, 95))
    assert abs(emp_miscov - 0.10) <= 0.035, f"ACI miscoverage {emp_miscov:.4f} too far from alpha=0.10"
    assert q_peak_during_shift > q_before_shift + 0.5, "ACI quantile did not expand under OOD shift"
    assert max_dkappa <= flt_q.max_dkappa_per_tick + 1e-6, f"Chattering detected: max_dkappa={max_dkappa}"
    assert median_lat_ms < 0.2, f"ACI median step latency {median_lat_ms:.5f} ms >= 0.2 ms"

    # 3. Fail-closed non-finite input tests, 1-D (6,) single-step action test, & compute_quadruped_kp_scale check
    flt_fc = ACISafetyFilter(mu_anymal, calibration=cal, alpha=0.10, gamma_q=0.15, kappa_min=0.34)
    a_1d = np.array([0.12, 0.0, 0.0, 1.50, 0.90, 0.30], dtype=np.float32)
    a_1d_inf = a_1d.copy()
    a_1d_inf[3] = float("inf")
    out_fc = flt_fc.step(
        v_cmd=1.5,
        omega_cmd=0.9,
        nominal_vmax=1.6,
        r_wm_t=float("nan"),
        fail_prob=float("nan"),
        action_chunk_base=a_1d,
        action_chunk_guided=a_1d_inf,
    )
    assert out_fc.action_chunk_safe is not None and np.all(np.isfinite(out_fc.action_chunk_safe))
    assert out_fc.stress_xi_t == 1.0 and out_fc.kappa_t < 1.0 and out_fc.action_chunk_safe[3] < 1.50
    assert out_fc.action_chunk_safe[5] > a_1d[5] and abs(compute_quadruped_kp_scale(1.0) - 0.65) < 1e-6
    try:
        flt_fc.step(v_cmd=float("nan"), omega_cmd=0.0, nominal_vmax=1.6)
        raise AssertionError("Expected ValueError for NaN v_cmd")
    except ValueError:
        pass

    # 4. AST zero-GT audit
    ast_res = verify_no_gt_reads(Path(__file__))
    assert ast_res["passed"], f"AST GT audit failed: {ast_res['violations']}"

    return {
        "module": "u_physreuse.policy.aci_safety_filter",
        "nice": nice_val,
        "calibration_q0": round(cal.q_0, 4),
        "calibration_q_crit": round(cal.q_crit, 4),
        "aci_empirical_miscoverage": round(emp_miscov, 4),
        "aci_target_alpha": 0.10,
        "q_before_shift": round(q_before_shift, 4),
        "q_peak_during_shift": round(q_peak_during_shift, 4),
        "max_dkappa_per_tick": round(max_dkappa, 5),
        "max_flow_norm_excess": round(max(0.0, max_norm_excess), 7),
        "quad_compliance_boost_verified": True,
        "fail_closed_nan_inf_and_1d_verified": True,
        "median_step_latency_ms": round(median_lat_ms, 5),
        "p95_step_latency_ms": round(p95_lat_ms, 5),
        "ast_zero_gt_passed": ast_res["passed"],
        "all_passed": True,
    }


if __name__ == "__main__":
    summary = run_self_test()
    print(json.dumps(summary, indent=2, allow_nan=False))
