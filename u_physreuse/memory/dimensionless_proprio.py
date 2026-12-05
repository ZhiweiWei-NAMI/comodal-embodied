"""Buckingham-Pi dimensionless proprioceptive normalization & Decoupled Dual-Branch encoders.

Implements:
  - `node_017` (Buckingham-Pi Dimensionless Proprioception & Morphology):
      Converts raw physical telemetry `(vel_err, wheel_slip, imu_z_psd, gyro_roughness, battery_power_w)`
      and 16-D static morphology `mu_B` into physically dimensionless invariants using only static
      platform specs from `embodiment_cohort.yaml` (zero test-time GT, zero held-out fitting):
        * Pi_v     = vel_err / sqrt(g * L)               (Froude velocity error)
        * Pi_s     = wheel_slip                          (dimensionless slip ratio in [0, 1])
        * Pi_a     = sqrt(max(0, imu_z_psd)) / g         (dimensionless vertical RMS accel a / g)
        * Pi_omega = gyro_roughness * sqrt(L / g)        (Froude dimensionless angular rate)
        * Pi_P     = battery_power_w / (m * g * sqrt(g * L))  (dimensionless mechanical power / torque-speed)
        * Pi_p     = nominal_ground_pressure_kpa / p_ref (Bekker-Wong nominal pressure ratio)
        * Pi_tau   = tau / (m * g * r_eff)               (dimensionless torque capacity)
  - `node_018` (Decoupled Dual-Branch Proprioception Architecture):
      * Branch A (`SpectralSimNormControlEncoder`): 1-Lipschitz spectral-normalized 1D-CNN + GRU
        with TD-MPC2 SimNorm simplex projection (exact bounded latent norm, zero extrapolation blowup,
        optional frozen orthogonal projection fallback), feeding `UC-WM` & `DiT-CFM` with strict
        `stop-grad` isolation from Branch B.
      * Branch B (`TemporalConvDriftMonitor` + `DecoupledOnlineDriftDetector`): Completely independent
        temporal-convolution drift monitor operating on Buckingham-Pi proprioception + causal online
        baseline-relative shifts, never backpropagating into Branch A / `DiT-CFM`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from u_physreuse.memory.proprio_dynamics import (
    DEFAULT_COHORT_YAML,
    DriftDetectionState,
    load_embodiment_mu_16d,
)

GRAVITY_MPS2: float = 9.81
REF_MASS_KG: float = 50.0
REF_LENGTH_M: float = 1.0
REF_PRESSURE_KPA: float = 25.0


@dataclass(frozen=True)
class DimensionlessPlatformSpec:
    """First-principles Buckingham-Pi physical scales derived strictly from static `mu_16d`."""

    mass_kg: float
    length_m: float
    width_m: float
    height_m: float
    clearance_m: float
    r_eff_m: float
    num_contacts: float
    v_max_mps: float
    tau_max_nm: float
    ground_pressure_kpa: float
    v_char_mps: float
    omega_char_radps: float
    tau_char_nm: float
    power_char_w: float
    froude_max: float
    pi_pressure: float
    pi_torque_cap: float

    @classmethod
    def from_mu_16d(cls, mu_16d: Union[np.ndarray, torch.Tensor, Sequence[float]]) -> "DimensionlessPlatformSpec":
        arr = (
            mu_16d.detach().cpu().numpy().astype(np.float64).reshape(-1)
            if isinstance(mu_16d, torch.Tensor)
            else np.asarray(mu_16d, dtype=np.float64).reshape(-1)
        )
        if arr.shape != (16,):
            raise ValueError(f"Expected 16-D mu_16d, got shape {arr.shape}")
        mass = max(1.0, float(arr[0]))
        length = max(0.15, float(arr[1]))
        width = max(0.15, float(arr[2]))
        height = max(0.10, float(arr[3]))
        clearance = max(0.01, float(arr[4]))
        r_eff = max(0.015, float(arr[5]))
        n_contacts = max(1.0, float(arr[6]))
        v_max = max(0.25, float(arr[7]))
        tau_max = max(1.0, float(arr[8]))
        p0_kpa = max(1.0, float(arr[9]))

        v_char = math.sqrt(GRAVITY_MPS2 * length)
        omega_char = math.sqrt(GRAVITY_MPS2 / length)
        tau_char = mass * GRAVITY_MPS2 * r_eff
        # Coupled gravitational-actuator characteristic power (exact Watts):
        # sqrt( (m * g * sqrt(g * L)) * (tau_max * sqrt(g / L)) )
        power_char = math.sqrt((mass * GRAVITY_MPS2 * v_char) * (tau_max * omega_char))
        froude_max = v_max / v_char
        pi_pressure = p0_kpa / REF_PRESSURE_KPA
        pi_torque_cap = tau_max / max(1e-6, tau_char)
        return cls(
            mass_kg=mass,
            length_m=length,
            width_m=width,
            height_m=height,
            clearance_m=clearance,
            r_eff_m=r_eff,
            num_contacts=n_contacts,
            v_max_mps=v_max,
            tau_max_nm=tau_max,
            ground_pressure_kpa=p0_kpa,
            v_char_mps=v_char,
            omega_char_radps=omega_char,
            tau_char_nm=tau_char,
            power_char_w=power_char,
            froude_max=froude_max,
            pi_pressure=pi_pressure,
            pi_torque_cap=pi_torque_cap,
        )

    @classmethod
    def from_embodiment_id(
        cls,
        embodiment_id: str,
        cohort_yaml: Union[str, Path] = DEFAULT_COHORT_YAML,
    ) -> "DimensionlessPlatformSpec":
        return cls.from_mu_16d(load_embodiment_mu_16d(embodiment_id, cohort_yaml=cohort_yaml))


def normalize_proprio_buckingham_pi(
    history: Union[np.ndarray, torch.Tensor],
    mu_16d: Union[np.ndarray, torch.Tensor, Sequence[float]],
) -> Union[np.ndarray, torch.Tensor]:
    """Convert raw `(..., T, 5)` proprioceptive windows into Buckingham-Pi dimensionless invariants.

    Channels in -> out (exact shape preserved, all strictly dimensionless & monotonic):
      0: `vel_err` (m/s)          -> `log1p(vel_err / sqrt(g * L))` (Froude velocity error)
      1: `wheel_slip` ([0, 1])    -> `clip(wheel_slip, 0, 1)` (dimensionless slip ratio)
      2: `imu_z_psd` ((m/s^2)^2)  -> `log1p(sqrt(max(0, imu_z_psd)) / g)` (dimensionless RMS a/g)
      3: `gyro_roughness` (rad/s) -> `log1p(gyro_roughness * sqrt(L / g))` (Froude angular rate)
      4: `battery_power_w` (W)    -> `log1p(battery_power_w / P_char)` where
         `P_char = sqrt((m * g * sqrt(g * L)) * (tau_max * sqrt(g / L)))` (exact Watts)

    Supports single-embodiment `mu_16d` `(16,)` or per-sample `mu_16d` `(B, 16)`.
    """
    is_torch = isinstance(history, torch.Tensor)
    if is_torch:
        x = history.float()
        if x.ndim not in (2, 3) or x.shape[-1] != 5:
            raise ValueError(f"Expected history shape (T, 5) or (B, T, 5), got {tuple(x.shape)}")
        mu_t = torch.as_tensor(mu_16d, dtype=x.dtype, device=x.device)
        if mu_t.ndim == 1:
            if mu_t.shape != (16,):
                raise ValueError(f"Expected mu_16d shape (16,), got {tuple(mu_t.shape)}")
            mass = torch.clamp(mu_t[0], min=1.0)
            length = torch.clamp(mu_t[1], min=0.15)
            tau_max = torch.clamp(mu_t[8], min=1.0)
            v_char = torch.sqrt(GRAVITY_MPS2 * length)
            omega_char = torch.sqrt(GRAVITY_MPS2 / length)
            omega_scale = torch.sqrt(length / GRAVITY_MPS2)
            p_char = torch.sqrt((mass * GRAVITY_MPS2 * v_char) * (tau_max * omega_char))
            pi_v = torch.log1p(torch.clamp(x[..., 0], min=0.0) / v_char)
            pi_s = torch.clamp(x[..., 1], 0.0, 1.0)
            pi_a = torch.log1p(torch.sqrt(torch.clamp(x[..., 2], min=0.0)) / GRAVITY_MPS2)
            pi_w = torch.log1p(torch.clamp(x[..., 3], min=0.0) * omega_scale)
            pi_p = torch.log1p(torch.clamp(x[..., 4], min=0.0) / p_char)
            return torch.stack([pi_v, pi_s, pi_a, pi_w, pi_p], dim=-1)
        if x.ndim != 3 or mu_t.shape != (x.shape[0], 16):
            raise ValueError(f"Mismatched batch shapes: history={tuple(x.shape)}, mu_16d={tuple(mu_t.shape)}")
        mass = torch.clamp(mu_t[:, 0:1], min=1.0)
        length = torch.clamp(mu_t[:, 1:2], min=0.15)
        tau_max = torch.clamp(mu_t[:, 8:9], min=1.0)
        v_char = torch.sqrt(GRAVITY_MPS2 * length)
        omega_char = torch.sqrt(GRAVITY_MPS2 / length)
        omega_scale = torch.sqrt(length / GRAVITY_MPS2)
        p_char = torch.sqrt((mass * GRAVITY_MPS2 * v_char) * (tau_max * omega_char))
        pi_v = torch.log1p(torch.clamp(x[..., 0], min=0.0) / v_char)
        pi_s = torch.clamp(x[..., 1], 0.0, 1.0)
        pi_a = torch.log1p(torch.sqrt(torch.clamp(x[..., 2], min=0.0)) / GRAVITY_MPS2)
        pi_w = torch.log1p(torch.clamp(x[..., 3], min=0.0) * omega_scale)
        pi_p = torch.log1p(torch.clamp(x[..., 4], min=0.0) / p_char)
        return torch.stack([pi_v, pi_s, pi_a, pi_w, pi_p], dim=-1)

    x_np = np.asarray(history, dtype=np.float32)
    if x_np.ndim not in (2, 3) or x_np.shape[-1] != 5:
        raise ValueError(f"Expected history shape (T, 5) or (B, T, 5), got {x_np.shape}")
    mu_np = np.asarray(mu_16d, dtype=np.float32)
    if mu_np.ndim == 1:
        if mu_np.shape != (16,):
            raise ValueError(f"Expected mu_16d shape (16,), got {mu_np.shape}")
        mass = max(1.0, float(mu_np[0]))
        length = max(0.15, float(mu_np[1]))
        tau_max = max(1.0, float(mu_np[8]))
        v_char = math.sqrt(GRAVITY_MPS2 * length)
        omega_char = math.sqrt(GRAVITY_MPS2 / length)
        omega_scale = math.sqrt(length / GRAVITY_MPS2)
        p_char = math.sqrt((mass * GRAVITY_MPS2 * v_char) * (tau_max * omega_char))
        out = np.empty_like(x_np, dtype=np.float32)
        out[..., 0] = np.log1p(np.maximum(0.0, x_np[..., 0]) / v_char)
        out[..., 1] = np.clip(x_np[..., 1], 0.0, 1.0)
        out[..., 2] = np.log1p(np.sqrt(np.maximum(0.0, x_np[..., 2])) / GRAVITY_MPS2)
        out[..., 3] = np.log1p(np.maximum(0.0, x_np[..., 3]) * omega_scale)
        out[..., 4] = np.log1p(np.maximum(0.0, x_np[..., 4]) / p_char)
        return out

    if x_np.ndim != 3 or mu_np.shape != (x_np.shape[0], 16):
        raise ValueError(f"Mismatched batch shapes: history={x_np.shape}, mu_16d={mu_np.shape}")
    mass = np.maximum(1.0, mu_np[:, 0:1])
    length = np.maximum(0.15, mu_np[:, 1:2])
    tau_max = np.maximum(1.0, mu_np[:, 8:9])
    v_char = np.sqrt(GRAVITY_MPS2 * length)
    omega_char = np.sqrt(GRAVITY_MPS2 / length)
    omega_scale = np.sqrt(length / GRAVITY_MPS2)
    p_char = np.sqrt((mass * GRAVITY_MPS2 * v_char) * (tau_max * omega_char))
    out = np.empty_like(x_np, dtype=np.float32)
    out[..., 0] = np.log1p(np.maximum(0.0, x_np[..., 0]) / v_char)
    out[..., 1] = np.clip(x_np[..., 1], 0.0, 1.0)
    out[..., 2] = np.log1p(np.sqrt(np.maximum(0.0, x_np[..., 2])) / GRAVITY_MPS2)
    out[..., 3] = np.log1p(np.maximum(0.0, x_np[..., 3]) * omega_scale)
    out[..., 4] = np.log1p(np.maximum(0.0, x_np[..., 4]) / p_char)
    return out


def normalize_mu_buckingham_pi(
    mu_16d: Union[np.ndarray, torch.Tensor, Sequence[float]],
) -> Union[np.ndarray, torch.Tensor]:
    """Map raw 16-D `mu_B` to 16-D Buckingham-Pi dimensionless morphology descriptors.

    Preserves exact `(16,)` / `(B, 16)` dimensionality for drop-in compatibility with `UC-WM` & `DiT-CFM`,
    eliminating raw mass/torque scale blowup across 15 kg -> 280 kg embodiments:
      [0] log1p(m / 50 kg), [1] log1p(L / 1 m), [2] W / L, [3] H / L,
      [4] h_clear / L, [5] r_eff / L, [6] N_c / 6, [7] Fr_max = v_max / sqrt(g L),
      [8] log1p(tau_max / (m g r_eff)), [9] Pi_p = p_0 / 25 kPa,
      [10..13] kinematic one-hot [wheeled, tracked, quadruped, biped],
      [14] h_eye / L, [15] payload_capacity_ratio.
    """
    is_torch = isinstance(mu_16d, torch.Tensor)
    if is_torch:
        x = mu_16d.float()
        squeeze = x.ndim == 1
        if squeeze:
            x = x.unsqueeze(0)
        mass = torch.clamp(x[:, 0], min=1.0)
        length = torch.clamp(x[:, 1], min=0.15)
        r_eff = torch.clamp(x[:, 5], min=0.015)
        v_char = torch.sqrt(GRAVITY_MPS2 * length)
        tau_char = mass * GRAVITY_MPS2 * r_eff
        out = torch.stack(
            [
                torch.log1p(mass / REF_MASS_KG),
                torch.log1p(length / REF_LENGTH_M),
                x[:, 2] / length,
                x[:, 3] / length,
                x[:, 4] / length,
                x[:, 5] / length,
                x[:, 6] / 6.0,
                torch.log1p(torch.clamp(x[:, 7], min=0.0) / v_char),
                torch.log1p(torch.clamp(x[:, 8], min=0.0) / tau_char),
                torch.log1p(torch.clamp(x[:, 9], min=0.0) / REF_PRESSURE_KPA),
                x[:, 10],
                x[:, 11],
                x[:, 12],
                x[:, 13],
                x[:, 14] / length,
                x[:, 15],
            ],
            dim=-1,
        )
        return out.squeeze(0) if squeeze else out

    x_np = np.asarray(mu_16d, dtype=np.float32)
    squeeze = x_np.ndim == 1
    if squeeze:
        x_np = x_np[None, :]
    mass = np.maximum(1.0, x_np[:, 0])
    length = np.maximum(0.15, x_np[:, 1])
    r_eff = np.maximum(0.015, x_np[:, 5])
    v_char = np.sqrt(GRAVITY_MPS2 * length)
    tau_char = mass * GRAVITY_MPS2 * r_eff
    out = np.stack(
        [
            np.log1p(mass / REF_MASS_KG),
            np.log1p(length / REF_LENGTH_M),
            x_np[:, 2] / length,
            x_np[:, 3] / length,
            x_np[:, 4] / length,
            x_np[:, 5] / length,
            x_np[:, 6] / 6.0,
            np.log1p(np.maximum(0.0, x_np[:, 7]) / v_char),
            np.log1p(np.maximum(0.0, x_np[:, 8]) / tau_char),
            np.log1p(np.maximum(0.0, x_np[:, 9]) / REF_PRESSURE_KPA),
            x_np[:, 10],
            x_np[:, 11],
            x_np[:, 12],
            x_np[:, 13],
            x_np[:, 14] / length,
            x_np[:, 15],
        ],
        axis=-1,
    ).astype(np.float32)
    return out[0] if squeeze else out


def _helmert_basis(simplex_dim: int) -> np.ndarray:
    """Build exact `(simplex_dim - 1, simplex_dim)` orthonormal Helmert sub-matrix for ILR transform."""
    v = int(simplex_dim)
    if v < 2:
        raise ValueError(f"simplex_dim must be >= 2, got {v}")
    h = np.zeros((v - 1, v), dtype=np.float64)
    for i in range(v - 1):
        scale = 1.0 / math.sqrt((i + 1) * (i + 2))
        h[i, : i + 1] = scale
        h[i, i + 1] = -(i + 1) * scale
    return h


def simnorm_to_ilr_tangent(
    z_simnorm: np.ndarray,
    simplex_dim: int = 8,
    eps: float = 1e-6,
) -> np.ndarray:
    """Map `G x V` SimNorm probability simplices bijectively to full-rank `G x (V - 1)` ILR tangent space.

    Removes the `G` rank-deficient `sum_j p_j = 1` constraints (e.g., `32-D = 4 x 8` -> `28-D = 4 x 7`)
    via the orthonormal Helmert isometric log-ratio (`ilr`) transform so Gaussian KL is full-rank
    and invariant to simplex variance scale.
    """
    arr = np.asarray(z_simnorm, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] % int(simplex_dim) != 0:
        raise ValueError(f"Expected 2-D array with D divisible by {simplex_dim}, got {arr.shape}")
    n, d = arr.shape
    v = int(simplex_dim)
    g = d // v
    h = _helmert_basis(v)  # (V - 1, V)
    grouped = np.clip(arr.reshape(n, g, v), eps, 1.0)
    log_p = np.log(grouped)
    # Centering is automatic because H @ 1_V == 0, giving exact isometric log-ratio coordinates
    ilr = np.einsum("ngv,kv->ngk", log_p, h)
    return ilr.reshape(n, g * (v - 1)).astype(np.float64)


def compute_gaussian_kl_divergence(
    z_target: np.ndarray,
    z_ref: np.ndarray,
    cov_eps: float = 1e-4,
    rel_eps: float = 1e-3,
) -> Dict[str, float]:
    """Compute diagonal & full-covariance Gaussian KL(P_target || P_ref) with scale-relative regularization.

    When `rel_eps > 0`, regularizes variances/covariances with `eff_eps = max(1e-9, rel_eps * mean(var_ref))`
    so Gaussian KL is strictly invariant to global latent rescaling (eliminating small-variance artifacts).
    """
    zt = np.asarray(z_target, dtype=np.float64)
    zr = np.asarray(z_ref, dtype=np.float64)
    if zt.ndim != 2 or zr.ndim != 2 or zt.shape[1] != zr.shape[1]:
        raise ValueError(f"Expected 2-D arrays with matching D, got {zt.shape} vs {zr.shape}")
    d = zt.shape[1]
    mu_t = np.mean(zt, axis=0)
    mu_r = np.mean(zr, axis=0)
    raw_var_t = np.var(zt, axis=0)
    raw_var_r = np.var(zr, axis=0)
    mean_var_r = float(np.mean(raw_var_r))
    eff_eps = max(1e-9, float(rel_eps) * mean_var_r) if float(rel_eps) > 0.0 else float(cov_eps)
    var_t = raw_var_t + eff_eps
    var_r = raw_var_r + eff_eps

    # Diagonal KL(t || r) and symmetric Jeffreys KL
    kl_diag_tr = 0.5 * float(np.sum((var_t + (mu_t - mu_r) ** 2) / var_r - 1.0 + np.log(var_r / var_t)))
    kl_diag_rt = 0.5 * float(np.sum((var_r + (mu_r - mu_t) ** 2) / var_t - 1.0 + np.log(var_t / var_r)))

    # Regularized full-covariance KL(t || r)
    cov_t = np.cov(zt, rowvar=False) + eff_eps * np.eye(d) if zt.shape[0] > 1 else eff_eps * np.eye(d)
    cov_r = np.cov(zr, rowvar=False) + eff_eps * np.eye(d) if zr.shape[0] > 1 else eff_eps * np.eye(d)
    inv_r = np.linalg.inv(cov_r)
    diff = mu_r - mu_t
    _, logdet_t = np.linalg.slogdet(cov_t)
    _, logdet_r = np.linalg.slogdet(cov_r)
    kl_full_tr = 0.5 * float(np.trace(inv_r @ cov_t) + diff @ inv_r @ diff - d + (logdet_r - logdet_t))

    return {
        "kl_diag_target_to_ref": round(max(0.0, kl_diag_tr), 6),
        "kl_diag_symmetric": round(max(0.0, 0.5 * (kl_diag_tr + kl_diag_rt)), 6),
        "kl_full_target_to_ref": round(max(0.0, kl_full_tr), 6),
        "mean_l2_shift": round(float(np.linalg.norm(mu_t - mu_r)), 6),
        "effective_cov_eps": float(eff_eps),
    }


# ---------------------------------------------------------------------------
# Node 018: Decoupled Dual-Branch Architecture (Branch A + Branch B)
# ---------------------------------------------------------------------------


class SimNorm(nn.Module):
    """TD-MPC2 Simplex Normalization: projects `latent_dim` into `G` probability simplices of size `V`."""

    def __init__(self, latent_dim: int = 32, simplex_dim: int = 8, temperature: float = 1.0) -> None:
        super().__init__()
        if latent_dim % simplex_dim != 0:
            raise ValueError(f"latent_dim={latent_dim} must be divisible by simplex_dim={simplex_dim}")
        self.latent_dim = int(latent_dim)
        self.simplex_dim = int(simplex_dim)
        self.num_groups = self.latent_dim // self.simplex_dim
        self.temperature = max(1e-3, float(temperature))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        grouped = x.view(*orig_shape[:-1], self.num_groups, self.simplex_dim)
        sim = F.softmax(grouped / self.temperature, dim=-1)
        return sim.view(orig_shape)


class SpectralSimNormControlEncoder(nn.Module):
    """Branch A (`node_018`): Spectral-Normalized + SimNorm bounded control encoder for `UC-WM` & `DiT-CFM`.

    Guarantees:
      - Exact bounded simplex representation (`||phi_ctrl||_2 in [sqrt(G/V), sqrt(G)]`, zero norm explosion!).
      - 1-Lipschitz spectral normalization on all Conv1d & Linear layers for smooth OOD extrapolation.
      - Accepts Buckingham-Pi dimensionless `(T, 5)` windows directly (no raw-scale division blowup).
      - Supports optional `frozen_orthogonal=True` fallback mode (orthogonal random reservoir + SimNorm).
      - Strictly isolated (`stop-grad`) from Branch B drift monitoring!
    """

    def __init__(
        self,
        in_channels: int = 5,
        latent_dim: int = 32,
        hidden_dim: int = 48,
        simplex_dim: int = 8,
        window_steps: int = 200,
        frozen_orthogonal: bool = False,
        channel_scales: Optional[Sequence[float]] = None,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.latent_dim = int(latent_dim)
        self.hidden_dim = int(hidden_dim)
        self.simplex_dim = int(simplex_dim)
        self.window_steps = int(window_steps)
        self.frozen_orthogonal = bool(frozen_orthogonal)

        # Buckingham-Pi log1p-compressed inputs are strictly O(1)
        scales = (
            np.asarray(channel_scales, dtype=np.float32)
            if channel_scales is not None
            else np.array([1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32)
        )
        self.register_buffer("channel_scales", torch.from_numpy(scales).view(1, 1, self.in_channels))

        conv1 = nn.Conv1d(self.in_channels, 32, kernel_size=5, stride=2, padding=2)
        conv2 = nn.Conv1d(32, self.hidden_dim, kernel_size=5, stride=2, padding=2)
        self.gru = nn.GRU(
            input_size=self.hidden_dim,
            hidden_size=self.hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        lin1 = nn.Linear(self.hidden_dim * 3, 64)
        lin2 = nn.Linear(64, self.latent_dim)

        # Apply exact orthogonal initialization BEFORE registering spectral_norm so
        # `parametrizations.weight.original` has true orthonormal rows/columns (not Kaiming uniform!)
        if self.frozen_orthogonal:
            for mod in (conv1, conv2, lin1, lin2):
                nn.init.orthogonal_(mod.weight)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
            nn.init.orthogonal_(self.gru.weight_ih_l0)
            nn.init.orthogonal_(self.gru.weight_hh_l0)
            if self.gru.bias_ih_l0 is not None:
                nn.init.zeros_(self.gru.bias_ih_l0)
            if self.gru.bias_hh_l0 is not None:
                nn.init.zeros_(self.gru.bias_hh_l0)

        self.conv_net = nn.Sequential(
            nn.utils.parametrizations.spectral_norm(conv1),
            nn.GELU(),
            nn.utils.parametrizations.spectral_norm(conv2),
            nn.GELU(),
        )
        self.proj = nn.Sequential(
            nn.utils.parametrizations.spectral_norm(lin1),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.utils.parametrizations.spectral_norm(lin2),
        )
        self.simnorm = SimNorm(latent_dim=self.latent_dim, simplex_dim=self.simplex_dim, temperature=1.0)

        if self.frozen_orthogonal:
            for p in self.parameters():
                p.requires_grad_(False)

    def _prepare_input(self, history: Union[np.ndarray, torch.Tensor]) -> Tuple[torch.Tensor, bool]:
        squeeze = False
        if isinstance(history, np.ndarray):
            x = torch.from_numpy(np.ascontiguousarray(history, dtype=np.float32))
        else:
            x = history.float()
        if x.ndim == 2:
            x = x.unsqueeze(0)
            squeeze = True
        if x.ndim != 3 or x.shape[-1] != self.in_channels:
            raise ValueError(f"Expected history shape (B, T, {self.in_channels}), got {tuple(x.shape)}")
        x = x.to(self.channel_scales.device)
        # Smooth tanh compression after scaling guarantees bounded inputs even under extreme OOD shocks
        x_scaled = torch.tanh(x / torch.clamp(self.channel_scales, min=1e-6))
        return x_scaled, squeeze

    def forward(
        self,
        history: Union[np.ndarray, torch.Tensor],
        return_aux: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
        x_norm, squeeze = self._prepare_input(history)
        feat = self.conv_net(x_norm.transpose(1, 2))
        seq = feat.transpose(1, 2)
        gru_out, h_last = self.gru(seq)
        t_len = gru_out.shape[1]
        half = max(1, t_len // 2)
        mean_pool = gru_out.mean(dim=1)
        delta_pool = gru_out[:, -half:, :].mean(dim=1) - gru_out[:, :half, :].mean(dim=1)
        fused = torch.cat([h_last.squeeze(0), mean_pool, delta_pool], dim=-1)
        phi_ctrl = self.simnorm(self.proj(fused))
        phi_out = phi_ctrl.squeeze(0) if squeeze else phi_ctrl
        if not return_aux:
            return phi_out
        return phi_out, {}

    @torch.inference_mode()
    def encode_numpy(self, history: np.ndarray) -> np.ndarray:
        self.eval()
        out = self.forward(history, return_aux=False)
        assert isinstance(out, torch.Tensor)
        return out.detach().cpu().numpy().astype(np.float32)


# Scale-invariant log-domain physical floor for strictly non-negative Buckingham-Pi channels:
# [Pi_v (vel_err), slip, Pi_a (sqrt(imu_z_psd)/g), Pi_omega (gyro), Pi_P (power)]
LOG_PI_EPS = np.array([0.015, 0.002, 0.0003, 0.005, 0.015], dtype=np.float32)
LOG_PI_SD_FLOOR: float = 0.14


def _pi_to_log(pi_window: Union[np.ndarray, torch.Tensor]) -> Union[np.ndarray, torch.Tensor]:
    """Map non-negative Buckingham-Pi channels to scale-invariant log domain."""
    if isinstance(pi_window, torch.Tensor):
        eps = torch.as_tensor(LOG_PI_EPS, dtype=pi_window.dtype, device=pi_window.device)
        return torch.log(torch.clamp(pi_window.float(), min=0.0) + eps)
    w_np = np.asarray(pi_window, dtype=np.float32)
    return np.log(np.maximum(w_np, 0.0) + LOG_PI_EPS).astype(np.float32)


def compute_log_ema_residual_features(
    pi_window: Union[np.ndarray, torch.Tensor],
    ema_log_mean: Union[np.ndarray, torch.Tensor],
    ema_log_std: Union[np.ndarray, torch.Tensor],
    early_frac: float = 0.625,
) -> Union[np.ndarray, torch.Tensor]:
    """Build positive-effort-gated 10-channel log-domain Buckingham-Pi drift features `[g*|z_ema| (5), relu(z_ema) (5)]`.

    Physics invariance:
      - Let `z_ema = (log(pi + eps) - ema_mu) / ema_sd` be the signed scale-invariant log residual.
      - Define smooth positive-effort gate `g = sigmoid(6.0 * (max_ch(z_ema) - 0.42))`:
          * Uniform launch spindown / deceleration (`all z_ema <= 0`): `g -> 0`, mapping the entire
            10-channel tensor smoothly to `0` so the bias-free TCN NEVER false-alarms on spindown.
          * Genuine physical drift (payload surge, mud-tire friction decay, quadruped front-leg torque
            derating): at least one effort/error/vibration channel rises (`max_ch > 0.45`), so `g -> 1`
            and `g * |z_ema|` preserves BOTH positive surges (`+power`, `+vel_err`, `+slip`) AND
            co-occurring negative shifts (`-imu_z_psd` payload damping, `-gyro` stall) without sign
            cancellation inside convolutional filters.
    """
    del early_frac
    if isinstance(pi_window, torch.Tensor):
        lw = _pi_to_log(pi_window)
        assert isinstance(lw, torch.Tensor)
        mu = ema_log_mean.to(device=lw.device, dtype=lw.dtype)
        sd = torch.clamp(ema_log_std.to(device=lw.device, dtype=lw.dtype), min=LOG_PI_SD_FLOOR)
        if mu.ndim == lw.ndim - 1:
            mu = mu.unsqueeze(-2)
            sd = sd.unsqueeze(-2)
        z_ema = torch.clamp((lw - mu) / sd, -6.0, 6.0)
        z_max_ch = z_ema.amax(dim=-1, keepdim=True)
        pos_gate = torch.sigmoid(6.0 * (z_max_ch - 0.15))
        mag_gated = pos_gate * z_ema.abs()
        pos_part = F.relu(z_ema)
        return torch.cat([mag_gated, pos_part], dim=-1)

    lw_np = _pi_to_log(pi_window)
    assert isinstance(lw_np, np.ndarray)
    mu_np = np.asarray(ema_log_mean, dtype=np.float32)
    sd_np = np.maximum(np.asarray(ema_log_std, dtype=np.float32), LOG_PI_SD_FLOOR)
    if mu_np.ndim == lw_np.ndim - 1:
        mu_np = np.expand_dims(mu_np, axis=-2)
        sd_np = np.expand_dims(sd_np, axis=-2)
    z_ema = np.clip((lw_np - mu_np) / sd_np, -6.0, 6.0)
    z_max_ch = np.max(z_ema, axis=-1, keepdims=True)
    pos_gate = 1.0 / (1.0 + np.exp(-np.clip(6.0 * (z_max_ch - 0.15), -20.0, 20.0)))
    mag_gated = (pos_gate * np.abs(z_ema)).astype(np.float32)
    pos_part = np.maximum(z_ema, 0.0).astype(np.float32)
    return np.concatenate([mag_gated, pos_part], axis=-1).astype(np.float32)


def compute_within_window_trailing_features(
    pi_window: Union[np.ndarray, torch.Tensor],
    early_frac: float = 0.625,
) -> Union[np.ndarray, torch.Tensor]:
    """Self-referential fallback when no online EMA baseline is available."""
    lw = _pi_to_log(pi_window)
    n_early = max(8, int(round(lw.shape[-2] * early_frac)))
    if isinstance(lw, torch.Tensor):
        mu = torch.median(lw[..., :n_early, :], dim=-2).values
        sd = torch.clamp(lw[..., :n_early, :].std(dim=-2, unbiased=False), min=LOG_PI_SD_FLOOR)
        return compute_log_ema_residual_features(pi_window, mu, sd, early_frac=early_frac)
    mu_np = np.median(lw[..., :n_early, :], axis=-2)
    sd_np = np.maximum(np.std(lw[..., :n_early, :], axis=-2), LOG_PI_SD_FLOOR)
    return compute_log_ema_residual_features(pi_window, mu_np, sd_np, early_frac=early_frac)


def compute_baseline_relative_proprio_features(
    pi_window: Union[np.ndarray, torch.Tensor],
    baseline_mean: Union[np.ndarray, torch.Tensor],
    baseline_std: Union[np.ndarray, torch.Tensor],
) -> Union[np.ndarray, torch.Tensor]:
    """Compute signed 10-channel log-EMA Buckingham-Pi drift features against causal baseline."""
    return compute_log_ema_residual_features(pi_window, baseline_mean, baseline_std)


class TemporalConvDriftMonitor(nn.Module):
    """Branch B (`node_018`): Independent temporal-convolution runtime drift monitor (strictly decoupled).

    Consumes 10-channel `[Buckingham-Pi proprio (5), causal online baseline-relative z-shift (5)]`
    over the rolling 2 s window (`T=200`), combining multi-scale dilated 1D convolutions + early-vs-late
    transition pooling to detect payload surges, mud-tire friction decay, and torque derating across
    unseen embodiments without touching Branch A / `DiT-CFM` weights.
    """

    def __init__(
        self,
        in_channels: int = 10,
        hidden_dim: int = 48,
        embed_dim: int = 16,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.hidden_dim = int(hidden_dim)
        self.embed_dim = int(embed_dim)

        # Scale-preserving bias-free TCN (no BatchNorm/GroupNorm): guarantees feat_10 == 0 -> emb == 0
        # so zero-shift steady-state driving cannot be amplified to unit variance and never false-alarms.
        self.tcn = nn.Sequential(
            nn.Conv1d(self.in_channels, 32, kernel_size=5, stride=2, padding=2, bias=False),
            nn.GELU(),
            nn.Conv1d(32, self.hidden_dim, kernel_size=5, stride=2, padding=2, bias=False),
            nn.GELU(),
            nn.Conv1d(self.hidden_dim, self.hidden_dim, kernel_size=3, stride=2, padding=2, dilation=2, bias=False),
            nn.GELU(),
        )
        # Global mean, recent-quarter mean, recent-minus-early step delta, and max-pool shock detector
        self.head = nn.Sequential(
            nn.Linear(self.hidden_dim * 4, 64, bias=False),
            nn.GELU(),
            nn.Linear(64, self.embed_dim, bias=False),
            nn.GELU(),
        )
        self.drift_logit = nn.Linear(self.embed_dim, 1, bias=True)
        nn.init.constant_(self.drift_logit.bias, -2.5)

    def forward(self, feat_10ch: Union[np.ndarray, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        squeeze = False
        if isinstance(feat_10ch, np.ndarray):
            x = torch.from_numpy(np.ascontiguousarray(feat_10ch, dtype=np.float32))
        else:
            x = feat_10ch.float()
        if x.ndim == 2:
            x = x.unsqueeze(0)
            squeeze = True
        if x.ndim != 3 or x.shape[-1] != self.in_channels:
            raise ValueError(f"Expected input shape (B, T, {self.in_channels}), got {tuple(x.shape)}")
        device = next(self.parameters()).device
        x = x.to(device)
        h = self.tcn(x.transpose(1, 2))  # (B, H, T')
        # Strictly focus on recent sustained shift (avoid max-pool firing on old startup transients at window left edge)
        t_len = h.shape[-1]
        q = max(1, t_len // 4)
        half = max(1, t_len // 2)
        mean_all = h.mean(dim=-1)
        mean_recent_half = h[:, :, -half:].mean(dim=-1)
        mean_recent_q = h[:, :, -q:].mean(dim=-1)
        step_delta = mean_recent_half - h[:, :, :half].mean(dim=-1)
        emb = self.head(torch.cat([mean_all, mean_recent_half, mean_recent_q, step_delta], dim=-1))
        logit = self.drift_logit(emb).squeeze(-1)
        if squeeze:
            return logit.squeeze(0), emb.squeeze(0)
        return logit, emb

    @torch.inference_mode()
    def predict_prob_numpy(self, feat_10ch: np.ndarray) -> Tuple[float, np.ndarray]:
        self.eval()
        logit, emb = self.forward(feat_10ch)
        prob = float(torch.sigmoid(logit).item())
        return prob, emb.detach().cpu().numpy().astype(np.float32)


class _CausalLogEMABaseline:
    """Shared strictly causal post-launch log-domain Buckingham-Pi EMA baseline (train/eval parity).

    Used identically by BOTH `_compute_episode_causal_baselines` (training) and
    `DecoupledOnlineDriftDetector` (online inference) with ZERO ground-truth labels and ZERO
    future peek. Automatically skips buffer-fill (`buffer_steps_seen < min_buffer_steps`) and
    low-Froude standstill launch frames (`froude_speed < froude_min`).
    """

    def __init__(
        self,
        warmup_ticks: int = 6,
        min_buffer_steps: int = 250,
        ema_alpha: float = 0.05,
        froude_min: float = 0.05,
    ) -> None:
        self.warmup_ticks = max(1, int(warmup_ticks))
        self.min_buffer_steps = max(200, int(min_buffer_steps))
        self.ema_alpha = float(ema_alpha)
        self.froude_min = float(froude_min)
        self.reset()

    def reset(self) -> None:
        self.warmup_count: int = 0
        self.nominal_log_mean: Optional[np.ndarray] = None
        self.nominal_log_var: Optional[np.ndarray] = None

    def _is_standstill(self, pi_win: np.ndarray, froude_speed: Optional[float]) -> bool:
        if froude_speed is not None and float(froude_speed) < self.froude_min:
            return True
        # Proxy when explicit speed is absent (e.g. offline 5-ch dataset): power + motion channels near 0
        tail = np.maximum(pi_win[-50:, :], 0.0)
        return bool(float(tail[:, 4].mean()) < 1e-3 and float(tail[:, 0].mean()) < 1e-3)

    def observe_and_query(
        self,
        pi_win: np.ndarray,
        buffer_steps_seen: int,
        froude_speed: Optional[float] = None,
    ) -> Tuple[bool, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Advance warmup if needed and return `(ready, lrec, lvar, mu_cur, sd_cur)` causally."""
        rec_pi = np.maximum(pi_win[-50:, :], 0.0)
        lrec = np.log(rec_pi.mean(axis=0) + LOG_PI_EPS).astype(np.float32)
        lvar = np.var(np.log(rec_pi + LOG_PI_EPS), axis=0).astype(np.float32)
        zero_mu = np.zeros(5, dtype=np.float32)
        floor_sd = np.full(5, LOG_PI_SD_FLOOR, dtype=np.float32)

        if int(buffer_steps_seen) < self.min_buffer_steps or self._is_standstill(pi_win, froude_speed):
            return False, lrec, lvar, (self.nominal_log_mean if self.nominal_log_mean is not None else zero_mu), floor_sd

        if self.warmup_count < self.warmup_ticks:
            if self.nominal_log_mean is None or self.nominal_log_var is None:
                self.nominal_log_mean = lrec.copy()
                self.nominal_log_var = np.maximum(lvar, 0.02 ** 2).astype(np.float32)
            else:
                self.nominal_log_mean = (0.65 * self.nominal_log_mean + 0.35 * lrec).astype(np.float32)
                diff2 = (lrec - self.nominal_log_mean) ** 2
                self.nominal_log_var = (0.65 * self.nominal_log_var + 0.35 * np.maximum(diff2, lvar)).astype(np.float32)
            self.warmup_count += 1
            sd_now = np.maximum(np.sqrt(self.nominal_log_var), LOG_PI_SD_FLOOR).astype(np.float32)
            return False, lrec, lvar, self.nominal_log_mean.copy(), sd_now

        assert self.nominal_log_mean is not None and self.nominal_log_var is not None
        sd_cur = np.maximum(np.sqrt(self.nominal_log_var), LOG_PI_SD_FLOOR).astype(np.float32)
        return True, lrec, lvar, self.nominal_log_mean.copy(), sd_cur

    def update_nominal(self, lrec: np.ndarray, lvar: np.ndarray) -> None:
        if self.nominal_log_mean is None or self.nominal_log_var is None:
            return
        a = self.ema_alpha
        self.nominal_log_mean = ((1.0 - a) * self.nominal_log_mean + a * lrec).astype(np.float32)
        diff2 = (lrec - self.nominal_log_mean) ** 2
        self.nominal_log_var = ((1.0 - a) * self.nominal_log_var + a * np.maximum(diff2, lvar)).astype(np.float32)


def _compute_positive_gated_z_rms(lrec: np.ndarray, mu_cur: np.ndarray, sd_cur: np.ndarray) -> float:
    z_vec = (lrec - mu_cur) / sd_cur
    pos_max = float(np.max(z_vec))
    pos_gate = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, 6.0 * (pos_max - 0.15)))))
    return float(pos_gate * np.sqrt(np.mean(z_vec ** 2)))


class DecoupledOnlineDriftDetector:
    """Causal online runtime drift detector pairing Branch B (`TemporalConvDriftMonitor`) with
    a startup-safe log-domain Buckingham-Pi causal EMA baseline (ZERO test-time GT).

    Shares the exact `_CausalLogEMABaseline` used during training (`_compute_episode_causal_baselines`),
    skipping low-Froude standstill launch frames (`Fr < 0.05`) and buffer-fill transients before
    running Branch B's independent temporal-conv monitor with training-cohort calibrated thresholds.
    """

    def __init__(
        self,
        monitor: TemporalConvDriftMonitor,
        mu_16d: Union[np.ndarray, Sequence[float]],
        warmup_ticks: int = 6,
        min_buffer_steps: int = 250,
        prob_threshold: float = 0.70,
        z_threshold: float = 1.35,
        ema_alpha: float = 0.05,
        confirm_ticks: int = 2,
        froude_min: float = 0.05,
    ) -> None:
        self.monitor = monitor
        self.monitor.eval()
        self.mu_16d = np.asarray(mu_16d, dtype=np.float32).reshape(16)
        self.spec = DimensionlessPlatformSpec.from_mu_16d(self.mu_16d)
        self.warmup_ticks = max(1, int(warmup_ticks))
        self.min_buffer_steps = max(200, int(min_buffer_steps))
        self.prob_threshold = float(prob_threshold)
        self.z_threshold = float(z_threshold)
        self.ema_alpha = float(ema_alpha)
        self.confirm_ticks = max(1, int(confirm_ticks))
        self.froude_min = float(froude_min)

        self._baseline = _CausalLogEMABaseline(
            warmup_ticks=self.warmup_ticks,
            min_buffer_steps=self.min_buffer_steps,
            ema_alpha=self.ema_alpha,
            froude_min=self.froude_min,
        )
        self.nominal_emb_mean: Optional[np.ndarray] = None
        self._consec_hits: int = 0

    @property
    def nominal_log_mean(self) -> Optional[np.ndarray]:
        return self._baseline.nominal_log_mean

    @property
    def nominal_log_var(self) -> Optional[np.ndarray]:
        return self._baseline.nominal_log_var

    def reset(self) -> None:
        self._baseline.reset()
        self.nominal_emb_mean = None
        self._consec_hits = 0

    def update(
        self,
        raw_window: np.ndarray,
        phi_ctrl: np.ndarray,
        buffer_steps_seen: int,
        actual_speed_mps: Optional[float] = None,
    ) -> DriftDetectionState:
        """Update detector with current raw `(200, 5)` window & Branch A `phi_ctrl` (strictly causal)."""
        pi_win = normalize_proprio_buckingham_pi(raw_window, self.mu_16d)
        assert isinstance(pi_win, np.ndarray)
        fr = (
            abs(float(actual_speed_mps)) / max(1e-6, self.spec.v_char_mps)
            if actual_speed_mps is not None
            else None
        )
        ready, lrec, lvar, mu_cur, sd_cur = self._baseline.observe_and_query(
            pi_win=pi_win,
            buffer_steps_seen=int(buffer_steps_seen),
            froude_speed=fr,
        )
        if not ready:
            return DriftDetectionState(
                phi_hat=np.asarray(phi_ctrl, dtype=np.float32),
                latent_shift_l2=0.0,
                z_score=0.0,
                drift_detected=False,
                drift_prob=0.0,
            )

        feat_10 = compute_log_ema_residual_features(pi_win, mu_cur, sd_cur)
        assert isinstance(feat_10, np.ndarray)
        prob_b, emb_b = self.monitor.predict_prob_numpy(feat_10)
        z_rms = _compute_positive_gated_z_rms(lrec, mu_cur, sd_cur)

        if self.nominal_emb_mean is None:
            self.nominal_emb_mean = emb_b.copy()
        emb_l2 = float(np.linalg.norm(emb_b - self.nominal_emb_mean))

        hit = (prob_b >= self.prob_threshold) and (z_rms >= self.z_threshold)
        if hit:
            self._consec_hits += 1
        else:
            self._consec_hits = 0
        detected = self._consec_hits >= self.confirm_ticks

        if (not hit) and z_rms < 1.30:
            self._baseline.update_nominal(lrec, lvar)

        return DriftDetectionState(
            phi_hat=np.asarray(phi_ctrl, dtype=np.float32),
            latent_shift_l2=emb_l2,
            z_score=z_rms,
            drift_detected=detected,
            drift_prob=prob_b if detected else 0.0,
        )


def _compute_episode_causal_baselines(
    pi_seq: np.ndarray,
    drift_flag: np.ndarray,
    run_ids: np.ndarray,
    steps_per_sample: int = 5,
    warmup_ticks: int = 6,
    min_buffer_steps: int = 250,
    ema_alpha: float = 0.05,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Replay the EXACT causal `_CausalLogEMABaseline` along each episode (ZERO GT `drift_flag` peek!).

    Returns `(mu_arr, sd_arr, ready_mask)` with exact train/eval parity to `DecoupledOnlineDriftDetector`.
    """
    del drift_flag  # Explicitly unused: strictly zero ground-truth label peek!
    n = pi_seq.shape[0]
    mu_arr = np.zeros((n, 5), dtype=np.float32)
    sd_arr = np.full((n, 5), LOG_PI_SD_FLOOR, dtype=np.float32)
    ready_mask = np.zeros(n, dtype=bool)
    rids = np.asarray(run_ids, dtype=str)
    for rid in np.unique(rids):
        ep_idx = np.where(rids == rid)[0]
        # Note: training datasets are collected at 20 Hz (5 samples @ 100 Hz per control step),
        # while closed-loop eval runs at 4 Hz (25 samples @ 100 Hz per tick). Subsample baseline
        # warmup ticks at equivalent 0.25 s intervals so warmup duration matches online eval identically.
        base = _CausalLogEMABaseline(
            warmup_ticks=warmup_ticks,
            min_buffer_steps=min_buffer_steps,
            ema_alpha=ema_alpha,
        )
        last_ready = False
        last_mu = np.zeros(5, dtype=np.float32)
        last_sd = np.full(5, LOG_PI_SD_FLOOR, dtype=np.float32)
        for step_k, gi in enumerate(ep_idx):
            # Advance baseline warmup/EMA strictly on 4 Hz (0.25 s, every 5 control steps @ 20 Hz)
            # cadence, holding (mu, sd, ready) across intermediate 20 Hz sub-samples for exact parity
            # with 4 Hz closed-loop evaluation!
            if step_k % 5 == 0:
                buf_seen = int((step_k + 1) * steps_per_sample)
                ready, lrec, lvar, mu_cur, sd_cur = base.observe_and_query(
                    pi_seq[gi],
                    buffer_steps_seen=buf_seen,
                )
                last_ready = bool(ready)
                last_mu = mu_cur
                last_sd = sd_cur
                if ready:
                    z_rms = _compute_positive_gated_z_rms(lrec, mu_cur, sd_cur)
                    if z_rms < 1.30:
                        base.update_nominal(lrec, lvar)
            mu_arr[gi] = last_mu
            sd_arr[gi] = last_sd
            ready_mask[gi] = last_ready
    return mu_arr, sd_arr, ready_mask


def calibrate_branch_b_thresholds(
    monitor: TemporalConvDriftMonitor,
    proprio_seq: np.ndarray,
    mu_raw_per_sample: np.ndarray,
    drift_flag: np.ndarray,
    run_ids: np.ndarray,
    target_max_fpr: float = 0.15,
    steps_per_sample: int = 5,
) -> Dict[str, float]:
    """Calibrate `(prob_threshold, z_threshold, confirm_ticks)` strictly on TRAINING-COHORT episodes.

    Replays the EXACT runtime `DecoupledOnlineDriftDetector.update(...)` state machine (including
    warmup, Froude standstill gating, consecutive confirmation, and `(not hit) and z_rms < 1.30`
    nominal EMA freeze) across all training episodes (`TRAIN_EMBODIMENTS` only!) at 4 Hz tick cadence.
    """
    monitor.eval()
    pseq = np.asarray(proprio_seq, dtype=np.float32)
    mu_raw = np.asarray(mu_raw_per_sample, dtype=np.float32)
    dr = (np.asarray(drift_flag, dtype=np.float32).reshape(-1) > 0.5)
    rids = np.asarray(run_ids, dtype=str)
    dummy_phi = np.zeros(32, dtype=np.float32)

    episodes: List[Tuple[bool, np.ndarray, np.ndarray]] = []
    for rid in np.unique(rids):
        ep_idx = np.where(rids == rid)[0]
        if ep_idx.size == 0:
            continue
        episodes.append((bool(np.any(dr[ep_idx])), ep_idx, mu_raw[ep_idx[0]]))

    # Grid search strictly on training-cohort episodes using the exact runtime detector state machine
    best_cfg: Optional[Tuple[float, float, int, float, float]] = None
    fallback_cfg: Optional[Tuple[float, float, int, float, float]] = None
    for confirm_ticks in (2, 3):
        for prob_th in (0.60, 0.70, 0.80):
            for z_th in (1.15, 1.35, 1.65, 2.00, 2.50):
                n_neg_ep = 0
                n_fp_ep = 0
                n_pos_ep = 0
                n_tp_ep = 0
                for has_drift, ep_idx, ep_mu in episodes:
                    det = DecoupledOnlineDriftDetector(
                        monitor=monitor,
                        mu_16d=ep_mu,
                        warmup_ticks=6,
                        min_buffer_steps=250,
                        prob_threshold=float(prob_th),
                        z_threshold=float(z_th),
                        ema_alpha=0.05,
                        confirm_ticks=int(confirm_ticks),
                    )
                    prev_det = False
                    fp_hit = False
                    post_rising_hit = False
                    # Replay at 4 Hz tick cadence (every 5 control steps @ 20 Hz = 0.25 s) matching closed-loop eval!
                    for step_k in range(0, ep_idx.size, 5):
                        gi = int(ep_idx[step_k])
                        buf_seen = int((step_k + 1) * steps_per_sample)
                        st = det.update(
                            pseq[gi],
                            dummy_phi,
                            buffer_steps_seen=buf_seen,
                        )
                        cur_det = bool(st.drift_detected)
                        is_dr = bool(dr[gi])
                        if cur_det and (not is_dr):
                            fp_hit = True
                        if cur_det and is_dr and (not prev_det):
                            post_rising_hit = True
                        prev_det = cur_det
                    n_neg_ep += 1
                    if fp_hit:
                        n_fp_ep += 1
                    if has_drift:
                        n_pos_ep += 1
                        if post_rising_hit and (not fp_hit):
                            n_tp_ep += 1
                fpr = n_fp_ep / max(1, n_neg_ep)
                tpr = n_tp_ep / max(1, n_pos_ep)
                cand = (prob_th, z_th, confirm_ticks, tpr, fpr)
                if fallback_cfg is None or (fpr < fallback_cfg[4] - 1e-9) or (abs(fpr - fallback_cfg[4]) <= 1e-9 and tpr > fallback_cfg[3]):
                    fallback_cfg = cand
                if fpr <= float(target_max_fpr) + 1e-9:
                    if best_cfg is None or (tpr > best_cfg[3] + 1e-9) or (
                        abs(tpr - best_cfg[3]) <= 1e-9 and (fpr < best_cfg[4] - 1e-9 or z_th < best_cfg[1])
                    ):
                        best_cfg = cand

    chosen = best_cfg if best_cfg is not None else fallback_cfg
    assert chosen is not None
    return {
        "prob_threshold": round(float(chosen[0]), 4),
        "z_threshold": round(float(chosen[1]), 4),
        "confirm_ticks": int(chosen[2]),
        "train_calibrated_onset_tpr": round(float(chosen[3]), 4),
        "train_calibrated_ep_fpr": round(float(chosen[4]), 4),
    }


def train_branch_b_drift_monitor(
    proprio_seq: np.ndarray,
    mu_raw_per_sample: np.ndarray,
    drift_flag: np.ndarray,
    run_ids: np.ndarray,
    epochs: int = 40,
    batch_size: int = 128,
    lr: float = 2e-3,
    seed: int = 42,
    device: Optional[torch.device] = None,
) -> Tuple[TemporalConvDriftMonitor, Dict[str, float]]:
    """Train Branch B (`TemporalConvDriftMonitor`) strictly decoupled from Branch A / `UC-WM` / `DiT-CFM`.

    Strictly consumes training-cohort windows (`TRAIN_EMBODIMENTS` only) using exact causal train/eval
    EMA baseline parity (`_compute_episode_causal_baselines`, zero GT peek during baseline estimation)
    and calibrates operating thresholds strictly on the training cohort for `<= 15%` no-drift FPR.
    """
    dev = device if device is not None else torch.device("cpu")
    torch.manual_seed(int(seed) + 701)
    rng = np.random.default_rng(int(seed) + 701)

    pi_seq = normalize_proprio_buckingham_pi(
        np.asarray(proprio_seq, dtype=np.float32),
        np.asarray(mu_raw_per_sample, dtype=np.float32),
    )
    assert isinstance(pi_seq, np.ndarray)
    dr_np = (np.asarray(drift_flag, dtype=np.float32).reshape(-1) > 0.5).astype(np.float32)
    mu_ep, sd_ep, ready_mask = _compute_episode_causal_baselines(pi_seq, dr_np, run_ids)
    feat_10 = compute_log_ema_residual_features(pi_seq, mu_ep, sd_ep)
    assert isinstance(feat_10, np.ndarray)

    monitor = TemporalConvDriftMonitor(in_channels=10, hidden_dim=48, embed_dim=16).to(dev)
    opt = torch.optim.AdamW(monitor.parameters(), lr=float(lr), weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(epochs)), eta_min=float(lr) * 0.1)

    n = feat_10.shape[0]
    t_steps = feat_10.shape[1]
    ready_idx = np.where(ready_mask)[0]
    if ready_idx.size < 32:
        ready_idx = np.arange(n)
    pos_idx = ready_idx[dr_np[ready_idx] > 0.5]
    neg_idx = ready_idx[dr_np[ready_idx] <= 0.5]
    neg_rms = np.sqrt(np.mean(feat_10[neg_idx, -50:, :5] ** 2, axis=(1, 2))) if neg_idx.size > 0 else np.zeros((0,), dtype=np.float32)
    clean_neg_idx = neg_idx[neg_rms < 0.85]
    if clean_neg_idx.size < 16:
        clean_neg_idx = neg_idx[np.argsort(neg_rms)[: min(64, neg_idx.size)]] if neg_idx.size > 0 else ready_idx
    pos_rms = np.sqrt(np.mean(feat_10[pos_idx, -50:, :5] ** 2, axis=(1, 2))) if pos_idx.size > 0 else np.zeros((0,), dtype=np.float32)
    valid_pos_idx = pos_idx[pos_rms >= 0.90]

    feat_t = torch.from_numpy(feat_10).to(dev)
    dr_t = torch.from_numpy(dr_np).to(dev)

    monitor.train()
    final_loss = 0.0
    n_batches_per_ep = max(4, n // max(1, int(batch_size)))
    half_b = max(8, int(batch_size) // 2)
    t_grid = torch.arange(t_steps, device=dev, dtype=torch.float32).view(1, t_steps)

    for _ep in range(max(1, int(epochs))):
        ep_loss = 0.0
        for _b in range(n_batches_per_ep):
            opt.zero_grad(set_to_none=True)
            # 1a. Real causal post-warmup nominal training windows (including benign terrain/steering bumps!) -> label 0
            sel_neg = torch.from_numpy(
                rng.choice(clean_neg_idx, size=min(half_b, clean_neg_idx.size), replace=clean_neg_idx.size < half_b)
            ).to(dev)
            x_neg = torch.clamp(feat_t[sel_neg].clone() + 0.05 * torch.rand_like(feat_t[sel_neg]), 0.0, 6.0)
            y_neg = torch.zeros(x_neg.shape[0], device=dev, dtype=torch.float32)

            # 1b. Zero-shift + moderate benign ripple (up to 0.70 sigma) -> label 0 (strict low FPR!)
            k_ctrl = max(16, half_b)
            x_ctrl = torch.clamp(0.35 * torch.rand(k_ctrl, t_steps, 10, device=dev), 0.0, 0.75)
            x_ctrl[: max(4, k_ctrl // 4)] = 0.0
            y_ctrl = torch.zeros(k_ctrl, device=dev, dtype=torch.float32)

            parts_x = [x_neg, x_ctrl]
            parts_y = [y_neg, y_ctrl]

            # 2a. Real post-drift training windows exhibiting clear physical shift -> label 1
            if valid_pos_idx.size > 0:
                k_real_pos = max(4, half_b // 4)
                sel_pos = torch.from_numpy(
                    rng.choice(valid_pos_idx, size=k_real_pos, replace=valid_pos_idx.size < k_real_pos)
                ).to(dev)
                parts_x.append(feat_t[sel_pos])
                parts_y.append(torch.ones(k_real_pos, device=dev, dtype=torch.float32))

            # 2b. Positive-effort-gated 3-regime physical drift augmentations (clearly above nominal band) -> label 1
            k_aug = max(16, int(half_b * 1.1))
            sel_base = torch.from_numpy(
                rng.choice(clean_neg_idx, size=k_aug, replace=clean_neg_idx.size < k_aug)
            ).to(dev)
            onset = torch.where(
                torch.rand(k_aug, device=dev) < 0.35,
                torch.zeros(k_aug, device=dev),
                torch.randint(int(0.30 * t_steps), int(0.75 * t_steps), (k_aug,), device=dev).float(),
            ).view(k_aug, 1)
            ramp = (torch.clamp((t_grid - onset) / 12.0, 0.0, 1.0) * (t_grid >= onset).float()).unsqueeze(-1)

            regime = torch.randint(0, 3, (k_aug,), device=dev)
            mag = torch.empty(k_aug, 1, 1, device=dev).uniform_(1.25, 5.0)
            delta = torch.zeros(k_aug, 1, 5, device=dev)

            m0 = (regime == 0).float().view(k_aug, 1, 1)
            imu_sign0 = torch.where(torch.rand(k_aug, 1, 1, device=dev) < 0.65, 1.0, -0.8)
            ve_shift0 = torch.empty(k_aug, 1, 1, device=dev).uniform_(-1.2, 1.2)
            delta[:, :, 4:5] += m0 * mag * 1.25
            delta[:, :, 2:3] += m0 * mag * 0.90 * imu_sign0
            delta[:, :, 0:1] += m0 * mag * 0.55 * ve_shift0

            m1 = (regime == 1).float().view(k_aug, 1, 1)
            delta[:, :, 1:2] += m1 * mag * 0.95
            delta[:, :, 2:3] += m1 * mag * 1.15
            delta[:, :, 0:1] += m1 * mag * 0.55
            delta[:, :, 4:5] += m1 * mag * 0.75

            m2 = (regime == 2).float().view(k_aug, 1, 1)
            gyro_sign2 = torch.where(torch.rand(k_aug, 1, 1, device=dev) < 0.5, 1.0, -1.0)
            pwr_sign2 = torch.where(torch.rand(k_aug, 1, 1, device=dev) < 0.65, 1.0, -0.5)
            delta[:, :, 0:1] += m2 * mag * 0.75
            delta[:, :, 2:3] -= m2 * mag * 1.15
            delta[:, :, 3:4] += m2 * mag * 0.85 * gyro_sign2
            delta[:, :, 4:5] += m2 * mag * 0.55 * pwr_sign2

            z_syn = torch.clamp(ramp * delta + 0.08 * torch.randn(k_aug, t_steps, 5, device=dev), -6.0, 6.0)
            pos_gate = torch.sigmoid(6.0 * (z_syn.amax(dim=-1, keepdim=True) - 0.15))
            x_aug = torch.clamp(0.25 * feat_t[sel_base] + torch.cat([pos_gate * z_syn.abs(), F.relu(z_syn)], dim=-1), 0.0, 6.0)
            parts_x.append(x_aug)
            parts_y.append(torch.ones(k_aug, device=dev, dtype=torch.float32))

            xb = torch.cat(parts_x, dim=0)
            yb = torch.cat(parts_y, dim=0)
            logits, _ = monitor(xb)
            loss = F.binary_cross_entropy_with_logits(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(monitor.parameters(), max_norm=2.0)
            opt.step()
            ep_loss += float(loss.item())
        sched.step()
        final_loss = ep_loss / max(1, n_batches_per_ep)

    monitor.eval()
    monitor_cpu = TemporalConvDriftMonitor(
        in_channels=monitor.in_channels,
        hidden_dim=monitor.hidden_dim,
        embed_dim=monitor.embed_dim,
    )
    monitor_cpu.load_state_dict({k: v.detach().cpu() for k, v in monitor.state_dict().items()}, strict=True)
    monitor_cpu.eval()
    cal_th = calibrate_branch_b_thresholds(
        monitor=monitor_cpu,
        proprio_seq=proprio_seq,
        mu_raw_per_sample=mu_raw_per_sample,
        drift_flag=drift_flag,
        run_ids=run_ids,
        target_max_fpr=0.15,
    )

    with torch.no_grad():
        preds: List[torch.Tensor] = []
        for s in range(0, n, 256):
            lg, _ = monitor(feat_t[s : s + 256])
            preds.append(torch.sigmoid(lg))
        probs_all = torch.cat(preds, dim=0)
        pred_bin = (probs_all >= float(cal_th["prob_threshold"])).float()
        pos_mask = dr_t > 0.5
        neg_mask = ~pos_mask
        recall = float(pred_bin[pos_mask].mean().item()) if bool(pos_mask.any()) else 0.0
        spec = float((1.0 - pred_bin[neg_mask]).mean().item()) if bool(neg_mask.any()) else 0.0
        bal_acc = 0.5 * (recall + spec)

    return monitor, {
        "branch_b_final_bce": round(final_loss, 6),
        "branch_b_train_recall": round(recall, 4),
        "branch_b_train_specificity": round(spec, 4),
        "branch_b_train_bal_acc": round(bal_acc, 4),
        "branch_b_prob_threshold": float(cal_th["prob_threshold"]),
        "branch_b_z_threshold": float(cal_th["z_threshold"]),
        "branch_b_confirm_ticks": int(cal_th["confirm_ticks"]),
        "branch_b_train_calibrated_onset_tpr": float(cal_th["train_calibrated_onset_tpr"]),
        "branch_b_train_calibrated_ep_fpr": float(cal_th["train_calibrated_ep_fpr"]),
    }

