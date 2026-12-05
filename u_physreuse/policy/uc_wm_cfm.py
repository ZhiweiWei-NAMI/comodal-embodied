"""Module 4: Umwelt-Conditioned World Model (UC-WM), Adaptive Reward Normalizer (ARN),
and Confidence-Gated DiT Conditional Flow Matching Policy (pi_CFM).

Implements Section 2.4 of U-PhysReuse execution plan:
- AdaptiveRewardNormalizer: running per-embodiment P95-P05 quantile reward normalization (QWM ARN)
- UmweltConditionedWorldModel: recurrent latent dynamics conditioned on mu_B (16D), phi_hat (32D),
  and z_phys (64-96D), predicting H-step 6-DoF motion, slip, sinkage/rollover risk, and energy
- DiTCFMPolicy: 16-step task-space trajectory delta + velocity + compliance chunk generator via
  4-8 step Euler ODE flow matching
- ConfidenceGatedFlowGuidance: test-time physical cost gradient guidance with smooth decay to 0
  under high epistemic uncertainty (sigma_unc >= cutoff) or flat safe ground (r_policy <= safe_floor)
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, Dict, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from u_physreuse.policy import ConfidenceGateConfig


class AdaptiveRewardNormalizer:
    """QWM Adaptive Reward Normalization (ARN): per-embodiment running P95-P05 quantile scaling.

    Prevents high-reward large platforms from dominating joint multi-embodiment gradients
    during UC-WM and policy pretraining.
    """

    def __init__(
        self,
        window_size: int = 2048,
        ema_alpha: float = 0.25,
        min_span: float = 1e-3,
        warmup_samples: int = 16,
    ) -> None:
        self.window_size = int(window_size)
        self.ema_alpha = float(ema_alpha)
        self.min_span = float(min_span)
        self.warmup_samples = int(warmup_samples)
        self._buffers: Dict[str, Deque[float]] = {}
        self._stats: Dict[str, Tuple[float, float, float]] = {}  # (p05, p50, p95)

    def update(
        self,
        embodiment_id: str,
        rewards: Union[np.ndarray, torch.Tensor, Sequence[float], float],
    ) -> Tuple[float, float, float]:
        """Update running reward window and EMA quantiles (p05, p50, p95) for an embodiment."""
        if isinstance(rewards, torch.Tensor):
            arr = rewards.detach().to(device="cpu", dtype=torch.float64).numpy().reshape(-1)
        else:
            arr = np.asarray(rewards, dtype=np.float64).reshape(-1)
        if arr.size == 0:
            return self._stats.get(embodiment_id, (0.0, 0.0, 1.0))
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite rewards provided for embodiment '{embodiment_id}'")

        buf = self._buffers.setdefault(embodiment_id, deque(maxlen=self.window_size))
        buf.extend(arr.tolist())

        vals = np.asarray(buf, dtype=np.float64)
        p05 = float(np.percentile(vals, 5.0))
        p50 = float(np.percentile(vals, 50.0))
        p95 = float(np.percentile(vals, 95.0))

        if embodiment_id in self._stats and len(vals) >= self.warmup_samples:
            old05, old50, old95 = self._stats[embodiment_id]
            a = self.ema_alpha
            p05 = (1.0 - a) * old05 + a * p05
            p50 = (1.0 - a) * old50 + a * p50
            p95 = (1.0 - a) * old95 + a * p95

        if not (math.isfinite(p05) and math.isfinite(p50) and math.isfinite(p95)):
            raise ValueError(f"Computed non-finite reward quantiles for embodiment '{embodiment_id}'")

        self._stats[embodiment_id] = (p05, p50, p95)
        return self._stats[embodiment_id]

    def get_quantiles(self, embodiment_id: str) -> Tuple[float, float, float]:
        """Return (p05, p50, p95) for an embodiment (defaulting to (0, 0, 1) if unseen)."""
        return self._stats.get(embodiment_id, (0.0, 0.0, 1.0))

    def normalize(
        self,
        embodiment_id: str,
        rewards: Union[np.ndarray, torch.Tensor, float],
        update_stats: bool = False,
        center: str = "median",
        clip_range: Optional[Tuple[float, float]] = (-5.0, 5.0),
    ) -> Union[np.ndarray, torch.Tensor]:
        """Scale rewards by P95-P05 quantile span for `embodiment_id`."""
        if update_stats:
            self.update(embodiment_id, rewards)
        p05, p50, p95 = self.get_quantiles(embodiment_id)
        span = max(p95 - p05, self.min_span)
        offset = p50 if center == "median" else p05

        if isinstance(rewards, torch.Tensor):
            out = (rewards - offset) / span
            if clip_range is not None:
                out = torch.clamp(out, min=clip_range[0], max=clip_range[1])
            return out

        arr = np.asarray(rewards, dtype=np.float32)
        out_np = (arr - offset) / span
        if clip_range is not None:
            out_np = np.clip(out_np, clip_range[0], clip_range[1])
        return out_np

    def normalize_batch(
        self,
        rewards: Union[np.ndarray, torch.Tensor],
        embodiment_ids: Sequence[str],
        update_stats: bool = False,
        center: str = "median",
        clip_range: Optional[Tuple[float, float]] = (-5.0, 5.0),
    ) -> Union[np.ndarray, torch.Tensor]:
        """Normalize a heterogeneous batch containing mixed embodiments."""
        is_tensor = isinstance(rewards, torch.Tensor)
        emb_list = list(embodiment_ids)
        emb_arr = np.asarray(emb_list, dtype=str)
        if emb_arr.ndim != 1:
            raise ValueError(f"embodiment_ids must be 1-D, got shape {emb_arr.shape}")

        if is_tensor:
            if rewards.ndim < 1 or rewards.shape[0] != emb_arr.shape[0]:
                raise ValueError(
                    f"rewards batch dimension {tuple(rewards.shape)} does not match "
                    f"embodiment_ids length {emb_arr.shape[0]}"
                )
            if update_stats and rewards.numel() > 0:
                if not bool(torch.isfinite(rewards).all().item()):
                    raise ValueError("Non-finite rewards provided in normalize_batch")
                if not bool(torch.isfinite(rewards.to(dtype=torch.float32)).all().item()):
                    raise ValueError("Rewards overflow float32 in normalize_batch")
            out = torch.empty_like(rewards, dtype=torch.float32)
            for emb in np.unique(emb_arr):
                idx = np.where(emb_arr == emb)[0]
                idx_t = torch.from_numpy(idx).to(rewards.device)
                slice_f32 = rewards[idx_t].to(dtype=torch.float32)
                out[idx_t] = self.normalize(
                    str(emb), slice_f32, update_stats=update_stats, center=center, clip_range=clip_range
                )
            return out

        rew_f64 = np.asarray(rewards, dtype=np.float64)
        if rew_f64.ndim < 1 or rew_f64.shape[0] != emb_arr.shape[0]:
            raise ValueError(
                f"rewards batch dimension {rew_f64.shape} does not match "
                f"embodiment_ids length {emb_arr.shape[0]}"
            )
        if update_stats and rew_f64.size > 0 and not np.all(np.isfinite(rew_f64)):
            raise ValueError("Non-finite rewards provided in normalize_batch")
        rew_np = rew_f64.astype(np.float32)
        if update_stats and rew_np.size > 0 and not np.all(np.isfinite(rew_np)):
            raise ValueError("Rewards overflow float32 in normalize_batch")
        out_np = np.empty_like(rew_np, dtype=np.float32)
        for emb in np.unique(emb_arr):
            mask = emb_arr == emb
            out_np[mask] = self.normalize(
                str(emb), rew_np[mask], update_stats=update_stats, center=center, clip_range=clip_range
            )
        return out_np

    def summary(self) -> Dict[str, Dict[str, float]]:
        return {
            emb: {
                "p05": round(p05, 4),
                "p50": round(p50, 4),
                "p95": round(p95, 4),
                "span": round(max(p95 - p05, self.min_span), 4),
            }
            for emb, (p05, p50, p95) in self._stats.items()
        }


class UmweltConditionedWorldModel(nn.Module):
    """Recurrent World Model (UC-WM) conditioned on static morphology mu_B (16D),
    online dynamics phi_hat (32D), and support-zone physical latent z_phys (64-96D).

    Predicts H-step 6-DoF motion state evolution, slip rate, sinkage/rollover risk, and energy M_p.
    Fully differentiable with respect to candidate action sequences for test-time flow guidance.
    """

    def __init__(
        self,
        state_dim: int = 12,
        action_dim: int = 6,
        z_phys_dim: int = 96,
        mu_dim: int = 16,
        phi_dim: int = 32,
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        if not (64 <= z_phys_dim <= 96):
            raise ValueError(f"z_phys_dim must be in [64, 96], got {z_phys_dim}")
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.z_phys_dim = z_phys_dim
        self.mu_dim = mu_dim
        self.phi_dim = phi_dim
        self.hidden_dim = hidden_dim

        cond_in = mu_dim + phi_dim + z_phys_dim
        self.cond_encoder = nn.Sequential(
            nn.Linear(cond_in, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.state_enc = nn.Linear(state_dim, hidden_dim // 2)
        self.step_in_proj = nn.Sequential(
            nn.Linear(state_dim + action_dim + z_phys_dim, hidden_dim),
            nn.SiLU(),
        )
        # FiLM modulation from embodiment + dynamics conditioning onto GRU input
        self.film_scale_shift = nn.Linear(hidden_dim, 2 * hidden_dim)
        self.gru = nn.GRUCell(hidden_dim, hidden_dim)

        # Prediction heads from recurrent latent h_{t+1}
        self.delta_state_head = nn.Linear(hidden_dim, state_dim)
        self.slip_head = nn.Linear(hidden_dim, 1)
        self.fail_risk_head = nn.Linear(hidden_dim, 1)
        self.energy_head = nn.Linear(hidden_dim, 1)

    def init_hidden(
        self,
        state_0: torch.Tensor,
        mu_b: torch.Tensor,
        phi_hat: torch.Tensor,
        z_phys_0: torch.Tensor,
    ) -> torch.Tensor:
        """Initialize recurrent state h_0 conditioned on initial state and embodiment."""
        cond = self.cond_encoder(torch.cat([mu_b, phi_hat, z_phys_0], dim=-1))
        s_emb = torch.tanh(self.state_enc(state_0))
        h0 = torch.tanh(cond)
        h0 = h0.clone()
        h0[:, : self.hidden_dim // 2] = h0[:, : self.hidden_dim // 2] + 0.5 * s_emb
        return h0

    def step(
        self,
        state_t: torch.Tensor,
        action_t: torch.Tensor,
        h_t: torch.Tensor,
        mu_b: torch.Tensor,
        phi_hat: torch.Tensor,
        z_phys_t: torch.Tensor,
        cached_gamma_beta: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Advance recurrent world model by one step."""
        if cached_gamma_beta is None:
            cond = self.cond_encoder(torch.cat([mu_b, phi_hat, z_phys_t], dim=-1))
            gamma, beta = torch.chunk(self.film_scale_shift(cond), 2, dim=-1)
        else:
            gamma, beta = cached_gamma_beta

        step_in = self.step_in_proj(torch.cat([state_t, action_t, z_phys_t], dim=-1))
        step_mod = step_in * (1.0 + 0.5 * torch.tanh(gamma)) + 0.5 * beta

        h_next = self.gru(step_mod, h_t)
        next_state = state_t + self.delta_state_head(h_next)
        slip_prob = torch.sigmoid(self.slip_head(h_next)).squeeze(-1)
        fail_prob = torch.sigmoid(self.fail_risk_head(h_next)).squeeze(-1)
        energy = F.softplus(self.energy_head(h_next)).squeeze(-1)

        return next_state, h_next, {
            "slip_prob": slip_prob,
            "fail_risk": fail_prob,
            "energy_mp": energy,
        }

    def rollout(
        self,
        state_0: torch.Tensor,
        actions: torch.Tensor,
        z_phys: torch.Tensor,
        mu_b: torch.Tensor,
        phi_hat: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Differentiably unroll UC-WM over H steps for actions shape (B, H, action_dim).

        Args:
            state_0: (B, state_dim) current robot state
            actions: (B, H, action_dim) candidate action chunk
            z_phys: (B, z_phys_dim) or (B, H, z_phys_dim) support-zone physical latent
            mu_b: (B, 16) static morphology blueprint
            phi_hat: (B, 32) online proprioceptive dynamics state
        """
        bsz, horizon, _ = actions.shape
        static_z = z_phys.ndim == 2
        if static_z:
            z_seq = z_phys.unsqueeze(1).expand(bsz, horizon, self.z_phys_dim)
            cond_0 = self.cond_encoder(torch.cat([mu_b, phi_hat, z_phys], dim=-1))
            cached_gb: Optional[Tuple[torch.Tensor, torch.Tensor]] = torch.chunk(
                self.film_scale_shift(cond_0), 2, dim=-1
            )
        elif z_phys.ndim == 3:
            z_seq = z_phys
            cached_gb = None
        else:
            raise ValueError(f"z_phys must be 2D or 3D, got shape {z_phys.shape}")

        h_t = self.init_hidden(state_0, mu_b, phi_hat, z_seq[:, 0, :])
        s_t = state_0

        states_list, slips_list, fails_list, energies_list, latents_list = [], [], [], [], []
        for t in range(horizon):
            s_t, h_t, info = self.step(
                s_t,
                actions[:, t, :],
                h_t,
                mu_b,
                phi_hat,
                z_seq[:, t, :],
                cached_gamma_beta=cached_gb,
            )
            states_list.append(s_t)
            slips_list.append(info["slip_prob"])
            fails_list.append(info["fail_risk"])
            energies_list.append(info["energy_mp"])
            latents_list.append(h_t)

        return {
            "pred_states": torch.stack(states_list, dim=1),  # (B, H, state_dim)
            "pred_slip": torch.stack(slips_list, dim=1),  # (B, H)
            "pred_fail_risk": torch.stack(fails_list, dim=1),  # (B, H)
            "pred_energy": torch.stack(energies_list, dim=1),  # (B, H)
            "latent_traj": torch.stack(latents_list, dim=1),  # (B, H, hidden_dim)
        }


def _sinusoidal_time_embedding(tau: torch.Tensor, dim: int) -> torch.Tensor:
    """Standard sinusoidal embedding for flow time tau in [0, 1]."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=tau.device, dtype=tau.dtype) / max(half - 1, 1)
    )
    args = tau.unsqueeze(-1) * freqs.unsqueeze(0) * (2.0 * math.pi)
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


class _AdaLNDiTBlock(nn.Module):
    """Lightweight DiT transformer block with AdaLN-Zero conditioning for fast CPU/edge inference."""

    def __init__(self, d_model: int = 96, n_heads: int = 4, mlp_ratio: float = 2.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False)
        hidden = int(d_model * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Linear(hidden, d_model),
        )
        self.ada_ln = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_model, 6 * d_model),
        )
        nn.init.zeros_(self.ada_ln[-1].weight)
        nn.init.zeros_(self.ada_ln[-1].bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        shift1, scale1, gate1, shift2, scale2, gate2 = self.ada_ln(cond).unsqueeze(1).chunk(6, dim=-1)

        h1 = self.norm1(x) * (1.0 + scale1) + shift1
        attn_out, _ = self.attn(h1, h1, h1, need_weights=False)
        x = x + gate1 * attn_out

        h2 = self.norm2(x) * (1.0 + scale2) + shift2
        x = x + gate2 * self.mlp(h2)
        return x


class DiTCFMPolicy(nn.Module):
    """DiT Conditional Flow Matching Policy (pi_CFM) generating 16-step unified action chunks.

    Action chunk schema per step (action_dim=6 default):
    [delta_x, delta_y, delta_yaw, v_longitudinal, max_yaw_rate, compliance_impedance]
    """

    def __init__(
        self,
        obs_dim: int = 64,
        z_phys_dim: int = 96,
        mu_dim: int = 16,
        phi_dim: int = 32,
        action_horizon: int = 16,
        action_dim: int = 6,
        d_model: int = 96,
        n_heads: int = 4,
        n_layers: int = 2,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.z_phys_dim = z_phys_dim
        self.mu_dim = mu_dim
        self.phi_dim = phi_dim
        self.action_horizon = action_horizon
        self.action_dim = action_dim
        self.d_model = d_model

        self.action_in = nn.Linear(action_dim, d_model)
        self.step_pos_emb = nn.Parameter(torch.randn(1, action_horizon, d_model) * 0.02)

        cond_in = obs_dim + z_phys_dim + mu_dim + phi_dim
        self.cond_proj = nn.Sequential(
            nn.Linear(cond_in, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.time_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

        self.blocks = nn.ModuleList(
            [_AdaLNDiTBlock(d_model=d_model, n_heads=n_heads) for _ in range(n_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.action_out = nn.Linear(d_model, action_dim)

    def encode_condition(
        self,
        obs_emb: torch.Tensor,
        z_phys_far: torch.Tensor,
        mu_b: torch.Tensor,
        phi_hat: torch.Tensor,
    ) -> torch.Tensor:
        """Precompute static condition embedding across ODE steps."""
        return self.cond_proj(torch.cat([obs_emb, z_phys_far, mu_b, phi_hat], dim=-1))

    def forward(
        self,
        a_tau: torch.Tensor,
        tau: torch.Tensor,
        obs_emb: torch.Tensor,
        z_phys_far: torch.Tensor,
        mu_b: torch.Tensor,
        phi_hat: torch.Tensor,
        cached_cond_emb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Predict flow velocity field v_theta(a_tau, tau | o_t^B, z_phys_far, c_t^B)."""
        bsz, horizon, _ = a_tau.shape
        if horizon != self.action_horizon:
            raise ValueError(f"Expected action_horizon={self.action_horizon}, got {horizon}")

        t_emb = self.time_proj(_sinusoidal_time_embedding(tau, self.d_model))
        c_emb = (
            cached_cond_emb
            if cached_cond_emb is not None
            else self.encode_condition(obs_emb, z_phys_far, mu_b, phi_hat)
        )
        cond = c_emb + t_emb

        x = self.action_in(a_tau) + self.step_pos_emb
        for blk in self.blocks:
            x = blk(x, cond)
        return self.action_out(self.final_norm(x))

    def flow_matching_loss(
        self,
        a_target: torch.Tensor,
        obs_emb: torch.Tensor,
        z_phys_far: torch.Tensor,
        mu_b: torch.Tensor,
        phi_hat: torch.Tensor,
    ) -> torch.Tensor:
        """Standard Conditional Flow Matching L2 velocity regression loss."""
        bsz = a_target.shape[0]
        device = a_target.device
        a_0 = torch.randn_like(a_target)
        tau = torch.rand(bsz, device=device, dtype=a_target.dtype)
        tau_view = tau.view(bsz, 1, 1)
        a_tau = (1.0 - tau_view) * a_0 + tau_view * a_target
        u_target = a_target - a_0
        v_pred = self.forward(a_tau, tau, obs_emb, z_phys_far, mu_b, phi_hat)
        return F.mse_loss(v_pred, u_target)


@dataclass
class GuidedSamplingResult:
    """Output of Confidence-Gated DiT-CFM ODE sampling."""

    actions: torch.Tensor  # (B, 16, action_dim)
    lambda_gate: torch.Tensor  # (B,)
    predicted_fail_risk: torch.Tensor  # (B,)
    predicted_slip: torch.Tensor  # (B,)
    latency_ms: float
    control_hz: float


class ConfidenceGatedFlowGuidance:
    """Test-time confidence-gated guidance over frozen DiT-CFM policy using UC-WM rollouts.

    Computes:
        v_tilde = v_theta(a_tau, tau | cond) - lambda_gate(sigma_unc, r_policy) * grad_{a_tau} J_phys
    where lambda_gate decays smoothly to 0 under high epistemic uncertainty (sigma_unc >= cutoff)
    or on flat safe ground (r_policy <= safe_floor).
    """

    def __init__(
        self,
        policy: DiTCFMPolicy,
        world_model: UmweltConditionedWorldModel,
        config: Optional[ConfidenceGateConfig] = None,
        safe_risk_floor: float = 0.08,
        grad_clip_norm: float = 5.0,
    ) -> None:
        self.policy = policy
        self.world_model = world_model
        self.config = config or ConfidenceGateConfig()
        self.safe_risk_floor = float(safe_risk_floor)
        self.grad_clip_norm = float(grad_clip_norm)

        if not (4 <= self.config.ode_steps <= 8):
            raise ValueError(f"ode_steps must be in [4, 8], got {self.config.ode_steps}")

    def compute_gate_coefficient(
        self,
        sigma_unc: torch.Tensor,
        r_policy: torch.Tensor,
    ) -> torch.Tensor:
        """Compute lambda_gate(sigma_unc, r_policy) in [0, max_guidance_scale].

        Decays cleanly to 0 when sigma_unc >= uncertainty_cutoff or r_policy <= safe_risk_floor.
        """
        cutoff = max(float(self.config.uncertainty_cutoff), 1e-6)
        # Smoothly decays to 0 at cutoff
        conf_ratio = torch.clamp(1.0 - sigma_unc / cutoff, min=0.0, max=1.0)
        conf_factor = conf_ratio * conf_ratio  # smooth quadratic taper to 0 at cutoff

        # Flat safe ground suppression
        denom = max(1.0 - self.safe_risk_floor, 1e-6)
        risk_factor = torch.clamp((r_policy - self.safe_risk_floor) / denom, min=0.0, max=1.0)

        return float(self.config.max_guidance_scale) * conf_factor * risk_factor

    def compute_physical_cost(
        self,
        a_tau: torch.Tensor,
        state_0: torch.Tensor,
        z_phys_far: torch.Tensor,
        mu_b: torch.Tensor,
        phi_hat: torch.Tensor,
        retrieved_prior_risk: Optional[torch.Tensor] = None,
        speed_limit_weight: float = 0.20,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Evaluate differentiable physical cost J_phys via UC-WM imagination over action chunk."""
        rollout = self.world_model.rollout(
            state_0=state_0,
            actions=a_tau,
            z_phys=z_phys_far,
            mu_b=mu_b,
            phi_hat=phi_hat,
        )
        fail_cost = rollout["pred_fail_risk"].mean(dim=1)
        slip_cost = rollout["pred_slip"].mean(dim=1)
        energy_cost = 0.05 * rollout["pred_energy"].mean(dim=1)

        # Penalize aggressive longitudinal speed (channel 3) & steering curvature (channel 4) proportional to risk
        bsz = a_tau.shape[0]
        if retrieved_prior_risk is None:
            risk_amp = fail_cost
        else:
            prior = retrieved_prior_risk.detach().to(device=fail_cost.device, dtype=fail_cost.dtype)
            if prior.ndim == 0:
                prior = prior.expand(bsz)
            elif prior.ndim == 1 and prior.shape[0] == bsz:
                pass
            elif prior.ndim == 2 and prior.shape == (bsz, 1):
                prior = prior.squeeze(-1)
            else:
                raise ValueError(
                    f"retrieved_prior_risk must be scalar, ({bsz},), or ({bsz}, 1), got shape {tuple(prior.shape)}"
                )
            risk_amp = torch.maximum(fail_cost, prior)

        v_long = a_tau[:, :, 3]
        yaw_rate = a_tau[:, :, 4]
        kinematic_penalty = speed_limit_weight * risk_amp * (
            (v_long ** 2).mean(dim=1) + 0.5 * (yaw_rate ** 2).mean(dim=1)
        )

        j_phys = fail_cost + 0.5 * slip_cost + energy_cost + kinematic_penalty
        return j_phys, rollout

    def sample_guided(
        self,
        state_0: torch.Tensor,
        obs_emb: torch.Tensor,
        z_phys_far: torch.Tensor,
        mu_b: torch.Tensor,
        phi_hat: torch.Tensor,
        sigma_unc: torch.Tensor,
        r_policy: torch.Tensor,
        retrieved_prior_risk: Optional[torch.Tensor] = None,
        ode_steps: Optional[int] = None,
        a_init: Optional[torch.Tensor] = None,
    ) -> GuidedSamplingResult:
        """Run 4-8 step Euler ODE flow matching with confidence-gated physical guidance."""
        steps = int(ode_steps or self.config.ode_steps)
        if not (4 <= steps <= 8):
            raise ValueError(f"ode_steps must be in [4, 8], got {steps}")

        bsz = state_0.shape[0]
        device = state_0.device
        dtype = state_0.dtype
        use_cuda_sync = device.type == "cuda" and torch.cuda.is_available()

        if use_cuda_sync:
            torch.cuda.synchronize(device)
        t_start = time.perf_counter()

        a_t = (
            a_init.clone()
            if a_init is not None
            else torch.randn(bsz, self.policy.action_horizon, self.policy.action_dim, device=device, dtype=dtype)
        )
        dt = 1.0 / float(steps)
        lambda_gate = self.compute_gate_coefficient(sigma_unc=sigma_unc, r_policy=r_policy)
        needs_guidance = bool(torch.any(lambda_gate > 1e-6).item())
        with torch.no_grad():
            cached_cond = self.policy.encode_condition(obs_emb, z_phys_far, mu_b, phi_hat)

        for step_idx in range(steps):
            tau_val = float(step_idx) / float(steps)
            tau = torch.full((bsz,), tau_val, device=device, dtype=dtype)

            with torch.no_grad():
                v_theta = self.policy(
                    a_t, tau, obs_emb, z_phys_far, mu_b, phi_hat, cached_cond_emb=cached_cond
                )

            if needs_guidance:
                # Exit inference_mode locally and clone tensors so autograd works even when caller
                # invokes sample_guided inside `torch.inference_mode()`.
                with torch.inference_mode(False):
                    with torch.enable_grad():
                        a_req = a_t.detach().clone().requires_grad_(True)
                        state_g = state_0.detach().clone()
                        z_g = z_phys_far.detach().clone()
                        mu_g = mu_b.detach().clone()
                        phi_g = phi_hat.detach().clone()
                        prior_g = (
                            retrieved_prior_risk.detach().clone()
                            if retrieved_prior_risk is not None
                            else None
                        )
                        j_phys, _ = self.compute_physical_cost(
                            a_tau=a_req,
                            state_0=state_g,
                            z_phys_far=z_g,
                            mu_b=mu_g,
                            phi_hat=phi_g,
                            retrieved_prior_risk=prior_g,
                        )
                        grad_a = torch.autograd.grad(j_phys.sum(), a_req)[0]

                # Clip per-sample gradient norm cleanly
                grad_flat = grad_a.view(bsz, -1)
                norms = torch.clamp(grad_flat.norm(p=2, dim=-1, keepdim=True), min=1e-6)
                scale = torch.clamp(self.grad_clip_norm / norms, max=1.0).view(bsz, 1, 1)
                grad_a = grad_a * scale

                v_tilde = v_theta - lambda_gate.view(bsz, 1, 1) * grad_a
            else:
                v_tilde = v_theta

            a_t = a_t + dt * v_tilde

        # Always evaluate the final guided/unguided action chunk under no_grad()
        with torch.no_grad():
            final_rollout = self.world_model.rollout(state_0, a_t, z_phys_far, mu_b, phi_hat)

        if use_cuda_sync:
            torch.cuda.synchronize(device)
        elapsed_s = max(time.perf_counter() - t_start, 1e-9)
        latency_ms = elapsed_s * 1000.0
        control_hz = 1.0 / elapsed_s

        return GuidedSamplingResult(
            actions=a_t.detach(),
            lambda_gate=lambda_gate.detach(),
            predicted_fail_risk=final_rollout["pred_fail_risk"].mean(dim=1).detach(),
            predicted_slip=final_rollout["pred_slip"].mean(dim=1).detach(),
            latency_ms=round(latency_ms, 3),
            control_hz=round(control_hz, 2),
        )
