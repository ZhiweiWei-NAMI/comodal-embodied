"""Module 3A: Online proprioceptive dynamics identification (`f_psi`) & dual-scale conditioning.

Implements:
  - `ProprioHistoryBuffer`: 100 Hz / 2 s (200-step) rolling ring buffer converting raw
    `StepTelemetry` or 5-channel proprioceptive vectors `[vel_err, wheel_slip, imu_z_psd,
    gyro_roughness, battery_power]` into standardized `(200, 5)` windows.
  - `ProprioDynamicsEncoder` (`f_psi`): Lightweight 1D-CNN + GRU online encoder mapping
    `h_{t-200:t} -> phi_hat in R^32` plus auxiliary drift detection logits/scores for
    payload surges, mud-tire friction decay, and joint torque derating.
  - `OnlineDriftDetector`: Tracks nominal baseline `phi_nominal` and detects runtime
    dynamics shifts in < 2 s via L2 / Mahalanobis latent drift distance.
  - `DualScaleEmbodimentConditioner`: Packages `c_t^B = [mu_B (16D), phi_hat (32D)]`
    in R^48 (plus normalized variant using `embodiment_cohort.yaml` scales).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Deque, Dict, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from u_physreuse.sim.universal_scene import PROJECT_ROOT

DEFAULT_COHORT_YAML = PROJECT_ROOT / "configs" / "u_physreuse" / "embodiment_cohort.yaml"

PROPRIO_CHANNEL_NAMES: Tuple[str, ...] = (
    "vel_err_mps",
    "wheel_slip_ratio",
    "imu_z_psd",
    "gyro_roughness",
    "battery_power_w",
)

# Typical physical scales for conditioning stability across small (15 kg) to heavy (280 kg) platforms
DEFAULT_PROPRIO_SCALES = np.array([1.0, 0.5, 5.0, 2.0, 250.0], dtype=np.float32)

# Nominal scale vector for the 16-D static morphology blueprint mu_B (from embodiment_cohort.yaml)
MU_16D_SCALES = np.array(
    [
        100.0,  # total_mass_kg
        1.5,    # chassis_length_m
        1.0,    # chassis_width_m
        1.0,    # chassis_height_m
        1.0,    # ground_clearance_m
        0.25,   # contact_patch_radius_m
        6.0,    # num_ground_contacts
        5.0,    # max_linear_speed_mps
        200.0,  # max_joint_or_wheel_torque_nm
        50.0,   # nominal_ground_pressure_kpa
        1.0,    # kinematic_is_wheeled
        1.0,    # kinematic_is_tracked
        1.0,    # kinematic_is_quadruped
        1.0,    # kinematic_is_biped
        1.5,    # sensor_eye_height_m
        1.0,    # payload_capacity_ratio
    ],
    dtype=np.float32,
)


def normalize_mu_16d(mu_16d: Union[np.ndarray, torch.Tensor, Sequence[float]]) -> Union[np.ndarray, torch.Tensor]:
    """Scale 16-D static morphology vector `mu_B` to roughly unit-magnitude features."""
    if isinstance(mu_16d, torch.Tensor):
        scales = torch.as_tensor(MU_16D_SCALES, dtype=mu_16d.dtype, device=mu_16d.device)
        return mu_16d / scales
    arr = np.asarray(mu_16d, dtype=np.float32)
    return arr / MU_16D_SCALES


def load_embodiment_mu_16d(
    embodiment_id: str,
    cohort_yaml: Union[str, Path] = DEFAULT_COHORT_YAML,
) -> np.ndarray:
    """Load 16-D static morphology vector `mu_B` for `embodiment_id` from YAML."""
    path = Path(cohort_yaml)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    emb = raw["embodiments"][embodiment_id]
    vec = np.asarray(emb["mu_16d"], dtype=np.float32)
    if vec.shape != (16,):
        raise ValueError(f"Expected 16-D morphology vector for {embodiment_id}, got {vec.shape}")
    return vec


class ProprioHistoryBuffer:
    """Rolling 2 s @ 100 Hz (`window_steps=200`) buffer for 5-channel proprioception.

    Channels:
      0: `vel_err` (|v_cmd - v_actual|, m/s)
      1: `wheel_slip` (slip ratio in [0, 1])
      2: `imu_z_psd` (short-window IMU Z vibration PSD proxy around gravity baseline)
      3: `gyro_roughness` (angular velocity magnitude, rad/s)
      4: `battery_power` (instantaneous actuator/battery power, W)
    """

    def __init__(
        self,
        window_steps: int = 200,
        sample_hz: float = 100.0,
        psd_subwindow: int = 16,
    ) -> None:
        self.window_steps = int(window_steps)
        if self.window_steps <= 0:
            raise ValueError(f"window_steps must be positive, got {self.window_steps}")
        self.sample_hz = float(sample_hz)
        if not math.isfinite(self.sample_hz) or self.sample_hz <= 0.0:
            raise ValueError(f"sample_hz must be finite and positive, got {self.sample_hz}")
        self.sample_dt = 1.0 / self.sample_hz
        self.psd_subwindow = max(4, int(psd_subwindow))
        self._buf = np.zeros((self.window_steps, 5), dtype=np.float32)
        self._imu_z_ring: Deque[float] = deque(maxlen=self.psd_subwindow)
        self._count = 0
        # Resampling state for `push_telemetry` (e.g., 200 Hz MuJoCo -> 100 Hz buffer)
        self._resample_origin_s: Optional[float] = None
        self._next_sample_idx: int = 0
        self._prev_time_s: Optional[float] = None
        self._prev_raw_sample: Optional[np.ndarray] = None

    def reset(self) -> None:
        self._buf.fill(0.0)
        self._imu_z_ring.clear()
        self._count = 0
        self._resample_origin_s = None
        self._next_sample_idx = 0
        self._prev_time_s = None
        self._prev_raw_sample = None

    @property
    def num_steps_seen(self) -> int:
        return self._count

    def push(
        self,
        vel_err: float,
        wheel_slip: float,
        imu_z_accel: float,
        gyro_roughness: float,
        battery_power_w: float,
        imu_is_already_psd: bool = False,
    ) -> None:
        """Append one 100 Hz telemetry frame into the rolling 2 s window."""
        vals = (
            float(vel_err),
            float(wheel_slip),
            float(imu_z_accel),
            float(gyro_roughness),
            float(battery_power_w),
        )
        if not all(math.isfinite(v) for v in vals):
            raise ValueError(f"ProprioHistoryBuffer.push requires finite values, got {vals}")

        v_err, w_slip, imu_z, gyro_r, batt_p = vals
        if imu_is_already_psd:
            m_z = imu_z
        else:
            self._imu_z_ring.append(imu_z)
            if len(self._imu_z_ring) >= 4:
                arr_z = np.asarray(self._imu_z_ring, dtype=np.float64)
                centered = arr_z - float(np.mean(arr_z))
                # Parseval PSD energy in the dynamic vibration band (>0 Hz)
                m_z = float(np.mean(centered * centered))
            else:
                m_z = 0.0

        row = np.array(
            [
                v_err,
                float(np.clip(w_slip, 0.0, 1.0)),
                max(0.0, m_z),
                max(0.0, gyro_r),
                max(0.0, batt_p),
            ],
            dtype=np.float32,
        )
        if self._count < self.window_steps:
            self._buf[self._count] = row
        else:
            self._buf[:-1] = self._buf[1:]
            self._buf[-1] = row
        self._count += 1

    def push_telemetry(self, telemetry: Any, cmd_speed_mps: Optional[float] = None) -> None:
        """Resample `StepTelemetry` onto `self.sample_hz` using `sim_time_s` before pushing."""
        sim_time_s = float(telemetry.sim_time_s)
        if not math.isfinite(sim_time_s):
            raise ValueError(f"telemetry.sim_time_s must be finite, got {sim_time_s}")

        vx, vy, _ = telemetry.vel_xyz
        actual_speed = math.hypot(float(vx), float(vy))
        vel_err = (
            abs(float(cmd_speed_mps) - actual_speed)
            if cmd_speed_mps is not None
            else float(telemetry.slip_ratio) * max(0.25, actual_speed)
        )
        curr_raw = np.array(
            [
                vel_err,
                float(telemetry.slip_ratio),
                float(telemetry.imu_z_accel),
                float(telemetry.gyro_norm),
                float(telemetry.power_proxy_w),
            ],
            dtype=np.float64,
        )
        if not np.all(np.isfinite(curr_raw)):
            raise ValueError(f"Non-finite telemetry values: {curr_raw.tolist()}")

        eps = 1e-6 * self.sample_dt
        if self._resample_origin_s is None:
            self.push(
                vel_err=float(curr_raw[0]),
                wheel_slip=float(curr_raw[1]),
                imu_z_accel=float(curr_raw[2]),
                gyro_roughness=float(curr_raw[3]),
                battery_power_w=float(curr_raw[4]),
                imu_is_already_psd=False,
            )
            self._resample_origin_s = sim_time_s
            self._next_sample_idx = 1
            self._prev_time_s = sim_time_s
            self._prev_raw_sample = curr_raw
            return

        assert self._prev_time_s is not None and self._prev_raw_sample is not None
        if sim_time_s < self._prev_time_s - eps:
            raise ValueError(
                f"Non-monotonic telemetry timestamp: sim_time_s={sim_time_s} < prev={self._prev_time_s}; "
                "call reset() before starting a new episode."
            )

        dt_in = sim_time_s - self._prev_time_s
        if dt_in <= eps:
            # Duplicate timestamp: update latest sample without double-emitting
            self._prev_raw_sample = curr_raw
            return

        while True:
            t_target = self._resample_origin_s + self._next_sample_idx * self.sample_dt
            if t_target > sim_time_s + eps:
                break
            alpha = float(np.clip((t_target - self._prev_time_s) / dt_in, 0.0, 1.0))
            interp = (1.0 - alpha) * self._prev_raw_sample + alpha * curr_raw
            self.push(
                vel_err=float(interp[0]),
                wheel_slip=float(interp[1]),
                imu_z_accel=float(interp[2]),
                gyro_roughness=float(interp[3]),
                battery_power_w=float(interp[4]),
                imu_is_already_psd=False,
            )
            self._next_sample_idx += 1

        self._prev_time_s = sim_time_s
        self._prev_raw_sample = curr_raw

    def get_window(self, pad_with_first: bool = True) -> np.ndarray:
        """Return `(window_steps, 5)` float32 array ready for `ProprioDynamicsEncoder`."""
        if self._count >= self.window_steps:
            return self._buf.copy()
        out = np.zeros((self.window_steps, 5), dtype=np.float32)
        if self._count == 0:
            return out
        if pad_with_first:
            out[: self.window_steps - self._count] = self._buf[0]
        out[self.window_steps - self._count :] = self._buf[: self._count]
        return out


class ProprioDynamicsEncoder(nn.Module):
    """Lightweight 1D-CNN + GRU online dynamics encoder `f_psi(h_{t-200:t}) -> phi_hat in R^32`."""

    def __init__(
        self,
        in_channels: int = 5,
        latent_dim: int = 32,
        hidden_dim: int = 48,
        window_steps: int = 200,
        channel_scales: Optional[Sequence[float]] = None,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.latent_dim = int(latent_dim)
        self.hidden_dim = int(hidden_dim)
        self.window_steps = int(window_steps)

        scales = np.asarray(channel_scales, dtype=np.float32) if channel_scales is not None else DEFAULT_PROPRIO_SCALES
        if scales.shape != (self.in_channels,):
            raise ValueError(f"channel_scales shape {scales.shape} != ({self.in_channels},)")
        self.register_buffer("channel_scales", torch.from_numpy(scales).view(1, 1, self.in_channels))

        # Temporal 1D-CNN front-end: 200 steps @ 100 Hz -> 50 steps @ 25 Hz
        self.conv_net = nn.Sequential(
            nn.Conv1d(self.in_channels, 32, kernel_size=5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv1d(32, self.hidden_dim, kernel_size=5, stride=2, padding=2),
            nn.GELU(),
        )
        self.gru = nn.GRU(
            input_size=self.hidden_dim,
            hidden_size=self.hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        # Fuse final GRU state, temporal mean, and recent-half minus early-half delta
        # so runtime transitions (step changes inside the 2 s window) are sharply captured.
        self.proj = nn.Sequential(
            nn.Linear(self.hidden_dim * 3, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, self.latent_dim),
        )
        # Auxiliary drift classifier/regressor: [drift_prob, payload_delta, friction_decay, torque_derate]
        self.drift_head = nn.Linear(self.latent_dim, 4)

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
        return x / torch.clamp(self.channel_scales, min=1e-6), squeeze

    def forward(
        self,
        history: Union[np.ndarray, torch.Tensor],
        return_aux: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
        """Encode `(B, T, 5)` or `(T, 5)` proprioceptive history into `phi_hat` `(B, 32)`."""
        x_norm, squeeze = self._prepare_input(history)
        # (B, T, C) -> (B, C, T)
        feat = self.conv_net(x_norm.transpose(1, 2))  # (B, H, T/4)
        seq = feat.transpose(1, 2)  # (B, T', H)
        gru_out, h_last = self.gru(seq)
        t_len = gru_out.shape[1]
        half = max(1, t_len // 2)
        mean_pool = gru_out.mean(dim=1)
        delta_pool = gru_out[:, -half:, :].mean(dim=1) - gru_out[:, :half, :].mean(dim=1)
        fused = torch.cat([h_last.squeeze(0), mean_pool, delta_pool], dim=-1)
        phi_hat = self.proj(fused)

        if squeeze:
            phi_hat_out = phi_hat.squeeze(0)
        else:
            phi_hat_out = phi_hat

        if not return_aux:
            return phi_hat_out

        raw_aux = self.drift_head(phi_hat)
        aux = {
            "drift_prob": torch.sigmoid(raw_aux[:, 0]).squeeze(0) if squeeze else torch.sigmoid(raw_aux[:, 0]),
            "payload_delta_ratio": F.softplus(raw_aux[:, 1]).squeeze(0) if squeeze else F.softplus(raw_aux[:, 1]),
            "friction_decay": torch.sigmoid(raw_aux[:, 2]).squeeze(0) if squeeze else torch.sigmoid(raw_aux[:, 2]),
            "torque_derate": torch.sigmoid(raw_aux[:, 3]).squeeze(0) if squeeze else torch.sigmoid(raw_aux[:, 3]),
        }
        return phi_hat_out, aux

    @torch.inference_mode()
    def encode_numpy(self, history: np.ndarray) -> np.ndarray:
        """Fast inference helper returning FP32 NumPy `phi_hat` `(32,)` or `(B, 32)`."""
        self.eval()
        out = self.forward(history, return_aux=False)
        assert isinstance(out, torch.Tensor)
        return out.detach().cpu().numpy().astype(np.float32)


@dataclass
class DriftDetectionState:
    phi_hat: np.ndarray
    latent_shift_l2: float
    z_score: float
    drift_detected: bool
    drift_prob: float


class OnlineDriftDetector:
    """Unsupervised + latent-shift runtime dynamics drift detector on `phi_hat in R^32`.

    Learns the nominal moving baseline `(mu_phi, std_phi)` during an initial nominal
    warmup period (or explicit `calibrate_nominal(...)`), then monitors incoming `phi_hat`
    vectors to detect payload surges, mud-tire friction decay, or joint torque derating
    within seconds without requiring supervised drift labels.
    """

    def __init__(
        self,
        latent_dim: int = 32,
        warmup_steps: int = 10,
        z_threshold: float = 3.0,
        ema_alpha: float = 0.02,
    ) -> None:
        self.latent_dim = int(latent_dim)
        if self.latent_dim <= 0:
            raise ValueError(f"latent_dim must be positive, got {self.latent_dim}")
        self.warmup_steps = int(warmup_steps)
        if self.warmup_steps <= 0:
            raise ValueError(f"warmup_steps must be positive, got {self.warmup_steps}")
        self.z_threshold = float(z_threshold)
        if not math.isfinite(self.z_threshold) or self.z_threshold < 0.0:
            raise ValueError(f"z_threshold must be finite and >= 0, got {self.z_threshold}")
        self.ema_alpha = float(ema_alpha)
        if not math.isfinite(self.ema_alpha) or not (0.0 <= self.ema_alpha <= 1.0):
            raise ValueError(f"ema_alpha must be in [0, 1], got {self.ema_alpha}")

        self._nominal_samples: list[np.ndarray] = []
        self.nominal_mean: Optional[np.ndarray] = None
        self.nominal_std: Optional[np.ndarray] = None

    def reset(self) -> None:
        self._nominal_samples.clear()
        self.nominal_mean = None
        self.nominal_std = None

    def calibrate_nominal(self, phi_batch: np.ndarray) -> None:
        arr = np.asarray(phi_batch, dtype=np.float64)
        if arr.ndim == 1:
            if arr.shape != (self.latent_dim,):
                raise ValueError(f"Expected 1-D phi vector of shape ({self.latent_dim},), got {arr.shape}")
            arr = arr[None, :]
        elif arr.ndim == 2:
            if arr.shape[0] == 0 or arr.shape[1] != self.latent_dim:
                raise ValueError(
                    f"Expected nonempty 2-D phi_batch of shape (N, {self.latent_dim}) with N > 0, got {arr.shape}"
                )
        else:
            raise ValueError(f"Expected 1-D or 2-D phi_batch, got shape {arr.shape}")

        if not np.all(np.isfinite(arr)):
            raise ValueError("phi_batch must contain only finite values")

        mean = np.mean(arr, axis=0).astype(np.float32)
        std = np.maximum(1e-3, np.std(arr, axis=0)).astype(np.float32)
        if not (np.all(np.isfinite(mean)) and np.all(np.isfinite(std))):
            raise ValueError("Computed nominal baseline statistics are non-finite")

        self.nominal_mean = mean
        self.nominal_std = std

    def update(self, phi_hat: np.ndarray) -> DriftDetectionState:
        raw = np.asarray(phi_hat, dtype=np.float32)
        if raw.ndim == 2 and raw.shape == (1, self.latent_dim):
            raw = raw[0]
        if raw.ndim != 1 or raw.shape != (self.latent_dim,):
            raise ValueError(f"Expected phi_hat shape ({self.latent_dim},), got {raw.shape}")
        if not np.all(np.isfinite(raw)):
            raise ValueError("phi_hat must contain only finite values")

        phi = raw.copy()
        if self.nominal_mean is None or self.nominal_std is None:
            self._nominal_samples.append(phi.copy())
            if len(self._nominal_samples) >= self.warmup_steps:
                self.calibrate_nominal(np.stack(self._nominal_samples, axis=0))
            return DriftDetectionState(
                phi_hat=phi,
                latent_shift_l2=0.0,
                z_score=0.0,
                drift_detected=False,
                drift_prob=0.0,
            )

        diff = phi.astype(np.float64) - self.nominal_mean.astype(np.float64)
        l2_shift = float(np.linalg.norm(diff))
        z_vec = np.abs(diff) / self.nominal_std.astype(np.float64)
        z_score = float(np.sqrt(np.mean(z_vec * z_vec)))
        detected = z_score >= self.z_threshold
        logit = max(-60.0, min(60.0, -1.5 * (z_score - self.z_threshold)))
        prob = float(1.0 / (1.0 + math.exp(logit)))

        # Slowly adapt nominal baseline only when operating nominally
        if not detected and self.ema_alpha > 0.0:
            updated_mean = (
                (1.0 - self.ema_alpha) * self.nominal_mean.astype(np.float64)
                + self.ema_alpha * phi.astype(np.float64)
            ).astype(np.float32)
            if np.all(np.isfinite(updated_mean)):
                self.nominal_mean = updated_mean
        return DriftDetectionState(
            phi_hat=phi,
            latent_shift_l2=l2_shift,
            z_score=z_score,
            drift_detected=detected,
            drift_prob=prob,
        )


class DualScaleEmbodimentConditioner:
    """Builds `c_t^B = [mu_B (16D), phi_hat (32D)] in R^48` for memory retrieval & policy reuse."""

    def __init__(
        self,
        mu_16d: Union[np.ndarray, Sequence[float]],
        encoder: Optional[ProprioDynamicsEncoder] = None,
        normalize_mu: bool = False,
    ) -> None:
        self.mu_raw = np.asarray(mu_16d, dtype=np.float32).reshape(16)
        self.normalize_mu = bool(normalize_mu)
        self.encoder = encoder or ProprioDynamicsEncoder()
        self.encoder.eval()

    @classmethod
    def from_embodiment_id(
        cls,
        embodiment_id: str,
        cohort_yaml: Union[str, Path] = DEFAULT_COHORT_YAML,
        encoder: Optional[ProprioDynamicsEncoder] = None,
        normalize_mu: bool = False,
    ) -> "DualScaleEmbodimentConditioner":
        mu = load_embodiment_mu_16d(embodiment_id, cohort_yaml=cohort_yaml)
        return cls(mu_16d=mu, encoder=encoder, normalize_mu=normalize_mu)

    def build_condition_vector(
        self,
        history_window: Union[np.ndarray, torch.Tensor],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return `(c_t^B in R^48, phi_hat in R^32)` from `(200, 5)` proprioceptive history."""
        if isinstance(history_window, torch.Tensor):
            hist_np = history_window.detach().cpu().numpy().astype(np.float32)
        else:
            hist_np = np.asarray(history_window, dtype=np.float32)
        phi_hat = self.encoder.encode_numpy(hist_np)
        mu_vec = normalize_mu_16d(self.mu_raw) if self.normalize_mu else self.mu_raw
        if phi_hat.ndim == 1:
            c_t = np.concatenate([mu_vec, phi_hat], axis=0).astype(np.float32)
        else:
            mu_b = np.broadcast_to(mu_vec[None, :], (phi_hat.shape[0], 16))
            c_t = np.concatenate([mu_b, phi_hat], axis=-1).astype(np.float32)
        return c_t, phi_hat


def simulate_proprio_window(
    regime: str = "nominal",
    seed: int = 42,
    window_steps: int = 200,
) -> np.ndarray:
    """Generate realistic 100 Hz / 2 s proprioceptive window for nominal or runtime drift testing."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 2.0, window_steps, dtype=np.float32)
    vel_err = 0.08 + 0.03 * np.sin(2.0 * np.pi * 1.5 * t) + rng.normal(0.0, 0.015, size=window_steps)
    slip = 0.06 + 0.02 * np.cos(2.0 * np.pi * 2.0 * t) + rng.normal(0.0, 0.01, size=window_steps)
    m_z = 0.45 + 0.12 * np.sin(2.0 * np.pi * 6.0 * t) + rng.normal(0.0, 0.04, size=window_steps)
    m_omega = 0.22 + 0.06 * np.sin(2.0 * np.pi * 4.0 * t) + rng.normal(0.0, 0.02, size=window_steps)
    m_p = 110.0 + 10.0 * np.sin(2.0 * np.pi * 1.0 * t) + rng.normal(0.0, 4.0, size=window_steps)

    if regime == "payload_surge":
        # +35% payload surge activates halfway through window (or full window)
        step = (t >= 0.5).astype(np.float32)
        vel_err += 0.22 * step
        m_p += 75.0 * step
        m_z += 0.55 * step
    elif regime == "mud_tire_decay":
        step = (t >= 0.4).astype(np.float32)
        slip += 0.48 * step
        vel_err += 0.65 * step
        m_omega += 0.45 * step
        m_p += 35.0 * step
    elif regime == "torque_derate":
        step = (t >= 0.4).astype(np.float32)
        vel_err += 0.55 * step
        m_omega += 0.70 * step
        m_z += 0.90 * step
        m_p -= 30.0 * step
    elif regime != "nominal":
        raise ValueError(f"Unknown regime '{regime}'")

    win = np.stack(
        [
            np.maximum(0.0, vel_err),
            np.clip(slip, 0.0, 1.0),
            np.maximum(0.0, m_z),
            np.maximum(0.0, m_omega),
            np.maximum(0.0, m_p),
        ],
        axis=-1,
    ).astype(np.float32)
    return win


def _run_module_smoke() -> None:
    torch.manual_seed(42)
    enc = ProprioDynamicsEncoder()
    cond = DualScaleEmbodimentConditioner.from_embodiment_id("sc2i_agv_4wd4ws", encoder=enc)
    det = OnlineDriftDetector(latent_dim=32, warmup_steps=5, z_threshold=2.5)

    for i in range(6):
        w_nom = simulate_proprio_window("nominal", seed=100 + i)
        c_nom, phi_nom = cond.build_condition_vector(w_nom)
        st_nom = det.update(phi_nom)
        assert c_nom.shape == (48,) and phi_nom.shape == (32,)
        assert np.all(np.isfinite(c_nom))

    shifts = {}
    for regime in ("payload_surge", "mud_tire_decay", "torque_derate"):
        w_d = simulate_proprio_window(regime, seed=99)
        _, phi_d = cond.build_condition_vector(w_d)
        st_d = det.update(phi_d)
        shifts[regime] = (round(st_d.z_score, 2), st_d.drift_detected)
        assert st_d.drift_detected, f"Expected drift detection for {regime}, got {st_d}"

    print(f"[OK] proprio_dynamics smoke passed: c_t^B shape=(48,), drift_z_scores={shifts}, nominal_last_z={st_nom.z_score:.2f}")


if __name__ == "__main__":
    _run_module_smoke()
