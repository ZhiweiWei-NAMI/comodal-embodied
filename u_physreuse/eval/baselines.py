"""Five Competitive Baselines Suite for U-PhysReuse (Execution Plan Sec 5.2).

Implements clean, unified-interface baselines operating on `UniversalSceneSpec`,
`StandardFeatureBatch`, and `StepTelemetry` / `EpisodeTelemetry` with strict privilege
separation (zero ground-truth leakage to non-Oracle controllers):
  1. `OracleLowerBoundBaseline`: Oracle semantics + 3D elevation/slope projection +
     heading-aware MPPI costmap trajectory scoring.
  2. `CompressedJPEGRegressorBaseline`: Strictly byte-budgeted JPEG aerial crops
     (10 / 20 / 50 KB) + unified 16-D descriptor + online self-supervised regressor
     fitted strictly from time-aligned proprioception (never simulator latent targets).
  3. `Slow3DFieldBaseline`: Splatblox-style explicit 3D `(x, y, z)` voxel feature field
     modeling 1-2 Hz map update lag and heading-aligned blind-zone staleness.
  4. `CollabBEVTranslatorBaseline`: STAMP/CodeAlign-style BEV/semantic protocol
     translator adapted to terrain risk regression without 3D-anchor physical-outcome FFM.
  5. `ModelFreeMorphologyBaseline`: PME-PPO-style direct `pi(a | o, mu_B)` policy +
     true queued PIVOT-style second-scale VLM observation-to-action latency model.
"""

from __future__ import annotations

import io
import math
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from u_physreuse.alignment.ffm_pq8_aligner import StandardFeatureBatch
from u_physreuse.eval.griffin_perturbations import ClosedLoopMetricsAggregator, EpisodeTelemetry
from u_physreuse.memory.proprio_dynamics import load_embodiment_mu_16d, normalize_mu_16d
from u_physreuse.perception.midlayer_extractor import CameraExtrinsicsIntrinsics
from u_physreuse.sim.mujoco_traps_builder import StepTelemetry
from u_physreuse.sim.universal_scene import CameraSpec, TrapZoneSpec, U_ASSETS_ROOT, UniversalSceneSpec

DEFAULT_SCENE_JSON = U_ASSETS_ROOT / "scenes" / "cross_umwelt_offroad_v1.scene.json"
DEFAULT_RENDERS_DIR = U_ASSETS_ROOT / "renders"
JPEG_DESCRIPTOR_DIM = 16


# ---------------------------------------------------------------------------
# Sanitized Observation / Decision Contracts (Zero GT Leakage)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class OracleZoneProjection:
    """Sanitized public semantics + 3D geometry projection (ONLY for OracleLowerBoundBaseline).

    Contains ZERO `zone_id` strings and ZERO latent physical properties (`surface_mu`,
    `bending_stiffness`, `moisture_fraction`, hazard flags).
    """

    oracle_semantic: str
    center_xyz: Tuple[float, float, float]
    size_xyz: Tuple[float, float, float]
    geometry_type: str
    slope_deg: float = 0.0

    @classmethod
    def from_trap_zone(cls, zone: TrapZoneSpec) -> "OracleZoneProjection":
        return cls(
            oracle_semantic=str(zone.oracle_semantic),
            center_xyz=tuple(float(v) for v in zone.center_xyz),
            size_xyz=tuple(float(v) for v in zone.size_xyz),
            geometry_type=str(zone.geometry_type),
            slope_deg=float(zone.slope_deg),
        )


@dataclass
class BaselineObservation:
    """Unified sanitized runtime observation passed to competitive baselines."""

    sim_time_s: float
    robot_pos_xyz: Tuple[float, float, float]
    robot_vel_xyz: Tuple[float, float, float]
    goal_xyz: Tuple[float, float, float]
    mu_16d: np.ndarray  # (16,) static morphology vector
    robot_yaw_rad: float = 0.0
    oracle_geometry_map: Sequence[OracleZoneProjection] = ()  # Populated ONLY for OracleLowerBoundBaseline
    telemetry: Optional[StepTelemetry] = None  # Sanitized proprioception (active_zone_id=None)
    aerial_rgb_crop: Optional[np.ndarray] = None  # Pose-indexed (H, W, 3) uint8
    aerial_feature_batch: Optional[StandardFeatureBatch] = None  # Sanitized inference-only features
    terrain_height_fn: Optional[Callable[[float, float], float]] = None


@dataclass
class BaselineDecision:
    """Unified control + terrain risk prediction output from any baseline."""

    target_vel_mps: float
    target_yaw_rate_rad: float
    predicted_risk_4d: np.ndarray  # [mu_hat, stiffness_hat, moisture_hat, slip_risk_hat]
    control_hz_effective: float
    comm_bytes_used: int
    decision_latency_ms: float
    mode_note: str = ""


def _wrap_angle(angle_rad: float) -> float:
    return float((angle_rad + math.pi) % (2.0 * math.pi) - math.pi)


def _clip_risk_4d(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32).reshape(4)
    return np.array(
        [
            float(np.clip(a[0], 0.05, 1.20)),  # surface_mu
            float(max(0.0, a[1])),             # bending_stiffness (N/m)
            float(np.clip(a[2], 0.0, 1.0)),    # moisture
            float(np.clip(a[3], 0.0, 1.0)),    # slip_risk
        ],
        dtype=np.float32,
    )


def _sanitize_telemetry_for_controller(tel: Optional[StepTelemetry]) -> Optional[StepTelemetry]:
    """Strip simulator privileged `active_zone_id` and ground-truth `drift_active` before passing to controllers."""
    if tel is None:
        return None
    return StepTelemetry(
        sim_time_s=float(tel.sim_time_s),
        pos_xyz=tuple(float(v) for v in tel.pos_xyz),
        vel_xyz=tuple(float(v) for v in tel.vel_xyz),
        active_zone_id=None,
        slip_ratio=float(tel.slip_ratio),
        imu_z_accel=float(tel.imu_z_accel),
        gyro_norm=float(tel.gyro_norm),
        power_proxy_w=float(tel.power_proxy_w),
        drift_active=False,
    )


def _sanitize_feature_batch_for_inference(
    batch: Optional[StandardFeatureBatch],
) -> Optional[StandardFeatureBatch]:
    """Strip privileged semantics, latent targets, and trap-identifying IDs before runtime inference."""
    if batch is None:
        return None
    n = batch.num_samples
    # Strictly exclude patch_pair_id, sample_id, hazard_label, and any trap/zone metadata strings
    allowed_extras = {
        k: v.copy() if isinstance(v, np.ndarray) else v
        for k, v in batch.extras.items()
        if k in ("roi_crop", "mu_16d", "embodiment_id", "goal_xyz", "robot_vel_xyz")
    }
    return StandardFeatureBatch(
        anchor_xyz=batch.anchor_xyz.copy(),
        anchor_radius=batch.anchor_radius.copy(),
        region_feat=batch.region_feat.copy(),
        modality=batch.modality.copy(),
        oracle_semantic=np.array(["unknown"] * n, dtype=str),
        latent_phys_targets=np.zeros((n, 4), dtype=np.float32),
        view_angle_deg=batch.view_angle_deg.copy(),
        altitude_m=batch.altitude_m.copy(),
        run_id=np.array(["eval_run"] * n, dtype=str),
        site_id=np.array(["eval_site"] * n, dtype=str),
        extras=allowed_extras,
    )


def _extract_target_valid_mask(batch: StandardFeatureBatch) -> np.ndarray:
    """Return `(N, 4)` boolean target validity mask from top-level attribute and/or `extras`."""
    n = batch.num_samples
    mask = np.isfinite(batch.latent_phys_targets)
    candidates = [
        getattr(batch, "latent_phys_valid_mask", None),
        batch.extras.get("latent_phys_valid_mask"),
        batch.extras.get("latent_phys_mask"),
    ]
    for raw_mask in candidates:
        if raw_mask is None:
            continue
        m = np.asarray(raw_mask, dtype=bool)
        if m.shape != (n, 4):
            raise ValueError(f"Target validity mask must have shape ({n}, 4), got {m.shape}")
        mask = mask & m
    if n > 0 and not np.any(mask):
        raise ValueError("Training batch has 0 valid target entries after applying latent_phys_valid_mask.")
    return mask


def _encode_jpeg_under_budget(image_rgb: np.ndarray, budget_bytes: int) -> Tuple[np.ndarray, int]:
    """Compress RGB crop into JPEG strictly `<= budget_bytes` and return decoded RGB + byte count."""
    arr = np.asarray(image_rgb, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) uint8 RGB image, got {arr.shape}")
    if budget_bytes <= 0:
        raise ValueError(f"budget_bytes must be > 0, got {budget_bytes}")
    pil = Image.fromarray(arr)
    w, h = pil.size

    candidate_sizes: List[Tuple[int, int]] = []
    for scale in (1.0, 0.75, 0.5, 0.35, 0.25, 0.16, 0.10):
        sz = (max(8, int(round(w * scale))), max(8, int(round(h * scale))))
        if sz not in candidate_sizes:
            candidate_sizes.append(sz)
    for fixed_sz in ((16, 16), (8, 8), (4, 4)):
        if fixed_sz not in candidate_sizes:
            candidate_sizes.append(fixed_sz)

    for tw, th in candidate_sizes:
        img_s = pil if (tw, th) == (w, h) else pil.resize((tw, th), Image.BILINEAR)
        lo_q, hi_q = 1, 92
        best_bytes: Optional[bytes] = None
        while lo_q <= hi_q:
            mid_q = (lo_q + hi_q) // 2
            buf = io.BytesIO()
            img_s.save(buf, format="JPEG", quality=mid_q, optimize=True)
            data = buf.getvalue()
            if len(data) <= budget_bytes:
                best_bytes = data
                lo_q = mid_q + 1
            else:
                hi_q = mid_q - 1
        if best_bytes is not None:
            with Image.open(io.BytesIO(best_bytes)) as dec:
                dec_rgb = np.asarray(dec.convert("RGB"), dtype=np.uint8)
            return dec_rgb, len(best_bytes)

    raise ValueError(
        f"budget_bytes={budget_bytes} is too small to encode even a minimal 4x4 JPEG of this image."
    )


def _nominal_heading_cmd(
    pos_xyz: Tuple[float, float, float],
    goal_xyz: Tuple[float, float, float],
    current_yaw_rad: float = 0.0,
) -> float:
    """Proportional yaw-rate command (rad/s) steering `current_yaw_rad` toward `goal_xyz`."""
    dx = float(goal_xyz[0]) - float(pos_xyz[0])
    dy = float(goal_xyz[1]) - float(pos_xyz[1])
    if math.hypot(dx, dy) < 1e-4:
        return 0.0
    desired_yaw = math.atan2(dy, dx)
    err = _wrap_angle(desired_yaw - float(current_yaw_rad))
    return float(np.clip(1.5 * err, -0.8, 0.8))


def _zone_contains_xy(
    zone: Union[TrapZoneSpec, OracleZoneProjection],
    x: float,
    y: float,
    margin_m: float = 0.0,
) -> bool:
    hx = 0.5 * float(zone.size_xyz[0]) + margin_m
    hy = 0.5 * float(zone.size_xyz[1]) + margin_m
    return abs(x - float(zone.center_xyz[0])) <= hx and abs(y - float(zone.center_xyz[1])) <= hy


def _scene_terrain_height(scene: UniversalSceneSpec, x: float, y: float) -> float:
    """Compute approximate terrain elevation z(x, y) from scene trap ramps/zones."""
    for z in scene.trap_zones:
        if z.geometry_type == "slope_ramp" and _zone_contains_xy(z, x, y):
            hx = max(1e-3, 0.5 * float(z.size_xyz[0]))
            rel_x = abs(x - float(z.center_xyz[0]))
            frac = max(0.0, 1.0 - rel_x / hx)
            return float(z.center_xyz[2]) + float(z.size_xyz[2]) * frac
    return 0.0


def _proprio_to_self_supervised_target(slip_ratio: float, gyro_norm: float) -> np.ndarray:
    """Canonical self-supervised target construction shared by offline fit & online updates."""
    s = float(np.clip(slip_ratio, 0.0, 1.0))
    g = max(0.0, float(gyro_norm))
    obs_mu = max(0.15, 0.85 - 0.70 * s)
    obs_stiff = max(0.0, g * 40.0)
    obs_moist = float(np.clip(s * 0.8, 0.0, 1.0))
    obs_slip = s
    return np.array([obs_mu, obs_stiff, obs_moist, obs_slip], dtype=np.float32)


def _validate_mu_16d(mu_16d: Any) -> np.ndarray:
    arr = np.asarray(mu_16d, dtype=np.float32).reshape(-1)
    if arr.shape != (16,) or not np.all(np.isfinite(arr)):
        raise ValueError(f"mu_16d must be a finite 16-D vector, got shape {arr.shape}")
    return arr


class BaseCompetitiveMethod(ABC):
    """Abstract unified interface for all 5 Sec 5.2 baselines."""

    name: str = "base"
    is_fitted: bool = False
    _fitted_site_runs: Tuple[Tuple[str, str], ...] = ()

    def _record_fitted_split(self, train_batch: StandardFeatureBatch) -> None:
        pairs = sorted(set(zip(train_batch.site_id.tolist(), train_batch.run_id.tolist())))
        self._fitted_site_runs = tuple((str(s), str(r)) for s, r in pairs)

    def reset(self) -> None:
        pass

    def fit(self, train_batch: StandardFeatureBatch, **kwargs: Any) -> Dict[str, float]:
        self._record_fitted_split(train_batch)
        self.is_fitted = True
        return {}

    @abstractmethod
    def predict_terrain_risk(self, batch: StandardFeatureBatch) -> np.ndarray:
        """Predict `(N, 4)` `[mu_hat, stiffness_hat, moisture_hat, slip_risk_hat]`."""

    @abstractmethod
    def act(self, obs: BaselineObservation) -> BaselineDecision:
        """Compute closed-loop velocity/steering decision and risk estimate."""


# ---------------------------------------------------------------------------
# 1. Oracle Lower Bound (Oracle Semantics + 3D Geometry + MPPI Costmap)
# ---------------------------------------------------------------------------

class OracleLowerBoundBaseline(BaseCompetitiveMethod):
    """Oracle semantics + 3D elevation/slope geometry + heading-aware MPPI trajectory scoring."""

    name = "oracle_lower_bound"
    is_fitted = True

    def __init__(
        self,
        mode: str = "conservative_geometry",
        num_rollouts: int = 25,
        horizon_steps: int = 12,
        dt_s: float = 0.20,
        seed: int = 0,
    ) -> None:
        if mode not in ("conservative_geometry", "optimistic_flat"):
            raise ValueError(f"Unknown mode '{mode}'")
        if int(num_rollouts) < 1:
            raise ValueError(f"num_rollouts must be >= 1, got {num_rollouts}")
        self.mode = mode
        self.num_rollouts = int(num_rollouts)
        self.horizon_steps = int(horizon_steps)
        self.dt_s = float(dt_s)
        self.rng = np.random.default_rng(seed)
        self.is_fitted = True
        self._last_eval_rollouts: int = 0

    def _semantic_geom_prior(
        self,
        oracle_semantic: str,
        geom_height_m: float = 0.0,
        slope_deg: float = 0.0,
    ) -> Tuple[np.ndarray, float]:
        sem = oracle_semantic.lower()
        if "grass" in sem or "bush" in sem:
            if self.mode == "conservative_geometry" and geom_height_m >= 0.45:
                return np.array([0.65, 900.0, 0.25, 0.55], dtype=np.float32), 250.0
            return np.array([0.70, 200.0, 0.20, 0.20], dtype=np.float32), 8.0
        if "mud" in sem or "dirt" in sem:
            return np.array([0.75, 0.0, 0.12, 0.08], dtype=np.float32), 0.0
        if "gravel" in sem or "slope" in sem:
            s_cost = 4.0 + 0.4 * max(0.0, slope_deg)
            return np.array([0.68, 0.0, 0.10, 0.22], dtype=np.float32), s_cost
        return np.array([0.60, 0.0, 0.30, 0.30], dtype=np.float32), 2.5

    def predict_terrain_risk(self, batch: StandardFeatureBatch) -> np.ndarray:
        if batch.num_samples == 0:
            return np.zeros((0, 4), dtype=np.float32)
        preds = []
        for sem in batch.oracle_semantic.tolist():
            h = 0.62 if "grass" in str(sem).lower() else 0.0
            slope = 17.5 if ("gravel" in str(sem).lower() or "slope" in str(sem).lower()) else 0.0
            risk, _ = self._semantic_geom_prior(str(sem), h, slope)
            preds.append(risk)
        return np.stack(preds, axis=0)

    def act(self, obs: BaselineObservation) -> BaselineDecision:
        t0 = time.perf_counter()
        mu = _validate_mu_16d(obs.mu_16d)
        px, py, _ = obs.robot_pos_xyz
        gx, gy, _ = obs.goal_xyz
        max_v = float(mu[7])

        nom_yaw_rate = _nominal_heading_cmd(obs.robot_pos_xyz, obs.goal_xyz, obs.robot_yaw_rad)
        v_cap = min(2.4, max_v)
        if self.num_rollouts == 1:
            candidates: List[Tuple[float, float]] = [(v_cap, nom_yaw_rate)]
        else:
            n_v = max(2, int(round(math.sqrt(self.num_rollouts))))
            n_w = max(1, int(math.ceil(self.num_rollouts / n_v)))
            cand_v = np.linspace(0.0, v_cap, n_v)
            cand_w = np.linspace(-0.8, 0.8, n_w) if n_w > 1 else np.array([nom_yaw_rate])
            full_grid = [(float(v), float(w)) for v in cand_v for w in cand_w]
            if len(full_grid) > self.num_rollouts:
                sel = np.round(np.linspace(0, len(full_grid) - 1, num=self.num_rollouts)).astype(int)
                candidates = [full_grid[int(i)] for i in sel]
            else:
                candidates = full_grid
        self._last_eval_rollouts = len(candidates)

        best_total_cost = float("inf")
        best_obstacle_cost = 0.0
        best_v, best_w = 0.0, 0.0
        default_risk = np.array([0.70, 0.0, 0.15, 0.15], dtype=np.float32)
        best_risk = default_risk.copy()

        for v, w in candidates:
            x_s, y_s = float(px), float(py)
            yaw_s = float(obs.robot_yaw_rad)
            obstacle_cost = 0.0
            cand_risk = default_risk.copy()
            cand_nearest_dist = float("inf")

            for _ in range(self.horizon_steps):
                yaw_s = _wrap_angle(yaw_s + float(w) * self.dt_s)
                x_s += float(v) * math.cos(yaw_s) * self.dt_s
                y_s += float(v) * math.sin(yaw_s) * self.dt_s
                for z in obs.oracle_geometry_map:
                    if _zone_contains_xy(z, x_s, y_s, margin_m=0.3):
                        r4, z_cost = self._semantic_geom_prior(z.oracle_semantic, z.size_xyz[2], z.slope_deg)
                        obstacle_cost += z_cost
                        d_cur = math.hypot(x_s - px, y_s - py)
                        if d_cur < 5.0 and d_cur < cand_nearest_dist:
                            cand_nearest_dist = d_cur
                            cand_risk = r4

            dist_goal = math.hypot(gx - x_s, gy - y_s)
            heading_pen = 2.0 * abs(float(w) - nom_yaw_rate)
            total_cost = obstacle_cost + 3.0 * dist_goal + heading_pen - 0.5 * float(v)
            if total_cost < best_total_cost:
                best_total_cost = total_cost
                best_obstacle_cost = obstacle_cost
                best_v, best_w = float(v), float(w)
                best_risk = cand_risk.copy()

        # Apply stop criterion strictly to obstacle/collision cost (never goal distance!)
        if best_obstacle_cost >= 200.0:
            best_v = 0.0
            best_w = 0.0

        dt_ms = (time.perf_counter() - t0) * 1000.0
        return BaselineDecision(
            target_vel_mps=best_v,
            target_yaw_rate_rad=best_w,
            predicted_risk_4d=_clip_risk_4d(best_risk),
            control_hz_effective=20.0,
            comm_bytes_used=0,
            decision_latency_ms=dt_ms,
            mode_note=f"oracle_{self.mode}",
        )


# ---------------------------------------------------------------------------
# 2. Compressed JPEG + Online Self-Supervised Regressor (WVN / FLINT / Fortin)
# ---------------------------------------------------------------------------

class CompressedJPEGRegressorBaseline(BaseCompetitiveMethod):
    """Strictly byte-budgeted JPEG aerial crop (10/20/50 KB) + online self-supervised regressor.

    Uses ONE unified byte-limited JPEG encode/decode + 16-D visual descriptor across
    `fit()`, `predict_terrain_risk()`, and `act()`, and fits exclusively from time-aligned
    proprioception (never simulator ground-truth `latent_phys_targets`).
    """

    name = "compressed_jpeg_regressor"

    def __init__(
        self,
        byte_budget: int = 10_000,
        feature_dim: int = JPEG_DESCRIPTOR_DIM,
        lr: float = 0.05,
        l2_reg: float = 1e-2,
        seed: int = 42,
    ) -> None:
        if int(feature_dim) != JPEG_DESCRIPTOR_DIM:
            raise ValueError(
                f"CompressedJPEGRegressorBaseline requires feature_dim == {JPEG_DESCRIPTOR_DIM}, got {feature_dim}"
            )
        self.byte_budget = int(byte_budget)
        self.feature_dim = JPEG_DESCRIPTOR_DIM
        self.lr = float(lr)
        self.l2_reg = float(l2_reg)
        self.rng = np.random.default_rng(seed)

        self.weights = np.zeros((self.feature_dim, 4), dtype=np.float32)
        self.weights[0, 0] = 0.65  # nominal mu prior
        self.weights[0, 3] = 0.15  # nominal slip_risk prior
        self._init_weights = self.weights.copy()
        self.is_fitted = False

        self._last_feat: Optional[np.ndarray] = None
        self.online_updates = 0
        self.last_jpeg_bytes = 0

    def reset(self) -> None:
        """Restore freshly snapshotted pre-episode weights so episodes are order-independent."""
        self.weights = self._init_weights.copy()
        self._last_feat = None
        self.online_updates = 0
        self.last_jpeg_bytes = 0

    @staticmethod
    def _extract_jpeg_visual_stats(rgb_crop: np.ndarray) -> np.ndarray:
        """Compute lightweight 16-D color + texture descriptors from decoded JPEG crop."""
        arr = rgb_crop.astype(np.float32) / 255.0
        means = arr.mean(axis=(0, 1))
        stds = arr.std(axis=(0, 1))
        lum = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
        gx = float(np.abs(np.diff(lum, axis=1)).mean()) if lum.shape[1] > 1 else 0.0
        gy = float(np.abs(np.diff(lum, axis=0)).mean()) if lum.shape[0] > 1 else 0.0
        hist, _ = np.histogram(lum, bins=7, range=(0.0, 1.0))
        hist_n = hist.astype(np.float32) / max(1.0, float(hist.sum()))
        feat = np.concatenate(
            [
                np.array([1.0], dtype=np.float32),
                means.astype(np.float32),
                stds.astype(np.float32),
                np.array([gx, gy], dtype=np.float32),
                hist_n,
            ],
            axis=0,
        )
        assert feat.shape == (JPEG_DESCRIPTOR_DIM,)
        return feat.astype(np.float32)

    def _encode_and_extract_batch(self, crops: Sequence[np.ndarray]) -> Tuple[np.ndarray, List[int]]:
        feats: List[np.ndarray] = []
        byte_counts: List[int] = []
        for crop in crops:
            dec_rgb, n_bytes = _encode_jpeg_under_budget(crop, self.byte_budget)
            feats.append(self._extract_jpeg_visual_stats(dec_rgb))
            byte_counts.append(n_bytes)
        if not feats:
            return np.zeros((0, self.feature_dim), dtype=np.float32), []
        return np.stack(feats, axis=0), byte_counts

    @staticmethod
    def _extract_crops_for_batch(
        batch: StandardFeatureBatch,
        rgb_crops: Optional[Sequence[np.ndarray]] = None,
    ) -> Sequence[np.ndarray]:
        crops = rgb_crops if rgb_crops is not None else batch.extras.get("roi_crop")
        if crops is None:
            raise ValueError(
                "CompressedJPEGRegressorBaseline requires paired RGB crops via `rgb_crops` or `batch.extras['roi_crop']`."
            )
        if len(crops) != batch.num_samples:
            raise ValueError(f"RGB crop count ({len(crops)}) != batch size ({batch.num_samples})")
        return crops

    @staticmethod
    def _extract_proprio_targets(
        batch: StandardFeatureBatch,
        proprio_telemetry: Optional[Sequence[StepTelemetry]] = None,
        proprio_slip_gyro: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Build self-supervised training targets strictly from time-aligned proprioception."""
        if proprio_telemetry is not None:
            if len(proprio_telemetry) != batch.num_samples:
                raise ValueError(f"proprio_telemetry length ({len(proprio_telemetry)}) != N ({batch.num_samples})")
            return np.stack(
                [_proprio_to_self_supervised_target(t.slip_ratio, t.gyro_norm) for t in proprio_telemetry],
                axis=0,
            )

        sg = proprio_slip_gyro if proprio_slip_gyro is not None else batch.extras.get("proprio_slip_gyro")
        if sg is None:
            raise ValueError(
                "CompressedJPEGRegressorBaseline.fit() requires time-aligned training proprioception "
                "(`proprio_telemetry` or `proprio_slip_gyro` in kwargs / batch.extras) — never simulator latent targets."
            )
        sg_arr = np.asarray(sg, dtype=np.float32)
        if sg_arr.shape != (batch.num_samples, 2) or not np.all(np.isfinite(sg_arr)):
            raise ValueError(f"proprio_slip_gyro must be finite ({batch.num_samples}, 2), got {sg_arr.shape}")
        return np.stack(
            [_proprio_to_self_supervised_target(float(r[0]), float(r[1])) for r in sg_arr],
            axis=0,
        )

    def fit(
        self,
        train_batch: StandardFeatureBatch,
        rgb_crops: Optional[Sequence[np.ndarray]] = None,
        proprio_telemetry: Optional[Sequence[StepTelemetry]] = None,
        proprio_slip_gyro: Optional[np.ndarray] = None,
        **kwargs: Any,
    ) -> Dict[str, float]:
        if train_batch.num_samples == 0:
            raise ValueError("Cannot fit CompressedJPEGRegressorBaseline on an empty batch.")
        crops = self._extract_crops_for_batch(train_batch, rgb_crops=rgb_crops)
        X, byte_counts = self._encode_and_extract_batch(crops)
        Y = self._extract_proprio_targets(
            train_batch, proprio_telemetry=proprio_telemetry, proprio_slip_gyro=proprio_slip_gyro
        )
        xtx = X.T @ X + self.l2_reg * np.eye(self.feature_dim, dtype=np.float32)
        self.weights = np.linalg.solve(xtx, X.T @ Y).astype(np.float32)
        self._init_weights = self.weights.copy()
        self._record_fitted_split(train_batch)
        self.is_fitted = True
        pred = X @ self.weights
        mse = float(np.mean((pred - Y) ** 2))
        return {"train_mse": mse, "max_jpeg_bytes": float(max(byte_counts))}

    def predict_terrain_risk(
        self,
        batch: StandardFeatureBatch,
        rgb_crops: Optional[Sequence[np.ndarray]] = None,
    ) -> np.ndarray:
        if batch.num_samples == 0:
            return np.zeros((0, 4), dtype=np.float32)
        crops = self._extract_crops_for_batch(batch, rgb_crops=rgb_crops)
        X, _ = self._encode_and_extract_batch(crops)
        raw = X @ self.weights
        return np.stack([_clip_risk_4d(row) for row in raw], axis=0)

    def update_online(self, feat_16d: np.ndarray, telemetry: StepTelemetry) -> None:
        """Online WVN/FLINT self-supervised regression step from actual robot contact."""
        target = _proprio_to_self_supervised_target(telemetry.slip_ratio, telemetry.gyro_norm)
        pred = feat_16d @ self.weights
        err = pred - target
        grad = np.outer(feat_16d, err) + self.l2_reg * self.weights
        self.weights -= self.lr * grad
        self.online_updates += 1

    def act(self, obs: BaselineObservation) -> BaselineDecision:
        t0 = time.perf_counter()
        mu = _validate_mu_16d(obs.mu_16d)
        if obs.aerial_rgb_crop is not None:
            dec_rgb, n_bytes = _encode_jpeg_under_budget(obs.aerial_rgb_crop, self.byte_budget)
            self.last_jpeg_bytes = n_bytes
            feat = self._extract_jpeg_visual_stats(dec_rgb)
            if obs.telemetry is not None and self._last_feat is not None:
                self.update_online(self._last_feat, obs.telemetry)
            self._last_feat = feat
            risk = _clip_risk_4d(feat @ self.weights)
        else:
            # Missing frame: 0 bytes transmitted, skip online update, do not train on bias-only vector
            self.last_jpeg_bytes = 0
            self._last_feat = None
            risk = _clip_risk_4d(self._init_weights[0])

        max_v = float(mu[7])
        speed_scale = float(np.clip(1.0 - 0.75 * risk[3], 0.25, 1.0))
        target_v = min(max_v, 1.8 * speed_scale)
        yaw_rate = _nominal_heading_cmd(obs.robot_pos_xyz, obs.goal_xyz, obs.robot_yaw_rad)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return BaselineDecision(
            target_vel_mps=target_v,
            target_yaw_rate_rad=yaw_rate,
            predicted_risk_4d=risk,
            control_hz_effective=14.7,
            comm_bytes_used=self.last_jpeg_bytes,
            decision_latency_ms=dt_ms,
            mode_note=f"jpeg_{self.byte_budget}B_updates{self.online_updates}",
        )


# ---------------------------------------------------------------------------
# 3. Slow 3D Field Baseline (Splatblox / LUDVIG 1-2 Hz explicit 3D voxel field)
# ---------------------------------------------------------------------------

class Slow3DFieldBaseline(BaseCompetitiveMethod):
    """Splatblox-style explicit 3D `(x, y, z)` feature field modeling 1-2 Hz map lag & blind-zone staleness."""

    name = "slow_3d_field"

    def __init__(
        self,
        map_update_hz: float = 1.5,
        voxel_size_m: float = 1.0,
        blind_lookahead_m: float = 4.0,
        l2_reg: float = 1e-1,
    ) -> None:
        self.map_update_hz = float(map_update_hz)
        self.rebuild_period_s = 1.0 / max(0.2, self.map_update_hz)
        self.voxel_size_m = float(voxel_size_m)
        self.blind_lookahead_m = float(blind_lookahead_m)
        self.l2_reg = float(l2_reg)

        self._proj_w: Optional[np.ndarray] = None
        self._voxel_grid: Dict[Tuple[int, int, int], np.ndarray] = {}
        self._last_rebuild_t: float = -1e9
        self._last_map_robot_xy: Tuple[float, float] = (0.0, 0.0)
        self.is_fitted = False

    def reset(self) -> None:
        self._voxel_grid.clear()
        self._last_rebuild_t = -1e9
        self._last_map_robot_xy = (0.0, 0.0)

    def _voxel_key(self, x: float, y: float, z: float) -> Tuple[int, int, int]:
        return (
            int(math.floor(x / self.voxel_size_m)),
            int(math.floor(y / self.voxel_size_m)),
            int(math.floor(z / self.voxel_size_m)),
        )

    def fit(self, train_batch: StandardFeatureBatch, **kwargs: Any) -> Dict[str, float]:
        if train_batch.num_samples == 0:
            raise ValueError("Cannot fit Slow3DFieldBaseline on an empty batch.")
        mask = _extract_target_valid_mask(train_batch)
        X = train_batch.region_feat.astype(np.float32)
        X_aug = np.concatenate([X, np.ones((X.shape[0], 1), dtype=np.float32)], axis=1)
        Y = train_batch.latent_phys_targets.astype(np.float32)
        d = X_aug.shape[1]
        proj_w = np.zeros((d, 4), dtype=np.float32)
        sq_errs: List[np.ndarray] = []
        for ch in range(4):
            valid_idx = mask[:, ch]
            if not np.any(valid_idx):
                continue
            xc = X_aug[valid_idx]
            yc = Y[valid_idx, ch]
            xtx = xc.T @ xc + self.l2_reg * np.eye(d, dtype=np.float32)
            proj_w[:, ch] = np.linalg.solve(xtx, xc.T @ yc).astype(np.float32)
            sq_errs.append((xc @ proj_w[:, ch] - yc) ** 2)
        self._proj_w = proj_w
        self._record_fitted_split(train_batch)
        self.is_fitted = True
        mse = float(np.mean(np.concatenate(sq_errs))) if sq_errs else 0.0
        return {"train_mse": mse}

    def predict_terrain_risk(self, batch: StandardFeatureBatch) -> np.ndarray:
        if batch.num_samples == 0:
            return np.zeros((0, 4), dtype=np.float32)
        if self._proj_w is None:
            raise RuntimeError("Slow3DFieldBaseline must be fitted before predict_terrain_risk().")
        X = batch.region_feat.astype(np.float32)
        X_aug = np.concatenate([X, np.ones((X.shape[0], 1), dtype=np.float32)], axis=1)
        raw = X_aug @ self._proj_w
        return np.stack([_clip_risk_4d(r) for r in raw], axis=0)

    def act(self, obs: BaselineObservation) -> BaselineDecision:
        t0 = time.perf_counter()
        mu = _validate_mu_16d(obs.mu_16d)
        px, py, pz = obs.robot_pos_xyz
        vx, vy, _ = obs.robot_vel_xyz
        speed = math.hypot(vx, vy)
        stale_dt = obs.sim_time_s - self._last_rebuild_t

        rebuilt = False
        if stale_dt >= self.rebuild_period_s:
            self._last_rebuild_t = obs.sim_time_s
            self._last_map_robot_xy = (px, py)
            rebuilt = True
            # Strictly consume sanitized inference features (NEVER privileged oracle zones!)
            if obs.aerial_feature_batch is not None and obs.aerial_feature_batch.num_samples > 0:
                preds = self.predict_terrain_risk(obs.aerial_feature_batch)
                for xyz, r4 in zip(obs.aerial_feature_batch.anchor_xyz, preds):
                    vk_3d = self._voxel_key(float(xyz[0]), float(xyz[1]), float(xyz[2]))
                    self._voxel_grid[vk_3d] = r4

        # Project configured `blind_lookahead_m` along current robot heading and query terrain height
        look_dist = max(self.blind_lookahead_m, speed * self.rebuild_period_s)
        look_x = px + look_dist * math.cos(float(obs.robot_yaw_rad))
        look_y = py + look_dist * math.sin(float(obs.robot_yaw_rad))
        look_z = float(obs.terrain_height_fn(look_x, look_y)) if obs.terrain_height_fn is not None else float(pz)
        ix, iy, iz = self._voxel_key(look_x, look_y, look_z)
        # Check exact terrain-height voxel first, then iz-1 to align ramp crest (1.01m) with anchor centroid (0.505m)
        matched_risk: Optional[np.ndarray] = None
        for dz in (0, -1):
            cand_vk = (ix, iy, iz + dz)
            if cand_vk in self._voxel_grid:
                matched_risk = self._voxel_grid[cand_vk]
                break
        if matched_risk is not None:
            risk = matched_risk
            blind_zone = False
        else:
            risk = np.array([0.60, 0.0, 0.20, 0.22], dtype=np.float32)
            blind_zone = True

        max_v = float(mu[7])
        target_v = min(max_v, 1.5 * float(np.clip(1.0 - 0.6 * risk[3], 0.3, 1.0)))
        yaw_rate = _nominal_heading_cmd(obs.robot_pos_xyz, obs.goal_xyz, obs.robot_yaw_rad)
        sim_latency_ms = max((time.perf_counter() - t0) * 1000.0, self.rebuild_period_s * 1000.0)
        return BaselineDecision(
            target_vel_mps=target_v,
            target_yaw_rate_rad=yaw_rate,
            predicted_risk_4d=_clip_risk_4d(risk),
            control_hz_effective=self.map_update_hz,
            comm_bytes_used=32_768,
            decision_latency_ms=sim_latency_ms,
            mode_note=f"splatblox_{self.map_update_hz:.1f}Hz_rebuilt={rebuilt}_blind={blind_zone}",
        )


# ---------------------------------------------------------------------------
# 4. Collab BEV Translator (STAMP / CodeAlign LFM without 3D-Anchor FFM)
# ---------------------------------------------------------------------------

class _BEVTranslatorNet(nn.Module):
    def __init__(self, in_dim: int, bev_dim: int = 64, num_sem_classes: int = 4) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_dim + 3, 128),
            nn.GELU(),
            nn.Linear(128, bev_dim),
        )
        self.risk_head = nn.Linear(bev_dim, 4)
        self.sem_head = nn.Linear(bev_dim, max(2, int(num_sem_classes)))

    def forward(self, feat: torch.Tensor, xy_alt: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.proj(torch.cat([feat, xy_alt], dim=-1))
        risk = self.risk_head(z)
        sem_logits = self.sem_head(z)
        return z, risk, sem_logits


class CollabBEVTranslatorBaseline(BaseCompetitiveMethod):
    """STAMP/CodeAlign-style 2D BEV/semantic protocol translator (no 3D-anchor FFM)."""

    name = "collab_bev_translator"

    def __init__(self, bev_dim: int = 64, lr: float = 2e-3, seed: int = 42) -> None:
        self.bev_dim = int(bev_dim)
        self.lr = float(lr)
        self.seed = int(seed)
        self.net: Optional[_BEVTranslatorNet] = None
        self._sem_to_idx: Dict[str, int] = {}
        self.is_fitted = False

    def _build_xy_alt_input(self, batch: StandardFeatureBatch) -> torch.Tensor:
        xy = batch.anchor_xyz[:, :2].astype(np.float32) / 50.0
        alt = (batch.altitude_m.astype(np.float32) - 35.0) / 20.0
        return torch.from_numpy(np.column_stack([xy, alt]))

    def fit(self, train_batch: StandardFeatureBatch, epochs: int = 40, **kwargs: Any) -> Dict[str, float]:
        if train_batch.num_samples == 0:
            raise ValueError("Cannot fit CollabBEVTranslatorBaseline on an empty batch.")
        if int(epochs) < 1:
            raise ValueError(f"CollabBEVTranslatorBaseline.fit requires epochs >= 1, got {epochs}")
        mask_np = _extract_target_valid_mask(train_batch)
        torch.manual_seed(self.seed)
        in_dim = train_batch.feat_dim
        sems = sorted(set(train_batch.oracle_semantic.tolist()))
        self._sem_to_idx = {s: i for i, s in enumerate(sems)}
        self.net = _BEVTranslatorNet(in_dim=in_dim, bev_dim=self.bev_dim, num_sem_classes=max(2, len(sems)))

        x = torch.from_numpy(train_batch.region_feat.astype(np.float32))
        xy_alt = self._build_xy_alt_input(train_batch)
        y_phys = torch.from_numpy(train_batch.latent_phys_targets.astype(np.float32))
        mask_t = torch.from_numpy(mask_np.astype(np.float32))
        mask_denom = mask_t.sum().clamp_min(1.0)
        y_sem = torch.tensor([self._sem_to_idx.get(s, 0) for s in train_batch.oracle_semantic.tolist()], dtype=torch.long)

        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        loss_val = 0.0
        self.net.train()
        for _ in range(int(epochs)):
            opt.zero_grad()
            _z, risk_pred, sem_logits = self.net(x, xy_alt)
            sem_loss = F.cross_entropy(sem_logits, y_sem)
            phys_loss = (((risk_pred - y_phys) ** 2) * mask_t).sum() / mask_denom
            loss = 2.0 * sem_loss + 0.2 * phys_loss
            loss.backward()
            opt.step()
            loss_val = float(loss.item())
        self.net.eval()
        self._record_fitted_split(train_batch)
        self.is_fitted = True
        return {"train_loss": loss_val}

    @torch.inference_mode()
    def predict_terrain_risk(self, batch: StandardFeatureBatch) -> np.ndarray:
        if batch.num_samples == 0:
            return np.zeros((0, 4), dtype=np.float32)
        if self.net is None:
            raise RuntimeError("CollabBEVTranslatorBaseline must be fitted before predict_terrain_risk().")
        x = torch.from_numpy(batch.region_feat.astype(np.float32))
        xy_alt = self._build_xy_alt_input(batch)
        _, risk_pred, _ = self.net(x, xy_alt)
        arr = risk_pred.detach().cpu().numpy()
        return np.stack([_clip_risk_4d(row) for row in arr], axis=0)

    def act(self, obs: BaselineObservation) -> BaselineDecision:
        t0 = time.perf_counter()
        mu = _validate_mu_16d(obs.mu_16d)
        if obs.aerial_feature_batch is not None and obs.aerial_feature_batch.num_samples > 0:
            preds = self.predict_terrain_risk(obs.aerial_feature_batch)
            dists = np.linalg.norm(
                obs.aerial_feature_batch.anchor_xyz[:, :2] - np.array(obs.robot_pos_xyz[:2])[None, :],
                axis=-1,
            )
            risk = preds[int(np.argmin(dists))]
        else:
            risk = np.array([0.60, 0.0, 0.25, 0.25], dtype=np.float32)

        max_v = float(mu[7])
        target_v = min(max_v, 1.8 * float(np.clip(1.0 - 0.7 * risk[3], 0.25, 1.0)))
        yaw_rate = _nominal_heading_cmd(obs.robot_pos_xyz, obs.goal_xyz, obs.robot_yaw_rad)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return BaselineDecision(
            target_vel_mps=target_v,
            target_yaw_rate_rad=yaw_rate,
            predicted_risk_4d=_clip_risk_4d(risk),
            control_hz_effective=15.0,
            comm_bytes_used=4_096,
            decision_latency_ms=dt_ms,
            mode_note="bev_semantic_translator",
        )


# ---------------------------------------------------------------------------
# 5. Model-Free Morphology Policy (PME-PPO) + Queued PIVOT VLM Latency Model
# ---------------------------------------------------------------------------

class _DirectMorphologyMLP(nn.Module):
    def __init__(self, state_dim: int = 6, mu_dim: int = 16) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim + mu_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 5),  # [v_logit, risk_4d] -- no unsupervised steering head
        )

    def forward(self, state: torch.Tensor, mu_norm: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([state, mu_norm], dim=-1))


class ModelFreeMorphologyBaseline(BaseCompetitiveMethod):
    """PME-PPO-style direct `pi(a | o, mu_B)` policy + true queued PIVOT VLM latency."""

    name = "model_free_pme_ppo_pivot"

    def __init__(
        self,
        enable_vlm_latency: bool = True,
        vlm_latency_s: float = 1.2,
        default_goal_xyz: Tuple[float, float, float] = (88.0, 0.0, 0.0),
        seed: int = 42,
    ) -> None:
        torch.manual_seed(seed)
        self.enable_vlm_latency = bool(enable_vlm_latency)
        self.vlm_latency_s = float(vlm_latency_s)
        self.default_goal_xyz = tuple(float(v) for v in default_goal_xyz)
        self.policy = _DirectMorphologyMLP(state_dim=6, mu_dim=16)
        self.is_fitted = False

        # True queued observation-to-action latency state
        self._active_decision: Optional[Tuple[float, float, np.ndarray]] = None
        self._pending_decision: Optional[Tuple[float, Tuple[float, float, np.ndarray]]] = None

    def reset(self) -> None:
        self._active_decision = None
        self._pending_decision = None

    @staticmethod
    def _encode_state_batch(
        pos_xyz: np.ndarray,
        goal_xyz: np.ndarray,
        vel_xyz: np.ndarray,
    ) -> torch.Tensor:
        """One shared 6-D state encoder used identically across fit(), predict_terrain_risk(), and act()."""
        pos = np.asarray(pos_xyz, dtype=np.float32).reshape(-1, 3)
        goal = np.asarray(goal_xyz, dtype=np.float32).reshape(-1, 3)
        vel = np.asarray(vel_xyz, dtype=np.float32).reshape(-1, 3)
        if goal.shape[0] == 1 and pos.shape[0] > 1:
            goal = np.repeat(goal, pos.shape[0], axis=0)
        if vel.shape[0] == 1 and pos.shape[0] > 1:
            vel = np.repeat(vel, pos.shape[0], axis=0)
        out = np.column_stack(
            [
                (goal[:, 0] - pos[:, 0]) / 50.0,
                (goal[:, 1] - pos[:, 1]) / 10.0,
                vel[:, 0] / 3.0,
                vel[:, 1] / 3.0,
                pos[:, 0] / 50.0,
                pos[:, 1] / 10.0,
            ]
        ).astype(np.float32)
        return torch.from_numpy(out)

    @staticmethod
    def _resolve_batch_mu_norm(
        batch: StandardFeatureBatch,
        mu_16d: Optional[np.ndarray] = None,
    ) -> torch.Tensor:
        """Resolve sample-aligned normalized `mu_B` (never hardcoding a single platform)."""
        n = batch.num_samples
        if mu_16d is not None:
            arr = np.asarray(mu_16d, dtype=np.float32)
            if arr.ndim == 1 and arr.shape == (16,):
                arr = np.repeat(arr[None, :], n, axis=0)
            if arr.shape != (n, 16) or not np.all(np.isfinite(arr)):
                raise ValueError(f"mu_16d must have shape ({n}, 16), got {arr.shape}")
            normed = np.stack([normalize_mu_16d(row) for row in arr], axis=0)
            return torch.from_numpy(normed.astype(np.float32))

        if "mu_16d" in batch.extras:
            arr = np.asarray(batch.extras["mu_16d"], dtype=np.float32)
            if arr.shape != (n, 16) or not np.all(np.isfinite(arr)):
                raise ValueError(f"batch.extras['mu_16d'] must have shape ({n}, 16), got {arr.shape}")
            normed = np.stack([normalize_mu_16d(row) for row in arr], axis=0)
            return torch.from_numpy(normed.astype(np.float32))

        if "embodiment_id" in batch.extras:
            embs = np.asarray(batch.extras["embodiment_id"]).reshape(-1).tolist()
            if len(embs) != n:
                raise ValueError(f"batch.extras['embodiment_id'] length {len(embs)} != N={n}")
            normed = np.stack([normalize_mu_16d(load_embodiment_mu_16d(str(e))) for e in embs], axis=0)
            return torch.from_numpy(normed.astype(np.float32))

        raise ValueError(
            "ModelFreeMorphologyBaseline requires sample-aligned `mu_16d` (via kwarg, `batch.extras['mu_16d']`, "
            "or `batch.extras['embodiment_id']`)."
        )

    def fit(
        self,
        train_batch: StandardFeatureBatch,
        epochs: int = 30,
        mu_16d: Optional[np.ndarray] = None,
        goal_xyz: Optional[Tuple[float, float, float]] = None,
        **kwargs: Any,
    ) -> Dict[str, float]:
        if train_batch.num_samples == 0:
            raise ValueError("Cannot fit ModelFreeMorphologyBaseline on an empty batch.")
        if int(epochs) < 1:
            raise ValueError(f"ModelFreeMorphologyBaseline.fit requires epochs >= 1, got {epochs}")
        mask_np = _extract_target_valid_mask(train_batch)
        opt = torch.optim.Adam(self.policy.parameters(), lr=3e-3)
        n = train_batch.num_samples
        g_arr = (
            np.asarray(train_batch.extras["goal_xyz"], dtype=np.float32)
            if "goal_xyz" in train_batch.extras
            else np.asarray(goal_xyz or self.default_goal_xyz, dtype=np.float32).reshape(1, 3)
        )
        v_arr = (
            np.asarray(train_batch.extras["robot_vel_xyz"], dtype=np.float32)
            if "robot_vel_xyz" in train_batch.extras
            else np.zeros((n, 3), dtype=np.float32)
        )
        states = self._encode_state_batch(train_batch.anchor_xyz, g_arr, v_arr)
        mu_norm = self._resolve_batch_mu_norm(train_batch, mu_16d=mu_16d)
        y_phys = torch.from_numpy(train_batch.latent_phys_targets.astype(np.float32))
        mask_t = torch.from_numpy(mask_np.astype(np.float32))
        mask_denom = mask_t.sum().clamp_min(1.0)
        slip_mask = mask_t[:, 3:4]

        loss_val = 0.0
        self.policy.train()
        for _ in range(int(epochs)):
            opt.zero_grad()
            out = self.policy(states, mu_norm)
            risk_pred = out[:, 1:5]
            phys_loss = (((risk_pred - y_phys) ** 2) * mask_t).sum() / mask_denom
            if float(slip_mask.sum().item()) > 0.0:
                v_target = torch.clamp(1.0 - y_phys[:, 3:4], 0.1, 1.0)
                v_loss = (((torch.sigmoid(out[:, 0:1]) - v_target) ** 2) * slip_mask).sum() / slip_mask.sum()
            else:
                v_loss = (out[:, 0] * 0.0).sum()
            loss = phys_loss + v_loss
            loss.backward()
            opt.step()
            loss_val = float(loss.item())
        self.policy.eval()
        self._record_fitted_split(train_batch)
        self.is_fitted = True
        return {"train_loss": loss_val}

    @torch.inference_mode()
    def predict_terrain_risk(
        self,
        batch: StandardFeatureBatch,
        mu_16d: Optional[np.ndarray] = None,
        goal_xyz: Optional[Tuple[float, float, float]] = None,
    ) -> np.ndarray:
        if batch.num_samples == 0:
            return np.zeros((0, 4), dtype=np.float32)
        if not self.is_fitted:
            raise RuntimeError("ModelFreeMorphologyBaseline must be fitted before predict_terrain_risk().")
        n = batch.num_samples
        g_arr = (
            np.asarray(batch.extras["goal_xyz"], dtype=np.float32)
            if "goal_xyz" in batch.extras
            else np.asarray(goal_xyz or self.default_goal_xyz, dtype=np.float32).reshape(1, 3)
        )
        v_arr = (
            np.asarray(batch.extras["robot_vel_xyz"], dtype=np.float32)
            if "robot_vel_xyz" in batch.extras
            else np.zeros((n, 3), dtype=np.float32)
        )
        states = self._encode_state_batch(batch.anchor_xyz, g_arr, v_arr)
        mu_norm = self._resolve_batch_mu_norm(batch, mu_16d=mu_16d)
        out = self.policy(states, mu_norm)[:, 1:5].detach().cpu().numpy()
        return np.stack([_clip_risk_4d(row) for row in out], axis=0)

    def _infer_single(self, obs: BaselineObservation, mu: np.ndarray) -> Tuple[float, float, np.ndarray]:
        state = self._encode_state_batch(
            np.asarray(obs.robot_pos_xyz, dtype=np.float32),
            np.asarray(obs.goal_xyz, dtype=np.float32),
            np.asarray(obs.robot_vel_xyz, dtype=np.float32),
        )
        mu_norm = torch.from_numpy(normalize_mu_16d(mu)).unsqueeze(0)
        raw = self.policy(state, mu_norm)[0].detach().cpu().numpy()
        max_v = float(mu[7])
        target_v = float(np.clip(1.0 / (1.0 + math.exp(-float(raw[0]))), 0.15, 1.0)) * min(2.5, max_v)
        yaw_rate = _nominal_heading_cmd(obs.robot_pos_xyz, obs.goal_xyz, obs.robot_yaw_rad)
        risk = _clip_risk_4d(raw[1:5])
        return target_v, yaw_rate, risk

    @torch.inference_mode()
    def act(self, obs: BaselineObservation) -> BaselineDecision:
        t0 = time.perf_counter()
        mu = _validate_mu_16d(obs.mu_16d)

        if not self.enable_vlm_latency:
            v_cmd, w_cmd, risk = self._infer_single(obs, mu)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return BaselineDecision(
                target_vel_mps=v_cmd,
                target_yaw_rate_rad=w_cmd,
                predicted_risk_4d=risk,
                control_hz_effective=20.0,
                comm_bytes_used=0,
                decision_latency_ms=dt_ms,
                mode_note="pme_ppo_fast",
            )

        # True PIVOT VLM observation-to-action latency queue:
        # 1) Deliver any completed VLM result whose completion time <= sim_time_s
        delivered = False
        if self._pending_decision is not None and obs.sim_time_s >= self._pending_decision[0] - 1e-9:
            self._active_decision = self._pending_decision[1]
            self._pending_decision = None
            delivered = True

        # 2) If VLM worker is idle, start a new query on current obs that completes at sim_time_s + vlm_latency_s
        if self._pending_decision is None:
            queued_dec = self._infer_single(obs, mu)
            self._pending_decision = (obs.sim_time_s + self.vlm_latency_s, queued_dec)

        # 3) Hold previous completed decision (or cautious crawl before first completion) while query is in flight
        if self._active_decision is not None:
            v_hold, w_hold, r_hold = self._active_decision
            mode = "pivot_vlm_applied" if delivered else "pivot_vlm_stale_hold"
        else:
            v_hold = 0.0
            w_hold = 0.0
            r_hold = np.array([0.60, 0.0, 0.20, 0.25], dtype=np.float32)
            mode = "pivot_vlm_initial_wait"

        return BaselineDecision(
            target_vel_mps=v_hold,
            target_yaw_rate_rad=w_hold,
            predicted_risk_4d=r_hold.copy(),
            control_hz_effective=1.0 / max(0.1, self.vlm_latency_s),
            comm_bytes_used=0,
            decision_latency_ms=self.vlm_latency_s * 1000.0,
            mode_note=mode,
        )


# ---------------------------------------------------------------------------
# Pose-Indexed Aerial Crop Provider & Closed-Loop 4-Trap Evaluation Harness
# ---------------------------------------------------------------------------

def build_pose_indexed_aerial_crop_fn(
    scene: UniversalSceneSpec,
    overhead_rgb: Optional[np.ndarray] = None,
    overhead_rgb_path: Optional[Union[str, Path]] = None,
    overhead_frames: Optional[Sequence[Tuple[np.ndarray, CameraSpec]]] = None,
    patch_hw: Tuple[int, int] = (64, 64),
    allow_synthetic_canvas: bool = False,
) -> Callable[[float, float], Optional[np.ndarray]]:
    """Build a pose-indexed `(x, y) -> Optional[(H, W, 3) uint8]` aerial RGB crop provider.

    Fails closed (`FileNotFoundError`) if no real overhead render is found unless
    `allow_synthetic_canvas=True` is explicitly set for smoke tests. Returns `None`
    whenever `(x, y)` projects outside every available camera frustum (never edge-clamping!).
    """
    ph, pw = int(patch_hw[0]), int(patch_hw[1])
    frames: List[Tuple[np.ndarray, CameraExtrinsicsIntrinsics]] = []

    if overhead_frames:
        for img_arr, cspec in overhead_frames:
            arr = np.asarray(img_arr, dtype=np.uint8)
            frames.append(
                (
                    arr,
                    CameraExtrinsicsIntrinsics(
                        pos_xyz=tuple(float(v) for v in cspec.pos_xyz),
                        lookat_xyz=tuple(float(v) for v in cspec.lookat_xyz),
                        up_xyz=tuple(float(v) for v in cspec.up_xyz),
                        width=int(arr.shape[1]),
                        height=int(arr.shape[0]),
                        hfov_deg=float(cspec.hfov_deg),
                    ),
                )
            )
    else:
        cam_spec: Optional[CameraSpec] = next((c for c in scene.cameras if c.camera_id == "uav_nadir_rgb"), None)
        img: Optional[np.ndarray] = None
        if overhead_rgb is not None:
            img = np.asarray(overhead_rgb, dtype=np.uint8)
        else:
            cand_paths: List[Path] = []
            if overhead_rgb_path is not None:
                cand_paths.append(Path(overhead_rgb_path))
            else:
                cand_paths.extend(
                    [
                        DEFAULT_RENDERS_DIR / "blender_smoke" / "uav_nadir_rgb.png",
                        DEFAULT_RENDERS_DIR / "mujoco_uav_nadir_rgb.png",
                    ]
                )
            for p in cand_paths:
                if p.is_file():
                    with Image.open(p) as im:
                        img = np.asarray(im.convert("RGB"), dtype=np.uint8)
                    break
        if img is not None and cam_spec is not None:
            frames.append(
                (
                    img,
                    CameraExtrinsicsIntrinsics(
                        pos_xyz=tuple(float(v) for v in cam_spec.pos_xyz),
                        lookat_xyz=tuple(float(v) for v in cam_spec.lookat_xyz),
                        up_xyz=tuple(float(v) for v in cam_spec.up_xyz),
                        width=int(img.shape[1]),
                        height=int(img.shape[0]),
                        hfov_deg=float(cam_spec.hfov_deg),
                    ),
                )
            )

    if frames:
        compiled = []
        for arr, cam in frames:
            right, true_up, forward = cam.basis()
            compiled.append((arr, cam, right, true_up, forward, cam.focal_px()))

        def crop_from_renders(x: float, y: float) -> Optional[np.ndarray]:
            z_g = _scene_terrain_height(scene, x, y)
            best_hit: Optional[Tuple[float, np.ndarray, float, float]] = None
            for arr, cam, right, true_up, forward, f in compiled:
                rel = np.array([x, y, z_g], dtype=np.float64) - np.asarray(cam.pos_xyz, dtype=np.float64)
                z_depth = float(np.dot(rel, forward))
                if z_depth <= 1e-3:
                    continue
                h_img, w_img = arr.shape[:2]
                u = 0.5 * float(w_img) + f * (float(np.dot(rel, right)) / z_depth)
                v = 0.5 * float(h_img) - f * (float(np.dot(rel, true_up)) / z_depth)
                # Strictly reject out-of-frustum coordinates (NEVER clamp to image edge!)
                if not (0.0 <= u < float(w_img) and 0.0 <= v < float(h_img)):
                    continue
                margin = min(u, float(w_img) - 1.0 - u, v, float(h_img) - 1.0 - v)
                if best_hit is None or margin > best_hit[0]:
                    best_hit = (margin, arr, u, v)

            if best_hit is None:
                return None
            _, arr, u, v = best_hit
            h_img, w_img = arr.shape[:2]
            cu = max(0, min(w_img - 1, int(round(u))))
            cv = max(0, min(h_img - 1, int(round(v))))
            y0, x0 = cv - ph // 2, cu - pw // 2
            y1, x1 = y0 + ph, x0 + pw
            pt, pl = max(0, -y0), max(0, -x0)
            pb, pr = max(0, y1 - h_img), max(0, x1 - w_img)
            sub = arr[max(0, y0) : min(h_img, y1), max(0, x0) : min(w_img, x1)]
            if pt or pb or pl or pr:
                sub = np.pad(sub, ((pt, pb), (pl, pr), (0, 0)), mode="edge")
            return sub[:ph, :pw].copy()

        return crop_from_renders

    if not allow_synthetic_canvas:
        raise FileNotFoundError(
            "No real overhead RGB render found for `build_pose_indexed_aerial_crop_fn`. "
            "Provide `overhead_rgb`, `overhead_rgb_path`, or `overhead_frames` (or set `allow_synthetic_canvas=True` for smoke tests only)."
        )

    rng = np.random.default_rng(17)
    canvas = rng.integers(75, 115, size=(256, 256, 3), dtype=np.uint8)

    def crop_from_canvas(x: float, y: float) -> Optional[np.ndarray]:
        wx_lo, wx_hi = scene.world_x_range_m
        wy_lo, wy_hi = scene.world_y_range_m
        if not (wx_lo <= x <= wx_hi and wy_lo <= y <= wy_hi):
            return None
        fx = (x - wx_lo) / max(1e-3, wx_hi - wx_lo)
        fy = (y - wy_lo) / max(1e-3, wy_hi - wy_lo)
        cx_i = max(0, min(255, int(fx * 255)))
        cy_i = max(0, min(255, int(fy * 255)))
        y0, x0 = cy_i - ph // 2, cx_i - pw // 2
        y1, x1 = y0 + ph, x0 + pw
        pt, pl = max(0, -y0), max(0, -x0)
        pb, pr = max(0, y1 - 256), max(0, x1 - 256)
        sub = canvas[max(0, y0) : min(256, y1), max(0, x0) : min(256, x1)]
        if pt or pb or pl or pr:
            sub = np.pad(sub, ((pt, pb), (pl, pr), (0, 0)), mode="edge")
        return sub[:ph, :pw].copy()

    return crop_from_canvas


AERIAL_MODALITIES = ("uav_rgb", "uav_lwir", "aerial_rgb", "aerial_lwir")


def evaluate_baseline_on_4trap_corridor(
    baseline: BaseCompetitiveMethod,
    scene: UniversalSceneSpec,
    embodiment_id: str = "sc2i_agv_4wd4ws",
    seed: int = 0,
    dt_s: float = 0.2,
    max_steps: Optional[int] = None,
    corridor_y_m: float = 3.5,
    aerial_crop_fn: Optional[Callable[[float, float], Optional[np.ndarray]]] = None,
    aerial_feature_batch: Optional[StandardFeatureBatch] = None,
    require_fitted: bool = True,
    terminate_on_catastrophic: bool = True,
) -> EpisodeTelemetry:
    """Run a deterministic, leak-free 4-trap corridor rollout (including Trap 4 runtime drift)."""
    if require_fitted and not baseline.is_fitted:
        raise RuntimeError(
            f"Baseline '{baseline.name}' is not fitted; fit on training split before evaluation."
        )
    if isinstance(baseline, CompressedJPEGRegressorBaseline) and aerial_crop_fn is None:
        raise ValueError(
            "CompressedJPEGRegressorBaseline requires a pose-indexed `aerial_crop_fn(x, y)` during evaluation."
        )
    if aerial_feature_batch is not None and aerial_feature_batch.num_samples > 0:
        mods = [str(m).strip().lower() for m in aerial_feature_batch.modality.tolist()]
        non_aerial = sorted(set(m for m in mods if m not in AERIAL_MODALITIES))
        if non_aerial:
            raise ValueError(
                f"aerial_feature_batch must contain ONLY aerial modalities {AERIAL_MODALITIES}, found {non_aerial}."
            )
        if baseline._fitted_site_runs:
            eval_site_runs = set(
                zip(aerial_feature_batch.site_id.tolist(), aerial_feature_batch.run_id.tolist())
            )
            overlap = eval_site_runs.intersection(set(baseline._fitted_site_runs))
            if overlap:
                raise ValueError(
                    f"Data leakage: aerial_feature_batch overlaps baseline '{baseline.name}' training (site_id, run_id): {sorted(overlap)[:5]}"
                )
    if isinstance(baseline, (Slow3DFieldBaseline, CollabBEVTranslatorBaseline)):
        if aerial_feature_batch is None or aerial_feature_batch.num_samples == 0:
            raise ValueError(
                f"{baseline.name} requires a non-empty held-out aerial `aerial_feature_batch` during evaluation."
            )

    baseline.reset()
    mu_16d = load_embodiment_mu_16d(embodiment_id)
    base_mass_kg = float(mu_16d[0])
    is_quad = float(mu_16d[12]) > 0.5

    # Derive corridor finish from full trap route (covering Trap 4 at 58-86 m -> 88.0 m)
    max_zone_x = max((float(z.center_xyz[0]) + 0.5 * float(z.size_xyz[0]) for z in scene.trap_zones), default=55.0)
    drift_cfg = scene.drift_config if isinstance(scene.drift_config, dict) else {}
    drift_range = drift_cfg.get("corridor_x_range_m", [58.0, 86.0])
    drift_end_x = float(drift_range[1]) if isinstance(drift_range, (list, tuple)) and len(drift_range) >= 2 else 86.0
    drift_trigger_x = float(drift_cfg.get("drift_trigger_x_m", 66.0))
    drift_events = drift_cfg.get("drift_events", {}) if isinstance(drift_cfg.get("drift_events"), dict) else {}

    goal_x = max(max_zone_x, drift_end_x) + 2.0
    goal_xyz = (goal_x, float(corridor_y_m), 0.0)
    steps_budget = int(max_steps) if max_steps is not None else max(320, int(math.ceil((goal_x / 0.8) / dt_s)))

    # Prebuild sanitized observations once
    is_oracle = isinstance(baseline, OracleLowerBoundBaseline)
    oracle_map = tuple(OracleZoneProjection.from_trap_zone(z) for z in scene.trap_zones) if is_oracle else ()
    sanitized_batch = _sanitize_feature_batch_for_inference(aerial_feature_batch)
    terrain_fn = lambda qx, qy: _scene_terrain_height(scene, qx, qy)

    x, y, z = 0.0, float(corridor_y_m), 0.0
    yaw = 0.0
    vx, vy = 0.0, 0.0

    total_dist = 0.0
    auto_dist = 0.0
    interventions = 0
    catastrophic = False
    in_catastrophic_contact = False
    in_halt_intervention = False
    consecutive_halt_steps = 0
    drift_triggered = False
    drift_start_t: Optional[float] = None
    energy_mp = 0.0
    peak_slip = 0.0
    peak_mz = 0.0
    last_tel: Optional[StepTelemetry] = None

    for step in range(steps_budget):
        t = step * dt_s
        z = _scene_terrain_height(scene, x, y)
        active_zone = next((zp for zp in scene.trap_zones if _zone_contains_xy(zp, x, y)), None)

        # Trap 4 runtime hardware drift activation at x >= drift_trigger_x (66 m)
        if not drift_triggered and x >= drift_trigger_x:
            drift_triggered = True
            drift_start_t = t

        drift_active = False
        eff_mass_kg = base_mass_kg
        mu_decay_factor = 1.0
        torque_scale = 1.0
        if drift_triggered and drift_start_t is not None:
            decay_dur = float(drift_events.get("mud_tire_decay_duration_s", 45.0))
            elapsed_drift = t - drift_start_t
            if elapsed_drift <= decay_dur:
                drift_active = True
                # Ramp runtime hardware drift over 1.0 s so proprioceptive detectors have a physical reaction window
                ramp = float(np.clip(elapsed_drift / 1.0, 0.0, 1.0))
                if is_quad:
                    target_scale = float(drift_events.get("quadruped_front_leg_torque_scale", 0.45))
                    torque_scale = 1.0 - ramp * (1.0 - target_scale)
                else:
                    payload_ratios = drift_events.get("payload_surge_ratio", [0.25, 0.5])
                    surge = float(payload_ratios[0]) if isinstance(payload_ratios, (list, tuple)) and payload_ratios else 0.35
                    eff_mass_kg = base_mass_kg * (1.0 + ramp * surge)
                    mu_decay_factor = 1.0 - ramp * float(drift_events.get("mud_tire_friction_decay", 0.35))

        crop_xy = aerial_crop_fn(x, y) if aerial_crop_fn is not None else None
        obs = BaselineObservation(
            sim_time_s=t,
            robot_pos_xyz=(x, y, z),
            robot_vel_xyz=(vx, vy, 0.0),
            goal_xyz=goal_xyz,
            mu_16d=mu_16d,
            robot_yaw_rad=yaw,
            oracle_geometry_map=oracle_map,
            telemetry=_sanitize_telemetry_for_controller(last_tel),
            aerial_rgb_crop=crop_xy,
            aerial_feature_batch=sanitized_batch,
            terrain_height_fn=terrain_fn,
        )
        dec = baseline.act(obs)
        assert np.all(np.isfinite(dec.predicted_risk_4d)), f"Non-finite risk from {baseline.name}"
        assert math.isfinite(dec.target_vel_mps) and math.isfinite(dec.target_yaw_rate_rad)

        cmd_v = float(np.clip(dec.target_vel_mps, 0.0, 3.0)) * (0.65 + 0.35 * torque_scale)
        yaw_rate = float(np.clip(dec.target_yaw_rate_rad, -1.2, 1.2))
        if cmd_v < 0.05:
            consecutive_halt_steps += 1
            if consecutive_halt_steps >= 25 and not in_halt_intervention:
                interventions += 1
                in_halt_intervention = True
        else:
            consecutive_halt_steps = 0
            in_halt_intervention = False

        slip = 0.05
        mz = 0.35
        step_catastrophic = False
        if active_zone is not None:
            eff_mu = max(0.05, float(active_zone.surface_mu) * mu_decay_factor)
            if active_zone.bending_stiffness_n_per_m > 500.0 and not is_quad and cmd_v > 0.5:
                slip = 0.85
                mz = 4.2
                step_catastrophic = True
            elif eff_mu < 0.35 and eff_mass_kg >= 45.0 and cmd_v > 0.6:
                slip = 0.90
                mz = 2.8
                step_catastrophic = True
            elif active_zone.slope_deg > 10.0 and eff_mu < 0.35 and cmd_v > 1.2:
                slip = 0.78
                mz = 3.5
                step_catastrophic = True
            else:
                slip = max(0.05, 0.35 * (1.0 - eff_mu))
                mz = 0.6 + 0.8 * slip
        elif drift_active:
            slip = 0.18 if is_quad else 0.28
            mz = 0.9

        if step_catastrophic:
            catastrophic = True
            if not in_catastrophic_contact:
                interventions += 1
            in_catastrophic_contact = True
        else:
            in_catastrophic_contact = False

        # Proper heading integration: yaw += yaw_rate * dt_s
        yaw = _wrap_angle(yaw + yaw_rate * dt_s)
        actual_v = cmd_v * (1.0 - 0.7 * slip)
        vx = actual_v * math.cos(yaw)
        vy = actual_v * math.sin(yaw)
        dx = vx * dt_s
        dy = vy * dt_s
        step_dist = math.hypot(dx, dy)
        x += dx
        y += dy
        total_dist += step_dist
        if not catastrophic:
            auto_dist += step_dist
        power_w = eff_mass_kg * (1.5 + 2.5 * actual_v + 4.0 * slip)
        energy_mp += power_w * dt_s / max(1.0, base_mass_kg)
        peak_slip = max(peak_slip, slip)
        peak_mz = max(peak_mz, mz)

        last_tel = StepTelemetry(
            sim_time_s=t,
            pos_xyz=(x, y, z),
            vel_xyz=(vx, vy, 0.0),
            active_zone_id=active_zone.zone_id if active_zone else None,
            slip_ratio=slip,
            imu_z_accel=9.81 + mz,
            gyro_norm=abs(yaw_rate) + 0.2 * slip,
            power_proxy_w=power_w,
            drift_active=drift_active,
        )
        if step_catastrophic and terminate_on_catastrophic:
            break
        if x >= goal_xyz[0]:
            break

    success = (x >= goal_xyz[0]) and not catastrophic
    return EpisodeTelemetry(
        episode_id=f"{baseline.name}_{embodiment_id}_s{seed}",
        condition_id=baseline.name,
        embodiment_id=embodiment_id,
        seed=seed,
        success=success,
        autonomous_distance_m=round(auto_dist, 3),
        total_distance_m=round(total_dist, 3),
        num_interventions=interventions,
        catastrophic_failure=catastrophic,
        energy_mp=round(energy_mp, 3),
        peak_slip=round(peak_slip, 4),
        peak_mz=round(peak_mz, 4),
    )




# ---------------------------------------------------------------------------
# Honest Baseline Taxonomy & Identical-Input Discriminative Controllers
# ---------------------------------------------------------------------------

BASELINE_TAXONOMY_REGISTRY: Dict[str, Dict[str, Any]] = {
    "jpeg_wvn_superpixel_proxy": {
        "legacy_report_name": "JPEG + WVN",
        "actual_mechanism": "SLIC-like color mean/variance/gradient + fixed random filter projection + ridge regression",
        "represents_official_paper": False,
        "paper_gap_note": "Does NOT use official WVN pretrained DINOv2/ViT visual features; use SmallPacketWebPPretrainedBaseline for true pretrained visual features.",
    },
    "bc512_privileged_critic_proxy": {
        "legacy_report_name": "PME-PPO + RMA",
        "actual_mechanism": "Offline supervised BC + value loss + single-batch PPO surrogate term on 512 synthetic samples",
        "represents_official_paper": False,
        "paper_gap_note": "No online environment rollout or iterative PPO policy improvement; cannot claim defeating full RMA/PME-PPO.",
    },
    "grid_mean_quantized_proxy": {
        "legacy_report_name": "Where2comm",
        "actual_mechanism": "Spatial patch mean/geometry vector + scalar quantization + risk regressor",
        "represents_official_paper": False,
        "paper_gap_note": "Original Where2comm is multi-agent spatial confidence-map 3D object detection, not terrain risk regression.",
    },
    "qwen_prompt_lane_selector": {
        "legacy_report_name": "PIVOT-style VLM",
        "actual_mechanism": "Zero-shot Qwen-VL prompt selecting A/B lane and discrete speed tier",
        "represents_official_paper": False,
        "paper_gap_note": "Evaluates a zero-shot prompt controller rather than iterative visual-prompt sampling in PIVOT.",
    },
    "matched_input_risk_mpc": {
        "legacy_report_name": "Matched-Input Risk Planner / MPC",
        "actual_mechanism": "Receding-horizon kinematic bicycle/unicycle rollout over candidate (v, w) sequences given IDENTICAL lane risk & AoI inputs",
        "represents_official_paper": True,
        "paper_gap_note": "Primary discriminative control baseline isolating whether DiT-CFM + UC-WM adds value beyond simple risk-aware planning.",
    },
    "small_webp_pretrained_encoder": {
        "legacy_report_name": "1-MTU WebP (<=1500 B) + Pretrained Frozen Mid-Layer Encoder",
        "actual_mechanism": "Single-MTU WebP image transmission decoded on receiver into real frozen CLIP/ConvNeXt/DINOv2 mid-layer features + identical risk head & controller",
        "represents_official_paper": True,
        "paper_gap_note": "Primary strong visual communication baseline avoiding multi-MTU fragmentation.",
    },
}


class MatchedInputRiskMPCPlanner:
    """Simple, transparent Receding-Horizon Risk Planner / MPC consuming IDENTICAL inputs to `_E2EArmBlindController`.

    Given the exact same per-lane `(pred_fail, wm_fail, sigma_eff, anchor_x, anchor_y)`,
    proprioceptive pose `(x, y, yaw, vx, vy)`, `drift_detected`, and wire `aoi_s`, evaluates a
    discrete lattice of constant-`(v, w)` short-horizon rollouts (`H_mpc = 10`, `dt = 0.15 s`)
    minimizing:
        J(v, w) = w_prog * (goal_x - x_H) + w_lat * |y_H - y_target| + w_risk * R_eff(v) + w_smooth * w^2
    with zero neural policy (`DiT-CFM`) at execution time. Used in the 2x2x2 factorial ablation
    to test whether `DiT-CFM` contributes capability beyond a clean risk-aware MPC.
    """

    def __init__(
        self,
        mu_raw: np.ndarray,
        goal_x: float,
        goal_y: float = 3.5,
        nominal_vmax: float = 1.6,
        control_dt: float = 0.05,
        horizon_steps: int = 10,
        rollout_dt: float = 0.15,
    ) -> None:
        self.mu_raw = np.asarray(mu_raw, dtype=np.float32).reshape(16)
        self.goal_x = float(goal_x)
        self.goal_y = float(goal_y)
        self.nominal_vmax = float(nominal_vmax)
        self.horizon_steps = int(horizon_steps)
        self.rollout_dt = float(rollout_dt)
        self._drift_latch_ticks = 0
        self._drift_confirm_streak = 0
        self._drift_confirm_target = max(1, int(round(1.2 / float(control_dt))))
        self._drift_latch_duration = max(1, int(round(3.0 / float(control_dt))))
        self._preferred_lane_y: float = float(goal_y)
        self._lane_commit_until_x: float = -1e9
        self._caution_intervals: List[Tuple[float, float]] = []

    def act_from_lane_risks(
        self,
        *,
        x: float,
        y: float,
        yaw: float,
        nominal_vmax: Optional[float] = None,
        drift_detected: bool = False,
        aoi_s: Optional[float] = None,
        is_zeroed: bool = False,
        lane_evals: Sequence[Tuple[float, float, float, float, float]],
    ) -> Tuple[float, float, float, float]:
        """Return `(v_cmd, w_cmd, pred_fail_sel, sigma_unc_sel)` from `(pf, wm_f, su, ax, ay)` per lane."""
        vmax = float(self.nominal_vmax if nominal_vmax is None else nominal_vmax)
        if drift_detected and abs(yaw) < 0.25:
            self._drift_confirm_streak += 1
        else:
            self._drift_confirm_streak = 0
        if self._drift_confirm_streak >= self._drift_confirm_target:
            self._drift_latch_ticks = self._drift_latch_duration
        elif self._drift_latch_ticks > 0:
            self._drift_latch_ticks -= 1
        eff_drift = self._drift_latch_ticks > 0

        goal_idx = int(np.argmin([abs(ev[4] - self.goal_y) for ev in lane_evals]))
        alt_idx = 1 - goal_idx if len(lane_evals) > 1 else goal_idx
        pf_goal, wm_goal, su_goal, ax_goal, _ = lane_evals[goal_idx]
        pf_alt, wm_alt, su_alt, _, ay_alt = lane_evals[alt_idx]

        if (su_goal < 0.55) and (pf_goal >= 0.42) and (su_alt < 0.55) and (pf_alt < 0.42) and (pf_alt + 0.15 < pf_goal):
            self._preferred_lane_y = float(ay_alt)
            self._lane_commit_until_x = max(self._lane_commit_until_x, float(ax_goal) + 6.0)
        elif (su_goal < 0.55) and (su_alt < 0.55) and (wm_goal >= 0.90) and (wm_alt >= 0.90) and abs(pf_goal - pf_alt) < 0.22:
            lo_new, hi_new = float(ax_goal) - 6.0, float(ax_goal) + 6.5
            if self._caution_intervals and lo_new <= self._caution_intervals[-1][1] + 12.0:
                prev_lo, prev_hi = self._caution_intervals[-1]
                self._caution_intervals[-1] = (min(prev_lo, lo_new), max(prev_hi, hi_new))
            else:
                self._caution_intervals.append((lo_new, hi_new))

        if x < self._lane_commit_until_x:
            target_y = self._preferred_lane_y
            sel_idx = int(np.argmin([abs(ev[4] - target_y) for ev in lane_evals]))
        else:
            target_y = self.goal_y
            sel_idx = goal_idx
        pf_sel, wm_sel, su_sel, _, _ = lane_evals[sel_idx]

        in_caution = any(lo <= x <= hi for (lo, hi) in self._caution_intervals) or eff_drift
        eff_hazard = max(float(pf_sel), 0.75 if in_caution else 0.0, 0.55 * float(wm_sel))

        # Receding-horizon unicycle rollout over candidate (v, w) grid
        v_cands = np.linspace(0.32, vmax, 7, dtype=np.float64)
        w_cands = np.linspace(-1.15, 1.15, 15, dtype=np.float64)
        best_cost = float("inf")
        best_v, best_w = 0.36, 0.0
        for vc in v_cands:
            # Speed-coupled hazard cost: penalizes exceeding safe speed when hazard or epistemic uncertainty is high
            overspeed = max(0.0, vc - 0.38)
            risk_pen = 18.0 * eff_hazard * (overspeed ** 2) + 3.5 * float(su_sel) * (max(0.0, vc - 0.75) ** 2)
            for wc in w_cands:
                rx, ry, ryaw = float(x), float(y), float(yaw)
                lat_cost = 0.0
                for _ in range(self.horizon_steps):
                    rx += vc * math.cos(ryaw) * self.rollout_dt
                    ry += vc * math.sin(ryaw) * self.rollout_dt
                    ryaw = _wrap_angle(ryaw + wc * self.rollout_dt)
                    lat_cost += abs(ry - target_y) * 0.25
                prog_cost = (self.goal_x - rx) * 1.15
                heading_des = math.atan2(target_y - ry, 5.0)
                yaw_cost = 2.4 * abs(_wrap_angle(heading_des - ryaw))
                turn_speed_pen = 1.8 * abs(wc) * max(0.0, vc - 0.85)
                smooth_cost = 0.20 * (wc ** 2)
                total_cost = prog_cost + lat_cost + yaw_cost + risk_pen + turn_speed_pen + smooth_cost
                if total_cost < best_cost:
                    best_cost = total_cost
                    best_v, best_w = float(vc), float(wc)

        if (not is_zeroed) and aoi_s is not None and float(aoi_s) > 0.6:
            aoi_scale = float(max(0.35, math.exp(-0.35 * (float(aoi_s) - 0.6))))
            best_v = float(np.clip(best_v * aoi_scale, 0.25, vmax))
        return best_v, best_w, float(pf_sel), float(su_sel)


def build_five_baselines_suite(seed: int = 42) -> Dict[str, BaseCompetitiveMethod]:
    """Instantiate all 5 Sec 5.2 competitive baselines with canonical defaults."""
    return {
        "oracle_lower_bound": OracleLowerBoundBaseline(mode="conservative_geometry", seed=seed),
        "compressed_jpeg_10kb": CompressedJPEGRegressorBaseline(byte_budget=10_000, seed=seed),
        "slow_3d_field_1_5hz": Slow3DFieldBaseline(map_update_hz=1.5),
        "collab_bev_translator": CollabBEVTranslatorBaseline(seed=seed),
        "model_free_pme_ppo_pivot": ModelFreeMorphologyBaseline(enable_vlm_latency=True, seed=seed),
    }


def _run_module_smoke() -> None:
    scene = UniversalSceneSpec.load_json(DEFAULT_SCENE_JSON)
    crop_fn = build_pose_indexed_aerial_crop_fn(scene, patch_hw=(64, 64))
    rng = np.random.default_rng(7)

    def make_split_batch(site_id: str, run_prefix: str, n: int) -> StandardFeatureBatch:
        xs = rng.uniform(12.0, 44.0, n)
        ys = rng.uniform(-5.0, 5.0, n)
        zs = np.array([_scene_terrain_height(scene, float(px), float(py)) for px, py in zip(xs, ys)], dtype=np.float32)
        crops_list = [crop_fn(float(px), float(py)) for px, py in zip(xs, ys)]
        assert all(c is not None for c in crops_list), "Smoke coordinates must fall inside overhead frustum"
        crops = np.stack([c for c in crops_list if c is not None], axis=0)
        slip_gyro = np.column_stack([rng.uniform(0.05, 0.85, n), rng.uniform(0.1, 2.0, n)]).astype(np.float32)
        embs = rng.choice(["sc2i_agv_4wd4ws", "go2_edu_scout", "tracked_rover_light"], size=n).tolist()
        return StandardFeatureBatch.from_dict(
            {
                "anchor_xyz": np.column_stack([xs, ys, zs]).astype(np.float32),
                "region_feat": rng.normal(0.0, 1.0, size=(n, 64)).astype(np.float32),
                "modality": ["uav_rgb"] * n,
                "oracle_semantic": rng.choice(["tall_grass", "mud", "gravel_slope", "mixed_corridor"], size=n).tolist(),
                "latent_phys_targets": rng.uniform(0.1, 0.9, size=(n, 4)).astype(np.float32),
                "view_angle_deg": rng.uniform(30.0, 115.0, size=n).astype(np.float32),
                "altitude_m": rng.choice([25.0, 35.0, 45.0], size=n).astype(np.float32),
                "run_id": [f"{run_prefix}_{i // 8}" for i in range(n)],
                "site_id": [site_id] * n,
                "roi_crop": crops,
                "proprio_slip_gyro": slip_gyro,
                "embodiment_id": embs,
            }
        )

    train_batch = make_split_batch("train_site", "tr_run", 32)
    eval_batch = make_split_batch("eval_site", "ev_run", 24)

    suite = build_five_baselines_suite(seed=42)
    agg = ClosedLoopMetricsAggregator()
    for _name, method in suite.items():
        method.fit(train_batch)
        risk_pred = method.predict_terrain_risk(eval_batch)
        assert risk_pred.shape == (eval_batch.num_samples, 4) and np.all(np.isfinite(risk_pred))
        ep = evaluate_baseline_on_4trap_corridor(
            method,
            scene,
            embodiment_id="sc2i_agv_4wd4ws",
            aerial_crop_fn=crop_fn,
            aerial_feature_batch=eval_batch,
        )
        agg.add_episode(ep)
    summary = agg.summarize()
    print(
        f"[OK] baselines smoke passed: methods={list(suite.keys())}, "
        f"by_condition={ {k: v['sr_pct'] for k, v in summary['by_condition'].items()} }"
    )


if __name__ == "__main__":
    _run_module_smoke()
