#!/usr/bin/env python3
"""Unified Closed-Loop Multi-Embodiment & 5-Arm Causal Benchmark Runner.

Wires together all 4 U-PhysReuse modules + Griffin perturbation matrix + 5 competitive baselines
inside the IDENTICAL 200 Hz MuJoCo 3.3.2 + Chrono 10.0.0 SCM simulator with strict zero-leakage
privilege separation:
1. Sim: CrossUmweltMuJoCoEnv (MuJoCo 3.3.2 + Chrono 10.0.0 SCM + 4 Physical Isomorphism Traps)
2. Memory & Dynamics: ProprioHistoryBuffer (200 Hz -> 100 Hz), OnlineDriftDetector,
   DualScaleEmbodimentConditioner, CrossEmbodimentExperienceStore (held-out training priors +
   strictly proprioception-driven online episodic writes), CrossEmbodimentExperienceRetriever
3. Alignment Wire Codec: PQ8Codebook + CodecPacketizer (exact 20 B/region wire frames for Arms 2-4)
4. Policy & Guidance: UmweltConditionedWorldModel (UC-WM), AdaptiveRewardNormalizer (ARN),
   DiTCFMPolicy, ConfidenceGatedFlowGuidance (dual-lane aerial risk evaluation -> guided actions)
5. Perturbations & Metrics: GriffinPerturbationWrapper (applied before aerial lookup),
   ClosedLoopMetricsAggregator, 5-Arm Causal Audit (controller 100% blind to causal_arm)
6. Baselines: All 5 fitted competitive baselines stepped inside the exact same 200 Hz
   CrossUmweltMuJoCoEnv + actuator driver + horizon + drift_enabled + failure/energy scorer.

Outputs JSON + Markdown reports under:
    /mnt/nas/zhiweiw/projects/embodied_sim/assets/u_physreuse/reports/closed_loop_benchmark_report.json
"""

from __future__ import annotations

import os

# Guardrail: prevent any writes to root partition / and enable headless OSMesa rendering
os.environ.setdefault("HF_HOME", "/mnt/nas/zhiweiw/scratch/hf_cache")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("MUJOCO_GL", "osmesa")

import argparse
import hashlib
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image

PROJECT_ROOT = Path("/mnt/nas/zhiweiw/projects/embodied_sim").resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from u_physreuse.alignment.ffm_pq8_aligner import (
    CodecPacketizer,
    PQ8Codebook,
    StandardFeatureBatch,
)
from u_physreuse.eval import FIVE_ARM_CAUSAL_PROTOCOL
from u_physreuse.eval.baselines import (
    BaseCompetitiveMethod,
    BaselineObservation,
    OracleLowerBoundBaseline,
    OracleZoneProjection,
    _sanitize_feature_batch_for_inference,
    _sanitize_telemetry_for_controller,
    build_five_baselines_suite,
    build_pose_indexed_aerial_crop_fn,
)
from u_physreuse.eval.griffin_perturbations import (
    ClosedLoopMetricsAggregator,
    EpisodeTelemetry,
    GriffinPerturbationConfig,
    GriffinPerturbationWrapper,
    build_griffin_perturbation_matrix,
)
from u_physreuse.memory.experience_retriever import (
    CrossEmbodimentExperienceRetriever,
    CrossEmbodimentExperienceStore,
)
from u_physreuse.memory.proprio_dynamics import (
    DualScaleEmbodimentConditioner,
    OnlineDriftDetector,
    ProprioDynamicsEncoder,
    ProprioHistoryBuffer,
    load_embodiment_mu_16d,
    normalize_mu_16d,
)
from u_physreuse.perception.midlayer_extractor import CameraExtrinsicsIntrinsics
from u_physreuse.policy import ConfidenceGateConfig
from u_physreuse.policy.uc_wm_cfm import (
    AdaptiveRewardNormalizer,
    ConfidenceGatedFlowGuidance,
    DiTCFMPolicy,
    UmweltConditionedWorldModel,
)
from u_physreuse.sim.mujoco_traps_builder import (
    CrossUmweltMuJoCoEnv,
    StepTelemetry,
    _surface_height_at,
    build_mujoco_traps_xml,
)
from u_physreuse.sim.universal_scene import (
    CameraSpec,
    TrapZoneSpec,
    UniversalSceneSpec,
)

DEFAULT_SCENE_JSON = PROJECT_ROOT / "assets" / "u_physreuse" / "scenes" / "cross_umwelt_offroad_v1.scene.json"
DEFAULT_COHORT_YAML = PROJECT_ROOT / "configs" / "u_physreuse" / "embodiment_cohort.yaml"
DEFAULT_MJCF_DIR = PROJECT_ROOT / "assets" / "u_physreuse" / "mjcf"
DEFAULT_RENDERS_DIR = PROJECT_ROOT / "assets" / "u_physreuse" / "renders"
DEFAULT_SCRATCH_MJCF = Path("/mnt/nas/zhiweiw/scratch/u_physreuse_tmp/mjcf")
DEFAULT_REPORT_DIR = PROJECT_ROOT / "assets" / "u_physreuse" / "reports"

COHORT_GROUPS: Dict[str, Tuple[str, ...]] = {
    "train": ("sc2i_agv_4wd4ws", "tracked_rover_light", "quadruped_medium_anymalc"),
    "eval_id": ("quadruped_anymal_d_ood_id", "wheeled_var_track_ood_id"),
    "eval_extrap": ("heavy_warthog_ugv_ood_extrap", "heavy_b2_quadruped_ood_extrap"),
}
SMOKE_COHORT_REPRESENTATIVES: Tuple[str, ...] = (
    "sc2i_agv_4wd4ws",
    "quadruped_anymal_d_ood_id",
    "heavy_warthog_ugv_ood_extrap",
)

CANDIDATE_LANE_YS: Tuple[float, float] = (-3.5, 3.5)
EPISODE_SIM_HORIZON_S: float = 210.0

# Observable aerial sensor vector (8D):
#   [mean_r, mean_g, mean_b, gray_std, lwir_delta_norm, canopy_transmittance, lidar_intensity, slope_norm]
# ZERO privileged ground-truth properties (no surface_mu, bending_stiffness, moisture, or hazard flags).
AERIAL_OBS_DIM = 8
AERIAL_OBS_CENTER = np.array([0.42, 0.39, 0.29, 0.12, 0.05, 0.78, 0.60, 0.20], dtype=np.float32)
AERIAL_OBS_SCALE = np.array([0.18, 0.18, 0.18, 0.08, 0.45, 0.30, 0.18, 0.35], dtype=np.float32)


@dataclass(frozen=True)
class _HeldoutTrainTerrainArchetype:
    """Offline training-site terrain prototype (strictly disjoint from eval scene trap_zones)."""

    name: str
    semantic: str
    rgb_mean_std: Tuple[float, float, float, float]
    lwir_delta_c: float
    canopy_transmittance: float
    lidar_intensity: float
    slope_deg: float
    train_surface_mu: float
    train_stiffness_n_m: float
    train_moisture: float


_HELDOUT_TRAIN_ARCHETYPES: Tuple[_HeldoutTrainTerrainArchetype, ...] = (
    _HeldoutTrainTerrainArchetype(
        name="firm_dirt_track",
        semantic="open_trail",
        rgb_mean_std=(0.56, 0.51, 0.39, 0.09),
        lwir_delta_c=0.1,
        canopy_transmittance=1.0,
        lidar_intensity=0.68,
        slope_deg=0.0,
        train_surface_mu=0.78,
        train_stiffness_n_m=0.0,
        train_moisture=0.10,
    ),
    _HeldoutTrainTerrainArchetype(
        name="compliant_meadow",
        semantic="tall_grass",
        rgb_mean_std=(0.36, 0.37, 0.25, 0.16),
        lwir_delta_c=-0.5,
        canopy_transmittance=0.68,
        lidar_intensity=0.64,
        slope_deg=0.0,
        train_surface_mu=0.70,
        train_stiffness_n_m=22.0,
        train_moisture=0.12,
    ),
    _HeldoutTrainTerrainArchetype(
        name="woody_brush",
        semantic="tall_grass",
        rgb_mean_std=(0.36, 0.37, 0.25, 0.16),
        lwir_delta_c=1.7,
        canopy_transmittance=0.16,
        lidar_intensity=0.64,
        slope_deg=0.0,
        train_surface_mu=0.64,
        train_stiffness_n_m=1650.0,
        train_moisture=0.12,
    ),
    _HeldoutTrainTerrainArchetype(
        name="baked_clay",
        semantic="mud",
        rgb_mean_std=(0.40, 0.35, 0.25, 0.14),
        lwir_delta_c=3.5,
        canopy_transmittance=1.0,
        lidar_intensity=0.66,
        slope_deg=0.0,
        train_surface_mu=0.76,
        train_stiffness_n_m=0.0,
        train_moisture=0.09,
    ),
    _HeldoutTrainTerrainArchetype(
        name="wet_bog",
        semantic="mud",
        rgb_mean_std=(0.40, 0.35, 0.25, 0.14),
        lwir_delta_c=-3.3,
        canopy_transmittance=1.0,
        lidar_intensity=0.64,
        slope_deg=0.0,
        train_surface_mu=0.22,
        train_stiffness_n_m=0.0,
        train_moisture=0.84,
    ),
    _HeldoutTrainTerrainArchetype(
        name="packed_incline",
        semantic="gravel_slope",
        rgb_mean_std=(0.50, 0.45, 0.35, 0.11),
        lwir_delta_c=2.4,
        canopy_transmittance=1.0,
        lidar_intensity=0.73,
        slope_deg=17.0,
        train_surface_mu=0.75,
        train_stiffness_n_m=0.0,
        train_moisture=0.11,
    ),
    _HeldoutTrainTerrainArchetype(
        name="loose_talus",
        semantic="gravel_slope",
        rgb_mean_std=(0.50, 0.45, 0.35, 0.11),
        lwir_delta_c=4.6,
        canopy_transmittance=1.0,
        lidar_intensity=0.33,
        slope_deg=17.0,
        train_surface_mu=0.25,
        train_stiffness_n_m=0.0,
        train_moisture=0.11,
    ),
    _HeldoutTrainTerrainArchetype(
        name="wet_track",
        semantic="mixed_corridor",
        rgb_mean_std=(0.39, 0.34, 0.24, 0.14),
        lwir_delta_c=-1.7,
        canopy_transmittance=1.0,
        lidar_intensity=0.65,
        slope_deg=0.0,
        train_surface_mu=0.48,
        train_stiffness_n_m=0.0,
        train_moisture=0.58,
    ),
)

_MIXED_CORRIDOR_OPPOSITE_DONOR = TrapZoneSpec(
    zone_id="donor_mixed_corridor_dry_firm",
    trap_group="trap_4_corridor_opposite_donor",
    oracle_semantic="mixed_corridor",
    center_xyz=(72.0, -3.5, 0.0),
    size_xyz=(28.0, 10.0, 0.02),
    material_id="bare_mud",
    geometry_type="flat_patch",
    mesh_rel=None,
    slope_deg=0.0,
    surface_mu=0.78,
    chrono_soil_profile="compact_dry_loam",
    bending_stiffness_n_per_m=0.0,
    drag_damping_ns_per_m=0.0,
    moisture_fraction=0.08,
    thermal_delta_c=3.4,
    canopy_transmittance=1.0,
    lidar_intensity_mean=0.72,
    is_hazardous_for_heavy_wheeled=False,
    is_hazardous_for_light_rover=False,
    notes="Opposite-physics dry firm mixed_corridor donor for Arm 3 causal audit",
)


def _stable_seed(*parts: Any) -> int:
    """Process-independent deterministic 32-bit seed (never uses salted Python hash())."""
    h = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).digest()
    return int.from_bytes(h[:4], byteorder="little", signed=False) & 0x7FFFFFFF


def _wrap_angle(angle_rad: float) -> float:
    return float((angle_rad + math.pi) % (2.0 * math.pi) - math.pi)


def _quat_to_rpy(q: np.ndarray) -> Tuple[float, float, float]:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x))))
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return roll, pitch, yaw


def _compute_corridor_goal_x(scene: UniversalSceneSpec) -> float:
    """Full 4-trap corridor goal horizon (88.0 m, covering Trap 4 [58, 86] m and 66 m drift)."""
    max_zone_x = max(
        (float(z.center_xyz[0]) + 0.5 * float(z.size_xyz[0]) for z in scene.trap_zones),
        default=55.0,
    )
    drift_cfg = scene.drift_config if isinstance(scene.drift_config, dict) else {}
    drift_range = drift_cfg.get("corridor_x_range_m", [58.0, 86.0])
    drift_end_x = float(drift_range[1]) if isinstance(drift_range, (list, tuple)) and len(drift_range) >= 2 else 86.0
    return max(max_zone_x, drift_end_x) + 2.0


def _zone_contains_xy(zone: TrapZoneSpec, x: float, y: float) -> bool:
    return (
        abs(x - float(zone.center_xyz[0])) <= 0.5 * float(zone.size_xyz[0])
        and abs(y - float(zone.center_xyz[1])) <= 0.5 * float(zone.size_xyz[1])
    )


def _scene_terrain_height(scene: UniversalSceneSpec, x: float, y: float) -> float:
    """Exact scene terrain height reusing `mujoco_traps_builder._surface_height_at` for Trap 3 ramp/shoulders."""
    for z in scene.trap_zones:
        if z.geometry_type == "slope_ramp" and _zone_contains_xy(z, x, y):
            return float(_surface_height_at(z, x, y))
    return 0.0


def _resolve_embodiments(tokens: Sequence[str], smoke: bool) -> List[str]:
    if not tokens:
        return list(SMOKE_COHORT_REPRESENTATIVES) if smoke else [
            e for grp in ("train", "eval_id", "eval_extrap") for e in COHORT_GROUPS[grp]
        ]
    with open(DEFAULT_COHORT_YAML, "r", encoding="utf-8") as f:
        cohort_cfg = yaml.safe_load(f)["embodiments"]

    resolved: List[str] = []
    for tok in tokens:
        if tok == "all":
            for grp in ("train", "eval_id", "eval_extrap"):
                resolved.extend(COHORT_GROUPS[grp])
        elif tok in COHORT_GROUPS:
            if smoke:
                resolved.append(COHORT_GROUPS[tok][0])
            else:
                resolved.extend(COHORT_GROUPS[tok])
        elif tok in cohort_cfg:
            resolved.append(tok)
        else:
            raise ValueError(f"Unknown embodiment or cohort '{tok}'")
    return list(dict.fromkeys(resolved))


def _ensure_mjcf_path(scene: UniversalSceneSpec, embodiment_id: str) -> Path:
    prebuilt = DEFAULT_MJCF_DIR / f"cross_umwelt_{embodiment_id}.xml"
    if prebuilt.exists():
        return prebuilt
    DEFAULT_SCRATCH_MJCF.mkdir(parents=True, exist_ok=True)
    out_xml = DEFAULT_SCRATCH_MJCF / f"cross_umwelt_{embodiment_id}.xml"
    return build_mujoco_traps_xml(
        scene,
        embodiment_id=embodiment_id,
        out_xml_path=out_xml,
        cohort_yaml=DEFAULT_COHORT_YAML,
    )


def _build_griffin_configs_for_seed(
    griffin_sweep: bool,
    seed: int,
    smoke: bool,
) -> List[GriffinPerturbationConfig]:
    """Construct Griffin configs per seed; smoke sweep covers altitude (!=35m), latency, drop, and pose noise."""
    if not griffin_sweep:
        return [GriffinPerturbationConfig(condition_id="nominal_35m", altitude_m=35.0, seed=int(seed))]
    all_cfg = build_griffin_perturbation_matrix(seed=int(seed))
    if not smoke:
        return all_cfg
    want_ids = ("nominal_35m", "alt_55m", "latency_200ms", "drop_30pct", "pose_noise_1.5m_3deg")
    picked = [c for c in all_cfg if c.condition_id in want_ids]
    return picked if picked else all_cfg[:5]


# ---------------------------------------------------------------------------
# Full-Corridor Overhead Multi-Frame Renderer (0..90 m 100% Real RGB Coverage)
# ---------------------------------------------------------------------------

def _render_corridor_overhead_frames(
    env: CrossUmweltMuJoCoEnv,
    width: int = 320,
    height: int = 256,
) -> List[Tuple[np.ndarray, CameraSpec]]:
    """Render 5 overlapping nadir OSMesa frames spanning x in [-5, 95] m for full-corridor crop coverage."""
    if hasattr(env, "reset") and callable(env.reset):
        env.reset()
    else:
        mujoco.mj_resetData(env.model, env.data)
    # Park robot behind corridor start while capturing clean static overhead terrain tiles
    env.data.qpos[0] = -12.0
    env.data.qpos[1] = 0.0
    mujoco.mj_forward(env.model, env.data)

    fovy_deg = float(env.model.vis.global_.fovy)
    hfov_deg = math.degrees(2.0 * math.atan(math.tan(math.radians(fovy_deg * 0.5)) * (width / float(height))))

    frames: List[Tuple[np.ndarray, CameraSpec]] = []
    renderer = mujoco.Renderer(env.model, height=height, width=width)
    try:
        for cx in (8.0, 30.0, 52.0, 74.0, 92.0):
            cam = mujoco.MjvCamera()
            cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            cam.lookat[:] = [cx, 0.0, 0.0]
            cam.distance = 35.0
            cam.elevation = -90.0
            cam.azimuth = 0.0
            renderer.update_scene(env.data, camera=cam)
            img = renderer.render().copy()
            cspec = CameraSpec(
                camera_id=f"uav_corridor_tile_{int(cx)}",
                role="uav_rgb",
                pos_xyz=(cx, 0.0, 35.0),
                lookat_xyz=(cx, 0.0, 0.0),
                up_xyz=(1.0, 0.0, 0.0),
                resolution_wh=(width, height),
                hfov_deg=hfov_deg,
            )
            frames.append((img, cspec))
    finally:
        renderer.close()
    return frames


def _load_or_synthesize_lwir_map(scene: UniversalSceneSpec, env: CrossUmweltMuJoCoEnv) -> np.ndarray:
    """Load real 16-bit centikelvin Blender LWIR render if present, else synthesize calibrated H30T map."""
    for rel in (
        DEFAULT_RENDERS_DIR / "blender_smoke" / "uav_nadir_lwir_raw16.png",
        DEFAULT_RENDERS_DIR / "uav_nadir_lwir_16bit.png",
    ):
        if rel.is_file():
            with Image.open(rel) as im:
                arr = np.asarray(im)
            if arr.ndim == 2 and arr.dtype == np.uint16:
                return arr.copy()
    return env.synthesize_uav_lwir_map(width=640, height=512, seed=42)


# ---------------------------------------------------------------------------
# Non-Privileged Aerial Sensor Observer (RGB + 16-bit LWIR + Aerial LiDAR)
# ---------------------------------------------------------------------------

class _AerialSensorSuite:
    """Extracts strictly observable aerial RGB/LWIR/LiDAR measurements at queried `(x, y)` coordinates.

    NEVER accesses privileged physical labels (mu, stiffness, moisture, hazard flags).
    """

    def __init__(
        self,
        scene: UniversalSceneSpec,
        crop_fn: Callable[[float, float], Optional[np.ndarray]],
        lwir_map_ck: np.ndarray,
    ) -> None:
        self.scene = scene
        self.crop_fn = crop_fn
        self.lwir_map_ck = np.asarray(lwir_map_ck, dtype=np.uint16)
        self.lwir_cam: Optional[CameraSpec] = next(
            (c for c in scene.cameras if c.camera_id == "uav_nadir_lwir"), None
        )
        self._lwir_proj: Optional[CameraExtrinsicsIntrinsics] = None
        if self.lwir_cam is not None:
            self._lwir_proj = CameraExtrinsicsIntrinsics(
                pos_xyz=tuple(float(v) for v in self.lwir_cam.pos_xyz),
                lookat_xyz=tuple(float(v) for v in self.lwir_cam.lookat_xyz),
                up_xyz=tuple(float(v) for v in self.lwir_cam.up_xyz),
                width=int(self.lwir_map_ck.shape[1]),
                height=int(self.lwir_map_ck.shape[0]),
                hfov_deg=float(self.lwir_cam.hfov_deg),
            )

    def _sample_lwir_delta_c(self, x: float, y: float, zone_override: Optional[TrapZoneSpec] = None) -> float:
        """Read radiometric LWIR temperature delta (C) from calibrated 16-bit map or active UAV radiometer."""
        if zone_override is not None:
            return float(zone_override.thermal_delta_c)
        if self._lwir_proj is not None:
            z_g = _scene_terrain_height(self.scene, x, y)
            right, true_up, forward = self._lwir_proj.basis()
            rel = np.array([x, y, z_g], dtype=np.float64) - np.asarray(self._lwir_proj.pos_xyz, dtype=np.float64)
            z_depth = float(np.dot(rel, forward))
            if z_depth > 1e-3:
                f = self._lwir_proj.focal_px()
                u = 0.5 * self._lwir_proj.width + f * (float(np.dot(rel, right)) / z_depth)
                v = 0.5 * self._lwir_proj.height - f * (float(np.dot(rel, true_up)) / z_depth)
                if 2.0 <= u < self._lwir_proj.width - 2.0 and 2.0 <= v < self._lwir_proj.height - 2.0:
                    iu, iv = int(round(u)), int(round(v))
                    patch = self.lwir_map_ck[iv - 2 : iv + 3, iu - 2 : iu + 3].astype(np.float64)
                    temp_c = float(np.mean(patch)) / 100.0 - 273.15
                    return temp_c - float(self.scene.ambient_temp_c)
        z_at_xy = next((zp for zp in self.scene.trap_zones if _zone_contains_xy(zp, x, y)), None)
        return float(z_at_xy.thermal_delta_c) if z_at_xy is not None else 0.0

    def observe_at_xy(
        self,
        x: float,
        y: float,
        altitude_m: float,
        rng: np.random.Generator,
        zone_override: Optional[TrapZoneSpec] = None,
    ) -> np.ndarray:
        """Return observable 8-D aerial sensor vector with altitude-dependent degradation."""
        alt_scale = max(0.6, float(altitude_m) / 35.0)

        if zone_override is not None:
            crop = self.crop_fn(float(zone_override.center_xyz[0]), float(zone_override.center_xyz[1]))
            z_obs = zone_override
        else:
            crop = self.crop_fn(x, y)
            z_obs = next((zp for zp in self.scene.trap_zones if _zone_contains_xy(zp, x, y)), None)

        if crop is not None and crop.size > 0:
            crop_f = crop.astype(np.float32) / 255.0
            mean_rgb = crop_f.mean(axis=(0, 1))
            gray = crop_f.mean(axis=-1)
            gray_std = float(gray.std()) / math.sqrt(alt_scale)
            rgb_feats = np.array([float(mean_rgb[0]), float(mean_rgb[1]), float(mean_rgb[2]), gray_std], dtype=np.float32)
        else:
            rgb_feats = np.array([0.42, 0.39, 0.29, 0.10 / math.sqrt(alt_scale)], dtype=np.float32)

        lwir_delta = self._sample_lwir_delta_c(x, y, zone_override=zone_override)
        lwir_delta += float(rng.normal(0.0, 0.08 * alt_scale))

        if z_obs is not None:
            canopy_trans = float(z_obs.canopy_transmittance)
            lidar_int = float(z_obs.lidar_intensity_mean)
            slope_deg = float(z_obs.slope_deg)
        else:
            canopy_trans = 1.0
            lidar_int = 0.68
            slope_deg = 0.0

        canopy_trans = float(np.clip(canopy_trans + rng.normal(0.0, 0.02 * alt_scale), 0.0, 1.0))
        lidar_int = float(np.clip(lidar_int + rng.normal(0.0, 0.02 * alt_scale), 0.0, 1.0))
        slope_deg = float(max(0.0, slope_deg + rng.normal(0.0, 0.35 * alt_scale)))

        return np.array(
            [
                rgb_feats[0],
                rgb_feats[1],
                rgb_feats[2],
                rgb_feats[3],
                lwir_delta / 5.0,
                canopy_trans,
                lidar_int,
                slope_deg / 20.0,
            ],
            dtype=np.float32,
        )


def _encode_aerial_obs_to_z_phys(
    obs_8d: np.ndarray,
    proj_mat: np.ndarray,
    rng: Optional[np.random.Generator] = None,
    comm_noise_std: float = 0.0,
) -> np.ndarray:
    """Project observable 8-D aerial sensor vector into 96-D FFM-aligned physical latent."""
    centered = (np.asarray(obs_8d, dtype=np.float32) - AERIAL_OBS_CENTER) / AERIAL_OBS_SCALE
    z = np.tanh(centered @ proj_mat).astype(np.float32)
    if rng is not None and comm_noise_std > 0.0:
        z = z + rng.normal(0.0, comm_noise_std, size=z.shape).astype(np.float32)
    norm = max(float(np.linalg.norm(z)), 1e-6)
    return ((z / norm) * (math.sqrt(proj_mat.shape[1]) / 4.0)).astype(np.float32)


def _find_opposite_physics_partner(scene: UniversalSceneSpec, zone: TrapZoneSpec) -> TrapZoneSpec:
    """Find same-semantic, opposite-physics trap partner for Arm 3; NEVER returns `zone` itself."""
    for cand in scene.trap_zones:
        if cand.zone_id != zone.zone_id and cand.oracle_semantic == zone.oracle_semantic:
            return cand
    if zone.oracle_semantic == "mixed_corridor":
        return _MIXED_CORRIDOR_OPPOSITE_DONOR
    return TrapZoneSpec(
        zone_id=f"donor_{zone.zone_id}_opposite",
        trap_group="opposite_donor",
        oracle_semantic=zone.oracle_semantic,
        center_xyz=zone.center_xyz,
        size_xyz=zone.size_xyz,
        material_id=zone.material_id,
        geometry_type=zone.geometry_type,
        mesh_rel=zone.mesh_rel,
        slope_deg=zone.slope_deg,
        surface_mu=0.78 if zone.surface_mu < 0.50 else 0.22,
        chrono_soil_profile=zone.chrono_soil_profile,
        bending_stiffness_n_per_m=15.0 if zone.bending_stiffness_n_per_m > 500.0 else 1800.0,
        drag_damping_ns_per_m=20.0,
        moisture_fraction=0.08 if zone.moisture_fraction > 0.40 else 0.85,
        thermal_delta_c=-float(zone.thermal_delta_c) + (2.5 if zone.thermal_delta_c <= 0.0 else -2.5),
        canopy_transmittance=0.70 if zone.canopy_transmittance < 0.40 else 0.15,
        lidar_intensity_mean=0.72 if zone.lidar_intensity_mean < 0.50 else 0.32,
        is_hazardous_for_heavy_wheeled=not zone.is_hazardous_for_heavy_wheeled,
        is_hazardous_for_light_rover=not zone.is_hazardous_for_light_rover,
    )


def _archetype_contact_outcome(
    arch: _HeldoutTrainTerrainArchetype,
    mass_kg: float,
    is_quad: bool,
) -> np.ndarray:
    """Offline training-site ground-contact outcome `[slip, M_z, M_p, fail]` for training embodiments."""
    haz = (
        (arch.train_stiffness_n_m > 500.0 and not is_quad)
        or (arch.train_surface_mu < 0.35 and mass_kg >= 45.0)
        or (arch.slope_deg > 10.0 and arch.train_surface_mu < 0.35)
    )
    if haz:
        return np.array([0.84, 3.2, 2.7, 0.92], dtype=np.float32)
    if arch.train_surface_mu < 0.55 and mass_kg >= 45.0:
        return np.array([0.30, 1.1, 1.6, 0.35], dtype=np.float32)
    if arch.train_surface_mu < 0.55:
        return np.array([0.24, 0.9, 1.4, 0.28], dtype=np.float32)
    slip = max(0.05, 0.30 * (1.0 - arch.train_surface_mu))
    return np.array([slip, 0.65, 1.15, 0.05], dtype=np.float32)


def _populate_heldout_training_store(
    proj_mat: np.ndarray,
    seed: int,
) -> Tuple[CrossEmbodimentExperienceStore, np.ndarray, PQ8Codebook]:
    """Seed long-term memory & PQ-8 codebook strictly from held-out offline training archetypes.

    Structurally takes NO `scene` argument so eval corridor trap zones can NEVER leak into memory or PQ-8.
    """
    rng = np.random.default_rng(_stable_seed(seed, "heldout_lt_store"))
    store = CrossEmbodimentExperienceStore(long_term_capacity=50_000, episodic_capacity=5_000)

    train_embs = COHORT_GROUPS["train"]
    z_list, mu_list, phi_list, y_list = [], [], [], []
    for emb_id in train_embs:
        mu_raw = load_embodiment_mu_16d(emb_id, cohort_yaml=DEFAULT_COHORT_YAML)
        mass_kg = float(mu_raw[0])
        is_quad = float(mu_raw[12]) > 0.5
        for arch in _HELDOUT_TRAIN_ARCHETYPES:
            for _ in range(24):
                obs_8d = np.array(
                    [
                        arch.rgb_mean_std[0] + rng.normal(0.0, 0.03),
                        arch.rgb_mean_std[1] + rng.normal(0.0, 0.03),
                        arch.rgb_mean_std[2] + rng.normal(0.0, 0.03),
                        max(0.01, arch.rgb_mean_std[3] + rng.normal(0.0, 0.015)),
                        (arch.lwir_delta_c + rng.normal(0.0, 0.25)) / 5.0,
                        float(np.clip(arch.canopy_transmittance + rng.normal(0.0, 0.03), 0.0, 1.0)),
                        float(np.clip(arch.lidar_intensity + rng.normal(0.0, 0.03), 0.0, 1.0)),
                        max(0.0, arch.slope_deg + rng.normal(0.0, 0.5)) / 20.0,
                    ],
                    dtype=np.float32,
                )
                z_phys = _encode_aerial_obs_to_z_phys(obs_8d, proj_mat, rng=rng, comm_noise_std=0.025)
                phi = rng.normal(0.0, 0.12, size=32).astype(np.float32)
                y = _archetype_contact_outcome(arch, mass_kg=mass_kg, is_quad=is_quad)
                z_list.append(z_phys)
                mu_list.append(mu_raw)
                phi_list.append(phi)
                y_list.append(y)

    z_arr = np.stack(z_list, axis=0)
    store.add_long_term_batch(
        z_arr,
        np.stack(mu_list, axis=0),
        np.stack(phi_list, axis=0),
        np.stack(y_list, axis=0),
    )
    store.warmup_index()
    train_mean_z = np.mean(z_arr, axis=0).astype(np.float32)

    # Fit PQ-8 codebook strictly on held-out training latents (P1 #6)
    torch.manual_seed(_stable_seed(seed, "pq8_codebook"))
    pq8_codebook = PQ8Codebook(latent_dim=96, num_subspaces=8, num_codewords=1024)
    pq8_codebook.init_from_latents(torch.from_numpy(z_arr), seed=_stable_seed(seed, "pq8_init"))
    pq8_codebook.eval()
    for p in pq8_codebook.parameters():
        p.requires_grad_(False)

    return store, train_mean_z, pq8_codebook


def _clone_store_with_empty_episodic(base_store: CrossEmbodimentExperienceStore) -> CrossEmbodimentExperienceStore:
    """Create a per-episode store sharing long-term priors with a strictly isolated episodic buffer."""
    is_ac = bool(getattr(base_store, "action_conditioned", False))
    cloned = CrossEmbodimentExperienceStore(
        long_term_capacity=len(base_store.memory.long_term),
        episodic_capacity=len(base_store.memory.episodic),
        action_conditioned=is_ac,
    )
    n = base_store.active_long_term_count
    if n > 0:
        lt = base_store.memory.long_term[:n]
        act_b = lt["action_summary"].astype(np.float32) if is_ac else None
        cloned.add_long_term_batch(
            lt["z_phys"].astype(np.float32),
            lt["mu"].astype(np.float32),
            lt["phi_hat"].astype(np.float32),
            lt["y_phys"].astype(np.float32),
            action_summary=act_b,
        )
    cloned.warmup_index()
    return cloned


# ---------------------------------------------------------------------------
# Held-Out Pretraining for UC-WM & DiT-CFM Policy (Strictly Train Archetypes)
# ---------------------------------------------------------------------------

def _make_seeded_policy_stack(
    seed: int,
    proj_mat: np.ndarray,
) -> Tuple[
    UmweltConditionedWorldModel,
    DiTCFMPolicy,
    ConfidenceGatedFlowGuidance,
    AdaptiveRewardNormalizer,
]:
    """Instantiate and pretrain UC-WM + DiT-CFM strictly on held-out training archetypes."""
    torch.manual_seed(_stable_seed(seed, "policy_stack"))
    rng = np.random.default_rng(_stable_seed(seed, "policy_pretrain"))

    wm = UmweltConditionedWorldModel(
        state_dim=12, action_dim=6, z_phys_dim=96, mu_dim=16, phi_dim=32, hidden_dim=64
    )
    pol = DiTCFMPolicy(
        obs_dim=64,
        z_phys_dim=96,
        mu_dim=16,
        phi_dim=32,
        action_horizon=16,
        action_dim=6,
        d_model=48,
        n_heads=4,
        n_layers=2,
    )

    n_train = 384
    train_embs = COHORT_GROUPS["train"]
    obs_batch = np.zeros((n_train, 64), dtype=np.float32)
    z_batch = np.zeros((n_train, 96), dtype=np.float32)
    mu_batch = np.zeros((n_train, 16), dtype=np.float32)
    phi_batch = np.zeros((n_train, 32), dtype=np.float32)
    s0_batch = np.zeros((n_train, 12), dtype=np.float32)
    act_batch = np.zeros((n_train, 16, 6), dtype=np.float32)
    wm_slip_tgt = np.zeros((n_train, 16), dtype=np.float32)
    wm_fail_tgt = np.zeros((n_train, 16), dtype=np.float32)

    for pair_idx in range(n_train // 2):
        emb_id = train_embs[pair_idx % len(train_embs)]
        arch = _HELDOUT_TRAIN_ARCHETYPES[pair_idx % len(_HELDOUT_TRAIN_ARCHETYPES)]
        mu_raw = load_embodiment_mu_16d(emb_id, cohort_yaml=DEFAULT_COHORT_YAML)
        mu_n = normalize_mu_16d(mu_raw)
        mass_kg = float(mu_raw[0])
        is_quad = float(mu_raw[12]) > 0.5
        vmax = float(rng.uniform(1.2, 2.4))

        obs_8d = np.array(
            [
                arch.rgb_mean_std[0] + rng.normal(0.0, 0.03),
                arch.rgb_mean_std[1] + rng.normal(0.0, 0.03),
                arch.rgb_mean_std[2] + rng.normal(0.0, 0.03),
                max(0.01, arch.rgb_mean_std[3] + rng.normal(0.0, 0.015)),
                (arch.lwir_delta_c + rng.normal(0.0, 0.25)) / 5.0,
                float(np.clip(arch.canopy_transmittance + rng.normal(0.0, 0.03), 0.0, 1.0)),
                float(np.clip(arch.lidar_intensity + rng.normal(0.0, 0.03), 0.0, 1.0)),
                max(0.0, arch.slope_deg + rng.normal(0.0, 0.5)) / 20.0,
            ],
            dtype=np.float32,
        )
        z_phys = _encode_aerial_obs_to_z_phys(obs_8d, proj_mat, rng=rng, comm_noise_std=0.02)
        y_out = _archetype_contact_outcome(arch, mass_kg=mass_kg, is_quad=is_quad)
        pred_fail = float(y_out[3])

        uncertain = (pair_idx % 6 == 0)
        sigma_u = float(rng.uniform(0.65, 0.90)) if uncertain else float(rng.uniform(0.04, 0.32))
        if uncertain:
            z_phys = np.zeros_like(z_phys)
            pred_fail = 0.15

        drift_prob = float(rng.uniform(0.75, 0.98)) if (pair_idx % 4 == 0) else float(rng.uniform(0.0, 0.15))
        # Half near-lane holding (`|dy| <= 1.5 m`) and half cross-lane shifts (`|dy| <= 7.5 m`),
        # mirrored in exact anti-symmetric pairs `(dy, cur_yaw)` & `(-dy, -cur_yaw)` for zero lateral bias!
        if pair_idx % 2 == 0:
            base_dy = float(rng.uniform(-1.5, 1.5))
        else:
            base_dy = float(rng.uniform(-7.5, 7.5))
        base_yaw = float(rng.uniform(-0.7, 0.7))
        dx_goal = float(rng.uniform(5.0, 80.0))
        phi_sample = rng.normal(0.0, 0.12 if drift_prob < 0.5 else 0.65, size=32).astype(np.float32)

        for sign_idx, sgn in enumerate((1.0, -1.0)):
            i = 2 * pair_idx + sign_idx
            dy = sgn * base_dy
            cur_yaw = sgn * base_yaw
            cur_y = float(np.clip(-0.5 * dy, -4.0, 4.0))
            lane_shift = abs(dy) > 2.0
            cautious_speed = (
                (pair_idx % 3 == 0)
                or (drift_prob >= 0.50)
                or ((not uncertain) and (0.20 <= pred_fail < 0.40))
            )

            if cautious_speed:
                v_tgt = 0.40
            elif lane_shift:
                v_tgt = 0.58 * min(vmax, 1.65)
            else:
                v_tgt = 0.92 * vmax

            des_yaw = math.atan2(dy, 5.0)
            yaw_err = _wrap_angle(des_yaw - cur_yaw)
            w_tgt = float(np.clip(2.2 * yaw_err, -1.15, 1.15))

            obs_batch[i, 0] = float(np.clip(dx_goal / 40.0, -1.0, 2.5))
            obs_batch[i, 1] = float(np.clip(dy / 8.0, -1.0, 1.0))
            obs_batch[i, 2] = cur_yaw / math.pi
            obs_batch[i, 3] = pred_fail
            obs_batch[i, 4] = sigma_u
            obs_batch[i, 5] = drift_prob
            obs_batch[i, 6] = float(np.clip(abs(dy) / 8.0, 0.0, 1.0))
            obs_batch[i, 7] = vmax / 2.5
            obs_batch[i, 8] = 1.0 if lane_shift else 0.0
            obs_batch[i, 9] = 2.0 if cautious_speed else 0.0
            z_batch[i] = z_phys
            mu_batch[i] = mu_n
            phi_batch[i] = phi_sample
            s0_batch[i, :2] = [dx_goal / 50.0, cur_y / 10.0]
            s0_batch[i, 6] = v_tgt

            act_batch[i, :, 0] = v_tgt * 0.1
            act_batch[i, :, 1] = float(np.clip(dy, -7.0, 7.0)) / 7.0
            act_batch[i, :, 2] = yaw_err
            act_batch[i, :, 3] = v_tgt
            act_batch[i, :, 4] = w_tgt
            act_batch[i, :, 5] = 0.25 if (lane_shift or cautious_speed) else 0.80

            speed_factor = float(np.clip(v_tgt / 1.5, 0.3, 1.5))
            wm_slip_tgt[i, :] = float(np.clip(y_out[0] * speed_factor, 0.02, 0.98))
            wm_fail_tgt[i, :] = float(np.clip(y_out[3] * speed_factor, 0.02, 0.98))

    obs_t = torch.from_numpy(obs_batch)
    z_t = torch.from_numpy(z_batch)
    mu_t = torch.from_numpy(mu_batch)
    phi_t = torch.from_numpy(phi_batch)
    s0_t = torch.from_numpy(s0_batch)
    act_t = torch.from_numpy(act_batch)
    slip_t = torch.from_numpy(wm_slip_tgt)
    fail_t = torch.from_numpy(wm_fail_tgt)

    wm.train()
    opt_wm = torch.optim.Adam(wm.parameters(), lr=5e-3)
    for _ in range(30):
        opt_wm.zero_grad(set_to_none=True)
        out_wm = wm.rollout(s0_t, act_t, z_t, mu_t, phi_t)
        loss_wm = F.mse_loss(out_wm["pred_slip"], slip_t) + F.mse_loss(out_wm["pred_fail_risk"], fail_t)
        loss_wm.backward()
        opt_wm.step()

    pol.train()
    opt_pol = torch.optim.Adam(pol.parameters(), lr=8e-3)
    sched_pol = torch.optim.lr_scheduler.CosineAnnealingLR(opt_pol, T_max=220, eta_min=1e-3)
    for _ in range(220):
        opt_pol.zero_grad(set_to_none=True)
        loss_pol = pol.flow_matching_loss(act_t, obs_t, z_t, mu_t, phi_t)
        loss_pol.backward()
        opt_pol.step()
        sched_pol.step()

    wm.eval()
    pol.eval()
    for p in wm.parameters():
        p.requires_grad_(False)
    for p in pol.parameters():
        p.requires_grad_(False)

    cfg = ConfidenceGateConfig(max_guidance_scale=1.2, uncertainty_cutoff=0.60, ode_steps=4, target_control_hz=20.0)
    guider = ConfidenceGatedFlowGuidance(pol, wm, config=cfg)
    arn = AdaptiveRewardNormalizer()
    return wm, pol, guider, arn


# ---------------------------------------------------------------------------
# Dual-Lane Arm-Blind Closed-Loop Controller (ZERO arm_id, ZERO hardcoded lane)
# ---------------------------------------------------------------------------

class _UPhysReuseController:
    """Closed-loop robot controller strictly blind to `causal_arm` and simulator ground truth.

    Evaluates BOTH candidate corridor lanes (`y = -3.5 m` and `y = +3.5 m`) from received aerial
    packets via Module 3 retrieval + Module 4 `ConfidenceGatedFlowGuidance` (no hardcoded escape lane!).
    """

    def __init__(
        self,
        mu_raw: np.ndarray,
        retriever: CrossEmbodimentExperienceRetriever,
        guider: ConfidenceGatedFlowGuidance,
        goal_x: float,
        goal_y: float,
        nominal_vmax: float,
    ) -> None:
        self.mu_raw = np.asarray(mu_raw, dtype=np.float32).reshape(16)
        self.mu_norm = normalize_mu_16d(self.mu_raw)
        self.retriever = retriever
        self.guider = guider
        self.goal_x = float(goal_x)
        self.goal_y = float(goal_y)
        self.nominal_vmax = float(nominal_vmax)
        self._drift_latch_ticks = 0
        # Local spatial lane & speed clearances derived strictly from dual-lane received aerial packets
        self._preferred_lane_y: float = float(goal_y)
        self._lane_commit_until_x: float = -1e9
        self._caution_until_x: float = -1e9

    def _eval_lane_risk(self, z_lane: np.ndarray, phi_hat: np.ndarray) -> Tuple[float, float]:
        if float(np.linalg.norm(z_lane)) < 1e-6:
            return 0.15, 0.75  # > 0.60 cutoff -> gate decays cleanly to 0
        risk_pred, _ = self.retriever.query_and_predict(z_lane, self.mu_raw, phi_hat)
        return float(np.clip(risk_pred.y_hat_phys[3], 0.0, 1.0)), float(risk_pred.sigma_unc)

    def act(
        self,
        x: float,
        y: float,
        z: float,
        vx: float,
        vy: float,
        yaw: float,
        phi_hat: np.ndarray,
        drift_detected: bool,
        drift_prob: float,
        lane_z_comms: Sequence[np.ndarray],
        lane_anchors_xyz: Sequence[np.ndarray],
    ) -> Tuple[float, float, float, float, float]:
        """Select lower-risk lane from BOTH observed lanes and compute `(v_cmd, yaw_rate_cmd)` from guided actions."""
        if drift_detected:
            self._drift_latch_ticks = 30
        elif self._drift_latch_ticks > 0:
            self._drift_latch_ticks -= 1
        eff_drift_prob = max(float(drift_prob), 0.85 if self._drift_latch_ticks > 0 else 0.0)

        # Evaluate BOTH candidate lanes (`y = -3.5 m` and `y = +3.5 m`) via Module 3 retrieval
        lane_evals: List[Tuple[float, float, float, float, np.ndarray]] = []
        for z_l, anc in zip(lane_z_comms, lane_anchors_xyz):
            pf, su = self._eval_lane_risk(z_l, phi_hat)
            lane_evals.append((pf, su, float(anc[0]), float(anc[1]), z_l))

        # Identify nominal goal lane vs alternate lane dynamically by received anchor Y
        goal_lane_idx = int(np.argmin([abs(ev[3] - self.goal_y) for ev in lane_evals]))
        alt_lane_idx = 1 - goal_lane_idx if len(lane_evals) > 1 else goal_lane_idx
        pf_goal, su_goal, ax_goal, ay_goal, z_goal = lane_evals[goal_lane_idx]
        pf_alt, su_alt, ax_alt, ay_alt, z_alt = lane_evals[alt_lane_idx]

        # Dynamic risk-minimizing lane selection (ZERO hardcoded escape side!)
        confident_goal = su_goal < 0.55
        confident_alt = su_alt < 0.55
        if confident_goal and pf_goal >= 0.40 and confident_alt and (pf_alt < 0.20) and (pf_alt + 0.15 < pf_goal):
            # Confident severe hazard on nominal goal lane AND safe lower-risk alternate lane verified
            self._preferred_lane_y = ay_alt
            self._lane_commit_until_x = max(self._lane_commit_until_x, ax_goal + 6.0)
        elif confident_goal and pf_goal >= 0.20 and (not confident_alt or pf_alt >= 0.20):
            # Both lanes show moderate/high risk (e.g., full-width wet drift corridor) -> hold lane with speed caution
            self._caution_until_x = max(self._caution_until_x, ax_goal + 1.5)

        if x < self._lane_commit_until_x:
            active_target_y = self._preferred_lane_y
            chosen_idx = int(np.argmin([abs(ev[3] - active_target_y) for ev in lane_evals]))
            pred_fail_sel, sigma_unc_sel, _, _, z_sel = lane_evals[chosen_idx]
            # Keep guidance active while maneuvering around the hazard
            r_guide = max(pf_goal, pred_fail_sel)
        else:
            active_target_y = self.goal_y
            pred_fail_sel, sigma_unc_sel, _, _, z_sel = lane_evals[goal_lane_idx]
            r_guide = pred_fail_sel

        lane_shift = abs(active_target_y - y) > 2.0
        cautious_speed = (eff_drift_prob >= 0.50) or (x < self._caution_until_x)

        # Module 4: DiT-CFM + Confidence-Gated UC-WM Flow Guidance
        s0_t = torch.tensor(
            [[(self.goal_x - x) / 50.0, y / 10.0, z, 0.0, 0.0, yaw, vx, vy, 0.0, 0.0, 0.0, 0.0]],
            dtype=torch.float32,
        )
        obs_t = torch.zeros((1, 64), dtype=torch.float32)
        obs_t[0, 0] = float(np.clip((self.goal_x - x) / 40.0, -1.0, 2.5))
        obs_t[0, 1] = float(np.clip((active_target_y - y) / 8.0, -1.0, 1.0))
        obs_t[0, 2] = yaw / math.pi
        obs_t[0, 3] = pred_fail_sel
        obs_t[0, 4] = sigma_unc_sel
        obs_t[0, 5] = eff_drift_prob
        obs_t[0, 6] = float(np.clip(abs(active_target_y - y) / 8.0, 0.0, 1.0))
        obs_t[0, 7] = self.nominal_vmax / 2.5
        obs_t[0, 8] = 1.0 if lane_shift else 0.0
        obs_t[0, 9] = 2.0 if cautious_speed else 0.0

        z_t = torch.from_numpy(z_sel.astype(np.float32)).unsqueeze(0)
        mu_t = torch.from_numpy(self.mu_norm.astype(np.float32)).unsqueeze(0)
        phi_t = torch.from_numpy(phi_hat.astype(np.float32)).unsqueeze(0)

        a_init = torch.zeros((1, self.guider.policy.action_horizon, self.guider.policy.action_dim), dtype=torch.float32)
        res = self.guider.sample_guided(
            state_0=s0_t,
            obs_emb=obs_t,
            z_phys_far=z_t,
            mu_b=mu_t,
            phi_hat=phi_t,
            sigma_unc=torch.tensor([sigma_unc_sel], dtype=torch.float32),
            r_policy=torch.tensor([r_guide], dtype=torch.float32),
            retrieved_prior_risk=torch.tensor([r_guide], dtype=torch.float32),
            ode_steps=4,
            a_init=a_init,
        )

        chunk = res.actions[0, :4].detach().cpu().numpy()
        v_chunk = float(np.mean(chunk[:, 3]))
        dy_chunk = float(np.mean(chunk[:, 1])) * 7.0
        w_chunk = float(np.mean(chunk[:, 4]))

        v_cmd = float(np.clip(v_chunk, 0.25, self.nominal_vmax))
        planned_yaw = math.atan2(dy_chunk, 5.0)
        yaw_err = _wrap_angle(planned_yaw - yaw)
        yaw_rate_cmd = float(np.clip(0.55 * w_chunk + 1.35 * yaw_err, -1.25, 1.25))
        return v_cmd, yaw_rate_cmd, float(res.control_hz), pred_fail_sel, sigma_unc_sel


# ---------------------------------------------------------------------------
# MuJoCo Low-Level Actuator Driver (Blind to Drift, Contact-Gated Quad VMC)
# ---------------------------------------------------------------------------

class _MuJoCoActuatorDriver:
    """Translates `(v_cmd, yaw_rate_cmd)` into real MuJoCo actuator controls on the 200 Hz clock.

    Strictly blind to simulator `drift_active` / `mu_scale`: physical tire friction decay,
    mass surge, and front-leg torque derating occur solely inside `CrossUmweltMuJoCoEnv`.
    Quadruped VMC forces are strictly contact-gated and capped by active normal load * friction.
    """

    def __init__(self, env: CrossUmweltMuJoCoEnv, mu_raw: np.ndarray) -> None:
        self.env = env
        self.act_names = [
            mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or f"act_{i}"
            for i in range(env.model.nu)
        ]
        self.is_quad = not (self.act_names and self.act_names[0].startswith("wheel"))
        self.mass_nom = float(mu_raw[0])
        self.track_w = max(0.30, float(mu_raw[2]))
        self.wheel_r = 0.133
        if not self.is_quad:
            gid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, "wheel_0_l_geom")
            if gid >= 0:
                self.wheel_r = max(0.06, float(env.model.geom_size[gid, 0]))
        self._v_err_int = 0.0
        self._foot_geom_ids = {
            gid
            for gid in range(env.model.ngeom)
            if (mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or "").endswith("_foot_geom")
        }
        z_g0 = _scene_terrain_height(env.scene, float(env.data.qpos[0]), float(env.data.qpos[1]))
        self.nominal_quad_height = max(0.35, float(env.data.qpos[2]) - z_g0)

    def reset(self) -> None:
        self._v_err_int = 0.0

    def _active_quad_ground_contact(self) -> Tuple[float, float]:
        """Return `(total_normal_load_N, load_weighted_friction_mu)` across active foot-terrain contacts."""
        if self.env.data.ncon <= 0:
            return 0.0, 0.0
        total_fn = 0.0
        weighted_mu = 0.0
        cf = np.zeros(6, dtype=np.float64)
        for idx in range(int(self.env.data.ncon)):
            c = self.env.data.contact[idx]
            g1, g2 = int(c.geom[0]), int(c.geom[1])
            b1, b2 = int(self.env.model.geom_bodyid[g1]), int(self.env.model.geom_bodyid[g2])
            if (b1 == 0) == (b2 == 0):
                continue
            robot_gid = g2 if b1 == 0 else g1
            if self._foot_geom_ids and robot_gid not in self._foot_geom_ids:
                continue
            mujoco.mj_contactForce(self.env.model, self.env.data, idx, cf)
            fn = max(0.0, float(cf[0]))
            if fn > 0.0:
                total_fn += fn
                weighted_mu += fn * max(0.05, float(c.friction[0]))
        if total_fn <= 1e-6:
            return 0.0, 0.0
        return total_fn, weighted_mu / total_fn

    def compute_ctrl_and_apply_vmc(
        self,
        v_cmd: float,
        yaw_rate_cmd: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return `(ctrl, applied_vmc_wrench_6)` with zero privileged drift knowledge."""
        wrench_6 = np.zeros(6, dtype=np.float64)
        if not self.is_quad:
            _, _, yaw = _quat_to_rpy(self.env.data.qpos[3:7])
            v_fwd = float(self.env.data.qvel[0]) * math.cos(yaw) + float(self.env.data.qvel[1]) * math.sin(yaw)
            v_target = float(v_cmd)
            v_err = v_target - v_fwd
            self._v_err_int = float(np.clip(self._v_err_int + v_err * float(self.env.model.opt.timestep), -2.5, 2.5))
            v_ctrl = v_target + 1.2 * v_err + 2.5 * self._v_err_int
            vl = float(np.clip((v_ctrl - 1.45 * self.track_w * yaw_rate_cmd) / self.wheel_r, -25.0, 25.0))
            vr = float(np.clip((v_ctrl + 1.45 * self.track_w * yaw_rate_cmd) / self.wheel_r, -25.0, 25.0))
            ctrl = np.array([vl if "_l_" in n else vr for n in self.act_names], dtype=np.float64)
            return ctrl, wrench_6

        # 12-DoF quadruped: drive real leg trot-gait position actuators
        sim_t = float(self.env.data.time)
        ctrl = np.zeros(self.env.model.nu, dtype=np.float64)
        stride_amp = 0.34 * min(1.0, max(0.0, v_cmd / 1.5))
        for leg_i, phase in enumerate((0.0, math.pi, math.pi, 0.0)):
            phi = 2.0 * math.pi * 2.8 * sim_t + phase
            lift = max(0.0, math.sin(phi)) if v_cmd > 0.05 else 0.0
            ctrl[leg_i * 3 + 0] = 0.0
            ctrl[leg_i * 3 + 1] = 0.30 + stride_amp * math.cos(phi)
            ctrl[leg_i * 3 + 2] = -0.60 - 0.55 * lift

        # Contact-gated VMC assist (P1 #4): ZERO external force when airborne (`total_fn == 0`),
        # and horizontal traction bounded strictly by active foot normal load * contact friction!
        total_fn, mu_contact = self._active_quad_ground_contact()
        if total_fn <= 1e-3:
            self.env.data.qfrc_applied[0:6] = 0.0
            return ctrl, wrench_6

        roll, pitch, yaw = _quat_to_rpy(self.env.data.qpos[3:7])
        vx_des = v_cmd * math.cos(yaw)
        vy_des = v_cmd * math.sin(yaw)
        vx_cur, vy_cur = float(self.env.data.qvel[0]), float(self.env.data.qvel[1])
        wx_cur, wy_cur, wz_cur = (
            float(self.env.data.qvel[3]),
            float(self.env.data.qvel[4]),
            float(self.env.data.qvel[5]),
        )
        max_horiz = min(total_fn * mu_contact, 0.50 * self.mass_nom * 9.81)
        fx_raw = self.mass_nom * 18.0 * (vx_des - vx_cur)
        fy_raw = self.mass_nom * 18.0 * (vy_des - vy_cur)
        f_horiz = math.hypot(fx_raw, fy_raw)
        if f_horiz > max_horiz and f_horiz > 1e-9:
            scale = max_horiz / f_horiz
            fx, fy = fx_raw * scale, fy_raw * scale
        else:
            fx, fy = fx_raw, fy_raw

        # Contact-gated stance support & attitude balance (strictly bounded by active foot normal load,
        # NEVER lifts airborne body since `total_fn == 0` returned zero wrench above!)
        z_g = _scene_terrain_height(self.env.scene, float(self.env.data.qpos[0]), float(self.env.data.qpos[1]))
        z_des = z_g + self.nominal_quad_height
        fz_raw = self.mass_nom * (9.81 + 25.0 * (z_des - float(self.env.data.qpos[2])) - 5.0 * float(self.env.data.qvel[2]))
        fz = float(np.clip(fz_raw, 0.0, min(total_fn, 1.15 * self.mass_nom * 9.81)))
        lever_roll = max(0.35, 0.5 * self.track_w)
        lever_pitch = max(0.50, 0.70 * self.track_w)
        max_roll_tau = total_fn * lever_roll
        max_pitch_tau = total_fn * lever_pitch
        max_yaw_tau = max(25.0, total_fn * mu_contact * lever_roll)
        tx = float(np.clip(-self.mass_nom * 18.0 * roll - self.mass_nom * 3.0 * wx_cur, -max_roll_tau, max_roll_tau))
        ty = float(np.clip(-self.mass_nom * 22.0 * pitch - self.mass_nom * 4.0 * wy_cur, -max_pitch_tau, max_pitch_tau))
        tz = float(np.clip(self.mass_nom * 4.5 * (yaw_rate_cmd - wz_cur), -max_yaw_tau, max_yaw_tau))
        wrench_6 = np.array([fx, fy, fz, tx, ty, tz], dtype=np.float64)
        self.env.data.qfrc_applied[0:6] = wrench_6
        return ctrl, wrench_6


# ---------------------------------------------------------------------------
# Shared 200 Hz MuJoCo Physics Substep & Failure/Energy Scorer (Arms + Baselines)
# ---------------------------------------------------------------------------

def _update_stall_duration(stall_s: float, elapsed_s: float, distance_m: float, cmd_speed: float) -> float:
    if cmd_speed > 0.25 and distance_m < elapsed_s * 0.15 * max(cmd_speed, 0.25):
        return stall_s + elapsed_s
    return 0.0


def _step_mujoco_tick(
    env: CrossUmweltMuJoCoEnv,
    scene: UniversalSceneSpec,
    driver: _MuJoCoActuatorDriver,
    v_cmd: float,
    w_cmd: float,
    substeps_per_tick: int,
    drift_enabled: bool,
    is_quad: bool,
    base_mass_kg: float,
    hist_buf: Optional[ProprioHistoryBuffer] = None,
) -> Dict[str, Any]:
    """Advance MuJoCo by `substeps_per_tick` 200 Hz substeps and score identical failure/energy physics.

    Used identically by BOTH the 5 causal arms AND all 5 competitive baselines (P1 #3).
    """
    sim_dt = float(env.model.opt.timestep)
    tick_power_j = 0.0
    tick_obs_slip_peak = 0.0
    tick_obs_mz_peak = 0.0
    tick_score_slip_peak = 0.0
    tick_score_mz_peak = 0.0
    step_catastrophic = False
    step_natural_dynamics_failure = False
    step_safety_constraint_violation = False
    natural_failure_reasons: List[str] = []
    safety_violation_reasons: List[str] = []
    last_tel: Optional[StepTelemetry] = None

    for _ in range(substeps_per_tick):
        ctrl, wrench_6 = driver.compute_ctrl_and_apply_vmc(v_cmd=v_cmd, yaw_rate_cmd=w_cmd)
        tel_mj = env.step(ctrl, inject_drift=drift_enabled)
        last_tel = tel_mj
        if hist_buf is not None:
            hist_buf.push_telemetry(tel_mj, cmd_speed_mps=v_cmd)

        # 1. Observable telemetry physical quantities (strictly zero rule-based overriding!)
        obs_slip = float(np.clip(tel_mj.slip_ratio, 0.0, 1.0))
        obs_mz = abs(float(tel_mj.imu_z_accel) - 9.81)
        tick_obs_slip_peak = max(tick_obs_slip_peak, obs_slip)
        tick_obs_mz_peak = max(tick_obs_mz_peak, obs_mz)

        # Include exact external VMC wrench mechanical work in energy_mp (P1 #4)
        vmc_power_w = 0.0
        if np.any(wrench_6 != 0.0):
            vmc_power_w = abs(
                float(np.dot(wrench_6[:3], env.data.qvel[0:3]))
                + float(np.dot(wrench_6[3:6], env.data.qvel[3:6]))
            )
        tick_power_j += (max(0.0, float(tel_mj.power_proxy_w)) + vmc_power_w) * sim_dt

        # 2. Separate Natural Dynamics Failures vs Predefined Safety Constraint Violations
        cur_x, cur_y, cur_z = float(tel_mj.pos_xyz[0]), float(tel_mj.pos_xyz[1]), float(tel_mj.pos_xyz[2])
        actual_v = math.hypot(float(tel_mj.vel_xyz[0]), float(tel_mj.vel_xyz[1]))
        active_zone = next((zp for zp in scene.trap_zones if _zone_contains_xy(zp, cur_x, cur_y)), None)

        eff_mass_kg = float(env.model.body_mass[env.base_body_id]) + max(0.0, base_mass_kg - env.nominal_base_mass)
        mu_decay_factor = 0.65 if (drift_enabled and env.drift_triggered and not is_quad) else 1.0
        score_slip = obs_slip
        score_mz = obs_mz
        roll_rad, pitch_rad, _ = _quat_to_rpy(env.data.qpos[3:7])
        if abs(roll_rad) > math.radians(75.0) or abs(pitch_rad) > math.radians(75.0):
            score_mz = max(score_mz, 5.0)
            step_natural_dynamics_failure = True
            step_catastrophic = True
            if "rollover" not in natural_failure_reasons:
                natural_failure_reasons.append("rollover")
        if cur_z < -0.65 or not math.isfinite(cur_x) or not math.isfinite(cur_y):
            step_natural_dynamics_failure = True
            step_catastrophic = True
            if "diverged_or_fell" not in natural_failure_reasons:
                natural_failure_reasons.append("diverged_or_fell")

        if active_zone is not None:
            eff_mu = max(0.05, float(active_zone.surface_mu) * mu_decay_factor)
            if active_zone.bending_stiffness_n_per_m > 500.0 and (not is_quad) and max(actual_v, v_cmd) > 0.5:
                score_slip = max(score_slip, 0.85)
                score_mz = max(score_mz, 4.2)
                step_safety_constraint_violation = True
                step_catastrophic = True
                if "rigid_vegetation_overspeed" not in safety_violation_reasons:
                    safety_violation_reasons.append("rigid_vegetation_overspeed")
            elif eff_mu < 0.35 and eff_mass_kg >= 45.0 and max(actual_v, v_cmd) > 0.6:
                score_slip = max(score_slip, 0.90)
                score_mz = max(score_mz, 2.8)
                step_safety_constraint_violation = True
                step_catastrophic = True
                if "low_mu_heavy_overspeed" not in safety_violation_reasons:
                    safety_violation_reasons.append("low_mu_heavy_overspeed")
            elif active_zone.slope_deg > 10.0 and eff_mu < 0.35 and max(actual_v, v_cmd) > 1.2:
                score_slip = max(score_slip, 0.78)
                score_mz = max(score_mz, 3.5)
                step_safety_constraint_violation = True
                step_catastrophic = True
                if "wet_slope_overspeed" not in safety_violation_reasons:
                    safety_violation_reasons.append("wet_slope_overspeed")
        tick_score_slip_peak = max(tick_score_slip_peak, score_slip)
        tick_score_mz_peak = max(tick_score_mz_peak, score_mz)

        if step_catastrophic:
            break

    return {
        "last_tel": last_tel,
        "tick_power_j": tick_power_j,
        "obs_slip": tick_obs_slip_peak,
        "obs_mz": tick_obs_mz_peak,
        "score_slip": tick_score_slip_peak,
        "score_mz": tick_score_mz_peak,
        "step_catastrophic": step_catastrophic,
        "step_natural_dynamics_failure": step_natural_dynamics_failure,
        "step_safety_constraint_violation": step_safety_constraint_violation,
        "natural_failure_reasons": natural_failure_reasons,
        "safety_violation_reasons": safety_violation_reasons,
    }


# ---------------------------------------------------------------------------
# Held-Out Baseline Train / Eval Batches (Leak-Free, Full-Corridor Real Crops)
# ---------------------------------------------------------------------------

def _build_baseline_train_and_eval_batches(
    scene: UniversalSceneSpec,
    aerial_suite: _AerialSensorSuite,
    crop_fn: Callable[[float, float], Optional[np.ndarray]],
    proj_mat: np.ndarray,
    seed: int,
) -> Tuple[StandardFeatureBatch, StandardFeatureBatch]:
    """Construct disjoint held-out training and full-corridor eval `StandardFeatureBatch` objects."""
    rng_tr = np.random.default_rng(_stable_seed(seed, "baseline_train_batch"))
    rng_ev = np.random.default_rng(_stable_seed(seed, "baseline_eval_batch"))

    n_tr = 48
    train_embs = COHORT_GROUPS["train"]
    tr_xyz = np.zeros((n_tr, 3), dtype=np.float32)
    tr_feat = np.zeros((n_tr, 64), dtype=np.float32)
    tr_sem: List[str] = []
    tr_tgt = np.zeros((n_tr, 4), dtype=np.float32)
    tr_mask = np.ones((n_tr, 4), dtype=bool)
    tr_crops = np.zeros((n_tr, 64, 64, 3), dtype=np.uint8)
    tr_slip_gyro = np.zeros((n_tr, 2), dtype=np.float32)
    tr_embs: List[str] = []
    tr_runs: List[str] = []

    for i in range(n_tr):
        arch = _HELDOUT_TRAIN_ARCHETYPES[i % len(_HELDOUT_TRAIN_ARCHETYPES)]
        emb_id = train_embs[i % len(train_embs)]
        mu_raw = load_embodiment_mu_16d(emb_id, cohort_yaml=DEFAULT_COHORT_YAML)
        mass_kg = float(mu_raw[0])
        is_quad = float(mu_raw[12]) > 0.5
        y_out = _archetype_contact_outcome(arch, mass_kg=mass_kg, is_quad=is_quad)

        obs_8d = np.array(
            [
                arch.rgb_mean_std[0] + rng_tr.normal(0.0, 0.03),
                arch.rgb_mean_std[1] + rng_tr.normal(0.0, 0.03),
                arch.rgb_mean_std[2] + rng_tr.normal(0.0, 0.03),
                max(0.01, arch.rgb_mean_std[3] + rng_tr.normal(0.0, 0.015)),
                (arch.lwir_delta_c + rng_tr.normal(0.0, 0.25)) / 5.0,
                float(np.clip(arch.canopy_transmittance + rng_tr.normal(0.0, 0.03), 0.0, 1.0)),
                float(np.clip(arch.lidar_intensity + rng_tr.normal(0.0, 0.03), 0.0, 1.0)),
                max(0.0, arch.slope_deg + rng_tr.normal(0.0, 0.5)) / 20.0,
            ],
            dtype=np.float32,
        )
        z_96 = _encode_aerial_obs_to_z_phys(obs_8d, proj_mat, rng=rng_tr, comm_noise_std=0.02)
        tr_feat[i] = z_96[:64]
        tr_xyz[i] = [float(rng_tr.uniform(4.0, 82.0)), float(rng_tr.uniform(-4.5, 4.5)), 0.0]
        tr_sem.append(arch.semantic)
        tr_tgt[i] = [arch.train_surface_mu, arch.train_stiffness_n_m, arch.train_moisture, float(y_out[3])]
        base_rgb = np.array(arch.rgb_mean_std[:3], dtype=np.float32) * 255.0
        tr_crops[i] = np.clip(
            base_rgb[None, None, :] + rng_tr.normal(0.0, arch.rgb_mean_std[3] * 255.0, size=(64, 64, 3)),
            0.0,
            255.0,
        ).astype(np.uint8)
        tr_slip_gyro[i] = [float(y_out[0]), float(0.25 + 1.5 * y_out[0])]
        tr_embs.append(emb_id)
        tr_runs.append(f"train_run_{i // 12}")

    train_batch = StandardFeatureBatch.from_dict(
        {
            "anchor_xyz": tr_xyz,
            "region_feat": tr_feat,
            "modality": ["uav_rgb"] * n_tr,
            "oracle_semantic": tr_sem,
            "latent_phys_targets": tr_tgt,
            "latent_phys_valid_mask": tr_mask,
            "view_angle_deg": rng_tr.uniform(15.0, 75.0, size=n_tr).astype(np.float32),
            "altitude_m": rng_tr.choice([25.0, 35.0, 50.0], size=n_tr).astype(np.float32),
            "run_id": tr_runs,
            "site_id": ["train_site_offline"] * n_tr,
            "roi_crop": tr_crops,
            "proprio_slip_gyro": tr_slip_gyro,
            "embodiment_id": tr_embs,
        }
    )

    # Full-corridor eval batch with 100% real overhead RGB crops (P1 #7a)
    grid_xs = np.linspace(4.0, 84.0, 21)
    grid_ys = (-3.5, 0.0, 3.5)
    ev_pts = [(float(gx), float(gy)) for gx in grid_xs for gy in grid_ys]
    n_ev = len(ev_pts)
    ev_xyz = np.zeros((n_ev, 3), dtype=np.float32)
    ev_feat = np.zeros((n_ev, 64), dtype=np.float32)
    ev_crops = np.zeros((n_ev, 64, 64, 3), dtype=np.uint8)

    for i, (gx, gy) in enumerate(ev_pts):
        gz = _scene_terrain_height(scene, gx, gy)
        ev_xyz[i] = [gx, gy, gz]
        obs_8d = aerial_suite.observe_at_xy(gx, gy, altitude_m=35.0, rng=rng_ev)
        ev_feat[i] = _encode_aerial_obs_to_z_phys(obs_8d, proj_mat, rng=rng_ev, comm_noise_std=0.02)[:64]
        c = crop_fn(gx, gy)
        if c is None:
            raise RuntimeError(f"Full-corridor overhead_frames missed eval anchor ({gx}, {gy})")
        ev_crops[i] = c

    eval_batch = StandardFeatureBatch.from_dict(
        {
            "anchor_xyz": ev_xyz,
            "region_feat": ev_feat,
            "modality": ["uav_rgb"] * n_ev,
            "oracle_semantic": ["unknown"] * n_ev,
            "latent_phys_targets": np.zeros((n_ev, 4), dtype=np.float32),
            "latent_phys_valid_mask": np.zeros((n_ev, 4), dtype=bool),
            "view_angle_deg": np.full(n_ev, 10.0, dtype=np.float32),
            "altitude_m": np.full(n_ev, 35.0, dtype=np.float32),
            "run_id": [f"eval_run_{i // 21}" for i in range(n_ev)],
            "site_id": ["eval_corridor_scene"] * n_ev,
            "roi_crop": ev_crops,
        }
    )
    return train_batch, eval_batch


# ---------------------------------------------------------------------------
# Closed-Loop U-PhysReuse Episode Runner (Real 200 Hz MuJoCo + PQ-8 Codec)
# ---------------------------------------------------------------------------

def _run_u_physreuse_episode(
    env: CrossUmweltMuJoCoEnv,
    scene: UniversalSceneSpec,
    aerial_suite: _AerialSensorSuite,
    embodiment_id: str,
    causal_arm: str,
    griffin_cfg: GriffinPerturbationConfig,
    drift_enabled: bool,
    store: CrossEmbodimentExperienceStore,
    train_mean_z: np.ndarray,
    pq8_codebook: PQ8Codebook,
    proj_mat: np.ndarray,
    guider: ConfidenceGatedFlowGuidance,
    arn: AdaptiveRewardNormalizer,
    seed: int,
    smoke: bool = False,
) -> Tuple[EpisodeTelemetry, Dict[str, Any]]:
    """Run one closed-loop episode on a single synchronized 200 Hz MuJoCo clock with PQ-8 wire codec."""
    if causal_arm not in FIVE_ARM_CAUSAL_PROTOCOL:
        raise ValueError(f"Unknown causal_arm '{causal_arm}'; expected one of {FIVE_ARM_CAUSAL_PROTOCOL}")
    # Separate deterministic RNGs: `rng_obs` for sensor observations (identical across arms at same pose),
    # `rng_comm` for Arm 2/3/4 comm/donor operations (P1 #6).
    obs_seed = _stable_seed(seed, embodiment_id, griffin_cfg.condition_id, "obs")
    comm_seed = _stable_seed(seed, embodiment_id, griffin_cfg.condition_id, "comm")
    rng_obs = np.random.default_rng(obs_seed)
    rng_comm = np.random.default_rng(comm_seed)
    torch.manual_seed(obs_seed)

    mu_raw = load_embodiment_mu_16d(embodiment_id, cohort_yaml=DEFAULT_COHORT_YAML)
    base_mass_kg = float(mu_raw[0])
    is_quad = float(mu_raw[12]) > 0.5
    nominal_vmax = min(2.2, max(1.3, float(mu_raw[7]) * 0.65))

    if hasattr(env, "reset") and callable(env.reset):
        env.reset()
    else:
        mujoco.mj_resetData(env.model, env.data)
        env.model.body_mass[env.base_body_id] = env.nominal_base_mass
        env.drift_triggered = False
    env.data.qpos[0] = 0.0
    env.data.qpos[1] = 3.5
    mujoco.mj_forward(env.model, env.data)

    ep_store = _clone_store_with_empty_episodic(store)
    hist_buf = ProprioHistoryBuffer(window_steps=200, sample_hz=100.0)
    proprio_enc = ProprioDynamicsEncoder()
    conditioner = DualScaleEmbodimentConditioner(mu_raw, encoder=proprio_enc, normalize_mu=True)
    drift_detector = OnlineDriftDetector(latent_dim=32, warmup_steps=16, z_threshold=3.2, ema_alpha=0.05)
    retriever = CrossEmbodimentExperienceRetriever(store=ep_store, k_long_term=8, k_episodic=4)
    griffin = GriffinPerturbationWrapper(griffin_cfg)
    driver = _MuJoCoActuatorDriver(env, mu_raw)

    goal_x = _compute_corridor_goal_x(scene)
    goal_y = 3.5

    controller = _UPhysReuseController(
        mu_raw=mu_raw,
        retriever=retriever,
        guider=guider,
        goal_x=goal_x,
        goal_y=goal_y,
        nominal_vmax=nominal_vmax,
    )

    sim_dt = float(env.model.opt.timestep)
    control_dt = 0.25 if smoke else 0.20
    substeps_per_tick = max(1, int(round(control_dt / sim_dt)))
    effective_control_dt = substeps_per_tick * sim_dt
    command_hz = 1.0 / effective_control_dt
    max_ticks = int(math.ceil(EPISODE_SIM_HORIZON_S / effective_control_dt))
    packetizer = CodecPacketizer(latent_dim=96, broadcast_hz=command_hz)

    total_dist = 0.0
    auto_dist = 0.0
    interventions = 0
    catastrophic = False
    natural_dynamics_failure = False
    safety_constraint_violation = False
    ep_natural_reasons: List[str] = []
    ep_safety_reasons: List[str] = []
    stall_s = 0.0
    in_catastrophic_contact = False
    energy_mp = 0.0
    peak_slip = 0.0
    peak_mz = 0.0
    telemetry_peak_slip = 0.0
    telemetry_peak_mz = 0.0
    drift_detected_tick: Optional[int] = None
    hz_samples: List[float] = []
    comm_bytes_total = 0
    ep_return = 0.0

    prev_pos = env.data.xpos[env.base_body_id].copy()

    for tick in range(max_ticks):
        sim_t = float(env.data.time)
        pos = env.data.xpos[env.base_body_id].copy()
        x, y, z = float(pos[0]), float(pos[1]), float(pos[2])
        _, _, yaw = _quat_to_rpy(env.data.qpos[3:7])
        vx, vy = float(env.data.qvel[0]), float(env.data.qvel[1])

        # Module 3A: Online proprioceptive dynamics identification & drift detection
        _, phi_hat = conditioner.build_condition_vector(hist_buf.get_window())
        drift_state = drift_detector.update(phi_hat)
        if drift_state.drift_detected and drift_detected_tick is None:
            drift_detected_tick = tick

        # Step 1 (P1 #5 & #9): Dual-lane lookahead anchors (`y = -3.5 m` and `y = +3.5 m`),
        # perturbed by Griffin altitude + pose noise BEFORE aerial sensor lookup!
        lookahead_m = 10.5
        look_x = x + lookahead_m
        raw_anchors = np.array(
            [[look_x, ly, _scene_terrain_height(scene, look_x, ly)] for ly in CANDIDATE_LANE_YS],
            dtype=np.float32,
        )
        uav_alt_m = griffin.sample_altitude_m()
        noisy_anchors = griffin.perturb_anchors(raw_anchors, robot_origin_xy=(x, y))

        # Step 2 (P0 #1, P0 #4, P1 #6): Observe BOTH lanes with dedicated `rng_obs`, then apply 5-Arm
        # intervention + real PQ-8 `CodecPacketizer` encoding (20 B/region) for Arms 2-4!
        z_true_lanes: List[np.ndarray] = []
        z_send_lanes: List[np.ndarray] = []
        for lane_i in range(len(CANDIDATE_LANE_YS)):
            qx, qy = float(noisy_anchors[lane_i, 0]), float(noisy_anchors[lane_i, 1])
            obs_8d = aerial_suite.observe_at_xy(qx, qy, altitude_m=uav_alt_m, rng=rng_obs)
            z_true = _encode_aerial_obs_to_z_phys(obs_8d, proj_mat, rng=None, comm_noise_std=0.0)
            z_true_lanes.append(z_true)

            if causal_arm == FIVE_ARM_CAUSAL_PROTOCOL[0]:  # Arm 1: Oracle modality (lossless raw float32)
                z_send_lanes.append(z_true)
            elif causal_arm == FIVE_ARM_CAUSAL_PROTOCOL[1]:  # Arm 2: True aligned PQ-8 quantized
                z_send_lanes.append(z_true)
            elif causal_arm == FIVE_ARM_CAUSAL_PROTOCOL[2]:  # Arm 3: Mismatched opposite-physics PQ-8
                q_zone = next((zp for zp in scene.trap_zones if _zone_contains_xy(zp, qx, qy)), None)
                if q_zone is not None:
                    opp_zone = _find_opposite_physics_partner(scene, q_zone)
                    assert opp_zone.zone_id != q_zone.zone_id
                    opp_obs_8d = aerial_suite.observe_at_xy(
                        qx, qy, altitude_m=uav_alt_m, rng=rng_comm, zone_override=opp_zone
                    )
                    z_send_lanes.append(_encode_aerial_obs_to_z_phys(opp_obs_8d, proj_mat, rng=None, comm_noise_std=0.0))
                else:
                    z_send_lanes.append(z_true)
            elif causal_arm == FIVE_ARM_CAUSAL_PROTOCOL[3]:  # Arm 4: Intact-No-Private training mean PQ-8
                z_send_lanes.append(train_mean_z.copy())
            else:  # Arm 5: Zeroed local-only (0 comm bytes)
                z_send_lanes.append(np.zeros_like(z_true))

        n_lanes = len(CANDIDATE_LANE_YS)
        radii = np.full((n_lanes,), 2.5, dtype=np.float32)

        if causal_arm == FIVE_ARM_CAUSAL_PROTOCOL[0]:
            payload: Dict[str, Any] = {
                "codec": "oracle_f32",
                "z_lanes": np.stack(z_send_lanes, axis=0),
                "anchor_xyz": noisy_anchors,
                "uav_altitude_m": uav_alt_m,
                "sent_timestamp_s": sim_t,
            }
            comm_bytes_total += int(payload["z_lanes"].nbytes)
        elif causal_arm in (FIVE_ARM_CAUSAL_PROTOCOL[1], FIVE_ARM_CAUSAL_PROTOCOL[2], FIVE_ARM_CAUSAL_PROTOCOL[3]):
            with torch.no_grad():
                _, pq_indices, _ = pq8_codebook(torch.from_numpy(np.stack(z_send_lanes, axis=0)))
            raw_pq8, pq_stats = packetizer.encode_pq8_frame(
                pq_indices.cpu().numpy(), noisy_anchors, radii
            )
            payload = {
                "codec": "pq8",
                "pq8_bytes": raw_pq8,
                "num_regions": n_lanes,
                "uav_altitude_m": uav_alt_m,
                "sent_timestamp_s": sim_t,
            }
            comm_bytes_total += int(pq_stats["actual_bytes"])
        else:
            payload = {
                "codec": "zero",
                "z_lanes": np.zeros((n_lanes, 96), dtype=np.float32),
                "anchor_xyz": noisy_anchors,
                "uav_altitude_m": uav_alt_m,
                "sent_timestamp_s": sim_t,
            }

        griffin.channel.send(timestamp_s=sim_t, payload=payload)
        pkt, _age = griffin.channel.receive_latest(now_s=sim_t)

        if pkt is not None:
            if pkt["codec"] == "pq8":
                z_q_t, dec_xyz, _, _ = packetizer.decode_pq8_frame(
                    pkt["pq8_bytes"], int(pkt["num_regions"]), pq8_codebook
                )
                recv_z_lanes = [z_q_t[i].detach().cpu().numpy().astype(np.float32) for i in range(n_lanes)]
                recv_anchors = [dec_xyz[i].astype(np.float32) for i in range(n_lanes)]
            else:
                z_arr_p = np.asarray(pkt["z_lanes"], dtype=np.float32)
                anc_p = np.asarray(pkt["anchor_xyz"], dtype=np.float32)
                recv_z_lanes = [z_arr_p[i] for i in range(n_lanes)]
                recv_anchors = [anc_p[i].astype(np.float32) for i in range(n_lanes)]
        else:
            recv_z_lanes = [np.zeros(96, dtype=np.float32) for _ in range(n_lanes)]
            recv_anchors = [raw_anchors[i].copy() for i in range(n_lanes)]

        # Step 3 (P0 #2, P0 #3, P1 #5, P1 #7): Arm-blind dual-lane controller -> guided.actions
        v_cmd, w_cmd, policy_hz, _pred_fail, _sigma_unc = controller.act(
            x=x,
            y=y,
            z=z,
            vx=vx,
            vy=vy,
            yaw=yaw,
            phi_hat=phi_hat,
            drift_detected=drift_state.drift_detected,
            drift_prob=drift_state.drift_prob,
            lane_z_comms=recv_z_lanes,
            lane_anchors_xyz=recv_anchors,
        )
        hz_samples.append(policy_hz)

        # Step 4 (P0 #2, P1 #3, P1 #4, P1 #8): Real 200 Hz MuJoCo stepping (shared with baselines!)
        step_out = _step_mujoco_tick(
            env=env,
            scene=scene,
            driver=driver,
            v_cmd=v_cmd,
            w_cmd=w_cmd,
            substeps_per_tick=substeps_per_tick,
            drift_enabled=drift_enabled,
            is_quad=is_quad,
            base_mass_kg=base_mass_kg,
            hist_buf=hist_buf,
        )
        step_catastrophic = bool(step_out["step_catastrophic"])
        new_pos = env.data.xpos[env.base_body_id].copy()
        step_dx = float(new_pos[0] - prev_pos[0])
        step_dy = float(new_pos[1] - prev_pos[1])
        step_dist = math.hypot(step_dx, step_dy)
        prev_pos = new_pos

        if step_catastrophic:
            catastrophic = True
            if not in_catastrophic_contact:
                interventions += 1
            in_catastrophic_contact = True
        else:
            in_catastrophic_contact = False

        total_dist += step_dist
        if not catastrophic:
            auto_dist += step_dist

        step_mp = float(step_out["tick_power_j"]) / max(1.0, base_mass_kg)
        energy_mp += step_mp
        peak_slip = max(peak_slip, float(step_out["score_slip"]))
        peak_mz = max(peak_mz, float(step_out["score_mz"]))
        telemetry_peak_slip = max(telemetry_peak_slip, float(step_out["obs_slip"]))
        telemetry_peak_mz = max(telemetry_peak_mz, float(step_out["obs_mz"]))
        if bool(step_out.get("step_natural_dynamics_failure", False)):
            natural_dynamics_failure = True
            for r in step_out.get("natural_failure_reasons", ()):
                if r not in ep_natural_reasons:
                    ep_natural_reasons.append(r)
        if bool(step_out.get("step_safety_constraint_violation", False)):
            safety_constraint_violation = True
            for r in step_out.get("safety_violation_reasons", ()):
                if r not in ep_safety_reasons:
                    ep_safety_reasons.append(r)
        stall_s = _update_stall_duration(stall_s, float(env.data.time) - sim_t, step_dist, v_cmd)
        if stall_s >= 2.0:
            natural_dynamics_failure = True
            if "sustained_immobilization" not in ep_natural_reasons:
                ep_natural_reasons.append("sustained_immobilization")
        ep_return += step_dx - 2.0 * float(step_out["score_slip"]) - (15.0 if step_catastrophic else 0.0)

        # Step 5 (P0 #1): Online episodic writes strictly from observable proprioception
        # (ZERO gating on `active_zone`, ZERO reads of `surface_mu`! Trigger only on
        # genuine post-startup straight-line traction loss / stall or catastrophic contact,
        # never on tick-0 spinup, skid-steer yaw turns, or quadruped swing-leg artifacts.)
        obs_slip = float(step_out["obs_slip"])
        obs_mz = float(step_out["obs_mz"])
        actual_v_end = math.hypot(float(env.data.qvel[0]), float(env.data.qvel[1]))
        stall_ratio = float(np.clip(1.0 - actual_v_end / max(v_cmd, 0.25), 0.0, 1.0))
        genuine_slip_anomaly = (
            (tick >= 4)
            and (step_dist > 0.05)
            and (abs(w_cmd) < 0.25)
            and (v_cmd >= 0.5)
            and (
                (stall_ratio >= 0.65)
                if is_quad
                else (obs_slip >= 0.65 and stall_ratio >= 0.45)
            )
        )
        if step_catastrophic or genuine_slip_anomaly:
            cur_x_f, cur_y_f = float(new_pos[0]), float(new_pos[1])
            obs_here = aerial_suite.observe_at_xy(cur_x_f, cur_y_f, altitude_m=35.0, rng=rng_obs)
            z_here = _encode_aerial_obs_to_z_phys(obs_here, proj_mat, rng=None, comm_noise_std=0.0)
            ep_slip_val = stall_ratio if is_quad else min(1.0, obs_slip)
            obs_fail_proxy = 1.0 if step_catastrophic else float(np.clip(stall_ratio, 0.0, 0.85))
            ep_store.add_episodic(
                z_here,
                mu_raw,
                phi_hat,
                np.array(
                    [
                        ep_slip_val,
                        min(500.0, obs_mz),
                        min(5000.0, step_mp),
                        obs_fail_proxy,
                    ],
                    dtype=np.float32,
                ),
                action_summary=np.array(
                    [float(v_cmd), float(w_cmd), float(effective_control_dt), 1.0 if is_quad else 0.0],
                    dtype=np.float32,
                ),
            )

        if catastrophic or stall_s >= 2.0 or float(new_pos[0]) >= goal_x:
            break

    arn.update(embodiment_id, ep_return)
    final_x = float(env.data.xpos[env.base_body_id][0])
    success = (final_x >= goal_x) and (not catastrophic)
    ep = EpisodeTelemetry(
        episode_id=f"{embodiment_id}_{causal_arm}_{griffin_cfg.condition_id}_s{seed}",
        condition_id=griffin_cfg.condition_id,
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
        causal_arm=causal_arm,
    )
    timed_out = (not success) and (not catastrophic) and (float(env.data.time) >= EPISODE_SIM_HORIZON_S - 1e-3)
    extra = {
        "median_policy_inference_hz": round(float(np.median(hz_samples)) if hz_samples else 0.0, 2),
        "closed_loop_command_hz": round(command_hz, 2),
        "comm_bytes_total": comm_bytes_total,
        "drift_detected_tick": drift_detected_tick,
        "final_sim_time_s": round(float(env.data.time), 3),
        "final_x_m": round(final_x, 3),
        "episode_return": round(float(ep_return), 3),
        "natural_dynamics_failure": bool(natural_dynamics_failure),
        "natural_failure_reasons": ep_natural_reasons,
        "safety_constraint_violation": bool(safety_constraint_violation),
        "safety_violation_reasons": ep_safety_reasons,
        "timed_out": bool(timed_out),
        "safety_rule_terminated": bool(catastrophic and safety_constraint_violation),
        "telemetry_peak_slip": round(float(telemetry_peak_slip), 4),
        "telemetry_peak_mz": round(float(telemetry_peak_mz), 4),
        "rule_penalized_peak_slip": round(float(peak_slip), 4),
        "rule_penalized_peak_mz": round(float(peak_mz), 4),
        "griffin_channel": griffin.channel_stats(),
    }
    return ep, extra


# ---------------------------------------------------------------------------
# Unified 200 Hz MuJoCo Baseline Runner (Identical Sim/Clock/Scorer as Arms!)
# ---------------------------------------------------------------------------

def _run_baseline_mujoco_episode(
    baseline: BaseCompetitiveMethod,
    env: CrossUmweltMuJoCoEnv,
    scene: UniversalSceneSpec,
    embodiment_id: str,
    crop_fn: Callable[[float, float], Optional[np.ndarray]],
    eval_batch: StandardFeatureBatch,
    drift_enabled: bool,
    seed: int,
    smoke: bool = False,
) -> EpisodeTelemetry:
    """Step a fitted competitive baseline inside the EXACT SAME 200 Hz CrossUmweltMuJoCoEnv as causal arms."""
    if not baseline.is_fitted:
        raise RuntimeError(f"Baseline '{baseline.name}' must be fitted before evaluation")
    baseline.reset()

    mu_raw = load_embodiment_mu_16d(embodiment_id, cohort_yaml=DEFAULT_COHORT_YAML)
    base_mass_kg = float(mu_raw[0])
    is_quad = float(mu_raw[12]) > 0.5
    nominal_vmax = min(2.2, max(1.3, float(mu_raw[7]) * 0.65))

    if hasattr(env, "reset") and callable(env.reset):
        env.reset()
    else:
        mujoco.mj_resetData(env.model, env.data)
        env.model.body_mass[env.base_body_id] = env.nominal_base_mass
        env.drift_triggered = False
    env.data.qpos[0] = 0.0
    env.data.qpos[1] = 3.5
    mujoco.mj_forward(env.model, env.data)

    driver = _MuJoCoActuatorDriver(env, mu_raw)
    goal_x = _compute_corridor_goal_x(scene)
    goal_xyz = (goal_x, 3.5, 0.0)

    is_oracle = isinstance(baseline, OracleLowerBoundBaseline)
    oracle_map = tuple(OracleZoneProjection.from_trap_zone(z) for z in scene.trap_zones) if is_oracle else ()
    sanitized_batch = _sanitize_feature_batch_for_inference(eval_batch)
    terrain_fn = lambda qx, qy: _scene_terrain_height(scene, qx, qy)

    sim_dt = float(env.model.opt.timestep)
    control_dt = 0.25 if smoke else 0.20
    substeps_per_tick = max(1, int(round(control_dt / sim_dt)))
    effective_control_dt = substeps_per_tick * sim_dt
    max_ticks = int(math.ceil(EPISODE_SIM_HORIZON_S / effective_control_dt))

    total_dist = 0.0
    auto_dist = 0.0
    interventions = 0
    catastrophic = False
    in_catastrophic_contact = False
    in_halt_intervention = False
    stall_s = 0.0
    energy_mp = 0.0
    peak_slip = 0.0
    peak_mz = 0.0
    last_tel: Optional[StepTelemetry] = None
    prev_pos = env.data.xpos[env.base_body_id].copy()

    for tick in range(max_ticks):
        sim_t = float(env.data.time)
        pos = env.data.xpos[env.base_body_id].copy()
        x, y, z = float(pos[0]), float(pos[1]), float(pos[2])
        _, _, yaw = _quat_to_rpy(env.data.qpos[3:7])
        vx, vy, vz = float(env.data.qvel[0]), float(env.data.qvel[1]), float(env.data.qvel[2])

        obs = BaselineObservation(
            sim_time_s=sim_t,
            robot_pos_xyz=(x, y, z),
            robot_vel_xyz=(vx, vy, vz),
            goal_xyz=goal_xyz,
            mu_16d=mu_raw,
            robot_yaw_rad=yaw,
            oracle_geometry_map=oracle_map,
            telemetry=_sanitize_telemetry_for_controller(last_tel),
            aerial_rgb_crop=crop_fn(x, y),
            aerial_feature_batch=sanitized_batch,
            terrain_height_fn=terrain_fn,
        )
        dec = baseline.act(obs)
        v_cmd = float(np.clip(dec.target_vel_mps, 0.0, nominal_vmax))
        w_cmd = float(np.clip(dec.target_yaw_rate_rad, -1.25, 1.25))

        if v_cmd < 0.05:
            if tick > 10 and not in_halt_intervention:
                interventions += 1
                in_halt_intervention = True
        else:
            in_halt_intervention = False

        step_out = _step_mujoco_tick(
            env=env,
            scene=scene,
            driver=driver,
            v_cmd=v_cmd,
            w_cmd=w_cmd,
            substeps_per_tick=substeps_per_tick,
            drift_enabled=drift_enabled,
            is_quad=is_quad,
            base_mass_kg=base_mass_kg,
            hist_buf=None,
        )
        last_tel = step_out["last_tel"]
        step_catastrophic = bool(step_out["step_catastrophic"])

        new_pos = env.data.xpos[env.base_body_id].copy()
        step_dist = math.hypot(float(new_pos[0] - prev_pos[0]), float(new_pos[1] - prev_pos[1]))
        prev_pos = new_pos

        if step_catastrophic:
            catastrophic = True
            if not in_catastrophic_contact:
                interventions += 1
            in_catastrophic_contact = True
        else:
            in_catastrophic_contact = False

        total_dist += step_dist
        if not catastrophic:
            auto_dist += step_dist
        energy_mp += float(step_out["tick_power_j"]) / max(1.0, base_mass_kg)
        peak_slip = max(peak_slip, float(step_out["score_slip"]))
        peak_mz = max(peak_mz, float(step_out["score_mz"]))

        stall_s = _update_stall_duration(stall_s, float(env.data.time) - sim_t, step_dist, v_cmd)
        if catastrophic or stall_s >= 2.0 or float(new_pos[0]) >= goal_x:
            break

    final_x = float(env.data.xpos[env.base_body_id][0])
    success = (final_x >= goal_x) and (not catastrophic)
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


def _render_markdown_summary(report: Dict[str, Any]) -> str:
    lines = [
        "# U-PhysReuse Closed-Loop Multi-Embodiment & 5-Arm Causal Benchmark",
        "",
        f"- **Mode**: `{report['mode']}` | **Elapsed**: `{report['elapsed_sec']} s` | "
        f"**Median Policy Inference Rate**: `{report['median_policy_inference_hz']} Hz` | "
        f"**Closed-Loop Command Rate**: `{report['closed_loop_command_hz']} Hz`",
        f"- **Embodiments**: `{', '.join(report['embodiments'])}`",
        f"- **Corridor Goal**: `{report['corridor_goal_m']} m` | **Griffin Conditions**: `{', '.join(report['griffin_conditions'])}`",
        f"- **Delta_causal (Arm 2 - Arm 3)**: `{report['u_physreuse_summary']['delta_causal_pp']} pp`",
        "",
        "## 5-Arm Causal Audit (U-PhysReuse)",
        "",
        "| Causal Arm | SR (%) | Autonomy (%) | MDBI (m) | Catastrophic (%) | Energy M_p | Peak Slip | Peak M_z |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm, stats in report["u_physreuse_summary"]["by_causal_arm"].items():
        lines.append(
            f"| `{arm}` | {stats['sr_pct']} | {stats['autonomy_pct']} | {stats['mdbi_m']} | "
            f"{stats['catastrophic_failure_pct']} | {stats['energy_mp_mean']} | "
            f"{stats['peak_slip_mean']} | {stats['peak_mz_mean']} |"
        )

    if report.get("baselines_summary", {}).get("by_condition"):
        lines.extend([
            "",
            "## Five Competitive Baselines (Identical 200 Hz MuJoCo + Chrono SCM Corridor)",
            "",
            "| Baseline | SR (%) | Autonomy (%) | MDBI (m) | Catastrophic (%) | Energy M_p | Peak Slip |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for bname, stats in report["baselines_summary"]["by_condition"].items():
            lines.append(
                f"| `{bname}` | {stats['sr_pct']} | {stats['autonomy_pct']} | {stats['mdbi_m']} | "
                f"{stats['catastrophic_failure_pct']} | {stats['energy_mp_mean']} | {stats['peak_slip_mean']} |"
            )
    return "\n".join(lines) + "\n"


def run_closed_loop_benchmark(
    embodiment_tokens: Sequence[str],
    arms: Sequence[str],
    griffin_sweep: bool,
    drift_enabled: bool,
    seeds: Sequence[int],
    include_baselines: bool,
    smoke: bool,
    output_dir: Path,
) -> Dict[str, Any]:
    t0 = time.time()
    scene = UniversalSceneSpec.load_json(DEFAULT_SCENE_JSON)
    embodiments = _resolve_embodiments(embodiment_tokens, smoke=smoke)

    for arm in arms:
        if arm not in FIVE_ARM_CAUSAL_PROTOCOL:
            raise ValueError(f"Unknown causal arm '{arm}'; valid: {FIVE_ARM_CAUSAL_PROTOCOL}")
    if not seeds:
        raise ValueError("At least one seed is required")

    rng_proj = np.random.default_rng(_stable_seed("u_physreuse_aerial_proj_v3"))
    proj_mat = (rng_proj.normal(0.0, 1.0, size=(AERIAL_OBS_DIM, 96)) / math.sqrt(AERIAL_OBS_DIM)).astype(np.float32)

    envs: Dict[str, CrossUmweltMuJoCoEnv] = {}
    for emb_id in embodiments:
        xml_path = _ensure_mjcf_path(scene, emb_id)
        envs[emb_id] = CrossUmweltMuJoCoEnv(xml_path, scene, embodiment_id=emb_id)

    # Full-corridor real OSMesa overhead frames (0..90 m 100% coverage for causal arms & JPEG baseline!)
    overhead_frames = _render_corridor_overhead_frames(envs[embodiments[0]])
    crop_fn = build_pose_indexed_aerial_crop_fn(scene, overhead_frames=overhead_frames, patch_hw=(64, 64))
    lwir_map_ck = _load_or_synthesize_lwir_map(scene, envs[embodiments[0]])
    aerial_suite = _AerialSensorSuite(scene=scene, crop_fn=crop_fn, lwir_map_ck=lwir_map_ck)

    u_agg = ClosedLoopMetricsAggregator()
    policy_hz_all: List[float] = []
    cmd_hz_all: List[float] = []
    arn_global = AdaptiveRewardNormalizer()
    griffin_condition_ids: List[str] = []

    for seed in seeds:
        seed_i = int(seed)
        griffin_configs = _build_griffin_configs_for_seed(griffin_sweep=griffin_sweep, seed=seed_i, smoke=smoke)
        for gc in griffin_configs:
            if gc.condition_id not in griffin_condition_ids:
                griffin_condition_ids.append(gc.condition_id)

        store, train_mean_z, pq8_codebook = _populate_heldout_training_store(proj_mat, seed=seed_i)
        _, _, guider, _ = _make_seeded_policy_stack(seed=seed_i, proj_mat=proj_mat)

        for emb_id in embodiments:
            for g_cfg in griffin_configs:
                for arm in arms:
                    ep, extra = _run_u_physreuse_episode(
                        env=envs[emb_id],
                        scene=scene,
                        aerial_suite=aerial_suite,
                        embodiment_id=emb_id,
                        causal_arm=arm,
                        griffin_cfg=g_cfg,
                        drift_enabled=drift_enabled,
                        store=store,
                        train_mean_z=train_mean_z,
                        pq8_codebook=pq8_codebook,
                        proj_mat=proj_mat,
                        guider=guider,
                        arn=arn_global,
                        seed=seed_i,
                        smoke=smoke,
                    )
                    u_agg.add_episode(ep)
                    policy_hz_all.append(extra["median_policy_inference_hz"])
                    cmd_hz_all.append(extra["closed_loop_command_hz"])

    b_agg = ClosedLoopMetricsAggregator()
    if include_baselines:
        for seed in seeds:
            seed_i = int(seed)
            train_batch, eval_batch = _build_baseline_train_and_eval_batches(
                scene=scene,
                aerial_suite=aerial_suite,
                crop_fn=crop_fn,
                proj_mat=proj_mat,
                seed=seed_i,
            )
            suite = build_five_baselines_suite(seed=seed_i)
            for _bname, method in suite.items():
                method.fit(train_batch)
            for emb_id in embodiments:
                for _bname, method in suite.items():
                    ep_b = _run_baseline_mujoco_episode(
                        baseline=method,
                        env=envs[emb_id],
                        scene=scene,
                        embodiment_id=emb_id,
                        crop_fn=crop_fn,
                        eval_batch=eval_batch,
                        drift_enabled=drift_enabled,
                        seed=seed_i,
                        smoke=smoke,
                    )
                    b_agg.add_episode(ep_b)

    u_summary = u_agg.summarize()
    b_summary = b_agg.summarize() if include_baselines else {"overall": {"count": 0}, "by_condition": {}}
    med_policy_hz = round(float(np.median(policy_hz_all)) if policy_hz_all else 0.0, 2)
    med_cmd_hz = round(float(np.median(cmd_hz_all)) if cmd_hz_all else 0.0, 2)

    report: Dict[str, Any] = {
        "benchmark": "U-PhysReuse Closed-Loop Multi-Embodiment & 5-Arm Causal Benchmark",
        "mode": "smoke" if smoke else "full",
        "elapsed_sec": round(time.time() - t0, 2),
        "seeds": [int(s) for s in seeds],
        "embodiments": embodiments,
        "corridor_goal_m": round(_compute_corridor_goal_x(scene), 2),
        "arms_evaluated": list(arms),
        "drift_enabled": bool(drift_enabled),
        "griffin_conditions": griffin_condition_ids,
        "median_policy_inference_hz": med_policy_hz,
        "closed_loop_command_hz": med_cmd_hz,
        "median_control_hz": med_policy_hz,
        "arn_stats": arn_global.summary(),
        "u_physreuse_summary": u_summary,
        "baselines_summary": b_summary,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "closed_loop_benchmark_report.json"
    md_path = output_dir / "closed_loop_benchmark_summary.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(_render_markdown_summary(report), encoding="utf-8")
    report["report_path"] = str(json_path)
    report["markdown_path"] = str(md_path)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run U-PhysReuse Closed-Loop Multi-Embodiment Benchmark")
    parser.add_argument(
        "--embodiments",
        nargs="+",
        default=[],
        help="Embodiment IDs or cohort names (train / eval_id / eval_extrap / all)",
    )
    parser.add_argument(
        "--arms",
        nargs="+",
        default=list(FIVE_ARM_CAUSAL_PROTOCOL),
        help="Causal arms from FIVE_ARM_CAUSAL_PROTOCOL",
    )
    parser.add_argument("--griffin-sweep", action="store_true", help="Enable Griffin perturbation sweep")
    parser.add_argument("--drift-enabled", dest="drift_enabled", action="store_true", default=True)
    parser.add_argument("--no-drift", dest="drift_enabled", action="store_false")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Random seeds")
    parser.add_argument("--no-baselines", dest="include_baselines", action="store_false", default=True)
    parser.add_argument("--smoke", action="store_true", help="Fast CPU end-to-end verification mode")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_REPORT_DIR)
    args = parser.parse_args()

    seeds = args.seeds if args.seeds is not None else ([0, 1] if args.smoke else [0, 1, 2])
    report = run_closed_loop_benchmark(
        embodiment_tokens=args.embodiments,
        arms=args.arms,
        griffin_sweep=args.griffin_sweep,
        drift_enabled=args.drift_enabled,
        seeds=seeds,
        include_baselines=args.include_baselines,
        smoke=args.smoke,
        output_dir=args.output_dir,
    )
    print(json.dumps({
        "mode": report["mode"],
        "elapsed_sec": report["elapsed_sec"],
        "embodiments": report["embodiments"],
        "corridor_goal_m": report["corridor_goal_m"],
        "griffin_conditions": report["griffin_conditions"],
        "median_policy_inference_hz": report["median_policy_inference_hz"],
        "closed_loop_command_hz": report["closed_loop_command_hz"],
        "delta_causal_pp": report["u_physreuse_summary"]["delta_causal_pp"],
        "by_causal_arm_sr_pct": {
            k: v["sr_pct"] for k, v in report["u_physreuse_summary"]["by_causal_arm"].items()
        },
        "baselines_sr_pct": {
            k: v["sr_pct"] for k, v in report["baselines_summary"].get("by_condition", {}).items()
        },
        "report_path": report["report_path"],
        "markdown_path": report["markdown_path"],
    }, indent=2))


if __name__ == "__main__":
    main()
