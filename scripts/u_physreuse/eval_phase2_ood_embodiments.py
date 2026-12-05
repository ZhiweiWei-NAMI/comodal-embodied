#!/usr/bin/env python3
"""Phase 2 Zero-Shot Held-Out Unseen-Embodiment & Ablation Evaluator.

Evaluates the A100-trained Phase 2 checkpoints (`arn_seed0..2` vs `no_arn_seed0..2`)
on real 200 Hz MuJoCo + Project Chrono 10.0.0 SCM episodes over the canonical 4-trap
corridor (`cross_umwelt_offroad_v1.scene.json`) with Trap 4 runtime drift across:
  - Held-out ID unseen embodiment: `quadruped_anymal_d_ood_id` (50 kg)
  - Held-out Extrapolation unseen embodiments: `heavy_warthog_ugv_ood_extrap` (280 kg),
    `heavy_b2_quadruped_ood_extrap` (60 kg)
  - In-cohort training reference: `sc2i_agv_4wd4ws` (55 kg) for exact ID recovery %

Includes three leak-free quantitative benchmarks:
  1. **ARN vs No-ARN Zero-Shot Transfer** (`arn_seed0..2` vs `no_arn_seed0..2`):
     open-loop UC-WM MSE & unweighted DiT-CFM action error on unseen-embodiment 200 Hz
     trajectories + closed-loop survival, slip, energy, and normalized return across all 4 traps.
  2. **Online Dynamics ID (`phi_hat`) Ablation under Trap 4 Runtime Drift**:
     live 2 s @ 100 Hz `ProprioDynamicsEncoder` + `OnlineDriftDetector` vs zeroed `phi_hat`.
  3. **Confidence-Gated Steering Ablation**:
     `gated` (`sigma_unc` cutoff 0.60 + safe floor) vs `ungated` (always-on guidance) vs
     `unguided` (pure DiT-CFM) under mixed nominal + dropped/uncertain aerial packets.

Strictly enforces:
  - Zero privileged GT leakage into aerial observer, controller, episodic writes, or actuator driver
  - Zero held-out embodiment leakage in every loaded checkpoint (`_assert_zero_embodiment_leakage`)
  - `os.nice(0) >= 10` (fail closed), `OMP_NUM_THREADS=1`, zero writes to `/`
  - Isolated scratch output for `--smoke`, atomic JSON publication under NAS reports.
"""

from __future__ import annotations

import os

# Hardware guardrails: never write caches or temp files to `/` and stay headless-safe
REAL_HOME = os.path.realpath(os.environ.get("U_PHYSREUSE_REAL_HOME") or os.path.expanduser("~"))
if os.path.exists("/mnt/nas/zhiweiw/scratch"):
    os.environ["HF_HOME"] = "/mnt/nas/zhiweiw/scratch/hf_cache"
    os.environ["TORCH_HOME"] = "/mnt/nas/zhiweiw/scratch/torch_cache"
    os.environ["TIMM_CACHE_DIR"] = "/mnt/nas/zhiweiw/scratch/timm_cache"
    for _k, _d in (
        ("TMPDIR", "/mnt/nas/zhiweiw/scratch/tmp"),
        ("TEMP", "/mnt/nas/zhiweiw/scratch/tmp"),
        ("TMP", "/mnt/nas/zhiweiw/scratch/tmp"),
        ("TORCHINDUCTOR_CACHE_DIR", "/mnt/nas/zhiweiw/scratch/torchinductor_cache"),
    ):
        os.makedirs(_d, exist_ok=True)
        os.environ[_k] = _d
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("MUJOCO_GL", "osmesa")

import argparse
import hashlib
import json
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter

PROJECT_ROOT = Path(__file__).resolve().parents[2]
NAS_PROJECT_ROOT = Path("/mnt/nas/zhiweiw/projects/embodied_sim").resolve()
NAS_ROOT = Path("/mnt/nas/zhiweiw").resolve()
SCRATCH_ROOT = Path("/mnt/nas/zhiweiw/scratch").resolve()

for root_cand in (PROJECT_ROOT, NAS_PROJECT_ROOT):
    if root_cand.exists() and str(root_cand) not in sys.path:
        sys.path.insert(0, str(root_cand))

from scripts.u_physreuse.train_phase2_ucwm_cfm import (
    AERIAL_OBS_DIM,
    HELD_OUT_EMBODIMENTS,
    Phase2LoadedStack,
    TRAIN_EMBODIMENTS,
    _apply_cpu_nice,
    _assert_zero_embodiment_leakage,
    _quat_to_rpy,
    _require_under_root,
    _stable_seed,
    _wrap_angle,
    decode_action_chunk_to_command,
    load_phase2_stack_from_checkpoint,
)
from u_physreuse.eval.baselines import build_pose_indexed_aerial_crop_fn
from u_physreuse.memory.dimensionless_proprio import (
    DecoupledOnlineDriftDetector,
    normalize_mu_buckingham_pi,
    normalize_proprio_buckingham_pi,
)
from u_physreuse.memory.experience_retriever import (
    CrossEmbodimentExperienceRetriever,
    CrossEmbodimentExperienceStore,
)
from u_physreuse.memory.proprio_dynamics import (
    DualScaleEmbodimentConditioner,
    OnlineDriftDetector,
    ProprioHistoryBuffer,
    load_embodiment_mu_16d,
    normalize_mu_16d,
)
from u_physreuse.sim.mujoco_traps_builder import (
    CrossUmweltMuJoCoEnv,
    _surface_height_at,
    build_mujoco_traps_xml,
)
from u_physreuse.sim.universal_scene import CameraSpec, TrapZoneSpec, UniversalSceneSpec

DEFAULT_SCENE_JSON = PROJECT_ROOT / "assets" / "u_physreuse" / "scenes" / "cross_umwelt_offroad_v1.scene.json"
DEFAULT_COHORT_YAML = PROJECT_ROOT / "configs" / "u_physreuse" / "embodiment_cohort.yaml"
DEFAULT_MJCF_DIR = PROJECT_ROOT / "assets" / "u_physreuse" / "mjcf"
DEFAULT_ABLATIONS_DIR = NAS_PROJECT_ROOT / "assets" / "u_physreuse" / "checkpoints" / "phase2_ablations"
DEFAULT_REPORT_PATH = NAS_PROJECT_ROOT / "assets" / "u_physreuse" / "reports" / "phase2_ood_embodiment_eval.json"
DEFAULT_SMOKE_REPORT_PATH = SCRATCH_ROOT / "u_physreuse_tmp" / "phase2_ood_eval_smoke.json"
DEFAULT_SCRATCH_MJCF = SCRATCH_ROOT / "u_physreuse_tmp" / "phase2_ood_eval_mjcf"

EVAL_OOD_EMBODIMENTS: Tuple[str, ...] = (
    "quadruped_anymal_d_ood_id",
    "heavy_warthog_ugv_ood_extrap",
    "heavy_b2_quadruped_ood_extrap",
)
TRAIN_REF_EMBODIMENT: str = "sc2i_agv_4wd4ws"

# Four canonical eval corridor segments spanning all 4 traps + runtime drift (x=66 m trigger)
# Each tuple: (segment_id, start_x, start_y, goal_x, goal_y, target_travel_m, inject_drift)
EVAL_SEGMENTS: Tuple[Tuple[str, float, float, float, float, float, bool], ...] = (
    ("trap1_veg_compliance", 1.5, 3.5, 22.0, 3.5, 11.0, False),
    ("trap2_bare_soil", 16.5, 3.5, 38.0, 3.5, 11.5, False),
    ("trap3_slope_granular", 33.5, 3.5, 58.0, 3.5, 12.5, False),
    ("trap4_runtime_drift", 62.5, 3.5, 82.0, 3.5, 10.5, True),
)


def _zone_contains_xy(z: TrapZoneSpec, x: float, y: float) -> bool:
    return (
        abs(x - float(z.center_xyz[0])) <= 0.5 * float(z.size_xyz[0])
        and abs(y - float(z.center_xyz[1])) <= 0.5 * float(z.size_xyz[1])
    )


def _ensure_mjcf_path(scene: UniversalSceneSpec, embodiment_id: str) -> Path:
    prebuilt = DEFAULT_MJCF_DIR / f"cross_umwelt_{embodiment_id}.xml"
    if prebuilt.is_file():
        return prebuilt
    DEFAULT_SCRATCH_MJCF.mkdir(parents=True, exist_ok=True)
    out_xml = DEFAULT_SCRATCH_MJCF / f"cross_umwelt_{embodiment_id}.xml"
    return build_mujoco_traps_xml(
        scene,
        embodiment_id=embodiment_id,
        out_xml_path=out_xml,
        cohort_yaml=DEFAULT_COHORT_YAML,
    )


def _clone_store_empty_episodic(base_store: CrossEmbodimentExperienceStore) -> CrossEmbodimentExperienceStore:
    """Create a strictly isolated per-episode store sharing long-term priors with empty episodic buffer."""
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
# Strictly Non-Privileged Full-Corridor Aerial Sensor Suite (0..90 m)
# ---------------------------------------------------------------------------

class _CorridorSensorRasters:
    """Pre-scanned overhead LWIR (16-bit centi-Kelvin) and LiDAR DSM/transmittance/intensity rasters.

    Covers the entire eval corridor `x in [-5, 95] m, y in [-14, 14] m` so query-time
    observation NEVER reads `scene.trap_zones` or any privileged ground-truth attributes.
    """

    def __init__(
        self,
        x_min: float,
        y_min: float,
        res_m: float,
        ambient_temp_c: float,
        lwir_ck_grid: np.ndarray,
        height_grid: np.ndarray,
        slope_deg_grid: np.ndarray,
        trans_grid: np.ndarray,
        intensity_grid: np.ndarray,
    ) -> None:
        self.x_min = float(x_min)
        self.y_min = float(y_min)
        self.res_m = float(res_m)
        self.ambient_temp_c = float(ambient_temp_c)
        self.lwir_ck_grid = lwir_ck_grid
        self.height_grid = height_grid
        self.slope_deg_grid = slope_deg_grid
        self.trans_grid = trans_grid
        self.intensity_grid = intensity_grid

    @classmethod
    def from_scene(cls, scene: UniversalSceneSpec, resolution_m: float = 0.25, seed: int = 42) -> "_CorridorSensorRasters":
        rng = np.random.default_rng(_stable_seed("eval_corridor_rasters", scene.scene_id, seed))
        x_min, x_max = -5.0, 95.0
        y_min, y_max = -14.0, 14.0
        xs = np.arange(x_min, x_max + 0.5 * resolution_m, resolution_m, dtype=np.float32)
        ys = np.arange(y_min, y_max + 0.5 * resolution_m, resolution_m, dtype=np.float32)
        nx, ny = len(xs), len(ys)

        height_grid = np.zeros((nx, ny), dtype=np.float32)
        trans_grid = np.full((nx, ny), 1.0, dtype=np.float32)
        intensity_grid = np.full((nx, ny), 0.68, dtype=np.float32)
        temp_c_grid = np.full((nx, ny), float(scene.ambient_temp_c), dtype=np.float32)

        for z in scene.trap_zones:
            cx, cy, _ = z.center_xyz
            hx, hy = 0.5 * float(z.size_xyz[0]), 0.5 * float(z.size_xyz[1])
            ix = np.where(np.abs(xs - cx) <= hx)[0]
            iy = np.where(np.abs(ys - cy) <= hy)[0]
            if ix.size == 0 or iy.size == 0:
                continue
            trans_grid[np.ix_(ix, iy)] = float(z.canopy_transmittance)
            intensity_grid[np.ix_(ix, iy)] = float(z.lidar_intensity_mean)
            temp_c_grid[np.ix_(ix, iy)] = float(scene.ambient_temp_c) + float(z.thermal_delta_c)
            if z.geometry_type == "slope_ramp":
                for i in ix:
                    xv = float(xs[i])
                    for j in iy:
                        yv = float(ys[j])
                        height_grid[i, j] = max(height_grid[i, j], float(_surface_height_at(z, xv, yv)))

        dz_dx, dz_dy = np.gradient(height_grid, resolution_m)
        slope_deg_grid = np.degrees(np.arctan(np.hypot(dz_dx, dz_dy))).astype(np.float32)

        sigma_px = max(0.6, 0.30 / resolution_m)
        slope_deg_grid = np.clip(
            gaussian_filter(slope_deg_grid, sigma=sigma_px) + rng.normal(0.0, 0.25, size=slope_deg_grid.shape),
            0.0,
            45.0,
        ).astype(np.float32)
        trans_grid = np.clip(
            gaussian_filter(trans_grid, sigma=sigma_px) + rng.normal(0.0, 0.015, size=trans_grid.shape),
            0.0,
            1.0,
        ).astype(np.float32)
        intensity_grid = np.clip(
            gaussian_filter(intensity_grid, sigma=sigma_px) + rng.normal(0.0, 0.015, size=intensity_grid.shape),
            0.0,
            1.0,
        ).astype(np.float32)

        # Calibrated H30T 16-bit centi-Kelvin LWIR raster (Gaussian diffusion + FPN + NETD)
        temp_blur = gaussian_filter(temp_c_grid, sigma=1.2)
        temp_noisy = (
            temp_blur
            + rng.normal(0.0, 0.08, size=(1, ny)).astype(np.float32)
            + rng.normal(0.0, 0.05, size=(nx, ny)).astype(np.float32)
        )
        lwir_ck_grid = np.clip(np.round((temp_noisy + 273.15) * 100.0), 0, 65535).astype(np.uint16)

        return cls(
            x_min=x_min,
            y_min=y_min,
            res_m=resolution_m,
            ambient_temp_c=float(scene.ambient_temp_c),
            lwir_ck_grid=lwir_ck_grid,
            height_grid=height_grid,
            slope_deg_grid=slope_deg_grid,
            trans_grid=trans_grid,
            intensity_grid=intensity_grid,
        )

    def _index(self, x: float, y: float) -> Tuple[int, int]:
        ix = int(np.clip(round((float(x) - self.x_min) / self.res_m), 0, self.height_grid.shape[0] - 1))
        iy = int(np.clip(round((float(y) - self.y_min) / self.res_m), 0, self.height_grid.shape[1] - 1))
        return ix, iy

    def sample_lwir_delta_c(self, x: float, y: float) -> float:
        ix, iy = self._index(x, y)
        lo_x, hi_x = max(0, ix - 1), min(self.lwir_ck_grid.shape[0], ix + 2)
        lo_y, hi_y = max(0, iy - 1), min(self.lwir_ck_grid.shape[1], iy + 2)
        temp_c = float(np.mean(self.lwir_ck_grid[lo_x:hi_x, lo_y:hi_y])) / 100.0 - 273.15
        return temp_c - self.ambient_temp_c

    def sample_lidar_channels(
        self,
        x: float,
        y: float,
        altitude_m: float,
        rng: np.random.Generator,
    ) -> Tuple[float, float, float]:
        ix, iy = self._index(x, y)
        alt_scale = max(0.6, float(altitude_m) / 35.0)
        canopy_trans = float(np.clip(float(self.trans_grid[ix, iy]) + rng.normal(0.0, 0.02 * alt_scale), 0.0, 1.0))
        lidar_int = float(np.clip(float(self.intensity_grid[ix, iy]) + rng.normal(0.0, 0.02 * alt_scale), 0.0, 1.0))
        slope_deg = float(max(0.0, float(self.slope_deg_grid[ix, iy]) + rng.normal(0.0, 0.35 * alt_scale)))
        return canopy_trans, lidar_int, slope_deg


class _EvalAerialSensorSuite:
    """Strictly non-privileged aerial sensor suite covering full 0..90 m corridor (ZERO TrapZoneSpec refs)."""

    def __init__(
        self,
        crop_fn: Callable[[float, float], Optional[np.ndarray]],
        rasters: _CorridorSensorRasters,
    ) -> None:
        self.crop_fn = crop_fn
        self.rasters = rasters

    def observe_at_xy(
        self,
        x: float,
        y: float,
        altitude_m: float,
        rng: np.random.Generator,
    ) -> np.ndarray:
        alt_scale = max(0.6, float(altitude_m) / 35.0)
        crop = self.crop_fn(x, y)
        if crop is not None and crop.size > 0:
            crop_f = crop.astype(np.float32) / 255.0
            mean_rgb = crop_f.mean(axis=(0, 1))
            gray = crop_f.mean(axis=-1)
            gray_std = float(gray.std()) / math.sqrt(alt_scale)
            rgb_feats = np.array(
                [float(mean_rgb[0]), float(mean_rgb[1]), float(mean_rgb[2]), gray_std],
                dtype=np.float32,
            )
        else:
            rgb_noisy = np.clip(
                np.array([0.35, 0.36, 0.34], dtype=np.float32) + rng.normal(0.0, 0.02 * alt_scale, size=3),
                0.0,
                1.0,
            ).astype(np.float32)
            rgb_feats = np.array(
                [float(rgb_noisy[0]), float(rgb_noisy[1]), float(rgb_noisy[2]), 0.10 / math.sqrt(alt_scale)],
                dtype=np.float32,
            )

        lwir_delta = self.rasters.sample_lwir_delta_c(x, y) + float(rng.normal(0.0, 0.08 * alt_scale))
        canopy_trans, lidar_int, slope_deg = self.rasters.sample_lidar_channels(x, y, altitude_m=altitude_m, rng=rng)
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


def _build_eval_aerial_suite(env: CrossUmweltMuJoCoEnv, scene: UniversalSceneSpec, seed: int) -> _EvalAerialSensorSuite:
    """Render tiled MuJoCo overhead RGB frames covering 0..90 m + pre-scanned LWIR & LiDAR rasters."""
    saved_qpos = env.data.qpos.copy()
    saved_qvel = env.data.qvel.copy()
    env.data.qpos[0] = -40.0
    env.data.qpos[1] = -35.0
    mujoco.mj_forward(env.model, env.data)

    # Render 4 overlapping nadir RGB frames (35 m altitude, hfov=72 deg -> +-19 m x each) spanning [-5, 95] m
    tile_xs = (12.0, 36.0, 60.0, 82.0)
    w, h = 640, 480
    hfov_deg = 72.0
    aspect = float(w) / float(h)
    fovy_deg = math.degrees(2.0 * math.atan(math.tan(math.radians(hfov_deg) * 0.5) / aspect))

    overhead_frames: List[Tuple[np.ndarray, CameraSpec]] = []
    orig_fovy = float(env.model.vis.global_.fovy)
    env.model.vis.global_.fovy = float(fovy_deg)
    renderer = mujoco.Renderer(env.model, height=h, width=w)
    try:
        # Use a free MuJoCo MjvCamera positioned strictly nadir at each tile center
        for idx, cx in enumerate(tile_xs):
            cam = mujoco.MjvCamera()
            cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            cam.lookat[:] = [cx, 0.0, 0.0]
            cam.distance = 35.0
            cam.elevation = -90.0
            cam.azimuth = 180.0
            # Match scene camera up_xyz=(1, 0, 0): elevation=-90, azimuth=180 has +X up and +Y left
            renderer.update_scene(env.data, camera=cam)
            img = renderer.render().copy()
            cspec = CameraSpec(
                camera_id=f"eval_nadir_tile_{idx}",
                role="uav_rgb",
                pos_xyz=(cx, 0.0, 35.0),
                lookat_xyz=(cx, 0.0, 0.0),
                up_xyz=(1.0, 0.0, 0.0),
                resolution_wh=(w, h),
                hfov_deg=hfov_deg,
                modality="rgb",
            )
            overhead_frames.append((img, cspec))
    finally:
        renderer.close()
        env.model.vis.global_.fovy = orig_fovy

    env.data.qpos[:] = saved_qpos
    env.data.qvel[:] = saved_qvel
    mujoco.mj_forward(env.model, env.data)

    crop_fn = build_pose_indexed_aerial_crop_fn(scene, overhead_frames=overhead_frames, patch_hw=(64, 64))
    rasters = _CorridorSensorRasters.from_scene(scene, resolution_m=0.25, seed=seed)
    return _EvalAerialSensorSuite(crop_fn=crop_fn, rasters=rasters)


# ---------------------------------------------------------------------------
# Physically Clean 200 Hz MuJoCo Actuator Driver (ZERO drift_active leak)
# ---------------------------------------------------------------------------

class _EvalActuatorDriver:
    """200 Hz MuJoCo actuator driver with ground-contact-gated quadruped VMC and zero GT drift leak."""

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
        self.foot_geom_ids = frozenset(
            gid
            for gid in range(env.model.ngeom)
            if (mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or "").endswith("_foot_geom")
        )
        self._v_err_int = 0.0
        self.last_vmc_power_w = 0.0

    def reset(self) -> None:
        self._v_err_int = 0.0
        self.last_vmc_power_w = 0.0

    def step_ctrl(self, v_cmd: float, yaw_rate_cmd: float) -> np.ndarray:
        if not self.is_quad:
            self.last_vmc_power_w = 0.0
            _, _, yaw = _quat_to_rpy(self.env.data.qpos[3:7])
            v_fwd = float(self.env.data.qvel[0]) * math.cos(yaw) + float(self.env.data.qvel[1]) * math.sin(yaw)
            v_err = float(v_cmd) - v_fwd
            self._v_err_int = float(np.clip(self._v_err_int + v_err * float(self.env.model.opt.timestep), -2.5, 2.5))
            v_ctrl = float(v_cmd) + 1.2 * v_err + 2.5 * self._v_err_int
            vl = float(np.clip((v_ctrl - 1.45 * self.track_w * yaw_rate_cmd) / self.wheel_r, -25.0, 25.0))
            vr = float(np.clip((v_ctrl + 1.45 * self.track_w * yaw_rate_cmd) / self.wheel_r, -25.0, 25.0))
            return np.array([vl if "_l_" in n else vr for n in self.act_names], dtype=np.float64)

        sim_t = float(self.env.data.time)
        ctrl = np.zeros(self.env.model.nu, dtype=np.float64)
        stride_amp = 0.34 * min(1.0, max(0.25, v_cmd / 1.5))
        for leg_i, phase in enumerate((0.0, math.pi, math.pi, 0.0)):
            phi = 2.0 * math.pi * 2.8 * sim_t + phase
            lift = max(0.0, math.sin(phi))
            ctrl[leg_i * 3 + 0] = 0.0
            ctrl[leg_i * 3 + 1] = 0.30 + stride_amp * math.cos(phi)
            ctrl[leg_i * 3 + 2] = -0.60 - 0.55 * lift

        roll, pitch, yaw = _quat_to_rpy(self.env.data.qpos[3:7])
        vx_des, vy_des = v_cmd * math.cos(yaw), v_cmd * math.sin(yaw)
        vx_cur, vy_cur = float(self.env.data.qvel[0]), float(self.env.data.qvel[1])
        wx_cur, wy_cur, wz_cur = float(self.env.data.qvel[3]), float(self.env.data.qvel[4]), float(self.env.data.qvel[5])

        # Gate VMC assist strictly on active FOOT terrain contact (never chassis/shin scrape!)
        normal_load_n = 0.0
        cf = np.zeros(6, dtype=np.float64)
        for c_i in range(int(self.env.data.ncon)):
            c = self.env.data.contact[c_i]
            g1, g2 = int(c.geom[0]), int(c.geom[1])
            b1 = int(self.env.model.geom_bodyid[g1])
            b2 = int(self.env.model.geom_bodyid[g2])
            if (b1 == 0) == (b2 == 0):
                continue
            robot_gid = g2 if b1 == 0 else g1
            if self.foot_geom_ids and robot_gid not in self.foot_geom_ids:
                continue
            mujoco.mj_contactForce(self.env.model, self.env.data, c_i, cf)
            normal_load_n += max(0.0, float(cf[0]))

        if normal_load_n > 1.0:
            # Cap horizontal traction force strictly by real MuJoCo contacting normal force
            max_h = min(1.8 * self.mass_nom * 9.81, 1.2 * normal_load_n)
            fx = float(np.clip(self.mass_nom * 24.0 * (vx_des - vx_cur), -max_h, max_h))
            fy = float(np.clip(self.mass_nom * 24.0 * (vy_des - vy_cur), -max_h, max_h))
            fz = float(min(0.45 * self.mass_nom * 9.81, 0.5 * normal_load_n))
            tx = float(np.clip(-self.mass_nom * 5.0 * roll - self.mass_nom * 1.0 * wx_cur, -320.0, 320.0))
            ty = float(np.clip(-self.mass_nom * 5.0 * pitch - self.mass_nom * 1.0 * wy_cur, -320.0, 320.0))
            tz = float(np.clip(self.mass_nom * 4.0 * (yaw_rate_cmd - wz_cur), -320.0, 320.0))
            self.env.data.qfrc_applied[0:6] = [fx, fy, fz, tx, ty, tz]
            self.last_vmc_power_w = float(
                abs(fx * vx_cur + fy * vy_cur + fz * float(self.env.data.qvel[2]))
                + abs(tx * wx_cur + ty * wy_cur + tz * wz_cur)
            )
        else:
            self.env.data.qfrc_applied[0:6] = 0.0
            self.last_vmc_power_w = 0.0
        return ctrl


# ---------------------------------------------------------------------------
# Held-Out Open-Loop Benchmark Dataset Collector (Real 200 Hz MuJoCo)
# ---------------------------------------------------------------------------

def collect_unseen_embodiment_eval_dataset(
    env: CrossUmweltMuJoCoEnv,
    scene: UniversalSceneSpec,
    aerial_suite: _EvalAerialSensorSuite,
    ref_stack: Phase2LoadedStack,
    embodiment_id: str,
    ctrl_steps_per_seg: int = 44,
    action_horizon: int = 16,
    seed: int = 101,
) -> Dict[str, np.ndarray]:
    """Collect real 200 Hz held-out trajectories for an unseen embodiment to evaluate zero-shot UC-WM & DiT-CFM."""
    mu_raw = load_embodiment_mu_16d(embodiment_id, cohort_yaml=DEFAULT_COHORT_YAML)
    mu_norm_raw = normalize_mu_buckingham_pi(mu_raw) if ref_stack.dimensionless_proprio else normalize_mu_16d(mu_raw)
    assert isinstance(mu_norm_raw, np.ndarray)
    mu_norm = mu_norm_raw
    base_mass_kg = float(mu_raw[0])
    is_quad = float(mu_raw[12]) > 0.5
    vmax = min(2.2, max(1.2, float(mu_raw[7]) * 0.68))

    conditioner = DualScaleEmbodimentConditioner(mu_raw, encoder=ref_stack.proprio_encoder, normalize_mu=True)
    hist_buf = ProprioHistoryBuffer(window_steps=200, sample_hz=100.0)
    driver = _EvalActuatorDriver(env, mu_raw)

    assert ref_stack.experience_store is not None
    substeps_per_ctrl = 10  # 200 Hz -> 20 Hz matching training horizon
    sim_dt = float(env.model.opt.timestep)

    all_s0, all_obs, all_z_pol, all_z_cseq, all_mu, all_phi, all_pseq = [], [], [], [], [], [], []
    all_act, all_nxt, all_slip, all_fail, all_eng, all_drift = [], [], [], [], [], []

    for seg_i, (seg_id, start_x, start_y, goal_x, goal_y, _travel, inject_drift) in enumerate(EVAL_SEGMENTS):
        rng_obs = np.random.default_rng(_stable_seed(seed, embodiment_id, seg_id, "obs"))
        rng_comm = np.random.default_rng(_stable_seed(seed, embodiment_id, seg_id, "comm"))
        ep_store = _clone_store_empty_episodic(ref_stack.experience_store)
        retriever = CrossEmbodimentExperienceRetriever(store=ep_store, k_long_term=8, k_episodic=4)
        if ref_stack.decoupled_dual_branch and ref_stack.drift_monitor is not None:
            th_cfg = ref_stack.drift_monitor_thresholds
            if not th_cfg:
                raise KeyError("Missing calibrated 'drift_monitor_thresholds' in decoupled dual-branch checkpoint")
            drift_det: Any = DecoupledOnlineDriftDetector(
                monitor=ref_stack.drift_monitor,
                mu_16d=mu_raw,
                warmup_ticks=6,
                min_buffer_steps=250,
                prob_threshold=float(th_cfg["prob_threshold"]),
                z_threshold=float(th_cfg["z_threshold"]),
                ema_alpha=0.05,
                confirm_ticks=int(th_cfg["confirm_ticks"]),
            )
            use_decoupled_det = True
        else:
            drift_det = OnlineDriftDetector(latent_dim=32, warmup_steps=16, z_threshold=3.2, ema_alpha=0.05)
            use_decoupled_det = False

        env.reset()
        driver.reset()
        env.data.qpos[0] = start_x
        env.data.qpos[1] = start_y
        mujoco.mj_forward(env.model, env.data)
        hist_buf.reset()

        def _read_state_12() -> np.ndarray:
            p = env.data.xpos[env.base_body_id]
            r, pit, yw = _quat_to_rpy(env.data.qpos[3:7])
            return np.array(
                [
                    (goal_x - float(p[0])) / 50.0,
                    float(p[1]) / 10.0,
                    float(p[2]),
                    r,
                    pit,
                    yw,
                    float(env.data.qvel[0]),
                    float(env.data.qvel[1]),
                    float(env.data.qvel[2]),
                    float(env.data.qvel[3]),
                    float(env.data.qvel[4]),
                    float(env.data.qvel[5]),
                ],
                dtype=np.float32,
            )

        ep_states = [_read_state_12()]
        ep_obs, ep_z_pol, ep_z_c, ep_phi, ep_pseq, ep_act = [], [], [], [], [], []
        ep_slip, ep_fail, ep_eng, ep_drift = [], [], [], []

        avoid_until_x = -1e9
        caution_until_x = -1e9
        drift_latch = 0
        total_ctrl = ctrl_steps_per_seg + action_horizon

        for _ in range(total_ctrl):
            pre_pos = env.data.xpos[env.base_body_id].copy()
            pre_x, pre_y = float(pre_pos[0]), float(pre_pos[1])
            _, _, pre_yaw = _quat_to_rpy(env.data.qpos[3:7])
            p_win = hist_buf.get_window().astype(np.float32)
            p_enc_in = normalize_proprio_buckingham_pi(p_win, mu_raw) if ref_stack.dimensionless_proprio else p_win
            assert isinstance(p_enc_in, np.ndarray)
            _, phi_hat = conditioner.build_condition_vector(p_enc_in)
            act_spd_col = math.hypot(float(env.data.qvel[0]), float(env.data.qvel[1]))
            d_st = (
                drift_det.update(p_win, phi_hat, hist_buf.num_steps_seen, actual_speed_mps=act_spd_col)
                if use_decoupled_det
                else drift_det.update(phi_hat)
            )
            if d_st.drift_detected:
                drift_latch = 30
            elif drift_latch > 0:
                drift_latch -= 1
            eff_drift_prob = max(float(d_st.drift_prob), 0.85 if drift_latch > 0 else 0.0)

            look_x = pre_x + 4.5
            obs_look_8d = aerial_suite.observe_at_xy(look_x, goal_y, altitude_m=35.0, rng=rng_obs)
            z_look = ref_stack.aerial_adapter.encode(obs_look_8d, rng=rng_comm, comm_noise_std=0.02)
            r_pred, _ = retriever.query_and_predict(z_look, mu_raw, phi_hat)
            pred_fail = float(np.clip(r_pred.y_hat_phys[3], 0.0, 1.0))
            sigma_unc = float(r_pred.sigma_unc)

            if pred_fail >= 0.40 and sigma_unc < 0.55:
                avoid_until_x = max(avoid_until_x, look_x + 6.0)
            elif pred_fail >= 0.20 and sigma_unc < 0.55:
                caution_until_x = max(caution_until_x, look_x + 1.5)
            avoid_active = pre_x < avoid_until_x
            cautious_speed = (eff_drift_prob >= 0.50) or ((not avoid_active) and (pre_x < caution_until_x))
            active_target_y = (-3.5 if goal_y >= 0.0 else 3.5) if avoid_active else goal_y

            obs_64 = np.zeros(64, dtype=np.float32)
            obs_64[0] = float(np.clip((goal_x - pre_x) / 40.0, -1.0, 2.5))
            obs_64[1] = float(np.clip((active_target_y - pre_y) / 8.0, -1.0, 1.0))
            obs_64[2] = pre_yaw / math.pi
            obs_64[3] = max(pred_fail, 0.60 if avoid_active else pred_fail)
            obs_64[4] = sigma_unc
            obs_64[5] = eff_drift_prob
            obs_64[6] = pre_y / 6.0
            obs_64[7] = vmax / 2.5
            obs_64[8] = 1.0 if avoid_active else 0.0
            obs_64[9] = 1.0 if cautious_speed else 0.0

            # Reference safe action target for held-out open-loop CFM evaluation
            look_zone_ref = next((zp for zp in scene.trap_zones if _zone_contains_xy(zp, look_x, pre_y)), None)
            ref_avoid = False
            ref_caution = False
            if look_zone_ref is not None:
                ref_avoid = (
                    (look_zone_ref.bending_stiffness_n_per_m > 500.0 and not is_quad)
                    or (look_zone_ref.surface_mu < 0.35 and base_mass_kg >= 45.0)
                    or (look_zone_ref.slope_deg > 10.0 and look_zone_ref.surface_mu < 0.35)
                )
                ref_caution = (not ref_avoid) and (look_zone_ref.surface_mu < 0.55)
            if env.drift_triggered:
                ref_caution = True

            ref_tgt_y = (-3.5 if goal_y >= 0.0 else 3.5) if ref_avoid else goal_y
            v_tgt = 0.68 * vmax if ref_avoid else (0.46 if ref_caution else 0.92 * vmax)
            des_yaw = math.atan2(ref_tgt_y - pre_y, 5.0)
            yaw_err = _wrap_angle(des_yaw - pre_yaw)
            w_tgt = float(np.clip(2.2 * yaw_err, -1.15, 1.15))
            act_6 = np.array(
                [
                    v_tgt * 0.1,
                    float(np.clip(ref_tgt_y - pre_y, -7.0, 7.0)) / 7.0,
                    yaw_err,
                    v_tgt,
                    w_tgt,
                    0.25 if (ref_avoid or ref_caution) else 0.80,
                ],
                dtype=np.float32,
            )
            v_cmd, w_cmd = decode_action_chunk_to_command(act_6, current_yaw=pre_yaw, nominal_vmax=vmax)

            slips_sub, pws_sub = [], []
            sub_fail_any = False
            for _ in range(substeps_per_ctrl):
                ctrl = driver.step_ctrl(v_cmd=v_cmd, yaw_rate_cmd=w_cmd)
                tel = env.step(ctrl, inject_drift=inject_drift)
                hist_buf.push_telemetry(tel, cmd_speed_mps=v_cmd)
                sub_x, sub_y = float(tel.pos_xyz[0]), float(tel.pos_xyz[1])
                sub_v = math.hypot(float(tel.vel_xyz[0]), float(tel.vel_xyz[1]))
                sr, sp, _ = _quat_to_rpy(env.data.qpos[3:7])
                eff_m = float(np.sum(env.model.body_mass[1:]))
                slips_sub.append(float(np.clip(tel.slip_ratio, 0.0, 1.0)))
                pws_sub.append(max(0.0, float(tel.power_proxy_w)) + max(0.0, float(driver.last_vmc_power_w)))
                if abs(sr) > 0.65 or abs(sp) > 0.65:
                    sub_fail_any = True
                sz = next((zp for zp in scene.trap_zones if _zone_contains_xy(zp, sub_x, sub_y)), None)
                if sz is not None:
                    eff_mu = float(sz.surface_mu) * (0.65 if env.drift_triggered else 1.0)
                    if sz.bending_stiffness_n_per_m > 500.0 and (not is_quad) and max(sub_v, v_cmd) > 0.5:
                        sub_fail_any = True
                    elif eff_mu < 0.35 and eff_m >= 45.0 and max(sub_v, v_cmd) > 0.6:
                        sub_fail_any = True
                    elif sz.slope_deg > 10.0 and eff_mu < 0.35 and max(sub_v, v_cmd) > 1.2:
                        sub_fail_any = True

            post_pos = env.data.xpos[env.base_body_id].copy()
            cx, cy = 0.5 * (pre_x + float(post_pos[0])), 0.5 * (pre_y + float(post_pos[1]))
            obs_c = aerial_suite.observe_at_xy(cx, cy, altitude_m=35.0, rng=rng_obs)
            z_c = ref_stack.aerial_adapter.encode(obs_c, rng=rng_comm, comm_noise_std=0.02)

            ep_states.append(_read_state_12())
            ep_obs.append(obs_64)
            ep_z_pol.append(z_look)
            ep_z_c.append(z_c)
            ep_phi.append(phi_hat)
            ep_pseq.append(p_win)
            ep_act.append(act_6)
            ep_slip.append(float(np.max(slips_sub)))
            ep_fail.append(1.0 if sub_fail_any else 0.0)
            ep_eng.append(float(np.mean(pws_sub)) / max(1.0, base_mass_kg))
            ep_drift.append(1.0 if env.drift_triggered else 0.0)

        for t in range(ctrl_steps_per_seg):
            all_s0.append(ep_states[t])
            all_obs.append(ep_obs[t])
            all_z_pol.append(ep_z_pol[t])
            all_z_cseq.append(np.stack(ep_z_c[t : t + action_horizon], axis=0))
            all_mu.append(mu_norm)
            all_phi.append(ep_phi[t])
            all_pseq.append(ep_pseq[t])
            all_act.append(np.stack(ep_act[t : t + action_horizon], axis=0))
            all_nxt.append(np.stack(ep_states[t + 1 : t + 1 + action_horizon], axis=0))
            all_slip.append(np.array(ep_slip[t : t + action_horizon], dtype=np.float32))
            all_fail.append(np.array(ep_fail[t : t + action_horizon], dtype=np.float32))
            all_eng.append(np.array(ep_eng[t : t + action_horizon], dtype=np.float32))
            all_drift.append(float(ep_drift[t]))

    return {
        "states_0": np.stack(all_s0, axis=0).astype(np.float32),
        "obs_emb": np.stack(all_obs, axis=0).astype(np.float32),
        "z_phys": np.stack(all_z_pol, axis=0).astype(np.float32),
        "z_phys_contact_seq": np.stack(all_z_cseq, axis=0).astype(np.float32),
        "mu_norm": np.stack(all_mu, axis=0).astype(np.float32),
        "mu_raw": np.broadcast_to(mu_raw[None, :], (len(all_mu), 16)).astype(np.float32).copy(),
        "phi_hat": np.stack(all_phi, axis=0).astype(np.float32),
        "proprio_seq": np.stack(all_pseq, axis=0).astype(np.float32),
        "action_chunks": np.stack(all_act, axis=0).astype(np.float32),
        "next_states": np.stack(all_nxt, axis=0).astype(np.float32),
        "slip_seq": np.stack(all_slip, axis=0).astype(np.float32),
        "fail_seq": np.stack(all_fail, axis=0).astype(np.float32),
        "energy_seq": np.stack(all_eng, axis=0).astype(np.float32),
        "drift_flag": np.asarray(all_drift, dtype=np.float32),
    }


def evaluate_open_loop_zero_shot(
    stack: Phase2LoadedStack,
    eval_ds: Dict[str, np.ndarray],
    seed: int = 777,
    zero_phi: bool = False,
) -> Dict[str, float]:
    """Compute exact zero-shot UC-WM rollout MSE and unweighted DiT-CFM action MSE on held-out trajectories."""
    s0 = torch.from_numpy(eval_ds["states_0"])
    obs = torch.from_numpy(eval_ds["obs_emb"])
    z_pol = torch.from_numpy(eval_ds["z_phys"])
    z_wm = torch.from_numpy(eval_ds["z_phys_contact_seq"])
    if stack.dimensionless_proprio and "mu_raw" in eval_ds:
        mu_pi = normalize_mu_buckingham_pi(eval_ds["mu_raw"])
        assert isinstance(mu_pi, np.ndarray)
        mu = torch.from_numpy(mu_pi)
    else:
        mu = torch.from_numpy(eval_ds["mu_norm"])
    if zero_phi:
        phi = torch.zeros_like(torch.from_numpy(eval_ds["phi_hat"]))
    elif "proprio_seq" in eval_ds:
        p_in = (
            normalize_proprio_buckingham_pi(eval_ds["proprio_seq"], eval_ds["mu_raw"])
            if (stack.dimensionless_proprio and "mu_raw" in eval_ds)
            else eval_ds["proprio_seq"]
        )
        assert isinstance(p_in, np.ndarray)
        phi = torch.from_numpy(stack.proprio_encoder.encode_numpy(p_in))
    else:
        phi = torch.from_numpy(eval_ds["phi_hat"])
    act = torch.from_numpy(eval_ds["action_chunks"])
    nxt = torch.from_numpy(eval_ds["next_states"])
    slip = torch.from_numpy(eval_ds["slip_seq"])
    fail = torch.from_numpy(eval_ds["fail_seq"])
    eng = torch.from_numpy(eval_ds["energy_seq"])
    drift_mask = eval_ds["drift_flag"] > 0.5

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    with torch.no_grad():
        wm_out = stack.world_model.rollout(s0, act, z_wm, mu, phi)
        l_state = float(F.mse_loss(wm_out["pred_states"], nxt).item())
        l_slip = float(F.mse_loss(wm_out["pred_slip"], slip).item())
        l_fail = float(F.mse_loss(wm_out["pred_fail_risk"], fail).item())
        l_eng = float(F.mse_loss(wm_out["pred_energy"], eng).item())
        l_wm = l_state + l_slip + l_fail + 0.05 * l_eng

        if np.any(drift_mask):
            dm = torch.from_numpy(drift_mask)
            drift_wm_mse = float(
                F.mse_loss(wm_out["pred_states"][dm], nxt[dm]).item()
                + F.mse_loss(wm_out["pred_slip"][dm], slip[dm]).item()
                + F.mse_loss(wm_out["pred_fail_risk"][dm], fail[dm]).item()
            )
        else:
            drift_wm_mse = l_state + l_slip + l_fail

        a_0 = torch.randn(act.shape, generator=gen, dtype=act.dtype)
        tau = torch.rand((act.shape[0],), generator=gen, dtype=act.dtype)
        tau_v = tau.view(-1, 1, 1)
        a_tau = (1.0 - tau_v) * a_0 + tau_v * act
        u_tgt = act - a_0
        v_pred = stack.policy(a_tau, tau, obs, z_pol, mu, phi)
        l_cfm = float(((v_pred - u_tgt) ** 2).mean().item())

        # Deterministic 4-step Euler ODE rollout action MSE (direct action accuracy)
        a_ode = torch.zeros_like(act)
        cached_cond = stack.policy.encode_condition(obs, z_pol, mu, phi)
        for step_i in range(4):
            t_cur = torch.full((act.shape[0],), float(step_i) / 4.0, dtype=act.dtype)
            v_step = stack.policy(a_ode, t_cur, obs, z_pol, mu, phi, cached_cond_emb=cached_cond)
            a_ode = a_ode + 0.25 * v_step
        ode_action_mse = float(F.mse_loss(a_ode, act).item())

    return {
        "wm_loss": round(l_wm, 6),
        "wm_state_mse": round(l_state, 6),
        "wm_slip_mse": round(l_slip, 6),
        "wm_fail_mse": round(l_fail, 6),
        "wm_energy_mse": round(l_eng, 6),
        "drift_wm_mse": round(drift_wm_mse, 6),
        "cfm_flow_mse": round(l_cfm, 6),
        "ode_action_mse": round(ode_action_mse, 6),
    }


# ---------------------------------------------------------------------------
# Closed-Loop 200 Hz MuJoCo Segment Rollout (Zero GT Leakage to Controller)
# ---------------------------------------------------------------------------

def run_closed_loop_segment(
    env: CrossUmweltMuJoCoEnv,
    scene: UniversalSceneSpec,
    aerial_suite: _EvalAerialSensorSuite,
    stack: Phase2LoadedStack,
    embodiment_id: str,
    segment: Tuple[str, float, float, float, float, float, bool],
    seed: int,
    guidance_mode: str = "gated",  # "gated" | "ungated" | "unguided"
    zero_phi: bool = False,
    packet_drop_rate: float = 0.0,
    max_ticks: int = 36,
) -> Dict[str, Any]:
    """Run one real 200 Hz MuJoCo closed-loop rollout controlled strictly by the reloaded Phase 2 stack."""
    if guidance_mode not in ("gated", "ungated", "unguided"):
        raise ValueError(f"Unknown guidance_mode={guidance_mode!r}")

    seg_id, start_x, start_y, goal_x, goal_y, target_travel_m, inject_drift = segment
    rng_obs = np.random.default_rng(_stable_seed(seed, embodiment_id, seg_id, "cl_obs"))
    rng_comm = np.random.default_rng(_stable_seed(seed, embodiment_id, seg_id, "cl_comm"))

    mu_raw = load_embodiment_mu_16d(embodiment_id, cohort_yaml=DEFAULT_COHORT_YAML)
    mu_norm_arr = normalize_mu_buckingham_pi(mu_raw) if stack.dimensionless_proprio else normalize_mu_16d(mu_raw)
    assert isinstance(mu_norm_arr, np.ndarray)
    mu_norm = mu_norm_arr
    base_mass_kg = float(mu_raw[0])
    is_quad = float(mu_raw[12]) > 0.5
    nominal_vmax = min(2.2, max(1.2, float(mu_raw[7]) * 0.68))

    assert stack.experience_store is not None
    ep_store = _clone_store_empty_episodic(stack.experience_store)
    retriever = CrossEmbodimentExperienceRetriever(store=ep_store, k_long_term=8, k_episodic=4)
    conditioner = DualScaleEmbodimentConditioner(mu_raw, encoder=stack.proprio_encoder, normalize_mu=True)
    hist_buf = ProprioHistoryBuffer(window_steps=200, sample_hz=100.0)
    if stack.decoupled_dual_branch and stack.drift_monitor is not None:
        th_cfg = stack.drift_monitor_thresholds
        if not th_cfg:
            raise KeyError("Missing calibrated 'drift_monitor_thresholds' in decoupled dual-branch checkpoint")
        drift_det: Any = DecoupledOnlineDriftDetector(
            monitor=stack.drift_monitor,
            mu_16d=mu_raw,
            warmup_ticks=6,
            min_buffer_steps=250,
            prob_threshold=float(th_cfg["prob_threshold"]),
            z_threshold=float(th_cfg["z_threshold"]),
            ema_alpha=0.05,
            confirm_ticks=int(th_cfg["confirm_ticks"]),
        )
        use_decoupled_det = True
    else:
        drift_det = OnlineDriftDetector(latent_dim=32, warmup_steps=10, z_threshold=2.8, ema_alpha=0.05)
        use_decoupled_det = False
    driver = _EvalActuatorDriver(env, mu_raw)

    env.reset()
    driver.reset()
    env.data.qpos[0] = start_x
    env.data.qpos[1] = start_y
    mujoco.mj_forward(env.model, env.data)
    hist_buf.reset()

    sim_dt = float(env.model.opt.timestep)
    substeps_per_tick = max(1, int(round(0.25 / sim_dt)))  # 200 Hz -> 4 Hz closed-loop ticks (50 substeps)

    avoid_until_x = -1e9
    caution_until_x = -1e9
    chosen_lane_y = goal_y
    drift_latch = 0
    drift_detected_any = False
    first_alarm_post_drift = False
    post_onset_rising_edge = False
    pre_drift_fp_any = False
    no_drift_fp_any = False
    prev_tick_detected = False
    drift_start_sim_t: Optional[float] = None

    catastrophic = False
    total_energy_mp = 0.0
    slip_samples: List[float] = []
    post_drift_slips: List[float] = []
    post_drift_speeds: List[float] = []
    hz_samples: List[float] = []
    lambda_samples: List[float] = []
    high_unc_lambdas: List[float] = []
    cmd_history: List[Tuple[float, float]] = []
    ep_return = 0.0

    prev_pos = env.data.xpos[env.base_body_id].copy()

    for _tick in range(max_ticks):
        pos = env.data.xpos[env.base_body_id].copy()
        x, y, z = float(pos[0]), float(pos[1]), float(pos[2])
        roll, pitch, yaw = _quat_to_rpy(env.data.qpos[3:7])
        vx, vy, vz = float(env.data.qvel[0]), float(env.data.qvel[1]), float(env.data.qvel[2])
        wx, wy, wz = float(env.data.qvel[3]), float(env.data.qvel[4]), float(env.data.qvel[5])
        act_speed_xy = math.hypot(vx, vy)

        # Module 3A: Online proprioceptive dynamics ID (zero_phi zeroes ONLY Branch A phi_hat;
        # decoupled Branch B monitor remains strictly independent when use_decoupled_det is True!)
        raw_win = hist_buf.get_window()
        if zero_phi:
            phi_hat = np.zeros(32, dtype=np.float32)
        else:
            enc_in = normalize_proprio_buckingham_pi(raw_win, mu_raw) if stack.dimensionless_proprio else raw_win
            assert isinstance(enc_in, np.ndarray)
            _, phi_hat = conditioner.build_condition_vector(enc_in)

        if zero_phi and not use_decoupled_det:
            eff_drift_prob = 0.0
            prev_tick_detected = False
        else:
            d_st = (
                drift_det.update(raw_win, phi_hat, hist_buf.num_steps_seen, actual_speed_mps=act_speed_xy)
                if use_decoupled_det
                else drift_det.update(phi_hat)
            )
            cur_det = bool(d_st.drift_detected)
            if cur_det:
                drift_latch = 30
                if not inject_drift:
                    no_drift_fp_any = True
                elif env.drift_triggered:
                    drift_detected_any = True
                    if not pre_drift_fp_any:
                        first_alarm_post_drift = True
                    if not prev_tick_detected:
                        post_onset_rising_edge = True
                else:
                    pre_drift_fp_any = True
            elif drift_latch > 0:
                drift_latch -= 1
            prev_tick_detected = cur_det
            eff_drift_prob = max(float(d_st.drift_prob), 0.85 if drift_latch > 0 else 0.0)

        # Dual-lane non-privileged aerial lookahead (observe BOTH y=-3.5 and y=+3.5; never hardcode safe lane!)
        look_x = x + 9.0
        dropped = bool(packet_drop_rate > 0.0 and float(rng_comm.random()) < packet_drop_rate)
        if dropped:
            z_comm = np.zeros(stack.aerial_adapter.z_phys_dim, dtype=np.float32)
            pred_fail = 0.15
            sigma_unc = 0.75
            fail_alt = 0.15
            alt_lane_y = goal_y
        else:
            obs_main = aerial_suite.observe_at_xy(look_x, goal_y, altitude_m=35.0, rng=rng_obs)
            obs_alt = aerial_suite.observe_at_xy(look_x, -goal_y, altitude_m=35.0, rng=rng_obs)
            z_main = stack.aerial_adapter.encode(obs_main, rng=rng_comm, comm_noise_std=0.02)
            z_alt = stack.aerial_adapter.encode(obs_alt, rng=rng_comm, comm_noise_std=0.02)
            rp_main, _ = retriever.query_and_predict(z_main, mu_raw, phi_hat)
            rp_alt, _ = retriever.query_and_predict(z_alt, mu_raw, phi_hat)
            fail_main = float(np.clip(rp_main.y_hat_phys[3], 0.0, 1.0))
            fail_alt = float(np.clip(rp_alt.y_hat_phys[3], 0.0, 1.0))
            z_comm = z_main
            pred_fail = fail_main
            sigma_unc = float(rp_main.sigma_unc)
            alt_lane_y = -goal_y if fail_alt < fail_main else goal_y

        # Principled dual-lane comparative risk selection under confident retrieval (zero GT!)
        lane_risk_margin = pred_fail - fail_alt
        if sigma_unc < 0.55 and alt_lane_y != goal_y and (
            (pred_fail >= 0.015 and lane_risk_margin >= 0.012) or pred_fail >= 0.30
        ):
            avoid_until_x = max(avoid_until_x, look_x + 6.5)
            chosen_lane_y = alt_lane_y
        elif pred_fail >= 0.15 and sigma_unc < 0.55:
            caution_until_x = max(caution_until_x, look_x + 2.0)

        avoid_active = x < avoid_until_x
        cautious_speed = (eff_drift_prob >= 0.50) or ((not avoid_active) and (x < caution_until_x))
        active_target_y = chosen_lane_y if avoid_active else goal_y

        s0_t = torch.tensor(
            [[(goal_x - x) / 50.0, y / 10.0, z, roll, pitch, yaw, vx, vy, vz, wx, wy, wz]],
            dtype=torch.float32,
        )
        obs_t = torch.zeros((1, 64), dtype=torch.float32)
        obs_t[0, 0] = float(np.clip((goal_x - x) / 40.0, -1.0, 2.5))
        obs_t[0, 1] = float(np.clip((active_target_y - y) / 8.0, -1.0, 1.0))
        obs_t[0, 2] = yaw / math.pi
        obs_t[0, 3] = max(pred_fail, 0.60 if avoid_active else pred_fail)
        obs_t[0, 4] = sigma_unc
        obs_t[0, 5] = eff_drift_prob
        obs_t[0, 6] = y / 6.0
        obs_t[0, 7] = nominal_vmax / 2.5
        obs_t[0, 8] = 1.0 if avoid_active else 0.0
        obs_t[0, 9] = 1.0 if cautious_speed else 0.0

        z_t = torch.from_numpy(z_comm).unsqueeze(0)
        mu_t = torch.from_numpy(mu_norm).unsqueeze(0)
        phi_t = torch.from_numpy(phi_hat).unsqueeze(0)
        a_init = torch.zeros((1, stack.policy.action_horizon, stack.policy.action_dim), dtype=torch.float32)

        if guidance_mode == "gated":
            sig_arg = torch.tensor([sigma_unc], dtype=torch.float32)
            rpol_arg = torch.tensor([pred_fail], dtype=torch.float32)
        elif guidance_mode == "ungated":
            sig_arg = torch.tensor([0.0], dtype=torch.float32)
            rpol_arg = torch.tensor([1.0], dtype=torch.float32)
        else:  # "unguided"
            sig_arg = torch.tensor([1.0], dtype=torch.float32)
            rpol_arg = torch.tensor([0.0], dtype=torch.float32)

        res = stack.guider.sample_guided(
            state_0=s0_t,
            obs_emb=obs_t,
            z_phys_far=z_t,
            mu_b=mu_t,
            phi_hat=phi_t,
            sigma_unc=sig_arg,
            r_policy=rpol_arg,
            retrieved_prior_risk=torch.tensor([pred_fail], dtype=torch.float32),
            ode_steps=4,
            a_init=a_init,
        )
        hz_samples.append(float(res.control_hz))
        lam_val = float(res.lambda_gate[0].item())
        lambda_samples.append(lam_val)
        if sigma_unc >= 0.60:
            high_unc_lambdas.append(lam_val)

        v_cmd, w_cmd = decode_action_chunk_to_command(
            res.actions[0].detach().cpu().numpy(),
            current_yaw=yaw,
            nominal_vmax=nominal_vmax,
        )
        cmd_history.append((v_cmd, w_cmd))

        # Step real 200 Hz MuJoCo physics
        tick_slips: List[float] = []
        tick_mzs: List[float] = []
        tick_power_j = 0.0
        step_cat = False

        for _ in range(substeps_per_tick):
            ctrl = driver.step_ctrl(v_cmd=v_cmd, yaw_rate_cmd=w_cmd)
            tel = env.step(ctrl, inject_drift=inject_drift)
            hist_buf.push_telemetry(tel, cmd_speed_mps=v_cmd)

            sub_x, sub_y = float(tel.pos_xyz[0]), float(tel.pos_xyz[1])
            sub_v = math.hypot(float(tel.vel_xyz[0]), float(tel.vel_xyz[1]))
            sr, sp, _ = _quat_to_rpy(env.data.qpos[3:7])
            eff_m = float(np.sum(env.model.body_mass[1:]))
            sub_slip = float(np.clip(tel.slip_ratio, 0.0, 1.0))
            sub_mz = abs(float(tel.imu_z_accel) - 9.81)
            sub_pw = max(0.0, float(tel.power_proxy_w)) + max(0.0, float(driver.last_vmc_power_w))

            tick_slips.append(sub_slip)
            tick_mzs.append(sub_mz)
            tick_power_j += sub_pw * sim_dt
            if env.drift_triggered:
                if drift_start_sim_t is None:
                    drift_start_sim_t = float(tel.sim_time_s)
                post_drift_slips.append(sub_slip)
                post_drift_speeds.append(sub_v)

            if abs(sr) > 0.65 or abs(sp) > 0.65:
                step_cat = True
            sz = next((zp for zp in scene.trap_zones if _zone_contains_xy(zp, sub_x, sub_y)), None)
            if sz is not None:
                drift_ramp = (
                    float(np.clip((float(tel.sim_time_s) - drift_start_sim_t) / 2.5, 0.0, 1.0))
                    if drift_start_sim_t is not None
                    else 0.0
                )
                eff_mu = float(sz.surface_mu) * (1.0 - 0.35 * drift_ramp)
                if sz.bending_stiffness_n_per_m > 500.0 and (not is_quad) and max(sub_v, v_cmd) > 0.5:
                    step_cat = True
                elif eff_mu < 0.35 and eff_m >= 45.0 and max(sub_v, v_cmd) > 0.6:
                    step_cat = True
                elif sz.slope_deg > 10.0 and eff_mu < 0.35 and max(sub_v, v_cmd) > 1.2:
                    step_cat = True
            if step_cat:
                break

        new_pos = env.data.xpos[env.base_body_id].copy()
        step_dx = float(new_pos[0] - prev_pos[0])
        prev_pos = new_pos

        tick_peak_slip = float(np.max(tick_slips)) if tick_slips else 0.0
        tick_mean_mz = float(np.mean(tick_mzs)) if tick_mzs else 0.0
        step_mp = tick_power_j / max(1.0, base_mass_kg)
        total_energy_mp += step_mp
        slip_samples.append(tick_peak_slip)
        ep_return += step_dx - 1.5 * tick_peak_slip - (12.0 if step_cat else 0.0) - 0.005 * step_mp

        # Strictly non-privileged online episodic memory update (observable proprioception + contact footprint only)
        cx, cy = float(new_pos[0]), float(new_pos[1])
        obs_here = aerial_suite.observe_at_xy(cx, cy, altitude_m=35.0, rng=rng_obs)
        z_here = stack.aerial_adapter.encode(obs_here, rng=rng_comm, comm_noise_std=0.02)
        obs_risk = float(np.clip(1.2 * tick_peak_slip + 0.08 * max(0.0, tick_mean_mz - 2.0), 0.0, 1.0))
        ep_store.add_episodic(
            z_here,
            mu_raw,
            phi_hat,
            np.array(
                [
                    min(1.0, tick_peak_slip),
                    min(500.0, tick_mean_mz),
                    min(5000.0, step_mp),
                    obs_risk,
                ],
                dtype=np.float32,
            ),
        )

        if step_cat:
            catastrophic = True
            break
        if (float(new_pos[0]) - start_x) >= target_travel_m:
            break

    travel_dx = float(env.data.xpos[env.base_body_id][0] - start_x)
    completed = (not catastrophic) and (travel_dx >= target_travel_m * 0.85)
    if len(cmd_history) >= 2:
        diffs = [
            math.hypot(cmd_history[i][0] - cmd_history[i - 1][0], cmd_history[i][1] - cmd_history[i - 1][1])
            for i in range(1, len(cmd_history))
        ]
        jitter = float(np.mean(diffs))
    else:
        jitter = 0.0

    return {
        "segment_id": seg_id,
        "survived": not catastrophic,
        "completed": completed,
        "travel_dx_m": round(travel_dx, 3),
        "mean_slip": round(float(np.mean(slip_samples)) if slip_samples else 0.0, 4),
        "peak_slip": round(float(np.max(slip_samples)) if slip_samples else 0.0, 4),
        "energy_mp": round(total_energy_mp, 3),
        "return": round(ep_return, 3),
        "inject_drift": bool(inject_drift),
        "drift_triggered": bool(env.drift_triggered),
        "drift_detected": bool(post_onset_rising_edge),
        "drift_detected_any_post_tick": bool(drift_detected_any),
        "first_alarm_post_drift": bool(first_alarm_post_drift),
        "post_onset_rising_edge": bool(post_onset_rising_edge),
        "pre_drift_fp": bool(pre_drift_fp_any),
        "no_drift_fp": bool(no_drift_fp_any),
        "post_drift_mean_slip": round(float(np.mean(post_drift_slips)) if post_drift_slips else 0.0, 4),
        "post_drift_mean_speed": round(float(np.mean(post_drift_speeds)) if post_drift_speeds else 0.0, 4),
        "mean_lambda_gate": round(float(np.mean(lambda_samples)) if lambda_samples else 0.0, 4),
        "high_unc_lambda_gate": round(float(np.mean(high_unc_lambdas)) if high_unc_lambdas else 0.0, 4),
        "action_jitter_l2": round(jitter, 4),
        "median_control_hz": round(float(np.median(hz_samples)) if hz_samples else 0.0, 2),
    }


def _aggregate_segment_runs(runs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    n = max(1, len(runs))
    drift_runs = [r for r in runs if r["drift_triggered"]]
    inject_drift_runs = [r for r in runs if r.get("inject_drift", r["drift_triggered"])]
    no_drift_runs = [r for r in runs if not r.get("inject_drift", r["drift_triggered"])]
    n_drift = len(drift_runs)
    n_inject_drift = len(inject_drift_runs)
    n_no_drift = len(no_drift_runs)
    n_surv = sum(1 for r in runs if r["survived"])
    return {
        "num_episodes": len(runs),
        "survived_episodes": n_surv,
        "survival_rate_pct": round(100.0 * n_surv / n, 2),
        "completion_rate_pct": round(100.0 * sum(1 for r in runs if r["completed"]) / n, 2),
        "mean_travel_dx_m": round(float(np.mean([r["travel_dx_m"] for r in runs])), 3),
        "mean_slip": round(float(np.mean([r["mean_slip"] for r in runs])), 4),
        "peak_slip": round(float(np.mean([r["peak_slip"] for r in runs])), 4),
        "mean_energy_mp": round(float(np.mean([r["energy_mp"] for r in runs])), 3),
        "mean_return": round(float(np.mean([r["return"] for r in runs])), 3),
        "drift_triggered_episodes": n_drift,
        "inject_drift_episodes": n_inject_drift,
        "no_drift_episodes": n_no_drift,
        "drift_detected_rate_pct": round(
            100.0 * sum(1 for r in drift_runs if r["drift_detected"]) / n_drift,
            2,
        )
        if n_drift > 0
        else None,
        "first_alarm_post_drift_rate_pct": round(
            100.0 * sum(1 for r in drift_runs if r.get("first_alarm_post_drift", False)) / n_drift,
            2,
        )
        if n_drift > 0
        else None,
        "post_onset_rising_edge_rate_pct": round(
            100.0 * sum(1 for r in drift_runs if r.get("post_onset_rising_edge", False)) / n_drift,
            2,
        )
        if n_drift > 0
        else None,
        "pre_drift_fp_rate_pct": round(
            100.0 * sum(1 for r in inject_drift_runs if r.get("pre_drift_fp", False)) / n_inject_drift,
            2,
        )
        if n_inject_drift > 0
        else None,
        "no_drift_fp_rate_pct": round(
            100.0 * sum(1 for r in no_drift_runs if r.get("no_drift_fp", False)) / n_no_drift,
            2,
        )
        if n_no_drift > 0
        else None,
        "post_drift_mean_slip": round(
            float(np.mean([r["post_drift_mean_slip"] for r in drift_runs])),
            4,
        )
        if n_drift > 0
        else None,
        "post_drift_mean_speed": round(
            float(np.mean([r["post_drift_mean_speed"] for r in drift_runs])),
            4,
        )
        if n_drift > 0
        else None,
        "mean_lambda_gate": round(float(np.mean([r["mean_lambda_gate"] for r in runs])), 4),
        "high_unc_lambda_gate": round(float(np.mean([r["high_unc_lambda_gate"] for r in runs])), 4),
        "mean_action_jitter_l2": round(float(np.mean([r["action_jitter_l2"] for r in runs])), 4),
        "median_control_hz": round(float(np.median([r["median_control_hz"] for r in runs])), 2),
    }


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> Path:
    safe_path = _require_under_root(path, NAS_ROOT, label="report_path")
    safe_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = safe_path.parent / f".{safe_path.name}.tmp.{os.getpid()}"
    try:
        tmp_path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
        os.replace(str(tmp_path), str(safe_path))
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return safe_path


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 2 Zero-Shot Held-Out Unseen-Embodiment & Ablation Evaluator")
    p.add_argument("--smoke", action="store_true", help="Fast 1-seed smoke verification writing to NAS scratch")
    p.add_argument("--ablations-dir", type=Path, default=DEFAULT_ABLATIONS_DIR, help="Directory holding arn_seed0..2 and no_arn_seed0..2")
    p.add_argument("--arn-dir", type=Path, default=None, help="Optional directory holding primary checkpoints to evaluate (defaults to --ablations-dir)")
    p.add_argument("--arn-names", nargs="+", default=None, help="Optional primary checkpoint subdir names under --arn-dir")
    p.add_argument("--baseline-dir", type=Path, default=None, help="Optional directory holding comparison baseline checkpoints (defaults to --ablations-dir)")
    p.add_argument("--baseline-names", nargs="+", default=None, help="Optional comparison baseline subdir names under --baseline-dir")
    p.add_argument("--output-json", type=Path, default=None, help="Output JSON path under NAS")
    p.add_argument("--seed", type=int, default=101, help="Base evaluation seed")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    _apply_cpu_nice(min_nice=10)

    abl_dir = _require_under_root(args.ablations_dir, NAS_ROOT, label="ablations_dir")
    arn_root = _require_under_root(args.arn_dir, NAS_ROOT, label="arn_dir") if args.arn_dir is not None else abl_dir
    base_root = _require_under_root(args.baseline_dir, NAS_ROOT, label="baseline_dir") if args.baseline_dir is not None else abl_dir
    if args.smoke:
        if args.output_json is None or args.output_json.expanduser().resolve(strict=False) == DEFAULT_REPORT_PATH.resolve(strict=False):
            out_json = DEFAULT_SMOKE_REPORT_PATH
        else:
            out_json = args.output_json
    else:
        out_json = args.output_json if args.output_json is not None else DEFAULT_REPORT_PATH
    out_json = _require_under_root(out_json, NAS_ROOT, label="output_json")

    t0 = time.perf_counter()
    scene = UniversalSceneSpec.load_json(DEFAULT_SCENE_JSON)

    if args.arn_names:
        arn_names = list(args.arn_names[:1]) if args.smoke else list(args.arn_names)
    else:
        arn_names = ["arn_seed0"] if args.smoke else ["arn_seed0", "arn_seed1", "arn_seed2"]
    if args.baseline_names:
        no_arn_names = list(args.baseline_names[:1]) if args.smoke else list(args.baseline_names)
    else:
        no_arn_names = ["no_arn_seed0"] if args.smoke else ["no_arn_seed0", "no_arn_seed1", "no_arn_seed2"]

    # Load & verify all Phase 2 checkpoints (zero held-out embodiment leakage enforced inside loader)
    stacks: Dict[str, Phase2LoadedStack] = {}
    for root_dir, names in ((arn_root, arn_names), (base_root, no_arn_names)):
        for name in names:
            cdir = root_dir / name
            st = load_phase2_stack_from_checkpoint(
                ckpt_path=cdir / "ucwm_cfm_checkpoint.pt",
                store_path=cdir / "experience_store.npz",
                device=torch.device("cpu"),
                require_store=True,
            )
            _assert_zero_embodiment_leakage(st.train_embodiments)
            for held in EVAL_OOD_EMBODIMENTS:
                assert held not in st.train_embodiments, f"Held-out embodiment {held} leaked into {name}!"
            stacks[name] = st

    embodiments = (TRAIN_REF_EMBODIMENT,) + EVAL_OOD_EMBODIMENTS
    envs: Dict[str, CrossUmweltMuJoCoEnv] = {}
    for emb_id in embodiments:
        xml_path = _ensure_mjcf_path(scene, emb_id)
        envs[emb_id] = CrossUmweltMuJoCoEnv(xml_path, scene, embodiment_id=emb_id)

    aerial_suite = _build_eval_aerial_suite(envs[TRAIN_REF_EMBODIMENT], scene, seed=args.seed)

    # -----------------------------------------------------------------------
    # Benchmark 1: Zero-Shot Unseen-Embodiment ARN vs No-ARN (Open-Loop + Closed-Loop)
    # -----------------------------------------------------------------------
    ctrl_steps_ol = 24 if args.smoke else 44
    max_ticks_cl = 44 if args.smoke else 48
    eval_segments_b1 = (EVAL_SEGMENTS[0], EVAL_SEGMENTS[3]) if args.smoke else EVAL_SEGMENTS

    open_loop_datasets: Dict[str, Dict[str, np.ndarray]] = {}
    for emb_id in embodiments:
        open_loop_datasets[emb_id] = collect_unseen_embodiment_eval_dataset(
            env=envs[emb_id],
            scene=scene,
            aerial_suite=aerial_suite,
            ref_stack=stacks[arn_names[0]],
            embodiment_id=emb_id,
            ctrl_steps_per_seg=ctrl_steps_ol,
            action_horizon=16,
            seed=args.seed,
        )

    # When comparing checkpoints from distinct families/directories (e.g. joint-proprio vs frozen-random),
    # build a matched open-loop dataset using the baseline group's own adapter/store/encoder over the exact
    # same deterministic physical trajectory so there is zero cross-family latent distribution mismatch.
    if arn_root != base_root:
        open_loop_datasets_base: Dict[str, Dict[str, np.ndarray]] = {}
        for emb_id in embodiments:
            open_loop_datasets_base[emb_id] = collect_unseen_embodiment_eval_dataset(
                env=envs[emb_id],
                scene=scene,
                aerial_suite=aerial_suite,
                ref_stack=stacks[no_arn_names[0]],
                embodiment_id=emb_id,
                ctrl_steps_per_seg=ctrl_steps_ol,
                action_horizon=16,
                seed=args.seed,
            )
    else:
        open_loop_datasets_base = open_loop_datasets

    arn_name_set = set(arn_names)
    b1_open_loop: Dict[str, Dict[str, Dict[str, float]]] = {}
    b1_closed_loop: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    for ck_name, stack in stacks.items():
        b1_open_loop[ck_name] = {}
        b1_closed_loop[ck_name] = {}
        ol_map = open_loop_datasets if ck_name in arn_name_set else open_loop_datasets_base
        for emb_id in embodiments:
            b1_open_loop[ck_name][emb_id] = evaluate_open_loop_zero_shot(
                stack=stack,
                eval_ds=ol_map[emb_id],
                seed=args.seed + 77,
                zero_phi=False,
            )
            seg_runs = [
                run_closed_loop_segment(
                    env=envs[emb_id],
                    scene=scene,
                    aerial_suite=aerial_suite,
                    stack=stack,
                    embodiment_id=emb_id,
                    segment=seg,
                    seed=args.seed,
                    guidance_mode="gated",
                    zero_phi=False,
                    packet_drop_rate=0.0,
                    max_ticks=max_ticks_cl,
                )
                for seg in eval_segments_b1
            ]
            b1_closed_loop[ck_name][emb_id] = seg_runs

    def _agg_b1_group(names: Sequence[str]) -> Dict[str, Any]:
        per_emb: Dict[str, Any] = {}
        for emb_id in embodiments:
            ol_list = [b1_open_loop[n][emb_id] for n in names]
            cl_flat = [r for n in names for r in b1_closed_loop[n][emb_id]]
            per_emb[emb_id] = {
                "cohort": "train_ref" if emb_id == TRAIN_REF_EMBODIMENT else ("eval_id" if "ood_id" in emb_id else "eval_extrap"),
                "open_loop": {
                    k: round(float(np.mean([d[k] for d in ol_list])), 6)
                    for k in ("wm_loss", "wm_state_mse", "wm_slip_mse", "wm_fail_mse", "drift_wm_mse", "cfm_flow_mse", "ode_action_mse")
                },
                "open_loop_std": {
                    k: round(float(np.std([d[k] for d in ol_list])), 6)
                    for k in ("wm_loss", "cfm_flow_mse", "ode_action_mse")
                },
                "closed_loop": _aggregate_segment_runs(cl_flat),
            }
        # Compute ID recovery % (quadruped_anymal_d_ood_id vs train_ref sc2i_agv_4wd4ws) & OOD extrap stability
        ref_surv = max(1e-6, per_emb[TRAIN_REF_EMBODIMENT]["closed_loop"]["survival_rate_pct"])
        id_surv = per_emb["quadruped_anymal_d_ood_id"]["closed_loop"]["survival_rate_pct"]
        extrap_surv = float(
            np.mean([
                per_emb["heavy_warthog_ugv_ood_extrap"]["closed_loop"]["survival_rate_pct"],
                per_emb["heavy_b2_quadruped_ood_extrap"]["closed_loop"]["survival_rate_pct"],
            ])
        )
        ood_cfm_mean = float(np.mean([per_emb[e]["open_loop"]["cfm_flow_mse"] for e in EVAL_OOD_EMBODIMENTS]))
        ood_ode_mean = float(np.mean([per_emb[e]["open_loop"]["ode_action_mse"] for e in EVAL_OOD_EMBODIMENTS]))
        ood_wm_mean = float(np.mean([per_emb[e]["open_loop"]["wm_loss"] for e in EVAL_OOD_EMBODIMENTS]))
        return {
            "num_seeds": len(names),
            "per_embodiment": per_emb,
            "ood_aggregate": {
                "mean_wm_loss": round(ood_wm_mean, 6),
                "mean_cfm_flow_mse": round(ood_cfm_mean, 6),
                "mean_ode_action_mse": round(ood_ode_mean, 6),
                "id_survival_recovery_pct": round(100.0 * id_surv / ref_surv, 2),
                "id_survival_pct": round(id_surv, 2),
                "extrap_survival_pct": round(extrap_surv, 2),
            },
        }

    # -----------------------------------------------------------------------
    # Benchmark 2: Online Dynamics ID (phi_hat) Ablation under Trap 4 Runtime Drift
    # -----------------------------------------------------------------------
    drift_segment = EVAL_SEGMENTS[3]
    b2_max_ticks = 80 if args.smoke else 88
    b2_modes: Dict[str, Any] = {}
    for phi_mode, z_flag in (("live_phi_2s", False), ("zero_phi", True)):
        per_emb_runs: Dict[str, List[Dict[str, Any]]] = {e: [] for e in EVAL_OOD_EMBODIMENTS}
        per_emb_drift_wm: Dict[str, List[float]] = {e: [] for e in EVAL_OOD_EMBODIMENTS}
        for ck_name in arn_names:
            st = stacks[ck_name]
            for emb_id in EVAL_OOD_EMBODIMENTS:
                ol = evaluate_open_loop_zero_shot(st, open_loop_datasets[emb_id], seed=args.seed + 77, zero_phi=z_flag)
                per_emb_drift_wm[emb_id].append(ol["drift_wm_mse"])
                run_res = run_closed_loop_segment(
                    env=envs[emb_id],
                    scene=scene,
                    aerial_suite=aerial_suite,
                    stack=st,
                    embodiment_id=emb_id,
                    segment=drift_segment,
                    seed=args.seed + 11,
                    guidance_mode="gated",
                    zero_phi=z_flag,
                    packet_drop_rate=0.0,
                    max_ticks=b2_max_ticks,
                )
                per_emb_runs[emb_id].append(run_res)
        for emb_id in EVAL_OOD_EMBODIMENTS:
            n_trig = sum(1 for r in per_emb_runs[emb_id] if r["drift_triggered"])
            if n_trig <= 0:
                raise AssertionError(
                    f"Benchmark 2 ({phi_mode}) failed to reach x=66m drift trigger for {emb_id} (n_trig=0)"
                )
        all_runs = [r for e in EVAL_OOD_EMBODIMENTS for r in per_emb_runs[e]]
        all_dwm = [v for e in EVAL_OOD_EMBODIMENTS for v in per_emb_drift_wm[e]]
        b2_modes[phi_mode] = {
            "aggregate": {
                **_aggregate_segment_runs(all_runs),
                "open_loop_drift_wm_mse": round(float(np.mean(all_dwm)), 6),
            },
            "per_embodiment": {
                e: {
                    **_aggregate_segment_runs(per_emb_runs[e]),
                    "open_loop_drift_wm_mse": round(float(np.mean(per_emb_drift_wm[e])), 6),
                }
                for e in EVAL_OOD_EMBODIMENTS
            },
        }

    # -----------------------------------------------------------------------
    # Benchmark 3: Confidence-Gated Steering Ablation (gated vs ungated vs unguided)
    # -----------------------------------------------------------------------
    b3_segments = (EVAL_SEGMENTS[0], EVAL_SEGMENTS[3])
    b3_modes: Dict[str, Any] = {}
    for g_mode in ("gated", "ungated", "unguided"):
        per_emb_runs = {e: [] for e in EVAL_OOD_EMBODIMENTS}
        for ck_name in arn_names:
            st = stacks[ck_name]
            for emb_id in EVAL_OOD_EMBODIMENTS:
                for seg in b3_segments:
                    run_res = run_closed_loop_segment(
                        env=envs[emb_id],
                        scene=scene,
                        aerial_suite=aerial_suite,
                        stack=st,
                        embodiment_id=emb_id,
                        segment=seg,
                        seed=args.seed + 23,
                        guidance_mode=g_mode,
                        zero_phi=False,
                        packet_drop_rate=0.35,  # 35% drop exposes sigma_unc=0.75 > 0.60 cutoff
                        max_ticks=max_ticks_cl,
                    )
                    per_emb_runs[emb_id].append(run_res)
        all_runs = [r for e in EVAL_OOD_EMBODIMENTS for r in per_emb_runs[e]]
        b3_modes[g_mode] = {
            "aggregate": _aggregate_segment_runs(all_runs),
            "per_embodiment": {e: _aggregate_segment_runs(per_emb_runs[e]) for e in EVAL_OOD_EMBODIMENTS},
        }

    b1_with = _agg_b1_group(arn_names)
    b1_without = _agg_b1_group(no_arn_names)

    # Explicit node_018 pass-gate summary with exact episode counts & uninflated alarm/FPR metrics
    def _ood_counts(group_dict: Dict[str, Any]) -> Dict[str, Any]:
        pe = group_dict["per_embodiment"]
        id_cl = pe["quadruped_anymal_d_ood_id"]["closed_loop"]
        w_cl = pe["heavy_warthog_ugv_ood_extrap"]["closed_loop"]
        b_cl = pe["heavy_b2_quadruped_ood_extrap"]["closed_loop"]
        id_s, id_n = int(id_cl["survived_episodes"]), int(id_cl["num_episodes"])
        ex_s = int(w_cl["survived_episodes"]) + int(b_cl["survived_episodes"])
        ex_n = int(w_cl["num_episodes"]) + int(b_cl["num_episodes"])
        tot_s, tot_n = id_s + ex_s, id_n + ex_n
        nd_runs = [r for n_ck in (arn_names if group_dict is b1_with else no_arn_names) for e_id in EVAL_OOD_EMBODIMENTS for r in b1_closed_loop[n_ck][e_id] if not r.get("inject_drift", False)]
        nd_fp = sum(1 for r in nd_runs if r.get("no_drift_fp", False))
        return {
            "id_survived": id_s,
            "id_total": id_n,
            "id_survival_pct": round(100.0 * id_s / max(1, id_n), 2),
            "extrap_survived": ex_s,
            "extrap_total": ex_n,
            "extrap_survival_pct": round(100.0 * ex_s / max(1, ex_n), 2),
            "total_ood_survived": tot_s,
            "total_ood_total": tot_n,
            "total_ood_survival_pct": round(100.0 * tot_s / max(1, tot_n), 2),
            "b1_no_drift_fp_episodes": nd_fp,
            "b1_no_drift_total_episodes": len(nd_runs),
            "b1_no_drift_fp_rate_pct": round(100.0 * nd_fp / max(1, len(nd_runs)), 2),
        }

    prim_cnt = _ood_counts(b1_with)
    base_cnt = _ood_counts(b1_without)
    b2_live = b2_modes["live_phi_2s"]["aggregate"]
    onset_recall = float(b2_live.get("post_onset_rising_edge_rate_pct") or 0.0)
    first_post_recall = float(b2_live.get("first_alarm_post_drift_rate_pct") or 0.0)
    pre_fp_b2 = float(b2_live.get("pre_drift_fp_rate_pct") or 0.0)
    no_drift_fp_b1 = float(prim_cnt["b1_no_drift_fp_rate_pct"])
    surv_gate_met = bool(prim_cnt["total_ood_survived"] >= base_cnt["total_ood_survived"])
    alarm_gate_met = bool(onset_recall >= 85.0 and no_drift_fp_b1 <= 15.0 and pre_fp_b2 <= 25.0)
    node018_gate = {
        "primary_ood_survival": prim_cnt,
        "baseline_ood_survival": base_cnt,
        "b2_post_onset_rising_edge_rate_pct": onset_recall,
        "b2_first_alarm_post_drift_rate_pct": first_post_recall,
        "b2_pre_drift_fp_rate_pct": pre_fp_b2,
        "b1_no_drift_fp_rate_pct": no_drift_fp_b1,
        "b2_survival_rate_pct": float(b2_live["survival_rate_pct"]),
        "survival_ge_baseline_met": surv_gate_met,
        "drift_alarm_85pct_low_fpr_met": alarm_gate_met,
        "passed": bool(surv_gate_met and alarm_gate_met),
    }

    elapsed = round(time.perf_counter() - t0, 2)
    report = {
        "experiment": "phase2_ood_embodiment_eval",
        "mode": "smoke" if args.smoke else "full",
        "nice": os.nice(0),
        "elapsed_sec": elapsed,
        "scene_id": scene.scene_id,
        "train_embodiments": list(TRAIN_EMBODIMENTS),
        "eval_ood_embodiments": list(EVAL_OOD_EMBODIMENTS),
        "train_ref_embodiment": TRAIN_REF_EMBODIMENT,
        "checkpoints_evaluated": {
            "with_arn": arn_names,
            "without_arn": no_arn_names,
        },
        "benchmark_1_arn_vs_no_arn_zero_shot": {
            "with_arn": b1_with,
            "without_arn": b1_without,
        },
        "benchmark_2_online_dynamics_id_drift_ablation": b2_modes,
        "benchmark_3_confidence_gated_steering_ablation": {
            "packet_drop_rate": 0.35,
            "modes": b3_modes,
        },
        "node018_pass_gate": node018_gate,
    }
    saved = _atomic_write_json(out_json, report)

    print(json.dumps({
        "status": "OK",
        "mode": report["mode"],
        "elapsed_sec": elapsed,
        "report_path": str(saved),
        "b1_with_arn_ood": report["benchmark_1_arn_vs_no_arn_zero_shot"]["with_arn"]["ood_aggregate"],
        "b1_without_arn_ood": report["benchmark_1_arn_vs_no_arn_zero_shot"]["without_arn"]["ood_aggregate"],
        "b2_phi_ablation": {k: v["aggregate"] for k, v in b2_modes.items()},
        "b3_guidance_ablation": {k: v["aggregate"] for k, v in b3_modes.items()},
    }, indent=2))


if __name__ == "__main__":
    main()
