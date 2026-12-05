#!/usr/bin/env python3
"""Real Independent-Sensor Multi-View Feature Cache Builder for Phase 1 Go/No-Go Evaluation.

Renders genuinely distinct multi-site, multi-run independent sensor frames using MuJoCo 3.3.2
OSMesa (RGB) + calibrated physical pinhole-raycasted 16-bit centi-Kelvin LWIR radiometry across:
  - Disjoint train sites (4 sites x 2 runs) and held-out eval sites (2 sites x 2 runs),
  - Randomized lateral Zone A/B swaps, sun azimuth/elevation, ambient temperature & anchor jitter
    (zero shared images across splits; zero spatial position shortcut),
  - All Gate 2 altitude buckets {25, 40, 55} m and view-angle buckets {0-30, 30-60, 60-90, 90-120} deg,
  - Real frozen neural feature extraction via Astra-PASS `FrozenMidLayerExtractor` at:
      * shallow (0%-25% depth),
      * mid-layer (55%-75% depth -- primary U-PhysReuse target),
      * identical-topology `untrained_random=True` control (guarding against the historical
        RandViT shallow linear illusion documented in `docs/u_physreuse/handoff/SHALLOW_LEGACY_ASSETS.md`).

Produces a verified simulator-rendered sensor cache (`sensor_domain="sim_rendered_sensor"`,
`is_real_world_field_data=False`, `is_synthetic=False` [legacy flag distinguishing rendered images
from random Gaussian mock descriptors], `independent_sensor_observations=True`) across 6 splits
compatible with `scripts/u_physreuse/run_phase1_gates.py`, with zero writes to `/`.
NOTE: Both RGB (MuJoCo OSMesa) and LWIR (procedural radiometric thermal model) are simulation-rendered,
NOT real-world field captures (real field datasets are evaluated separately in `run_real_lwir_m2p2_go_eval.py`).
"""

from __future__ import annotations

import os

# Hardware safety: route all caches strictly onto NAS scratch & set OSMesa headless GL before imports
os.environ["HF_HOME"] = "/mnt/nas/zhiweiw/scratch/hf_cache"
os.environ["HF_HUB_CACHE"] = "/mnt/nas/zhiweiw/scratch/hf_cache/hub"
os.environ["HUGGINGFACE_HUB_CACHE"] = "/mnt/nas/zhiweiw/scratch/hf_cache/hub"
os.environ["TORCH_HOME"] = "/mnt/nas/zhiweiw/scratch/torch_cache"
os.environ["TIMM_CACHE_DIR"] = "/mnt/nas/zhiweiw/scratch/timm_cache"
os.environ["OPENCLIP_CACHE_DIR"] = "/mnt/nas/zhiweiw/scratch/openclip_cache"
os.environ.setdefault("MUJOCO_GL", "osmesa")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import argparse
import copy
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter

PROJECT_ROOT = Path("/mnt/nas/zhiweiw/projects/embodied_sim").resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from u_physreuse.alignment.ffm_pq8_aligner import (
    PHYS_SCHEMA_VERSION,
    PHYS_TARGET_NAMES,
    PHYS_TARGET_UNITS,
)
from u_physreuse.data.dataset_loader import (
    CrossViewPatchSample,
    assert_zero_data_leakage,
    compute_view_angle_deg,
    project_world_point_to_image,
)
from u_physreuse.perception.midlayer_extractor import (
    CameraExtrinsicsIntrinsics,
    FrozenMidLayerExtractor,
    configure_safe_cache_env,
    intersect_rays_with_terrain,
    normalize_lwir_16bit,
    select_compute_device,
)
from u_physreuse.sim.universal_scene import U_ASSETS_ROOT, UniversalSceneSpec

ALLOWED_NAS_ROOT = Path("/mnt/nas/zhiweiw").resolve()
DEFAULT_SCENE_JSON = U_ASSETS_ROOT / "scenes" / "cross_umwelt_offroad_v1.scene.json"
DEFAULT_MJCF_XML = U_ASSETS_ROOT / "mjcf" / "cross_umwelt_sc2i_agv_4wd4ws.xml"
DEFAULT_FRAMES_DIR = Path("/mnt/nas/zhiweiw/data/u_physreuse_caches/phase1_multiview_frames")
DEFAULT_OUT_CACHE = Path("/mnt/nas/zhiweiw/data/u_physreuse_caches/phase1_clip_lwir_cache.npz")

# Continuous slip-risk physical prior per canonical trap zone (for raw-unit targets alongside mu/stiffness/moisture)
ZONE_SLIP_RISK_BY_ID: Dict[str, float] = {
    "trap1_zoneA_compliant_sedge": 0.14,
    "trap1_zoneB_rigid_shrub": 0.84,
    "trap2_zoneA_dry_crust": 0.10,
    "trap2_zoneB_saturated_mud": 0.92,
    "trap3_zoneA_compacted_gravel": 0.16,
    "trap3_zoneB_loose_scree": 0.89,
}

# 4 Gate-2 view-angle bucket configs: (bucket_name, off_nadir_deg, azimuth_offset_deg_rel_ugv)
VIEW_BUCKET_SPECS: Tuple[Tuple[str, float, float], ...] = (
    ("0_30", 64.0, 0.0),      # ~15-28 deg between UAV->A and UGV->A
    ("30_60", 38.0, 0.0),     # ~36-56 deg
    ("60_90", 6.0, 0.0),      # ~68-86 deg (near-nadir)
    ("90_120", 16.0, 180.0),  # ~92-118 deg (strictly inside [90, 120) deg!)
)

ALTITUDE_BUCKETS_M: Tuple[float, ...] = (25.0, 40.0, 55.0)
MAX_CACHE_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB hard guardrail


def _require_nas_path(path: Path) -> Path:
    res = path.expanduser().resolve()
    try:
        if os.path.commonpath([str(res), str(ALLOWED_NAS_ROOT)]) != str(ALLOWED_NAS_ROOT):
            raise ValueError(f"Output path {res} is outside allowed NAS root {ALLOWED_NAS_ROOT}")
    except ValueError as exc:
        raise ValueError(f"Output path {res} is outside allowed NAS root {ALLOWED_NAS_ROOT}") from exc
    return res


def _camera_lookat_quat_wxyz(
    pos_xyz: Tuple[float, float, float],
    lookat_xyz: Tuple[float, float, float],
    up_xyz: Tuple[float, float, float],
) -> np.ndarray:
    """Compute MuJoCo camera quaternion (w, x, y, z) where camera looks along -Z, +X right, +Y up."""
    cam = CameraExtrinsicsIntrinsics(pos_xyz, lookat_xyz, up_xyz, 320, 240, 60.0)
    right, true_up, forward = cam.basis()
    rot = np.column_stack([right, true_up, -forward])  # 3x3 world_R_cam
    quat = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(quat, rot.reshape(-1))
    return quat


def _hfov_to_fovy_deg(hfov_deg: float, width: int, height: int) -> float:
    aspect = float(width) / max(1.0, float(height))
    return math.degrees(2.0 * math.atan(math.tan(math.radians(hfov_deg) * 0.5) / aspect))


def _crop_patch_rgb(image: np.ndarray, uv: Tuple[float, float], size_hw: Tuple[int, int]) -> np.ndarray:
    ph, pw = int(size_hw[0]), int(size_hw[1])
    h, w = image.shape[:2]
    cu = max(0, min(w - 1, int(round(float(uv[0])))))
    cv = max(0, min(h - 1, int(round(float(uv[1])))))
    y0, x0 = cv - ph // 2, cu - pw // 2
    y1, x1 = y0 + ph, x0 + pw
    pt, pl = max(0, -y0), max(0, -x0)
    pb, pr = max(0, y1 - h), max(0, x1 - w)
    sub = image[max(0, y0) : min(h, y1), max(0, x0) : min(w, x1)]
    if pt or pb or pl or pr:
        pad_w: Tuple[Tuple[int, int], ...] = ((pt, pb), (pl, pr)) + (((0, 0),) if image.ndim == 3 else ())
        sub = np.pad(sub, pad_w, mode="edge")
    return sub[:ph, :pw].copy()


def _lwir_16bit_to_3ch_radiometric_uint8(
    lwir_crop_u16: np.ndarray,
) -> np.ndarray:
    """Convert calibrated 16-bit centi-Kelvin LWIR patch into strictly patch-local 3-channel radiometric input.

    Channels (100% derived from the local 16-bit LWIR patch alone; zero full-frame coupling, zero GT):
      - Ch 0: Calibrated absolute temperature normalized over [-10, 60] C via `normalize_lwir_16bit`.
      - Ch 1: Patch-local spatial high-pass thermal texture `(T_c - G_sigma6(T_c)) / 3.0 + 0.5`.
      - Ch 2: Patch-local spatial thermal gradient magnitude (captures canopy transmittance & wet-edge texture).
    """
    norm_abs = normalize_lwir_16bit(lwir_crop_u16, temp_range_c=(-10.0, 60.0), lwir_encoding="centikelvin")
    ch0 = np.clip(0.5 + 0.25 * norm_abs, 0.0, 1.0)

    temp_c = lwir_crop_u16.astype(np.float32) / 100.0 - 273.15
    local_base = gaussian_filter(temp_c, sigma=6.0, mode="reflect")
    ch1 = np.clip(0.5 + (temp_c - local_base) / 3.0, 0.0, 1.0)

    gy, gx = np.gradient(temp_c)
    grad_mag = np.hypot(gx, gy)
    ch2 = np.clip(grad_mag / 1.5, 0.0, 1.0)

    rgb_f = np.stack([ch0, ch1, ch2], axis=-1)
    return np.clip(np.rint(rgb_f * 255.0), 0.0, 255.0).astype(np.uint8)


def _scene_ramp_elevation_vec(scene: UniversalSceneSpec, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Vectorized 3D terrain elevation `z(x, y)` matching `universal_scene.py` trapezoid ramp geometry."""
    z_out = np.zeros_like(x, dtype=np.float64)
    for z in scene.trap_zones:
        if z.geometry_type != "slope_ramp":
            continue
        cx, cy, cz = float(z.center_xyz[0]), float(z.center_xyz[1]), float(z.center_xyz[2])
        hx, hy = 0.5 * float(z.size_xyz[0]), 0.5 * float(z.size_xyz[1])
        lx = x - cx
        ly = y - cy
        inside = (np.abs(lx) <= hx) & (np.abs(ly) <= hy)
        if not np.any(inside):
            continue
        run = min(3.2, hx * 0.8)
        grade = math.tan(math.radians(float(z.slope_deg or 17.5)))
        d = np.maximum(0.0, hx - np.abs(lx[inside]))
        rise = np.minimum(d, run)
        t = np.clip((np.abs(ly[inside]) / max(1e-6, hy) - 0.56) / 0.44, 0.0, 1.0)
        shoulder = 1.0 - t * t * (3.0 - 2.0 * t)
        z_ramp = np.maximum(0.0, cz + grade * rise * shoulder)
        z_out[inside] = np.maximum(z_out[inside], z_ramp)
    return z_out


def _intersect_rays_scene_heightfield_fast(
    scene: UniversalSceneSpec,
    origin: np.ndarray,
    dirs: np.ndarray,
    max_range_m: float = 400.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fast vectorized ray-terrain intersection supporting 3D elevated Trap 3 ramps + flat ground."""
    pts, valid = intersect_rays_with_terrain(origin, dirs, ground_z=0.0, max_range_m=max_range_m)
    ramps = [z for z in scene.trap_zones if z.geometry_type == "slope_ramp"]
    if not ramps:
        return pts, valid

    # Find candidate rays that can intersect any ramp's 3D AABB (using generous xy margin for oblique rays)
    z_max = max(float(r.size_xyz[2]) + float(r.center_xyz[2]) + 0.25 for r in ramps)
    cand_mask = np.zeros(dirs.shape[0], dtype=bool)
    with np.errstate(divide="ignore", invalid="ignore"):
        t_top = np.where(dirs[:, 2] < -1e-6, (z_max - origin[2]) / dirs[:, 2], -1.0)
        t_bot = np.where(dirs[:, 2] < -1e-6, (0.0 - origin[2]) / dirs[:, 2], -1.0)
    downward = (dirs[:, 2] < -1e-6) & (t_bot > 0.05) & (t_bot <= max_range_m)
    p_top = origin[None, :] + np.maximum(0.05, t_top)[:, None] * dirs
    p_bot = origin[None, :] + np.maximum(0.05, t_bot)[:, None] * dirs
    x_lo = np.minimum(p_top[:, 0], p_bot[:, 0])
    x_hi = np.maximum(p_top[:, 0], p_bot[:, 0])
    y_lo = np.minimum(p_top[:, 1], p_bot[:, 1])
    y_hi = np.maximum(p_top[:, 1], p_bot[:, 1])

    for r in ramps:
        cx, cy = float(r.center_xyz[0]), float(r.center_xyz[1])
        hx, hy = 0.5 * float(r.size_xyz[0]) + 0.5, 0.5 * float(r.size_xyz[1]) + 0.5
        cand_mask |= downward & (x_hi >= cx - hx) & (x_lo <= cx + hx) & (y_hi >= cy - hy) & (y_lo <= cy + hy)

    cand_idx = np.where(cand_mask)[0]
    if cand_idx.size == 0:
        return pts, valid

    # Vectorized coarse march + 10-step bisection strictly on ramp-bounding rays
    c_dirs = dirs[cand_idx]
    t0 = np.maximum(0.05, t_top[cand_idx])
    t1 = np.minimum(max_range_m, t_bot[cand_idx])
    n_steps = 32
    alphas = np.linspace(0.0, 1.0, n_steps, dtype=np.float64)[None, :]  # (1, S)
    ts = t0[:, None] + alphas * (t1 - t0)[:, None]  # (M, S)
    rx = origin[0] + ts * c_dirs[:, 0:1]
    ry = origin[1] + ts * c_dirs[:, 1:2]
    rz = origin[2] + ts * c_dirs[:, 2:3]
    gz = _scene_ramp_elevation_vec(scene, rx.reshape(-1), ry.reshape(-1)).reshape(rx.shape)
    below = rz <= gz
    has_hit = np.any(below, axis=1)
    if not np.any(has_hit):
        return pts, valid

    hit_local = np.where(has_hit)[0]
    first_s = np.argmax(below[hit_local], axis=1)
    t_hi = ts[hit_local, first_s]
    prev_s = np.maximum(0, first_s - 1)
    t_lo = np.where(first_s == 0, t0[hit_local], ts[hit_local, prev_s])
    h_dirs = c_dirs[hit_local]

    for _ in range(10):
        t_mid = 0.5 * (t_lo + t_hi)
        mx = origin[0] + t_mid * h_dirs[:, 0]
        my = origin[1] + t_mid * h_dirs[:, 1]
        mz = origin[2] + t_mid * h_dirs[:, 2]
        mgz = _scene_ramp_elevation_vec(scene, mx, my)
        is_below = mz <= mgz
        t_hi = np.where(is_below, t_mid, t_hi)
        t_lo = np.where(is_below, t_lo, t_mid)

    hit_global = cand_idx[hit_local]
    pts[hit_global] = origin[None, :] + t_hi[:, None] * h_dirs
    valid[hit_global] = True
    return pts, valid


def _render_physical_lwir_from_camera(
    scene: UniversalSceneSpec,
    camera: CameraExtrinsicsIntrinsics,
    seed: int,
) -> np.ndarray:
    """Raycast every pixel of an arbitrary nadir/oblique UAV camera onto 3D terrain & ramps -> 16-bit centi-Kelvin."""
    rng = np.random.default_rng(seed)
    w, h = camera.width, camera.height
    uu, vv = np.meshgrid(np.arange(w, dtype=np.float64) + 0.5, np.arange(h, dtype=np.float64) + 0.5)
    origin, dirs = camera.pixel_rays(uu.reshape(-1), vv.reshape(-1))
    pts, valid = _intersect_rays_scene_heightfield_fast(scene, origin, dirs, max_range_m=400.0)
    grid_x = pts[:, 0].reshape(h, w)
    grid_y = pts[:, 1].reshape(h, w)
    valid_2d = valid.reshape(h, w)

    # Multi-scale spatial thermal background noise
    broad = gaussian_filter(rng.standard_normal((h, w)), sigma=6.0, mode="reflect")
    broad = (broad - broad.mean()) / max(1e-6, broad.std())
    mottled = gaussian_filter(rng.standard_normal((h, w)), sigma=2.2, mode="reflect")
    mottled = (mottled - mottled.mean()) / max(1e-6, mottled.std())
    fine = rng.standard_normal((h, w))

    temp_c = np.full((h, w), float(scene.ambient_temp_c), dtype=np.float64)
    temp_c += 0.18 * broad + 0.09 * mottled + 0.04 * fine
    sun_x = math.cos(math.radians(scene.sun_elevation_deg)) * math.cos(math.radians(scene.sun_azimuth_deg))

    for z in scene.trap_zones:
        hx, hy = z.size_xyz[0] * 0.5, z.size_xyz[1] * 0.5
        dx = grid_x - z.center_xyz[0]
        dy = grid_y - z.center_xyz[1]
        signed_x, signed_y = np.abs(dx) - hx, np.abs(dy) - hy
        dist = np.hypot(np.maximum(signed_x, 0.0), np.maximum(signed_y, 0.0)) + np.minimum(
            0.0, np.maximum(signed_x, signed_y)
        )
        wetness = max(0.0, z.moisture_fraction - 0.1) if z.geometry_type == "flat_patch" else 0.0
        edge = dist + (0.075 + 0.24 * wetness) * mottled + 0.025 * fine
        trans = 0.18 + 0.95 * wetness
        cov = np.clip(0.5 - (edge - 0.35 * wetness) / trans, 0.0, 1.0)
        cov = (cov ** 2) * (3.0 - 2.0 * cov)
        cov = np.where(valid_2d, cov, 0.0)

        delta = float(z.thermal_delta_c)
        if z.geometry_type == "vegetation_canopy":
            # Canopy transmittance modulates ground-vs-foliage thermal texture
            canopy_var = 0.35 + 0.55 * float(z.canopy_transmittance)
            delta_map = delta + canopy_var * (0.45 * mottled + 0.25 * fine)
            temp_c += cov * delta_map
        elif z.geometry_type == "slope_ramp":
            shoulder = np.clip((np.abs(dx) - (hx - 3.2)) / 0.65, 0.0, 1.0)
            delta_map = delta + 1.1 * sun_x * np.sign(dx) * shoulder * math.sin(math.radians(z.slope_deg or 17.5))
            temp_c += cov * delta_map
        elif wetness > 0.0:
            temp_c += cov * (delta + 0.30 * wetness * broad)
        else:
            temp_c += cov * delta

    # Realistic Zenmuse H30T thermal optics + sensor noise (blur sigma=1.2, FPN=0.08C, NETD=0.05C)
    temp_c = gaussian_filter(temp_c, sigma=1.2)
    fpn = rng.normal(0.0, 0.08, size=(1, w))
    netd = rng.normal(0.0, 0.05, size=(h, w))
    temp_k = temp_c + fpn + netd + 273.15
    return np.clip(np.round(temp_k * 100.0), 0, 65535).astype(np.uint16)


@dataclass
class SiteRunConfig:
    split: str  # "train" | "eval"
    site_id: str
    run_id: str
    seed: int
    sun_azimuth_deg: float
    sun_elevation_deg: float
    ambient_temp_c: float
    flip_trap_y: Tuple[bool, bool, bool]  # Lateral Zone A/B swap per Trap 1, 2, 3


def _build_site_run_schedule(
    num_train_sites: int = 4,
    num_eval_sites: int = 2,
    runs_per_site: int = 2,
    base_seed: int = 42,
) -> List[SiteRunConfig]:
    rng = np.random.default_rng(base_seed)
    schedule: List[SiteRunConfig] = []

    def add_sites(split: str, n_sites: int, prefix: str) -> None:
        for s_idx in range(n_sites):
            site_id = f"site_{prefix}_{s_idx:02d}"
            # Per-site lighting & ambient climate domain shift
            base_az = float(rng.uniform(65.0, 295.0))
            base_el = float(rng.uniform(26.0, 62.0))
            base_temp = float(rng.uniform(16.0, 28.0))
            for r_idx in range(runs_per_site):
                run_id = f"run_{prefix}_{s_idx:02d}_{r_idx:02d}"
                seed = int(rng.integers(1, 1_000_000))
                flips = (
                    bool((s_idx + r_idx) % 2 == 1),
                    bool((s_idx + r_idx + 1) % 2 == 1),
                    bool((s_idx * 2 + r_idx) % 2 == 1),
                )
                schedule.append(
                    SiteRunConfig(
                        split=split,
                        site_id=site_id,
                        run_id=run_id,
                        seed=seed,
                        sun_azimuth_deg=base_az + float(rng.uniform(-12.0, 12.0)),
                        sun_elevation_deg=float(np.clip(base_el + rng.uniform(-5.0, 5.0), 22.0, 68.0)),
                        ambient_temp_c=base_temp + float(rng.uniform(-1.5, 1.5)),
                        flip_trap_y=flips,
                    )
                )

    add_sites("train", num_train_sites, "train")
    add_sites("eval", num_eval_sites, "eval")
    return schedule


def _mutate_scene_and_mujoco_for_run(
    base_scene: UniversalSceneSpec,
    base_geom_pos: np.ndarray,
    model: mujoco.MjModel,
    run_cfg: SiteRunConfig,
) -> UniversalSceneSpec:
    """Apply site/run lighting, ambient temperature, and lateral Zone A/B swaps with exact MuJoCo parity."""
    scene = copy.deepcopy(base_scene)
    scene.sun_azimuth_deg = run_cfg.sun_azimuth_deg
    scene.sun_elevation_deg = run_cfg.sun_elevation_deg
    scene.ambient_temp_c = run_cfg.ambient_temp_c

    # Reset geom positions from base before applying lateral swaps
    model.geom_pos[:] = base_geom_pos

    trap_pairs = [
        ("trap1_zoneA_compliant_sedge", "trap1_zoneB_rigid_shrub", run_cfg.flip_trap_y[0]),
        ("trap2_zoneA_dry_crust", "trap2_zoneB_saturated_mud", run_cfg.flip_trap_y[1]),
        ("trap3_zoneA_compacted_gravel", "trap3_zoneB_loose_scree", run_cfg.flip_trap_y[2]),
    ]
    z_by_id = {z.zone_id: z for z in scene.trap_zones}
    for za_id, zb_id, do_flip in trap_pairs:
        if not do_flip:
            continue
        za, zb = z_by_id[za_id], z_by_id[zb_id]
        ya, yb = za.center_xyz[1], zb.center_xyz[1]
        za.center_xyz = (za.center_xyz[0], yb, za.center_xyz[2])
        zb.center_xyz = (zb.center_xyz[0], ya, zb.center_xyz[2])
        for anc in scene.anchors_3d:
            if anc.zone_id == za_id:
                anc.anchor_xyz = (anc.anchor_xyz[0], yb, anc.anchor_xyz[2])
            elif anc.zone_id == zb_id:
                anc.anchor_xyz = (anc.anchor_xyz[0], ya, anc.anchor_xyz[2])
        # Mirror MuJoCo geom lateral positions for both zones so RGB & LWIR match 1:1
        dy_a = yb - ya
        dy_b = ya - yb
        for gid in range(model.ngeom):
            gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if gname.startswith(za_id):
                model.geom_pos[gid, 1] += dy_a
            elif gname.startswith(zb_id):
                model.geom_pos[gid, 1] += dy_b

    # Update directional sun light vector & subtle illumination variation per site
    sun_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_LIGHT, "sun_light")
    if sun_id >= 0:
        az, el = math.radians(scene.sun_azimuth_deg), math.radians(scene.sun_elevation_deg)
        sun_dir = np.array([-math.cos(el) * math.cos(az), -math.cos(el) * math.sin(az), -math.sin(el)], dtype=np.float64)
        model.light_dir[sun_id] = sun_dir
        rng = np.random.default_rng(run_cfg.seed)
        tone = float(rng.uniform(0.86, 1.08))
        model.light_diffuse[sun_id] = np.clip(np.array([0.89, 0.84, 0.73]) * tone, 0.4, 1.0)

    return scene


def _render_mujoco_camera_rgb(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    renderer: mujoco.Renderer,
    cam_id: int,
    camera: CameraExtrinsicsIntrinsics,
) -> np.ndarray:
    """Position MuJoCo camera dynamically and render an RGB frame `(H, W, 3)` uint8."""
    model.cam_pos[cam_id] = np.asarray(camera.pos_xyz, dtype=np.float64)
    model.cam_quat[cam_id] = _camera_lookat_quat_wxyz(camera.pos_xyz, camera.lookat_xyz, camera.up_xyz)
    model.cam_fovy[cam_id] = _hfov_to_fovy_deg(camera.hfov_deg, camera.width, camera.height)
    mujoco.mj_forward(model, data)
    renderer.update_scene(data, camera=cam_id)
    return renderer.render().copy()


def _pool_patch_grid_diag(spatial_bchw: torch.Tensor) -> np.ndarray:
    """Pool `(B, C, H_p, W_p)` spatial feature maps into `[mean, std]` `(B, 2*C)` float32 descriptors."""
    arr = spatial_bchw.detach().cpu().numpy().astype(np.float32)  # (B, C, H_p, W_p)
    flat = arr.reshape(arr.shape[0], arr.shape[1], -1)
    mean_v = flat.mean(axis=-1)
    std_v = flat.std(axis=-1)
    return np.concatenate([mean_v, std_v], axis=-1).astype(np.float32)


def _compute_effective_rank(feats: np.ndarray) -> float:
    """Roy-Vetterli effective rank (eRank) diagnostic from `SHALLOW_LEGACY_ASSETS.md` to detect Sink collapse."""
    if feats.shape[0] < 2:
        return 0.0
    centered = feats.astype(np.float64) - feats.mean(axis=0, keepdims=True)
    sv = np.linalg.svd(centered, compute_uv=False)
    sv = sv[sv > 1e-12]
    if sv.size == 0:
        return 0.0
    p = sv / sv.sum()
    ent = -float(np.sum(p * np.log(p)))
    return float(math.exp(ent))


def _extract_batched_features(
    extractor: FrozenMidLayerExtractor,
    images_rgb: Sequence[np.ndarray],
    batch_size: int = 32,
) -> Dict[str, np.ndarray]:
    """Run frozen extractor in batches and return `{shallow, mid}` `(N, 2*C)` diag-pooled descriptors."""
    sh_chunks: List[np.ndarray] = []
    mid_chunks: List[np.ndarray] = []
    n = len(images_rgb)
    for start in range(0, n, batch_size):
        batch_arr = np.stack(images_rgb[start : start + batch_size], axis=0)
        out = extractor.extract_multidepth(batch_arr)
        sh_chunks.append(_pool_patch_grid_diag(out["shallow"]))
        mid_chunks.append(_pool_patch_grid_diag(out["mid"]))
    return {
        "shallow": np.concatenate(sh_chunks, axis=0) if sh_chunks else np.zeros((0, 0), dtype=np.float32),
        "mid": np.concatenate(mid_chunks, axis=0) if mid_chunks else np.zeros((0, 0), dtype=np.float32),
    }


def _pack_split_dict(
    rows_meta: Sequence[Dict[str, Any]],
    region_feats: np.ndarray,
    include_crops: bool = True,
) -> Dict[str, Any]:
    n = len(rows_meta)
    out: Dict[str, Any] = {
        "anchor_xyz": np.stack([r["anchor_xyz"] for r in rows_meta], axis=0).astype(np.float32),
        "anchor_radius": np.array([r["anchor_radius"] for r in rows_meta], dtype=np.float32),
        "region_feat": region_feats.astype(np.float32),
        "modality": np.array([r["modality"] for r in rows_meta], dtype=str),
        "oracle_semantic": np.array([r["oracle_semantic"] for r in rows_meta], dtype=str),
        "latent_phys_targets": np.stack([r["latent_phys_targets"] for r in rows_meta], axis=0).astype(np.float32),
        "latent_phys_valid_mask": np.stack([r["latent_phys_mask"] for r in rows_meta], axis=0).astype(bool),
        "latent_phys_mask": np.stack([r["latent_phys_mask"] for r in rows_meta], axis=0).astype(bool),
        "phys_target_names": list(PHYS_TARGET_NAMES),
        "phys_target_units": dict(PHYS_TARGET_UNITS),
        "phys_schema_version": PHYS_SCHEMA_VERSION,
        "view_angle_deg": np.array([r["view_angle_deg"] for r in rows_meta], dtype=np.float32),
        "altitude_m": np.array([r["altitude_m"] for r in rows_meta], dtype=np.float32),
        "run_id": np.array([r["run_id"] for r in rows_meta], dtype=str),
        "site_id": np.array([r["site_id"] for r in rows_meta], dtype=str),
        "patch_pair_id": np.array([r["patch_pair_id"] for r in rows_meta], dtype=str),
        "sample_id": np.array([r["sample_id"] for r in rows_meta], dtype=str),
        "hazard_label": np.array([r["hazard_label"] for r in rows_meta], dtype=np.int64),
        "hazard_label_mask": np.ones((n,), dtype=bool),
        "source_frame_path": np.array([r["source_frame_path"] for r in rows_meta], dtype=str),
        "uav_rgb_path": np.array([r["uav_rgb_path"] for r in rows_meta], dtype=str),
        "uav_lwir_path": np.array([r["uav_lwir_path"] for r in rows_meta], dtype=str),
        "ugv_fpv_rgb_path": np.array([r["ugv_fpv_rgb_path"] for r in rows_meta], dtype=str),
    }
    if include_crops:
        out["roi_crop"] = np.stack([r["roi_crop"] for r in rows_meta], axis=0).astype(np.uint8)
        out["roi_crop_valid_mask"] = np.array([r["roi_crop_valid"] for r in rows_meta], dtype=bool)
    return out


def build_real_sensor_cache(
    scene_json: Path = DEFAULT_SCENE_JSON,
    mjcf_xml: Path = DEFAULT_MJCF_XML,
    frames_dir: Path = DEFAULT_FRAMES_DIR,
    out_cache: Path = DEFAULT_OUT_CACHE,
    num_train_sites: int = 4,
    num_eval_sites: int = 2,
    runs_per_site: int = 2,
    render_wh: Tuple[int, int] = (320, 240),
    crop_hw: Tuple[int, int] = (96, 96),
    patch_extract_hw: Tuple[int, int] = (96, 96),
    seed: int = 42,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    t_start = time.perf_counter()
    if tuple(crop_hw) != tuple(patch_extract_hw):
        raise ValueError(
            f"Fair Equal-Byte JPEG comparison requires identical crop_hw {crop_hw} == patch_extract_hw {patch_extract_hw}."
        )
    configure_safe_cache_env()
    frames_root = _require_nas_path(frames_dir)
    cache_path = _require_nas_path(out_cache)
    frames_root.mkdir(parents=True, exist_ok=True)
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    # Enforce & verify CPU niceness >= 10 up front on EVERY device path (OSMesa + LWIR raycast run on CPU)
    cur_nice = os.nice(0)
    if cur_nice < 10:
        os.nice(10 - cur_nice)
    eff_nice = os.nice(0)
    if eff_nice < 10:
        raise RuntimeError(
            f"Failed to enforce CPU niceness >= 10 before OSMesa rendering & raycasting (got {eff_nice})."
        )

    compute_dev = select_compute_device(prefer_gpu=True, min_free_vram_gb=4.0, max_vram_gb=12.0, requested_device=device)

    base_scene = UniversalSceneSpec.load_json(scene_json)
    model = mujoco.MjModel.from_xml_path(str(mjcf_xml))
    data = mujoco.MjData(model)
    base_geom_pos = model.geom_pos.copy()

    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "uav_nadir_rgb")
    if cam_id < 0:
        raise RuntimeError(f"Camera 'uav_nadir_rgb' not found in {mjcf_xml}")

    w_img, h_img = int(render_wh[0]), int(render_wh[1])
    renderer = mujoco.Renderer(model, height=h_img, width=w_img)

    # Filter anchors to the 3 paired visual-geometric isomorphism traps (6 balanced Zone A/B anchors)
    paired_zone_ids = set(ZONE_SLIP_RISK_BY_ID.keys())

    schedule = _build_site_run_schedule(
        num_train_sites=num_train_sites,
        num_eval_sites=num_eval_sites,
        runs_per_site=runs_per_site,
        base_seed=seed,
    )

    split_rows: Dict[str, List[Dict[str, Any]]] = {"train": [], "eval": []}
    split_patches_uav_rad: Dict[str, List[np.ndarray]] = {"train": [], "eval": []}
    split_patches_ugv_rgb: Dict[str, List[np.ndarray]] = {"train": [], "eval": []}
    leakage_audit_samples: Dict[str, List[CrossViewPatchSample]] = {"train": [], "eval": []}

    print(
        f"[CacheBuilder] Rendering {len(schedule)} disjoint runs "
        f"({num_train_sites}x{runs_per_site} train, {num_eval_sites}x{runs_per_site} eval) "
        f"at {w_img}x{h_img} on device={compute_dev}..."
    )

    for run_idx, run_cfg in enumerate(schedule):
        rng = np.random.default_rng(run_cfg.seed)
        scene_run = _mutate_scene_and_mujoco_for_run(base_scene, base_geom_pos, model, run_cfg)
        zone_by_id = {z.zone_id: z for z in scene_run.trap_zones}
        anchors = [a for a in scene_run.anchors_3d if a.zone_id in paired_zone_ids]

        run_dir = frames_root / run_cfg.site_id / run_cfg.run_id
        run_dir.mkdir(parents=True, exist_ok=True)

        # Render 4 UAV views per run (1 per Gate-2 view-angle bucket, cycling altitudes 25/40/55 m)
        # AND render a DISTINCT paired UGV FPV frame per (view, trap) so every receiver gallery row is unique!
        trap_group_centers_x = [12.0, 28.0, 46.0]
        for v_idx, (bucket_name, off_nadir_deg, az_off_deg) in enumerate(VIEW_BUCKET_SPECS):
            alt_m = float(ALTITUDE_BUCKETS_M[(run_idx + v_idx) % len(ALTITUDE_BUCKETS_M)])
            # Center UAV lookat on corridor trap center (x=29, y=0) with off-nadir horizontal offset
            look_x = 29.0 + float(rng.uniform(-1.0, 1.0))
            look_y = float(rng.uniform(-0.8, 0.8))
            r_horiz = alt_m * math.tan(math.radians(off_nadir_deg))
            # az_off=0 -> UAV behind UGV (-X), az_off=180 -> UAV ahead (+X) looking back (90-120 deg shift!)
            uav_x = look_x - r_horiz * math.cos(math.radians(az_off_deg))
            uav_y = look_y + r_horiz * math.sin(math.radians(az_off_deg)) * 0.2
            uav_hfov = 92.0 if alt_m <= 28.0 else (76.0 if alt_m <= 42.0 else 64.0)
            up_vec = (0.0, 0.0, 1.0) if off_nadir_deg > 10.0 else (1.0, 0.0, 0.0)
            uav_cam = CameraExtrinsicsIntrinsics(
                pos_xyz=(uav_x, uav_y, alt_m),
                lookat_xyz=(look_x, look_y, 0.0),
                up_xyz=up_vec,
                width=w_img,
                height=h_img,
                hfov_deg=uav_hfov,
            )
            uav_rgb = _render_mujoco_camera_rgb(model, data, renderer, cam_id, uav_cam)
            uav_lwir = _render_physical_lwir_from_camera(scene_run, uav_cam, seed=run_cfg.seed + v_idx * 97 + 13)

            uav_rgb_path = run_dir / f"uav_v{v_idx:02d}_{bucket_name}_alt{int(alt_m)}m_rgb.png"
            uav_lwir_path = run_dir / f"uav_v{v_idx:02d}_{bucket_name}_alt{int(alt_m)}m_lwir_16bit.png"
            Image.fromarray(uav_rgb).save(uav_rgb_path)
            Image.fromarray(uav_lwir).save(uav_lwir_path)

            # Distinct paired UGV FPV approach poses for this specific view v_idx
            ugv_views: Dict[int, Tuple[CameraExtrinsicsIntrinsics, np.ndarray, Path]] = {}
            for t_idx, tx in enumerate(trap_group_centers_x):
                approach_d = 5.4 + 0.55 * v_idx + float(rng.uniform(-0.35, 0.35))
                lat_y = (-0.9 + 0.6 * v_idx) + float(rng.uniform(-0.25, 0.25))
                eye_z = 0.85 + 0.18 * v_idx + float(rng.uniform(-0.08, 0.08))
                ugv_cam = CameraExtrinsicsIntrinsics(
                    pos_xyz=(tx - approach_d, lat_y, eye_z),
                    lookat_xyz=(tx + float(rng.uniform(-0.3, 0.3)), float(rng.uniform(-0.2, 0.2)), 0.15),
                    up_xyz=(0.0, 0.0, 1.0),
                    width=w_img,
                    height=h_img,
                    hfov_deg=86.0,
                )
                ugv_rgb = _render_mujoco_camera_rgb(model, data, renderer, cam_id, ugv_cam)
                ugv_path = run_dir / f"ugv_v{v_idx:02d}_trap{t_idx + 1}_rgb.png"
                Image.fromarray(ugv_rgb).save(ugv_path)
                ugv_views[t_idx] = (ugv_cam, ugv_rgb, ugv_path)

            for anc in anchors:
                zone = zone_by_id[anc.zone_id]
                t_idx = 0 if "trap1" in anc.zone_id else (1 if "trap2" in anc.zone_id else 2)
                ugv_cam, ugv_rgb, ugv_path = ugv_views[t_idx]

                u_uav, v_uav, _d1, vis_uav = project_world_point_to_image(anc.anchor_xyz, uav_cam)
                u_ugv, v_ugv, _d2, vis_ugv = project_world_point_to_image(anc.anchor_xyz, ugv_cam)
                if not (vis_uav and vis_ugv):
                    continue

                view_angle = compute_view_angle_deg(uav_cam.pos_xyz, ugv_cam.pos_xyz, anc.anchor_xyz)
                # Keep generated extreme angles strictly within Gate 2's [0, 120.0] deg envelope
                if view_angle >= 120.0:
                    continue
                hazard = 1 if (anc.latent_class == "hazard" or zone.is_hazardous_for_heavy_wheeled) else 0
                slip_risk = float(ZONE_SLIP_RISK_BY_ID[anc.zone_id])
                phys_vec = np.array(
                    [
                        float(anc.surface_mu),
                        float(zone.bending_stiffness_n_per_m),  # RAW N/m
                        float(zone.moisture_fraction),
                        slip_risk,
                    ],
                    dtype=np.float32,
                )
                phys_mask = np.array([True, True, True, True], dtype=bool)

                # Extract equal-FOV (96x96) real sensor patches around projected anchor UVs
                uav_lwir_patch_u16 = _crop_patch_rgb(uav_lwir, (u_uav, v_uav), patch_extract_hw)
                uav_lwir_patch_3ch = _lwir_16bit_to_3ch_radiometric_uint8(uav_lwir_patch_u16)
                ugv_rgb_patch = _crop_patch_rgb(ugv_rgb, (u_ugv, v_ugv), patch_extract_hw)
                aerial_roi_crop = _crop_patch_rgb(uav_rgb, (u_uav, v_uav), crop_hw)

                pair_id = f"{run_cfg.site_id}__{run_cfg.run_id}__v{v_idx:02d}__{anc.anchor_id}"
                anc_true = np.array(anc.anchor_xyz, dtype=np.float32)
                # Realistic small GPS/VIO localization jitter around true 3D anchor
                uav_anc = anc_true + rng.normal(0.0, 0.25, size=3).astype(np.float32)
                ugv_anc = anc_true + rng.normal(0.0, 0.15, size=3).astype(np.float32)

                # Paired sender (uav_lwir) and receiver (ugv_rgb) rows
                split_patches_uav_rad[run_cfg.split].append(uav_lwir_patch_3ch)
                split_rows[run_cfg.split].append(
                    {
                        "anchor_xyz": uav_anc,
                        "anchor_radius": float(anc.radius_m),
                        "modality": "uav_lwir",
                        "oracle_semantic": str(anc.oracle_semantic),
                        "latent_phys_targets": phys_vec,
                        "latent_phys_mask": phys_mask,
                        "view_angle_deg": float(view_angle),
                        "altitude_m": float(alt_m),
                        "run_id": run_cfg.run_id,
                        "site_id": run_cfg.site_id,
                        "patch_pair_id": pair_id,
                        "sample_id": f"{pair_id}::uav_lwir",
                        "hazard_label": int(hazard),
                        "roi_crop": aerial_roi_crop,
                        "roi_crop_valid": True,
                        "source_frame_path": str(uav_lwir_path),
                        "uav_rgb_path": str(uav_rgb_path),
                        "uav_lwir_path": str(uav_lwir_path),
                        "ugv_fpv_rgb_path": "",
                    }
                )

                split_patches_ugv_rgb[run_cfg.split].append(ugv_rgb_patch)
                split_rows[run_cfg.split].append(
                    {
                        "anchor_xyz": ugv_anc,
                        "anchor_radius": float(anc.radius_m),
                        "modality": "ugv_rgb",
                        "oracle_semantic": str(anc.oracle_semantic),
                        "latent_phys_targets": phys_vec,
                        "latent_phys_mask": phys_mask,
                        "view_angle_deg": float(view_angle),
                        "altitude_m": float(ugv_cam.pos_xyz[2]),
                        "run_id": run_cfg.run_id,
                        "site_id": run_cfg.site_id,
                        "patch_pair_id": pair_id,
                        "sample_id": f"{pair_id}::ugv_rgb",
                        "hazard_label": int(hazard),
                        "roi_crop": np.zeros((crop_hw[0], crop_hw[1], 3), dtype=np.uint8),
                        "roi_crop_valid": False,
                        "source_frame_path": str(ugv_path),
                        "uav_rgb_path": "",
                        "uav_lwir_path": "",
                        "ugv_fpv_rgb_path": str(ugv_path),
                    }
                )

                leakage_audit_samples[run_cfg.split].append(
                    CrossViewPatchSample(
                        sample_id=pair_id,
                        site_id=run_cfg.site_id,
                        run_id=run_cfg.run_id,
                        embodiment_id="sc2i_agv_4wd4ws",
                        frame_idx=v_idx,
                        timestamp_s=float(v_idx) * 0.5,
                        zone_id=anc.zone_id,
                        oracle_semantic=anc.oracle_semantic,
                        anchor_xyz=tuple(float(v) for v in anc.anchor_xyz),
                        anchor_radius_m=float(anc.radius_m),
                        surface_mu=float(anc.surface_mu),
                        thermal_temp_c=float(anc.thermal_temp_c),
                        bending_stiffness=float(zone.bending_stiffness_n_per_m),
                        moisture_fraction=float(zone.moisture_fraction),
                        slip_risk=slip_risk,
                        hazard_label=hazard,
                        altitude_m=float(alt_m),
                        view_angle_deg=float(view_angle),
                        uav_rgb_uv=(u_uav, v_uav),
                        uav_lwir_uv=(u_uav, v_uav),
                        ugv_fpv_uv=(u_ugv, v_ugv),
                        uav_visible=True,
                        ugv_visible=True,
                        uav_lwir_encoding="centikelvin",
                        patch_pair_id=pair_id,
                        uav_rgb_path=uav_rgb_path,
                        uav_lwir_path=uav_lwir_path,
                        ugv_fpv_rgb_path=ugv_path,
                        uav_camera=uav_cam,
                        uav_lwir_camera=uav_cam,
                        ugv_camera=ugv_cam,
                    )
                )

    renderer.close()
    t_render = time.perf_counter() - t_start
    print(
        f"[CacheBuilder] Rendered frames in {t_render:.1f}s: "
        f"train_rows={len(split_rows['train'])} ({len(split_patches_uav_rad['train'])} pairs), "
        f"eval_rows={len(split_rows['eval'])} ({len(split_patches_uav_rad['eval'])} pairs)."
    )

    # Verify strict zero leakage across train/eval via dataset_loader.assert_zero_data_leakage
    leak_audit = assert_zero_data_leakage(
        {"train": leakage_audit_samples["train"], "eval": leakage_audit_samples["eval"]},
        check_run_isolation=True,
        check_site_isolation=True,
        check_source_frame_isolation=True,
    )
    print(f"[CacheBuilder] assert_zero_data_leakage PASS: {leak_audit}")

    # Extract REAL frozen neural features via Astra-PASS FrozenMidLayerExtractor
    # (pretrained local openai-clip-vit-base-patch32 + identical-topology untrained random control)
    t_ext0 = time.perf_counter()
    ext_pretrained = FrozenMidLayerExtractor(
        backbone_name="clip_vit_b32",
        depth_band="mid",
        untrained_random=False,
        device=compute_dev,
    )
    ext_random = FrozenMidLayerExtractor(
        backbone_name="clip_vit_b32",
        depth_band="mid",
        untrained_random=True,
        random_seed=seed + 777,
        device=compute_dev,
    )
    assert type(ext_pretrained.model) is type(ext_random.model), "Random control must share identical topology"

    packed_splits: Dict[str, Dict[str, Any]] = {}
    diagnostics: Dict[str, Any] = {
        "backbone_pretrained_source": ext_pretrained.backend_source,
        "backbone_random_source": ext_random.backend_source,
        "depth_indices": dict(ext_pretrained.depth_indices),
        "depth_fractions_actual": dict(ext_pretrained.depth_fractions_actual),
    }

    for sp in ("train", "eval"):
        uav_pre = _extract_batched_features(ext_pretrained, split_patches_uav_rad[sp])
        ugv_pre = _extract_batched_features(ext_pretrained, split_patches_ugv_rgb[sp])
        uav_rnd = _extract_batched_features(ext_random, split_patches_uav_rad[sp])
        ugv_rnd = _extract_batched_features(ext_random, split_patches_ugv_rgb[sp])

        # Interleave back in exact [uav_lwir_0, ugv_rgb_0, uav_lwir_1, ugv_rgb_1, ...] row order
        n_pairs = len(split_patches_uav_rad[sp])
        feat_dim = uav_pre["mid"].shape[1]

        def interleave(a: np.ndarray, b: np.ndarray) -> np.ndarray:
            out = np.empty((2 * n_pairs, feat_dim), dtype=np.float32)
            out[0::2] = a
            out[1::2] = b
            return out

        mid_feats = interleave(uav_pre["mid"], ugv_pre["mid"])
        sh_feats = interleave(uav_pre["shallow"], ugv_pre["shallow"])
        rnd_feats = interleave(uav_rnd["mid"], ugv_rnd["mid"])

        for tag, arr in (("mid", mid_feats), ("shallow", sh_feats), ("random", rnd_feats)):
            assert np.all(np.isfinite(arr)), f"Non-finite features in {tag}_{sp}"
            diagnostics[f"{tag}_{sp}_shape"] = list(arr.shape)
            diagnostics[f"{tag}_{sp}_l2_norm_mean"] = round(float(np.linalg.norm(arr, axis=-1).mean()), 4)
            diagnostics[f"{tag}_{sp}_erank"] = round(_compute_effective_rank(arr), 2)

        packed_splits[f"mid_{sp}"] = _pack_split_dict(split_rows[sp], mid_feats, include_crops=True)
        packed_splits[f"shallow_{sp}"] = _pack_split_dict(split_rows[sp], sh_feats, include_crops=False)
        packed_splits[f"random_{sp}"] = _pack_split_dict(split_rows[sp], rnd_feats, include_crops=False)

    ext_pretrained.close()
    ext_random.close()
    t_ext = time.perf_counter() - t_ext0

    feat_dim_final = int(packed_splits["mid_train"]["region_feat"].shape[1])
    modality_dims = {"uav_lwir": feat_dim_final, "ugv_rgb": feat_dim_final}

    # Validate & persist through run_phase1_gates' official cache bundler/validator
    from scripts.u_physreuse.run_phase1_gates import (
        _is_go_eligible_bundle,
        _load_cache_bundle,
        build_phase1_cache_bundle,
        save_cache_bundle,
    )

    bundle = build_phase1_cache_bundle(
        mid_train=packed_splits["mid_train"],
        mid_eval=packed_splits["mid_eval"],
        shallow_train=packed_splits["shallow_train"],
        shallow_eval=packed_splits["shallow_eval"],
        random_train=packed_splits["random_train"],
        random_eval=packed_splits["random_eval"],
        modality_dims=modality_dims,
        data_provenance="mujoco332_osmesa_multiview_rgb_lwir_clip_vit_b32_v1",
        independent_sensor_observations=True,
        is_synthetic=False,
        sensor_domain="sim_rendered_sensor",
        is_real_world_field_data=False,
        crop_size_hw=crop_hw,
        sender_modality="uav_lwir",
    )
    save_cache_bundle(bundle, cache_path)

    cache_bytes = cache_path.stat().st_size
    if cache_bytes > MAX_CACHE_BYTES:
        raise RuntimeError(f"Cache file {cache_path} exceeds 2 GiB cap ({cache_bytes} bytes)")

    # Round-trip reload verification via run_phase1_gates._load_cache_bundle + _is_go_eligible_bundle
    reloaded = _load_cache_bundle(cache_path, sender_modality="uav_lwir")
    go_eligible, go_reason = _is_go_eligible_bundle(reloaded, from_cache_path=True)
    if not go_eligible:
        raise RuntimeError(f"Saved cache failed GO eligibility check: {go_reason}")

    # Bucket coverage stats on eval sender rows matching Gate 2's exact predicates
    ev_b = reloaded["mid_eval"]
    ev_uav = ev_b.modality == "uav_lwir"
    ev_ugv = ev_b.modality == "ugv_rgb"
    ev_angles = ev_b.view_angle_deg[ev_uav]
    ev_alts = ev_b.altitude_m[ev_uav]
    angle_buckets = {
        "0-30": int(np.sum((ev_angles >= 0.0) & (ev_angles < 30.0))),
        "30-60": int(np.sum((ev_angles >= 30.0) & (ev_angles < 60.0))),
        "60-90": int(np.sum((ev_angles >= 60.0) & (ev_angles < 90.0))),
        "90-120": int(np.sum((ev_angles >= 90.0) & (ev_angles < 120.01))),
    }
    out_of_range_angles = int(np.sum((ev_angles < 0.0) | (ev_angles >= 120.01)))
    if out_of_range_angles > 0:
        raise RuntimeError(f"Found {out_of_range_angles} eval view angles outside Gate 2 [0, 120] deg range.")
    alt_buckets = {f"{int(a)}m": int(np.sum(np.isclose(ev_alts, a, atol=1.0))) for a in ALTITUDE_BUCKETS_M}
    # Verify distinct UGV gallery descriptors (no duplicate receiver crops)
    ugv_eval_feats = ev_b.region_feat[ev_ugv]
    unique_ugv_gallery = int(len({row.tobytes() for row in ugv_eval_feats}))

    summary = {
        "cache_path": str(cache_path),
        "frames_dir": str(frames_root),
        "cache_size_mb": round(cache_bytes / (1024.0 ** 2), 2),
        "render_seconds": round(t_render, 2),
        "extract_seconds": round(t_ext, 2),
        "total_seconds": round(time.perf_counter() - t_start, 2),
        "go_eligible": bool(go_eligible),
        "go_reason": go_reason,
        "train_rows": int(reloaded["mid_train"].num_samples),
        "eval_rows": int(reloaded["mid_eval"].num_samples),
        "eval_unique_ugv_gallery_descriptors": unique_ugv_gallery,
        "roi_crop_hw": list(crop_hw),
        "patch_extract_hw": list(patch_extract_hw),
        "modality_dims": modality_dims,
        "eval_angle_buckets": angle_buckets,
        "eval_altitude_buckets": alt_buckets,
        "leakage_audit": leak_audit,
        "diagnostics": diagnostics,
    }
    meta_path = cache_path.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build real independent-sensor Phase 1 multi-view feature cache.")
    parser.add_argument("--scene-json", type=Path, default=DEFAULT_SCENE_JSON)
    parser.add_argument("--mjcf-xml", type=Path, default=DEFAULT_MJCF_XML)
    parser.add_argument("--frames-dir", type=Path, default=DEFAULT_FRAMES_DIR)
    parser.add_argument("--out-cache", type=Path, default=DEFAULT_OUT_CACHE)
    parser.add_argument("--train-sites", type=int, default=4)
    parser.add_argument("--eval-sites", type=int, default=2)
    parser.add_argument("--runs-per-site", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    build_real_sensor_cache(
        scene_json=args.scene_json,
        mjcf_xml=args.mjcf_xml,
        frames_dir=args.frames_dir,
        out_cache=args.out_cache,
        num_train_sites=args.train_sites,
        num_eval_sites=args.eval_sites,
        runs_per_site=args.runs_per_site,
        seed=args.seed,
        device=args.device,
    )


if __name__ == "__main__":
    main()
