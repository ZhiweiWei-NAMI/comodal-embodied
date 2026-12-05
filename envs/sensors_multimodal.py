"""Multimodal sensor synthesis, occlusion checking, and weather degradation models.

Implements:
1. Zenmuse H30T Thermal AOV post-processing (Gaussian thermal diffusion blur,
   fixed-pattern noise, random NETD noise, wet-surface evaporative cooling).
2. SC2I 77GHz 4D Imaging Radar fog/rain-penetrating sparse point cloud generator
   (range, azimuth, elevation, radial Doppler v_r, equivalent RCS dB).
3. Ground vs Aerial Line-of-Sight (LOS) & Static/Dynamic NLOS Occlusion raycaster
   proving physical blind spots for ground vehicles (0.35-1.65 m eye height) vs
   unobstructed M350 aerial nadir observation (12-20 m altitude).
4. Volumetric fog optical attenuation (Beer-Lambert transmittance exp(-beta * d))
   and LiDAR range attenuation under Clear / Light Fog / Dense Fog / Rain.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter


@dataclass
class AABBObstacle:
    name: str
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    z_min: float
    z_max: float
    vel_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    rcs_dbsm: float = 8.0
    temp_c: float = 24.0
    is_dynamic: bool = False


def ray_aabb_intersect(
    origin: np.ndarray,
    direction: np.ndarray,
    max_dist: float,
    box: AABBObstacle,
) -> Optional[float]:
    """Slab method ray-AABB intersection; returns hit distance in (1e-4, max_dist) or None."""
    bmin = np.array([box.x_min, box.y_min, box.z_min], dtype=np.float64)
    bmax = np.array([box.x_max, box.y_max, box.z_max], dtype=np.float64)
    tmin = 0.0
    tmax = max_dist
    for axis in range(3):
        d = direction[axis]
        if abs(d) < 1e-9:
            if origin[axis] < bmin[axis] or origin[axis] > bmax[axis]:
                return None
        else:
            inv_d = 1.0 / d
            t1 = (bmin[axis] - origin[axis]) * inv_d
            t2 = (bmax[axis] - origin[axis]) * inv_d
            if t1 > t2:
                t1, t2 = t2, t1
            tmin = max(tmin, t1)
            tmax = min(tmax, t2)
            if tmin > tmax:
                return None
    t_hit = tmin if tmin > 1e-4 else tmax
    if 1e-4 < t_hit < max_dist:
        return float(t_hit)
    return None


def compute_visibility_occlusion_ratio(
    sensor_pos: np.ndarray,
    target_box_xy: Tuple[float, float, float, float],
    target_z: float,
    obstacles: List[AABBObstacle],
    grid_n: int = 9,
) -> Dict[str, float]:
    """Compute fraction of sample points on a target patch occluded from `sensor_pos`."""
    xs = np.linspace(target_box_xy[0], target_box_xy[1], grid_n)
    ys = np.linspace(target_box_xy[2], target_box_xy[3], grid_n)
    total = 0
    occluded = 0
    grazing_angles_deg = []

    for x in xs:
        for y in ys:
            target = np.array([x, y, target_z], dtype=np.float64)
            vec = target - sensor_pos
            dist = float(np.linalg.norm(vec))
            if dist < 1e-6:
                continue
            direction = vec / dist
            horiz = math.hypot(vec[0], vec[1])
            grazing = math.degrees(math.atan2(abs(sensor_pos[2] - target_z), max(horiz, 1e-6)))
            grazing_angles_deg.append(grazing)
            total += 1
            hit = False
            for obs in obstacles:
                t_hit = ray_aabb_intersect(sensor_pos, direction, dist - 1e-3, obs)
                if t_hit is not None:
                    hit = True
                    break
            if hit:
                occluded += 1

    ratio = occluded / max(total, 1)
    return {
        "occlusion_ratio": float(ratio),
        "visible_ratio": float(1.0 - ratio),
        "mean_grazing_deg": float(np.mean(grazing_angles_deg)) if grazing_angles_deg else 0.0,
        "samples_total": int(total),
        "samples_occluded": int(occluded),
    }


def apply_thermal_aov_postproc(
    temp_map_c: np.ndarray,
    blur_sigma_px: float = 1.2,
    fpn_std_c: float = 0.08,
    netd_std_c: float = 0.05,
    fog_visibility_m: float = 150.0,
    sensor_range_m: float = 15.0,
    rng: Optional[np.random.Generator] = None,
    fpn_seed: int = 42,
) -> np.ndarray:
    """Convert clean radiance/temperature AOV into realistic Zenmuse H30T LWIR thermal frame.

    LWIR (8-14 um) suffers ~10x less extinction in fog than visible light.
    """
    rng = rng or np.random.default_rng(123)
    fpn_rng = np.random.default_rng(fpn_seed)

    # LWIR mild atmospheric transmittance in fog
    beta_vis = 3.912 / max(fog_visibility_m, 1.0)
    beta_lwir = 0.12 * beta_vis
    trans = math.exp(-beta_lwir * sensor_range_m)
    ambient = float(np.median(temp_map_c))
    attenuated = trans * temp_map_c + (1.0 - trans) * ambient

    blurred = gaussian_filter(attenuated, sigma=blur_sigma_px)
    col_fpn = fpn_rng.normal(0.0, fpn_std_c, size=(1, blurred.shape[1]))
    netd = rng.normal(0.0, netd_std_c, size=blurred.shape)
    return (blurred + col_fpn + netd).astype(np.float32)


def apply_optical_fog_and_rain(
    rgb_u8: np.ndarray,
    depth_m: np.ndarray,
    fog_visibility_m: float = 150.0,
    rain_rate_mm_hr: float = 0.0,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Apply Beer-Lambert Koschmieder fog scattering + subtle rain streaks to RGB image."""
    img = rgb_u8.astype(np.float32) / 255.0
    beta = 3.912 / max(fog_visibility_m, 1.0)
    trans = np.exp(-beta * np.clip(depth_m, 0.0, 200.0))[..., None]
    airlight = np.array([0.82, 0.85, 0.88], dtype=np.float32)
    fogged = img * trans + airlight * (1.0 - trans)

    if rain_rate_mm_hr > 0.5:
        rng = rng or np.random.default_rng(7)
        h, w = img.shape[:2]
        n_streaks = int(min(1800, rain_rate_mm_hr * 45))
        for _ in range(n_streaks):
            x0 = int(rng.integers(0, w))
            y0 = int(rng.integers(0, max(1, h - 18)))
            length = int(rng.integers(8, 22))
            for k in range(length):
                yy = y0 + k
                xx = min(w - 1, x0 + k // 5)
                if yy < h:
                    fogged[yy, xx] = np.clip(fogged[yy, xx] * 0.82 + 0.18, 0.0, 1.0)

    return np.clip(fogged * 255.0, 0, 255).astype(np.uint8)


def _sample_obstacle_exposed_scatterers(
    obs: AABBObstacle,
    sensor_pos: np.ndarray,
    n_scat: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample radar scatterers strictly on exterior AABB faces whose outward normal
    strictly faces `sensor_pos` (preventing both interior sampling and self-occlusion)."""
    visible_faces: List[Tuple[str, float]] = []
    if sensor_pos[0] < obs.x_min:
        visible_faces.append(("x", obs.x_min))
    elif sensor_pos[0] > obs.x_max:
        visible_faces.append(("x", obs.x_max))

    if sensor_pos[1] < obs.y_min:
        visible_faces.append(("y", obs.y_min))
    elif sensor_pos[1] > obs.y_max:
        visible_faces.append(("y", obs.y_max))

    if sensor_pos[2] > obs.z_max:
        visible_faces.append(("z", obs.z_max))
    elif sensor_pos[2] < obs.z_min and obs.z_min > 0.05:
        visible_faces.append(("z", obs.z_min))

    if not visible_faces:
        return np.zeros((0, 3), dtype=np.float64)

    z_lo = min(max(0.05, obs.z_min), obs.z_max)
    pts = []
    for k in range(n_scat):
        axis, coord = visible_faces[k % len(visible_faces)]
        if axis == "x":
            x = float(coord)
            y = float(rng.uniform(obs.y_min, obs.y_max))
            z = float(rng.uniform(z_lo, obs.z_max))
        elif axis == "y":
            x = float(rng.uniform(obs.x_min, obs.x_max))
            y = float(coord)
            z = float(rng.uniform(z_lo, obs.z_max))
        else:
            x = float(rng.uniform(obs.x_min, obs.x_max))
            y = float(rng.uniform(obs.y_min, obs.y_max))
            z = float(coord)
        pts.append((x, y, z))
    return np.asarray(pts, dtype=np.float64)


def simulate_4d_radar_pointcloud(
    sensor_pos: np.ndarray,
    sensor_yaw_rad: float,
    obstacles: List[AABBObstacle],
    fog_visibility_m: float = 150.0,
    rain_rate_mm_hr: float = 0.0,
    max_range_m: float = 40.0,
    azimuth_fov_deg: float = 120.0,
    range_noise_std_m: float = 0.08,
    doppler_noise_std_mps: float = 0.05,
    rng: Optional[np.random.Generator] = None,
) -> Dict[str, np.ndarray]:
    """Synthesize SC2I 77GHz 4D Imaging Radar sparse detections (x, y, z, vr, rcs_db).

    Enforces:
      - Surface-only scatterer sampling on sensor-facing exterior faces
      - Ray-AABB inter-object line-of-sight occlusion against all foreground obstacles
      - Weather-dependent independent RNG seed when `rng` is omitted so Clear vs Fog
        comparisons are never tautological same-seed copies
      - Physical ITU-R P.838 / P.840 77 GHz rain & fog specific attenuation + rain clutter noise
    """
    if rng is None:
        seed_auto = 1009 + int(round(fog_visibility_m * 13.0)) + int(round(rain_rate_mm_hr * 37.0))
        rng = np.random.default_rng(seed_auto)

    half_fov = math.radians(azimuth_fov_deg * 0.5)
    c_y, s_y = math.cos(-sensor_yaw_rad), math.sin(-sensor_yaw_rad)

    pts_xyz = []
    pts_vr = []
    pts_rcs = []

    # ITU-R 77 GHz specific attenuation (dB/m): fog liquid water + Marshall-Palmer rain
    fog_lwc_gm3 = 0.0 if fog_visibility_m > 80.0 else (0.35 * (10.0 / max(fog_visibility_m, 2.0)) ** 1.1)
    gamma_fog_db_m = 0.0032 * fog_lwc_gm3
    gamma_rain_db_m = 0.00095 * (max(rain_rate_mm_hr, 0.0) ** 0.78)
    mmwave_atten_db_per_m = gamma_fog_db_m + gamma_rain_db_m
    noise_floor_shift_db = 0.12 * max(rain_rate_mm_hr, 0.0) + (1.2 if fog_visibility_m < 15.0 else 0.0)
    det_thresh_db = -14.0 + noise_floor_shift_db

    for obs_idx, obs in enumerate(obstacles):
        n_scat = 22 if obs.is_dynamic else 16
        surf_pts = _sample_obstacle_exposed_scatterers(obs, sensor_pos, n_scat, rng)
        vel = np.array(obs.vel_xyz, dtype=np.float64)

        for pt_surf in surf_pts:
            rel = pt_surf - sensor_pos
            rng_m = float(np.linalg.norm(rel))
            if rng_m < 0.4 or rng_m > max_range_m:
                continue
            rx = c_y * rel[0] - s_y * rel[1]
            ry = s_y * rel[0] + c_y * rel[1]
            az = math.atan2(ry, rx)
            if abs(az) > half_fov:
                continue
            el = math.atan2(rel[2], math.hypot(rx, ry))
            if abs(el) > math.radians(15.0):
                continue

            u = rel / rng_m
            # Inter-object LOS occlusion check against all other obstacles
            blocked = False
            for other_idx, other in enumerate(obstacles):
                if other_idx == obs_idx:
                    continue
                t_blk = ray_aabb_intersect(sensor_pos, u, rng_m - 0.03, other)
                if t_blk is not None:
                    blocked = True
                    break
            if blocked:
                continue

            vr_true = float(np.dot(vel, u))
            rng_meas = rng_m + float(rng.normal(0.0, range_noise_std_m))
            vr_meas = vr_true + float(rng.normal(0.0, doppler_noise_std_mps))
            # Two-way path loss delta + Swerling-I scintillation
            rcs_meas = obs.rcs_dbsm - 2.0 * mmwave_atten_db_per_m * rng_m + float(rng.normal(0.0, 2.2))

            if rcs_meas > det_thresh_db:
                meas_pos = sensor_pos + u * rng_meas
                pts_xyz.append(meas_pos)
                pts_vr.append(vr_meas)
                pts_rcs.append(rcs_meas)

    if not pts_xyz:
        return {
            "xyz": np.zeros((0, 3), dtype=np.float32),
            "doppler_vr": np.zeros((0,), dtype=np.float32),
            "rcs_db": np.zeros((0,), dtype=np.float32),
        }

    return {
        "xyz": np.asarray(pts_xyz, dtype=np.float32),
        "doppler_vr": np.asarray(pts_vr, dtype=np.float32),
        "rcs_db": np.asarray(pts_rcs, dtype=np.float32),
    }


def simulate_lidar_topdown_scan(
    sensor_pos: np.ndarray,
    obstacles: List[AABBObstacle],
    fog_visibility_m: float = 150.0,
    is_aerial: bool = True,
    n_rays_az: int = 180,
    n_rays_el: int = 16,
    max_range_m: float = 45.0,
    rng: Optional[np.random.Generator] = None,
) -> Dict[str, np.ndarray]:
    """Ray-cast LiDAR scan with atmospheric fog dropout modeling."""
    rng = rng or np.random.default_rng(77)
    beta_lidar = 3.1 / max(fog_visibility_m, 1.0)
    az_grid = np.linspace(-math.pi, math.pi, n_rays_az, endpoint=False)
    if is_aerial:
        el_grid = np.linspace(math.radians(-82.0), math.radians(-22.0), n_rays_el)
    else:
        el_grid = np.linspace(math.radians(-12.0), math.radians(15.0), n_rays_el)

    hits_xyz = []
    hits_intensity = []
    for az in az_grid:
        ca, sa = math.cos(az), math.sin(az)
        for el in el_grid:
            ce, se = math.cos(el), math.sin(el)
            d = np.array([ce * ca, ce * sa, se], dtype=np.float64)
            best_t = max_range_m
            hit_any = False

            # Ground plane z=0 intersection
            if d[2] < -1e-4:
                t_gnd = -sensor_pos[2] / d[2]
                if 0.3 < t_gnd < best_t:
                    best_t = t_gnd
                    hit_any = True

            for obs in obstacles:
                t_o = ray_aabb_intersect(sensor_pos, d, best_t, obs)
                if t_o is not None and t_o < best_t:
                    best_t = t_o
                    hit_any = True

            if not hit_any:
                continue

            # Atmospheric two-way attenuation probability in fog
            return_prob = math.exp(-0.65 * beta_lidar * best_t)
            if rng.random() > return_prob:
                # Occasional false backscatter clutter near sensor in dense fog
                fog_clutter_hi = min(fog_visibility_m * 0.7, 8.0, best_t)
                if fog_visibility_m < 18.0 and fog_clutter_hi > 1.0 and rng.random() < 0.08:
                    t_fog = float(rng.uniform(1.0, fog_clutter_hi))
                    hits_xyz.append(sensor_pos + d * t_fog)
                    hits_intensity.append(0.15)
                continue

            pt = sensor_pos + d * best_t
            hits_xyz.append(pt)
            hits_intensity.append(float(np.clip(return_prob, 0.1, 1.0)))

    if not hits_xyz:
        return {"xyz": np.zeros((0, 3), dtype=np.float32), "intensity": np.zeros((0,), dtype=np.float32)}
    return {
        "xyz": np.asarray(hits_xyz, dtype=np.float32),
        "intensity": np.asarray(hits_intensity, dtype=np.float32),
    }
