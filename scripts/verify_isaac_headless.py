#!/usr/bin/env python3
"""Phase 2 (realistic_v1) Isaac Sim 4.5.0 Full-RTX Headless Verification & PhysX Calibration.

Runs inside `docker/run_isaac.sh` ONLY when GPU free VRAM >= 4096 MiB (maintaining
>= 1024 MiB runtime reserve):
  - Full RTX raytracing enabled (AA/TAA, Ambient Occlusion, Indirect Diffuse GI,
    Reflections, Sampled Direct Lighting, ACES tone mapping, `rt_subframes=14`).
  - Builds the realistic multi-material 30x18 m arena (`envs/isaac_scene_builder.py`)
    with Poly Haven CC0 2K PBR textures and 4K HDRI skies (`noon_grass_4k.hdr`,
    `kloofendal_48d_partly_cloudy_4k.hdr`, `approaching_storm_4k.hdr`).
  - Places ALL 4 real 3D robot embodiments in natural grounded poses (`min_z = 0.000 m`):
      1. Unitree Go2 (`assets/robots/go2/go2.usd`)
      2. Tiangong 2.0 (`tienkung2_lite.usd`, tuned satin aluminum/carbon shaders)
      3. SC2I 4WD4WS AGV #1 & #2 (`build_sc2i_agv_usd`)
      4. DJI Matrice 350 RTK + Zenmuse H30T (`build_m350_drone_usd`)
  - Renders grounded photorealistic views (ZERO 2D PIL rain streaks, ZERO whiteout fog,
    ZERO Visual Metamerism uniform-appearance hacks):
      `overview_3q_robots.png`, `closeup_robots.png`, `aerial_rgb_clear.png`,
      `ego_rgb_clear.png`, `aerial_rgb_rain_wet.png`, `ego_rgb_rain_wet.png`,
      `aerial_rgb_fog.png`, `ego_rgb_fog.png`, `wind_microburst_t0/t1/t2.png`,
      and LWIR `aerial_thermal_{clear,fog,rain_wet}.npy` (`640x512`).
  - Computes real Aerial Multi-Material Visual Distinguishability directly on RTX pixels
    across 5 distinct terrain zones (`dry_asphalt`, `wet_stone`, `mud_soil`,
    `grass_verge`, `indoor_concrete`).
  - Steps PhysX 500 Hz (`dt=0.002 s`) on elevated `CalibPanel_A` (`c_A=3200`) and
    `CalibPanel_B` (`c_B=12800`) under `0 -> 400 N` load + release.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

t_boot_start = time.perf_counter()

NAS_USER_ROOT = Path("/mnt/nas/zhiweiw").resolve()
EPISODES_ROOT = (NAS_USER_ROOT / "data" / "episodes").resolve()
PROJECT_ROOT = (NAS_USER_ROOT / "projects" / "embodied_sim").resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

GO2_USD_PATH = PROJECT_ROOT / "assets" / "robots" / "go2" / "go2.usd"
TIENKUNG_USD_PATH = Path(
    "/mnt/nas/zhiweiw/envs/tienkung_lab/legged_lab/assets/tienkung2_lite/usd/tienkung2_lite.usd"
)

# Exact nadir camera parameters (shared by render + aerial ROI projection)
AERIAL_CAM_EYE = (11.5, 0.0, 21.5)
AERIAL_CAM_RES = (1280, 720)
AERIAL_CAM_FOCAL_MM = 24.0
AERIAL_CAM_HAPERT_MM = 36.0
AERIAL_CAM_VAPERT_MM = 20.25  # exact 16:9 matching 1280x720

# Unobstructed world-XY sampling ROIs for the 5 distinct terrain zones (strictly clear of verge boulders/props)
AERIAL_TERRAIN_ROIS_XY: Dict[str, Tuple[float, float, float, float]] = {
    "dry_asphalt": (0.8, 3.6, 2.8, 5.4),
    "wet_stone": (6.2, 7.8, -3.8, -0.4),
    "mud_soil": (12.4, 15.6, -1.6, 1.6),
    "grass_verge": (1.2, 8.8, -8.5, -7.2),
    "indoor_concrete": (20.8, 25.4, -5.8, -1.8),
}


def _resolve_safe_out_dir(raw_path: str) -> Path:
    """Strictly restrict `ISAAC_VERIFY_OUT` to `/mnt/nas/zhiweiw/data/episodes/<run_id>/isaac_rtx`."""
    cur = Path(raw_path)
    if cur.is_symlink():
        raise ValueError(f"ISAAC_VERIFY_OUT must not be a symlink: '{cur}'")
    for part in [cur, *cur.parents]:
        if part == NAS_USER_ROOT:
            break
        if part.is_symlink():
            raise ValueError(f"ISAAC_VERIFY_OUT contains symlink component: '{part}'")
    resolved = cur.resolve()
    if resolved != NAS_USER_ROOT and NAS_USER_ROOT not in resolved.parents:
        raise ValueError(
            f"ISAAC_VERIFY_OUT='{raw_path}' resolves to '{resolved}' outside '{NAS_USER_ROOT}'."
        )
    if (
        resolved.name != "isaac_rtx"
        or resolved.parent.parent != EPISODES_ROOT
        or not re.fullmatch(r"[A-Za-z0-9_-]+", resolved.parent.name)
    ):
        raise ValueError(
            f"ISAAC_VERIFY_OUT='{raw_path}' (resolved '{resolved}') must strictly match "
            f"'{EPISODES_ROOT}/<run_id>/isaac_rtx' with run_id matching ^[A-Za-z0-9_-]+$."
        )
    return resolved


OUT_DIR = _resolve_safe_out_dir(
    os.environ.get("ISAAC_VERIFY_OUT", "/mnt/nas/zhiweiw/data/episodes/realistic_v1/isaac_rtx")
)


def query_gpu_mem_mib() -> dict:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.used,memory.free,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=10,
        ).strip()
        rows = []
        for line in out.splitlines():
            if not line.strip():
                continue
            parts = [int(p.strip()) for p in line.split(",")]
            rows.append({"index": parts[0], "used_mib": parts[1], "free_mib": parts[2], "total_mib": parts[3]})
        return {"gpus": rows}
    except Exception as exc:
        return {"error": str(exc)}


def enforce_pre_init_vram_guardrail(min_free_mib: int = 4096) -> dict:
    info = query_gpu_mem_mib()
    gpus = info.get("gpus")
    if not gpus:
        print(f"[ERROR] Pre-init GPU VRAM check failed (unverifiable nvidia-smi: {info}). Aborting.", file=sys.stderr)
        sys.exit(2)
    target = gpus[0]
    if int(target["free_mib"]) < min_free_mib:
        print(
            f"[ERROR] Pre-init GPU {target['index']} free VRAM is {target['free_mib']} MiB "
            f"(< {min_free_mib} MiB guardrail). Aborting before SimulationApp.",
            file=sys.stderr,
        )
        sys.exit(2)
    return info


def query_host_ram_and_cache() -> dict:
    rss_mb = 0.0
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    rss_mb = float(line.split()[1]) / 1024.0
    except Exception:
        pass
    cache_mb = 0.0
    try:
        out = subprocess.check_output(["du", "-sm", "/tmp/zhiweiw_ov_cache"], text=True, timeout=10).split()[0]
        cache_mb = float(out)
    except Exception:
        pass
    return {"process_rss_mb": round(rss_mb, 1), "tmp_ov_cache_mb": round(cache_mb, 1)}


def save_rgb_png(rgba: "np.ndarray", path: Path, target_size_wh: Tuple[int, int] | None = None) -> None:
    from PIL import Image

    arr = rgba[:, :, :3]
    if arr.dtype != "uint8":
        arr = (arr.clip(0.0, 1.0) * 255.0).astype("uint8")
    im = Image.fromarray(arr)
    if target_size_wh is not None and im.size != target_size_wh:
        im = im.resize(target_size_wh, Image.LANCZOS)
    im.save(path)


def _srgb_to_lab(rgb_u8: "np.ndarray") -> "np.ndarray":
    """Convert uint8 sRGB pixels (..., 3) to CIE L*a*b* (D65) in pure NumPy."""
    import numpy as np

    srgb = rgb_u8.astype(np.float64) / 255.0
    lin = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    m = np.array(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ],
        dtype=np.float64,
    )
    xyz = np.tensordot(lin, m.T, axes=1)
    ref = np.array([0.95047, 1.00000, 1.08883], dtype=np.float64)
    xyz_n = xyz / ref
    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0
    f = np.where(xyz_n > eps, np.cbrt(np.maximum(xyz_n, 0.0)), (kappa * xyz_n + 16.0) / 116.0)
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def world_xy_to_aerial_px(
    x_min: float, x_max: float, y_min: float, y_max: float
) -> Tuple[int, int, int, int]:
    """Project world ground-plane box `[x_min, x_max] x [y_min, y_max]` to nadir pixel box."""
    w, h = AERIAL_CAM_RES
    cx, cy, alt = AERIAL_CAM_EYE
    fx = w * (AERIAL_CAM_FOCAL_MM / AERIAL_CAM_HAPERT_MM)
    fy = h * (AERIAL_CAM_FOCAL_MM / AERIAL_CAM_VAPERT_MM)
    u0 = int(round(w * 0.5 + (x_min - cx) * fx / alt))
    u1 = int(round(w * 0.5 + (x_max - cx) * fx / alt))
    v0 = int(round(h * 0.5 - (y_max - cy) * fy / alt))
    v1 = int(round(h * 0.5 - (y_min - cy) * fy / alt))
    u0, u1 = max(0, min(w - 1, min(u0, u1))), max(1, min(w, max(u0, u1)))
    v0, v1 = max(0, min(h - 1, min(v0, v1))), max(1, min(h, max(v0, v1)))
    return u0, u1, v0, v1


def compute_aerial_multimaterial_metrics(rgb_aerial_u8: "np.ndarray") -> Dict[str, object]:
    """Compute real Aerial Multi-Material Visual Distinguishability directly from RTX pixels."""
    import numpy as np

    per_material: Dict[str, Dict[str, object]] = {}
    lab_means: Dict[str, np.ndarray] = {}
    rgb_means: Dict[str, np.ndarray] = {}
    block_feats: List[np.ndarray] = []
    block_labels: List[int] = []

    mat_names = list(AERIAL_TERRAIN_ROIS_XY.keys())
    for cls_idx, mname in enumerate(mat_names):
        x0, x1, y0, y1 = AERIAL_TERRAIN_ROIS_XY[mname]
        u0, u1, v0, v1 = world_xy_to_aerial_px(x0, x1, y0, y1)
        patch = rgb_aerial_u8[v0:v1, u0:u1, :3]
        if patch.size == 0 or patch.shape[0] < 8 or patch.shape[1] < 8:
            raise RuntimeError(f"Degenerate aerial ROI for '{mname}': px=({u0},{u1},{v0},{v1})")
        lab_patch = _srgb_to_lab(patch)
        gray = (
            0.2126 * patch[..., 0].astype(np.float64)
            + 0.7152 * patch[..., 1].astype(np.float64)
            + 0.0722 * patch[..., 2].astype(np.float64)
        )
        gx = np.diff(gray, axis=1)
        gy = np.diff(gray, axis=0)
        grad_rms = float(math.sqrt(0.5 * (float(np.mean(gx * gx)) + float(np.mean(gy * gy)))))
        mean_rgb = np.mean(patch.astype(np.float64), axis=(0, 1))
        std_rgb = np.std(patch.astype(np.float64), axis=(0, 1))
        mean_lab = np.mean(lab_patch, axis=(0, 1))
        lab_means[mname] = mean_lab
        rgb_means[mname] = mean_rgb

        per_material[mname] = {
            "world_xy": [x0, x1, y0, y1],
            "pixel_uv_box": [u0, u1, v0, v1],
            "pixel_count": int(patch.shape[0] * patch.shape[1]),
            "mean_rgb": [round(float(c), 2) for c in mean_rgb],
            "std_rgb": [round(float(c), 2) for c in std_rgb],
            "mean_lab": [round(float(c), 2) for c in mean_lab],
            "mean_luminance": round(float(np.mean(gray)), 2),
            "texture_grad_rms": round(grad_rms, 3),
        }

        # Partition each ROI into 4x4 sub-blocks for leave-one-out 5-class segmentation check
        ph, pw = patch.shape[0], patch.shape[1]
        for bi in range(4):
            for bj in range(4):
                sub = lab_patch[
                    bi * (ph // 4) : (bi + 1) * (ph // 4),
                    bj * (pw // 4) : (bj + 1) * (pw // 4),
                ]
                sub_g = gray[
                    bi * (ph // 4) : (bi + 1) * (ph // 4),
                    bj * (pw // 4) : (bj + 1) * (pw // 4),
                ]
                feat = np.concatenate(
                    [
                        np.mean(sub, axis=(0, 1)),
                        np.std(sub, axis=(0, 1)),
                        [float(np.std(sub_g))],
                    ]
                )
                block_feats.append(feat)
                block_labels.append(cls_idx)

    pairwise_delta_e: Dict[str, float] = {}
    pairwise_rgb_dist: Dict[str, float] = {}
    for i in range(len(mat_names)):
        for j in range(i + 1, len(mat_names)):
            a, b = mat_names[i], mat_names[j]
            de = float(np.linalg.norm(lab_means[a] - lab_means[b]))
            drgb = float(np.linalg.norm(rgb_means[a] - rgb_means[b]))
            pairwise_delta_e[f"{a}__vs__{b}"] = round(de, 2)
            pairwise_rgb_dist[f"{a}__vs__{b}"] = round(drgb, 2)

    X = np.asarray(block_feats, dtype=np.float64)
    y = np.asarray(block_labels, dtype=np.int32)
    n_correct = 0
    for idx in range(len(X)):
        mask = np.ones(len(X), dtype=bool)
        mask[idx] = False
        # Standardize strictly using training-fold statistics only (zero held-out leakage)
        tr_mean = np.mean(X[mask], axis=0)
        tr_std = np.maximum(np.std(X[mask], axis=0), 1e-6)
        X_tr_n = (X[mask] - tr_mean) / tr_std
        y_tr = y[mask]
        x_te_n = (X[idx] - tr_mean) / tr_std
        centroids = np.array(
            [np.mean(X_tr_n[y_tr == c], axis=0) for c in range(len(mat_names))],
            dtype=np.float64,
        )
        dists = np.linalg.norm(centroids - x_te_n, axis=1)
        if int(np.argmin(dists)) == int(y[idx]):
            n_correct += 1
    seg_acc = float(n_correct / max(len(X), 1))

    min_de = float(min(pairwise_delta_e.values())) if pairwise_delta_e else 0.0
    mean_de = float(np.mean(list(pairwise_delta_e.values()))) if pairwise_delta_e else 0.0
    min_tex_grad = float(min(float(v["texture_grad_rms"]) for v in per_material.values()))
    rtx_thresholds = {
        "min_pairwise_delta_e": 4.5,
        "mean_pairwise_delta_e": 12.0,
        "min_texture_grad_rms": 2.0,
        "within_image_loo_5class_block_acc": 0.85,
    }
    distinguishable_pass = bool(
        min_de >= rtx_thresholds["min_pairwise_delta_e"]
        and mean_de >= rtx_thresholds["mean_pairwise_delta_e"]
        and min_tex_grad >= rtx_thresholds["min_texture_grad_rms"]
        and seg_acc >= rtx_thresholds["within_image_loo_5class_block_acc"]
    )

    return {
        "source": "Isaac_Sim_4.5.0_RTX_Aerial_RGB_Direct",
        "material_classes": mat_names,
        "per_material": per_material,
        "pairwise_delta_e_lab": pairwise_delta_e,
        "pairwise_rgb_euclidean": pairwise_rgb_dist,
        "min_pairwise_delta_e": round(min_de, 2),
        "mean_pairwise_delta_e": round(mean_de, 2),
        "min_texture_grad_rms": round(min_tex_grad, 3),
        "within_image_loo_5class_block_acc": round(seg_acc, 4),
        "loo_5class_segmentation_acc": round(seg_acc, 4),
        "thresholds": rtx_thresholds,
        "distinguishable_pass": distinguishable_pass,
    }


def _define_lookat_camera(
    stage,
    cam_path: str,
    eye_xyz: Tuple[float, float, float],
    target_xyz: Tuple[float, float, float],
    *,
    up_hint: Tuple[float, float, float] = (0.0, 0.0, 1.0),
    focal_length_mm: float = 24.0,
    horizontal_aperture_mm: float = 36.0,
    vertical_aperture_mm: float = 20.25,
):
    """Define a USD camera cleanly aimed from `eye_xyz` toward `target_xyz` (row-vector `Gf.Matrix4d`)."""
    import numpy as np
    from pxr import Gf, UsdGeom

    eye = np.asarray(eye_xyz, dtype=np.float64)
    tgt = np.asarray(target_xyz, dtype=np.float64)
    up = np.asarray(up_hint, dtype=np.float64)

    fwd = tgt - eye
    fwd /= max(float(np.linalg.norm(fwd)), 1e-9)
    z_axis = -fwd  # USD camera looks down -Z
    x_axis = np.cross(fwd, up)
    x_norm = float(np.linalg.norm(x_axis))
    if x_norm < 1e-6:
        raise ValueError(f"Degenerate camera up_hint {up_hint} parallel to view dir {fwd}")
    x_axis /= x_norm
    y_axis = np.cross(z_axis, x_axis)
    y_axis /= max(float(np.linalg.norm(y_axis)), 1e-9)

    mat = Gf.Matrix4d(
        float(x_axis[0]), float(x_axis[1]), float(x_axis[2]), 0.0,
        float(y_axis[0]), float(y_axis[1]), float(y_axis[2]), 0.0,
        float(z_axis[0]), float(z_axis[1]), float(z_axis[2]), 0.0,
        float(eye[0]), float(eye[1]), float(eye[2]), 1.0,
    )

    cam = UsdGeom.Camera.Define(stage, cam_path)
    cam.CreateFocalLengthAttr(float(focal_length_mm))
    cam.CreateHorizontalApertureAttr(float(horizontal_aperture_mm))
    cam.CreateVerticalApertureAttr(float(vertical_aperture_mm))
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.1, 250.0))
    cam.ClearXformOpOrder()
    cam.AddTransformOp().Set(mat)
    return cam


def _verify_prim_has_finite_nonzero_bbox(stage, prim_path: str) -> Tuple[bool, Tuple[float, float, float]]:
    """Return `(is_valid_nonzero, extent_xyz)` from the USD world bounding box of `prim_path`."""
    from pxr import Usd, UsdGeom

    prim = stage.GetPrimAtPath(prim_path)
    if not prim or not prim.IsValid():
        return False, (0.0, 0.0, 0.0)
    bc = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(),
        [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy],
    )
    rng = bc.ComputeWorldBound(prim).ComputeAlignedRange()
    if rng.IsEmpty():
        return False, (0.0, 0.0, 0.0)
    mn = rng.GetMin()
    mx = rng.GetMax()
    vals = (float(mn[0]), float(mn[1]), float(mn[2]), float(mx[0]), float(mx[1]), float(mx[2]))
    if not all(math.isfinite(v) for v in vals):
        return False, (0.0, 0.0, 0.0)
    ext = (vals[3] - vals[0], vals[4] - vals[1], vals[5] - vals[2])
    return all(e > 1e-3 for e in ext), ext


def _ground_referenced_robot(
    stage,
    prim_path: str,
    usd_path: Path,
    xy: Tuple[float, float],
    yaw_deg: float = 0.0,
) -> Tuple[bool, float]:
    """Reference an external robot USD and compute exact `z_spawn` so `bbox.min_z == 0.000`.
    Fails closed (returns loaded=False) if USD is missing or produces no finite visible bound."""
    from pxr import Gf, Usd, UsdGeom

    if not usd_path.is_file():
        return False, 0.0

    prim = stage.DefinePrim(prim_path, "Xform")
    prim.GetReferences().AddReference(str(usd_path))
    xf = UsdGeom.Xformable(prim)
    xf.ClearXformOpOrder()
    t_op = xf.AddTranslateOp()
    t_op.Set(Gf.Vec3d(0.0, 0.0, 0.0))
    if abs(yaw_deg) > 1e-4:
        xf.AddRotateXYZOp().Set(Gf.Vec3f(0.0, 0.0, float(yaw_deg)))

    bc = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(),
        [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy],
    )
    rng = bc.ComputeWorldBound(prim).ComputeAlignedRange()
    if rng.IsEmpty():
        return False, 0.0
    bmin = rng.GetMin()
    bmax = rng.GetMax()
    if not all(math.isfinite(float(v)) for v in (bmin[0], bmin[1], bmin[2], bmax[0], bmax[1], bmax[2])):
        return False, 0.0
    z_spawn = float(-bmin[2])
    t_op.Set(Gf.Vec3d(float(xy[0]), float(xy[1]), z_spawn))
    loaded = bool(prim.IsValid() and len(prim.GetChildren()) > 0)
    return loaded, z_spawn


def _tune_robot_materials(stage, root_path: str, temp_c: float, shader_tweaks: Dict[str, Dict[str, object]]) -> None:
    """Refine over-bright default robot shaders for realistic RTX lighting & tag LWIR temperature."""
    from pxr import Gf, Sdf, Usd, UsdShade

    root_prim = stage.GetPrimAtPath(root_path)
    if not root_prim.IsValid():
        return
    t_norm = float(max(0.0, min(1.0, (temp_c - 16.5) / 22.0)))
    for prim in Usd.PrimRange(root_prim):
        if prim.IsA(UsdShade.Material):
            prim.CreateAttribute("embodied:temp_c", Sdf.ValueTypeNames.Float).Set(float(temp_c))
            prim.CreateAttribute("embodied:thermal_norm", Sdf.ValueTypeNames.Float).Set(t_norm)
            mname = prim.GetName()
            if mname in shader_tweaks:
                tw = shader_tweaks[mname]
                for ch in prim.GetChildren():
                    sh = UsdShade.Shader(ch)
                    if not sh:
                        continue
                    if "diffuse" in tw:
                        c = tw["diffuse"]
                        sh.CreateInput("diffuse_color_constant", Sdf.ValueTypeNames.Color3f).Set(
                            Gf.Vec3f(float(c[0]), float(c[1]), float(c[2]))
                        )
                    if "roughness" in tw:
                        sh.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(
                            float(tw["roughness"])
                        )
                    if "metallic" in tw:
                        sh.CreateInput("metallic_constant", Sdf.ValueTypeNames.Float).Set(
                            float(tw["metallic"])
                        )


def _set_outdoor_surface_wetness(stage, mats_root: str, wet: bool) -> None:
    """Toggle outdoor PBR materials cleanly between dry clear and glossy rain-wet states."""
    from pxr import Gf, Sdf, UsdShade

    specs = (
        {
            "OutdoorAsphalt": ((0.64, 0.66, 0.70), 0.36, 0.04, 0.72, 0.11),
            "WetReflectiveCobblestone": ((0.48, 0.52, 0.58), 0.22, 0.03, 0.92, 0.06),
            "LoadingDeckConcrete": ((0.72, 0.74, 0.77), 0.45, 0.04, 0.58, 0.13),
            "SoftMudSoil": ((0.66, 0.62, 0.58), 0.48, 0.05, 0.48, 0.16),
        }
        if wet
        else {
            "OutdoorAsphalt": ((0.94, 0.94, 0.94), 0.96, 0.04, 0.0, 0.25),
            "WetReflectiveCobblestone": ((0.64, 0.67, 0.71), 0.34, 0.06, 0.75, 0.11),
            "LoadingDeckConcrete": ((0.90, 0.90, 0.88), 0.88, 0.05, 0.0, 0.16),
            "SoftMudSoil": ((0.92, 0.89, 0.85), 0.95, 0.05, 0.08, 0.22),
        }
    )
    for mname, (tint, r_scale, r_bias, cc, cc_r) in specs.items():
        mprim = stage.GetPrimAtPath(f"{mats_root}/{mname}")
        if not mprim.IsValid():
            continue
        pbr = UsdShade.Shader(stage.GetPrimAtPath(f"{mats_root}/{mname}/PreviewSurface"))
        if pbr:
            pbr.CreateInput("clearcoat", Sdf.ValueTypeNames.Float).Set(float(cc))
            pbr.CreateInput("clearcoatRoughness", Sdf.ValueTypeNames.Float).Set(float(cc_r))
        dtex = UsdShade.Shader(stage.GetPrimAtPath(f"{mats_root}/{mname}/DiffuseTexture"))
        if dtex:
            dtex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(
                Gf.Vec4f(float(tint[0]), float(tint[1]), float(tint[2]), 1.0)
            )
        rtex = UsdShade.Shader(stage.GetPrimAtPath(f"{mats_root}/{mname}/RoughnessTexture"))
        if rtex:
            rtex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(
                Gf.Vec4f(float(r_scale), float(r_scale), float(r_scale), 1.0)
            )
            rtex.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(
                Gf.Vec4f(float(r_bias), float(r_bias), float(r_bias), 0.0)
            )


def _apply_linear_koschmieder_fog(
    rgb_u8: "np.ndarray", depth_m: "np.ndarray", visibility_m: float = 22.0, airlight_srgb=(0.74, 0.78, 0.82)
) -> "np.ndarray":
    """Single-model linear-light Koschmieder fog attenuation (`vis=22 m`, capped legible, zero double-blend)."""
    import numpy as np

    srgb = rgb_u8.astype(np.float32) / 255.0
    lin = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    air_s = np.asarray(airlight_srgb, dtype=np.float32)
    air_lin = np.where(air_s <= 0.04045, air_s / 12.92, ((air_s + 0.055) / 1.055) ** 2.4)[None, None, :]

    d = np.where(np.isfinite(depth_m) & (depth_m > 0.0), np.clip(depth_m, 0.0, 90.0), 45.0)
    beta = 2.6 / max(float(visibility_m), 5.0)
    trans = np.clip(np.exp(-beta * np.maximum(0.0, d - 2.0)), 0.36, 1.0)[..., None]
    out_lin = np.clip(lin * trans + air_lin * (1.0 - trans), 0.0, 1.0)
    out_srgb = np.where(out_lin <= 0.0031308, out_lin * 12.92, 1.055 * (out_lin ** (1.0 / 2.4)) - 0.055)
    return np.clip(out_srgb * 255.0, 0.0, 255.0).astype(np.uint8)


def main() -> None:
    min_vram_mib = int(os.environ.get("MIN_FREE_VRAM_MIB", "4096"))
    if min_vram_mib < 4096:
        print(f"[ERROR] MIN_FREE_VRAM_MIB={min_vram_mib} violates 4096 MiB policy floor.", file=sys.stderr)
        sys.exit(1)
    pre_gpu_audit = enforce_pre_init_vram_guardrail(min_vram_mib)

    OUT_DIR.parent.mkdir(parents=True, exist_ok=True)
    STAGE_DIR = OUT_DIR.parent / f".{OUT_DIR.name}_staging_{os.getpid()}"
    if STAGE_DIR.exists():
        shutil.rmtree(STAGE_DIR)
    STAGE_DIR.mkdir(parents=True, exist_ok=True)

    import numpy as np
    from isaacsim import SimulationApp

    # Full RTX RayTracedLighting with native TAA (avoids DLSS/NGX VRAM overhead while keeping full AA)
    sim_app = SimulationApp(
        {
            "headless": True,
            "width": 1280,
            "height": 720,
            "renderer": "RayTracedLighting",
            "anti_aliasing": 1,
            "multi_gpu": False,
            "hide_ui": True,
        }
    )
    t_app_ready = time.perf_counter() - t_boot_start
    print(f"[INFO] Isaac Sim 4.5.0 Full-RTX SimulationApp ready in {t_app_ready:.2f} s")

    import carb
    import omni.physx
    import omni.replicator.core as rep
    import omni.timeline
    import omni.usd
    from PIL import Image
    from pxr import Gf, PhysicsSchemaTools, PhysxSchema, Sdf, UsdGeom, UsdPhysics, UsdShade, UsdUtils

    from envs.isaac_scene_builder import (
        build_m350_drone_usd,
        build_modular_arena_30x18,
        build_physx_calibration_panel,
        build_sc2i_agv_usd,
        configure_hdri_and_weather_lighting,
    )
    from envs.physics_regimes import ClutterObjectState, WindFieldManager
    from envs.sensors_multimodal import apply_thermal_aov_postproc

    # Enable full photorealistic RTX raytracing features (TAA, AO, GI, Reflections, Sampled Direct Lighting)
    settings = carb.settings.get_settings()
    settings.set("/rtx/post/aa/op", 1)
    settings.set("/rtx/ambientOcclusion/enabled", True)
    settings.set("/rtx/indirectDiffuse/enabled", True)
    settings.set("/rtx/reflections/enabled", True)
    settings.set("/rtx/directLighting/sampledLighting/enabled", True)
    settings.set("/rtx/shadows/enabled", True)
    settings.set("/rtx/post/tonemap/op", 6)
    settings.set("/rtx/post/tonemap/cm2/exposure", 0.0)

    stage = omni.usd.get_context().get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    phys_scene = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    phys_scene.CreateGravityDirectionAttr().Set(Gf.Vec3f(0.0, 0.0, -1.0))
    phys_scene.CreateGravityMagnitudeAttr().Set(9.81)
    px_scene = PhysxSchema.PhysxSceneAPI.Apply(phys_scene.GetPrim())
    px_scene.CreateTimeStepsPerSecondAttr(500)

    # 1. Realistic multi-material 30x18 m arena + 4K clear HDRI lighting
    arena_info = build_modular_arena_30x18(
        stage,
        patch_mu_query=0.25,
        patch_mu_probe=0.25,
        weather_mode="clear",
    )

    # 2. Place ALL 4 real 3D robots in natural grounded poses (`z_min == 0.000 m`, zero floating/clipping)
    build_sc2i_agv_usd(stage, "/World/SC2I_AGV_1", spawn_xyz=(3.15, -2.35, 0.260), yaw_deg=10.0)
    build_sc2i_agv_usd(stage, "/World/SC2I_AGV_2", spawn_xyz=(1.55, -0.05, 0.260), yaw_deg=2.0)

    go2_loaded, go2_z = _ground_referenced_robot(
        stage, "/World/Unitree_Go2", GO2_USD_PATH, xy=(2.55, -0.78), yaw_deg=12.0
    )
    if not go2_loaded:
        raise RuntimeError(f"Failed to load/ground Unitree Go2 USD with finite visible bound: {GO2_USD_PATH}")
    _tune_robot_materials(
        stage,
        "/World/Unitree_Go2",
        temp_c=35.0,
        shader_tweaks={
            "material_100100100": {"diffuse": (0.84, 0.85, 0.87), "roughness": 0.40, "metallic": 0.08},
            "material_737373": {"diffuse": (0.42, 0.44, 0.47), "roughness": 0.42, "metallic": 0.25},
            "material_4C4C4C": {"diffuse": (0.22, 0.23, 0.26), "roughness": 0.48, "metallic": 0.20},
            "material_CCC": {"diffuse": (0.08, 0.09, 0.10), "roughness": 0.60, "metallic": 0.10},
        },
    )

    tiangong_loaded, tiangong_z = _ground_referenced_robot(
        stage, "/World/Tiangong2_Lite", TIENKUNG_USD_PATH, xy=(2.10, 0.78), yaw_deg=-10.0
    )
    if not tiangong_loaded:
        raise RuntimeError(f"Failed to load/ground Tiangong2 Lite USD with finite visible bound: {TIENKUNG_USD_PATH}")
    _tune_robot_materials(
        stage,
        "/World/Tiangong2_Lite",
        temp_c=36.8,
        shader_tweaks={
            "material_C0C0C0": {"diffuse": (0.62, 0.65, 0.70), "roughness": 0.36, "metallic": 0.38},
            "DefaultMaterial": {"diffuse": (0.24, 0.26, 0.30), "roughness": 0.46, "metallic": 0.25},
        },
    )

    build_m350_drone_usd(stage, "/World/DJI_M350_RTK", spawn_xyz=(4.55, 0.35, 2.75), yaw_deg=-18.0)
    m350_loaded, m350_extent = _verify_prim_has_finite_nonzero_bbox(stage, "/World/DJI_M350_RTK")
    if not m350_loaded:
        raise RuntimeError(f"Failed to verify finite non-zero world bbox for /World/DJI_M350_RTK (ext={m350_extent})")
    agv1_ok, _ = _verify_prim_has_finite_nonzero_bbox(stage, "/World/SC2I_AGV_1")
    agv2_ok, _ = _verify_prim_has_finite_nonzero_bbox(stage, "/World/SC2I_AGV_2")
    sc2i_agv_count = int(agv1_ok) + int(agv2_ok)
    if sc2i_agv_count < 2:
        raise RuntimeError(f"Failed to verify finite non-zero world bboxes for SC2I_AGV_1/2 (count={sc2i_agv_count})")

    print(
        f"[INFO] 4 Real 3D Robots grounded: Go2={go2_loaded} (z={go2_z:.3f}m), "
        f"Tiangong={tiangong_loaded} (z={tiangong_z:.3f}m), SC2I_AGV={sc2i_agv_count} (z=0.260m), "
        f"DJI_M350_RTK={m350_loaded} (ext={[round(e, 3) for e in m350_extent]}m)"
    )

    # 3. Regime 2B Elevated PhysX Calibration Panels (at z=0.50 m clear of floor)
    plate_a_path, _ = build_physx_calibration_panel(
        stage, "/World/CalibPanel_A", origin_xyz=(16.5, -4.5, 0.50), damping_ns_per_m=3200.0, stiffness_n_per_m=80000.0
    )
    plate_b_path, _ = build_physx_calibration_panel(
        stage, "/World/CalibPanel_B", origin_xyz=(17.5, -4.5, 0.50), damping_ns_per_m=12800.0, stiffness_n_per_m=80000.0
    )

    # 4. Single VRAM-lean 1280x720 RTX RenderProduct (re-aiming /World/ActiveCam across views
    # saves ~2.5 GiB GPU VRAM vs holding 5 simultaneous G-buffers; 960x540 outputs supersampled 1.33x)
    cam_presets = {
        "overview": dict(
            eye_xyz=(-2.8, -5.8, 4.1),
            target_xyz=(5.8, 0.25, 0.85),
            up_hint=(0.0, 0.0, 1.0),
            focal_length_mm=26.0,
        ),
        "closeup": dict(
            eye_xyz=(4.75, -1.60, 1.12),
            target_xyz=(2.10, 0.05, 0.72),
            up_hint=(0.0, 0.0, 1.0),
            focal_length_mm=34.0,
        ),
        "aerial": dict(
            eye_xyz=AERIAL_CAM_EYE,
            target_xyz=(AERIAL_CAM_EYE[0], AERIAL_CAM_EYE[1], 0.0),
            up_hint=(0.0, 1.0, 0.0),
            focal_length_mm=AERIAL_CAM_FOCAL_MM,
        ),
        "ego": dict(
            eye_xyz=(0.20, -0.18, 0.88),
            target_xyz=(10.5, 0.0, 0.42),
            up_hint=(0.0, 0.0, 1.0),
            focal_length_mm=22.0,
        ),
        "wind": dict(
            eye_xyz=(7.4, -6.2, 5.2),
            target_xyz=(7.8, 0.35, 0.08),
            up_hint=(0.0, 0.0, 1.0),
            focal_length_mm=20.0,
        ),
    }

    _define_lookat_camera(
        stage,
        "/World/ActiveCam",
        horizontal_aperture_mm=AERIAL_CAM_HAPERT_MM,
        vertical_aperture_mm=AERIAL_CAM_VAPERT_MM,
        **cam_presets["overview"],
    )
    rp_main = rep.create.render_product("/World/ActiveCam", AERIAL_CAM_RES)
    rgb_ann = rep.AnnotatorRegistry.get_annotator("rgb")
    depth_ann = rep.AnnotatorRegistry.get_annotator("distance_to_camera")
    prim_id_ann = rep.AnnotatorRegistry.get_annotator("instance_id_segmentation")
    rgb_ann.attach([rp_main])
    depth_ann.attach([rp_main])
    prim_id_ann.attach([rp_main])

    rt_subframes = 14
    for _ in range(5):
        sim_app.update()

    def _aim_and_capture(preset_name: str, *, need_depth: bool = False, need_seg: bool = False):
        _define_lookat_camera(
            stage,
            "/World/ActiveCam",
            horizontal_aperture_mm=AERIAL_CAM_HAPERT_MM,
            vertical_aperture_mm=AERIAL_CAM_VAPERT_MM,
            **cam_presets[preset_name],
        )
        # Flush TAA history & converge GI/AO/Reflections cleanly on new viewpoint
        rep.orchestrator.step(rt_subframes=rt_subframes, delta_time=0.0, pause_timeline=True)
        rep.orchestrator.step(rt_subframes=rt_subframes, delta_time=0.0, pause_timeline=True)
        raw = np.asarray(rgb_ann.get_data())
        if raw.ndim < 3:
            for _ in range(4):
                rep.orchestrator.step(rt_subframes=rt_subframes, delta_time=0.0, pause_timeline=True)
            raw = np.asarray(rgb_ann.get_data())
        rgb_out = raw[:, :, :3].copy()
        depth_out = np.asarray(depth_ann.get_data()).astype(np.float32).copy() if need_depth else None
        seg_out = prim_id_ann.get_data() if need_seg else None
        return rgb_out, depth_out, seg_out

    # --- A. Clear Daylight Full-RTX Captures ---
    rgb_overview, _, _ = _aim_and_capture("overview")
    rgb_closeup, _, _ = _aim_and_capture("closeup")
    rgb_aerial_clear, depth_aerial, seg_raw = _aim_and_capture("aerial", need_depth=True, need_seg=True)
    rgb_ego_clear, depth_ego, _ = _aim_and_capture("ego", need_depth=True)

    save_rgb_png(rgb_overview, STAGE_DIR / "overview_3q_robots.png")
    save_rgb_png(rgb_closeup, STAGE_DIR / "closeup_robots.png")
    save_rgb_png(rgb_aerial_clear, STAGE_DIR / "aerial_rgb_clear.png")
    save_rgb_png(rgb_ego_clear, STAGE_DIR / "ego_rgb_clear.png", target_size_wh=(960, 540))

    # Compute real Aerial Multi-Material Visual Distinguishability directly on RTX pixels
    multimaterial_metrics = compute_aerial_multimaterial_metrics(rgb_aerial_clear)
    print(
        f"[INFO] Aerial Multi-Material RTX Distinguishability: "
        f"min_dE={multimaterial_metrics['min_pairwise_delta_e']}, "
        f"mean_dE={multimaterial_metrics['mean_pairwise_delta_e']}, "
        f"min_tex_grad={multimaterial_metrics['min_texture_grad_rms']}, "
        f"5-class_acc={multimaterial_metrics['loo_5class_segmentation_acc']*100:.1f}%, "
        f"pass={multimaterial_metrics['distinguishable_pass']}"
    )

    # --- B. Genuine LWIR Instance Thermal Maps (640x512) ---
    seg_arr = np.asarray(seg_raw["data"] if isinstance(seg_raw, dict) else seg_raw)
    id_to_labels = seg_raw.get("info", {}).get("idToLabels", {}) if isinstance(seg_raw, dict) else {}
    temp_full = np.full(seg_arr.shape[:2], 22.0, dtype=np.float32)
    for id_str, prim_path_str in id_to_labels.items():
        try:
            pid = int(id_str)
        except ValueError:
            continue
        pstr = str(prim_path_str)
        prim = stage.GetPrimAtPath(pstr)
        temp_val = None
        if prim.IsValid():
            mat, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
            if mat and mat.GetPrim().HasAttribute("embodied:temp_c"):
                temp_val = float(mat.GetPrim().GetAttribute("embodied:temp_c").Get())
            elif mat and mat.GetPrim().HasAttribute("embodied:thermal_norm"):
                temp_val = 16.5 + 22.0 * float(mat.GetPrim().GetAttribute("embodied:thermal_norm").Get())
        if temp_val is None:
            if "/Tiangong2_Lite" in pstr:
                temp_val = 36.8
            elif "/Unitree_Go2" in pstr:
                temp_val = 35.0
            elif "/SC2I_AGV_" in pstr:
                temp_val = 34.5
            elif "/DJI_M350_RTK" in pstr:
                temp_val = 36.5
            elif "QueryPatch" in pstr or "ProbePatch" in pstr or "InterveningStrip" in pstr:
                temp_val = 17.2
            elif "ChronoSCMSoilBed" in pstr:
                temp_val = 19.0
            elif "OutdoorRoad" in pstr:
                temp_val = 24.0
        if temp_val is not None:
            temp_full[seg_arr == pid] = float(temp_val)

    temp_640 = np.asarray(Image.fromarray(temp_full).resize((640, 512)), dtype=np.float32)
    thermal_clear = apply_thermal_aov_postproc(temp_640, fog_visibility_m=150.0, sensor_range_m=21.5)
    thermal_fog = apply_thermal_aov_postproc(temp_640, fog_visibility_m=22.0, sensor_range_m=21.5)
    # Evaporative cooling on outdoor surfaces during rain
    temp_rain_640 = np.where(temp_640 < 30.0, temp_640 - 1.4, temp_640).astype(np.float32)
    thermal_rain = apply_thermal_aov_postproc(temp_rain_640, fog_visibility_m=35.0, sensor_range_m=21.5)
    np.save(STAGE_DIR / "aerial_thermal_clear.npy", thermal_clear)
    np.save(STAGE_DIR / "aerial_thermal_fog.npy", thermal_fog)
    np.save(STAGE_DIR / "aerial_thermal_rain_wet.npy", thermal_rain)

    # --- C. 3-Frame Wind Micro-Burst Sequence (subtle natural leaf/carton drift vs stationary 3D rock) ---
    wind = WindFieldManager(base_speed_mps=10.0, wind_dir_xy=(1.0, 0.15))
    init_clutter_pos = {
        "dry_leaf_0": np.array([3.55, -0.55, 0.006]),
        "dry_leaf_1": np.array([3.82, -0.22, 0.006]),
        "dry_leaf_2": np.array([4.05, 0.18, 0.006]),
        "dry_leaf_3": np.array([3.70, 0.48, 0.006]),
        "light_carton": np.array([4.35, -0.62, 0.12]),
        "dense_rock": np.array([4.40, 0.58, 0.00]),
    }
    clutter_objs = [
        ClutterObjectState("dry_leaf_0", "dry_leaves", 0.010, 1.35, 0.012, 0.35, init_clutter_pos["dry_leaf_0"].copy()),
        ClutterObjectState("dry_leaf_1", "dry_leaves", 0.012, 1.35, 0.012, 0.35, init_clutter_pos["dry_leaf_1"].copy()),
        ClutterObjectState("dry_leaf_2", "dry_leaves", 0.008, 1.35, 0.012, 0.35, init_clutter_pos["dry_leaf_2"].copy()),
        ClutterObjectState("dry_leaf_3", "dry_leaves", 0.015, 1.35, 0.012, 0.35, init_clutter_pos["dry_leaf_3"].copy()),
        ClutterObjectState("light_carton", "light_debris", 0.22, 1.15, 0.06, 0.42, init_clutter_pos["light_carton"].copy()),
        ClutterObjectState("dense_rock", "dense_rock", 12.0, 0.95, 0.05, 0.65, init_clutter_pos["dense_rock"].copy()),
    ]
    base_yaws = {
        "dry_leaf_0": 22.0,
        "dry_leaf_1": -38.0,
        "dry_leaf_2": 65.0,
        "dry_leaf_3": 130.0,
        "light_carton": 14.0,
        "dense_rock": 0.0,
    }
    wind_trace = []
    for frame_idx, target_t in enumerate((0.0, 0.5, 1.0)):
        if frame_idx > 0:
            for s in range(100):
                wind.step_clutter_objects(clutter_objs, (frame_idx - 1) * 0.5 + s * 0.005, 0.005)
            for obj in clutter_objs:
                mesh_prim = arena_info["clutter_prims"].get(obj.obj_id)
                if mesh_prim is not None:
                    xf_m = UsdGeom.Xformable(mesh_prim.GetPrim())
                    xf_m.ClearXformOpOrder()
                    xf_m.AddTranslateOp().Set(Gf.Vec3d(*[float(v) for v in obj.pos_xyz]))
                    drift_yaw = base_yaws[obj.obj_id] + (18.0 * frame_idx if obj.clutter_class != "dense_rock" else 0.0)
                    if abs(drift_yaw) > 1e-4:
                        xf_m.AddRotateXYZOp().Set(Gf.Vec3f(0.0, 0.0, float(drift_yaw)))
        frame_rgb, _, _ = _aim_and_capture("wind")
        save_rgb_png(frame_rgb, STAGE_DIR / f"wind_microburst_t{frame_idx}.png", target_size_wh=(960, 540))
        wind_trace.append(
            {"t_s": target_t, "positions": {obj.obj_id: [round(float(v), 4) for v in obj.pos_xyz] for obj in clutter_objs}}
        )

    # Restore clutter to t=0 poses so Clear / Rain / Fog compare identical geometry
    for obj in clutter_objs:
        mesh_prim = arena_info["clutter_prims"].get(obj.obj_id)
        if mesh_prim is not None:
            xf_m = UsdGeom.Xformable(mesh_prim.GetPrim())
            xf_m.ClearXformOpOrder()
            xf_m.AddTranslateOp().Set(Gf.Vec3d(*[float(v) for v in init_clutter_pos[obj.obj_id]]))
            if abs(base_yaws[obj.obj_id]) > 1e-4:
                xf_m.AddRotateXYZOp().Set(Gf.Vec3f(0.0, 0.0, float(base_yaws[obj.obj_id])))

    # --- D. Genuine RTX Overcast & Wet Surface Specular Render (`rain_wet`) ---
    configure_hdri_and_weather_lighting(stage, "/World/Arena", weather_mode="rain_wet")
    _set_outdoor_surface_wetness(stage, "/World/Arena/Materials", wet=True)
    for _ in range(3):
        sim_app.update()
    rgb_aerial_rain, _, _ = _aim_and_capture("aerial")
    rgb_ego_rain, _, _ = _aim_and_capture("ego")
    save_rgb_png(rgb_aerial_rain, STAGE_DIR / "aerial_rgb_rain_wet.png")
    save_rgb_png(rgb_ego_rain, STAGE_DIR / "ego_rgb_rain_wet.png", target_size_wh=(960, 540))

    # --- E. Genuine RTX Storm HDRI + Single-Model Linear Koschmieder Fog (`vis = 22 m`, NO double-blend) ---
    # Restore dry surface shaders so fog does not inherit rain-wet clearcoat; disable native RTX fog
    # so attenuation comes cleanly from a single linear-light Koschmieder pass with matched fog-pass depth.
    _set_outdoor_surface_wetness(stage, "/World/Arena/Materials", wet=False)
    configure_hdri_and_weather_lighting(stage, "/World/Arena", weather_mode="fog")
    settings.set("/rtx/fog/enabled", False)
    for _ in range(3):
        sim_app.update()
    rgb_aerial_fog_raw, depth_aerial_fog, _ = _aim_and_capture("aerial", need_depth=True)
    rgb_ego_fog_raw, depth_ego_fog, _ = _aim_and_capture("ego", need_depth=True)
    rgb_aerial_fog = _apply_linear_koschmieder_fog(rgb_aerial_fog_raw, depth_aerial_fog, visibility_m=22.0)
    rgb_ego_fog = _apply_linear_koschmieder_fog(rgb_ego_fog_raw, depth_ego_fog, visibility_m=22.0)
    save_rgb_png(rgb_aerial_fog, STAGE_DIR / "aerial_rgb_fog.png")
    save_rgb_png(rgb_ego_fog, STAGE_DIR / "ego_rgb_fog.png", target_size_wh=(960, 540))

    # --- F. Step Real PhysX 500 Hz on Elevated CalibPanel_A & CalibPanel_B (0 -> 400 N + release) ---
    physx_panel_curves: dict = {"physx_t_s": [], "physx_A_mm": [], "physx_B_mm": []}
    prim_a = stage.GetPrimAtPath(plate_a_path)
    prim_b = stage.GetPrimAtPath(plate_b_path)
    PhysxSchema.PhysxRigidBodyAPI.Apply(prim_a).CreateDisableGravityAttr(True)
    PhysxSchema.PhysxRigidBodyAPI.Apply(prim_b).CreateDisableGravityAttr(True)

    stage_id = int(omni.usd.get_context().get_stage_id())
    if stage_id <= 0:
        stage_id = int(UsdUtils.StageCache.Get().Insert(stage).ToLongInt())
    body_id_a = int(PhysicsSchemaTools.sdfPathToInt(Sdf.Path(plate_a_path)))
    body_id_b = int(PhysicsSchemaTools.sdfPathToInt(Sdf.Path(plate_b_path)))

    timeline = omni.timeline.get_timeline_interface()
    physx_iface = omni.physx.get_physx_interface()
    physx_sim_iface = omni.physx.get_physx_simulation_interface()
    timeline.play()
    physx_iface.start_simulation()

    for warm in range(25):
        physx_iface.update_simulation(0.002, warm * 0.002)
    physx_iface.update_transformations(False, True, True, False)

    z0_a = float(UsdGeom.Xformable(prim_a).ComputeLocalToWorldTransform(0).ExtractTranslation()[2])
    z0_b = float(UsdGeom.Xformable(prim_b).ComputeLocalToWorldTransform(0).ExtractTranslation()[2])
    fine_t_s = []
    fine_a_mm = []
    fine_b_mm = []
    for step in range(800):
        t_pre = step * 0.002
        t_post = (step + 1) * 0.002
        if step < 500:
            physx_sim_iface.apply_force_at_pos(stage_id, body_id_a, carb.Float3(0.0, 0.0, -400.0), carb.Float3(16.5, -4.5, z0_a), "Force")
            physx_sim_iface.apply_force_at_pos(stage_id, body_id_b, carb.Float3(0.0, 0.0, -400.0), carb.Float3(17.5, -4.5, z0_b), "Force")
        physx_iface.update_simulation(0.002, t_pre)
        physx_iface.update_transformations(False, True, True, False)
        za = float(UsdGeom.Xformable(prim_a).ComputeLocalToWorldTransform(0).ExtractTranslation()[2])
        zb = float(UsdGeom.Xformable(prim_b).ComputeLocalToWorldTransform(0).ExtractTranslation()[2])
        da_mm = (z0_a - za) * 1000.0
        db_mm = (z0_b - zb) * 1000.0
        fine_t_s.append(t_post)
        fine_a_mm.append(da_mm)
        fine_b_mm.append(db_mm)
        if step % 4 == 0 or step == 499:
            physx_panel_curves["physx_t_s"].append(round(t_post, 4))
            physx_panel_curves["physx_A_mm"].append(round(da_mm, 3))
            physx_panel_curves["physx_B_mm"].append(round(db_mm, 3))
    timeline.stop()

    def _interp_unload_tau_ms(ts_list, mm_list, load_end_idx=499):
        z_eq = float(mm_list[load_end_idx])
        t_rel = float(ts_list[load_end_idx])
        if z_eq <= 0.1:
            return z_eq, None, False
        z_tgt = z_eq / math.e
        for idx in range(load_end_idx + 1, len(mm_list)):
            z_prev, z_cur = float(mm_list[idx - 1]), float(mm_list[idx])
            if z_cur <= z_tgt:
                t_prev, t_cur = float(ts_list[idx - 1]), float(ts_list[idx])
                frac = (z_prev - z_tgt) / max(z_prev - z_cur, 1e-12) if z_prev > z_cur else 1.0
                frac = max(0.0, min(1.0, frac))
                return z_eq, ((t_prev + frac * (t_cur - t_prev)) - t_rel) * 1000.0, True
        return z_eq, None, False

    z_eq_a, tau_a_ms, crossed_a = _interp_unload_tau_ms(fine_t_s, fine_a_mm, 499)
    z_eq_b, tau_b_ms, crossed_b = _interp_unload_tau_ms(fine_t_s, fine_b_mm, 499)
    z_err_a_pct = abs(z_eq_a - 5.0) / 5.0 * 100.0
    z_err_b_pct = abs(z_eq_b - 5.0) / 5.0 * 100.0
    tau_err_a_pct = abs(tau_a_ms - 40.0) / 40.0 * 100.0 if tau_a_ms is not None else None
    tau_err_b_pct = abs(tau_b_ms - 160.0) / 160.0 * 100.0 if tau_b_ms is not None else None
    panel_cal_pass = bool(
        crossed_a
        and crossed_b
        and tau_err_a_pct is not None
        and tau_err_b_pct is not None
        and max(z_err_a_pct, z_err_b_pct) < 10.0
        and max(tau_err_a_pct, tau_err_b_pct) < 15.0
    )
    physx_panel_curves.update(
        {
            "static_sinkage_A_mm": float(z_eq_a),
            "static_sinkage_B_mm": float(z_eq_b),
            "recovery_tau_A_ms": float(tau_a_ms) if tau_a_ms is not None else None,
            "recovery_tau_B_ms": float(tau_b_ms) if tau_b_ms is not None else None,
            "recovery_crossed_A": bool(crossed_a),
            "recovery_crossed_B": bool(crossed_b),
            "sinkage_err_A_pct": float(z_err_a_pct),
            "sinkage_err_B_pct": float(z_err_b_pct),
            "tau_err_A_pct": float(tau_err_a_pct) if tau_err_a_pct is not None else None,
            "tau_err_B_pct": float(tau_err_b_pct) if tau_err_b_pct is not None else None,
            "calibration_pass": panel_cal_pass,
        }
    )

    gpu_audit = query_gpu_mem_mib()
    ram_audit = query_host_ram_and_cache()
    total_elapsed = time.perf_counter() - t_boot_start

    asset_sources = {
        "overview_3q_robots.png": "Isaac_Sim_4.5.0_FullRTX_4KHDRI_2KPBR",
        "closeup_robots.png": "Isaac_Sim_4.5.0_FullRTX_4KHDRI_2KPBR",
        "aerial_rgb_clear.png": "Isaac_Sim_4.5.0_FullRTX_4KHDRI_2KPBR",
        "ego_rgb_clear.png": "Isaac_Sim_4.5.0_FullRTX_4KHDRI_2KPBR",
        "aerial_rgb_rain_wet.png": "Isaac_Sim_4.5.0_FullRTX_Overcast4KHDRI_WetClearcoat",
        "ego_rgb_rain_wet.png": "Isaac_Sim_4.5.0_FullRTX_Overcast4KHDRI_WetClearcoat",
        "aerial_rgb_fog.png": "Isaac_Sim_4.5.0_FullRTX_Storm4KHDRI_LinearKoschmieder22m",
        "ego_rgb_fog.png": "Isaac_Sim_4.5.0_FullRTX_Storm4KHDRI_LinearKoschmieder22m",
        "wind_microburst_t0.png": "Isaac_Sim_4.5.0_FullRTX_WindFieldManager_USD_Xform",
        "wind_microburst_t1.png": "Isaac_Sim_4.5.0_FullRTX_WindFieldManager_USD_Xform",
        "wind_microburst_t2.png": "Isaac_Sim_4.5.0_FullRTX_WindFieldManager_USD_Xform",
        "aerial_thermal_clear.npy": "Isaac_Sim_4.5.0_InstanceSeg_USD_TempC_LWIR",
        "aerial_thermal_fog.npy": "Isaac_Sim_4.5.0_InstanceSeg_USD_TempC_LWIR",
        "aerial_thermal_rain_wet.npy": "Isaac_Sim_4.5.0_InstanceSeg_USD_TempC_LWIR",
    }
    missing_assets = [fname for fname in sorted(asset_sources) if not (STAGE_DIR / fname).is_file()]
    if missing_assets:
        raise RuntimeError(f"Missing expected RTX output artifacts in {STAGE_DIR}: {missing_assets}")
    asset_sha256 = {
        fname: hashlib.sha256((STAGE_DIR / fname).read_bytes()).hexdigest()
        for fname in sorted(asset_sources)
    }

    report = {
        "schema_version": "realistic_v1_isaac_rtx_summary_v1",
        "isaac_sim_version": "4.5.0",
        "rtx_config": {
            "renderer": "RayTracedLighting",
            "anti_aliasing": 1,
            "ambient_occlusion": True,
            "indirect_diffuse_gi": True,
            "reflections": True,
            "sampled_direct_lighting": True,
            "rt_subframes": rt_subframes,
        },
        "robots_loaded": {
            "unitree_go2_usd": bool(go2_loaded),
            "unitree_go2_spawn_z_m": round(go2_z, 4),
            "tiangong2_lite_usd": bool(tiangong_loaded),
            "tiangong2_spawn_z_m": round(tiangong_z, 4),
            "sc2i_agv_count": int(sc2i_agv_count),
            "dji_m350_rtk_usd": bool(m350_loaded),
            "dji_m350_rtk_bbox_extent_m": [round(float(e), 4) for e in m350_extent],
        },
        "tiangong_usd_loaded": bool(tiangong_loaded),
        "aerial_camera_projection": {
            "eye_xyz": list(AERIAL_CAM_EYE),
            "resolution_wh": list(AERIAL_CAM_RES),
            "focal_length_mm": AERIAL_CAM_FOCAL_MM,
            "horizontal_aperture_mm": AERIAL_CAM_HAPERT_MM,
            "vertical_aperture_mm": AERIAL_CAM_VAPERT_MM,
        },
        "aerial_multimaterial_rtx": multimaterial_metrics,
        "physx_panel_curves": physx_panel_curves,
        "thermal_source": "Isaac_Sim_4.5.0_InstanceSeg_USD_TempC_LWIR",
        "asset_sources": asset_sources,
        "asset_sha256": asset_sha256,
        "wind_microburst_trace": wind_trace,
        "startup_s": round(t_app_ready, 2),
        "total_verify_s": round(total_elapsed, 2),
        "pre_init_gpu_audit": pre_gpu_audit,
        "gpu_audit": gpu_audit,
        "ram_cache_audit": ram_audit,
        "outputs_dir": str(OUT_DIR),
    }
    with open(STAGE_DIR / "isaac_verify_summary.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # Clean atomic directory swap after re-verifying strict episodes/<run_id>/isaac_rtx containment
    safe_out_dir = _resolve_safe_out_dir(str(OUT_DIR))
    backup_dir = safe_out_dir.parent / f".{safe_out_dir.name}_old_{os.getpid()}"
    if backup_dir.exists():
        shutil.rmtree(backup_dir)
    if safe_out_dir.exists():
        os.replace(safe_out_dir, backup_dir)
    try:
        os.replace(STAGE_DIR, safe_out_dir)
    except Exception:
        if backup_dir.exists() and not safe_out_dir.exists():
            os.replace(backup_dir, safe_out_dir)
        raise
    if backup_dir.exists():
        shutil.rmtree(backup_dir, ignore_errors=True)
    print(
        f"[OK] Isaac Sim 4.5.0 realistic_v1 Full-RTX verification complete in {total_elapsed:.2f} s "
        f"(PhysX A={z_eq_a:.3f}mm/tau={tau_a_ms}ms, B={z_eq_b:.3f}mm/tau={tau_b_ms}ms, "
        f"multi_mat_pass={multimaterial_metrics['distinguishable_pass']}) -> {OUT_DIR}"
    )
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
