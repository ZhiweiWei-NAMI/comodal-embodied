#!/usr/bin/env python3
"""Phase 2 (realistic_v1) Real 3D MuJoCo EGL Motion Replays (640x360, 20 fps) + 1280x720 Scene Stills.

Renders four grounded, perspective 3D animated GIFs + two 1280x720 scene stills using
`MUJOCO_GL=egl`, Poly Haven CC0 textures (`asphalt_02`, `cobblestone_floor_05`,
`brown_mud_02`, `grass_path_2`, `concrete_floor_02`, `rocky_terrain_02`, `cardboard_box_01`,
`corrugated_iron`), outdoor directional sun lighting + 4K shadows, canonical unified
terrain physics (`priority=2`: dry asphalt mu=0.85, wet cobblestone mu=0.20, mud soil
mu=0.45 compliant), fail-closed runtime contact-friction verification, and real 3D robot meshes:
  1. `replay_tiangong_walk.gif`: 3D Tiangong 2.0 (`tienkung2_lite` STL + `walk.pt`) walking
     from dry asphalt (mu=0.85) onto wet cobblestone (mu=0.20) — genuine wet foot slip & fall.
  2. `replay_go2_trot.gif`: 3D Unitree Go2 (`mujoco_menagerie` 16 `.obj` meshes) trotting
     from dry asphalt (mu=0.85) onto wet cobblestone (mu=0.20) — genuine 4-foot slip & slowdown.
  3. `replay_agv_blind_skid.gif`: 3D SC2I 4WD4WS AGV driving blind onto wet cobblestone (mu=0.20)
     and attempting emergency braking + slight turn — genuine wheel slip, yaw drift & brake overrun.
  4. `replay_agv_probe.gif`: 3D SC2I 4WD4WS AGV executing k=1 X-shear friction probe on wet
     cobblestone (mu=0.20), reversing clear onto dry asphalt, and executing a zero-wet-contact
     4WS dry-asphalt bypass.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ["MUJOCO_GL"] = "egl"
_OV_CACHE = Path("/tmp/zhiweiw_ov_cache")
_EGL_ROOT = _OV_CACHE / "mujoco_egl"
_EGL_XDG = _EGL_ROOT / "xdg"
_EGL_GL = _EGL_ROOT / "gl"
for _p in (_OV_CACHE, _EGL_ROOT, _EGL_XDG, _EGL_GL):
    if _p.is_symlink():
        raise RuntimeError(f"Cache path component must not be a symlink: '{_p}'")
_EGL_XDG.mkdir(parents=True, exist_ok=True)
_EGL_GL.mkdir(parents=True, exist_ok=True)
os.environ["XDG_CACHE_HOME"] = str(_EGL_XDG)
os.environ["__GL_SHADER_DISK_CACHE_PATH"] = str(_EGL_GL)

NAS_USER_ROOT = Path("/mnt/nas/zhiweiw").resolve()
PROJECT_ROOT = (NAS_USER_ROOT / "projects" / "embodied_sim").resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import mujoco
import numpy as np
from PIL import Image, ImageEnhance

from envs.mujoco_assets import (
    TIENKUNG_MESH_DIR,
    TIENKUNG_UPSTREAM_XML,
    _prepare_clean_tienkung_tree,
)
from envs.mujoco_sim2sim import (
    TIENKUNG_DEFAULT_DOF_POS,
    TIENKUNG_MUJOCO_JOINTS,
    NameIndexedTiangongRunner,
)

TIENKUNG_POLICY = Path("/mnt/nas/zhiweiw/envs/tienkung_lab/Exported_policy/walk.pt")
GO2_MENAGERIE_DIR = PROJECT_ROOT / "assets" / "robots" / "go2_mjcf"
GO2_MENAGERIE_XML = GO2_MENAGERIE_DIR / "go2.xml"
PBR_ROOT = PROJECT_ROOT / "assets" / "pbr_textures"
MJCF_PNG_CACHE = PBR_ROOT / "_mjcf_png"
REPLAY_XML_DIR = PROJECT_ROOT / "assets" / "mjcf" / "replays_3d"

FRAME_W = 640
FRAME_H = 360
STILL_W = 1280
STILL_H = 720
FPS = 20
FRAME_DT = 1.0 / FPS
CANONICAL_DRY_MU = 0.85
CANONICAL_WET_MU = 0.20
CANONICAL_MUD_MU = 0.45
CANONICAL_MUD_SOLREF = "0.055 1.25"
CANONICAL_MUD_SOLIMP = "0.72 0.94 0.020"
REQUIRED_REPLAY_KEYS = ("tiangong_walk", "go2_trot", "agv_blind_skid", "agv_probe")
STILL_PROVENANCE = (
    "MuJoCo 3.3.2 3D EGL (Poly Haven 2K PBR + real 3D robot meshes; "
    "preview while Isaac RTX awaits >=4096 MiB GPU headroom)"
)


def _enforce_nas_path(path: Path) -> Path:
    cur = Path(path)
    for part in [cur, *cur.parents]:
        if part == NAS_USER_ROOT:
            break
        if part.is_symlink():
            raise ValueError(f"Refusing symlink path component: '{part}'")
    resolved = cur.resolve()
    if resolved != NAS_USER_ROOT and NAS_USER_ROOT not in resolved.parents:
        raise ValueError(f"Path '{resolved}' escapes '{NAS_USER_ROOT}'.")
    return resolved


def _ensure_mjcf_pbr_pngs() -> Dict[str, Path]:
    """Convert cached Poly Haven 2K JPG diffuse maps to 512x512 PNGs for MuJoCo's PNG loader."""
    _enforce_nas_path(MJCF_PNG_CACHE).mkdir(parents=True, exist_ok=True)
    specs = {
        "asphalt": ("asphalt_02", 0.92),
        "wet_stone": ("cobblestone_floor_05", 0.62),
        "mud": ("brown_mud_02", 0.90),
        "grass": ("grass_path_2", 0.84),
        "concrete": ("concrete_floor_02", 0.94),
        "cardboard": ("cardboard_box_01", 0.94),
        "corrugated": ("corrugated_iron", 0.82),
    }
    out_paths: Dict[str, Path] = {}
    for key, (tex_id, brightness) in specs.items():
        src = (PBR_ROOT / tex_id / "diffuse.jpg").resolve()
        if not src.is_file() or src.stat().st_size <= 0:
            raise FileNotFoundError(
                f"Missing Poly Haven texture '{src}'. Run `scripts/fetch_realistic_assets.py` first."
            )
        dst = _enforce_nas_path(MJCF_PNG_CACHE / f"{key}.png")
        if not dst.is_file() or dst.stat().st_size <= 0:
            with Image.open(src) as im:
                rgb = im.convert("RGB").resize((512, 512), Image.LANCZOS)
                if abs(brightness - 1.0) > 1e-3:
                    rgb = ImageEnhance.Brightness(rgb).enhance(brightness)
                tmp = _enforce_nas_path(dst.parent / f".{dst.name}.part.{os.getpid()}.png")
                rgb.save(tmp, format="PNG")
                os.replace(tmp, dst)
        out_paths[key] = dst
    return out_paths


def _ensure_mjcf_pbr_pngs_hires() -> Dict[str, Path]:
    """Convert cached Poly Haven 2K JPG diffuse maps to crisp 1024x1024 PNGs for 1280x720 3D stills."""
    hi_dir = _enforce_nas_path(MJCF_PNG_CACHE / "hi1024")
    hi_dir.mkdir(parents=True, exist_ok=True)
    # (tex_id, rgb_gain_tuple) for natural, grounded outdoor albedo balance
    specs = {
        "asphalt": ("asphalt_02", (0.86, 0.87, 0.89)),
        "wet_stone": ("cobblestone_floor_05", (0.50, 0.53, 0.58)),
        "mud": ("brown_mud_02", (0.90, 0.84, 0.78)),
        "grass": ("grass_path_2", (0.76, 0.86, 0.70)),
        "concrete": ("concrete_floor_02", (0.98, 0.99, 1.01)),
        "rock": ("rocky_terrain_02", (0.78, 0.76, 0.75)),
        "cardboard": ("cardboard_box_01", (0.94, 0.93, 0.91)),
        "corrugated": ("corrugated_iron", (0.86, 0.88, 0.91)),
    }
    out_paths: Dict[str, Path] = {}
    for key, (tex_id, rgb_gain) in specs.items():
        src = _enforce_nas_path(PBR_ROOT / tex_id / "diffuse.jpg")
        if not src.is_file() or src.stat().st_size <= 0:
            raise FileNotFoundError(
                f"Missing Poly Haven texture '{src}'. Run `scripts/fetch_realistic_assets.py` first."
            )
        dst = _enforce_nas_path(hi_dir / f"{key}_v2.png")
        if not dst.is_file() or dst.stat().st_size <= 0:
            with Image.open(src) as im:
                arr = np.asarray(im.convert("RGB").resize((1024, 1024), Image.LANCZOS), dtype=np.float32)
                if key == "rock":
                    # Neutralize mossy-olive cast on quarry stones for realistic grey-brown granite
                    gray = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
                    arr = 0.72 * gray[..., None] + 0.28 * arr
                gain = np.asarray(rgb_gain, dtype=np.float32)[None, None, :]
                arr = np.clip(arr * gain, 0.0, 255.0).astype(np.uint8)
                tmp = _enforce_nas_path(dst.parent / f".{dst.name}.part.{os.getpid()}.png")
                Image.fromarray(arr, mode="RGB").save(tmp, format="PNG")
                os.replace(tmp, dst)
        out_paths[key] = dst
    return out_paths


def _visual_block_xml() -> str:
    return f"""
  <visual>
    <global offwidth="{FRAME_W}" offheight="{FRAME_H}" fovy="45"/>
    <quality shadowsize="4096" offsamples="4"/>
    <headlight diffuse="0.30 0.32 0.36" ambient="0.20 0.22 0.25" specular="0.14 0.14 0.14"/>
    <rgba haze="0.74 0.80 0.88 1"/>
    <map fogstart="1.4" fogend="4.5" shadowclip="0.25" znear="0.002" zfar="12.0"/>
  </visual>"""


def _terrain_assets_xml(pngs: Dict[str, Path]) -> str:
    return f"""
    <texture type="skybox" builtin="gradient" rgb1="0.44 0.63 0.88" rgb2="0.82 0.87 0.93" width="512" height="512"/>
    <texture name="tex_asphalt" type="2d" file="{pngs['asphalt']}"/>
    <texture name="tex_wet_stone" type="2d" file="{pngs['wet_stone']}"/>
    <texture name="tex_mud" type="2d" file="{pngs['mud']}"/>
    <texture name="tex_grass" type="2d" file="{pngs['grass']}"/>
    <texture name="tex_concrete" type="2d" file="{pngs['concrete']}"/>
    <texture name="tex_cardboard" type="2d" file="{pngs['cardboard']}"/>
    <texture name="tex_corrugated" type="2d" file="{pngs['corrugated']}"/>

    <material name="mat_asphalt" texture="tex_asphalt" texrepeat="0.45 0.45" texuniform="true"
              reflectance="0.02" shininess="0.12" specular="0.10"/>
    <material name="mat_wet_stone" texture="tex_wet_stone" texrepeat="0.90 0.90" texuniform="true"
              reflectance="0.32" shininess="0.88" specular="0.78"/>
    <material name="mat_mud" texture="tex_mud" texrepeat="0.65 0.65" texuniform="true"
              reflectance="0.06" shininess="0.22" specular="0.16"/>
    <material name="mat_grass" texture="tex_grass" texrepeat="0.48 0.48" texuniform="true"
              reflectance="0.0" shininess="0.05" specular="0.04"/>
    <material name="mat_concrete" texture="tex_concrete" texrepeat="0.40 0.40" texuniform="true"
              reflectance="0.04" shininess="0.18" specular="0.14"/>
    <material name="mat_cardboard" texture="tex_cardboard" texrepeat="1.2 1.2" texuniform="true"
              reflectance="0.0" shininess="0.08" specular="0.06"/>
    <material name="mat_corrugated" texture="tex_corrugated" texrepeat="0.7 0.7" texuniform="true"
              reflectance="0.12" shininess="0.45" specular="0.38"/>
    <material name="mat_steel_dark" rgba="0.16 0.18 0.21 1" reflectance="0.14" shininess="0.55" specular="0.45"/>
    <material name="mat_alu_light" rgba="0.62 0.65 0.69 1" reflectance="0.24" shininess="0.70" specular="0.65"/>
    <material name="mat_rubber" rgba="0.09 0.09 0.10 1" reflectance="0.01" shininess="0.08" specular="0.06"/>
    <material name="mat_tiangong_shell" rgba="0.76 0.79 0.83 1" reflectance="0.16" shininess="0.58" specular="0.52"/>
    <material name="mat_tiangong_joint" rgba="0.24 0.27 0.31 1" reflectance="0.10" shininess="0.42" specular="0.35"/>"""


def _outdoor_lights_and_terrain_xml(
    *,
    patch_x0: float = 1.05,
    patch_x1: float = 2.95,
    patch_half_y: float = 1.05,
    include_mud_zone: bool = True,
    conaffinity: int = 15,
) -> str:
    """Emit outdoor directional sun + sky fill lights + flush zero-overlap canonical-physics terrain.

    All terrain geoms strictly enforce `priority="2"` and canonical friction coefficients
    (`dry_asphalt=0.85`, `wet_stone=0.20`, `mud_soil=0.45` with compliant solref/solimp)
    so terrain contact physics identically govern every robot foot/tire (`2 > 1` overrides
    Go2's `priority="1"` feet). Zero per-robot friction overrides are permitted.
    """
    dry_mu = CANONICAL_DRY_MU
    wet_mu = CANONICAL_WET_MU
    mud_mu = CANONICAL_MUD_MU

    cx_app = 0.5 * (-8.0 + patch_x0)
    hx_app = 0.5 * (patch_x0 - (-8.0))
    cx_pat = 0.5 * (patch_x0 + patch_x1)
    hx_pat = 0.5 * (patch_x1 - patch_x0)
    side_hy = 0.5 * (5.0 - patch_half_y)
    side_cy = 0.5 * (5.0 + patch_half_y)

    if include_mud_zone:
        mud_x0 = patch_x1
        mud_x1 = patch_x1 + 2.40
        cx_mud = 0.5 * (mud_x0 + mud_x1)
        hx_mud = 0.5 * (mud_x1 - mud_x0)
        mud_hy = 1.65
        m_side_hy = 0.5 * (5.0 - mud_hy)
        m_side_cy = 0.5 * (5.0 + mud_hy)
        cx_exit = 0.5 * (mud_x1 + 18.0)
        hx_exit = 0.5 * (18.0 - mud_x1)
        mid_zone_xml = f"""
    <geom name="mud_soil_pit" type="box" pos="{cx_mud:.4f} 0.0 -0.05" size="{hx_mud:.4f} {mud_hy:.4f} 0.05"
          material="mat_mud" condim="3" friction="{mud_mu:.3f} 0.006 0.0005"
          solref="{CANONICAL_MUD_SOLREF}" solimp="{CANONICAL_MUD_SOLIMP}"
          priority="2" contype="1" conaffinity="{conaffinity}"/>
    <geom name="mud_side_n" type="box" pos="{cx_mud:.4f} {m_side_cy:.4f} -0.05" size="{hx_mud:.4f} {m_side_hy:.4f} 0.05"
          material="mat_concrete" condim="3" friction="{dry_mu:.3f} 0.005 0.0005" priority="2" contype="1" conaffinity="{conaffinity}"/>
    <geom name="mud_side_s" type="box" pos="{cx_mud:.4f} {-m_side_cy:.4f} -0.05" size="{hx_mud:.4f} {m_side_hy:.4f} 0.05"
          material="mat_concrete" condim="3" friction="{dry_mu:.3f} 0.005 0.0005" priority="2" contype="1" conaffinity="{conaffinity}"/>
    <geom name="ground_exit" type="box" pos="{cx_exit:.4f} 0.0 -0.05" size="{hx_exit:.4f} 5.0 0.05"
          material="mat_concrete" condim="3" friction="{dry_mu:.3f} 0.005 0.0005" priority="2" contype="1" conaffinity="{conaffinity}"/>"""
    else:
        cx_exit = 0.5 * (patch_x1 + 18.0)
        hx_exit = 0.5 * (18.0 - patch_x1)
        mid_zone_xml = f"""
    <geom name="ground_exit" type="box" pos="{cx_exit:.4f} 0.0 -0.05" size="{hx_exit:.4f} 5.0 0.05"
          material="mat_asphalt" condim="3" friction="{dry_mu:.3f} 0.005 0.0005" priority="2" contype="1" conaffinity="{conaffinity}"/>"""

    return f"""
    <light name="sun_key" directional="true" pos="6 -8 14" dir="-0.36 0.46 -0.81"
           diffuse="0.96 0.92 0.85" specular="0.45 0.43 0.40" castshadow="true"/>
    <light name="sky_fill" directional="true" pos="-6 7 10" dir="0.34 -0.44 -0.83"
           diffuse="0.28 0.34 0.42" specular="0.06 0.06 0.06" castshadow="false"/>

    <!-- Flush zero-overlap multi-material terrain (unified priority=2, canonical dry=0.85 / wet=0.20 / mud=0.45) -->
    <geom name="ground_approach" type="box" pos="{cx_app:.4f} 0.0 -0.05" size="{hx_app:.4f} 5.0 0.05"
          material="mat_asphalt" condim="3" friction="{dry_mu:.3f} 0.005 0.0005" priority="2" contype="1" conaffinity="{conaffinity}"/>
    <geom name="test_patch" type="box" pos="{cx_pat:.4f} 0.0 -0.05" size="{hx_pat:.4f} {patch_half_y:.4f} 0.05"
          material="mat_wet_stone" condim="3" friction="{wet_mu:.3f} 0.005 0.0005" priority="2" contype="1" conaffinity="{conaffinity}"/>
    <geom name="bypass_deck_north" type="box" pos="{cx_pat:.4f} {side_cy:.4f} -0.05" size="{hx_pat:.4f} {side_hy:.4f} 0.05"
          material="mat_asphalt" condim="3" friction="{dry_mu:.3f} 0.005 0.0005" priority="2" contype="1" conaffinity="{conaffinity}"/>
    <geom name="bypass_deck_south" type="box" pos="{cx_pat:.4f} {-side_cy:.4f} -0.05" size="{hx_pat:.4f} {side_hy:.4f} 0.05"
          material="mat_asphalt" condim="3" friction="{dry_mu:.3f} 0.005 0.0005" priority="2" contype="1" conaffinity="{conaffinity}"/>
    {mid_zone_xml}

    <!-- Curbs, grass verges, outer continuous horizon apron, and background freight props -->
    <geom name="outer_horizon_apron" type="plane" pos="5.0 0.0 -0.09" size="40 40 0.1" material="mat_grass" contype="0" conaffinity="0"/>
    <geom name="curb_n" type="box" pos="5.0 5.08 0.03" size="13.0 0.08 0.04" material="mat_concrete" contype="0" conaffinity="0"/>
    <geom name="curb_s" type="box" pos="5.0 -5.08 0.03" size="13.0 0.08 0.04" material="mat_concrete" contype="0" conaffinity="0"/>
    <geom name="verge_n" type="box" pos="5.0 9.6 -0.04" size="13.0 4.45 0.05" material="mat_grass" contype="0" conaffinity="0"/>
    <geom name="verge_s" type="box" pos="5.0 -9.6 -0.04" size="13.0 4.45 0.05" material="mat_grass" contype="0" conaffinity="0"/>

    <!-- Background warehouse crates & loading columns (off-corridor, visual only) -->
    <geom name="prop_steel_crate_1" type="box" pos="2.8 3.35 0.55" size="0.62 0.45 0.55" material="mat_corrugated" contype="0" conaffinity="0"/>
    <geom name="prop_cardboard_1" type="box" pos="2.55 3.30 1.38" size="0.34 0.34 0.28" material="mat_cardboard" contype="0" conaffinity="0"/>
    <geom name="prop_cardboard_2" type="box" pos="3.12 3.38 1.32" size="0.24 0.28 0.22" material="mat_cardboard" contype="0" conaffinity="0"/>
    <geom name="prop_bay_pillar_1" type="box" pos="5.8 3.65 1.80" size="0.09 0.09 1.80" material="mat_steel_dark" contype="0" conaffinity="0"/>
    <geom name="prop_bay_pillar_2" type="box" pos="9.5 3.65 1.80" size="0.09 0.09 1.80" material="mat_steel_dark" contype="0" conaffinity="0"/>
    <geom name="prop_canopy_beam" type="box" pos="7.65 4.30 3.62" size="2.20 0.85 0.08" material="mat_corrugated" contype="0" conaffinity="0"/>"""


def _measure_wet_stone_contacts(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    patch_gid: int,
    slip_gids: Optional[set] = None,
    jacp_buf: Optional[np.ndarray] = None,
) -> Tuple[List[float], float]:
    """Inspect active MuJoCo contacts against `test_patch` (`patch_gid`).

    Returns `(observed_mus, max_tangential_slip_mps)` where `observed_mus` captures
    `con.friction[0]` for every robot contact against `test_patch`, and
    `max_tangential_slip_mps` computes exact rigid-body tangential slip speed at contact
    points for `slip_gids` (or all robot geoms touching `patch_gid` when `slip_gids` is None).
    """
    mus: List[float] = []
    max_slip = 0.0
    if jacp_buf is None:
        jacp_buf = np.zeros((3, model.nv), dtype=np.float64)
    for ci in range(int(data.ncon)):
        con = data.contact[ci]
        g1, g2 = int(con.geom1), int(con.geom2)
        if g1 == patch_gid:
            other = g2
        elif g2 == patch_gid:
            other = g1
        else:
            continue
        mus.append(float(con.friction[0]))
        if slip_gids is None or other in slip_gids:
            bid = int(model.geom_bodyid[other])
            mujoco.mj_jac(model, data, jacp_buf, None, con.pos, bid)
            v_pt = jacp_buf @ data.qvel
            n_hat = con.frame[:3]
            v_tan = v_pt - float(np.dot(v_pt, n_hat)) * n_hat
            slip_spd = float(np.linalg.norm(v_tan))
            if slip_spd > max_slip:
                max_slip = slip_spd
    return mus, max_slip


def _verify_observed_wet_mu(label: str, wet_contact_steps: int, wet_contact_mus: List[float]) -> float:
    """Fail-closed verification that robot contacted wet_stone at exact canonical mu=0.20."""
    if wet_contact_steps < 20 or len(wet_contact_mus) < 20:
        raise RuntimeError(
            f"[{label}] Fail-closed wet-stone contact check failed: "
            f"wet_contact_steps={wet_contact_steps} (<20), samples={len(wet_contact_mus)}"
        )
    max_dev = max(abs(m - CANONICAL_WET_MU) for m in wet_contact_mus)
    mean_mu = float(np.mean(wet_contact_mus))
    if max_dev >= 1e-3 or abs(mean_mu - CANONICAL_WET_MU) >= 1e-3:
        raise RuntimeError(
            f"[{label}] Fail-closed wet-stone friction mismatch: "
            f"mean_mu={mean_mu:.5f}, max_dev={max_dev:.5f} (expected {CANONICAL_WET_MU:.2f} +/- 1e-3)"
        )
    return round(mean_mu, 5)


def _save_and_verify_gif(frames: List[np.ndarray], out_gif: Path) -> Dict[str, object]:
    """Quantize and atomically save `640x360` 20 fps GIF and run strict integrity checks."""
    safe_gif = _enforce_nas_path(out_gif)
    safe_gif.parent.mkdir(parents=True, exist_ok=True)
    if len(frames) < 20:
        raise RuntimeError(f"Too few replay frames ({len(frames)}) for '{safe_gif.name}'")

    pil_frames: List[Image.Image] = []
    frame_means: List[float] = []
    diffs: List[float] = []
    prev_arr: Optional[np.ndarray] = None

    for fr in frames:
        if fr.shape != (FRAME_H, FRAME_W, 3):
            raise RuntimeError(f"Unexpected frame shape {fr.shape}, expected ({FRAME_H}, {FRAME_W}, 3)")
        m = float(np.mean(fr))
        frame_means.append(m)
        if prev_arr is not None:
            diffs.append(float(np.mean(np.abs(fr.astype(np.float32) - prev_arr.astype(np.float32)))))
        prev_arr = fr
        pil_frames.append(
            Image.fromarray(fr, mode="RGB").quantize(
                colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE
            )
        )

    min_mean = float(min(frame_means))
    mean_diff = float(np.mean(diffs)) if diffs else 0.0
    mid_diff = float(
        np.mean(np.abs(frames[len(frames) // 2].astype(np.float32) - frames[0].astype(np.float32)))
    )
    if min_mean < 15.0:
        raise RuntimeError(f"Black/dark frame detected in '{safe_gif.name}' (min_mean={min_mean:.2f})")
    if mean_diff < 0.30 or mid_diff < 2.5:
        raise RuntimeError(
            f"Static/frozen replay detected in '{safe_gif.name}' (mean_diff={mean_diff:.3f}, mid_diff={mid_diff:.3f})"
        )

    tmp_gif = _enforce_nas_path(safe_gif.parent / f".{safe_gif.name}.part.{os.getpid()}.gif")
    pil_frames[0].save(
        tmp_gif,
        format="GIF",
        save_all=True,
        append_images=pil_frames[1:],
        duration=int(round(1000.0 / FPS)),
        loop=0,
        optimize=False,
    )
    os.replace(tmp_gif, safe_gif)

    # Re-open saved GIF to verify decoding & frame count
    with Image.open(safe_gif) as check_im:
        w, h = check_im.size
        n_fr = getattr(check_im, "n_frames", 1)
    size_bytes = safe_gif.stat().st_size
    if (w, h) != (FRAME_W, FRAME_H) or n_fr != len(frames) or size_bytes < 40_000:
        raise RuntimeError(
            f"GIF verification failed for '{safe_gif}': size={size_bytes}B, wh={(w, h)}, n_frames={n_fr}/{len(frames)}"
        )

    sha = hashlib.sha256(safe_gif.read_bytes()).hexdigest()
    return {
        "file": safe_gif.name,
        "path": str(safe_gif),
        "width": w,
        "height": h,
        "fps": FPS,
        "n_frames": n_fr,
        "duration_s": round(n_fr / FPS, 2),
        "size_bytes": size_bytes,
        "min_frame_luminance_mean": round(min_mean, 2),
        "mean_interframe_abs_diff": round(mean_diff, 3),
        "sha256": sha,
    }


def _make_render_scene_option() -> mujoco.MjvOption:
    opt = mujoco.MjvOption()
    # Show visual groups 0, 1, 2; hide collision-only group 3
    opt.geomgroup[0] = 1
    opt.geomgroup[1] = 1
    opt.geomgroup[2] = 1
    opt.geomgroup[3] = 0
    # Disable constraint-island debug recoloring (enabled by default in MuJoCo 3.3.2 MjvOption)
    opt.flags[mujoco.mjtVisFlag.mjVIS_ISLAND] = 0
    return opt


# ---------------------------------------------------------------------------
# Replay 1: Tiangong 2.0 (`tienkung2_lite` 3D STL meshes + `walk.pt`)
# ---------------------------------------------------------------------------

def render_tiangong_walk_replay(out_gif: Path, pngs: Dict[str, Path]) -> Dict[str, object]:
    """Render 5.5 s (110 frames @ 20 fps) 3D Tiangong walking from dry asphalt (mu=0.85) onto wet stone (mu=0.20)."""
    print("[REPLAY 1/4] Rendering 3D Tiangong 2.0 (`tienkung2_lite` + `walk.pt` onto mu=0.20 wet stone)...")
    tree = _prepare_clean_tienkung_tree(floor_mu=CANONICAL_DRY_MU)
    root = tree.getroot()

    # Inject high-quality visual settings (640x360, 4096px shadows, 4x MSAA)
    for old_vis in list(root.findall("visual")):
        root.remove(old_vis)
    root.insert(1, ET.fromstring(_visual_block_xml()))

    asset_el = root.find("asset")
    if asset_el is None:
        asset_el = ET.SubElement(root, "asset")
    for el in list(asset_el):
        if el.tag == "texture" and el.attrib.get("type") == "skybox":
            asset_el.remove(el)
        elif el.attrib.get("name") in ("groundplane", "texplane", "matplane"):
            asset_el.remove(el)
    for el in list(ET.fromstring(f"<tmp>{_terrain_assets_xml(pngs)}</tmp>")):
        asset_el.append(el)

    worldbody = root.find("worldbody")
    for el in list(worldbody):
        if el.tag == "light" or (el.tag == "geom" and el.attrib.get("name") == "floor"):
            worldbody.remove(el)

    terrain_els = list(
        ET.fromstring(
            "<tmp>"
            + _outdoor_lights_and_terrain_xml(
                patch_x0=1.25,
                patch_x1=3.15,
                patch_half_y=1.15,
                include_mud_zone=True,
            )
            + "</tmp>"
        )
    )
    for idx, el in enumerate(terrain_els):
        worldbody.insert(idx, el)

    # Match Gate 4 exact flat box soles (priority=0 so terrain priority=2 governs) + tune visual STL materials
    tk_body = worldbody.find("body[@name='Base_link']")
    if tk_body is not None:
        for geom in tk_body.iter("geom"):
            gname = geom.attrib.get("name", "")
            if gname in {"toe1_left", "toe1_right"}:
                geom.set("type", "box")
                geom.set("pos", "0.035 0 -0.042")
                geom.set("quat", "1 0 0 0")
                geom.set("size", "0.115 0.040 0.015")
                geom.set("friction", f"{CANONICAL_DRY_MU:.4f} 0.005 0.0001")
                geom.attrib.pop("priority", None)
                geom.set("group", "3")
            elif gname in {"toe2_left", "toe2_right"}:
                geom.set("contype", "0")
                geom.set("conaffinity", "0")
                geom.set("group", "3")
            elif geom.attrib.get("type") == "mesh":
                mname = geom.attrib.get("mesh", "").lower()
                geom.attrib.pop("rgba", None)
                if any(k in mname for k in ("hip_roll", "hip_pitch", "ankle", "shoulder_roll", "shoulder_pitch")):
                    geom.set("material", "mat_tiangong_joint")
                else:
                    geom.set("material", "mat_tiangong_shell")
                geom.set("group", "1")
            else:
                geom.set("group", "3")

    _enforce_nas_path(REPLAY_XML_DIR).mkdir(parents=True, exist_ok=True)
    xml_path = _enforce_nas_path(REPLAY_XML_DIR / "replay_tiangong_walk.xml")
    ET.indent(tree, space="  ")
    tree.write(xml_path, encoding="utf-8", xml_declaration=False)

    import torch
    from envs.mujoco_sim2sim import TIENKUNG_ISAAC_TO_MUJOCO

    runner = NameIndexedTiangongRunner(xml_path, TIENKUNG_POLICY, disable_sensor_noise=True)
    runner.reset(init_xy=(0.0, 0.0), seed=0)

    patch_gid = mujoco.mj_name2id(runner.model, mujoco.mjtObj.mjOBJ_GEOM, "test_patch")
    foot_gids = {
        mujoco.mj_name2id(runner.model, mujoco.mjtObj.mjOBJ_GEOM, "toe1_left"),
        mujoco.mj_name2id(runner.model, mujoco.mjtObj.mjOBJ_GEOM, "toe1_right"),
    }
    if patch_gid < 0 or any(g < 0 for g in foot_gids):
        raise RuntimeError("Missing test_patch or Tiangong foot geom IDs in replay_tiangong_walk.xml")

    renderer = mujoco.Renderer(runner.model, height=FRAME_H, width=FRAME_W)
    scene_opt = _make_render_scene_option()
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance = 3.05
    cam.elevation = -15.5
    cam.azimuth = 136.0

    duration_s = 5.5
    n_policy_steps = int(round(duration_s / runner.policy_dt))
    dt_sim = float(runner.model.opt.timestep)
    jacp_buf = np.zeros((3, runner.model.nv), dtype=np.float64)
    frames: List[np.ndarray] = []
    next_frame_t = 0.0
    cmd = np.array([0.60, 0.0, 0.0], dtype=np.float64)

    wet_contact_steps = 0
    wet_contact_mus: List[float] = []
    max_wet_foot_slip_mps = 0.0
    wet_slip_integral_m = 0.0
    min_z_before_wet = float("inf")
    max_x_m = 0.0
    fell_on_wet_stone = False
    fall_time_s: Optional[float] = None
    observed_terrains: List[str] = ["dry_asphalt"]

    with torch.no_grad():
        for _ in range(n_policy_steps):
            obs = runner._get_obs(cmd)
            act = runner.policy(torch.from_numpy(obs.copy())).numpy()[:20]
            runner.action = np.clip(act, -runner.clip_act, runner.clip_act)
            target_mj = runner.action[TIENKUNG_ISAAC_TO_MUJOCO] * runner.action_scale + TIENKUNG_DEFAULT_DOF_POS

            for _ in range(runner.decimation):
                for aid, val in zip(runner.act_ids, target_mj):
                    runner.data.ctrl[aid] = val
                mujoco.mj_step(runner.model, runner.data)

                bpos = runner.data.xpos[runner.base_body_id]
                bx, bz = float(bpos[0]), float(bpos[2])
                if bx > max_x_m:
                    max_x_m = bx
                if bx < 1.15:
                    if bz < min_z_before_wet:
                        min_z_before_wet = bz

                mus_step, foot_slip = _measure_wet_stone_contacts(
                    runner.model, runner.data, patch_gid, slip_gids=foot_gids, jacp_buf=jacp_buf
                )
                if mus_step:
                    wet_contact_steps += 1
                    wet_contact_mus.extend(mus_step)
                    if "wet_stone" not in observed_terrains:
                        observed_terrains.append("wet_stone")
                    if foot_slip > max_wet_foot_slip_mps:
                        max_wet_foot_slip_mps = foot_slip
                    wet_slip_integral_m += foot_slip * dt_sim

                if bx >= 3.15 and "mud_soil" not in observed_terrains:
                    observed_terrains.append("mud_soil")

                if not fell_on_wet_stone and bz < 0.55 and (wet_contact_steps > 0 or bx >= 1.15):
                    fell_on_wet_stone = True
                    fall_time_s = round(float(runner.data.time), 3)

            runner.step_count += 1
            t_phase = runner.step_count * runner.policy_dt / runner.gait_cycle
            runner.gait_phase[0] = (t_phase + runner.phase_offset[0]) % 1.0
            runner.gait_phase[1] = (t_phase + runner.phase_offset[1]) % 1.0

            if runner.data.time + 1e-6 >= next_frame_t and len(frames) < int(round(duration_s * FPS)):
                bpos = runner.data.xpos[runner.base_body_id]
                look_z = float(np.clip(float(bpos[2]) + 0.02, 0.42, 0.88))
                cam.lookat[:] = [float(bpos[0]) + 0.22, float(bpos[1]), look_z]
                renderer.update_scene(runner.data, camera=cam, scene_option=scene_opt)
                frames.append(renderer.render().copy())
                next_frame_t += FRAME_DT

    final_x = float(runner.data.xpos[runner.base_body_id][0])
    final_z = float(runner.data.xpos[runner.base_body_id][2])
    renderer.close()

    observed_wet_mu = _verify_observed_wet_mu("tiangong_walk", wet_contact_steps, wet_contact_mus)
    if not math.isfinite(min_z_before_wet) or min_z_before_wet < 0.85:
        raise RuntimeError(
            f"Tiangong unstable before entering wet_stone: min_z_before_wet={min_z_before_wet:.3f} (< 0.85 m)"
        )
    if max_x_m < 1.60:
        raise RuntimeError(f"Tiangong failed to advance cleanly onto wet_stone: max_x_m={max_x_m:.3f} (< 1.60 m)")

    info = _save_and_verify_gif(frames, out_gif)
    info["surface_mu_dry"] = CANONICAL_DRY_MU
    info["surface_mu_wet"] = CANONICAL_WET_MU
    info["observed_wet_contact_mu"] = observed_wet_mu
    info["wet_contact_steps"] = int(wet_contact_steps)
    info["max_x_m"] = round(max_x_m, 3)
    info["final_x_m"] = round(final_x, 3)
    info["final_z_m"] = round(final_z, 3)
    info["max_wet_foot_slip_mps"] = round(max_wet_foot_slip_mps, 3)
    info["wet_slip_integral_m"] = round(wet_slip_integral_m, 3)
    info["fell_on_wet_stone"] = bool(fell_on_wet_stone)
    info["fall_time_s"] = fall_time_s
    info["terrains_traversed"] = observed_terrains
    print(
        f"  [OK] {out_gif.name}: {info['n_frames']}f, {info['size_bytes']//1024} KB, "
        f"wet_mu={observed_wet_mu:.3f} ({wet_contact_steps} steps), max_x={max_x_m:.2f}m, "
        f"final_z={final_z:.2f}m, peak_slip={max_wet_foot_slip_mps:.2f} m/s, "
        f"slip_int={wet_slip_integral_m:.2f}m, fell={fell_on_wet_stone} (t={fall_time_s}s)"
    )
    return info


# ---------------------------------------------------------------------------
# Replay 2: Unitree Go2 (`mujoco_menagerie` 16 `.obj` meshes trotting)
# ---------------------------------------------------------------------------

def render_go2_trot_replay(out_gif: Path, pngs: Dict[str, Path]) -> Dict[str, object]:
    """Render 5.5 s (110 frames @ 20 fps) 3D Menagerie Go2 trotting from dry asphalt (mu=0.85) onto wet stone (mu=0.20)."""
    print("[REPLAY 2/4] Rendering 3D Unitree Go2 (`mujoco_menagerie` 16 .obj meshes onto mu=0.20 wet stone)...")
    tree = ET.parse(str(GO2_MENAGERIE_XML))
    root = tree.getroot()

    default_el = root.find("default")
    asset_el = root.find("asset")
    worldbody_el = root.find("worldbody")
    actuator_el = root.find("actuator")

    # Tone Go2 pure white slightly down so daylight sun lighting stays natural
    for mat_el in asset_el.findall("material"):
        if mat_el.attrib.get("name") == "white":
            mat_el.attrib["rgba"] = "0.86 0.87 0.89 1"
        elif mat_el.attrib.get("name") == "metal":
            mat_el.attrib["rgba"] = "0.74 0.77 0.80 1"

    go2_assets_xml = "\n    ".join(ET.tostring(el, encoding="unicode") for el in asset_el)
    go2_body_el = worldbody_el.find("body")
    go2_body_el.attrib["pos"] = "0 0 0.34"
    go2_act_xml = "\n    ".join(ET.tostring(el, encoding="unicode") for el in actuator_el)
    meshdir = (GO2_MENAGERIE_DIR / "assets").resolve()

    xml = f"""<mujoco model="go2_menagerie_realistic_3d_replay">
  <compiler angle="radian" meshdir="{meshdir}" autolimits="true"/>
  <option timestep="0.002" cone="elliptic" impratio="100" iterations="50"/>
{_visual_block_xml()}
  {ET.tostring(default_el, encoding="unicode")}
  <asset>
{_terrain_assets_xml(pngs)}
    {go2_assets_xml}
  </asset>
  <worldbody>
{_outdoor_lights_and_terrain_xml(patch_x0=0.25, patch_x1=1.65, patch_half_y=1.05, include_mud_zone=True)}
    {ET.tostring(go2_body_el, encoding="unicode")}
  </worldbody>
  <actuator>
    {go2_act_xml}
  </actuator>
</mujoco>
"""
    _enforce_nas_path(REPLAY_XML_DIR).mkdir(parents=True, exist_ok=True)
    xml_path = _enforce_nas_path(REPLAY_XML_DIR / "replay_go2_trot.xml")
    xml_path.write_text(xml, encoding="utf-8")

    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)

    legs = ("FL", "FR", "RL", "RR")
    nom = {
        "FL": (0.04, 0.80, -1.56),
        "FR": (-0.04, 0.80, -1.56),
        "RL": (0.04, 0.84, -1.58),
        "RR": (-0.04, 0.84, -1.58),
    }
    jnt_qadr: Dict[Tuple[str, str], int] = {}
    jnt_vadr: Dict[Tuple[str, str], int] = {}
    act_id: Dict[Tuple[str, str], int] = {}
    for leg in legs:
        for jt in ("hip", "thigh", "calf"):
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{leg}_{jt}_joint")
            aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{leg}_{jt}")
            jnt_qadr[(leg, jt)] = int(model.jnt_qposadr[jid])
            jnt_vadr[(leg, jt)] = int(model.jnt_dofadr[jid])
            act_id[(leg, jt)] = int(aid)

    patch_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "test_patch")
    calf_bids = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{leg}_calf") for leg in legs}
    foot_gids = {
        gid
        for gid in range(model.ngeom)
        if int(model.geom_bodyid[gid]) in calf_bids
        and int(model.geom_type[gid]) == int(mujoco.mjtGeom.mjGEOM_SPHERE)
        and int(model.geom_contype[gid]) != 0
    }
    if patch_gid < 0 or len(foot_gids) != 4:
        raise RuntimeError(f"Expected 4 Go2 foot sphere geoms & test_patch, got patch={patch_gid}, feet={foot_gids}")

    # Start 0.85 m west of wet_stone so Go2 reaches steady dry-asphalt trotting before crossing x=0.25
    data.qpos[0:7] = [-0.60, 0.0, 0.315, 1.0, 0.0, 0.0, 0.0]
    for leg in legs:
        for idx, jt in enumerate(("hip", "thigh", "calf")):
            data.qpos[jnt_qadr[(leg, jt)]] = nom[leg][idx]
    mujoco.mj_forward(model, data)

    base_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
    renderer = mujoco.Renderer(model, height=FRAME_H, width=FRAME_W)
    scene_opt = _make_render_scene_option()
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance = 1.65
    cam.elevation = -18.0
    cam.azimuth = 132.0

    def _pd_step(targets: Dict[Tuple[str, str], float]) -> None:
        for (leg, jt), q_des in targets.items():
            q_cur = float(data.qpos[jnt_qadr[(leg, jt)]])
            dq_cur = float(data.qvel[jnt_vadr[(leg, jt)]])
            kp = 55.0 if jt != "calf" else 65.0
            kd = 2.4 if jt != "calf" else 2.8
            lim = 45.0 if jt == "calf" else 23.5
            data.ctrl[act_id[(leg, jt)]] = float(np.clip(kp * (q_des - q_cur) - kd * dq_cur, -lim, lim))
        mujoco.mj_step(model, data)

    stand_tgts = {(leg, jt): nom[leg][i] for leg in legs for i, jt in enumerate(("hip", "thigh", "calf"))}
    for _ in range(75):
        _pd_step(stand_tgts)

    t0_rec = float(data.time)
    duration_s = 5.5
    dt = float(model.opt.timestep)
    n_steps = int(round(duration_s / dt))
    jacp_buf = np.zeros((3, model.nv), dtype=np.float64)
    frames: List[np.ndarray] = []
    next_frame_t = t0_rec
    trot_freq_hz = 2.65
    phase_offsets = {"FL": 0.0, "RR": 0.0, "FR": math.pi, "RL": math.pi}

    wet_contact_steps = 0
    wet_contact_mus: List[float] = []
    max_wet_foot_slip_mps = 0.0
    wet_slip_integral_m = 0.0
    dry_vx_samples: List[float] = []
    wet_vx_samples: List[float] = []
    max_x_m = float(data.xpos[base_bid][0])
    fell_on_wet_stone = False
    observed_terrains: List[str] = ["dry_asphalt"]

    for _ in range(n_steps):
        t_rel = float(data.time) - t0_rec
        qw, qx, qy, qz = [float(v) for v in data.qpos[3:7]]
        roll = math.atan2(2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy))
        pitch = math.asin(max(-1.0, min(1.0, 2.0 * (qw * qy - qz * qx))))
        yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        gyro_x, gyro_y, gyro_z = [float(v) for v in data.qvel[3:6]]
        y_pos = float(data.qpos[1])
        yaw_err = math.atan2(math.sin(-0.35 * y_pos - yaw), math.cos(-0.35 * y_pos - yaw))
        wz_steer = float(np.clip(1.05 * yaw_err - 0.12 * gyro_z, -0.55, 0.55))

        ramp = min(1.0, t_rel / 0.35)
        stride_amp = 0.27 * ramp
        lift_amp = 0.44 * ramp
        pitch_fb = -0.45 * pitch - 0.06 * gyro_y
        roll_fb = -0.40 * roll - 0.05 * gyro_x

        tgts: Dict[Tuple[str, str], float] = {}
        for leg in legs:
            h0, t0, c0 = nom[leg]
            phi = 2.0 * math.pi * trot_freq_hz * t_rel + phase_offsets[leg]
            s_phi = math.sin(phi)
            swing = max(0.0, s_phi)
            stance = max(0.0, -s_phi)
            side_sign = -1.0 if leg in ("FL", "RL") else +1.0
            leg_stride = stride_amp * float(np.clip(1.0 + 0.35 * side_sign * wz_steer, 0.55, 1.20))

            d_thigh = leg_stride * math.cos(phi) - (0.12 * swing) + pitch_fb
            d_calf = -lift_amp * swing + 0.06 * stance
            d_hip = roll_fb + (0.10 * wz_steer if leg in ("FL", "FR") else -0.10 * wz_steer)

            tgts[(leg, "hip")] = h0 + d_hip
            tgts[(leg, "thigh")] = t0 + d_thigh
            tgts[(leg, "calf")] = c0 + d_calf

        _pd_step(tgts)

        bpos = data.xpos[base_bid]
        bx, bz = float(bpos[0]), float(bpos[2])
        vx_now = float(data.qvel[0])
        if bx > max_x_m:
            max_x_m = bx

        mus_step, foot_slip = _measure_wet_stone_contacts(
            model, data, patch_gid, slip_gids=foot_gids, jacp_buf=jacp_buf
        )
        if mus_step:
            wet_contact_steps += 1
            wet_contact_mus.extend(mus_step)
            if "wet_stone" not in observed_terrains:
                observed_terrains.append("wet_stone")
            if foot_slip > max_wet_foot_slip_mps:
                max_wet_foot_slip_mps = foot_slip
            wet_slip_integral_m += foot_slip * dt
            wet_vx_samples.append(vx_now)
            if bz < 0.16:
                fell_on_wet_stone = True
        elif t_rel >= 0.65 and bx < 0.10:
            dry_vx_samples.append(vx_now)

        if bx >= 1.65 and "mud_soil" not in observed_terrains:
            observed_terrains.append("mud_soil")

        if float(data.time) + 1e-6 >= next_frame_t and len(frames) < int(round(duration_s * FPS)):
            cam.lookat[:] = [bx + 0.18, float(bpos[1]), float(np.clip(bz, 0.18, 0.32))]
            renderer.update_scene(data, camera=cam, scene_option=scene_opt)
            frames.append(renderer.render().copy())
            next_frame_t += FRAME_DT

    final_x = float(data.xpos[base_bid][0])
    final_z = float(data.xpos[base_bid][2])
    renderer.close()

    observed_wet_mu = _verify_observed_wet_mu("go2_trot", wet_contact_steps, wet_contact_mus)
    if max_x_m < 0.42:
        raise RuntimeError(f"Go2 failed to enter wet_stone cleanly: max_x_m={max_x_m:.3f} (< 0.42 m)")

    dry_mean_vx = float(np.mean(dry_vx_samples)) if dry_vx_samples else 0.0
    wet_mean_vx = float(np.mean(wet_vx_samples)) if wet_vx_samples else 0.0

    info = _save_and_verify_gif(frames, out_gif)
    info["surface_mu_dry"] = CANONICAL_DRY_MU
    info["surface_mu_wet"] = CANONICAL_WET_MU
    info["observed_wet_contact_mu"] = observed_wet_mu
    info["wet_contact_steps"] = int(wet_contact_steps)
    info["max_x_m"] = round(max_x_m, 3)
    info["final_x_m"] = round(final_x, 3)
    info["final_z_m"] = round(final_z, 3)
    info["dry_mean_vx_mps"] = round(dry_mean_vx, 3)
    info["wet_mean_vx_mps"] = round(wet_mean_vx, 3)
    info["max_wet_foot_slip_mps"] = round(max_wet_foot_slip_mps, 3)
    info["wet_slip_integral_m"] = round(wet_slip_integral_m, 3)
    info["fell_on_wet_stone"] = bool(fell_on_wet_stone)
    info["terrains_traversed"] = observed_terrains
    print(
        f"  [OK] {out_gif.name}: {info['n_frames']}f, {info['size_bytes']//1024} KB, "
        f"wet_mu={observed_wet_mu:.3f} ({wet_contact_steps} steps), max_x={max_x_m:.2f}m, "
        f"dry_vx={dry_mean_vx:.2f} -> wet_vx={wet_mean_vx:.2f} m/s, "
        f"peak_slip={max_wet_foot_slip_mps:.2f} m/s, slip_int={wet_slip_integral_m:.2f}m, fell={fell_on_wet_stone}"
    )
    return info


# ---------------------------------------------------------------------------
# Replay 3: Upgraded Multi-Part 3D SC2I 4WD4WS AGV Probe + Bypass Decision
# ---------------------------------------------------------------------------

def _upgraded_industrial_agv_xml(spawn_xyz=(0.0, 0.0, 0.260)) -> str:
    """Multi-part industrial 4WD4WS AGV matching exact SC2I physics + upgraded 3D visual details."""
    hx, hy = 0.325, 0.26
    wheels_xml = []
    for tag, cx, cy in (("fl", hx, hy), ("fr", hx, -hy), ("rl", -hx, hy), ("rr", -hx, -hy)):
        wheels_xml.append(
            f"""
      <geom name="agv_{tag}_strut_coil" type="cylinder" pos="{cx:.4f} {cy * 0.78:.4f} -0.02" size="0.020 0.070"
            rgba="0.58 0.18 0.12 1" contype="0" conaffinity="0"/>
      <geom name="agv_{tag}_strut_rod" type="cylinder" pos="{cx:.4f} {cy * 0.78:.4f} -0.09" size="0.011 0.050"
            material="mat_alu_light" contype="0" conaffinity="0"/>
      <body name="agv_{tag}_knuckle" pos="{cx:.4f} {cy:.4f} -0.1600">
        <inertial pos="0 0 0" mass="0.8" diaginertia="0.004 0.004 0.004"/>
        <joint name="agv_{tag}_susp" type="slide" axis="0 0 1" limited="true"
               range="-0.030 0.030" stiffness="12000" damping="300" springref="0.0"/>
        <joint name="agv_{tag}_steer" type="hinge" axis="0 0 1" limited="true"
               range="-1.5708 1.5708" damping="4.0" armature="0.05"/>
        <geom name="agv_{tag}_yoke" type="box" pos="0 0 0.045" size="0.028 0.044 0.032"
              material="mat_alu_light" contype="0" conaffinity="0"/>
        <body name="agv_{tag}_wheel_body" pos="0 0 0">
          <inertial pos="0 0 0" mass="1.2" diaginertia="0.007 0.012 0.007"/>
          <joint name="agv_{tag}_wheel" type="hinge" axis="0 1 0" limited="false" damping="0.15" armature="0.02"/>
          <geom name="agv_{tag}_tire" type="cylinder" size="0.1000 0.0300" euler="1.5707963268 0 0"
                friction="0.90 0.005 0.0005" solref="0.030 1.0" solimp="0.75 0.95 0.008"
                material="mat_rubber" contype="2" conaffinity="1"/>
          <geom name="agv_{tag}_rim" type="cylinder" size="0.058 0.032" euler="1.5707963268 0 0"
                material="mat_alu_light" contype="0" conaffinity="0"/>
          <geom name="agv_{tag}_spoke_a" type="box" size="0.050 0.033 0.009"
                material="mat_steel_dark" contype="0" conaffinity="0"/>
          <geom name="agv_{tag}_spoke_b" type="box" size="0.009 0.033 0.050"
                material="mat_steel_dark" contype="0" conaffinity="0"/>
        </body>
      </body>"""
        )

    return f"""
    <body name="agv_chassis" pos="{spawn_xyz[0]:.4f} {spawn_xyz[1]:.4f} {spawn_xyz[2]:.4f}">
      <freejoint name="agv_root"/>
      <inertial pos="0 0 0.04" mass="47.0" diaginertia="1.35 2.10 2.65"/>
      <!-- Physics-matching structural hull & bumper colliders -->
      <geom name="agv_body_box" type="box" pos="0 0 0.06" size="0.36 0.14 0.07"
            material="mat_steel_dark" contype="2" conaffinity="1" friction="0.45 0.005 0.0005"/>
      <geom name="agv_bumper" type="box" pos="0.468 0 -0.04" size="0.020 0.24 0.07"
            material="mat_alu_light" contype="2" conaffinity="1" friction="0.45 0.005 0.0005"/>
      <!-- Multi-part industrial visual bodywork (non-colliding) -->
      <geom name="agv_upper_deck" type="box" pos="0 0 0.145" size="0.41 0.22 0.016" material="mat_steel_dark" contype="0" conaffinity="0"/>
      <geom name="agv_rail_l" type="box" pos="0 0.225 0.135" size="0.42 0.014 0.021" material="mat_alu_light" contype="0" conaffinity="0"/>
      <geom name="agv_rail_r" type="box" pos="0 -0.225 0.135" size="0.42 0.014 0.021" material="mat_alu_light" contype="0" conaffinity="0"/>
      <geom name="agv_rear_bumper" type="box" pos="-0.435 0 -0.02" size="0.018 0.23 0.04" material="mat_alu_light" contype="0" conaffinity="0"/>
      <geom name="agv_safety_trim" type="box" pos="0.490 0 -0.04" size="0.004 0.21 0.018" rgba="0.72 0.44 0.10 1" contype="0" conaffinity="0"/>
      <geom name="agv_battery_pack" type="box" pos="-0.16 0 0.225" size="0.17 0.14 0.065" rgba="0.20 0.23 0.27 1" contype="0" conaffinity="0"/>
      <geom name="agv_ipc_box" type="box" pos="0.18 0 0.205" size="0.11 0.12 0.045" material="mat_steel_dark" contype="0" conaffinity="0"/>
      <geom name="agv_mast" type="cylinder" pos="0.10 0 0.34" size="0.022 0.18" rgba="0.08 0.09 0.10 1" contype="0" conaffinity="0"/>
      <geom name="agv_mast_plate" type="box" pos="0.10 0 0.49" size="0.07 0.07 0.006" material="mat_alu_light" contype="0" conaffinity="0"/>
      <geom name="agv_lidar_base" type="cylinder" pos="0.10 0 0.506" size="0.056 0.009" material="mat_steel_dark" contype="0" conaffinity="0"/>
      <geom name="agv_lidar_lens" type="cylinder" pos="0.10 0 0.540" size="0.054 0.041" rgba="0.03 0.04 0.06 1" contype="0" conaffinity="0"/>
      <geom name="agv_lidar_cap" type="cylinder" pos="0.10 0 0.584" size="0.055 0.006" material="mat_alu_light" contype="0" conaffinity="0"/>
      <geom name="agv_radar_4d" type="box" pos="0.22 0 0.31" size="0.026 0.062 0.036" rgba="0.18 0.19 0.22 1" contype="0" conaffinity="0"/>
      <geom name="agv_radar_sink" type="box" pos="0.185 0 0.31" size="0.011 0.059 0.034" material="mat_alu_light" contype="0" conaffinity="0"/>
      <geom name="agv_stereo_bar" type="box" pos="0.17 0 0.39" size="0.019 0.082 0.018" material="mat_steel_dark" contype="0" conaffinity="0"/>
      {"".join(wheels_xml)}
    </body>"""


def _build_agv_replay_xml(
    model_name: str,
    pngs: Dict[str, Path],
    *,
    patch_x0: float,
    patch_x1: float,
    spawn_xyz: Tuple[float, float, float],
    stop_line_x: Optional[float] = None,
) -> str:
    act_lines = []
    for tag in ("fl", "fr", "rl", "rr"):
        act_lines.append(
            f'    <position name="agv_{tag}_steer_act" joint="agv_{tag}_steer" kp="180" kv="18" forcerange="-45 45"/>'
        )
    for tag in ("fl", "fr", "rl", "rr"):
        act_lines.append(
            f'    <velocity name="agv_{tag}_wheel_act" joint="agv_{tag}_wheel" kv="12" forcerange="-14 14"/>'
        )
    excl_lines = [
        f'    <exclude body1="agv_chassis" body2="agv_{tag}_wheel_body"/>'
        for tag in ("fl", "fr", "rl", "rr")
    ]
    marker_xml = ""
    if stop_line_x is not None:
        # Subtle realistic weathered road stop-bar + low side reflector bollards (visual only)
        marker_xml = f"""
    <geom name="stop_bar_mark" type="box" pos="{stop_line_x:.3f} 0.0 0.002" size="0.04 1.05 0.002"
          rgba="0.76 0.74 0.70 1" contype="0" conaffinity="0"/>
    <geom name="stop_post_n" type="cylinder" pos="{stop_line_x:.3f} 1.28 0.22" size="0.032 0.22"
          rgba="0.68 0.42 0.14 1" contype="0" conaffinity="0"/>
    <geom name="stop_post_s" type="cylinder" pos="{stop_line_x:.3f} -1.28 0.22" size="0.032 0.22"
          rgba="0.68 0.42 0.14 1" contype="0" conaffinity="0"/>"""

    return f"""<mujoco model="{model_name}">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.005" iterations="50" solver="Newton" tolerance="1e-10" noslip_iterations="4">
    <flag multiccd="enable"/>
  </option>
{_visual_block_xml()}
  <asset>
{_terrain_assets_xml(pngs)}
  </asset>
  <worldbody>
{_outdoor_lights_and_terrain_xml(patch_x0=patch_x0, patch_x1=patch_x1, patch_half_y=1.05, include_mud_zone=False, conaffinity=2)}
    {marker_xml}
    {_upgraded_industrial_agv_xml(spawn_xyz=spawn_xyz)}
  </worldbody>
  <contact>
{chr(10).join(excl_lines)}
  </contact>
  <actuator>
{chr(10).join(act_lines)}
  </actuator>
</mujoco>
"""


def render_agv_blind_skid_replay(out_gif: Path, pngs: Dict[str, Path]) -> Dict[str, object]:
    """Render 6.0 s (120 frames @ 20 fps) 3D AGV driving blind onto mu=0.20 wet stone & skidding past stop line."""
    print("[REPLAY 3/4] Rendering 3D SC2I 4WD4WS AGV blind wet-stone entry + skid/overrun (mu=0.20)...")
    target_stop_x_m = 1.80
    xml = _build_agv_replay_xml(
        "agv_realistic_3d_blind_skid_replay",
        pngs,
        patch_x0=0.95,
        patch_x1=3.80,
        spawn_xyz=(-1.70, 0.0, 0.260),
        stop_line_x=target_stop_x_m,
    )
    _enforce_nas_path(REPLAY_XML_DIR).mkdir(parents=True, exist_ok=True)
    xml_path = _enforce_nas_path(REPLAY_XML_DIR / "replay_agv_blind_skid.xml")
    xml_path.write_text(xml, encoding="utf-8")

    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    chassis_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "agv_chassis")
    steer_aids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"agv_{t}_steer_act") for t in ("fl", "fr", "rl", "rr")]
    wheel_aids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"agv_{t}_wheel_act") for t in ("fl", "fr", "rl", "rr")]
    wheel_vadrs = [
        int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"agv_{t}_wheel")])
        for t in ("fl", "fr", "rl", "rr")
    ]
    tire_gids = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"agv_{t}_tire") for t in ("fl", "fr", "rl", "rr")}
    patch_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "test_patch")
    if patch_gid < 0 or any(g < 0 for g in tire_gids):
        raise RuntimeError("Missing AGV tire or test_patch geom IDs in replay_agv_blind_skid.xml")

    for _ in range(20):
        mujoco.mj_step(model, data)

    renderer = mujoco.Renderer(model, height=FRAME_H, width=FRAME_W)
    scene_opt = _make_render_scene_option()
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance = 3.15
    cam.elevation = -23.0
    cam.azimuth = 132.0

    wheel_r = 0.10
    t0_rec = float(data.time)
    duration_s = 6.0
    dt = float(model.opt.timestep)
    n_steps = int(round(duration_s / dt))
    jacp_buf = np.zeros((3, model.nv), dtype=np.float64)
    frames: List[np.ndarray] = []
    next_frame_t = t0_rec

    wet_contact_steps = 0
    wet_contact_mus: List[float] = []
    peak_wheel_slip_mps = 0.0
    wet_skid_distance_m = 0.0
    peak_yaw_drift_deg = 0.0
    braking = False
    actual_stop_x_m: Optional[float] = None
    observed_terrains: List[str] = ["dry_asphalt"]
    prev_xy = np.array([float(data.xpos[chassis_bid][0]), float(data.xpos[chassis_bid][1])], dtype=np.float64)

    for _ in range(n_steps):
        t = float(data.time) - t0_rec
        pos = data.xpos[chassis_bid]
        x_now, y_now = float(pos[0]), float(pos[1])
        vx_now, vy_now = float(data.qvel[0]), float(data.qvel[1])
        spd_xy = math.hypot(vx_now, vy_now)
        qw, qx, qy, qz = [float(v) for v in data.xquat[chassis_bid]]
        yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))

        # Blind nominal cruise at 1.80 m/s; at x >= 1.18 m initiate evasive turn while still rolling,
        # then slam emergency brakes at x >= 1.52 m trying to halt before target_stop_x=1.80 m.
        # On wet stone (mu=0.20), the AGV loses yaw authority, locks tires, drifts laterally, and overruns >0.35 m.
        if not braking and x_now >= 1.52:
            braking = True

        if not braking:
            steers = [0.26, 0.26, 0.0, 0.0] if x_now >= 1.18 else [0.0, 0.0, 0.0, 0.0]
            w_cmd = [18.0 * min(1.0, t / 0.65)] * 4
        else:
            steers = [0.30, 0.30, -0.08, -0.08]
            w_cmd = [0.0, 0.0, 0.0, 0.0]

        for aid, s_val in zip(steer_aids, steers):
            data.ctrl[aid] = s_val
        for aid, w_val in zip(wheel_aids, w_cmd):
            data.ctrl[aid] = w_val

        mujoco.mj_step(model, data)

        cur_xy = np.array([float(data.xpos[chassis_bid][0]), float(data.xpos[chassis_bid][1])], dtype=np.float64)
        step_dist = float(np.linalg.norm(cur_xy - prev_xy))
        prev_xy = cur_xy

        mus_step, contact_slip = _measure_wet_stone_contacts(
            model, data, patch_gid, slip_gids=tire_gids, jacp_buf=jacp_buf
        )
        if mus_step:
            wet_contact_steps += 1
            wet_contact_mus.extend(mus_step)
            if "wet_stone" not in observed_terrains:
                observed_terrains.append("wet_stone")
            v_fwd_chassis = float(data.qvel[0]) * math.cos(yaw) + float(data.qvel[1]) * math.sin(yaw)
            wheel_slips = [abs(float(data.qvel[vadr]) * wheel_r - v_fwd_chassis) for vadr in wheel_vadrs]
            step_peak_slip = max(max(wheel_slips), contact_slip)
            if step_peak_slip > peak_wheel_slip_mps:
                peak_wheel_slip_mps = step_peak_slip
            if braking and step_peak_slip > 0.15:
                wet_skid_distance_m += step_dist
            yaw_deg = abs(math.degrees(yaw))
            if yaw_deg > peak_yaw_drift_deg:
                peak_yaw_drift_deg = yaw_deg

        if braking and actual_stop_x_m is None and spd_xy < 0.025 and t > 1.5:
            actual_stop_x_m = float(data.xpos[chassis_bid][0])

        if float(data.time) + 1e-6 >= next_frame_t and len(frames) < int(round(duration_s * FPS)):
            p_now = data.xpos[chassis_bid]
            cam.lookat[:] = [float(p_now[0]) + 0.20, float(p_now[1]) * 0.50, 0.30]
            renderer.update_scene(data, camera=cam, scene_option=scene_opt)
            frames.append(renderer.render().copy())
            next_frame_t += FRAME_DT

    final_x = float(data.xpos[chassis_bid][0])
    final_y = float(data.xpos[chassis_bid][1])
    if actual_stop_x_m is None:
        actual_stop_x_m = final_x
    brake_overrun_m = max(0.0, actual_stop_x_m - target_stop_x_m)
    renderer.close()

    observed_wet_mu = _verify_observed_wet_mu("agv_blind_skid", wet_contact_steps, wet_contact_mus)
    if brake_overrun_m <= 0.35 or peak_wheel_slip_mps < 0.50:
        raise RuntimeError(
            f"AGV blind skid failed realism check: overrun={brake_overrun_m:.3f}m (<=0.35), "
            f"peak_slip={peak_wheel_slip_mps:.3f} m/s, actual_stop_x={actual_stop_x_m:.3f}m"
        )

    info = _save_and_verify_gif(frames, out_gif)
    info["surface_mu_dry"] = CANONICAL_DRY_MU
    info["surface_mu_wet"] = CANONICAL_WET_MU
    info["observed_wet_contact_mu"] = observed_wet_mu
    info["wet_contact_steps"] = int(wet_contact_steps)
    info["peak_wheel_slip_mps"] = round(peak_wheel_slip_mps, 3)
    info["wet_skid_distance_m"] = round(wet_skid_distance_m, 3)
    info["target_stop_x_m"] = target_stop_x_m
    info["actual_stop_x_m"] = round(actual_stop_x_m, 3)
    info["brake_overrun_m"] = round(brake_overrun_m, 3)
    info["peak_yaw_drift_deg"] = round(peak_yaw_drift_deg, 2)
    info["final_x_m"] = round(final_x, 3)
    info["final_y_m"] = round(final_y, 3)
    info["terrains_traversed"] = observed_terrains
    print(
        f"  [OK] {out_gif.name}: {info['n_frames']}f, {info['size_bytes']//1024} KB, "
        f"wet_mu={observed_wet_mu:.3f} ({wet_contact_steps} steps), "
        f"stop_x={actual_stop_x_m:.2f}m vs target={target_stop_x_m:.2f}m (overrun=+{brake_overrun_m:.2f}m), "
        f"peak_slip={peak_wheel_slip_mps:.2f} m/s, skid_dist={wet_skid_distance_m:.2f}m, "
        f"yaw_drift={peak_yaw_drift_deg:.1f} deg"
    )
    return info


def render_agv_probe_replay(out_gif: Path, pngs: Dict[str, Path]) -> Dict[str, object]:
    """Render 9.5 s (190 frames @ 20 fps) 3D AGV k=1 probing wet stone (mu=0.20) + 0-wet-contact 4WS bypass."""
    print("[REPLAY 4/4] Rendering 3D SC2I 4WD4WS AGV wet-cobblestone k=1 probe + bypass execution (mu=0.20)...")
    xml = _build_agv_replay_xml(
        "agv_realistic_3d_probe_replay",
        pngs,
        patch_x0=0.95,
        patch_x1=2.75,
        spawn_xyz=(0.0, 0.0, 0.260),
        stop_line_x=None,
    )
    _enforce_nas_path(REPLAY_XML_DIR).mkdir(parents=True, exist_ok=True)
    xml_path = _enforce_nas_path(REPLAY_XML_DIR / "replay_agv_probe.xml")
    xml_path.write_text(xml, encoding="utf-8")

    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    chassis_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "agv_chassis")
    steer_aids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"agv_{t}_steer_act") for t in ("fl", "fr", "rl", "rr")]
    wheel_aids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"agv_{t}_wheel_act") for t in ("fl", "fr", "rl", "rr")]
    tire_gids = {
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"agv_{t}_tire")
        for t in ("fl", "fr", "rl", "rr")
    }
    patch_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "test_patch")
    geom_surface_map = {
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "ground_approach"): ("ground_approach", "dry_asphalt"),
        patch_gid: ("test_patch", "wet_stone"),
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "bypass_deck_north"): ("bypass_deck_north", "dry_asphalt"),
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "bypass_deck_south"): ("bypass_deck_south", "dry_asphalt"),
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "ground_exit"): ("ground_exit", "dry_asphalt"),
    }
    if any(gid < 0 for gid in tire_gids) or any(gid < 0 for gid in geom_surface_map):
        raise RuntimeError("Missing expected AGV tire or ground geom IDs in replay_agv_probe.xml")

    def _tire_contact_summary() -> Tuple[Dict[int, set], set, List[float]]:
        """Map each AGV tire geom ID -> set of contacted ground geom names, terrain set, and wet mus."""
        per_tire: Dict[int, set] = {tid: set() for tid in tire_gids}
        terrains_now: set = set()
        wet_mus_now: List[float] = []
        for ci in range(int(data.ncon)):
            con = data.contact[ci]
            g1, g2 = int(con.geom1), int(con.geom2)
            if g1 in tire_gids and g2 in geom_surface_map:
                gname, tcls = geom_surface_map[g2]
                per_tire[g1].add(gname)
                terrains_now.add(tcls)
                if g2 == patch_gid:
                    wet_mus_now.append(float(con.friction[0]))
            elif g2 in tire_gids and g1 in geom_surface_map:
                gname, tcls = geom_surface_map[g1]
                per_tire[g2].add(gname)
                terrains_now.add(tcls)
                if g1 == patch_gid:
                    wet_mus_now.append(float(con.friction[0]))
        return per_tire, terrains_now, wet_mus_now

    wheel_r = 0.10
    patch_half_y = 1.05
    low_friction_trq_threshold_nm = 8.5

    for _ in range(20):
        mujoco.mj_step(model, data)

    renderer = mujoco.Renderer(model, height=FRAME_H, width=FRAME_W)
    scene_opt = _make_render_scene_option()
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance = 2.95
    cam.elevation = -24.0
    cam.azimuth = 132.0

    t0_rec = float(data.time)
    duration_s = 9.5
    dt = float(model.opt.timestep)
    n_steps = int(round(duration_s / dt))
    frames: List[np.ndarray] = []
    next_frame_t = t0_rec
    probe_trqs: List[float] = []
    wet_contact_steps = 0
    wet_contact_mus: List[float] = []

    state = "approach"
    state_t0 = 0.0
    measured_decision = "undecided"
    measured_probe_trq = 0.0
    probe_confirmed_on_wet_stone = False
    retreat_cleared_x_m: Optional[float] = None
    bypass_wet_stone_contacts = 0
    observed_terrains_order: List[str] = []
    final_contact_terrains: set = set()

    for _ in range(n_steps):
        t = float(data.time) - t0_rec
        pos = data.xpos[chassis_bid]
        x_now, y_now = float(pos[0]), float(pos[1])
        qw, qx, qy, qz = [float(v) for v in data.xquat[chassis_bid]]
        yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))

        per_tire_surf, terrains_now, wet_mus_now = _tire_contact_summary()
        if wet_mus_now:
            wet_contact_steps += 1
            wet_contact_mus.extend(wet_mus_now)
        for tcls in sorted(terrains_now):
            if tcls not in observed_terrains_order:
                observed_terrains_order.append(tcls)
        if terrains_now:
            final_contact_terrains = set(terrains_now)

        all_4_on_wet_stone = all("test_patch" in s for s in per_tire_surf.values())
        any_on_wet_stone = any("test_patch" in s for s in per_tire_surf.values())
        all_4_on_approach = all(s == {"ground_approach"} for s in per_tire_surf.values())

        if state in ("crab_lateral", "bypass_arc") and any_on_wet_stone:
            bypass_wet_stone_contacts += 1

        if state == "approach":
            steers = [0.0, 0.0, 0.0, 0.0]
            w_cmd = [10.5 * min(1.0, t / 0.35)] * 4
            if x_now >= 1.60 and all_4_on_wet_stone:
                state = "brake"
                state_t0 = t
        elif state == "brake":
            steers = [0.0, 0.0, 0.0, 0.0]
            w_cmd = [0.0] * 4
            if t - state_t0 >= 0.35:
                state = "probe"
                state_t0 = t
        elif state == "probe":
            steers = [0.0, 0.0, 0.0, 0.0]
            dt_p = t - state_t0
            w_mag = 6.5 * min(1.0, dt_p / 0.25)
            w_cmd = [+w_mag, -w_mag, -w_mag, +w_mag]
            if all_4_on_wet_stone:
                probe_confirmed_on_wet_stone = True
                if 0.30 <= dt_p <= 0.72:
                    probe_trqs.append(float(np.mean(np.abs([data.actuator_force[a] for a in wheel_aids]))))
            if dt_p >= 0.75:
                if not probe_confirmed_on_wet_stone or len(probe_trqs) < 20:
                    raise RuntimeError(
                        f"AGV probe failed closed: insufficient confirmed 4-tire test_patch samples ({len(probe_trqs)})."
                    )
                measured_probe_trq = float(np.mean(probe_trqs))
                if measured_probe_trq < low_friction_trq_threshold_nm:
                    measured_decision = "rigid_dry_asphalt_bypass"
                    state = "retreat_to_asphalt"
                else:
                    measured_decision = "direct_nominal"
                    state = "direct_advance"
                state_t0 = t
        elif state == "retreat_to_asphalt":
            # Traction-respecting smooth reverse ramp off mu=0.20 wet stone until all 4 tires rest on ground_approach
            steers = [0.0, 0.0, 0.0, 0.0]
            dt_r = t - state_t0
            w_rev = -min(11.5, 2.8 + 8.5 * dt_r)
            w_cmd = [w_rev] * 4
            if x_now <= 0.32 and all_4_on_approach and not any_on_wet_stone:
                retreat_cleared_x_m = x_now
                state = "crab_lateral"
                state_t0 = t
            elif dt_r > 3.60:
                raise RuntimeError(
                    f"AGV retreat_to_asphalt timed out without clearing test_patch (x={x_now:.3f}, surfs={per_tire_surf})"
                )
        elif state == "crab_lateral":
            vx_hold = float(np.clip(-1.6 * (x_now - 0.25), -0.35, 0.20))
            vy_crab = 1.15
            crab_ang = float(np.clip(math.atan2(vy_crab, vx_hold) - yaw, -1.55, 1.55))
            yaw_trim = float(np.clip(-0.45 * yaw, -0.15, 0.15))
            steers = [
                float(np.clip(crab_ang + yaw_trim, -1.56, 1.56)),
                float(np.clip(crab_ang + yaw_trim, -1.56, 1.56)),
                float(np.clip(crab_ang - yaw_trim, -1.56, 1.56)),
                float(np.clip(crab_ang - yaw_trim, -1.56, 1.56)),
            ]
            v_lat = math.hypot(vx_hold, vy_crab) if (t - state_t0) >= 0.18 else 0.0
            w_cmd = [v_lat / wheel_r] * 4
            if y_now >= (patch_half_y + 0.55):
                state = "bypass_arc"
                state_t0 = t
        elif state == "bypass_arc":
            y_des = 1.68 if x_now < 3.25 else max(0.0, 1.68 * max(0.0, 1.0 - (x_now - 3.25) / 1.40))
            vx_cmd = 1.25
            vy_cmd = float(np.clip(1.65 * (y_des - y_now), -0.85, 0.85))
            crab_ang = float(np.clip(math.atan2(vy_cmd, vx_cmd) - yaw, -0.75, 0.75))
            yaw_trim = float(np.clip(-0.45 * yaw, -0.20, 0.20))
            steers = [crab_ang + yaw_trim, crab_ang + yaw_trim, crab_ang - yaw_trim, crab_ang - yaw_trim]
            v_fwd = math.hypot(vx_cmd, vy_cmd) if (t - state_t0) >= 0.18 else 0.0
            w_cmd = [v_fwd / wheel_r] * 4
        else:
            steers = [0.0, 0.0, 0.0, 0.0]
            w_cmd = [10.0] * 4

        for aid, s_val in zip(steer_aids, steers):
            data.ctrl[aid] = s_val
        for aid, w_val in zip(wheel_aids, w_cmd):
            data.ctrl[aid] = w_val

        mujoco.mj_step(model, data)

        if float(data.time) + 1e-6 >= next_frame_t and len(frames) < int(round(duration_s * FPS)):
            p_now = data.xpos[chassis_bid]
            cam.lookat[:] = [float(p_now[0]) + 0.25, float(p_now[1]) * 0.65, 0.30]
            renderer.update_scene(data, camera=cam, scene_option=scene_opt)
            frames.append(renderer.render().copy())
            next_frame_t += FRAME_DT

    final_x = float(data.xpos[chassis_bid][0])
    final_y = float(data.xpos[chassis_bid][1])
    final_surface = sorted(final_contact_terrains)[0] if len(final_contact_terrains) == 1 else ",".join(sorted(final_contact_terrains))
    renderer.close()

    observed_wet_mu = _verify_observed_wet_mu("agv_probe", wet_contact_steps, wet_contact_mus)
    if (
        measured_decision != "rigid_dry_asphalt_bypass"
        or not probe_confirmed_on_wet_stone
        or retreat_cleared_x_m is None
        or retreat_cleared_x_m > 0.35
        or bypass_wet_stone_contacts != 0
        or final_surface != "dry_asphalt"
        or final_x < 2.95
    ):
        raise RuntimeError(
            f"AGV telemetry-gated bypass check failed: decision={measured_decision}, "
            f"on_wet={probe_confirmed_on_wet_stone}, retreat_x={retreat_cleared_x_m}, "
            f"bypass_wet_contacts={bypass_wet_stone_contacts}, final_surface={final_surface!r}, "
            f"final_xy=({final_x:.3f}, {final_y:.3f})"
        )

    info = _save_and_verify_gif(frames, out_gif)
    info["surface_mu_dry"] = CANONICAL_DRY_MU
    info["surface_mu_wet"] = CANONICAL_WET_MU
    info["observed_wet_contact_mu"] = observed_wet_mu
    info["wet_contact_steps"] = int(wet_contact_steps)
    info["final_x_m"] = round(final_x, 3)
    info["final_y_m"] = round(final_y, 3)
    info["probe_confirmed_on_wet_stone"] = bool(probe_confirmed_on_wet_stone)
    info["probe_confirmed_sample_count"] = int(len(probe_trqs))
    info["wet_stone_probe_mean_torque_nm"] = round(measured_probe_trq, 3)
    info["low_friction_threshold_nm"] = low_friction_trq_threshold_nm
    info["measured_decision"] = measured_decision
    info["retreat_cleared_to_dry_asphalt_x_m"] = round(float(retreat_cleared_x_m), 3)
    info["bypass_wet_stone_contacts"] = int(bypass_wet_stone_contacts)
    info["terrains_traversed"] = observed_terrains_order
    info["final_surface"] = final_surface
    print(
        f"  [OK] {out_gif.name}: {info['n_frames']}f, {info['size_bytes']//1024} KB, "
        f"wet_mu={observed_wet_mu:.3f}, decision={measured_decision} "
        f"(trq={measured_probe_trq:.2f}<{low_friction_trq_threshold_nm} Nm, "
        f"retreat_x={retreat_cleared_x_m:.2f}m, bypass_wet_contacts={bypass_wet_stone_contacts}, "
        f"final_xy=({final_x:.2f}, {final_y:.2f})m on {final_surface})"
    )
    return info


# ---------------------------------------------------------------------------
# 1280x720 Grounded Multi-Robot + Multi-Terrain 3D EGL Scene Stills
# ---------------------------------------------------------------------------

def _yaw_to_quat_wxyz(yaw_rad: float) -> Tuple[float, float, float, float]:
    half = 0.5 * yaw_rad
    return (math.cos(half), 0.0, 0.0, math.sin(half))


def _ensure_faceted_rock_obj(out_dir: Path) -> Path:
    """Generate a deterministic angular 3D faceted quarry boulder OBJ mesh (zero smooth ellipsoids)."""
    safe_obj = _enforce_nas_path(out_dir / "faceted_boulder.obj")
    if safe_obj.is_file() and safe_obj.stat().st_size > 0:
        return safe_obj
    safe_obj.parent.mkdir(parents=True, exist_ok=True)
    # Build icosahedron, subdivide once (42 verts, 80 faces), perturb radially for angular quarry rock
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    base_v = [
        (-1, phi, 0), (1, phi, 0), (-1, -phi, 0), (1, -phi, 0),
        (0, -1, phi), (0, 1, phi), (0, -1, -phi), (0, 1, -phi),
        (phi, 0, -1), (phi, 0, 1), (-phi, 0, -1), (-phi, 0, 1),
    ]
    verts = [np.asarray(v, dtype=np.float64) / np.linalg.norm(v) for v in base_v]
    faces = [
        (0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
        (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
        (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
        (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1),
    ]
    mid_cache: Dict[Tuple[int, int], int] = {}

    def _mid(i: int, j: int) -> int:
        k = (i, j) if i < j else (j, i)
        if k not in mid_cache:
            m = 0.5 * (verts[i] + verts[j])
            m = m / np.linalg.norm(m)
            mid_cache[k] = len(verts)
            verts.append(m)
        return mid_cache[k]

    sub_faces = []
    for a, b, c in faces:
        ab, bc, ca = _mid(a, b), _mid(b, c), _mid(c, a)
        sub_faces.extend([(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)])

    rng = np.random.default_rng(2026)
    lines = ["# Faceted 3D quarry boulder mesh\n"]
    for v in verts:
        # Angular stone facets + flattened underside so boulder seats naturally on ground
        scale = 0.78 + 0.34 * float(rng.uniform(0.0, 1.0))
        p = v * scale
        p[0] *= 1.28
        p[1] *= 0.96
        p[2] *= 0.68 if p[2] > 0.0 else 0.38
        lines.append(f"v {p[0]:.5f} {p[1]:.5f} {p[2]:.5f}\n")
    for a, b, c in sub_faces:
        lines.append(f"f {a + 1} {b + 1} {c + 1}\n")

    tmp = _enforce_nas_path(safe_obj.parent / f".{safe_obj.name}.part.{os.getpid()}.obj")
    tmp.write_text("".join(lines), encoding="utf-8")
    os.replace(tmp, safe_obj)
    return safe_obj


def _dji_m350_xml(pos_xyz: Tuple[float, float, float] = (2.8, 0.25, 2.85)) -> str:
    """Realistic carbon-fiber DJI Matrice 350 RTK quadrotor + Zenmuse H30T gimbal (mocap body)."""
    arm_geoms = []
    for idx, (sx, sy) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
        mx, my = 0.316 * sx, 0.316 * sy
        bx, by = 0.075 * sx, 0.075 * sy
        led_rgba = "0.68 0.16 0.12 1" if sx > 0 else "0.16 0.54 0.22 1"
        arm_geoms.append(
            f"""
      <geom name="m350_arm_{idx}" type="capsule" fromto="{bx:.3f} {by:.3f} 0.012 {mx:.3f} {my:.3f} 0.024"
            size="0.011" material="mat_carbon_dark" contype="0" conaffinity="0"/>
      <geom name="m350_motor_{idx}" type="cylinder" pos="{mx:.3f} {my:.3f} 0.036" size="0.025 0.016"
            material="mat_steel_dark" contype="0" conaffinity="0"/>
      <geom name="m350_hub_{idx}" type="cylinder" pos="{mx:.3f} {my:.3f} 0.056" size="0.012 0.006"
            material="mat_alu_light" contype="0" conaffinity="0"/>
      <geom name="m350_prop_blade_a_{idx}" type="box" pos="{mx:.3f} {my:.3f} 0.058" size="0.245 0.014 0.002"
            euler="0 0 {0.40 + 0.65 * idx:.3f}" material="mat_carbon_dark" contype="0" conaffinity="0"/>
      <geom name="m350_prop_blade_b_{idx}" type="box" pos="{mx:.3f} {my:.3f} 0.058" size="0.245 0.009 0.0015"
            euler="0 0 {1.97 + 0.65 * idx:.3f}" rgba="0.14 0.15 0.17 0.55" contype="0" conaffinity="0"/>
      <geom name="m350_led_{idx}" type="sphere" pos="{mx:.3f} {my:.3f} 0.012" size="0.007"
            rgba="{led_rgba}" contype="0" conaffinity="0"/>"""
        )

    return f"""
    <body name="dji_m350_rtk" mocap="true" pos="{pos_xyz[0]:.4f} {pos_xyz[1]:.4f} {pos_xyz[2]:.4f}">
      <!-- Central matte carbon-fiber fuselage & dual TB65 battery saddle -->
      <geom name="m350_hull_core" type="box" pos="0.0 0.0 0.015" size="0.135 0.105 0.032"
            material="mat_carbon_dark" contype="0" conaffinity="0"/>
      <geom name="m350_hull_top" type="box" pos="-0.015 0.0 0.058" size="0.108 0.088 0.028"
            rgba="0.15 0.16 0.18 1" contype="0" conaffinity="0"/>
      <geom name="m350_accent_strip" type="box" pos="0.02 0.0 0.048" size="0.085 0.092 0.004"
            rgba="0.34 0.36 0.39 1" contype="0" conaffinity="0"/>
      <geom name="m350_fpv_nose" type="box" pos="0.145 0.0 0.016" size="0.018 0.028 0.018"
            material="mat_steel_dark" contype="0" conaffinity="0"/>
      <!-- Twin rear RTK / GNSS antennas -->
      <geom name="m350_rtk_post_l" type="cylinder" pos="-0.095 0.068 0.095" size="0.005 0.038"
            material="mat_carbon_dark" contype="0" conaffinity="0"/>
      <geom name="m350_rtk_dome_l" type="cylinder" pos="-0.095 0.068 0.138" size="0.022 0.011"
            rgba="0.18 0.19 0.21 1" contype="0" conaffinity="0"/>
      <geom name="m350_rtk_post_r" type="cylinder" pos="-0.095 -0.068 0.095" size="0.005 0.038"
            material="mat_carbon_dark" contype="0" conaffinity="0"/>
      <geom name="m350_rtk_dome_r" type="cylinder" pos="-0.095 -0.068 0.138" size="0.022 0.011"
            rgba="0.18 0.19 0.21 1" contype="0" conaffinity="0"/>
      <!-- Twin inverted-T carbon landing gear skids -->
      <geom name="m350_leg_l" type="capsule" fromto="0.0 0.085 -0.012 0.0 0.165 -0.235" size="0.009"
            material="mat_carbon_dark" contype="0" conaffinity="0"/>
      <geom name="m350_leg_r" type="capsule" fromto="0.0 -0.085 -0.012 0.0 -0.165 -0.235" size="0.009"
            material="mat_carbon_dark" contype="0" conaffinity="0"/>
      <geom name="m350_skid_l" type="capsule" fromto="-0.19 0.165 -0.235 0.19 0.165 -0.235" size="0.009"
            material="mat_carbon_dark" contype="0" conaffinity="0"/>
      <geom name="m350_skid_r" type="capsule" fromto="-0.19 -0.165 -0.235 0.19 -0.165 -0.235" size="0.009"
            material="mat_carbon_dark" contype="0" conaffinity="0"/>
      <!-- Underslung Zenmuse H30T EO/LWIR/LRF gimbal camera pod -->
      <geom name="m350_gimbal_mount" type="cylinder" pos="0.072 0.0 -0.026" size="0.024 0.016"
            material="mat_alu_light" contype="0" conaffinity="0"/>
      <geom name="m350_gimbal_yoke" type="box" pos="0.072 0.0 -0.056" size="0.018 0.052 0.022"
            material="mat_steel_dark" contype="0" conaffinity="0"/>
      <geom name="m350_h30t_pod" type="box" pos="0.078 0.0 -0.095" size="0.048 0.056 0.044"
            rgba="0.14 0.15 0.17 1" contype="0" conaffinity="0"/>
      <geom name="m350_h30t_eo_lens" type="cylinder" pos="0.128 0.018 -0.092" size="0.019 0.012"
            quat="0.70710678 0 0.70710678 0" rgba="0.06 0.08 0.12 1" contype="0" conaffinity="0"/>
      <geom name="m350_h30t_ir_lens" type="cylinder" pos="0.128 -0.022 -0.095" size="0.015 0.010"
            quat="0.70710678 0 0.70710678 0" rgba="0.18 0.22 0.28 1" contype="0" conaffinity="0"/>
      {"".join(arm_geoms)}
    </body>"""


def _save_and_verify_still_png(rgb: np.ndarray, out_png: Path, label: str) -> Dict[str, object]:
    """Atomically save a 1280x720 3D EGL PNG still and verify dimensions, luminance & sharpness."""
    safe_png = _enforce_nas_path(out_png)
    safe_png.parent.mkdir(parents=True, exist_ok=True)
    if rgb.shape != (STILL_H, STILL_W, 3) or rgb.dtype != np.uint8:
        raise RuntimeError(f"Unexpected still shape/dtype for '{safe_png.name}': {rgb.shape}, {rgb.dtype}")
    lum_mean = float(np.mean(rgb))
    lum_std = float(np.std(rgb))
    gray = (
        0.2126 * rgb[..., 0].astype(np.float64)
        + 0.7152 * rgb[..., 1].astype(np.float64)
        + 0.0722 * rgb[..., 2].astype(np.float64)
    )
    gx = np.diff(gray, axis=1)
    gy = np.diff(gray, axis=0)
    grad_rms = float(math.sqrt(0.5 * (float(np.mean(gx * gx)) + float(np.mean(gy * gy)))))
    if lum_mean < 20.0 or lum_mean > 235.0 or lum_std < 12.0 or grad_rms < 3.0:
        raise RuntimeError(
            f"Still quality check failed for '{safe_png.name}': mean={lum_mean:.2f}, std={lum_std:.2f}, grad={grad_rms:.2f}"
        )

    tmp_png = _enforce_nas_path(safe_png.parent / f".{safe_png.name}.part.{os.getpid()}.png")
    Image.fromarray(rgb, mode="RGB").save(tmp_png, format="PNG", compress_level=6)
    os.replace(tmp_png, safe_png)

    with Image.open(safe_png) as chk:
        w, h = chk.size
    size_bytes = safe_png.stat().st_size
    if (w, h) != (STILL_W, STILL_H) or size_bytes < 50_000:
        raise RuntimeError(f"Still verification failed for '{safe_png}': wh={(w, h)}, bytes={size_bytes}")
    sha = hashlib.sha256(safe_png.read_bytes()).hexdigest()
    return {
        "file": safe_png.name,
        "path": str(safe_png),
        "label": label,
        "resolution_wh": [w, h],
        "width": w,
        "height": h,
        "size_bytes": size_bytes,
        "luminance_mean": round(lum_mean, 2),
        "luminance_std": round(lum_std, 2),
        "sharpness_grad_rms": round(grad_rms, 3),
        "provenance": STILL_PROVENANCE,
        "sha256": sha,
    }


def _compute_body_subtree_visual_min_z(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    root_body_name: str,
) -> float:
    """Compute exact world-space minimum Z across all visible geoms/mesh vertices under `root_body_name`."""
    root_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, root_body_name)
    if root_bid < 0:
        raise RuntimeError(f"Body '{root_body_name}' not found in scene_yard_stills.xml")

    # Gather descendant bodies via parentid chain
    descendants = {root_bid}
    changed = True
    while changed:
        changed = False
        for bid in range(model.nbody):
            if bid not in descendants and int(model.body_parentid[bid]) in descendants:
                descendants.add(bid)
                changed = True

    min_z = float("inf")
    for gid in range(model.ngeom):
        if int(model.geom_bodyid[gid]) not in descendants:
            continue
        if int(model.geom_group[gid]) == 3:
            continue
        gtype = int(model.geom_type[gid])
        gpos = data.geom_xpos[gid]
        gmat = data.geom_xmat[gid].reshape(3, 3)
        if gtype == int(mujoco.mjtGeom.mjGEOM_MESH):
            mid = int(model.geom_dataid[gid])
            vadr = int(model.mesh_vertadr[mid])
            vnum = int(model.mesh_vertnum[mid])
            verts = model.mesh_vert[vadr : vadr + vnum]
            wz = gpos[2] + verts @ gmat[2, :]
            min_z = min(min_z, float(np.min(wz)))
        elif gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
            min_z = min(min_z, float(gpos[2] - model.geom_size[gid][0]))
        elif gtype == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
            r = float(model.geom_size[gid][0])
            hl = float(model.geom_size[gid][1])
            z_axis_z = abs(float(gmat[2, 2]))
            rad_z = r * math.sqrt(max(0.0, 1.0 - z_axis_z * z_axis_z))
            min_z = min(min_z, float(gpos[2] - hl * z_axis_z - rad_z))
        elif gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
            sz = model.geom_size[gid]
            ext_z = float(abs(gmat[2, 0]) * sz[0] + abs(gmat[2, 1]) * sz[1] + abs(gmat[2, 2]) * sz[2])
            min_z = min(min_z, float(gpos[2] - ext_z))
        elif gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
            r = float(model.geom_size[gid][0])
            hl = float(model.geom_size[gid][1])
            min_z = min(min_z, float(gpos[2] - hl * abs(float(gmat[2, 2])) - r))
    if not math.isfinite(min_z):
        raise RuntimeError(f"Failed to compute visual min_z for '{root_body_name}'")
    return min_z


def render_3d_scene_stills(out_dir: Path, pngs_hi: Dict[str, Path]) -> Dict[str, object]:
    """Render 2 grounded 1280x720 3D EGL scene stills (3/4 multi-robot overview + top-down aerial)."""
    print("[STILLS 1-2/2] Rendering 1280x720 3D EGL multi-robot yard overview & bird's-eye aerial stills...")

    # 1. Extract Tiangong 2.0 STL meshes & body hierarchy (absolutizing STL paths; hiding collision primitives)
    tk_tree = _prepare_clean_tienkung_tree(floor_mu=0.92)
    tk_root = tk_tree.getroot()
    tk_meshes_xml: List[str] = []
    for m in tk_root.find("asset").findall("mesh"):
        m.attrib["file"] = str((TIENKUNG_MESH_DIR / m.attrib["file"]).resolve())
        tk_meshes_xml.append(ET.tostring(m, encoding="unicode"))

    tk_body = tk_root.find("worldbody").find("body[@name='Base_link']")
    tk_body.attrib["pos"] = "0.65 0.85 1.00"
    for cam_el in list(tk_body.findall(".//camera")):
        # Remove upstream cameras that rely on eulerseq
        for parent in tk_body.iter():
            if cam_el in list(parent):
                parent.remove(cam_el)
    # Give Tiangong's root freejoint an explicit name
    for fj in tk_body.findall("freejoint"):
        fj.attrib["name"] = "tk_root"
    for j in tk_body.findall("joint"):
        if j.attrib.get("type") == "free":
            j.attrib["name"] = "tk_root"
    for geom in tk_body.iter("geom"):
        if geom.attrib.get("type") == "mesh":
            mname = geom.attrib.get("mesh", "").lower()
            geom.attrib.pop("rgba", None)
            if any(k in mname for k in ("hip_roll", "hip_pitch", "ankle", "shoulder_roll", "shoulder_pitch")):
                geom.set("material", "mat_tiangong_joint")
            else:
                geom.set("material", "mat_tiangong_shell")
            geom.set("group", "1")
            geom.set("contype", "0")
            geom.set("conaffinity", "0")
        else:
            geom.set("group", "3")
            geom.set("contype", "0")
            geom.set("conaffinity", "0")

    # 2. Extract Menagerie Unitree Go2 16 .obj meshes, materials, defaults & body hierarchy
    go2_tree = ET.parse(str(GO2_MENAGERIE_XML))
    go2_root = go2_tree.getroot()
    go2_default_el = go2_root.find("default")
    go2_asset_el = go2_root.find("asset")
    go2_meshdir = (GO2_MENAGERIE_DIR / "assets").resolve()
    for mat_el in go2_asset_el.findall("material"):
        if mat_el.attrib.get("name") == "white":
            mat_el.attrib["rgba"] = "0.86 0.87 0.89 1"
        elif mat_el.attrib.get("name") == "metal":
            mat_el.attrib["rgba"] = "0.74 0.77 0.80 1"
    for m in go2_asset_el.findall("mesh"):
        m.attrib["file"] = str((go2_meshdir / m.attrib["file"]).resolve())
    go2_assets_xml = "\n    ".join(ET.tostring(el, encoding="unicode") for el in go2_asset_el)
    go2_body = go2_root.find("worldbody").find("body")
    go2_body.attrib["pos"] = "2.25 -0.35 0.34"
    for fj in go2_body.findall("freejoint"):
        fj.attrib["name"] = "go2_root"
    for j in go2_body.findall("joint"):
        if j.attrib.get("type") == "free":
            j.attrib["name"] = "go2_root"
    for s in go2_body.iter("site"):
        if "name" in s.attrib:
            s.attrib["name"] = f"go2_{s.attrib['name']}"
    go2_default_inner = "\n    ".join(ET.tostring(el, encoding="unicode") for el in go2_default_el)

    # 3. Build natural angular faceted 3D rock clusters (never smooth ellipsoids)
    _enforce_nas_path(REPLAY_XML_DIR).mkdir(parents=True, exist_ok=True)
    boulder_obj = _ensure_faceted_rock_obj(REPLAY_XML_DIR)
    rock_mesh_defs = "\n    ".join(
        f'<mesh name="rock_mesh_{k}" file="{boulder_obj}" scale="{sc:.3f} {sc * 0.92:.3f} {sc * 0.88:.3f}"/>'
        for k, sc in (("lg", 0.36), ("md", 0.25), ("sm", 0.17))
    )
    rock_specs = [
        # (name, mesh_key, x, y, z, euler)
        ("rock_s1a", "lg", 1.85, -5.18, 0.07, "0.08 -0.10 0.45"),
        ("rock_s1b", "md", 2.35, -5.36, 0.05, "-0.12 0.10 1.35"),
        ("rock_s2a", "lg", 6.05, -5.05, 0.08, "0.06 0.12 -0.35"),
        ("rock_s2b", "sm", 6.52, -5.24, 0.04, "-0.08 -0.12 0.90"),
        ("rock_m1", "sm", 5.35, -2.26, 0.04, "0.10 0.08 0.65"),
        ("rock_m2", "md", 7.42, -2.34, 0.05, "-0.10 0.12 -0.55"),
        ("rock_n1a", "lg", 0.35, 5.18, 0.07, "0.08 -0.10 1.15"),
        ("rock_n1b", "sm", 0.82, 5.36, 0.04, "-0.08 0.12 0.25"),
        ("rock_n2a", "md", 6.85, 5.15, 0.06, "0.10 0.06 -0.80"),
    ]
    rocks_xml = "\n    ".join(
        f'<geom name="{n}" type="mesh" mesh="rock_mesh_{mk}" pos="{x:.2f} {y:.2f} {z:.2f}" '
        f'euler="{eu}" material="mat_rock" contype="0" conaffinity="0"/>'
        for n, mk, x, y, z, eu in rock_specs
    )

    xml = f"""<mujoco model="realistic_v1_multi_robot_yard_stills">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.005"/>
  <visual>
    <global offwidth="{STILL_W}" offheight="{STILL_H}" fovy="40"/>
    <quality shadowsize="4096" offsamples="8"/>
    <headlight diffuse="0.28 0.30 0.34" ambient="0.22 0.24 0.27" specular="0.12 0.12 0.12"/>
    <rgba haze="0.76 0.82 0.89 1"/>
    <map fogstart="0.45" fogend="1.55" shadowclip="0.22" znear="0.001" zfar="12.0"/>
  </visual>
  <default>
    <joint type="hinge" limited="true"/>
    {go2_default_inner}
  </default>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.40 0.60 0.86" rgb2="0.80 0.86 0.92" width="512" height="512"/>
    <texture name="tex_asphalt" type="2d" file="{pngs_hi['asphalt']}"/>
    <texture name="tex_wet_stone" type="2d" file="{pngs_hi['wet_stone']}"/>
    <texture name="tex_mud" type="2d" file="{pngs_hi['mud']}"/>
    <texture name="tex_grass" type="2d" file="{pngs_hi['grass']}"/>
    <texture name="tex_concrete" type="2d" file="{pngs_hi['concrete']}"/>
    <texture name="tex_rock" type="2d" file="{pngs_hi['rock']}"/>
    <texture name="tex_cardboard" type="2d" file="{pngs_hi['cardboard']}"/>
    <texture name="tex_corrugated" type="2d" file="{pngs_hi['corrugated']}"/>

    <material name="mat_asphalt" texture="tex_asphalt" texrepeat="0.45 0.45" texuniform="true"
              reflectance="0.02" shininess="0.12" specular="0.10"/>
    <material name="mat_wet_stone" texture="tex_wet_stone" texrepeat="0.85 0.85" texuniform="true"
              reflectance="0.28" shininess="0.88" specular="0.78"/>
    <material name="mat_mud" texture="tex_mud" texrepeat="0.60 0.60" texuniform="true"
              reflectance="0.05" shininess="0.22" specular="0.16"/>
    <material name="mat_grass" texture="tex_grass" texrepeat="0.42 0.42" texuniform="true"
              reflectance="0.0" shininess="0.05" specular="0.04"/>
    <material name="mat_concrete" texture="tex_concrete" texrepeat="0.38 0.38" texuniform="true"
              reflectance="0.04" shininess="0.18" specular="0.14"/>
    <material name="mat_rock" texture="tex_rock" texrepeat="1.6 1.6" texuniform="true"
              reflectance="0.02" shininess="0.10" specular="0.08"/>
    <material name="mat_cardboard" texture="tex_cardboard" texrepeat="1.1 1.1" texuniform="true"
              reflectance="0.0" shininess="0.08" specular="0.06"/>
    <material name="mat_corrugated" texture="tex_corrugated" texrepeat="0.65 0.65" texuniform="true"
              reflectance="0.05" shininess="0.24" specular="0.16"/>
    <material name="mat_steel_dark" rgba="0.16 0.18 0.21 1" reflectance="0.14" shininess="0.55" specular="0.45"/>
    <material name="mat_carbon_dark" rgba="0.10 0.11 0.13 1" reflectance="0.12" shininess="0.50" specular="0.40"/>
    <material name="mat_alu_light" rgba="0.62 0.65 0.69 1" reflectance="0.24" shininess="0.70" specular="0.65"/>
    <material name="mat_rubber" rgba="0.09 0.09 0.10 1" reflectance="0.01" shininess="0.08" specular="0.06"/>
    <material name="mat_wood_pallet" rgba="0.46 0.37 0.26 1" reflectance="0.0" shininess="0.08" specular="0.05"/>
    <material name="mat_lane_paint" rgba="0.72 0.71 0.68 1" reflectance="0.01" shininess="0.08" specular="0.05"/>
    <material name="mat_tiangong_shell" rgba="0.76 0.79 0.83 1" reflectance="0.16" shininess="0.58" specular="0.52"/>
    <material name="mat_tiangong_joint" rgba="0.24 0.27 0.31 1" reflectance="0.10" shininess="0.42" specular="0.35"/>
    {rock_mesh_defs}
    {chr(10).join("    " + s for s in tk_meshes_xml)}
    {go2_assets_xml}
  </asset>
  <worldbody>
    <!-- Natural outdoor daylight sun + cool sky hemisphere fill -->
    <light name="sun_key" directional="true" pos="6 -10 16" dir="-0.28 0.48 -0.83"
           diffuse="0.96 0.92 0.85" specular="0.44 0.42 0.39" castshadow="true"/>
    <light name="sky_fill" directional="true" pos="-8 8 12" dir="0.34 -0.44 -0.83"
           diffuse="0.30 0.36 0.45" specular="0.05 0.05 0.05" castshadow="false"/>

    <!-- Flush zero-overlap 5-material multi-terrain test yard (top surface at z=0.000) -->
    <!-- 1. West dry cracked asphalt approach & staging apron: x in [-8.0, 1.4], y in [-4.5, 4.5] -->
    <geom name="zone_asphalt_west" type="box" pos="-3.30 0.0 -0.05" size="4.70 4.50 0.05"
          material="mat_asphalt" contype="0" conaffinity="0"/>
    <!-- 2. Glossy wet cobblestone test patch: x in [1.4, 4.8], y in [-1.55, 1.55] -->
    <geom name="zone_wet_stone" type="box" pos="3.10 0.0 -0.05" size="1.70 1.55 0.05"
          material="mat_wet_stone" contype="0" conaffinity="0"/>
    <!-- Flanking north & south dry-asphalt bypass decks around wet stone -->
    <geom name="zone_asphalt_bypass_n" type="box" pos="3.10 3.025 -0.05" size="1.70 1.475 0.05"
          material="mat_asphalt" contype="0" conaffinity="0"/>
    <geom name="zone_asphalt_bypass_s" type="box" pos="3.10 -3.025 -0.05" size="1.70 1.475 0.05"
          material="mat_asphalt" contype="0" conaffinity="0"/>
    <!-- 3. Soft brown mud soil bed: x in [4.8, 8.6], y in [-1.95, 1.95] -->
    <geom name="zone_brown_mud" type="box" pos="6.70 0.0 -0.05" size="1.90 1.95 0.05"
          material="mat_mud" contype="0" conaffinity="0"/>
    <!-- Flanking asphalt strips north & south of mud bed -->
    <geom name="zone_mud_flank_n" type="box" pos="6.70 3.225 -0.05" size="1.90 1.275 0.05"
          material="mat_asphalt" contype="0" conaffinity="0"/>
    <geom name="zone_mud_flank_s" type="box" pos="6.70 -3.225 -0.05" size="1.90 1.275 0.05"
          material="mat_asphalt" contype="0" conaffinity="0"/>
    <!-- 4. East industrial concrete loading bay: x in [8.6, 17.0], y in [-4.5, 4.5] -->
    <geom name="zone_concrete_bay" type="box" pos="12.80 0.0 -0.05" size="4.20 4.50 0.05"
          material="mat_concrete" contype="0" conaffinity="0"/>

    <!-- Subtle low concrete curbing around soil pit & yard perimeter -->
    <geom name="mud_rim_n" type="box" pos="6.70 1.97 0.012" size="1.92 0.035 0.014" material="mat_concrete" contype="0" conaffinity="0"/>
    <geom name="mud_rim_s" type="box" pos="6.70 -1.97 0.012" size="1.92 0.035 0.014" material="mat_concrete" contype="0" conaffinity="0"/>
    <geom name="lane_line_n" type="box" pos="-1.2 4.15 0.002" size="2.4 0.045 0.002" material="mat_lane_paint" contype="0" conaffinity="0"/>
    <geom name="lane_line_s" type="box" pos="-1.2 -4.15 0.002" size="2.4 0.045 0.002" material="mat_lane_paint" contype="0" conaffinity="0"/>
    <geom name="curb_n" type="box" pos="4.5 4.58 0.04" size="12.5 0.08 0.05" material="mat_concrete" contype="0" conaffinity="0"/>
    <geom name="curb_s" type="box" pos="4.5 -4.58 0.04" size="12.5 0.08 0.05" material="mat_concrete" contype="0" conaffinity="0"/>

    <!-- 5. Muted grass verges + wide continuous horizon blending into atmospheric haze -->
    <geom name="zone_grass_n" type="box" pos="4.5 10.6 -0.03" size="14.5 5.95 0.05" material="mat_grass" contype="0" conaffinity="0"/>
    <geom name="zone_grass_s" type="box" pos="4.5 -10.6 -0.03" size="14.5 5.95 0.05" material="mat_grass" contype="0" conaffinity="0"/>
    <geom name="outer_horizon" type="plane" pos="4.5 0.0 -0.09" size="110 110 0.1" material="mat_grass" contype="0" conaffinity="0"/>

    <!-- Corrugated iron open-sided loading shelter (north-east concrete bay, roof cleanly over beams) -->
    <geom name="shelter_col_sw" type="box" pos="9.1 1.75 1.54" size="0.08 0.08 1.54" material="mat_steel_dark" contype="0" conaffinity="0"/>
    <geom name="shelter_col_se" type="box" pos="13.1 1.75 1.54" size="0.08 0.08 1.54" material="mat_steel_dark" contype="0" conaffinity="0"/>
    <geom name="shelter_col_nw" type="box" pos="9.1 4.25 1.68" size="0.08 0.08 1.68" material="mat_steel_dark" contype="0" conaffinity="0"/>
    <geom name="shelter_col_ne" type="box" pos="13.1 4.25 1.68" size="0.08 0.08 1.68" material="mat_steel_dark" contype="0" conaffinity="0"/>
    <geom name="shelter_beam_front" type="box" pos="11.1 1.75 3.10" size="2.10 0.07 0.06" material="mat_steel_dark" contype="0" conaffinity="0"/>
    <geom name="shelter_beam_back" type="box" pos="11.1 4.25 3.36" size="2.10 0.07 0.06" material="mat_steel_dark" contype="0" conaffinity="0"/>
    <geom name="shelter_back_wall" type="box" pos="11.1 4.32 1.65" size="2.05 0.035 1.65" material="mat_corrugated" contype="0" conaffinity="0"/>
    <geom name="shelter_roof" type="box" pos="11.1 3.02 3.32" size="2.28 1.50 0.045" euler="0.112 0 0"
          material="mat_corrugated" contype="0" conaffinity="0"/>

    <!-- Grounded freight crates, pallets & cardboard cartons (off-corridor staging) -->
    <geom name="crate_steel_n1" type="box" pos="3.2 3.30 0.56" size="0.65 0.46 0.56" material="mat_corrugated" contype="0" conaffinity="0"/>
    <geom name="crate_cardboard_n1" type="box" pos="2.95 3.25 1.38" size="0.33 0.30 0.26" material="mat_cardboard" contype="0" conaffinity="0"/>
    <geom name="crate_cardboard_n2" type="box" pos="3.52 3.32 1.32" size="0.23 0.26 0.20" material="mat_cardboard" contype="0" conaffinity="0"/>
    <geom name="pallet_bay_1" type="box" pos="10.2 3.10 0.065" size="0.62 0.52 0.065" material="mat_wood_pallet" contype="0" conaffinity="0"/>
    <geom name="crate_bay_card_1" type="box" pos="9.95 3.10 0.43" size="0.34 0.36 0.30" material="mat_cardboard" contype="0" conaffinity="0"/>
    <geom name="crate_bay_card_2" type="box" pos="10.52 3.16 0.36" size="0.24 0.28 0.23" material="mat_cardboard" contype="0" conaffinity="0"/>
    <geom name="crate_bay_steel_2" type="box" pos="11.85 3.15 0.48" size="0.56 0.44 0.48" material="mat_corrugated" contype="0" conaffinity="0"/>
    <geom name="pallet_south_1" type="box" pos="9.4 -3.25 0.065" size="0.58 0.48 0.065" material="mat_wood_pallet" contype="0" conaffinity="0"/>
    <geom name="crate_south_steel" type="box" pos="9.4 -3.25 0.46" size="0.48 0.38 0.33" material="mat_corrugated" contype="0" conaffinity="0"/>
    <geom name="crate_south_card" type="box" pos="9.4 -3.20 1.01" size="0.30 0.28 0.22" material="mat_cardboard" contype="0" conaffinity="0"/>

    <!-- Natural angular faceted rocks along grass verges & mud border -->
    {rocks_xml}

    <!-- Real 3D Robots: Tiangong 2.0 (STL), Unitree Go2 (16 .obj), SC2I 4WD4WS AGV, DJI M350 RTK -->
    {ET.tostring(tk_body, encoding="unicode")}
    {ET.tostring(go2_body, encoding="unicode")}
    {_upgraded_industrial_agv_xml(spawn_xyz=(1.05, -1.55, 0.260))}
    {_dji_m350_xml(pos_xyz=(2.45, 1.45, 2.72))}
  </worldbody>
</mujoco>
"""
    xml_path = _enforce_nas_path(REPLAY_XML_DIR / "scene_yard_stills.xml")
    xml_path.write_text(xml, encoding="utf-8")

    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)

    # Set Tiangong 2.0 natural balanced standing pose (angled 3/4 toward Go2 & yard so torso/front reads clearly)
    for jname, qval in zip(TIENKUNG_MUJOCO_JOINTS, TIENKUNG_DEFAULT_DOF_POS):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        if jid >= 0:
            data.qpos[int(model.jnt_qposadr[jid])] = float(qval)
    tk_root_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "tk_root")
    tk_qadr = int(model.jnt_qposadr[tk_root_jid])
    data.qpos[tk_qadr : tk_qadr + 3] = [0.95, 1.05, 1.00]
    data.qpos[tk_qadr + 3 : tk_qadr + 7] = _yaw_to_quat_wxyz(math.radians(-68.0))

    # Set Unitree Go2 nominal standing pose on wet cobblestone edge facing south-southeast (crisp 3/4 side-front)
    go2_nom = {
        "FL": (0.04, 0.80, -1.56),
        "FR": (-0.04, 0.80, -1.56),
        "RL": (0.04, 0.84, -1.58),
        "RR": (-0.04, 0.84, -1.58),
    }
    for leg, vals in go2_nom.items():
        for jt, val in zip(("hip", "thigh", "calf"), vals):
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{leg}_{jt}_joint")
            if jid >= 0:
                data.qpos[int(model.jnt_qposadr[jid])] = float(val)
    go2_root_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "go2_root")
    go2_qadr = int(model.jnt_qposadr[go2_root_jid])
    data.qpos[go2_qadr : go2_qadr + 3] = [2.45, -0.15, 0.34]
    data.qpos[go2_qadr + 3 : go2_qadr + 7] = _yaw_to_quat_wxyz(math.radians(-78.0))

    # Set SC2I AGV fully in-frame on dry asphalt staging apron facing east-northeast (3/4 front-side profile)
    agv_root_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "agv_root")
    agv_qadr = int(model.jnt_qposadr[agv_root_jid])
    data.qpos[agv_qadr : agv_qadr + 3] = [1.05, -1.65, 0.260]
    data.qpos[agv_qadr + 3 : agv_qadr + 7] = _yaw_to_quat_wxyz(math.radians(24.0))

    # Exact sub-millimeter visual grounding pass so all 3 ground robots sit flush at z = 0.000
    mujoco.mj_forward(model, data)
    tk_min_z = _compute_body_subtree_visual_min_z(model, data, "Base_link")
    go2_min_z = _compute_body_subtree_visual_min_z(model, data, "base")
    agv_min_z = _compute_body_subtree_visual_min_z(model, data, "agv_chassis")
    data.qpos[tk_qadr + 2] -= tk_min_z
    data.qpos[go2_qadr + 2] -= go2_min_z
    data.qpos[agv_qadr + 2] -= agv_min_z
    mujoco.mj_forward(model, data)

    # Verify exact grounding residual <= 1 mm for all 3 ground robots
    tk_res_z = _compute_body_subtree_visual_min_z(model, data, "Base_link")
    go2_res_z = _compute_body_subtree_visual_min_z(model, data, "base")
    agv_res_z = _compute_body_subtree_visual_min_z(model, data, "agv_chassis")
    if max(abs(tk_res_z), abs(go2_res_z), abs(agv_res_z)) > 0.002:
        raise RuntimeError(
            f"Robot grounding check failed: tk={tk_res_z:.4f}, go2={go2_res_z:.4f}, agv={agv_res_z:.4f}"
        )

    m350_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "dji_m350_rtk")
    m350_mid = int(model.body_mocapid[m350_bid])
    # Hovering in clear open sky left of the shelter roof so silhouette reads cleanly
    data.mocap_pos[m350_mid] = [2.65, 1.55, 2.85]
    data.mocap_quat[m350_mid] = _yaw_to_quat_wxyz(math.radians(-42.0))
    mujoco.mj_forward(model, data)

    renderer = mujoco.Renderer(model, height=STILL_H, width=STILL_W)
    scene_opt = _make_render_scene_option()

    # Still 1: Elevated 3/4 establishing shot showing all 3 grounded robots uncropped + hovering M350 + 5 terrains
    cam_ov = mujoco.MjvCamera()
    cam_ov.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam_ov.lookat[:] = [3.10, -0.05, 0.92]
    cam_ov.distance = 8.10
    cam_ov.elevation = -17.5
    cam_ov.azimuth = 38.0
    renderer.update_scene(data, camera=cam_ov, scene_option=scene_opt)
    ov_rgb = renderer.render().copy()
    ov_info = _save_and_verify_still_png(
        ov_rgb,
        out_dir / "scene_overview_3d_egl.png",
        "Elevated 3/4 multi-robot yard establishing shot (Tiangong 2.0 + Unitree Go2 + SC2I AGV + hovering DJI M350 RTK)",
    )
    ov_info["robot_grounding_min_z_m"] = {
        "tiangong2_lite": round(tk_res_z, 5),
        "unitree_go2": round(go2_res_z, 5),
        "sc2i_agv": round(agv_res_z, 5),
    }

    # Still 2: True top-down bird's-eye aerial shot from M350 perspective (park M350 above camera frustum)
    data.mocap_pos[m350_mid] = [4.8, 0.0, 26.0]
    mujoco.mj_forward(model, data)
    cam_ae = mujoco.MjvCamera()
    cam_ae.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam_ae.lookat[:] = [5.15, 0.0, 0.0]
    cam_ae.distance = 17.8
    cam_ae.elevation = -88.8
    cam_ae.azimuth = 90.0
    renderer.update_scene(data, camera=cam_ae, scene_option=scene_opt)
    ae_rgb = renderer.render().copy()
    ae_info = _save_and_verify_still_png(
        ae_rgb,
        out_dir / "scene_aerial_3d_egl.png",
        "Bird's-eye aerial view from M350 height showing 5 distinct Poly Haven PBR terrains, crates & all 3 ground robots",
    )
    ae_info["terrains_visible"] = [
        "dry_asphalt",
        "wet_stone",
        "brown_mud",
        "grass_verge",
        "concrete_bay",
    ]
    renderer.close()

    print(
        f"  [OK] scene_overview_3d_egl.png ({ov_info['size_bytes']//1024} KB, lum={ov_info['luminance_mean']}, "
        f"ground_z={ov_info['robot_grounding_min_z_m']})"
    )
    print(
        f"  [OK] scene_aerial_3d_egl.png ({ae_info['size_bytes']//1024} KB, lum={ae_info['luminance_mean']})"
    )
    return {
        "overview_3q": ov_info,
        "aerial_topdown": ae_info,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Render 4 real 3D MuJoCo EGL motion replay GIFs + 2 1280x720 scene stills.")
    parser.add_argument("--run-id", type=str, default="realistic_v1")
    parser.add_argument("--stills-only", action="store_true", help="Render only the 2 1280x720 scene stills and preserve verified replays.")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.run_id or ""):
        raise ValueError(f"Invalid --run-id='{args.run_id}': must match ^[A-Za-z0-9_-]+$.")

    out_dir = _enforce_nas_path(NAS_USER_ROOT / "data" / "episodes" / args.run_id / "replays_3d")
    out_dir.mkdir(parents=True, exist_ok=True)
    mpath = _enforce_nas_path(out_dir / "replays_manifest.json")
    t0 = time.perf_counter()

    pngs_hi = _ensure_mjcf_pbr_pngs_hires()
    scene_stills = render_3d_scene_stills(out_dir, pngs_hi)

    if args.stills_only:
        if not mpath.is_file():
            raise FileNotFoundError(f"--stills-only requires existing '{mpath}' with verified replays.")
        existing = json.loads(mpath.read_text(encoding="utf-8"))
        replays_dict = existing.get("replays", {})
        if not isinstance(replays_dict, dict) or not set(REQUIRED_REPLAY_KEYS).issubset(set(replays_dict.keys())):
            raise RuntimeError("Existing replays_manifest.json is missing required replay keys.")
        for rkey in REQUIRED_REPLAY_KEYS:
            rmeta = replays_dict[rkey]
            fname = str(rmeta.get("file", ""))
            exp_sha = str(rmeta.get("sha256", ""))
            gpath = _enforce_nas_path(out_dir / fname) if fname and Path(fname).name == fname else None
            if (
                gpath is None
                or not gpath.is_file()
                or not exp_sha
                or hashlib.sha256(gpath.read_bytes()).hexdigest() != exp_sha
            ):
                raise RuntimeError(f"--stills-only failed closed: replay '{rkey}' failed SHA-256 verification.")
        manifest = {
            **existing,
            "scene_stills_resolution_wh": [STILL_W, STILL_H],
            "scene_stills_provenance": STILL_PROVENANCE,
            "scene_stills": scene_stills,
        }
    else:
        pngs = _ensure_mjcf_pbr_pngs()
        res_tk = render_tiangong_walk_replay(out_dir / "replay_tiangong_walk.gif", pngs)
        res_go2 = render_go2_trot_replay(out_dir / "replay_go2_trot.gif", pngs)
        res_skid = render_agv_blind_skid_replay(out_dir / "replay_agv_blind_skid.gif", pngs)
        res_agv = render_agv_probe_replay(out_dir / "replay_agv_probe.gif", pngs)
        manifest = {
            "schema_version": "realistic_v1_mujoco_3d_replays_v1",
            "render_backend": f"MuJoCo_{mujoco.mj_versionString()}_EGL_3D_Perspective",
            "mujoco_version": mujoco.mj_versionString(),
            "resolution_wh": [FRAME_W, FRAME_H],
            "fps": FPS,
            "canonical_terrain_physics": {
                "terrain_priority": 2,
                "dry_asphalt_mu": CANONICAL_DRY_MU,
                "wet_stone_mu": CANONICAL_WET_MU,
                "mud_soil_mu": CANONICAL_MUD_MU,
                "mud_solref": CANONICAL_MUD_SOLREF,
                "mud_solimp": CANONICAL_MUD_SOLIMP,
            },
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "replays": {
                "tiangong_walk": res_tk,
                "go2_trot": res_go2,
                "agv_blind_skid": res_skid,
                "agv_probe": res_agv,
            },
            "scene_stills_resolution_wh": [STILL_W, STILL_H],
            "scene_stills_provenance": STILL_PROVENANCE,
            "scene_stills": scene_stills,
        }

    tmp_m = _enforce_nas_path(out_dir / f".replays_manifest.part.{os.getpid()}.json")
    tmp_m.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_m, mpath)
    print(f"[OK] Rendered & verified all 4 3D EGL replays & 2 1280x720 stills in {time.perf_counter() - t0:.2f} s -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
