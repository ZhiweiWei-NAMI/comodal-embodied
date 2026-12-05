"""MuJoCo 3.3.2 + Project Chrono 10.0.0 SCM 4-Trap Scene Builder & Runtime Environment.

Consumes `UniversalSceneSpec` (shared 1:1 with Blender & Isaac Sim 4.5.0) to build
self-contained MuJoCo 3.3.2 MJCF worlds for multiple robot embodiments (SC2I AGV,
Unitree Go2 EDU, Parametric Tracked Rover, OOD Heavy Warthog, OOD Heavy B2), and
provides `CrossUmweltMuJoCoEnv` with:
  1. Chrono 10.0.0 SCM deformable soil wrench injection (`DeformableSoilGrid` via `mj_applyFT`),
  2. Trap 1 compliant-sedge vs rigid-woody-shrub velocity-proportional bending resistance,
  3. Trap 4 runtime hardware drift (payload surge, mud-tire friction decay, leg torque derating),
  4. Calibrated UAV nadir RGB + synthetic 16-bit LWIR thermal image rendering (aligned with
     `configs/sensors/multimodal_calib.yaml`),
  5. 100 Hz proprioceptive telemetry & 296-byte FP16 experience memory export.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import mujoco
import numpy as np
import yaml
from scipy.ndimage import gaussian_filter

from envs.physics_regimes import DeformableSoilGrid
from u_physreuse.sim.robot_mesh_library import (
    build_mujoco_visual_assets_and_geoms,
    get_robot_mesh_assembly,
    list_supported_embodiments,
)
from u_physreuse.sim.universal_scene import (
    PROJECT_ROOT,
    U_MJCF_DIR,
    TrapZoneSpec,
    UniversalSceneSpec,
)

COHORT_YAML = PROJECT_ROOT / "configs" / "u_physreuse" / "embodiment_cohort.yaml"


def _camera_xyaxes(pos: Tuple[float, float, float], lookat: Tuple[float, float, float], up: Tuple[float, float, float]) -> str:
    """Convert (pos, lookat, up) into MuJoCo camera `xyaxes` (right_x, right_y, right_z, up_x, up_y, up_z)."""
    p = np.asarray(pos, dtype=np.float64)
    l = np.asarray(lookat, dtype=np.float64)
    u = np.asarray(up, dtype=np.float64)
    forward = l - p
    forward /= max(1e-9, float(np.linalg.norm(forward)))
    right = np.cross(forward, u)
    if np.linalg.norm(right) < 1e-6:
        right = np.cross(forward, np.array([0.0, 1.0, 0.0]))
    right /= max(1e-9, float(np.linalg.norm(right)))
    true_up = np.cross(right, forward)
    true_up /= max(1e-9, float(np.linalg.norm(true_up)))
    vals = list(right) + list(true_up)
    return " ".join(f"{v:.6f}" for v in vals)


def _hfov_to_fovy_deg(hfov_deg: float, width: int, height: int) -> float:
    aspect = float(width) / max(1.0, float(height))
    fovy_rad = 2.0 * math.atan(math.tan(math.radians(hfov_deg) * 0.5) / aspect)
    return math.degrees(fovy_rad)


def _build_parametric_robot_xml(embodiment_id: str, mu_16d: List[float], start_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0)) -> Tuple[List[str], str, str]:
    """Build primitive collision bodies and attach the catalog's visual assembly."""
    (
        mass, length, width, height, clearance, contact_r, _n_contacts,
        _vmax, max_torque, _pressure, is_wheeled, is_tracked, is_quad, _is_biped, eye_h, _payload_ratio
    ) = [float(v) for v in mu_16d]

    supported = embodiment_id in list_supported_embodiments()
    parent_body_poses: Dict[
        str, Tuple[Tuple[float, float, float], Tuple[float, float, float, float]]
    ] = {}
    identity = (1.0, 0.0, 0.0, 0.0)
    collision_group = 3 if supported else 0

    def build_visuals():
        if supported:
            return build_mujoco_visual_assets_and_geoms(
                embodiment_id, prefix="robot_vis_", use_builder_roles=True,
                parent_body_poses=parent_body_poses,
            )
        return [], {}

    sx, sy, sz = start_xyz
    if is_wheeled > 0.5 or is_tracked > 0.5:
        chassis_hx = length * 0.45
        chassis_hy = width * 0.38
        chassis_hz = height * 0.28
        chassis_mass = mass * 0.72
        n_axles = 3 if is_tracked > 0.5 else 2
        if supported:
            assembly = get_robot_mesh_assembly(embodiment_id)
            parts = {part.id: part for part in assembly.parts}
            wheel = parts["front_left_wheel_link"]
            fl_x, fl_y, wheel_r = wheel.world_pos_xyz
            wheel_x, wheel_y = abs(fl_x), abs(fl_y)
            # Jackal's fender origin is its base link origin. Its base mesh has an offset.
            base = parts.get("front_fender")
            if base is None:
                base = next(part for part in parts.values() if part.body_role == "base")
            base_z = base.world_pos_xyz[2]
            chassis_offset = max(0.05, max(0.05, clearance * 0.6) + chassis_hz - base_z)
        else:
            wheel_r = max(0.06, contact_r)
            wheel_x, wheel_y = chassis_hx * 0.75, width * 0.48
            base_z = wheel_r + max(0.06, clearance * 0.5) + height * 0.25
            chassis_offset = 0.0
        wheel_w = max(0.04, wheel_r * 0.6)
        xs = np.linspace(-wheel_x, wheel_x, n_axles)
        wheel_mass = (mass * 0.28) / float(n_axles * 2)
        wheels = [
            (f"wheel_{ai}_{side}", float(wx), wy)
            for ai, wx in enumerate(xs) for side, wy in (("l", wheel_y), ("r", -wheel_y))
        ]
        parent_body_poses["robot_base"] = ((0.0, 0.0, base_z), identity)
        for wname, wx, wy in wheels:
            parent_body_poses[wname] = ((wx, wy, wheel_r), identity)
        robot_assets, geoms_by_body = build_visuals()

        wheel_bodies = []
        actuators = []
        for wname, wx, wy in wheels:
            jname = f"{wname}_joint"
            wz = wheel_r - base_z
            wheel_visuals = "\n".join(geoms_by_body.get(wname, ()))
            wheel_bodies.append(
                f'      <body name="{wname}" pos="{wx:.12g} {wy:.12g} {wz:.12g}">\n'
                f'        <joint name="{jname}" type="hinge" axis="0 1 0" damping="0.8"/>\n'
                f'        <geom name="{wname}_geom" type="cylinder" size="{wheel_r:.12g} {wheel_w*0.5:.4f}" '
                f'euler="1.5707963 0 0" mass="{wheel_mass:.3f}" rgba="0.12 0.13 0.14 1" '
                f'friction="0.85 0.01 0.002" group="{collision_group}"/>\n'
                f'{wheel_visuals}\n'
                f'      </body>'
            )
            actuators.append(
                f'    <velocity name="{wname}_act" joint="{jname}" kv="18.0" '
                f'ctrlrange="-25 25" forcerange="{-max_torque:.2f} {max_torque:.2f}"/>'
            )
        body_rgba = "0.86 0.58 0.10 1" if "warthog" in embodiment_id else ("0.22 0.48 0.72 1" if is_wheeled > 0.5 else "0.26 0.56 0.34 1")
        robot_xml = (
            f'    <body name="robot_base" pos="{sx:.12g} {sy:.12g} {sz + base_z:.12g}">\n'
            f'      <freejoint name="robot_root"/>\n'
            f'      <geom name="chassis_geom" type="box" size="{chassis_hx:.4f} {chassis_hy:.4f} {chassis_hz:.4f}" '
            f'pos="0 0 {chassis_offset:.12g}" mass="{chassis_mass:.3f}" rgba="{body_rgba}" group="{collision_group}"/>\n'
            f'      <site name="imu_site" pos="0 0 {chassis_hz*0.5:.4f}" size="0.03" rgba="0 0 0 0" group="{collision_group}"/>\n'
            f'      <camera name="robot_fpv_cam" pos="{chassis_hx:.4f} 0 {max(0.12, eye_h - base_z):.4f}" '
            f'xyaxes="0 -1 0 0 0 1" fovy="65"/>\n'
            + "\n".join(geoms_by_body.get("robot_base", ()))
            + "\n" + "\n".join(wheel_bodies)
            + "\n    </body>"
        )
        return robot_assets, robot_xml, "\n".join(actuators)

    # Articulated 12-DoF parametric quadruped (Go2 EDU / ANYmal-C / ANYmal-D / Unitree B2)
    thigh_len = max(0.18, clearance * 0.62)
    calf_len = max(0.18, clearance * 0.62)
    paw_r = max(0.020, contact_r)
    trunk_z = paw_r + thigh_len + calf_len
    trunk_hx = length * 0.42
    trunk_hy = width * 0.36
    trunk_hz = height * 0.22
    foot_mass = min(0.08, mass * 0.02)
    remaining = mass - 4.0 * foot_mass
    trunk_mass = remaining * 0.64
    leg_mass = (remaining * 0.36) / 4.0

    leg_xml = []
    act_xml = []
    hip_offsets = [
        ("fl", trunk_hx * 0.78, trunk_hy * 0.95),
        ("fr", trunk_hx * 0.78, -trunk_hy * 0.95),
        ("rl", -trunk_hx * 0.78, trunk_hy * 0.95),
        ("rr", -trunk_hx * 0.78, -trunk_hy * 0.95),
    ]
    parent_body_poses["robot_base"] = ((0.0, 0.0, trunk_z), identity)
    for lname, hx, hy in hip_offsets:
        thigh_y = 0.045 if hy > 0 else -0.045
        parent_body_poses[f"{lname}_hip"] = ((hx, hy, trunk_z), identity)
        parent_body_poses[f"{lname}_thigh"] = ((hx, hy + thigh_y, trunk_z), identity)
        parent_body_poses[f"{lname}_calf"] = ((hx, hy + thigh_y, trunk_z - thigh_len), identity)
    robot_assets, geoms_by_body = build_visuals()

    for lname, hx, hy in hip_offsets:
        hip_visuals, thigh_visuals, calf_visuals = (
            "\n".join(geoms_by_body.get(f"{lname}_{part}", ()))
            for part in ("hip", "thigh", "calf")
        )
        leg_xml.append(
            f'      <body name="{lname}_hip" pos="{hx:.12g} {hy:.12g} 0">\n'
            f'        <joint name="{lname}_hip_joint" type="hinge" axis="1 0 0" range="-0.6 0.6" damping="1.5"/>\n'
            f'        <geom name="{lname}_hip_geom" type="capsule" fromto="0 0 0 0 {0.04 if hy>0 else -0.04:.4f} 0" '
            f'size="{paw_r*1.2:.4f}" mass="{leg_mass*0.25:.12g}" rgba="0.18 0.20 0.23 1" group="{collision_group}"/>\n'
            f'{hip_visuals}\n'
            f'        <body name="{lname}_thigh" pos="0 {0.045 if hy>0 else -0.045:.4f} 0">\n'
            f'          <joint name="{lname}_thigh_joint" type="hinge" axis="0 1 0" range="-1.5 2.0" damping="1.5"/>\n'
            f'          <geom name="{lname}_thigh_geom" type="capsule" fromto="0 0 0 0 0 {-thigh_len:.12g}" '
            f'size="{paw_r*1.15:.4f}" mass="{leg_mass*0.45:.12g}" rgba="0.24 0.27 0.31 1" group="{collision_group}"/>\n'
            f'{thigh_visuals}\n'
            f'          <body name="{lname}_calf" pos="0 0 {-thigh_len:.12g}">\n'
            f'            <joint name="{lname}_calf_joint" type="hinge" axis="0 1 0" range="-2.4 0" damping="1.2"/>\n'
            f'            <geom name="{lname}_calf_geom" type="capsule" fromto="0 0 0 0 0 {-calf_len:.12g}" '
            f'size="{paw_r*0.95:.4f}" mass="{leg_mass*0.30:.12g}" rgba="0.14 0.16 0.18 1" group="{collision_group}"/>\n'
            f'            <geom name="{lname}_foot_geom" type="sphere" pos="0 0 {-calf_len:.12g}" '
            f'size="{paw_r:.4f}" mass="{foot_mass:.12g}" rgba="0.08 0.09 0.10 1" group="{collision_group}" friction="0.85 0.01 0.002"/>\n'
            f'{calf_visuals}\n'
            f'          </body>\n'
            f'        </body>\n'
            f'      </body>'
        )
        for jpart, kp in (("hip", 60.0), ("thigh", 80.0), ("calf", 80.0)):
            jname = f"{lname}_{jpart}_joint"
            act_xml.append(
                f'    <position name="{lname}_{jpart}_act" joint="{jname}" kp="{kp:.1f}" kv="4.0" '
                f'forcerange="{-max_torque:.2f} {max_torque:.2f}"/>'
            )

    trunk_rgba = "0.78 0.22 0.18 1" if "b2" in embodiment_id else "0.76 0.78 0.80 1"
    robot_xml = (
        f'    <body name="robot_base" pos="{sx:.12g} {sy:.12g} {sz + trunk_z:.12g}">\n'
        f'      <freejoint name="robot_root"/>\n'
        f'      <geom name="chassis_geom" type="box" size="{trunk_hx:.4f} {trunk_hy:.4f} {trunk_hz:.4f}" '
        f'mass="{trunk_mass:.12g}" rgba="{trunk_rgba}" group="{collision_group}"/>\n'
        f'      <site name="imu_site" pos="0 0 {trunk_hz*0.5:.4f}" size="0.03" rgba="0 0 0 0" group="{collision_group}"/>\n'
        f'      <camera name="robot_fpv_cam" pos="{trunk_hx:.4f} 0 {max(0.08, eye_h - trunk_z):.4f}" '
        f'xyaxes="0 -1 0 0 0 1" fovy="65"/>\n'
        + "\n".join(geoms_by_body.get("robot_base", ()))
        + "\n" + "\n".join(leg_xml)
        + "\n    </body>"
    )
    return robot_assets, robot_xml, "\n".join(act_xml)


# Match the dimensions and buried edge of universal_scene._generate_trapezoid_ramp_obj.
_RAMP_HX, _RAMP_HY = 5.0, 2.25
_RAMP_RUN = min(3.2, _RAMP_HX * 0.8)
_RAMP_FILLET = min(0.55, _RAMP_RUN / 4)
_RAMP_SHOULDER_INNER = 0.56 * _RAMP_HY


def _ramp_height(zone: TrapZoneSpec, x: float, y: float) -> float:
    """Return the ramp top at local coordinates, including its buried edge."""
    d = _RAMP_HX - abs(x)
    run, fillet = _RAMP_RUN, _RAMP_FILLET
    if d < fillet:
        rise = max(0.0, d) ** 2 / (2 * fillet)
    elif d <= run - fillet:
        rise = d - fillet / 2
    elif d < run + fillet:
        rise = run - fillet / 2 - (run + fillet - d) ** 2 / (4 * fillet)
    else:
        rise = run - fillet / 2
    shoulder = _shoulder_scale(abs(y))
    return zone.center_xyz[2] - 0.014 + math.tan(math.radians(zone.slope_deg)) * rise * shoulder


def _shoulder_scale(y: float) -> float:
    t = min(1.0, max(0.0, (y - _RAMP_SHOULDER_INNER) / (_RAMP_HY - _RAMP_SHOULDER_INNER)))
    return 1 - t * t * (3 - 2 * t)


def _surface_height_at(zone: TrapZoneSpec, x: float, y: float) -> float:
    if zone.geometry_type == "slope_ramp":
        cx, cy, _ = zone.center_xyz
        return _ramp_height(zone, x - cx, y - cy)
    return 0.001


def _emit_trap3_ramp_colliders(zone: TrapZoneSpec) -> List[str]:
    """Tile the deck, grades, rounded grade transitions, and concave shoulders."""
    cx, cy, _ = zone.center_xyz
    hx, hy, inner = _RAMP_HX, _RAMP_HY, _RAMP_SHOULDER_INNER
    run, fillet = _RAMP_RUN, _RAMP_FILLET
    # Subdivide the quadratic fillets, keeping the linear grade and deck whole.
    climb = np.concatenate((
        np.linspace(-hx, -hx + fillet, 5),
        np.linspace(-hx + run - fillet, -hx + run + fillet, 5),
    ))
    xs = np.concatenate((climb, -climb[::-1]))
    # Bound the height step at the steepest point of the smoothstep shoulder.
    ys = np.linspace(inner, hy, 73)
    strips = [(-inner, inner)]
    strips.extend(zip(ys[:-1], ys[1:]))
    strips.extend(zip(-ys[1:], -ys[:-1]))

    # The OBJ linearly interpolates the smoothstep at these lateral vertices.
    # Split the difference so the boxes stay close to both surfaces.
    mesh_ys = hy * np.array([0.56, 0.68, 0.78, 0.88, 0.95, 1.0])
    mesh_scales = [_shoulder_scale(y) for y in mesh_ys]
    buried_z = zone.center_xyz[2] - 0.014
    climb_heights = [_ramp_height(zone, x, 0.0) - buried_z for x in xs]
    lines = []
    thickness = 0.02
    for iy, (y0, y1) in enumerate(strips):
        y = (y0 + y1) * 0.5
        shoulder = 0.5 * (_shoulder_scale(abs(y)) + np.interp(abs(y), mesh_ys, mesh_scales))
        heights = [buried_z + h * shoulder for h in climb_heights]
        for ix, (x0, x1) in enumerate(zip(xs[:-1], xs[1:])):
            z0, z1 = heights[ix:ix + 2]
            if max(z0, z1) <= 0.0:
                continue
            pitch = -math.atan2(z1 - z0, x1 - x0)
            x = cx + (x0 + x1) * 0.5 - thickness * math.sin(pitch)
            z = (z0 + z1) * 0.5 - thickness * math.cos(pitch)
            half_length = 0.5 * math.hypot(x1 - x0, z1 - z0)
            lines.append(
                f'    <geom name="{zone.zone_id}_col_{iy}_{ix}" type="box" '
                f'pos="{x:.12g} {cy + y:.12g} {z:.12g}" euler="0 {pitch:.12g} 0" '
                f'size="{half_length + 1e-8:.12g} {(y1 - y0) * 0.5 + 1e-8:.12g} {thickness}" '
                f'friction="{zone.surface_mu:.3f} 0.01 0.002" priority="2" group="3"/>'
            )
    return lines


def build_mujoco_traps_xml(
    scene: UniversalSceneSpec,
    embodiment_id: str,
    out_xml_path: Optional[Path] = None,
    cohort_yaml: Path = COHORT_YAML,
) -> Path:
    """Emit a self-contained MuJoCo 3.3.2 MJCF XML strictly matching `UniversalSceneSpec`."""
    cohort = yaml.safe_load(cohort_yaml.read_text(encoding="utf-8"))
    if embodiment_id not in cohort["embodiments"]:
        raise KeyError(f"Unknown embodiment '{embodiment_id}' in {cohort_yaml}")
    mu_16d = cohort["embodiments"][embodiment_id]["mu_16d"]

    if out_xml_path is None:
        out_xml_path = U_MJCF_DIR / f"cross_umwelt_{embodiment_id}.xml"
    out_xml_path.parent.mkdir(parents=True, exist_ok=True)

    # Asset textures & materials (reusing verified Poly Haven _mjcf_png files)
    asset_lines = [
        '    <texture type="skybox" builtin="gradient" rgb1="0.46 0.62 0.82" rgb2="0.82 0.86 0.90" width="256" height="256"/>',
    ]
    for mid, mspec in scene.materials.items():
        tex_abs = PROJECT_ROOT / mspec.mjcf_png_rel
        tex = ""
        rgba = mspec.base_rgba
        if mspec.mjcf_png_rel and tex_abs.is_file():
            asset_lines.append(f'    <texture name="tex_{mid}" type="2d" file="{tex_abs}"/>')
            tex = f'texture="tex_{mid}" texrepeat="{mspec.uv_repeat[0]} {mspec.uv_repeat[1]}"'
            rgba = (*mspec.texture_tint, 1.0)
        color = " ".join(map(str, rgba))
        gloss = 1.0 - mspec.roughness
        asset_lines.append(
            f'    <material name="mat_{mid}" {tex} rgba="{color}" specular="{gloss:.3f}" shininess="{gloss:.3f}"/>'
        )

    # MuJoCo applies scale at mesh compilation, so reuse each (OBJ, scale) pair.
    mesh_names = {}

    def mesh_name(rel, scale=1.0, shell=False):
        key = rel, scale, shell
        if key not in mesh_names:
            name = f"{Path(rel).stem}_{len(mesh_names)}"
            attrs = dict(name=name, file=str(PROJECT_ROOT / rel), scale=f"{scale} {scale} {scale}")
            if shell:
                attrs["inertia"] = "shell"
            asset_lines.append(ET.tostring(ET.Element("mesh", attrs), encoding="unicode"))
            mesh_names[key] = name
        return mesh_names[key]

    env_materials = {}

    def env_part_material(png_rel):
        if png_rel not in env_materials:
            idx = len(env_materials)
            texture = f"tex_env_{idx}"
            material = f"mat_env_{idx}"
            asset_lines.append(ET.tostring(ET.Element(
                "texture", name=texture, type="2d", file=str(PROJECT_ROOT / png_rel),
            ), encoding="unicode"))
            asset_lines.append(
                f'    <material name="{material}" texture="{texture}" rgba="1 1 1 1" '
                'specular="0.06" shininess="0.12"/>'
            )
            env_materials[png_rel] = material
        return env_materials[png_rel]

    def emit_env_instance(geom_prefix, instance, pos_xyz, yaw_rad, collision_radius_m=0.0):
        px, py, pz = pos_xyz
        scale = instance.get("scale", 1.0)
        parts = instance.get("mujoco_parts")
        if parts:
            meshes = [
                (f"{geom_prefix}_p{k}", part["mujoco_obj_rel"],
                 env_part_material(part["mujoco_diffuse_png_rel"]))
                for k, part in enumerate(parts)
            ]
        else:
            obj_rel = instance.get("mujoco_obj_rel") or instance["mesh_rel"]
            png_rel = instance.get("mujoco_diffuse_png_rel")
            material = env_part_material(png_rel) if png_rel else f'mat_{instance["material_id"]}'
            meshes = [(geom_prefix, obj_rel, material)]
        for name, obj_rel, material in meshes:
            mesh = mesh_name(obj_rel, scale, shell=True)
            world_lines.append(
                f'    <geom name="{name}" type="mesh" mesh="{mesh}" '
                f'pos="{px:.9f} {py:.9f} {pz:.9f}" euler="0 0 {yaw_rad:.12f}" '
                f'material="{material}" contype="0" conaffinity="0" group="2"/>'
            )
        if collision_radius_m > 0:
            world_lines.append(
                f'    <geom name="{geom_prefix}_col" type="sphere" size="{collision_radius_m:.4f}" '
                f'pos="{px:.4f} {py:.4f} {max(0.15, collision_radius_m * 0.7):.4f}" '
                'priority="2" group="3"/>'
            )

    wx_mid = 0.5 * (scene.world_x_range_m[0] + scene.world_x_range_m[1])
    wy_mid = 0.5 * (scene.world_y_range_m[0] + scene.world_y_range_m[1])
    az, el = map(math.radians, (scene.sun_azimuth_deg, scene.sun_elevation_deg))
    sun = (-math.cos(el) * math.cos(az), -math.cos(el) * math.sin(az), -math.sin(el))
    sun_dir = " ".join(f"{v:.8f}" for v in sun)
    world_lines = [
        f'    <light name="sun_light" directional="true" dir="{sun_dir}" ambient="0.25 0.24 0.21" diffuse="0.89 0.84 0.73" specular="0.17 0.17 0.15" castshadow="true"/>',
        '    <light name="sky_fill" directional="true" dir="-0.24 0.44 -0.86" ambient="0.15 0.17 0.21" diffuse="0.29 0.34 0.39" castshadow="false"/>',
        f'    <geom name="ground_base" type="plane" pos="{wx_mid:.2f} {wy_mid:.2f} 0" '
        f'size="{scene.world_size_xy_m[0]*0.5:.2f} {scene.world_size_xy_m[1]*0.5:.2f} 0.1" '
        f'material="mat_ground_trail" friction="0.80 0.01 0.002" priority="1"/>',
    ]

    # Calibrated cameras matching UniversalSceneSpec
    for cam in scene.cameras:
        xyaxes = _camera_xyaxes(cam.pos_xyz, cam.lookat_xyz, cam.up_xyz)
        fovy = _hfov_to_fovy_deg(cam.hfov_deg, cam.resolution_wh[0], cam.resolution_wh[1])
        world_lines.append(
            f'    <camera name="{cam.camera_id}" pos="{cam.pos_xyz[0]:.3f} {cam.pos_xyz[1]:.3f} {cam.pos_xyz[2]:.3f}" '
            f'xyaxes="{xyaxes}" fovy="{fovy:.3f}"/>'
        )

    # Trap zones
    for z in scene.trap_zones:
        cx, cy, cz = z.center_xyz
        sx, sy, sz = z.size_xyz
        if z.geometry_type in ("flat_patch", "drift_corridor"):
            world_lines.append(
                f'    <geom name="{z.zone_id}_patch" type="box" pos="{cx:.3f} {cy:.3f} -0.002" '
                f'size="{sx*0.5:.3f} {sy*0.5:.3f} 0.003" material="mat_{z.material_id}" '
                f'friction="{z.surface_mu:.3f} 0.01 0.002" priority="2"/>'
            )
        elif z.geometry_type == "slope_ramp" and z.mesh_rel:
            mname = mesh_name(z.mesh_rel)
            world_lines.append(
                f'    <geom name="{z.zone_id}_ramp" type="mesh" mesh="{mname}" '
                f'pos="{cx:.3f} {cy:.3f} {cz:.3f}" material="mat_{z.material_id}" '
                'contype="0" conaffinity="0" mass="0" group="2"/>'
            )
            world_lines.extend(_emit_trap3_ramp_colliders(z))
        elif z.geometry_type == "vegetation_canopy" and z.mesh_rel:
            bed = "grass_bed" if "grass_bed" in scene.materials else z.material_id
            world_lines.append(
                f'    <geom name="{z.zone_id}_bed" type="box" pos="{cx:.3f} {cy:.3f} -0.002" '
                f'size="{sx*0.5:.6f} {sy*0.5:.6f} 0.003" material="mat_{bed}" '
                f'friction="{z.surface_mu:.3f} 0.01 0.002" priority="2"/>'
            )
            for i, tuft in enumerate(scene.tuft_offsets_for(z)):
                tx, ty, tz = tuft["pos_xyz"]
                emit_env_instance(
                    f"{z.zone_id}_tuft_{i:02d}",
                    {"mesh_rel": z.mesh_rel, "material_id": z.material_id, **tuft},
                    (cx + tx, cy + ty, cz + tz), tuft["yaw_rad"],
                )

    for instance in scene.static_boulders:
        emit_env_instance(instance["id"], instance, instance["pos_xyz"], instance.get("yaw_rad", 0.0),
                          collision_radius_m=instance.get("collision_radius_m", 0.0))
    for instance in scene.scenery_instances:
        emit_env_instance(instance["id"], instance, instance["pos_xyz"], instance.get("yaw_rad", 0.0))

    robot_assets, robot_xml, act_xml = _build_parametric_robot_xml(embodiment_id, mu_16d)
    asset_lines.extend(robot_assets)
    contact_xml = ""
    if embodiment_id == "tracked_rover_light":
        # The support wheels overlap adjacent tires on each side of the short Jackal wheelbase.
        excludes = [
            f'<exclude body1="wheel_{axle}_{side}" body2="wheel_{axle + 1}_{side}"/>'
            for axle in range(2) for side in ("l", "r")
        ]
        contact_xml = "<contact>" + "".join(excludes) + "</contact>"

    inertia_groups = "3 3" if robot_assets else "0 3"
    xml_text = f"""<mujoco model="u_physreuse_{embodiment_id}">
  <compiler angle="radian" autolimits="true" inertiagrouprange="{inertia_groups}"/>
  <option timestep="0.005" gravity="0 0 -9.81" integrator="implicitfast"/>
  <visual>
    <global offwidth="1280" offheight="720"/>
    <headlight active="0"/>
    <quality shadowsize="4096"/>
    <map znear="0.003" zfar="5.0"/>
  </visual>
  <asset>
{chr(10).join(asset_lines)}
  </asset>
  <worldbody>
{chr(10).join(world_lines)}
{robot_xml}
  </worldbody>
  {contact_xml}
  <actuator>
{act_xml}
  </actuator>
  <sensor>
    <accelerometer name="imu_acc" site="imu_site"/>
    <gyro name="imu_gyro" site="imu_site"/>
  </sensor>
</mujoco>
"""
    out_xml_path.write_text(xml_text, encoding="utf-8")
    return out_xml_path


@dataclass
class StepTelemetry:
    sim_time_s: float
    pos_xyz: Tuple[float, float, float]
    vel_xyz: Tuple[float, float, float]
    active_zone_id: Optional[str]
    slip_ratio: float
    imu_z_accel: float
    gyro_norm: float
    power_proxy_w: float
    drift_active: bool


@dataclass(frozen=True)
class _GroundContact:
    body_id: int
    geom_id: int
    radius: float
    width: float
    wheel_dof: Optional[int] = None
    local_foot_z: float = 0.0


class CrossUmweltMuJoCoEnv:
    """200 Hz MuJoCo 3.3.2 closed-loop runner coupled with Chrono 10.0.0 SCM soil & trap physics."""

    def __init__(self, xml_path: Path, scene: UniversalSceneSpec, embodiment_id: str) -> None:
        self.xml_path = xml_path
        self.scene = scene
        self.embodiment_id = embodiment_id
        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)
        self.base_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "robot_base")
        self.nominal_base_mass = float(self.model.body_mass[self.base_body_id])
        self.total_robot_mass = float(np.sum(self.model.body_mass[1:]))
        self.contact_bodies = self._find_ground_contacts()
        wheels = [contact for contact in self.contact_bodies if contact.wheel_dof is not None]
        self.wheel_geom_ids = np.array([contact.geom_id for contact in wheels], dtype=int)
        self.wheel_dof_ids = np.array([contact.wheel_dof for contact in wheels], dtype=int)
        self.wheel_radii = np.array([contact.radius for contact in wheels])
        self.nominal_wheel_friction = self.model.geom_friction[self.wheel_geom_ids].copy()
        self._nominal_wheel_priority = self.model.geom_priority[self.wheel_geom_ids].copy()
        self._drift_wheel_priority = int(self.model.geom_priority.max()) + 1
        self.front_leg_act_ids = np.array([
            aid for aid in range(self.model.nu)
            if self.model.actuator(aid).name.startswith(("fl_", "fr_"))
        ], dtype=int)
        self.nominal_front_leg_forcerange = self.model.actuator_forcerange[self.front_leg_act_ids].copy()
        self.nominal_front_leg_ctrlrange = self.model.actuator_ctrlrange[self.front_leg_act_ids].copy()
        self.soil_grids: Dict[str, DeformableSoilGrid] = {}
        self.drift_triggered = False

        # Attach calibrated Project Chrono 10.0.0 SCM soil grids to deformable trap zones
        for z in scene.trap_zones:
            if z.chrono_soil_profile:
                self.soil_grids[z.zone_id] = DeformableSoilGrid(
                    profile_name=z.chrono_soil_profile,
                    origin_xy=(z.center_xyz[0] - z.size_xyz[0] * 0.5, z.center_xyz[1] - z.size_xyz[1] * 0.5),
                    size_xy=(z.size_xyz[0], z.size_xyz[1]),
                    cell_size_m=0.10,
                )

        mujoco.mj_forward(self.model, self.data)

    def _find_ground_contacts(self) -> List[_GroundContact]:
        contacts = []
        for body_id in range(1, self.model.nbody):
            name = self.model.body(body_id).name
            if name.startswith("wheel_"):
                geom = self.model.geom(f"{name}_geom")
                radius, half_width = geom.size[:2]
                dof = int(self.model.joint(f"{name}_joint").dofadr[0])
                contacts.append(_GroundContact(body_id, geom.id, float(radius), 2 * float(half_width), dof))
            elif name.endswith("_calf"):
                geom = self.model.geom(f"{name[:-5]}_foot_geom")
                radius = float(geom.size[0])
                contacts.append(_GroundContact(
                    body_id, geom.id, radius, 2 * radius, local_foot_z=float(geom.pos[2]),
                ))
        return contacts

    def reset(self) -> None:
        self.model.body_mass[self.base_body_id] = self.nominal_base_mass
        self.model.geom_friction[self.wheel_geom_ids] = self.nominal_wheel_friction
        self.model.geom_priority[self.wheel_geom_ids] = self._nominal_wheel_priority
        self.model.actuator_forcerange[self.front_leg_act_ids] = self.nominal_front_leg_forcerange
        self.model.actuator_ctrlrange[self.front_leg_act_ids] = self.nominal_front_leg_ctrlrange
        self.drift_triggered = False
        for grid in self.soil_grids.values():
            grid.reset()
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_setConst(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)

    def _apply_drift(self) -> None:
        events = self.scene.drift_config.get("drift_events", {})
        payload = events.get("payload_surge_ratio", 0.35)
        ratio = float(np.mean(payload)) if isinstance(payload, (list, tuple)) else float(payload)
        payload_scale = 1.0 + ratio
        mud_scale = float(events.get("mud_tire_friction_decay", 0.35))
        torque_scale = float(events.get("quadruped_front_leg_torque_scale", 0.45))
        self.model.body_mass[self.base_body_id] = self.nominal_base_mass * payload_scale
        self.model.geom_friction[self.wheel_geom_ids, 0] = self.nominal_wheel_friction[:, 0] * mud_scale
        # Give the decayed tire coefficient precedence over the terrain coefficient.
        self.model.geom_priority[self.wheel_geom_ids] = self._drift_wheel_priority
        self.model.actuator_forcerange[self.front_leg_act_ids] = self.nominal_front_leg_forcerange * torque_scale
        mujoco.mj_setConst(self.model, mujoco.MjData(self.model))
        self.drift_triggered = True

    def _apply_soil_wrenches(self) -> None:
        if not self.soil_grids or self.data.ncon <= 0:
            return
        default_load_n = self.total_robot_mass * 9.81 / max(1, len(self.contact_bodies))
        terrain_contacts: Dict[int, float] = {}
        cf = np.zeros(6, dtype=np.float64)
        for idx in range(int(self.data.ncon)):
            c = self.data.contact[idx]
            g1, g2 = int(c.geom[0]), int(c.geom[1])
            b1, b2 = int(self.model.geom_bodyid[g1]), int(self.model.geom_bodyid[g2])
            if (b1 == 0) == (b2 == 0):
                continue
            robot_gid = g2 if b1 == 0 else g1
            mujoco.mj_contactForce(self.model, self.data, idx, cf)
            terrain_contacts[robot_gid] = terrain_contacts.get(robot_gid, 0.0) + max(0.0, float(cf[0]))
        if not terrain_contacts:
            return

        vel6 = np.zeros(6)
        for contact in self.contact_bodies:
            gid, radius, width = contact.geom_id, contact.radius, contact.width
            if gid not in terrain_contacts:
                continue
            offset = np.array([0.0, 0.0, -radius])
            if contact.wheel_dof is None:
                body_id = contact.body_id
                calf_z_axis = self.data.xmat[body_id].reshape(3, 3)[:, 2]
                center = self.data.xpos[body_id] + contact.local_foot_z * calf_z_axis
            else:
                center = self.data.geom_xpos[gid]
                axis = self.data.geom_xmat[gid].reshape(3, 3)[:, 2]
                offset -= np.dot(offset, axis) * axis
                radial_length = np.linalg.norm(offset)
                if radial_length > 1e-12:
                    offset *= radius / radial_length
                if abs(axis[2]) > 1e-6:
                    offset -= math.copysign(width * 0.5, axis[2]) * axis
            contact_pos = center + offset
            cx, cy, z_bot = float(contact_pos[0]), float(contact_pos[1]), float(contact_pos[2])
            zone = self._find_active_zone(cx, cy)
            if zone is None or zone.zone_id not in self.soil_grids:
                continue
            grid = self.soil_grids[zone.zone_id]
            if not grid.contains_xy(cx, cy):
                continue
            surface_z = _surface_height_at(zone, cx, cy)
            load_n = terrain_contacts[gid] if terrain_contacts[gid] > 1.0 else default_load_n

            r_fp = min(radius, max(0.04, math.sqrt(radius * width * 0.25))) if contact.wheel_dof is not None else radius
            z_eq = np.clip(grid.static_sinkage_for_load(load_n, r_fp, width), 0.002, min(0.18, radius))
            contact_center = np.array([cx, cy, surface_z - max(z_eq, max(0.0, surface_z - z_bot))])
            mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_GEOM, gid, vel6, 0)
            contact_vel = vel6[3:] + np.cross(vel6[:3], offset)
            force, torque, _ = grid.compute_footprint_wrench(
                contact_center, contact_vel, footprint_radius_m=r_fp, footprint_b_m=width,
                dt=float(self.model.opt.timestep), surface_z=surface_z, update_rut=True,
            )
            mujoco.mj_applyFT(
                self.model, self.data, np.array([force[0], force[1], 0.0]),
                np.array([0.0, 0.0, torque[2]]), contact_pos, contact.body_id, self.data.qfrc_applied,
            )

    def _find_active_zone(self, x: float, y: float):
        for z in self.scene.trap_zones:
            hx, hy = z.size_xyz[0] * 0.5, z.size_xyz[1] * 0.5
            if abs(x - z.center_xyz[0]) <= hx and abs(y - z.center_xyz[1]) <= hy:
                return z
        return None

    def step(self, ctrl: np.ndarray, inject_drift: bool = True) -> StepTelemetry:
        self.data.ctrl[:] = np.asarray(ctrl, dtype=np.float64)
        self.data.xfrc_applied[:] = 0.0

        pos = self.data.xpos[self.base_body_id].copy()
        vel6 = np.zeros(6, dtype=np.float64)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_XBODY, self.base_body_id, vel6, 0)
        lin_vel = vel6[3:6]

        active_zone = self._find_active_zone(float(pos[0]), float(pos[1]))

        # Inject Trap 1 vegetation bending stiffness + drag resistance
        if active_zone is not None and active_zone.geometry_type == "vegetation_canopy":
            speed_xy = math.hypot(float(lin_vel[0]), float(lin_vel[1]))
            if speed_xy > 1e-4:
                drag_mag = active_zone.bending_stiffness_n_per_m * 0.12 + active_zone.drag_damping_ns_per_m * speed_xy
                fx = -drag_mag * (lin_vel[0] / speed_xy)
                fy = -drag_mag * (lin_vel[1] / speed_xy)
                mujoco.mj_applyFT(
                    self.model,
                    self.data,
                    np.array([fx, fy, 0.0], dtype=np.float64),
                    np.zeros(3, dtype=np.float64),
                    pos,
                    self.base_body_id,
                    self.data.qfrc_applied,
                )

        self._apply_soil_wrenches()

        trigger_x = float(self.scene.drift_config.get("drift_trigger_x_m", 66.0))
        if inject_drift and not self.drift_triggered and pos[0] >= trigger_x:
            self._apply_drift()

        mujoco.mj_step(self.model, self.data)
        self.data.qfrc_applied[:] = 0.0
        # mj_step integrates qpos and qvel after computing Cartesian state and sensors.
        mujoco.mj_forward(self.model, self.data)
        pos = self.data.xpos[self.base_body_id]
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_XBODY, self.base_body_id, vel6, 0)
        lin_vel = vel6[3:]
        active_zone = self._find_active_zone(float(pos[0]), float(pos[1]))

        imu_acc = self.data.sensordata[0:3] if self.data.sensordata.size >= 3 else np.zeros(3)
        imu_gyro = self.data.sensordata[3:6] if self.data.sensordata.size >= 6 else np.zeros(3)
        power_w = float(np.sum(np.abs(self.data.actuator_force * self.data.actuator_velocity)))
        actual_v = math.hypot(float(lin_vel[0]), float(lin_vel[1]))
        if self.wheel_dof_ids.size:
            v_ref = float(np.mean(np.abs(self.data.qvel[self.wheel_dof_ids]) * self.wheel_radii))
            min_speed = 0.10
        else:
            v_ref = float(np.mean(np.abs(self.data.ctrl))) * 0.10 if self.model.nu else 0.0
            min_speed = 0.25
        slip = 0.0 if max(v_ref, actual_v) < 0.05 else min(
            1.0, abs(v_ref - actual_v) / max(min_speed, v_ref, actual_v),
        )

        return StepTelemetry(
            sim_time_s=float(self.data.time),
            pos_xyz=(float(pos[0]), float(pos[1]), float(pos[2])),
            vel_xyz=(float(lin_vel[0]), float(lin_vel[1]), float(lin_vel[2])),
            active_zone_id=active_zone.zone_id if active_zone else None,
            slip_ratio=slip,
            imu_z_accel=float(imu_acc[2]),
            gyro_norm=float(np.linalg.norm(imu_gyro)),
            power_proxy_w=power_w,
            drift_active=self.drift_triggered,
        )

    def synthesize_uav_lwir_map(self, width: int = 640, height: int = 512, seed: int = 42) -> np.ndarray:
        """Synthesize a calibrated 16-bit LWIR thermal nadir image (centi-Kelvin) from UniversalSceneSpec.

        Matches `configs/sensors/multimodal_calib.yaml` (Gaussian diffusion blur sigma=1.2 px,
        FPN=0.08 C, NETD=0.05 C) using the manifest camera's ground projection.
        """
        rng = np.random.default_rng(seed)
        cam = next(c for c in self.scene.cameras if c.camera_id == "uav_nadir_lwir")
        alt = cam.pos_xyz[2]
        half_w_m = alt * math.tan(math.radians(cam.hfov_deg * 0.5))
        aspect = float(height) / float(width)
        half_h_m = half_w_m * aspect

        # World X runs along image up (+X), world Y along image left/right
        ys = cam.lookat_xyz[1] + half_w_m * (1 - 2 * (np.arange(width) + 0.5) / width)
        xs = cam.lookat_xyz[0] + half_h_m * (1 - 2 * (np.arange(height) + 0.5) / height)
        grid_y, grid_x = np.meshgrid(ys, xs)
        pixel_m = 2 * half_w_m / width

        def field(length_m):
            values = gaussian_filter(rng.standard_normal((height, width)), length_m / pixel_m, mode="reflect")
            return (values - values.mean()) / max(1e-8, values.std())

        broad, mottled, fine = (field(m) for m in (1.35, 0.42, 0.12))
        temp_c = self.scene.ambient_temp_c + 0.16 * broad + 0.08 * mottled + 0.035 * fine
        sun_x = math.cos(math.radians(self.scene.sun_elevation_deg)) * math.cos(math.radians(self.scene.sun_azimuth_deg))
        for z in self.scene.trap_zones:
            hx, hy = z.size_xyz[0] * 0.5, z.size_xyz[1] * 0.5
            x, y = grid_x - z.center_xyz[0], grid_y - z.center_xyz[1]
            signed_x, signed_y = np.abs(x) - hx, np.abs(y) - hy
            distance = np.hypot(np.maximum(signed_x, 0), np.maximum(signed_y, 0))
            distance += np.minimum(0, np.maximum(signed_x, signed_y))
            wetness = max(0.0, z.moisture_fraction - 0.1) if z.geometry_type == "flat_patch" else 0.0
            edge = distance + (0.075 + 0.24 * wetness) * mottled + 0.025 * fine
            transition = 0.18 + 0.95 * wetness
            coverage = np.clip(0.5 - (edge - 0.35 * wetness) / transition, 0, 1)
            coverage = coverage ** 2 * (3 - 2 * coverage)
            delta = z.thermal_delta_c
            if z.geometry_type == "vegetation_canopy":
                # Warm ground and cooler leaves mix according to local canopy density.
                canopy = np.zeros_like(temp_c)
                for tuft in self.scene.tuft_offsets_for(z):
                    tx, ty, _ = tuft["pos_xyz"]
                    radius = float(tuft.get("footprint_radius_m", 0.26 * float(tuft.get("scale", 1.0))))
                    canopy += np.exp(-((x - tx) ** 2 + (y - ty) ** 2) / (2 * radius ** 2))
                gap = np.exp(-canopy)
                delta += (0.32 + 0.48 * z.canopy_transmittance) * (gap - 0.4) + 0.18 * fine
            elif z.geometry_type == "slope_ramp":
                shoulder = np.clip((np.abs(x) - (hx - 3.2)) / 0.65, 0, 1)
                delta += 1.2 * sun_x * np.sign(x) * shoulder * math.sin(math.radians(z.slope_deg or 17.5))
            elif wetness:
                delta += 0.30 * wetness * broad
            temp_c += coverage * delta

        temp_c = gaussian_filter(temp_c, sigma=1.2)
        fpn = rng.normal(0.0, 0.08, size=(1, width)).astype(np.float32)
        netd = rng.normal(0.0, 0.05, size=(height, width)).astype(np.float32)
        temp_k = temp_c + fpn + netd + 273.15
        # Encode as 16-bit centi-Kelvin (10 mK resolution, identical to Gazebo/H30T convention)
        return np.clip(np.round(temp_k * 100.0), 0, 65535).astype(np.uint16)
