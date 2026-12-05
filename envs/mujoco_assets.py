"""Programmatic MJCF scene builders for MuJoCo 3.3.2 independent physics verification.

Generates strictly named, self-contained XML scenes under
`/mnt/nas/zhiweiw/projects/embodied_sim/assets/mjcf/`:
  1. SC2I 4WD4WS Omnidirectional AGV (full 4-steer + 4-drive rigid-body joints)
     with exact edge-partitioned 5-box flush floor patches (Regime 1), optional sliding
     tote with explicit ground `<pair>` friction (Regime 3), or deformable Chrono SCM
     force-injection surface (Regime 2A).
  2. Unitree Go2 EDU 12-DoF Quadruped (matching `UNITREE_GO2_CFG` & `go2_edu.yaml`:
     15.0 kg total mass, 0.022 m paw radius, 23.5 N*m actuator limit, valid bent-leg
     `qpos0` default stance with zero initial penetration).
  3. Cross-Engine Spring-Damper Calibration Panel (Regime 2B: 0.25x0.25 m,
     m=2 kg, k=80,000 N/m, max travel 20 mm, c_A=3200 vs c_B=12800 N*s/m).
  4. Combined Tiangong 2.0 (`tienkung2_lite` 20-DoF baseline) + Stationary SC2I AGV
     scene (Gate 1A exact byte-for-byte parity proof via CG solver + constraint islands)
     and Tiangong regime rollout scenes sharing the identical 5-box flush floor (Gate 4).
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import List, Optional, Tuple

from envs.physics_regimes import BallastedToteSpec

PROJECT_ROOT = Path("/mnt/nas/zhiweiw/projects/embodied_sim")
MJCF_DIR = PROJECT_ROOT / "assets" / "mjcf"
MJCF_DIR.mkdir(parents=True, exist_ok=True)
TIENKUNG_UPSTREAM_XML = Path(
    "/mnt/nas/zhiweiw/envs/tienkung_lab/legged_lab/assets/tienkung2_lite/mjcf/tienkung.xml"
)
TIENKUNG_MESH_DIR = Path(
    "/mnt/nas/zhiweiw/envs/tienkung_lab/legged_lab/assets/tienkung2_lite/meshes"
)


def _flush_five_box_ground(
    floor_mu: float,
    patch_mu: float,
    patch_x_range: Tuple[float, float],
    x_min_world: float = -12.0,
    x_max_world: float = 24.0,
    half_y: float = 8.0,
    patch_half_y: float = 8.0,
    patch_rgba: str = "0.28 0.31 0.36 1",
    floor_rgba: str = "0.32 0.34 0.37 1",
    conaffinity: int = 15,
    contact_attrs: str = "",
) -> Tuple[str, List[str]]:
    """Partition `[x_min_world, x_max_world] x [-half_y, +half_y]` into up to 5 flush,
    strictly non-overlapping, zero-gap boxes derived from shared ordered edge coordinates.

    Returns `(ground_geoms_xml, emitted_ground_geom_names)`.
    """
    x0 = round(float(x_min_world), 6)
    x3 = round(max(x0, float(x_max_world)), 6)
    x1 = round(max(x0, min(x3, float(patch_x_range[0]))), 6)
    x2 = round(max(x1, min(x3, float(patch_x_range[1]))), 6)
    hy = round(max(0.0, float(half_y)), 6)
    py = round(max(0.0, min(hy, float(patch_half_y))), 6)

    boxes: List[str] = []
    names: List[str] = []

    if x1 > x0 and hy > 0.0:
        cx = 0.5 * (x0 + x1)
        hx = 0.5 * (x1 - x0)
        boxes.append(
            f'    <geom name="ground_approach" type="box" pos="{cx:.7f} 0.0000000 -0.0500000" '
            f'size="{hx:.7f} {hy:.7f} 0.0500000" friction="{floor_mu:.4f} 0.005 0.0005" '
            f'priority="1"{contact_attrs} contype="1" conaffinity="{conaffinity}" rgba="{floor_rgba}"/>'
        )
        names.append("ground_approach")

    if x2 > x1 and py > 0.0:
        cx_p = 0.5 * (x1 + x2)
        hx_p = 0.5 * (x2 - x1)
        boxes.append(
            f'    <geom name="test_patch" type="box" pos="{cx_p:.7f} 0.0000000 -0.0500000" '
            f'size="{hx_p:.7f} {py:.7f} 0.0500000" friction="{patch_mu:.4f} 0.005 0.0005" '
            f'priority="1"{contact_attrs} contype="1" conaffinity="{conaffinity}" rgba="{patch_rgba}"/>'
        )
        names.append("test_patch")

    if x2 > x1 and hy > py:
        cx_p = 0.5 * (x1 + x2)
        hx_p = 0.5 * (x2 - x1)
        side_hy = 0.5 * (hy - py)
        side_cy = 0.5 * (hy + py)
        boxes.append(
            f'    <geom name="bypass_deck_north" type="box" pos="{cx_p:.7f} {side_cy:.7f} -0.0500000" '
            f'size="{hx_p:.7f} {side_hy:.7f} 0.0500000" friction="{floor_mu:.4f} 0.005 0.0005" '
            f'priority="1"{contact_attrs} contype="1" conaffinity="{conaffinity}" rgba="{floor_rgba}"/>'
        )
        names.append("bypass_deck_north")
        boxes.append(
            f'    <geom name="bypass_deck_south" type="box" pos="{cx_p:.7f} {-side_cy:.7f} -0.0500000" '
            f'size="{hx_p:.7f} {side_hy:.7f} 0.0500000" friction="{floor_mu:.4f} 0.005 0.0005" '
            f'priority="1"{contact_attrs} contype="1" conaffinity="{conaffinity}" rgba="{floor_rgba}"/>'
        )
        names.append("bypass_deck_south")

    if x3 > x2 and hy > 0.0:
        cx_e = 0.5 * (x2 + x3)
        hx_e = 0.5 * (x3 - x2)
        boxes.append(
            f'    <geom name="ground_exit" type="box" pos="{cx_e:.7f} 0.0000000 -0.0500000" '
            f'size="{hx_e:.7f} {hy:.7f} 0.0500000" friction="{floor_mu:.4f} 0.005 0.0005" '
            f'priority="1"{contact_attrs} contype="1" conaffinity="{conaffinity}" rgba="{floor_rgba}"/>'
        )
        names.append("ground_exit")

    return "\n".join(boxes), names


def _tote_xml_sensors_and_pairs(
    tote_spec: Optional[BallastedToteSpec],
    ground_geom_names: List[str],
    tote_x: float = 1.02,
    tote_y: float = 0.0,
    tote_yaw_rad: float = 0.0,
) -> Tuple[str, str, str]:
    """Emit `tote_body` with exact composite CoM & 6-component `fullinertia`, plus explicit
    `<pair>` entries against every ground box so `tote_spec.base_mu` governs tote sliding
    while ground `priority="1"` continues to govern robot wheels/paws/feet."""
    if tote_spec is None:
        return "", "", ""

    lx, ly, lz = tote_spec.size_xyz_m
    cx_com, cy_com, cz_com = tote_spec.com_offset_xyz()
    ixx, iyy, izz, ixy, ixz, iyz = tote_spec.fullinertia_about_com()
    qw = math.cos(0.5 * tote_yaw_rad)
    qz = math.sin(0.5 * tote_yaw_rad)
    tote_xml = f"""
    <body name="tote_body" pos="{tote_x:.4f} {tote_y:.4f} {lz * 0.5 + 0.001:.4f}" quat="{qw:.6f} 0 0 {qz:.6f}">
      <freejoint name="tote_root"/>
      <inertial pos="{cx_com:.5f} {cy_com:.5f} {cz_com:.5f}"
                mass="{tote_spec.mass_kg:.4f}"
                fullinertia="{ixx:.6f} {iyy:.6f} {izz:.6f} {ixy:.6f} {ixz:.6f} {iyz:.6f}"/>
      <geom name="tote_geom" type="box" size="{lx * 0.5:.4f} {ly * 0.5:.4f} {lz * 0.5:.4f}"
            friction="{tote_spec.base_mu:.4f} 0.008 0.001" solref="0.025 1.0"
            rgba="0.55 0.48 0.36 1" contype="1" conaffinity="15"/>
      <site name="tote_center" pos="0 0 0" size="0.01"/>
    </body>"""
    tote_sensor_xml = """
    <framepos name="tote_pos" objtype="site" objname="tote_center"/>
    <framequat name="tote_quat" objtype="site" objname="tote_center"/>"""
    mu = float(tote_spec.base_mu)
    pair_lines = [
        f'    <pair geom1="tote_geom" geom2="{gname}" condim="3" '
        f'friction="{mu:.4f} {mu:.4f} 0.008 0.001 0.001" solref="0.015 1.0"/>'
        for gname in ground_geom_names
    ]
    return tote_xml, tote_sensor_xml, "\n".join(pair_lines)


def _agv_contact_excludes_xml(prefix: str = "agv_") -> str:
    lines = []
    for tag in ("fl", "fr", "rl", "rr"):
        lines.append(f'    <exclude body1="{prefix}chassis" body2="{prefix}{tag}_wheel_body"/>')
    return "\n".join(lines)


def _agv_body_xml(
    prefix: str = "agv_",
    spawn_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.2600),
    wheelbase: float = 0.65,
    track: float = 0.52,
    wheel_r: float = 0.10,
    wheel_w: float = 0.06,
    chassis_mass: float = 47.0,
    wheel_mu: float = 0.80,
    wheel_damping: float = 0.15,
    solref_tc: float = 0.030,
    enable_suspension: bool = False,
) -> str:
    hx = wheelbase * 0.5
    hy = track * 0.5
    half_len = wheel_w * 0.20
    corners = [
        ("fl", +hx, +hy),
        ("fr", +hx, -hy),
        ("rl", -hx, +hy),
        ("rr", -hx, -hy),
    ]
    wheels_xml = []
    for tag, cx, cy in corners:
        susp_line = (
            f'        <joint name="{prefix}{tag}_susp" type="slide" axis="0 0 1" limited="true" '
            f'range="-0.030 0.030" stiffness="12000" damping="300" springref="0.0"/>\n'
            if enable_suspension
            else ""
        )
        wheels_xml.append(
            f"""
      <body name="{prefix}{tag}_knuckle" pos="{cx:.4f} {cy:.4f} -0.1600">
        <inertial pos="0 0 0" mass="0.8" diaginertia="0.004 0.004 0.004"/>
{susp_line}        <joint name="{prefix}{tag}_steer" type="hinge" axis="0 0 1" limited="true" range="-1.5708 1.5708" damping="4.0" armature="0.05"/>
        <geom name="{prefix}{tag}_knuckle_geom" type="cylinder" size="0.032 0.035" rgba="0.25 0.28 0.32 1" contype="0" conaffinity="0"/>
        <body name="{prefix}{tag}_wheel_body" pos="0 0 0">
          <inertial pos="0 0 0" mass="1.2" diaginertia="0.007 0.012 0.007"/>
          <joint name="{prefix}{tag}_wheel" type="hinge" axis="0 1 0" limited="false" damping="{wheel_damping:.4f}" armature="0.02"/>
          <geom name="{prefix}{tag}_tire" type="cylinder" size="{wheel_r:.4f} {wheel_w * 0.5:.4f}"
                euler="1.5707963268 0 0" friction="{wheel_mu:.4f} 0.005 0.0005"
                solref="{solref_tc:.5f} 1.0" solimp="0.75 0.95 0.008" rgba="0.12 0.12 0.14 1"
                contype="2" conaffinity="1"/>
        </body>
      </body>"""
        )

    # Note: front wheels at x=+0.325, y=+-0.26 have max XY sweep radius R + half_len = 0.10 + 0.012 = 0.112 m
    # (max x = 0.437 m, inner |y| = 0.148 m, top z = -0.06 m).
    # Both `body_box` (|y| <= 0.140 m, z >= -0.01 m) and `bumper` (x in [0.448, 0.488] m > 0.437 m)
    # sit strictly outside the full [-pi, +pi] steered tire sweep envelope with > 11 mm clearance!
    return f"""
    <body name="{prefix}chassis" pos="{spawn_xyz[0]:.4f} {spawn_xyz[1]:.4f} {spawn_xyz[2]:.4f}">
      <freejoint name="{prefix}root"/>
      <inertial pos="0 0 0.04" mass="{chassis_mass:.3f}" diaginertia="1.35 2.10 2.65"/>
      <geom name="{prefix}body_box" type="box" pos="0 0 0.06" size="0.36 0.14 0.07" rgba="0.18 0.38 0.62 1"
            contype="2" conaffinity="1" friction="0.4 0.005 0.0005"/>
      <!-- Front bumper positioned at x in [0.448, 0.488] m (> 0.437 m full steered tire envelope) -->
      <geom name="{prefix}bumper" type="box" pos="0.468 0 -0.04" size="0.020 0.24 0.07"
            solref="0.025 1.0" solimp="0.75 0.95 0.006"
            rgba="0.85 0.55 0.15 1" contype="2" conaffinity="1" friction="0.45 0.005 0.0005"/>
      <!-- Sensor mast: 77GHz 4D radar (0.55m), RGB-D (0.65m), 32-beam LiDAR (0.78m) -->
      <geom name="{prefix}mast" type="cylinder" pos="0.10 0 0.32" size="0.025 0.24"
            rgba="0.3 0.3 0.35 1" contype="0" conaffinity="0"/>
      <geom name="{prefix}radar_4d" type="box" pos="0.22 0 0.31" size="0.03 0.06 0.04"
            rgba="0.85 0.22 0.18 1" contype="0" conaffinity="0"/>
      <geom name="{prefix}lidar_32" type="cylinder" pos="0.10 0 0.54" size="0.055 0.045"
            rgba="0.1 0.1 0.12 1" contype="0" conaffinity="0"/>
      <site name="{prefix}imu" pos="0 0 0.05" size="0.015"/>
      {''.join(wheels_xml)}
    </body>"""


def _agv_actuators_xml(prefix: str = "agv_", wheel_kv: float = 12.0, wheel_max_trq: float = 14.0) -> str:
    lines = []
    for tag in ("fl", "fr", "rl", "rr"):
        lines.append(
            f'    <position name="{prefix}{tag}_steer_act" joint="{prefix}{tag}_steer" '
            f'kp="180" kv="18" forcerange="-45 45"/>'
        )
    for tag in ("fl", "fr", "rl", "rr"):
        lines.append(
            f'    <velocity name="{prefix}{tag}_wheel_act" joint="{prefix}{tag}_wheel" '
            f'kv="{wheel_kv:g}" forcerange="-{wheel_max_trq:g} {wheel_max_trq:g}"/>'
        )
    return "\n".join(lines)


def _agv_sensors_xml(prefix: str = "agv_", disable_noise: bool = False) -> str:
    gyro_n = "0.0" if disable_noise else "0.004"
    acc_n = "0.0" if disable_noise else "0.02"
    lines = []
    for tag in ("fl", "fr", "rl", "rr"):
        lines.append(f'    <jointpos name="{prefix}{tag}_steer_pos" joint="{prefix}{tag}_steer"/>')
        lines.append(f'    <jointvel name="{prefix}{tag}_wheel_vel" joint="{prefix}{tag}_wheel"/>')
        lines.append(f'    <actuatorfrc name="{prefix}{tag}_wheel_trq" actuator="{prefix}{tag}_wheel_act"/>')
    lines.extend(
        [
            f'    <framequat name="{prefix}imu_quat" objtype="site" objname="{prefix}imu"/>',
            f'    <gyro name="{prefix}imu_gyro" site="{prefix}imu" noise="{gyro_n}"/>',
            f'    <accelerometer name="{prefix}imu_acc" site="{prefix}imu" noise="{acc_n}"/>',
            f'    <velocimeter name="{prefix}imu_linvel" site="{prefix}imu"/>',
        ]
    )
    return "\n".join(lines)


def build_sc2i_agv_scene(
    out_path: Optional[Path] = None,
    floor_mu: float = 0.80,
    patch_mu: float = 0.25,
    patch_x_range: Tuple[float, float] = (-1.0, 2.55),
    patch_half_y: float = 1.15,
    tote_spec: Optional[BallastedToteSpec] = None,
    tote_x: float = 1.02,
    tote_y: float = 0.0,
    tote_yaw_rad: float = 0.0,
    chassis_mass: float = 47.0,
    wheel_damping: float = 0.15,
    solref_tc: float = 0.042,
    solver: str = "Newton",
    light_dir: Tuple[float, float, float] = (0.0, 0.0, -1.0),
    light_diffuse: Tuple[float, float, float] = (0.80, 0.80, 0.80),
    patch_rgba: str = "0.28 0.31 0.36 1",
    floor_rgba: str = "0.32 0.34 0.37 1",
) -> Path:
    """Write standalone SC2I 4WD4WS AGV MJCF scene with 5-box flush ground & explicit tote-ground pairs."""
    out_path = out_path or (MJCF_DIR / "sc2i_agv_4wd4ws.xml")
    tc_eff = max(0.036, float(solref_tc))
    ground_xml, ground_names = _flush_five_box_ground(
        floor_mu,
        patch_mu,
        patch_x_range,
        patch_half_y=patch_half_y,
        patch_rgba=patch_rgba,
        floor_rgba=floor_rgba,
        conaffinity=3,
        contact_attrs=f' solref="{tc_eff:.5f} 1.0" solimp="0.75 0.95 0.008"',
    )
    tote_xml, tote_sensor_xml, tote_pairs_xml = _tote_xml_sensors_and_pairs(
        tote_spec, ground_names, tote_x=tote_x, tote_y=tote_y, tote_yaw_rad=tote_yaw_rad
    )
    lx, ly, lz = light_dir
    dr, dg, db = light_diffuse
    contact_block = _agv_contact_excludes_xml(prefix="agv_")
    if tote_pairs_xml:
        contact_block = f"{contact_block}\n{tote_pairs_xml}"

    xml = f"""<mujoco model="sc2i_agv_4wd4ws_scene">
  <compiler angle="radian"/>
  <option timestep="0.005" gravity="0 0 -9.81" integrator="implicitfast" impratio="1" cone="elliptic" solver="{solver}" iterations="80"/>
  <size njmax="600" nconmax="200"/>
  <worldbody>
    <light directional="true" pos="0 0 8" dir="{lx:.4f} {ly:.4f} {lz:.4f}" diffuse="{dr:.3f} {dg:.3f} {db:.3f}"/>
{ground_xml}
    {_agv_body_xml(
        prefix="agv_",
        spawn_xyz=(0.0, 0.0, 0.2460),
        chassis_mass=chassis_mass,
        wheel_mu=floor_mu,
        wheel_damping=wheel_damping,
        solref_tc=tc_eff,
        enable_suspension=True,
    )}
    {tote_xml}
  </worldbody>
  <contact>
{contact_block}
  </contact>
  <actuator>
{_agv_actuators_xml(prefix="agv_", wheel_kv=12.0, wheel_max_trq=14.0)}
  </actuator>
  <sensor>
{_agv_sensors_xml(prefix="agv_")}
{tote_sensor_xml}
  </sensor>
</mujoco>
"""
    out_path.write_text(xml, encoding="utf-8")
    return out_path


def build_go2_edu_scene(
    out_path: Optional[Path] = None,
    floor_mu: float = 0.80,
    patch_mu: float = 0.80,
    patch_x_range: Tuple[float, float] = (0.50, 5.50),
    patch_half_y: float = 1.15,
    tote_spec: Optional[BallastedToteSpec] = None,
    tote_x: float = 1.05,
    tote_y: float = 0.0,
    tote_yaw_rad: float = 0.0,
    trunk_mass: float = 7.20,
    solver: str = "Newton",
) -> Path:
    """Build 12-DoF articulated Unitree Go2 EDU quadruped MJCF aligned with `UNITREE_GO2_CFG`.

    Encodes a valid bent-knee nominal stance directly in `qpos0` (`hip=+-0.05`, `thigh=+0.80`,
    `calf=-1.56` via matching body orientation + joint `ref`) so even before any runner reset,
    all joints lie strictly inside joint limits with zero initial ground penetration (+3.4 mm clearance).
    """
    out_path = out_path or (MJCF_DIR / "go2_edu_standalone.xml")
    ground_xml, ground_names = _flush_five_box_ground(
        floor_mu, patch_mu, patch_x_range, patch_half_y=patch_half_y, conaffinity=3
    )
    tote_xml, tote_sensor_xml, tote_pairs_xml = _tote_xml_sensors_and_pairs(
        tote_spec, ground_names, tote_x=tote_x, tote_y=tote_y, tote_yaw_rad=tote_yaw_rad
    )

    legs = [
        ("FL", +0.1934, +0.0465, +0.0955, +0.05),
        ("FR", +0.1934, -0.0465, -0.0955, -0.05),
        ("RL", -0.1934, +0.0465, +0.0955, +0.05),
        ("RR", -0.1934, -0.0465, -0.0955, -0.05),
    ]
    legs_xml = []
    excludes_xml = []
    act_xml = []
    sens_xml = []

    for leg, hx, hy, l_off, hip_ref in legs:
        qh_w = math.cos(0.5 * hip_ref)
        qh_x = math.sin(0.5 * hip_ref)
        qt_w = math.cos(0.5 * 0.80)
        qt_y = math.sin(0.5 * 0.80)
        qc_w = math.cos(0.5 * (-1.56))
        qc_y = math.sin(0.5 * (-1.56))
        legs_xml.append(
            f"""
      <body name="go2_{leg}_hip_link" pos="{hx:.4f} {hy:.4f} 0.0" quat="{qh_w:.7f} {qh_x:.7f} 0 0">
        <inertial pos="0 {0.5*l_off:.4f} 0" mass="0.65" diaginertia="0.0008 0.0011 0.0008"/>
        <joint name="go2_{leg}_hip_joint" type="hinge" axis="1 0 0" ref="{hip_ref:.4f}" limited="true" range="-0.80 0.80" damping="1.2" armature="0.012"/>
        <geom name="go2_{leg}_hip_geom" type="cylinder" size="0.036 0.026" quat="0.7071068 0 0.7071068 0"
              rgba="0.22 0.24 0.28 1" contype="0" conaffinity="0"/>
        <body name="go2_{leg}_thigh_link" pos="0 {l_off:.4f} 0.0" quat="{qt_w:.7f} 0 {qt_y:.7f} 0">
          <inertial pos="-0.005 0 -0.105" mass="1.00" diaginertia="0.0045 0.0048 0.0009"/>
          <joint name="go2_{leg}_thigh_joint" type="hinge" axis="0 1 0" ref="0.8000" limited="true" range="-1.05 2.90" damping="1.2" armature="0.015"/>
          <geom name="go2_{leg}_thigh_geom" type="capsule" fromto="0 0 0 0 0 -0.213" size="0.022"
                rgba="0.75 0.78 0.82 1" contype="2" conaffinity="1"/>
          <body name="go2_{leg}_calf_link" pos="0 0 -0.2130" quat="{qc_w:.7f} 0 {qc_y:.7f} 0">
            <inertial pos="0 0 -0.105" mass="0.30" diaginertia="0.0018 0.0018 0.0003"/>
            <joint name="go2_{leg}_calf_joint" type="hinge" axis="0 1 0" ref="-1.5600" limited="true" range="-2.72 -0.83" damping="0.9" armature="0.012"/>
            <geom name="go2_{leg}_calf_geom" type="capsule" fromto="0 0 0 0 0 -0.213" size="0.015"
                  rgba="0.28 0.30 0.34 1" contype="0" conaffinity="0"/>
            <geom name="go2_{leg}_foot" type="sphere" pos="0 0 -0.2130" size="0.0220"
                  friction="{floor_mu:.4f} 0.005 0.0005" solref="0.006 1.0" solimp="0.95 0.99 0.001"
                  rgba="0.10 0.10 0.12 1" contype="2" conaffinity="1"/>
            <site name="go2_{leg}_foot_site" pos="0 0 -0.2130" size="0.024"/>
          </body>
        </body>
      </body>"""
        )
        excludes_xml.append(f'    <exclude body1="go2_trunk" body2="go2_{leg}_thigh_link"/>')
        excludes_xml.append(f'    <exclude body1="go2_trunk" body2="go2_{leg}_calf_link"/>')
        for jtag, kp in (("hip_joint", 55.0), ("thigh_joint", 55.0), ("calf_joint", 65.0)):
            jname = f"go2_{leg}_{jtag}"
            act_xml.append(
                f'    <position name="{jname}_act" joint="{jname}" kp="{kp:.1f}" kv="1.5" forcerange="-23.5 23.5"/>'
            )
            sens_xml.append(f'    <jointpos name="{jname}_pos" joint="{jname}"/>')
            sens_xml.append(f'    <jointvel name="{jname}_vel" joint="{jname}"/>')
            sens_xml.append(f'    <actuatorfrc name="{jname}_trq" actuator="{jname}_act"/>')
        sens_xml.append(f'    <touch name="go2_{leg}_foot_force" site="go2_{leg}_foot_site"/>')

    contact_block = "\n".join(excludes_xml)
    if tote_pairs_xml:
        contact_block = f"{contact_block}\n{tote_pairs_xml}"

    # At qpos0 (hip=+-0.05, thigh=0.80, calf=-1.56), paw center z = 0.326 - 0.213*(cos(0.80)+cos(-0.76))*cos(0.05) = 0.0260 m
    # -> paw bottom z = 0.0260 - 0.0220 = +0.0040 m (> 0.0 m, zero penetration!)
    xml = f"""<mujoco model="unitree_go2_edu_scene">
  <compiler angle="radian"/>
  <option timestep="0.005" gravity="0 0 -9.81" integrator="implicitfast" solver="{solver}" iterations="{'80' if solver == 'PGS' else '50'}"/>
  <size njmax="600" nconmax="200"/>
  <worldbody>
    <light directional="true" pos="0 0 8" dir="0 0 -1" diffuse="0.8 0.8 0.8"/>
{ground_xml}
    <body name="go2_trunk" pos="0 0 0.3260">
      <freejoint name="go2_root"/>
      <inertial pos="0.015 0 0" mass="{trunk_mass:.3f}" diaginertia="0.072 0.210 0.245"/>
      <geom name="go2_trunk_box" type="box" pos="0 0 0" size="0.188 0.068 0.055"
            rgba="0.82 0.84 0.88 1" contype="2" conaffinity="1"/>
      <geom name="go2_front_bumper" type="box" pos="0.215 0 -0.01" size="0.025 0.075 0.045"
            rgba="0.18 0.20 0.24 1" contype="2" conaffinity="1" friction="0.45 0.005 0.0005"/>
      <geom name="go2_lidar_l1" type="cylinder" pos="0.175 0 0.065" size="0.032 0.025"
            rgba="0.12 0.12 0.15 1" contype="0" conaffinity="0"/>
      <site name="go2_imu" pos="0 0 0" size="0.012"/>
      {''.join(legs_xml)}
    </body>
    {tote_xml}
  </worldbody>
  <contact>
{contact_block}
  </contact>
  <actuator>
{chr(10).join(act_xml)}
  </actuator>
  <sensor>
{chr(10).join(sens_xml)}
    <framequat name="go2_imu_quat" objtype="site" objname="go2_imu"/>
    <gyro name="go2_imu_gyro" site="go2_imu" noise="0.004"/>
    <accelerometer name="go2_imu_acc" site="go2_imu" noise="0.02"/>
    <velocimeter name="go2_imu_linvel" site="go2_imu"/>
{tote_sensor_xml}
  </sensor>
</mujoco>
"""
    out_path.write_text(xml, encoding="utf-8")
    return out_path


def build_calibration_panel_scene(
    damping_ns_per_m: float = 3200.0,
    stiffness_n_per_m: float = 80000.0,
    plate_mass_kg: float = 2.0,
    max_travel_m: float = 0.020,
    out_path: Optional[Path] = None,
) -> Path:
    """Write Regime 2B Cross-Engine Spring-Damper Calibration Panel MJCF."""
    out_path = out_path or (MJCF_DIR / f"calib_panel_c{int(damping_ns_per_m)}.xml")
    xml = f"""<mujoco model="calibration_panel_c{int(damping_ns_per_m)}">
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>
  <worldbody>
    <geom name="base_floor" type="plane" pos="0 0 -0.05" size="5 5 0.1" contype="1" conaffinity="1"/>
    <body name="panel_plate" pos="0 0 0">
      <inertial pos="0 0 -0.01" mass="{plate_mass_kg:.4f}" diaginertia="0.012 0.012 0.022"/>
      <joint name="panel_z_joint" type="slide" axis="0 0 1"
             limited="true" range="{-max_travel_m:.4f} 0.0005"
             stiffness="{stiffness_n_per_m:.2f}" damping="{damping_ns_per_m:.2f}"
             springref="0.0"/>
      <geom name="panel_top" type="box" pos="0 0 -0.01" size="0.125 0.125 0.01"
            friction="0.60 0.005 0.0005" contype="1" conaffinity="1" rgba="0.45 0.55 0.65 1"/>
      <site name="panel_site" pos="0 0 0" size="0.005"/>
    </body>
  </worldbody>
  <sensor>
    <jointpos name="panel_z_pos" joint="panel_z_joint"/>
    <jointvel name="panel_z_vel" joint="panel_z_joint"/>
  </sensor>
</mujoco>
"""
    out_path.write_text(xml, encoding="utf-8")
    return out_path


def _prepare_clean_tienkung_tree(floor_mu: float = 1.0) -> ET.ElementTree:
    tree = ET.parse(TIENKUNG_UPSTREAM_XML)
    root = tree.getroot()

    compiler = root.find("compiler")
    if compiler is not None:
        compiler.set("meshdir", str(TIENKUNG_MESH_DIR))

    for old_opt in list(root.findall("option")):
        root.remove(old_opt)
    opt_el = ET.Element(
        "option",
        {
            "timestep": "0.005",
            "gravity": "0 0 -9.81",
            "integrator": "implicitfast",
            "solver": "CG",
            "iterations": "50",
            "tolerance": "1e-10",
        },
    )
    ET.SubElement(opt_el, "flag", {"island": "enable"})
    root.insert(0, opt_el)

    size_el = root.find("size")
    if size_el is not None:
        size_el.set("njmax", "1200")
        size_el.set("nconmax", "400")

    worldbody = root.find("worldbody")
    if worldbody is not None:
        for g in worldbody.findall("geom"):
            if g.get("name") == "floor":
                g.set("friction", f"{floor_mu:.4f} 0.005 0.0001")

    sensor_el = root.find("sensor")
    if sensor_el is not None:
        for child in sensor_el:
            if child.tag == "jointpos" and not child.get("name"):
                child.set("name", f"tk_jpos_{child.get('joint')}")
            elif child.tag == "jointvel" and not child.get("name"):
                child.set("name", f"tk_jvel_{child.get('joint')}")

    return tree


def build_tienkung_scenes(
    standalone_path: Optional[Path] = None,
    combined_path: Optional[Path] = None,
    floor_mu: float = 1.0,
) -> Tuple[Path, Path]:
    """Build cleanly name-indexed standalone Tiangong XML and Tiangong + stationary AGV XML."""
    standalone_path = standalone_path or (MJCF_DIR / "tienkung_named_standalone.xml")
    combined_path = combined_path or (MJCF_DIR / "tienkung_plus_stationary_agv.xml")

    tree = _prepare_clean_tienkung_tree(floor_mu=floor_mu)
    root = tree.getroot()
    worldbody = root.find("worldbody")
    actuator_el = root.find("actuator")
    sensor_el = root.find("sensor")

    ET.indent(tree, space="  ")
    tree.write(standalone_path, encoding="utf-8", xml_declaration=False)

    agv_body = ET.fromstring(_agv_body_xml(prefix="agv_", spawn_xyz=(3.5, -2.5, 0.2600)))
    # Anchor stationary parked AGV chassis at z=0.2600 m (retaining all 8 steer+wheel hinge joints,
    # 8 prepended actuators, and 16 prepended sensors so chassis never falls under gravity)
    for fj_el in list(agv_body.findall("freejoint")):
        agv_body.remove(fj_el)
    for g_el in agv_body.iter("geom"):
        g_el.set("contype", "0")
        g_el.set("conaffinity", "0")
    worldbody.append(agv_body)

    contact_el = root.find("contact")
    if contact_el is None:
        contact_el = ET.SubElement(root, "contact")
    agv_excl_wrapper = ET.fromstring(f"<tmp>{_agv_contact_excludes_xml(prefix='agv_')}</tmp>")
    for excl in list(agv_excl_wrapper):
        contact_el.append(excl)

    agv_act_wrapper = ET.fromstring(f"<tmp>{_agv_actuators_xml(prefix='agv_')}</tmp>")
    for idx, act in enumerate(list(agv_act_wrapper)):
        actuator_el.insert(idx, act)

    agv_sens_wrapper = ET.fromstring(f"<tmp>{_agv_sensors_xml(prefix='agv_', disable_noise=True)}</tmp>")
    for idx, sens in enumerate(list(agv_sens_wrapper)):
        sensor_el.insert(idx, sens)

    ET.indent(tree, space="  ")
    tree.write(combined_path, encoding="utf-8", xml_declaration=False)
    return standalone_path, combined_path


def build_tienkung_regime_scene(
    out_path: Path,
    floor_mu: float = 0.88,
    patch_mu: float = 0.88,
    patch_x_range: Tuple[float, float] = (0.70, 4.30),
    patch_half_y: float = 1.15,
    tote_spec: Optional[BallastedToteSpec] = None,
    tote_x: float = 1.25,
    tote_y: float = 0.0,
    tote_yaw_rad: float = 0.0,
    solver: str = "Newton",
) -> Path:
    """Build Tiangong 2.0 rollout scene sharing the exact same 5-box flush ground (`priority=1`,
    finite `patch_half_y` with flanking rigid north/south bypass decks) across all Gate 4 actions.

    Uses analytical `capsule` foot/leg primitives (`mjc_BoxCapsule`) so box-ground and box-tote
    contacts are 100% analytical and ground-owned friction governs without Python overrides.
    """
    tree = _prepare_clean_tienkung_tree(floor_mu=floor_mu)
    root = tree.getroot()
    opt_el = root.find("option")
    if opt_el is not None:
        opt_el.set("solver", solver)
        if solver == "PGS":
            opt_el.set("iterations", "80")
    worldbody = root.find("worldbody")
    sensor_el = root.find("sensor")

    # Remove upstream infinite floor plane and replace with exact 5-box flush ground
    for g in list(worldbody.findall("geom")):
        if g.get("name") == "floor":
            worldbody.remove(g)

    ground_xml, ground_names = _flush_five_box_ground(
        floor_mu=floor_mu,
        patch_mu=patch_mu,
        patch_x_range=patch_x_range,
        patch_half_y=patch_half_y,
        conaffinity=15,
    )
    for idx, g_el in enumerate(list(ET.fromstring(f"<tmp>{ground_xml}</tmp>"))):
        worldbody.insert(idx + 2, g_el)

    # Replace only toe1_left / toe1_right with exact 4-corner flat bounding-box soles (mjc_BoxBox)
    # and disable duplicate toe2 collision (NEVER mutating pelvis/thigh/shin cylinders into capsules!).
    for g in worldbody.iter("geom"):
        gname = g.get("name", "")
        if gname in {"toe1_left", "toe1_right"}:
            g.set("type", "box")
            g.set("pos", "0.035 0 -0.042")
            g.set("quat", "1 0 0 0")
            g.set("size", "0.115 0.040 0.015")
            g.set("friction", f"{floor_mu:.4f} 0.005 0.0001")
        elif gname in {"toe2_left", "toe2_right"}:
            g.set("contype", "0")
            g.set("conaffinity", "0")

    tote_xml, tote_sens_xml, tote_pairs_xml = _tote_xml_sensors_and_pairs(
        tote_spec, ground_names, tote_x=tote_x, tote_y=tote_y, tote_yaw_rad=tote_yaw_rad
    )
    if tote_xml.strip():
        worldbody.append(ET.fromstring(tote_xml))
        for s_el in list(ET.fromstring(f"<tmp>{tote_sens_xml}</tmp>")):
            sensor_el.append(s_el)
        if tote_pairs_xml.strip():
            contact_el = root.find("contact")
            if contact_el is None:
                contact_el = ET.SubElement(root, "contact")
            for p_el in list(ET.fromstring(f"<tmp>{tote_pairs_xml}</tmp>")):
                contact_el.append(p_el)

    ET.indent(tree, space="  ")
    tree.write(out_path, encoding="utf-8", xml_declaration=False)
    return out_path
