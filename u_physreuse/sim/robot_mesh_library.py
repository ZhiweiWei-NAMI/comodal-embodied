"""Official robot visual meshes for Blender and MuJoCo 3.3.2.

The local poses are relative to the named visual links. Standing poses include
joint articulation and are relative to the assembly's ground-level origin.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from functools import lru_cache
import json
from math import cos, isfinite, pi, sin
from pathlib import Path
from time import perf_counter
from typing import Dict, List, Optional, Tuple
from xml.etree import ElementTree as ET

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXTERNAL_ROBOTS_DIR = PROJECT_ROOT / "assets/u_physreuse/external_robots"
GO2_DIR = PROJECT_ROOT / "assets/robots/go2_mjcf"
DISK_LIMIT = 400_000_000
Vec3 = Tuple[float, float, float]
Quat = Tuple[float, float, float, float]
ZERO = (0.0, 0.0, 0.0)
ONE = (1.0, 1.0, 1.0)
IDENTITY = (1.0, 0.0, 0.0, 0.0)
Pose = Tuple[Vec3, Quat]


@dataclass(frozen=True)
class RobotPBRMaterial:
    material_id: str
    rgba: Tuple[float, float, float, float]
    metallic: float = 0.15
    roughness: float = 0.55
    emissivity: float = 0.8


@dataclass(frozen=True)
class RobotMeshPart:
    id: str
    mesh_rel: str
    body_role: str
    pos_xyz: Vec3
    quat_wxyz: Quat
    scale_xyz: Vec3
    world_pos_xyz: Vec3
    world_quat_wxyz: Quat
    world_scale_xyz: Vec3
    material: RobotPBRMaterial


@dataclass(frozen=True)
class RobotMeshAssembly:
    embodiment_id: str
    robot_name: str
    parts: Tuple[RobotMeshPart, ...]
    bbox_min_xyz: Vec3
    bbox_max_xyz: Vec3

    @property
    def dimensions_xyz(self) -> Vec3:
        return tuple(hi - lo for lo, hi in zip(self.bbox_min_xyz, self.bbox_max_xyz))


def _numbers(text: str) -> tuple[float, ...]:
    return tuple(map(float, text.split()))


def _unit(quat) -> Quat:
    values = np.asarray(quat, dtype=float)
    return tuple(values / np.linalg.norm(values))


def _mul(a: Quat, b: Quat) -> Quat:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return _unit((aw*bw - ax*bx - ay*by - az*bz,
                  aw*bx + ax*bw + ay*bz - az*by,
                  aw*by - ax*bz + ay*bw + az*bx,
                  aw*bz + ax*by - ay*bx + az*bw))


def _rotate(quat: Quat, points) -> np.ndarray:
    w, *axis = quat
    points = np.asarray(points)
    perpendicular = 2 * np.cross(axis, points)
    return points + w * perpendicular + np.cross(axis, perpendicular)


def _axis_angle(axis: Vec3, angle: float) -> Quat:
    if angle == 0:
        return IDENTITY
    v = np.asarray(axis, dtype=float)
    return _unit((cos(angle / 2), *(sin(angle / 2) * v / np.linalg.norm(v))))


def _rpy(angles: Vec3) -> Quat:
    roll, pitch, yaw = angles
    return _mul(_axis_angle((0, 0, 1), yaw),
                _mul(_axis_angle((0, 1, 0), pitch), _axis_angle((1, 0, 0), roll)))


def _compose(parent: Pose, local: Pose) -> Pose:
    position, rotation = parent
    local_pos, local_quat = local
    return tuple(position + _rotate(rotation, local_pos)), _mul(rotation, local_quat)


def _inv(pose: Pose) -> Pose:
    position, (w, x, y, z) = pose
    conjugate = (w, -x, -y, -z)
    return tuple(-_rotate(conjugate, position)), conjugate


@lru_cache(maxsize=None)
def _read_obj(path: Path) -> tuple[np.ndarray, int]:
    """Validate finite vertex records and OBJ face references, including negative indices."""
    widths = {"v": (3, 4), "vt": (1, 3), "vn": (3, 3)}
    lengths = {kind: 0 for kind in widths}
    pending = lengths.copy()
    vertices = []
    triangles = 0
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            tokens = line.split("#", 1)[0].split()
            if not tokens:
                continue
            kind, *fields = tokens
            try:
                if kind in widths:
                    values = tuple(map(float, fields))
                    lo, hi = widths[kind]
                    if not lo <= len(values) <= hi or not all(map(isfinite, values)):
                        raise ValueError("invalid vertex record")
                    lengths[kind] += 1
                    if kind == "v":
                        vertices.append(values[:3])
                elif kind == "f":
                    if len(fields) < 3:
                        raise ValueError("face has fewer than three vertices")
                    for field in fields:
                        corner = field.split("/")
                        if (len(corner) > 3 or not corner[0] or not corner[-1]):
                            raise ValueError("invalid face reference")
                        for target, index in zip(widths, corner):
                            if not index:  # v//vn
                                continue
                            value = int(index)
                            if value == 0 or value < -lengths[target]:
                                raise ValueError("invalid OBJ index")
                            pending[target] = max(pending[target], value)
                    triangles += len(fields) - 2
            except ValueError as error:
                raise ValueError(f"{path}:{line_no}: {error}") from error
    if any(pending[kind] > lengths[kind] for kind in widths):
        raise ValueError(f"{path}: face index exceeds available vertex data")
    points = np.asarray(vertices)
    if len(points) < 3 or np.any(np.ptp(points, axis=0) <= 0):
        raise ValueError(f"{path}: empty mesh or zero-width bounds")
    points.flags.writeable = False
    return points, triangles


def _part(name: str, mesh: Path, role: str, material: RobotPBRMaterial,
          parent: Pose = (ZERO, IDENTITY), local: Pose = (ZERO, IDENTITY),
          scale: float = 1.0) -> RobotMeshPart:
    pos, quat = local
    world_pos, world_quat = _compose(parent, local)
    return RobotMeshPart(name, mesh.relative_to(PROJECT_ROOT).as_posix(), role,
                         tuple(scale * v for v in pos), _unit(quat), (scale,) * 3,
                         tuple(scale * v for v in world_pos), world_quat, (scale,) * 3,
                         material)


def _bounds(parts: tuple[RobotMeshPart, ...]) -> tuple[np.ndarray, np.ndarray]:
    lows, highs = [], []
    for part in parts:
        vertices, _ = _read_obj(PROJECT_ROOT / part.mesh_rel)
        xyz = (_rotate(part.world_quat_wxyz, vertices * part.world_scale_xyz)
               + part.world_pos_xyz)
        lows.append(xyz.min(axis=0))
        highs.append(xyz.max(axis=0))
    return np.min(lows, axis=0), np.max(highs, axis=0)


YELLOW = RobotPBRMaterial("clearpath_yellow", (0.95, 0.61, 0.03, 1))
DARK = RobotPBRMaterial("dark_gray", (0.095, 0.105, 0.12, 1))
STEEL = RobotPBRMaterial("steel", (0.39, 0.43, 0.47, 1), 0.55, 0.4)
RUBBER = RobotPBRMaterial("rubber", (0.045, 0.047, 0.048, 1), 0, 0.88, 0.93)
RED = RobotPBRMaterial("red", (0.72, 0.035, 0.026, 1))
LAMP = RobotPBRMaterial("lamp", (0.85, 0.87, 0.81, 1), 0.10, 0.28)


def _clearpath_part(folder: str, scale: float, mesh: str, material: RobotPBRMaterial,
                    xyz: Vec3 = ZERO, rpy: Vec3 = ZERO, *, name: str | None = None,
                    role: str = "base", parent: Pose = (ZERO, IDENTITY)) -> RobotMeshPart:
    return _part(name or mesh, EXTERNAL_ROBOTS_DIR / folder / f"{mesh}.obj",
                 role, material, parent, (xyz, _rpy(rpy)), scale)


def _husky() -> list[RobotMeshPart]:
    def part(*args, **kwargs):
        return _clearpath_part("clearpath_husky_a200", 0.92, *args, **kwargs)

    parts = [
        part("base_link", DARK), part("top_chassis", YELLOW),
        part("top_plate", STEEL, (0.0812, 0, 0.224)),
        part("user_rail", DARK, (0.272, 0, 0.243)),
        part("sensor_arch_300mm", DARK, (0, 0, 0.524)),
    ]
    for end, x, yaw in (("front", 1, 0), ("rear", -1, pi)):
        parts.append(part("bumper", DARK, (x * 0.406, 0, 0.091), (0, 0, yaw),
                          name=f"{end}_bumper"))
        for side, y in (("left", 1), ("right", -1)):
            role = f"{end}_{side}_wheel_link"
            parts.append(part("wheel_outdoor", RUBBER, name=role, role=role,
                              parent=((x * 0.256, y * 0.2775, 0.03282), IDENTITY)))
    return parts


def _jackal() -> list[RobotMeshPart]:
    def part(*args, **kwargs):
        return _clearpath_part("clearpath_jackal_j100", 1.10, *args, **kwargs)

    # Each stock fender spans the width of one end of the chassis.
    parts = [
        part("j100_base", DARK, (0, 0, -0.0655), (pi / 2, 0, pi / 2)),
        part("default_fender", YELLOW, name="front_fender"),
        part("default_fender", YELLOW, rpy=(0, 0, pi), name="rear_fender"),
        part("bridge_plate", STEEL, (0, 0, 0.184), (pi / 2, 0, 0)),
        part("velodyne_tower", DARK, (0, 0, 0.184)),
    ]
    for end, x in (("front", 1), ("rear", -1)):
        for side, y in (("left", 1), ("right", -1)):
            role = f"{end}_{side}_wheel_link"
            parts.append(part("wheel_outdoor", RUBBER, rpy=(pi / 2, 0, 0),
                              name=role, role=role,
                              parent=((x * 0.131, y * 0.187795, 0.0345), IDENTITY)))
    return parts


def _warthog() -> list[RobotMeshPart]:
    def part(*args, **kwargs):
        return _clearpath_part("clearpath_warthog_w200", 1.0, *args, **kwargs)

    diff = ((-0.5826, 0, 0.24979), IDENTITY)
    parts = [
        part("chassis", DARK), part("e_stop", RED),
        part("diff_link", STEEL, role="diff_link", parent=diff),
        part("susp_link", STEEL, role="diff_link", parent=diff),
        part("bulkhead", DARK, name="front_bulkhead"),
        part("bulkhead", DARK, rpy=(0, 0, pi), name="rear_bulkhead"),
    ]
    for side, sign in (("left", 1), ("right", -1)):
        role = f"{side}_diff_unit_link"
        parent = ((0, sign * 0.56821, 0), IDENTITY)
        parts.append(part("rocker", YELLOW, rpy=(0, 0, sign * pi / 2),
                          name=f"{side}_rocker", role=role, parent=parent))
        for end, yaw, material in (("head", 0, LAMP), ("tail", sign * pi, RED)):
            parts.append(part("light", material, (0, -sign * 0.0244, 0),
                              (0, 0, yaw), name=f"{side}_{end}light",
                              role=f"{side}_diff_unit_{end}light_link", parent=parent))
        for end, x in (("front", 1), ("rear", -1)):
            wheel = f"{end}_{side}_wheel_link"
            parts.append(part("wheel_outdoor", RUBBER, rpy=(0, 0, pi / 2),
                              name=wheel, role=wheel,
                              parent=_compose(parent, ((x * 0.457367, 0, -0.012977), IDENTITY))))
    return parts


def _menagerie(directory: Path, stem: str, standing_qpos: tuple[float, ...] | None = None
               ) -> list[RobotMeshPart]:
    root = ET.parse(directory / f"{stem}.xml").getroot()
    defaults = {entry.get("class"): entry for entry in root.iter("default")}
    meshes = {entry.get("name", Path(entry.attrib["file"]).stem): entry
              for entry in root.findall("asset/mesh")}
    colors = {
        "top_shell": (0.72, 0.75, 0.78, 1), "bottom_shell": DARK.rgba,
        "base": STEEL.rgba, "thigh": (0.60, 0.62, 0.64, 1),
        "shank": (0.60, 0.62, 0.64, 1), "shank_l": (0.60, 0.62, 0.64, 1),
        "foot": RUBBER.rgba, "face": (0.24, 0.27, 0.30, 1),
        "hip_l": STEEL.rgba, "hip_r": STEEL.rgba,
    }
    materials = {
        entry.attrib["name"]: RobotPBRMaterial(
            f"{stem}_{entry.attrib['name']}",
            _numbers(entry.attrib["rgba"]) if "rgba" in entry.attrib
            else colors.get(entry.attrib["name"], DARK.rgba),
        )
        for entry in root.findall("asset/material")
    }
    meshdir = directory / root.find("compiler").get("meshdir", "")
    base = root.find("worldbody/body")
    if standing_qpos is None:
        standing_qpos = _numbers(root.find("keyframe/key[@name='home']").attrib["qpos"])
    joints = tuple(base.iter("joint"))
    angles = {joint.attrib["name"]: angle
              for joint, angle in zip(joints, standing_qpos[7:], strict=True)}
    base_pose = (standing_qpos[:3], _unit(standing_qpos[3:7]))
    parts = []

    def visit(body, parent):
        role = body.attrib["name"]
        for i, geom in enumerate(body.findall("geom")):
            if "mesh" not in geom.attrib:
                continue
            mesh = meshes[geom.attrib["mesh"]]
            path = meshdir / mesh.attrib["file"]
            default = defaults[geom.attrib["class"]].find("geom")
            quat = _unit(_numbers(geom.get("quat", default.get("quat", "1 0 0 0"))))
            pos = _numbers(geom.get("pos", "0 0 0"))
            parts.append(_part(f"{role}_{path.stem}_{i}", path, role,
                               materials[geom.attrib["material"]], parent, (pos, quat)))
        for link in body.findall("body"):
            quat = _unit(_numbers(link.get("quat", "1 0 0 0")))
            pos = _numbers(link.get("pos", "0 0 0"))
            for joint in link.findall("joint"):
                axis = joint.get("axis")
                if axis is None and joint.get("class") == "abduction":
                    axis = defaults["abduction"].find("joint").attrib["axis"]
                quat = _mul(quat, _axis_angle(_numbers(axis or "0 1 0"),
                                             angles[joint.attrib["name"]]))
            visit(link, _compose(parent, (pos, quat)))

    visit(base, base_pose)
    return parts


def _go2() -> list[RobotMeshPart]:
    return _menagerie(GO2_DIR, "go2")


def _anymal() -> list[RobotMeshPart]:
    # The Menagerie MJX model supplies the standing keyframe for these joint axes.
    standing_qpos = (0, 0, 0.56, 1, 0, 0, 0,
                     0, pi / 6, -0.7853981, 0, pi / 6, -0.7853981,
                     0, -pi / 6, 0.7853981, 0, -pi / 6, 0.7853981)
    return _menagerie(EXTERNAL_ROBOTS_DIR / "anymal_c_menagerie", "anymal_c", standing_qpos)


def _urdf_origin(element: ET.Element) -> Pose:
    origin = element.find("origin")
    if origin is None:
        return ZERO, IDENTITY
    return _numbers(origin.get("xyz", "0 0 0")), _rpy(_numbers(origin.get("rpy", "0 0 0")))


def _b2() -> list[RobotMeshPart]:
    folder = EXTERNAL_ROBOTS_DIR / "unitree_b2"
    root = ET.parse(folder / "b2_description.urdf").getroot()
    joints = {j.find("child").attrib["link"]: j for j in root.findall("joint")}
    # Unitree's B2 FixStand deployment pose.
    standing_angles = {"hip": 0.0, "thigh": 0.8, "calf": -1.5}

    @lru_cache(maxsize=None)
    def link_pose(name: str) -> Pose:
        if name == "base_link":
            return ZERO, IDENTITY
        joint = joints[name]
        pos, quat = _urdf_origin(joint)
        if joint.attrib["type"] == "revolute":
            angle = standing_angles[name.split("_")[1]]
            limit = joint.find("limit")
            if not float(limit.attrib["lower"]) <= angle <= float(limit.attrib["upper"]):
                raise ValueError(f"B2 standing angle exceeds URDF limit for {name}")
            quat = _mul(quat, _axis_angle(_numbers(joint.find("axis").attrib["xyz"]), angle))
        return _compose(link_pose(joint.find("parent").attrib["link"]), (pos, quat))

    parts = []
    for link in root.findall("link"):
        name = link.attrib["name"]
        for visual in link.findall("visual"):
            mesh = visual.find("geometry/mesh")
            path = folder / (Path(mesh.attrib["filename"]).stem + ".obj")
            parts.append(_part(name, path, name, DARK if name == "base_link" else STEEL,
                               link_pose(name), _urdf_origin(visual)))
    for leg in ("FL", "FR", "RL", "RR"):
        foot = f"{leg}_foot"
        parts.append(_part(foot, folder / "FL_foot.obj", foot, RUBBER, link_pose(foot)))
    return parts


_MODELS = {
    "sc2i_agv_4wd4ws": ("Clearpath Husky A200", _husky),
    "go2_edu_scout": ("Unitree Go2 EDU", _go2),
    "tracked_rover_light": ("Clearpath Jackal J100", _jackal),
    "quadruped_medium_anymalc": ("ANYbotics ANYmal-C", _anymal),
    "heavy_warthog_ugv_ood_extrap": ("Clearpath Warthog W200", _warthog),
    "heavy_b2_quadruped_ood_extrap": ("Unitree B2", _b2),
}
REQUIRED_EMBODIMENT_IDS = tuple(_MODELS)
_ALIASES = {
    "quadruped_anymal_d_ood_id": "quadruped_medium_anymalc",
    "wheeled_var_track_ood_id": "sc2i_agv_4wd4ws",
}


def list_supported_embodiments(include_aliases: bool = True) -> List[str]:
    return [*REQUIRED_EMBODIMENT_IDS, *(_ALIASES if include_aliases else ())]


@lru_cache(maxsize=None)
def get_robot_mesh_assembly(embodiment_id: str) -> RobotMeshAssembly:
    canonical = _ALIASES.get(embodiment_id, embodiment_id)
    if canonical != embodiment_id:
        return replace(get_robot_mesh_assembly(canonical), embodiment_id=embodiment_id)
    name, build = _MODELS[canonical]
    parts = tuple(build())
    low, high = _bounds(parts)
    shift = low[2]
    grounded = tuple(replace(part, world_pos_xyz=(*part.world_pos_xyz[:2],
                                                  part.world_pos_xyz[2] - shift))
                     for part in parts)
    return RobotMeshAssembly(embodiment_id, name, grounded, (*low[:2], 0.0),
                             (*high[:2], high[2] - shift))


def get_mujoco_builder_role_map(embodiment_id: str) -> Dict[str, str]:
    """Map each visual link role to its body in the parametric MuJoCo builder."""
    assembly = get_robot_mesh_assembly(embodiment_id)
    canonical = _ALIASES.get(embodiment_id, embodiment_id)
    roles = dict.fromkeys(sorted({part.body_role for part in assembly.parts}), "robot_base")
    if canonical in {"sc2i_agv_4wd4ws", "heavy_warthog_ugv_ood_extrap", "tracked_rover_light"}:
        front = 2 if canonical == "tracked_rover_light" else 1
        for end, axle in (("rear", 0), ("front", front)):
            for side in ("left", "right"):
                roles[f"{end}_{side}_wheel_link"] = f"wheel_{axle}_{side[0]}"
    elif canonical == "quadruped_medium_anymalc":
        for source, target in (("LF", "fl"), ("RF", "fr"), ("LH", "rl"), ("RH", "rr")):
            for link, body in (("HIP", "hip"), ("THIGH", "thigh"), ("SHANK", "calf")):
                roles[f"{source}_{link}"] = f"{target}_{body}"
    else:
        for leg in ("FL", "FR", "RL", "RR"):
            for link in ("hip", "thigh", "calf"):
                roles[f"{leg}_{link}"] = f"{leg.lower()}_{link}"
            if canonical == "heavy_b2_quadruped_ood_extrap":
                roles[f"{leg}_foot"] = f"{leg.lower()}_calf"
    return roles


def build_robot_visuals_manifest(embodiment_id: str, base_pos_xyz: Vec3 = ZERO,
                                 base_yaw_rad: float = 0.0) -> List[Dict[str, object]]:
    base = (base_pos_xyz, _axis_angle((0, 0, 1), base_yaw_rad))
    result = []
    for part in get_robot_mesh_assembly(embodiment_id).parts:
        position, rotation = _compose(base, (part.world_pos_xyz, part.world_quat_wxyz))
        material = part.material
        result.append(dict(id=part.id, type="mesh", mesh_rel=part.mesh_rel, pos_xyz=position,
                           quat_wxyz=rotation, scale=part.world_scale_xyz,
                           scale_xyz=part.world_scale_xyz, rgba=material.rgba,
                           metallic=material.metallic, roughness=material.roughness,
                           emissivity=material.emissivity, material_id=material.material_id,
                           body_role=part.body_role, override_material=True))
    return result


def _fmt(values) -> str:
    return " ".join(f"{value:.12g}" for value in values)


def _xml(tag: str, **attrs: str) -> str:
    return ET.tostring(ET.Element(tag, attrs), encoding="unicode")


def _mujoco_visuals(assembly: RobotMeshAssembly, prefix: str, world: bool, *,
                    body_role_map: Optional[Dict[str, str]] = None,
                    parent_body_poses: Optional[Dict[str, Pose]] = None):
    assets: list[str] = []
    geoms: dict[str, list[str]] = {}
    meshes: dict[tuple[str, Vec3], str] = {}
    materials: set[str] = set()
    roles = body_role_map or {}
    remapped = any(roles.get(part.body_role, part.body_role) != part.body_role
                   for part in assembly.parts)
    if remapped and parent_body_poses is None:
        raise ValueError(
            f"parent_body_poses is required for {assembly.embodiment_id} when remapping parent bodies"
        )
    inverse_poses = None
    if parent_body_poses is not None:
        targets = set(roles.values()) | {roles.get(part.body_role, part.body_role)
                                         for part in assembly.parts}
        missing = targets - parent_body_poses.keys()
        if missing:
            raise KeyError(f"Missing parent_body_poses for {assembly.embodiment_id}: "
                           + ", ".join(sorted(missing)))
        inverse_poses = {body: _inv(parent_body_poses[body]) for body in targets}
    for part in assembly.parts:
        scale = part.world_scale_xyz if world else part.scale_xyz
        mesh_key = (part.mesh_rel, scale)
        if mesh_key not in meshes:
            mesh = f"{prefix}mesh_{len(meshes)}"
            meshes[mesh_key] = mesh
            # Absolute paths let the XML be used independently of the working directory.
            assets.append(_xml("mesh", name=mesh, file=str(PROJECT_ROOT / part.mesh_rel),
                               scale=_fmt(scale)))
        material = part.material
        material_name = f"{prefix}{material.material_id}"
        if material_name not in materials:
            materials.add(material_name)
            assets.append(_xml("material", name=material_name, rgba=_fmt(material.rgba),
                               reflectance=str(material.metallic), shininess=str(1 - material.roughness)))
        body = roles.get(part.body_role, part.body_role)
        world_pose = (part.world_pos_xyz, part.world_quat_wxyz)
        pos, quat = world_pose if world else (part.pos_xyz, part.quat_wxyz)
        if inverse_poses is not None:
            pos, quat = _compose(inverse_poses[body], world_pose)
        geoms.setdefault(body, []).append(
            _xml("geom", name=f"{prefix}{part.id}", type="mesh", mesh=meshes[mesh_key],
                 material=material_name, pos=_fmt(pos), quat=_fmt(quat),
                 mass="0", contype="0", conaffinity="0", group="2"))
    return assets, geoms


def build_mujoco_visual_assets_and_geoms(
    embodiment_id: str, prefix: str = "", *, use_builder_roles: bool = False,
    body_role_map: Optional[Dict[str, str]] = None,
    parent_body_poses: Optional[Dict[str, Pose]] = None,
) -> Tuple[List[str], Dict[str, List[str]]]:
    """Build assets and geoms grouped by body name.

    Explicit role mappings take precedence. Builder mappings apply when requested
    or when the supplied pose keys include builder body names. With parent poses,
    all targets need standing-world poses (metres, wxyz unit quaternions), and
    emitted geom poses are relative to those bodies. Calling with
    ``use_builder_roles=True`` or a ``body_role_map`` that remaps any parent body
    requires ``parent_body_poses``. Otherwise, source-link local poses are used.

    Visuals use group 2 and zero mass. For inferred inertia, a compiler
    inertiagrouprange that excludes group 2 also preserves the principal-axis
    ordering when a body goes from one geom to several geoms.
    """
    if use_builder_roles and parent_body_poses is None:
        raise ValueError(
            f"parent_body_poses is required for {embodiment_id} when use_builder_roles=True"
        )
    assembly = get_robot_mesh_assembly(embodiment_id)
    if body_role_map is None and (use_builder_roles or parent_body_poses is not None):
        builder_roles = get_mujoco_builder_role_map(embodiment_id)
        if use_builder_roles or (
            parent_body_poses is not None and set(builder_roles.values()) & parent_body_poses.keys()
        ):
            body_role_map = builder_roles
    return _mujoco_visuals(assembly, prefix, world=False, body_role_map=body_role_map,
                           parent_body_poses=parent_body_poses)


def build_mujoco_preview_xml(embodiment_id: str, start_xyz: Vec3 = ZERO) -> str:
    assembly = get_robot_mesh_assembly(embodiment_id)
    assets, geoms = _mujoco_visuals(assembly, "", world=True)
    root = ET.Element("mujoco", model=assembly.robot_name)
    ET.SubElement(root, "compiler", inertiafromgeom="false")
    asset = ET.SubElement(root, "asset")
    asset.extend(ET.fromstring(line) for line in assets)
    world = ET.SubElement(root, "worldbody")
    # Moving a preview above the plane is useful when inspecting its underside.
    ET.SubElement(world, "geom", name="ground", type="plane", size="5 5 0.1",
                  rgba="0.24 0.26 0.28 1")
    ET.SubElement(world, "light", pos="0 -2 3", dir="0 0 -1")
    robot = ET.SubElement(world, "body", name="robot", pos=_fmt(start_xyz))
    robot.extend(ET.fromstring(line) for lines in geoms.values() for line in lines)
    return ET.tostring(root, encoding="unicode")


def verify_robot_mesh_library(load_mujoco: bool = True, min_triangles: int = 100) -> Dict[str, object]:
    """Return mesh inventory, standing bounds and per-model compilation results."""
    _read_obj.cache_clear()
    get_robot_mesh_assembly.cache_clear()
    disk_bytes = sum(path.stat().st_size for path in EXTERNAL_ROBOTS_DIR.rglob("*")
                     if path.is_file())
    if disk_bytes >= DISK_LIMIT:
        raise ValueError(f"External robot assets total {disk_bytes} bytes, limit is {DISK_LIMIT}")
    inventory = {}
    models = {}
    mujoco_version = None
    if load_mujoco:
        import mujoco
        mujoco_version = mujoco.__version__
    for embodiment in list_supported_embodiments():
        assembly = get_robot_mesh_assembly(embodiment)
        low, high = _bounds(assembly.parts)
        dimensions = high - low
        if abs(low[2]) > 0.005 or np.any(dimensions < 0.1) or np.any(dimensions > 2.5):
            raise ValueError(f"{embodiment}: invalid standing bounds {low} to {high}")
        meshes = sorted({part.mesh_rel for part in assembly.parts})
        for mesh in meshes:
            if mesh in inventory:
                continue
            path = PROJECT_ROOT / mesh
            if Path(mesh).is_absolute() or not path.resolve().is_relative_to(PROJECT_ROOT):
                raise ValueError(f"{mesh}: expected project-relative path")
            if path.suffix.lower() != ".obj":
                raise ValueError(f"{mesh}: expected OBJ")
            points, triangles = _read_obj(path)
            if triangles <= min_triangles:
                raise ValueError(f"{mesh}: {triangles} triangles, must exceed {min_triangles}")
            inventory[mesh] = dict(triangles=triangles, vertices=len(points),
                                   bounds_m=[points.min(axis=0).tolist(), points.max(axis=0).tolist()],
                                   bytes=path.stat().st_size)
        result = dict(robot_name=assembly.robot_name, part_count=len(assembly.parts),
                      meshes=meshes, unique_triangles=sum(inventory[m]["triangles"] for m in meshes),
                      instance_triangles=sum(inventory[p.mesh_rel]["triangles"] for p in assembly.parts),
                      bounds_m=[low.tolist(), high.tolist()], dimensions_m=dimensions.tolist())
        if load_mujoco:
            xml = build_mujoco_preview_xml(embodiment)
            started = perf_counter()
            model = mujoco.MjModel.from_xml_string(xml)
            data = mujoco.MjData(model)
            mujoco.mj_forward(model, data)
            mujoco.mj_step(model, data)
            if model.nmesh != len(meshes) or model.ngeom != len(assembly.parts) + 1:
                raise ValueError(f"{embodiment}: incomplete MuJoCo preview")
            result.update(mujoco_ok=True, mujoco_meshes=model.nmesh,
                          mujoco_compile_and_step_s=round(perf_counter() - started, 4))
        models[embodiment] = result
    return dict(ok=True, disk_bytes=disk_bytes, unique_meshes=len(inventory),
                unique_triangles=sum(row["triangles"] for row in inventory.values()),
                mujoco_version=mujoco_version, models=models, meshes=inventory)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Verify assets and compile every preview")
    args = parser.parse_args()
    if args.verify:
        print(json.dumps(verify_robot_mesh_library(), indent=2))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
