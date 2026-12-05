"""Canonical MuJoCo <-> Blender <-> OpenUSD Universal Scene & Mesh Specification.

Guarantees 1:1 coordinate frame parity (right-handed, +Z up, meters), identical
triangulated `.obj` geometry, shared Poly Haven 2K PBR textures, physical LWIR
thermal emission metadata, calibrated multi-view camera extrinsics/intrinsics,
and Oracle semantic vs latent physical ground truth for all 4 Physical Isomorphism
Traps in U-PhysReuse.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml

from u_physreuse.sim.env_mesh_library import EnvPropSpec, get_env_prop, load_env_catalog
from u_physreuse.sim.robot_mesh_library import build_robot_visuals_manifest

PROJECT_ROOT = Path("/mnt/nas/zhiweiw/projects/embodied_sim").resolve()
PBR_ROOT = PROJECT_ROOT / "assets" / "pbr_textures"
MJCF_PNG_ROOT = PBR_ROOT / "_mjcf_png"
U_ASSETS_ROOT = PROJECT_ROOT / "assets" / "u_physreuse"
U_MESH_DIR = U_ASSETS_ROOT / "meshes"
U_SCENE_DIR = U_ASSETS_ROOT / "scenes"
U_MJCF_DIR = U_ASSETS_ROOT / "mjcf"
CONFIG_SCENE_YAML = PROJECT_ROOT / "configs" / "u_physreuse" / "scene_100x100_traps.yaml"


@dataclass
class PBRMaterialSpec:
    material_id: str
    polyhaven_id: str
    diffuse_rel: str
    normal_gl_rel: str
    roughness_rel: str
    mjcf_png_rel: str
    uv_repeat: Tuple[float, float] = (4.0, 4.0)
    base_rgba: Tuple[float, float, float, float] = (0.5, 0.5, 0.5, 1.0)
    emissivity: float = 0.94
    roughness: float = 0.88
    texture_tint: Tuple[float, float, float] = (1.0, 1.0, 1.0)


@dataclass
class TrapZoneSpec:
    zone_id: str
    trap_group: str
    oracle_semantic: str
    center_xyz: Tuple[float, float, float]
    size_xyz: Tuple[float, float, float]  # full width (X, Y, Z) in meters
    material_id: str
    geometry_type: str  # "flat_patch" | "vegetation_canopy" | "slope_ramp" | "drift_corridor"
    mesh_rel: Optional[str] = None
    slope_deg: float = 0.0
    # Latent physical properties (completely hidden from Oracle semantics & geometry)
    surface_mu: float = 0.75
    chrono_soil_profile: Optional[str] = None
    bending_stiffness_n_per_m: float = 0.0
    drag_damping_ns_per_m: float = 0.0
    moisture_fraction: float = 0.10
    thermal_delta_c: float = 0.0
    canopy_transmittance: float = 1.0
    lidar_intensity_mean: float = 0.65
    is_hazardous_for_heavy_wheeled: bool = False
    is_hazardous_for_light_rover: bool = False
    notes: str = ""


@dataclass
class CameraSpec:
    camera_id: str
    role: str  # "uav_rgb" | "uav_lwir" | "ugv_fpv_rgb" | "overview_iso"
    pos_xyz: Tuple[float, float, float]
    lookat_xyz: Tuple[float, float, float]
    up_xyz: Tuple[float, float, float]
    resolution_wh: Tuple[int, int]
    hfov_deg: float
    modality: str = "rgb"  # "rgb" | "lwir_16bit"


@dataclass
class Anchor3DSpec:
    anchor_id: str
    zone_id: str
    anchor_xyz: Tuple[float, float, float]
    radius_m: float
    oracle_semantic: str
    latent_class: str  # "safe_firm" | "hazard_soft_mud" | "safe_compliant_grass" | "hazard_rigid_shrub" | ...
    surface_mu: float
    thermal_temp_c: float


@dataclass
class UniversalSceneSpec:
    schema_version: str = "u_physreuse_universal_scene_v1"
    scene_id: str = "cross_umwelt_offroad_v1"
    project_root: str = str(PROJECT_ROOT)
    coordinate_system: Dict[str, str] = field(
        default_factory=lambda: {
            "handedness": "right_handed",
            "up_axis": "+Z",
            "units": "meters",
            "mujoco_parity": "exact",
            "blender_parity": "exact",
            "usd_parity": "exact_metersPerUnit_1.0_Z_up",
        }
    )
    world_size_xy_m: Tuple[float, float] = (100.0, 100.0)
    world_x_range_m: Tuple[float, float] = (-10.0, 90.0)
    world_y_range_m: Tuple[float, float] = (-50.0, 50.0)
    ambient_temp_c: float = 22.0
    sun_azimuth_deg: float = 135.0
    sun_elevation_deg: float = 42.0
    materials: Dict[str, PBRMaterialSpec] = field(default_factory=dict)
    trap_zones: List[TrapZoneSpec] = field(default_factory=list)
    static_boulders: List[Dict[str, object]] = field(default_factory=list)
    scenery_instances: List[Dict[str, object]] = field(default_factory=list)
    vegetation_offsets: Optional[List[Dict[str, object]]] = None
    robot_visuals: List[Dict[str, object]] = field(default_factory=list)
    cameras: List[CameraSpec] = field(default_factory=list)
    anchors_3d: List[Anchor3DSpec] = field(default_factory=list)
    drift_config: Dict[str, object] = field(default_factory=dict)

    def tuft_offsets_for(self, zone: TrapZoneSpec) -> List[Dict[str, object]]:
        if self.vegetation_offsets is not None:
            return self.vegetation_offsets
        # Manifests from before the scatter layout stored only the patch dimensions.
        sx, sy, _ = zone.size_xyz
        return [
            dict(pos_xyz=(sx * (0.2 * i - 0.4), sy * (0.36 * j - 0.36), 0.0),
                 scale=1.0, yaw_rad=0.0)
            for i in range(5) for j in range(3)
        ]

    def to_dict(self) -> dict:
        return asdict(self)

    def save_json(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        return path

    @classmethod
    def load_json(cls, path: Path) -> "UniversalSceneSpec":
        raw = json.loads(path.read_text(encoding="utf-8"))
        materials = {k: PBRMaterialSpec(**v) for k, v in raw["materials"].items()}
        trap_zones = [TrapZoneSpec(**z) for z in raw["trap_zones"]]
        cameras = [CameraSpec(**c) for c in raw["cameras"]]
        anchors = [Anchor3DSpec(**a) for a in raw["anchors_3d"]]
        return cls(
            schema_version=raw["schema_version"],
            scene_id=raw["scene_id"],
            project_root=raw["project_root"],
            coordinate_system=raw["coordinate_system"],
            world_size_xy_m=tuple(raw["world_size_xy_m"]),
            world_x_range_m=tuple(raw["world_x_range_m"]),
            world_y_range_m=tuple(raw["world_y_range_m"]),
            ambient_temp_c=float(raw["ambient_temp_c"]),
            sun_azimuth_deg=float(raw["sun_azimuth_deg"]),
            sun_elevation_deg=float(raw["sun_elevation_deg"]),
            materials=materials,
            trap_zones=trap_zones,
            static_boulders=raw["static_boulders"],
            scenery_instances=raw.get("scenery_instances", []),
            vegetation_offsets=raw.get("vegetation_offsets"),
            robot_visuals=raw.get("robot_visuals", []),
            cameras=cameras,
            anchors_3d=anchors,
            drift_config=raw.get("drift_config", {}),
        )


def _write_obj(
    out_path: Path,
    vertices: List[Tuple[float, float, float]],
    uvs: List[Tuple[float, float]],
    faces: List[Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]]],
    object_name: str,
) -> Path:
    """Write a clean, triangulated, right-handed Z-up Wavefront OBJ with UV coords.

    Directly loadable by both MuJoCo 3.3.2 (`<mesh file="..."/>`) and Blender (`wm.obj_import`).
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# U-PhysReuse Universal Mesh (Right-Handed +Z Up, Meters): {object_name}",
        f"o {object_name}",
    ]
    for x, y, z in vertices:
        lines.append(f"v {x:.6f} {y:.6f} {z:.6f}")
    for u, v in uvs:
        lines.append(f"vt {u:.6f} {v:.6f}")
    for (v0, _), (v1, _), (v2, _) in faces:
        a, b, c = (vertices[i - 1] for i in (v0, v1, v2))
        ux, uy, uz = (b[i] - a[i] for i in range(3))
        vx, vy, vz = (c[i] - a[i] for i in range(3))
        normal = (uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx)
        length = math.hypot(*normal)
        if length < 1e-10:
            raise ValueError(f"Degenerate face in {object_name}")
        lines.append("vn " + " ".join(f"{v / length:.8f}" for v in normal))
    for normal_index, face in enumerate(faces, 1):
        lines.append("f " + " ".join(f"{v}/{uv}/{normal_index}" for v, uv in face))
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def _grid_triangles(rows: int, columns: int):
    for row in range(rows - 1):
        for col in range(columns - 1):
            a = row * columns + col
            b = a + columns
            yield (a, b, b + 1)
            yield (a, b + 1, a + 1)


def _generate_trapezoid_ramp_obj(
    out_path: Path,
    length_x: float = 10.0,
    width_y: float = 4.5,
    slope_deg: float = 17.5,
) -> Path:
    """Round both shoulders of the climb while preserving its nominal grade."""
    hx, hy = length_x / 2, width_y / 2
    run = min(3.2, hx * 0.8)
    grade = math.tan(math.radians(slope_deg))
    fillet = min(0.55, run / 4)
    xs = [-hx + length_x * i / 48 for i in range(49)]
    fy = [-1.0, -0.95, -0.88, -0.78, -0.68, -0.56, 0.0, 0.56, 0.68, 0.78, 0.88, 0.95, 1.0]
    verts = []
    for x in xs:
        d = hx - abs(x)
        if d < fillet:
            rise = d * d / (2 * fillet)
        elif d <= run - fillet:
            rise = d - fillet / 2
        elif d < run + fillet:
            rise = run - fillet / 2 - (run + fillet - d) ** 2 / (4 * fillet)
        else:
            rise = run - fillet / 2
        for v in fy:
            t = max(0.0, (abs(v) - 0.56) / 0.44)
            shoulder = 1 - t * t * (3 - 2 * t)
            verts.append((x, v * hy, -0.014 + grade * rise * shoulder))

    nx, ny = len(xs), len(fy)
    top = list(_grid_triangles(nx, ny))
    perimeter = ([i * ny for i in range(nx)]
                 + [(nx - 1) * ny + j for j in range(1, ny)]
                 + [i * ny + ny - 1 for i in range(nx - 2, -1, -1)]
                 + list(range(ny - 2, 0, -1)))
    base = len(verts)
    verts.extend((verts[i][0], verts[i][1], -0.11) for i in perimeter)
    center = len(verts)
    verts.append((0.0, 0.0, -0.11))
    uvs = [(x / 1.4, y / 1.4) for x, y, _ in verts]
    tris = list(top)
    for i, a in enumerate(perimeter):
        j = (i + 1) % len(perimeter)
        b = perimeter[j]
        tris.extend(((a, base + i, base + j), (a, base + j, b), (center, base + j, base + i)))
    # Give buried side faces a non-degenerate UV chart.
    faces = []
    for index, tri in enumerate(tris):
        if index < len(top) or tri[0] == center:
            faces.append(tuple((i + 1, i + 1) for i in tri))
        else:
            axis = max(range(2), key=lambda dim: max(verts[i][dim] for i in tri) - min(verts[i][dim] for i in tri))
            face = []
            for i in tri:
                uvs.append((verts[i][axis], verts[i][2]))
                face.append((i + 1, len(uvs)))
            faces.append(tuple(face))
    return _write_obj(out_path, verts, uvs, faces, "trap3_gravel_slope_ramp")


def _make_env_instance(instance_id, prop: EnvPropSpec, pos_xy, yaw_rad, scale,
                       thermal_mat="ground_base", extra_z=0.0):
    return {
        "id": instance_id,
        "asset_id": prop.asset_id,
        "pos_xyz": [round(pos_xy[0], 6), round(pos_xy[1], 6),
                    round(prop.ground_z_offset * scale + extra_z, 6)],
        "yaw_rad": round(yaw_rad, 6),
        "scale": round(scale, 6),
        "blender_gltf_rel": prop.blender_gltf_rel,
        "mujoco_obj_rel": prop.mujoco_obj_rel,
        "mesh_rel": prop.mujoco_obj_rel,
        "mujoco_diffuse_png_rel": prop.mujoco_diffuse_png_rel,
        "mujoco_parts": [asdict(part) for part in prop.mujoco_parts],
        "override_material": False,
        "thermal_mat": thermal_mat,
    }


def _plant_scale_palettes(catalog):
    return {
        **{asset_id: tuple(catalog[asset_id].recommended_scale * factor
                          for factor in (0.85, 1.00, 1.15))
           for asset_id in ("grass_medium_01", "grass_medium_02")},
        "fern_02": (0.85, 1.05, 1.25),
        "shrub_01": (0.50, 0.65, 0.80),
        "shrub_04": (1.80, 2.30, 2.80),
    }


def _vegetation_offsets(size_xy):
    rng = random.Random(419)
    catalog = load_env_catalog()
    palettes = _plant_scale_palettes(catalog)
    species = list(palettes) * 6 + ["grass_medium_01", "grass_medium_02"]
    rng.shuffle(species)
    instances = []
    spacing = min(0.39, min(size_xy) * 0.10)
    for i, asset_id in enumerate(species):
        prop = catalog[asset_id]
        scale = rng.choice(palettes[asset_id])
        yaw = rng.uniform(0, math.tau)
        c, s = math.cos(yaw), math.sin(yaw)
        corners = [(x * c - y * s, x * s + y * c)
                   for x in (prop.bbox_min_xyz[0], prop.bbox_max_xyz[0])
                   for y in (prop.bbox_min_xyz[1], prop.bbox_max_xyz[1])]
        ranges = [(-size / 2 + 0.06 - scale * min(coords),
                   size / 2 - 0.06 - scale * max(coords))
                  for size, coords in zip(size_xy, zip(*corners))]
        if any(lo > hi for lo, hi in ranges):
            raise ValueError(f"{asset_id} does not fit a {size_xy} m vegetation patch")
        for _ in range(5000):
            x, y = (rng.uniform(lo, hi) for lo, hi in ranges)
            if all(math.hypot(x - p["pos_xyz"][0], y - p["pos_xyz"][1]) >= spacing
                   for p in instances):
                instance = _make_env_instance(f"vegetation_{i:02d}", prop, (x, y), yaw,
                                              scale, extra_z=0.001)
                width, depth = prop.bbox_size_xyz[:2]
                instance["footprint_radius_m"] = round(0.5 * scale * math.sqrt(width * depth), 6)
                instances.append(instance)
                break
        else:
            raise ValueError(f"Cannot place 32 vegetation props in a {size_xy} m patch")
    return instances


def _forest_instances():
    rng = random.Random(8632)
    catalog = load_env_catalog()
    instances = []
    trees = ("fir_sapling_medium", "pine_sapling_small", "fir_sapling")
    for side in (-1, 1):
        for row in range(2):
            for i in range(18):
                prop = catalog[trees[(i + row + (side > 0)) % len(trees)]]
                x = -5.5 + 5.05 * i + 2.5 * row + rng.uniform(-0.5, 0.5)
                y = side * (rng.uniform(11.0, 14.3) if row == 0 else rng.uniform(16.0, 21.5))
                scale = prop.recommended_scale * rng.choice((0.82, 0.96, 1.12, 1.28))
                instances.append(_make_env_instance(f"corridor_tree_{len(instances):02d}",
                                                    prop, (x, y), rng.uniform(0, math.tau), scale))

    plant_palettes = _plant_scale_palettes(catalog)
    groups = (
        ("rock", ("boulder_01", "rock_moss_set_01", "rock_moss_set_02"),
         18, (-5.0, 85.0), (8.8, 18.5)),
        ("deadwood", ("tree_stump_01", "dead_tree_trunk", "dead_tree_trunk_02", "dry_branches_medium_01"),
         18, (-3.0, 84.0), (8.5, 17.5)),
        ("undergrowth", tuple(plant_palettes), 26, (-4.0, 84.0), (8.5, 13.5)),
    )
    for kind, assets, count, x_range, y_range in groups:
        for i in range(count):
            prop = catalog[assets[i % len(assets)]]
            near_start = kind == "deadwood" and i < 4
            x = rng.uniform(*((2.0, 16.0) if near_start else x_range))
            y = (-1 if i % 2 == 0 else 1) * rng.uniform(*((8.5, 10.5) if near_start else y_range))
            scales = plant_palettes.get(prop.asset_id)
            if scales is None:
                scales = tuple(prop.recommended_scale * factor for factor in (0.85, 1.0, 1.10))
            instances.append(_make_env_instance(f"corridor_{kind}_{i:02d}", prop, (x, y),
                                                rng.uniform(0, math.tau), rng.choice(scales)))
    return instances


def export_universal_meshes(mesh_dir: Path = U_MESH_DIR) -> Dict[str, str]:
    """Export the calibrated ramp and return shared mesh paths."""
    ramp_path = _generate_trapezoid_ramp_obj(mesh_dir / "trap3_slope_ramp.obj")
    return {
        "trap3_slope_ramp": str(ramp_path.relative_to(PROJECT_ROOT)),
        "trap1_vegetation_tuft": get_env_prop("grass_medium_02").mujoco_obj_rel,
        "corridor_boulder": get_env_prop("boulder_01").mujoco_obj_rel,
    }


def _export_corridor_textures(world_y_range):
    """Bake a single nonperiodic ground albedo shared by both renderers."""
    import numpy as np
    from PIL import Image, ImageOps

    out = U_ASSETS_ROOT / "textures"
    out.mkdir(parents=True, exist_ok=True)
    with Image.open(PBR_ROOT / "rocky_terrain_02" / "diffuse.jpg") as image:
        rock = ImageOps.grayscale(image).resize((1024, 1024), Image.Resampling.LANCZOS)
    rock = ImageOps.autocontrast(rock, cutoff=1)
    ImageOps.colorize(rock, "#4c483f", "#c5b6a1").save(out / "rocky_terrain_02.png")

    rng = np.random.default_rng(8632)
    resolution = 2048

    def noise(side):
        coarse = Image.fromarray(rng.standard_normal((side, side), dtype=np.float32))
        return np.asarray(coarse.resize((resolution, resolution), Image.Resampling.BICUBIC))

    broad, medium, detail = (noise(side) for side in (9, 41, 170))
    y = np.linspace(*world_y_range, resolution, dtype=np.float32)[:, None]
    woodland = np.clip((np.abs(y) - 6.5 + 1.3 * medium) / 7, 0, 1)
    tracks = sum(np.exp(-((y - track + 0.16 * broad) / 0.25) ** 2) for track in (-0.78, 0.78))
    grain = rng.standard_normal((resolution, resolution), dtype=np.float32)
    intensity = 9 * broad + 6 * medium + 4 * detail + 3 * grain - 9 * tracks
    soil, forest = np.array([126, 113, 91]), np.array([89, 94, 62])
    colors = soil + (forest - soil) * woodland[..., None] + intensity[..., None]
    Image.fromarray(np.clip(colors, 0, 255).astype(np.uint8)).save(out / "corridor_ground.png")
    return {p.stem: str(p.relative_to(PROJECT_ROOT)) for p in
            (out / "corridor_ground.png", out / "rocky_terrain_02.png")}


def build_default_cross_umwelt_scene(config_yaml: Path = CONFIG_SCENE_YAML) -> UniversalSceneSpec:
    """Build the canonical 100x100 m 4-trap UniversalSceneSpec from YAML config."""
    cfg = yaml.safe_load(config_yaml.read_text(encoding="utf-8"))
    mesh_map = export_universal_meshes()
    textures = _export_corridor_textures(cfg["world"]["y_range_m"])

    materials = {
        "ground_trail": PBRMaterialSpec(
            material_id="ground_trail",
            polyhaven_id="",
            diffuse_rel=textures["corridor_ground"],
            normal_gl_rel="",
            roughness_rel="",
            mjcf_png_rel=textures["corridor_ground"],
            uv_repeat=(1.0, 1.0),
            roughness=0.97,
            base_rgba=(0.35, 0.36, 0.34, 1.0),
            emissivity=0.93,
        ),
        "tall_grass": PBRMaterialSpec(
            material_id="tall_grass",
            polyhaven_id="grass_path_2",
            diffuse_rel="assets/pbr_textures/grass_path_2/diffuse.jpg",
            normal_gl_rel="assets/pbr_textures/grass_path_2/nor_gl.jpg",
            roughness_rel="assets/pbr_textures/grass_path_2/rough.jpg",
            mjcf_png_rel="assets/pbr_textures/_mjcf_png/grass.png",
            uv_repeat=(1.0, 1.0),
            texture_tint=(0.34, 0.63, 0.23),
            base_rgba=(0.24, 0.38, 0.20, 1.0),
            emissivity=0.96,
        ),
        "bare_mud": PBRMaterialSpec(
            material_id="bare_mud",
            polyhaven_id="brown_mud_02",
            diffuse_rel="assets/pbr_textures/brown_mud_02/diffuse.jpg",
            normal_gl_rel="assets/pbr_textures/brown_mud_02/nor_gl.jpg",
            roughness_rel="assets/pbr_textures/brown_mud_02/rough.jpg",
            mjcf_png_rel="assets/pbr_textures/_mjcf_png/mud.png",
            uv_repeat=(1.75, 1.15),
            texture_tint=(0.91, 0.83, 0.70),
            roughness=0.94,
            base_rgba=(0.32, 0.25, 0.19, 1.0),
            emissivity=0.95,
        ),
        "gravel_slope": PBRMaterialSpec(
            material_id="gravel_slope",
            polyhaven_id="rocky_terrain_02",
            diffuse_rel=textures["rocky_terrain_02"],
            normal_gl_rel="assets/pbr_textures/rocky_terrain_02/nor_gl.jpg",
            roughness_rel="assets/pbr_textures/rocky_terrain_02/rough.jpg",
            mjcf_png_rel=textures["rocky_terrain_02"],
            uv_repeat=(1.0, 1.0),
            texture_tint=(0.94, 0.87, 0.78),
            base_rgba=(0.45, 0.43, 0.39, 1.0),
            emissivity=0.92,
        ),
        "boulder_rock": PBRMaterialSpec(
            material_id="boulder_rock",
            polyhaven_id="rocky_terrain_02",
            diffuse_rel="assets/pbr_textures/rocky_terrain_02/diffuse.jpg",
            normal_gl_rel="assets/pbr_textures/rocky_terrain_02/nor_gl.jpg",
            roughness_rel="assets/pbr_textures/rocky_terrain_02/rough.jpg",
            mjcf_png_rel="assets/pbr_textures/_mjcf_png/concrete.png",
            uv_repeat=(2.0, 2.0),
            base_rgba=(0.48, 0.46, 0.44, 1.0),
            emissivity=0.91,
        ),
    }

    for mid, color in {
        "grass_bed": (0.095, 0.15, 0.053, 1.0),
        "forest_bark": (0.24, 0.16, 0.091, 1.0),
        "pine_needles": (0.12, 0.25, 0.105, 1.0),
        "pine_needles_dark": (0.077, 0.18, 0.095, 1.0),
    }.items():
        materials[mid] = PBRMaterialSpec(mid, "", "", "", "", "", base_rgba=color, roughness=0.96)

    traps_cfg = cfg["physical_isomorphism_traps"]
    t1 = traps_cfg["trap_1_vegetation_compliance"]
    t2 = traps_cfg["trap_2_flat_bare_soil_bearing"]
    t3 = traps_cfg["trap_3_slope_granular_looseness"]
    t4 = traps_cfg["trap_4_corridor_runtime_drift"]

    trap_zones = [
        # Trap 1A: Compliant sedge (safe for heavy wheeled / large quadruped)
        TrapZoneSpec(
            zone_id="trap1_zoneA_compliant_sedge",
            trap_group="trap_1_vegetation_compliance",
            oracle_semantic=t1["oracle_semantic"],
            center_xyz=(t1["zone_a_compliant_sedge"]["center_xy_m"][0], t1["zone_a_compliant_sedge"]["center_xy_m"][1], 0.0),
            size_xyz=(t1["patch_size_xy_m"][0], t1["patch_size_xy_m"][1], t1["geometry_height_m"]),
            material_id="tall_grass",
            geometry_type="vegetation_canopy",
            mesh_rel=mesh_map["trap1_vegetation_tuft"],
            surface_mu=t1["zone_a_compliant_sedge"]["surface_mu"],
            bending_stiffness_n_per_m=t1["zone_a_compliant_sedge"]["bending_stiffness_n_per_m"],
            drag_damping_ns_per_m=t1["zone_a_compliant_sedge"]["drag_damping_ns_per_m"],
            thermal_delta_c=t1["zone_a_compliant_sedge"]["thermal_delta_c"],
            canopy_transmittance=t1["zone_a_compliant_sedge"]["canopy_transmittance"],
            is_hazardous_for_heavy_wheeled=False,
            is_hazardous_for_light_rover=True,
            notes=t1["zone_a_compliant_sedge"]["traversability_note"],
        ),
        # Trap 1B: Rigid woody shrub (jams wheeled vehicles)
        TrapZoneSpec(
            zone_id="trap1_zoneB_rigid_shrub",
            trap_group="trap_1_vegetation_compliance",
            oracle_semantic=t1["oracle_semantic"],
            center_xyz=(t1["zone_b_rigid_woody_shrub"]["center_xy_m"][0], t1["zone_b_rigid_woody_shrub"]["center_xy_m"][1], 0.0),
            size_xyz=(t1["patch_size_xy_m"][0], t1["patch_size_xy_m"][1], t1["geometry_height_m"]),
            material_id="tall_grass",
            geometry_type="vegetation_canopy",
            mesh_rel=mesh_map["trap1_vegetation_tuft"],
            surface_mu=t1["zone_b_rigid_woody_shrub"]["surface_mu"],
            bending_stiffness_n_per_m=t1["zone_b_rigid_woody_shrub"]["bending_stiffness_n_per_m"],
            drag_damping_ns_per_m=t1["zone_b_rigid_woody_shrub"]["drag_damping_ns_per_m"],
            thermal_delta_c=t1["zone_b_rigid_woody_shrub"]["thermal_delta_c"],
            canopy_transmittance=t1["zone_b_rigid_woody_shrub"]["canopy_transmittance"],
            is_hazardous_for_heavy_wheeled=True,
            is_hazardous_for_light_rover=True,
            notes=t1["zone_b_rigid_woody_shrub"]["traversability_note"],
        ),
        # Trap 2A: Dry hard soil crust (compact_dry_loam)
        TrapZoneSpec(
            zone_id="trap2_zoneA_dry_crust",
            trap_group="trap_2_flat_bare_soil_bearing",
            oracle_semantic=t2["oracle_semantic"],
            center_xyz=(t2["zone_a_dry_hard_crust"]["center_xy_m"][0], t2["zone_a_dry_hard_crust"]["center_xy_m"][1], 0.0),
            size_xyz=(t2["patch_size_xy_m"][0], t2["patch_size_xy_m"][1], 0.02),
            material_id="bare_mud",
            geometry_type="flat_patch",
            surface_mu=t2["zone_a_dry_hard_crust"]["surface_mu"],
            chrono_soil_profile=t2["zone_a_dry_hard_crust"]["chrono_soil_profile"],
            moisture_fraction=t2["zone_a_dry_hard_crust"]["moisture_fraction"],
            thermal_delta_c=t2["zone_a_dry_hard_crust"]["thermal_delta_c"],
            is_hazardous_for_heavy_wheeled=False,
            is_hazardous_for_light_rover=False,
            notes=t2["zone_a_dry_hard_crust"]["traversability_note"],
        ),
        # Trap 2B: Saturated soft mud (wet_soft_mud_sand, -3.5 C LWIR signature)
        TrapZoneSpec(
            zone_id="trap2_zoneB_saturated_mud",
            trap_group="trap_2_flat_bare_soil_bearing",
            oracle_semantic=t2["oracle_semantic"],
            center_xyz=(t2["zone_b_saturated_soft_mud"]["center_xy_m"][0], t2["zone_b_saturated_soft_mud"]["center_xy_m"][1], 0.0),
            size_xyz=(t2["patch_size_xy_m"][0], t2["patch_size_xy_m"][1], 0.02),
            material_id="bare_mud",
            geometry_type="flat_patch",
            surface_mu=t2["zone_b_saturated_soft_mud"]["surface_mu"],
            chrono_soil_profile=t2["zone_b_saturated_soft_mud"]["chrono_soil_profile"],
            moisture_fraction=t2["zone_b_saturated_soft_mud"]["moisture_fraction"],
            thermal_delta_c=t2["zone_b_saturated_soft_mud"]["thermal_delta_c"],
            is_hazardous_for_heavy_wheeled=True,
            is_hazardous_for_light_rover=False,
            notes=t2["zone_b_saturated_soft_mud"]["traversability_note"],
        ),
        # Trap 3A: Compacted gravel 17.5 deg slope
        TrapZoneSpec(
            zone_id="trap3_zoneA_compacted_gravel",
            trap_group="trap_3_slope_granular_looseness",
            oracle_semantic=t3["oracle_semantic"],
            center_xyz=(t3["zone_a_compacted_gravel"]["center_xy_m"][0], t3["zone_a_compacted_gravel"]["center_xy_m"][1], 0.0),
            size_xyz=(t3["patch_size_xy_m"][0], t3["patch_size_xy_m"][1], 1.01),
            material_id="gravel_slope",
            geometry_type="slope_ramp",
            mesh_rel=mesh_map["trap3_slope_ramp"],
            slope_deg=float(t3["slope_deg"]),
            surface_mu=t3["zone_a_compacted_gravel"]["surface_mu"],
            chrono_soil_profile=t3["zone_a_compacted_gravel"]["chrono_soil_profile"],
            lidar_intensity_mean=t3["zone_a_compacted_gravel"]["lidar_intensity_mean"],
            thermal_delta_c=t3["zone_a_compacted_gravel"]["thermal_delta_c"],
            is_hazardous_for_heavy_wheeled=False,
            is_hazardous_for_light_rover=False,
            notes=t3["zone_a_compacted_gravel"]["traversability_note"],
        ),
        # Trap 3B: Loose scree/sand 17.5 deg slope
        TrapZoneSpec(
            zone_id="trap3_zoneB_loose_scree",
            trap_group="trap_3_slope_granular_looseness",
            oracle_semantic=t3["oracle_semantic"],
            center_xyz=(t3["zone_b_loose_scree_sand"]["center_xy_m"][0], t3["zone_b_loose_scree_sand"]["center_xy_m"][1], 0.0),
            size_xyz=(t3["patch_size_xy_m"][0], t3["patch_size_xy_m"][1], 1.01),
            material_id="gravel_slope",
            geometry_type="slope_ramp",
            mesh_rel=mesh_map["trap3_slope_ramp"],
            slope_deg=float(t3["slope_deg"]),
            surface_mu=t3["zone_b_loose_scree_sand"]["surface_mu"],
            chrono_soil_profile=t3["zone_b_loose_scree_sand"]["chrono_soil_profile"],
            lidar_intensity_mean=t3["zone_b_loose_scree_sand"]["lidar_intensity_mean"],
            thermal_delta_c=t3["zone_b_loose_scree_sand"]["thermal_delta_c"],
            is_hazardous_for_heavy_wheeled=True,
            is_hazardous_for_light_rover=True,
            notes=t3["zone_b_loose_scree_sand"]["traversability_note"],
        ),
        # Trap 4: Composite corridor with runtime payload / mud-tire / joint-torque drift
        TrapZoneSpec(
            zone_id="trap4_composite_drift_corridor",
            trap_group="trap_4_corridor_runtime_drift",
            oracle_semantic=t4["oracle_semantic"],
            center_xyz=(0.5 * (t4["corridor_x_range_m"][0] + t4["corridor_x_range_m"][1]), 0.0, 0.0),
            size_xyz=(t4["corridor_x_range_m"][1] - t4["corridor_x_range_m"][0], 10.0, 0.02),
            material_id="bare_mud",
            geometry_type="drift_corridor",
            surface_mu=0.52,
            chrono_soil_profile="wet_soft_mud_sand",
            moisture_fraction=0.55,
            thermal_delta_c=-1.8,
            is_hazardous_for_heavy_wheeled=True,
            is_hazardous_for_light_rover=False,
            notes="Triggers runtime payload surge / tire mud decay / front-leg torque derating past x=66m",
        ),
    ]

    static_boulders = []
    for i, (asset_id, xy, yaw, factor) in enumerate((
        ("boulder_01", (6.5, -7.2), 0.4, 0.85),
        ("rock_moss_set_01", (20.5, 7.5), 1.2, 1.0),
        ("rock_moss_set_02", (36.0, -7.8), 2.1, 1.0),
        ("boulder_01", (54.0, 7.6), 2.8, 1.10),
    ), start=1):
        prop = get_env_prop(asset_id)
        scale = prop.recommended_scale * factor
        instance = _make_env_instance(f"boulder_{i:02d}", prop, xy, yaw, scale)
        instance["material_id"] = "boulder_rock"
        instance["collision_radius_m"] = round(0.38 * min(prop.bbox_size_xyz[:2]) * scale, 3)
        static_boulders.append(instance)

    aerial = cfg["aerial_observer"]
    uav_alt = float(aerial["nominal_altitude_m"])
    cameras = [
        CameraSpec(
            camera_id="uav_nadir_rgb",
            role="uav_rgb",
            pos_xyz=(28.0, 0.0, uav_alt),
            lookat_xyz=(28.0, 0.0, 0.0),
            up_xyz=(1.0, 0.0, 0.0),
            resolution_wh=tuple(aerial["rgb_resolution_wh"]),
            hfov_deg=float(aerial["rgb_hfov_deg"]),
            modality="rgb",
        ),
        CameraSpec(
            camera_id="uav_nadir_lwir",
            role="uav_lwir",
            pos_xyz=(28.0, 0.0, uav_alt),
            lookat_xyz=(28.0, 0.0, 0.0),
            up_xyz=(1.0, 0.0, 0.0),
            resolution_wh=tuple(aerial["lwir_resolution_wh"]),
            hfov_deg=float(aerial["lwir_hfov_deg"]),
            modality="lwir_16bit",
        ),
        CameraSpec(
            camera_id="ugv_fpv_rgb",
            role="ugv_fpv_rgb",
            pos_xyz=(2.0, 0.0, 0.65),
            lookat_xyz=(14.0, 0.0, 0.45),
            up_xyz=(0.0, 0.0, 1.0),
            resolution_wh=(640, 480),
            hfov_deg=87.0,
            modality="rgb",
        ),
        CameraSpec(
            camera_id="overview_iso",
            role="overview_iso",
            pos_xyz=(-3.0, -35.0, 29.0),
            lookat_xyz=(29.5, 0.0, 0.8),
            up_xyz=(0.0, 0.0, 1.0),
            resolution_wh=(1280, 720),
            hfov_deg=72.0,
            modality="rgb",
        ),
        CameraSpec(
            camera_id="hero_closeup",
            role="hero_closeup",
            pos_xyz=(-6.0, -2.8, 4.5),
            lookat_xyz=(5.5, 0.6, 0.75),
            up_xyz=(0.0, 0.0, 1.0),
            resolution_wh=(1280, 720),
            hfov_deg=74.0,
        ),
    ]

    ambient_c = float(cfg["world"]["ambient_temp_c"])
    anchors_3d = []
    for idx, z in enumerate(trap_zones):
        rad = 0.5 * min(z.size_xyz[0], z.size_xyz[1])
        anchors_3d.append(
            Anchor3DSpec(
                anchor_id=f"anchor_{idx:02d}_{z.zone_id}",
                zone_id=z.zone_id,
                anchor_xyz=(z.center_xyz[0], z.center_xyz[1], z.center_xyz[2] + 0.5 * z.size_xyz[2]),
                radius_m=round(rad, 3),
                oracle_semantic=z.oracle_semantic,
                latent_class="hazard" if z.is_hazardous_for_heavy_wheeled else "traversable",
                surface_mu=z.surface_mu,
                thermal_temp_c=round(ambient_c + z.thermal_delta_c, 2),
            )
        )

    return UniversalSceneSpec(
        scene_id=cfg["benchmark_id"],
        world_size_xy_m=tuple(cfg["world"]["size_xy_m"]),
        world_x_range_m=tuple(cfg["world"]["x_range_m"]),
        world_y_range_m=tuple(cfg["world"]["y_range_m"]),
        ambient_temp_c=ambient_c,
        sun_azimuth_deg=float(cfg["world"]["sun_azimuth_deg"]),
        sun_elevation_deg=float(cfg["world"]["sun_elevation_deg"]),
        materials=materials,
        trap_zones=trap_zones,
        static_boulders=static_boulders,
        scenery_instances=_forest_instances(),
        vegetation_offsets=_vegetation_offsets(t1["patch_size_xy_m"]),
        robot_visuals=build_robot_visuals_manifest(
            "sc2i_agv_4wd4ws", base_pos_xyz=(0.0, 0.0, 0.0), base_yaw_rad=0.0,
        ),
        cameras=cameras,
        anchors_3d=anchors_3d,
        drift_config=t4,
    )
