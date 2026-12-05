"""Isaac Sim 4.5.0 / Isaac Lab 2.1.0 Grounded Photorealistic OpenUSD Scene & Robot Builder.

Constructs physically grounded, multi-material OpenUSD stages (`realistic_v1`) using
real Poly Haven CC0 2K PBR textures (`Diffuse`, `nor_gl`, `Rough`), real 4K Radiance
HDRI sky domes (`noon_grass_4k.hdr`, `kloofendal_48d_partly_cloudy_4k.hdr`,
`approaching_storm_4k.hdr`), world-metric UV-mapped `UsdGeom.Mesh` geometry, and all
4 real 3D robot embodiments:
  1. 30 x 18 m three-zone facility arena (`outdoor_asphalt_trail`,
     `covered_loading_transition`, `indoor_concrete_bay`) surrounded by a continuous
     outer terrain apron so elevated 3/4 and eye-level views never see an empty void.
     Every physical terrain uses its own distinct, authentic PBR material:
       - Dry outdoor asphalt (`asphalt_02`)
       - Wet reflective cobblestone patch (`cobblestone_floor_05` + wet clearcoat)
       - Soft deformable brown mud/soil pit (`brown_mud_02`, rigid visual stand-in
         for external `DeformableSoilGrid` Chrono SCM wrenches)
       - Muted grass & earth verge (`grass_path_2`)
       - Weathered indoor/transition concrete (`concrete_floor_02`)
       - Corrugated galvanized metal canopy & bay walls (`corrugated_iron`)
       - Textured freight cartons (`cardboard_box_01`) & 3D faceted boulders (`rocky_terrain_02`)
  2. Multi-part industrial SC2I 4WD4WS Omnidirectional AGV (`build_sc2i_agv_usd`):
     anodized aluminum frame, extruded bumpers, battery pack, carbon mast, 32-beam
     LiDAR puck, 77 GHz 4D radar module, stereo camera bar, metallic wheel hubs &
     suspension struts, preserving exact 55.0 kg mass, +-30 mm Z-suspension, and
     `r=0.10 m, w=0.06 m` cylinder wheel parity with MuJoCo `envs/mujoco_assets.py`.
  3. True-to-scale DJI Matrice 350 RTK quadrotor + Zenmuse H30T gimbal pod
     (`build_m350_drone_usd`).
  4. Regime 2B Cross-Engine Spring-Damper calibration panels (`build_physx_calibration_panel`)
     and Regime 3 Ballasted Sliding Tote (`BallastedToteSpec` exact CoM, principal inertia,
     and YAML-contract `base_mu` PhysX friction loaded from `configs/arenas/regimes.yaml`).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import yaml

from envs.physics_regimes import BallastedToteSpec

NAS_USER_ROOT = Path("/mnt/nas/zhiweiw").resolve()
PROJECT_ROOT = (NAS_USER_ROOT / "projects" / "embodied_sim").resolve()
ASSETS_ROOT = (PROJECT_ROOT / "assets").resolve()
PBR_ROOT = ASSETS_ROOT / "pbr_textures"
SKIES_ROOT = ASSETS_ROOT / "skies"
REGIMES_YAML_PATH = (PROJECT_ROOT / "configs" / "arenas" / "regimes.yaml").resolve()


def _load_regime3_tote_base_mu_levels() -> Tuple[float, ...]:
    """Load permitted Regime 3 ballasted tote base friction levels from `configs/arenas/regimes.yaml`."""
    safe_yaml = _enforce_nas_containment(REGIMES_YAML_PATH)
    data = yaml.safe_load(safe_yaml.read_text(encoding="utf-8"))
    levels = data["regime_3_variable_resistance_obstacle"]["base_friction_levels"]
    parsed = tuple(float(v) for v in levels)
    if not parsed:
        raise ValueError(f"Empty regime_3_variable_resistance_obstacle.base_friction_levels in {safe_yaml}")
    return parsed


def _enforce_nas_containment(target_path: Path) -> Path:
    cur = Path(target_path)
    for part in [cur, *cur.parents]:
        if part == NAS_USER_ROOT:
            break
        if part.is_symlink():
            raise ValueError(f"Refusing symlink path component: '{part}'")
    resolved = cur.resolve()
    if resolved != NAS_USER_ROOT and NAS_USER_ROOT not in resolved.parents:
        raise ValueError(
            f"Refusing to write outside '{NAS_USER_ROOT}': resolved target is '{resolved}'."
        )
    return resolved


def _ensure_xform(
    stage,
    path: str,
    translate=(0.0, 0.0, 0.0),
    rotate_xyz_deg=(0.0, 0.0, 0.0),
    scale=(1.0, 1.0, 1.0),
):
    from pxr import Gf, UsdGeom

    xform = UsdGeom.Xform.Define(stage, path)
    xform.ClearXformOpOrder()
    xform.AddTranslateOp().Set(Gf.Vec3d(*[float(v) for v in translate]))
    if any(abs(a) > 1e-6 for a in rotate_xyz_deg):
        xform.AddRotateXYZOp().Set(Gf.Vec3f(*[float(a) for a in rotate_xyz_deg]))
    if any(abs(s - 1.0) > 1e-6 for s in scale):
        xform.AddScaleOp().Set(Gf.Vec3f(*[float(s) for s in scale]))
    return xform


def _rotmat_to_gf_quatf(rot: np.ndarray):
    """Convert right-handed 3x3 rotation matrix `rot` (`det == +1`) to `Gf.Quatf(real, i, j, k)`."""
    from pxr import Gf

    r = np.asarray(rot, dtype=np.float64)
    if np.linalg.det(r) < 0.0:
        r = r.copy()
        r[:, 2] *= -1.0
    tr = float(r[0, 0] + r[1, 1] + r[2, 2])
    if tr > 0.0:
        s = np.sqrt(tr + 1.0) * 2.0
        qw = 0.25 * s
        qx = (r[2, 1] - r[1, 2]) / s
        qy = (r[0, 2] - r[2, 0]) / s
        qz = (r[1, 0] - r[0, 1]) / s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = np.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
        qw = (r[2, 1] - r[1, 2]) / s
        qx = 0.25 * s
        qy = (r[0, 1] + r[1, 0]) / s
        qz = (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = np.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
        qw = (r[0, 2] - r[2, 0]) / s
        qx = (r[0, 1] + r[1, 0]) / s
        qy = 0.25 * s
        qz = (r[1, 2] + r[2, 1]) / s
    else:
        s = np.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
        qw = (r[1, 0] - r[0, 1]) / s
        qx = (r[0, 2] + r[2, 0]) / s
        qy = (r[1, 2] + r[2, 1]) / s
        qz = 0.25 * s
    nrm = float(np.sqrt(qw * qw + qx * qx + qy * qy + qz * qz))
    return Gf.Quatf(float(qw / nrm), Gf.Vec3f(float(qx / nrm), float(qy / nrm), float(qz / nrm)))


def _set_thermal_metadata(mat_prim, temp_c: float) -> None:
    from pxr import Sdf

    t_c = float(temp_c)
    t_norm = float(np.clip((t_c - 16.5) / 22.0, 0.0, 1.0))
    mat_prim.CreateAttribute("embodied:temp_c", Sdf.ValueTypeNames.Float).Set(t_c)
    mat_prim.CreateAttribute("embodied:thermal_norm", Sdf.ValueTypeNames.Float).Set(t_norm)


def create_solid_pbr_material(
    stage,
    mat_path: str,
    base_rgb: Tuple[float, float, float],
    roughness: float = 0.55,
    metallic: float = 0.0,
    clearcoat: float = 0.0,
    clearcoat_roughness: float = 0.10,
    opacity: float = 1.0,
    temp_c: float = 23.0,
    emissive_rgb: Tuple[float, float, float] = (0.0, 0.0, 0.0),
):
    """Create a physically based solid `UsdPreviewSurface` material (for metals, rubber, glass)."""
    from pxr import Gf, Sdf, UsdShade

    mat = UsdShade.Material.Define(stage, mat_path)
    shader = UsdShade.Shader.Define(stage, f"{mat_path}/PreviewSurface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*[float(c) for c in base_rgb]))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))
    shader.CreateInput("clearcoat", Sdf.ValueTypeNames.Float).Set(float(clearcoat))
    shader.CreateInput("clearcoatRoughness", Sdf.ValueTypeNames.Float).Set(float(clearcoat_roughness))
    shader.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(1.5)
    if opacity < 0.999:
        shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(float(opacity))
    if any(abs(c) > 1e-6 for c in emissive_rgb):
        shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(
            Gf.Vec3f(*[float(c) for c in emissive_rgb])
        )
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    _set_thermal_metadata(mat.GetPrim(), temp_c)
    return mat


def create_decoupled_visual_material(
    stage,
    mat_path: str,
    base_rgb: Tuple[float, float, float],
    roughness: float = 0.75,
    metallic: float = 0.0,
    clearcoat: float = 0.0,
    emissive_thermal_norm: float = 0.35,
):
    """Backwards-compatible solid PBR helper (used by `train_isaac_estimator.py`)."""
    temp_c = 16.5 + 22.0 * float(emissive_thermal_norm)
    return create_solid_pbr_material(
        stage,
        mat_path,
        base_rgb=base_rgb,
        roughness=roughness,
        metallic=metallic,
        clearcoat=clearcoat,
        temp_c=temp_c,
    )


def create_textured_pbr_material(
    stage,
    mat_path: str,
    texture_id: str,
    *,
    tint_rgb: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    roughness_scale: float = 1.0,
    roughness_bias: float = 0.0,
    normal_scale: float = 1.0,
    metallic: float = 0.0,
    clearcoat: float = 0.0,
    clearcoat_roughness: float = 0.10,
    temp_c: float = 22.0,
    material_tag: str = "",
):
    """Create a 2K PBR `UsdPreviewSurface` wired to Poly Haven `Diffuse`, `nor_gl`, and `Rough` maps."""
    from pxr import Gf, Sdf, UsdShade

    tex_dir = (PBR_ROOT / texture_id).resolve()
    diffuse_p = tex_dir / "diffuse.jpg"
    normal_p = tex_dir / "nor_gl.jpg"
    rough_p = tex_dir / "rough.jpg"
    for p in (diffuse_p, normal_p, rough_p):
        if not p.is_file() or p.stat().st_size <= 0:
            raise FileNotFoundError(
                f"Missing required PBR texture '{p}'. Run `scripts/fetch_realistic_assets.py` first."
            )

    mat = UsdShade.Material.Define(stage, mat_path)
    pbr = UsdShade.Shader.Define(stage, f"{mat_path}/PreviewSurface")
    pbr.CreateIdAttr("UsdPreviewSurface")
    pbr.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))
    pbr.CreateInput("clearcoat", Sdf.ValueTypeNames.Float).Set(float(clearcoat))
    pbr.CreateInput("clearcoatRoughness", Sdf.ValueTypeNames.Float).Set(float(clearcoat_roughness))
    pbr.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(1.5)

    st_reader = UsdShade.Shader.Define(stage, f"{mat_path}/PrimvarReader_st")
    st_reader.CreateIdAttr("UsdPrimvarReader_float2")
    st_reader.CreateInput("varname", Sdf.ValueTypeNames.String).Set("st")
    st_out = st_reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)

    # 1. Albedo / Diffuse (sRGB)
    diff_tex = UsdShade.Shader.Define(stage, f"{mat_path}/DiffuseTexture")
    diff_tex.CreateIdAttr("UsdUVTexture")
    diff_tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(diffuse_p)))
    diff_tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    diff_tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
    diff_tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
    diff_tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(
        Gf.Vec4f(float(tint_rgb[0]), float(tint_rgb[1]), float(tint_rgb[2]), 1.0)
    )
    diff_tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st_out)
    pbr.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
        diff_tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    )

    # 2. OpenGL Tangent-Space Normal Map (linear, remapped [0, 1] -> [-1, 1])
    ns = float(normal_scale)
    norm_tex = UsdShade.Shader.Define(stage, f"{mat_path}/NormalTexture")
    norm_tex.CreateIdAttr("UsdUVTexture")
    norm_tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(normal_p)))
    norm_tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
    norm_tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
    norm_tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
    norm_tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2.0 * ns, 2.0 * ns, 2.0, 1.0))
    norm_tex.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-ns, -ns, -1.0, 0.0))
    norm_tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st_out)
    pbr.CreateInput("normal", Sdf.ValueTypeNames.Normal3f).ConnectToSource(
        norm_tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    )

    # 3. Roughness Map (linear scalar R channel)
    rs = float(roughness_scale)
    rb = float(roughness_bias)
    rough_tex = UsdShade.Shader.Define(stage, f"{mat_path}/RoughnessTexture")
    rough_tex.CreateIdAttr("UsdUVTexture")
    rough_tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(rough_p)))
    rough_tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
    rough_tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
    rough_tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
    rough_tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(rs, rs, rs, 1.0))
    rough_tex.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(rb, rb, rb, 0.0))
    rough_tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st_out)
    pbr.CreateInput("roughness", Sdf.ValueTypeNames.Float).ConnectToSource(
        rough_tex.CreateOutput("r", Sdf.ValueTypeNames.Float)
    )

    mat.CreateSurfaceOutput().ConnectToSource(pbr.ConnectableAPI(), "surface")
    _set_thermal_metadata(mat.GetPrim(), temp_c)
    mat.GetPrim().CreateAttribute("embodied:pbr_texture_id", Sdf.ValueTypeNames.String).Set(str(texture_id))
    if material_tag:
        mat.GetPrim().CreateAttribute("embodied:terrain_material", Sdf.ValueTypeNames.String).Set(str(material_tag))
    return mat


def create_physx_material(
    stage,
    mat_path: str,
    static_friction: float,
    dynamic_friction: float,
    restitution: float = 0.0,
):
    """Create an independent PhysX friction material."""
    from pxr import UsdPhysics, UsdShade

    mat = UsdShade.Material.Define(stage, mat_path)
    phys_api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    phys_api.CreateStaticFrictionAttr(float(static_friction))
    phys_api.CreateDynamicFrictionAttr(float(dynamic_friction))
    phys_api.CreateRestitutionAttr(float(restitution))
    try:
        from pxr import PhysxSchema

        px_api = PhysxSchema.PhysxMaterialAPI.Apply(mat.GetPrim())
        px_api.CreateFrictionCombineModeAttr("min")
    except Exception:
        from pxr import Sdf

        mat.GetPrim().CreateAttribute("physxMaterial:frictionCombineMode", Sdf.ValueTypeNames.Token).Set("min")
    return mat


def bind_visual_and_physics_materials(prim, visual_mat, physics_mat=None):
    from pxr import UsdShade

    binding_api = UsdShade.MaterialBindingAPI.Apply(prim)
    if visual_mat is not None:
        binding_api.Bind(visual_mat)
    if physics_mat is not None:
        binding_api.Bind(physics_mat, UsdShade.Tokens.weakerThanDescendants, "physics")


def _add_textured_box_mesh(
    stage,
    path: str,
    center_xyz: Tuple[float, float, float],
    size_xyz: Tuple[float, float, float],
    tile_m: float,
    visual_mat,
    physics_mat=None,
    enable_collision: bool = True,
    dynamic_mass_kg: Optional[float] = None,
    rotate_xyz_deg: Tuple[float, float, float] = (0.0, 0.0, 0.0),
):
    """Author a 24-vertex, 6-quad `UsdGeom.Mesh` box with world-scaled `primvars:st` UVs.

    Each face receives exact outward normals and physical-scale UVs (`width / tile_m`,
    `height / tile_m`) so 2K PBR textures tile naturally with zero UV stretching.
    """
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics

    sx, sy, sz = float(size_xyz[0]), float(size_xyz[1]), float(size_xyz[2])
    hx, hy, hz = 0.5 * sx, 0.5 * sy, 0.5 * sz
    tile = max(float(tile_m), 1e-4)

    ux, uy, uz = sx / tile, sy / tile, sz / tile

    # 6 quad faces with CCW winding when viewed from outside
    faces = [
        # +Z top
        (
            [(-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz)],
            (0.0, 0.0, 1.0),
            [(0.0, 0.0), (ux, 0.0), (ux, uy), (0.0, uy)],
        ),
        # -Z bottom
        (
            [(-hx, hy, -hz), (hx, hy, -hz), (hx, -hy, -hz), (-hx, -hy, -hz)],
            (0.0, 0.0, -1.0),
            [(0.0, 0.0), (ux, 0.0), (ux, uy), (0.0, uy)],
        ),
        # +X front
        (
            [(hx, -hy, -hz), (hx, hy, -hz), (hx, hy, hz), (hx, -hy, hz)],
            (1.0, 0.0, 0.0),
            [(0.0, 0.0), (uy, 0.0), (uy, uz), (0.0, uz)],
        ),
        # -X back
        (
            [(-hx, hy, -hz), (-hx, -hy, -hz), (-hx, -hy, hz), (-hx, hy, hz)],
            (-1.0, 0.0, 0.0),
            [(0.0, 0.0), (uy, 0.0), (uy, uz), (0.0, uz)],
        ),
        # +Y left
        (
            [(hx, hy, -hz), (-hx, hy, -hz), (-hx, hy, hz), (hx, hy, hz)],
            (0.0, 1.0, 0.0),
            [(0.0, 0.0), (ux, 0.0), (ux, uz), (0.0, uz)],
        ),
        # -Y right
        (
            [(-hx, -hy, -hz), (hx, -hy, -hz), (hx, -hy, hz), (-hx, -hy, hz)],
            (0.0, -1.0, 0.0),
            [(0.0, 0.0), (ux, 0.0), (ux, uz), (0.0, uz)],
        ),
    ]

    points = []
    normals = []
    uvs = []
    face_vertex_counts = []
    face_vertex_indices = []
    base = 0
    for verts, nrm, face_uvs in faces:
        for v in verts:
            points.append(Gf.Vec3f(*v))
            normals.append(Gf.Vec3f(*nrm))
        for uv in face_uvs:
            uvs.append(Gf.Vec2f(*uv))
        face_vertex_counts.append(4)
        face_vertex_indices.extend([base, base + 1, base + 2, base + 3])
        base += 4

    def _populate_mesh(mesh_path: str, local_translate, local_rot):
        mesh = UsdGeom.Mesh.Define(stage, mesh_path)
        mesh.CreatePointsAttr(points)
        mesh.CreateFaceVertexCountsAttr(face_vertex_counts)
        mesh.CreateFaceVertexIndicesAttr(face_vertex_indices)
        mesh.CreateNormalsAttr(normals)
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        mesh.CreateExtentAttr([Gf.Vec3f(-hx, -hy, -hz), Gf.Vec3f(hx, hy, hz)])

        st_pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
            "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex
        )
        st_pv.Set(uvs)

        mesh.ClearXformOpOrder()
        if any(abs(v) > 1e-9 for v in local_translate):
            mesh.AddTranslateOp().Set(Gf.Vec3d(*[float(v) for v in local_translate]))
        if any(abs(a) > 1e-6 for a in local_rot):
            mesh.AddRotateXYZOp().Set(Gf.Vec3f(*[float(a) for a in local_rot]))

        prim = mesh.GetPrim()
        if enable_collision:
            UsdPhysics.CollisionAPI.Apply(prim)
            mc = UsdPhysics.MeshCollisionAPI.Apply(prim)
            mc.CreateApproximationAttr("boundingCube")
        if visual_mat is not None or physics_mat is not None:
            bind_visual_and_physics_materials(prim, visual_mat, physics_mat)
        return mesh

    if dynamic_mass_kg is not None:
        rb_xf = _ensure_xform(stage, path, translate=center_xyz, rotate_xyz_deg=rotate_xyz_deg)
        rb_prim = rb_xf.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(rb_prim)
        mass_api = UsdPhysics.MassAPI.Apply(rb_prim)
        mass_api.CreateMassAttr(float(dynamic_mass_kg))
        _populate_mesh(f"{path}/collider", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        return rb_xf

    return _populate_mesh(path, center_xyz, rotate_xyz_deg)


def _add_box_prim(
    stage,
    path: str,
    center_xyz: Tuple[float, float, float],
    size_xyz: Tuple[float, float, float],
    visual_mat=None,
    physics_mat=None,
    enable_collision: bool = True,
    dynamic_mass_kg: Optional[float] = None,
    rotate_xyz_deg: Tuple[float, float, float] = (0.0, 0.0, 0.0),
):
    """Create a solid-shaded box prim (used for robot sub-parts, calibration plates, and training ground)."""
    from pxr import Gf, UsdGeom, UsdPhysics

    if dynamic_mass_kg is not None:
        rb_xf = _ensure_xform(stage, path, translate=center_xyz, rotate_xyz_deg=rotate_xyz_deg)
        rb_prim = rb_xf.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(rb_prim)
        mass_api = UsdPhysics.MassAPI.Apply(rb_prim)
        mass_api.CreateMassAttr(float(dynamic_mass_kg))
        cube = UsdGeom.Cube.Define(stage, f"{path}/collider")
        cube.CreateSizeAttr(1.0)
        cube.ClearXformOpOrder()
        cube.AddScaleOp().Set(Gf.Vec3f(*[float(v) for v in size_xyz]))
        cprim = cube.GetPrim()
        if enable_collision:
            UsdPhysics.CollisionAPI.Apply(cprim)
        if visual_mat is not None or physics_mat is not None:
            bind_visual_and_physics_materials(cprim, visual_mat, physics_mat)
        return rb_xf

    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    cube.ClearXformOpOrder()
    cube.AddTranslateOp().Set(Gf.Vec3d(*[float(v) for v in center_xyz]))
    if any(abs(a) > 1e-6 for a in rotate_xyz_deg):
        cube.AddRotateXYZOp().Set(Gf.Vec3f(*[float(a) for a in rotate_xyz_deg]))
    cube.AddScaleOp().Set(Gf.Vec3f(*[float(v) for v in size_xyz]))
    prim = cube.GetPrim()
    if enable_collision:
        UsdPhysics.CollisionAPI.Apply(prim)
    if visual_mat is not None or physics_mat is not None:
        bind_visual_and_physics_materials(prim, visual_mat, physics_mat)
    return cube


def _add_cylinder_prim(
    stage,
    path: str,
    center_xyz: Tuple[float, float, float],
    radius: float,
    height: float,
    axis: str = "Z",
    visual_mat=None,
    physics_mat=None,
    enable_collision: bool = False,
    rotate_xyz_deg: Tuple[float, float, float] = (0.0, 0.0, 0.0),
):
    from pxr import Gf, UsdGeom, UsdPhysics

    cyl = UsdGeom.Cylinder.Define(stage, path)
    cyl.CreateRadiusAttr(float(radius))
    cyl.CreateHeightAttr(float(height))
    cyl.CreateAxisAttr(axis)
    cyl.ClearXformOpOrder()
    cyl.AddTranslateOp().Set(Gf.Vec3d(*[float(v) for v in center_xyz]))
    if any(abs(a) > 1e-6 for a in rotate_xyz_deg):
        cyl.AddRotateXYZOp().Set(Gf.Vec3f(*[float(a) for a in rotate_xyz_deg]))
    prim = cyl.GetPrim()
    if enable_collision:
        UsdPhysics.CollisionAPI.Apply(prim)
    if visual_mat is not None or physics_mat is not None:
        bind_visual_and_physics_materials(prim, visual_mat, physics_mat)
    return cyl


def _add_faceted_rock_mesh(
    stage,
    path: str,
    ground_xy: Tuple[float, float],
    radii_xyz: Tuple[float, float, float],
    visual_mat,
    physics_mat=None,
    *,
    seed: int = 42,
    enable_collision: bool = True,
    ground_z: float = 0.0,
):
    """Build a natural 3D faceted boulder `UsdGeom.Mesh` resting flush on `ground_z`."""
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics

    phi = (1.0 + math.sqrt(5.0)) * 0.5
    verts: List[np.ndarray] = [
        np.array([x, y, z], dtype=np.float64)
        for x, y, z in (
            (-1, phi, 0), (1, phi, 0), (-1, -phi, 0), (1, -phi, 0),
            (0, -1, phi), (0, 1, phi), (0, -1, -phi), (0, 1, -phi),
            (phi, 0, -1), (phi, 0, 1), (-phi, 0, -1), (-phi, 0, 1),
        )
    ]
    verts = [v / np.linalg.norm(v) for v in verts]
    tris = [
        (0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
        (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
        (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
        (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1),
    ]

    # Subdivide once (80 faceted triangles) for organic rock angularity
    mid_cache: Dict[Tuple[int, int], int] = {}

    def _midpoint(i1: int, i2: int) -> int:
        key = (i1, i2) if i1 < i2 else (i2, i1)
        if key in mid_cache:
            return mid_cache[key]
        m = verts[i1] + verts[i2]
        m /= np.linalg.norm(m)
        idx = len(verts)
        verts.append(m)
        mid_cache[key] = idx
        return idx

    sub_tris = []
    for a, b, c in tris:
        ab = _midpoint(a, b)
        bc = _midpoint(b, c)
        ca = _midpoint(c, a)
        sub_tris.extend([(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)])

    rng = np.random.default_rng(seed)
    # Generate 7 random fracture planes for realistic angular rock facets
    plane_dirs = rng.normal(0.0, 1.0, size=(7, 3))
    plane_dirs /= np.linalg.norm(plane_dirs, axis=1, keepdims=True)
    plane_amp = rng.uniform(0.06, 0.14, size=7)
    rx, ry, rz = float(radii_xyz[0]), float(radii_xyz[1]), float(radii_xyz[2])

    displaced = []
    for v in verts:
        disp = 1.0 + float(rng.uniform(-0.07, 0.07))
        for d_vec, amp in zip(plane_dirs, plane_amp):
            proj = float(np.dot(v, d_vec))
            if proj > 0.35:
                disp -= amp * (proj - 0.35)
        p = np.array([v[0] * rx * disp, v[1] * ry * disp, v[2] * rz * disp], dtype=np.float64)
        # Flatten bottom slightly so rock seats naturally on the ground
        if p[2] < -0.55 * rz:
            p[2] = -0.55 * rz + 0.15 * (p[2] + 0.55 * rz)
        displaced.append(p)

    arr = np.asarray(displaced, dtype=np.float64)
    min_z = float(np.min(arr[:, 2]))
    arr[:, 2] -= min_z  # local z=0 is exact bottom of boulder

    # Per-face vertices with crisp faceted normals & distortion-free planar face-basis UVs
    points = []
    normals = []
    uvs = []
    counts = []
    indices = []
    rock_tile_m = 0.55
    base = 0
    for a, b, c in sub_tris:
        pa, pb, pc = arr[a], arr[b], arr[c]
        n = np.cross(pb - pa, pc - pa)
        n_norm = float(np.linalg.norm(n))
        n = n / n_norm if n_norm > 1e-9 else np.array([0.0, 0.0, 1.0])
        ref_up = np.array([0.0, 0.0, 1.0]) if abs(float(n[2])) < 0.9 else np.array([1.0, 0.0, 0.0])
        t_u = np.cross(ref_up, n)
        t_u /= max(float(np.linalg.norm(t_u)), 1e-9)
        t_v = np.cross(n, t_u)
        t_v /= max(float(np.linalg.norm(t_v)), 1e-9)
        for pt in (pa, pb, pc):
            points.append(Gf.Vec3f(float(pt[0]), float(pt[1]), float(pt[2])))
            normals.append(Gf.Vec3f(float(n[0]), float(n[1]), float(n[2])))
            u = float(np.dot(pt, t_u)) / rock_tile_m
            v_uv = float(np.dot(pt, t_v)) / rock_tile_m
            uvs.append(Gf.Vec2f(u, v_uv))
        counts.append(3)
        indices.extend([base, base + 1, base + 2])
        base += 3

    pmin = np.min(arr, axis=0)
    pmax = np.max(arr, axis=0)

    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr(counts)
    mesh.CreateFaceVertexIndicesAttr(indices)
    mesh.CreateNormalsAttr(normals)
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateExtentAttr([
        Gf.Vec3f(float(pmin[0]), float(pmin[1]), float(pmin[2])),
        Gf.Vec3f(float(pmax[0]), float(pmax[1]), float(pmax[2])),
    ])
    st_pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex
    )
    st_pv.Set(uvs)
    mesh.ClearXformOpOrder()
    mesh.AddTranslateOp().Set(Gf.Vec3d(float(ground_xy[0]), float(ground_xy[1]), float(ground_z)))

    prim = mesh.GetPrim()
    if enable_collision:
        UsdPhysics.CollisionAPI.Apply(prim)
        mc = UsdPhysics.MeshCollisionAPI.Apply(prim)
        mc.CreateApproximationAttr("convexHull")
    if visual_mat is not None or physics_mat is not None:
        bind_visual_and_physics_materials(prim, visual_mat, physics_mat)
    return mesh


def _add_autumn_leaf_mesh(
    stage,
    path: str,
    pos_xyz: Tuple[float, float, float],
    visual_mat,
    *,
    length_m: float = 0.13,
    width_m: float = 0.085,
    yaw_deg: float = 0.0,
):
    """Build a subtle curled autumn leaf mesh (double-sided) resting naturally on terrain."""
    from pxr import Gf, UsdGeom

    hl = 0.5 * float(length_m)
    hw = 0.5 * float(width_m)
    curl = 0.008
    pts = [
        Gf.Vec3f(-hl, 0.0, curl),
        Gf.Vec3f(-0.15 * hl, -hw, 0.002),
        Gf.Vec3f(0.35 * hl, -0.70 * hw, 0.005),
        Gf.Vec3f(hl, 0.0, curl * 1.3),
        Gf.Vec3f(0.35 * hl, 0.70 * hw, 0.005),
        Gf.Vec3f(-0.15 * hl, hw, 0.002),
        Gf.Vec3f(0.0, 0.0, 0.0),
    ]
    tris = [
        (6, 0, 1), (6, 1, 2), (6, 2, 3),
        (6, 3, 4), (6, 4, 5), (6, 5, 0),
    ]
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(pts)
    mesh.CreateFaceVertexCountsAttr([3] * len(tris))
    mesh.CreateFaceVertexIndicesAttr([i for t in tris for i in t])
    mesh.CreateDoubleSidedAttr(True)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateExtentAttr([Gf.Vec3f(-hl, -hw, 0.0), Gf.Vec3f(hl, hw, curl * 1.4)])
    mesh.ClearXformOpOrder()
    mesh.AddTranslateOp().Set(Gf.Vec3d(*[float(v) for v in pos_xyz]))
    if abs(yaw_deg) > 1e-4:
        mesh.AddRotateXYZOp().Set(Gf.Vec3f(0.0, 0.0, float(yaw_deg)))
    bind_visual_and_physics_materials(mesh.GetPrim(), visual_mat, None)
    return mesh


def _add_ballasted_tote_prim(
    stage,
    path: str,
    center_xyz: Tuple[float, float, float],
    tote_spec: BallastedToteSpec,
    visual_mat,
    physics_mat,
):
    """Create an unscaled dynamic `SlidingTote_R3` rigid body authored with exact
    `BallastedToteSpec` composite CoM offset, principal inertia, dedicated sliding friction,
    and textured industrial crate mesh."""
    from pxr import Gf, Sdf, UsdPhysics

    rb_xf = _ensure_xform(stage, path, translate=center_xyz)
    rb_prim = rb_xf.GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(rb_prim)
    mass_api = UsdPhysics.MassAPI.Apply(rb_prim)
    mass_api.CreateMassAttr(float(tote_spec.mass_kg))
    cx_com, cy_com, cz_com = tote_spec.com_offset_xyz()
    mass_api.CreateCenterOfMassAttr(Gf.Vec3f(float(cx_com), float(cy_com), float(cz_com)))

    ixx, iyy, izz, ixy, ixz, iyz = tote_spec.fullinertia_about_com()
    inertia_mat = np.array(
        [
            [ixx, ixy, ixz],
            [ixy, iyy, iyz],
            [ixz, iyz, izz],
        ],
        dtype=np.float64,
    )
    eigvals, eigvecs = np.linalg.eigh(inertia_mat)
    eigvals = np.maximum(eigvals, 1e-5)
    mass_api.CreateDiagonalInertiaAttr(Gf.Vec3f(float(eigvals[0]), float(eigvals[1]), float(eigvals[2])))
    mass_api.CreatePrincipalAxesAttr(_rotmat_to_gf_quatf(eigvecs))

    rb_prim.CreateAttribute("embodied:lateral_com_offset_m", Sdf.ValueTypeNames.Float).Set(
        float(tote_spec.lateral_com_offset_m)
    )
    rb_prim.CreateAttribute("embodied:base_mu", Sdf.ValueTypeNames.Float).Set(float(tote_spec.base_mu))

    _add_textured_box_mesh(
        stage,
        f"{path}/tote_geom",
        center_xyz=(0.0, 0.0, 0.0),
        size_xyz=tote_spec.size_xyz_m,
        tile_m=0.55,
        visual_mat=visual_mat,
        physics_mat=physics_mat,
        enable_collision=True,
    )
    return rb_xf


def configure_hdri_and_weather_lighting(
    stage,
    root_path: str = "/World/Arena",
    weather_mode: str = "clear",
) -> Dict[str, str]:
    """Bind real 4K Radiance HDRI `UsdLux.DomeLight`, natural directional sun, and RTX atmosphere."""
    from pxr import Gf, Sdf, UsdLux

    mode = str(weather_mode).lower().strip()
    if mode in ("rain", "rain_wet", "wet"):
        hdr_name = "kloofendal_48d_partly_cloudy_4k.hdr"
        dome_intensity = 0.85
        sun_intensity = 520.0
        sun_color = (0.88, 0.92, 0.98)
        sun_angle = 8.0
        sun_rot = (-44.0, 22.0, 12.0)
        fog_enabled = True
        fog_density = 0.012
        fog_color = [0.60, 0.64, 0.70]
    elif mode in ("fog", "dense_fog", "storm", "mist"):
        hdr_name = "approaching_storm_4k.hdr"
        dome_intensity = 0.78
        sun_intensity = 340.0
        sun_color = (0.84, 0.87, 0.91)
        sun_angle = 12.0
        sun_rot = (-38.0, 18.0, 15.0)
        fog_enabled = True
        fog_density = 0.028
        fog_color = [0.66, 0.70, 0.74]
    else:
        hdr_name = "noon_grass_4k.hdr"
        dome_intensity = 1.0
        sun_intensity = 2200.0
        sun_color = (1.0, 0.96, 0.90)
        sun_angle = 1.2
        sun_rot = (-50.0, 28.0, 18.0)
        fog_enabled = False
        fog_density = 0.0
        fog_color = [0.74, 0.78, 0.83]

    hdr_path = (SKIES_ROOT / hdr_name).resolve()
    if not hdr_path.is_file() or hdr_path.stat().st_size <= 0:
        raise FileNotFoundError(
            f"Missing 4K HDRI sky '{hdr_path}'. Run `scripts/fetch_realistic_assets.py` first."
        )

    dome = UsdLux.DomeLight.Define(stage, f"{root_path}/SkyDome")
    dome.CreateIntensityAttr(float(dome_intensity))
    dome.CreateExposureAttr(0.0)
    dome.CreateTextureFileAttr(Sdf.AssetPath(str(hdr_path)))
    dome.CreateTextureFormatAttr(UsdLux.Tokens.latlong)
    dome.ClearXformOpOrder()
    dome.AddRotateXYZOp().Set(Gf.Vec3f(0.0, 0.0, 35.0))

    sun = UsdLux.DistantLight.Define(stage, f"{root_path}/SunLight")
    sun.CreateIntensityAttr(float(sun_intensity))
    sun.CreateColorAttr(Gf.Vec3f(*sun_color))
    sun.CreateAngleAttr(float(sun_angle))
    sun.ClearXformOpOrder()
    sun.AddRotateXYZOp().Set(Gf.Vec3f(*sun_rot))

    try:
        import carb

        settings = carb.settings.get_settings()
        settings.set("/rtx/fog/enabled", bool(fog_enabled))
        if fog_enabled:
            settings.set("/rtx/fog/fogDistanceDensity", float(fog_density))
            settings.set("/rtx/fog/fogColor", fog_color)
            settings.set("/rtx/fog/fogStartDist", 3.5)
            settings.set("/rtx/fog/fogEndDist", 48.0)
            settings.set("/rtx/fog/fogHeightDensity", 0.015)
            settings.set("/rtx/fog/fogHeightFalloff", 0.12)
    except Exception:
        pass

    return {"weather_mode": mode, "sky_hdr": str(hdr_path)}


def _build_utility_tugger_cart(
    stage,
    path: str,
    pos_xy: Tuple[float, float],
    yaw_deg: float,
    mat_steel,
    mat_paint,
    mat_rubber,
    mat_metal_light,
    pmat_rigid,
):
    """Build a grounded, multi-part industrial utility tow tugger cart (wheels flush on z=0)."""
    root_xf = _ensure_xform(stage, path, translate=(pos_xy[0], pos_xy[1], 0.0), rotate_xyz_deg=(0.0, 0.0, yaw_deg))
    # Lower steel frame & rear cargo deck
    _add_box_prim(stage, f"{path}/frame", (0.0, 0.0, 0.24), (1.30, 0.78, 0.14), mat_steel, pmat_rigid)
    _add_box_prim(stage, f"{path}/front_cowl", (0.40, 0.0, 0.56), (0.48, 0.74, 0.52), mat_paint, pmat_rigid)
    _add_box_prim(stage, f"{path}/deck_bed", (-0.24, 0.0, 0.36), (0.76, 0.74, 0.10), mat_steel, enable_collision=False)
    _add_box_prim(stage, f"{path}/handle_bar", (0.20, 0.0, 0.96), (0.04, 0.58, 0.04), mat_metal_light, enable_collision=False)
    _add_cylinder_prim(stage, f"{path}/steering_col", (0.24, 0.0, 0.86), 0.022, 0.24, "Z", mat_steel)
    # 4 rubber tires touching z=0 (r=0.14 m -> center z=0.14 m)
    for tag, wx, wy in (("fl", 0.44, 0.38), ("fr", 0.44, -0.38), ("rl", -0.44, 0.38), ("rr", -0.44, -0.38)):
        _add_cylinder_prim(stage, f"{path}/wheel_{tag}", (wx, wy, 0.14), 0.14, 0.075, "Y", mat_rubber)
        _add_cylinder_prim(stage, f"{path}/hub_{tag}", (wx, wy, 0.14), 0.068, 0.082, "Y", mat_metal_light)
    return root_xf


def build_modular_arena_30x18(
    stage,
    root_path: str = "/World/Arena",
    patch_mu_query: float = 0.25,
    patch_mu_probe: float = 0.25,
    tote_mass_kg: float = 8.0,
    tote_lateral_com_m: float = 0.05,
    tote_base_mu: Optional[float] = None,
    weather_mode: str = "clear",
) -> Dict[str, object]:
    """Build the realistic 30 x 18 m three-zone facility arena with distinct 2K PBR terrains."""
    from pxr import Sdf, UsdGeom

    permitted_tote_mus = _load_regime3_tote_base_mu_levels()
    if tote_base_mu is None:
        tote_base_mu = float(permitted_tote_mus[0])
    else:
        tote_base_mu = float(tote_base_mu)
        if not any(abs(tote_base_mu - allowed) < 1e-6 for allowed in permitted_tote_mus):
            raise ValueError(
                f"tote_base_mu={tote_base_mu} violates configs/arenas/regimes.yaml permitted levels {permitted_tote_mus}."
            )

    _ensure_xform(stage, root_path)
    lighting_info = configure_hdri_and_weather_lighting(stage, root_path=root_path, weather_mode=weather_mode)

    is_rain = str(weather_mode).lower().strip() in ("rain", "rain_wet", "wet")

    mats_root = f"{root_path}/Materials"
    UsdGeom.Scope.Define(stage, mats_root)

    # Distinct, realistic 2K PBR terrain materials (zero visual metamerism)
    mat_asphalt = create_textured_pbr_material(
        stage,
        f"{mats_root}/OutdoorAsphalt",
        "asphalt_02",
        tint_rgb=(0.76, 0.77, 0.79) if is_rain else (0.94, 0.94, 0.94),
        roughness_scale=0.52 if is_rain else 0.96,
        roughness_bias=0.06 if is_rain else 0.04,
        clearcoat=0.55 if is_rain else 0.0,
        clearcoat_roughness=0.14 if is_rain else 0.25,
        temp_c=20.0 if is_rain else 24.0,
        material_tag="dry_asphalt",
    )
    mat_wet_stone = create_textured_pbr_material(
        stage,
        f"{mats_root}/WetReflectiveCobblestone",
        "cobblestone_floor_05",
        tint_rgb=(0.56, 0.59, 0.64) if is_rain else (0.64, 0.67, 0.71),
        roughness_scale=0.28 if is_rain else 0.34,
        roughness_bias=0.04 if is_rain else 0.06,
        clearcoat=0.88 if is_rain else 0.75,
        clearcoat_roughness=0.08 if is_rain else 0.11,
        temp_c=16.8 if is_rain else 17.2,
        material_tag="wet_stone",
    )
    mat_mud_soil = create_textured_pbr_material(
        stage,
        f"{mats_root}/SoftMudSoil",
        "brown_mud_02",
        tint_rgb=(0.76, 0.72, 0.68) if is_rain else (0.92, 0.89, 0.85),
        roughness_scale=0.65 if is_rain else 0.95,
        roughness_bias=0.08 if is_rain else 0.05,
        clearcoat=0.32 if is_rain else 0.08,
        clearcoat_roughness=0.22,
        temp_c=18.2 if is_rain else 19.0,
        material_tag="mud_soil",
    )
    mat_grass = create_textured_pbr_material(
        stage,
        f"{mats_root}/MutedGrassVerge",
        "grass_path_2",
        tint_rgb=(0.72, 0.76, 0.68) if is_rain else (0.82, 0.85, 0.78),
        roughness_scale=0.92,
        roughness_bias=0.06,
        temp_c=18.8 if is_rain else 20.0,
        material_tag="grass_verge",
    )
    mat_concrete_ext = create_textured_pbr_material(
        stage,
        f"{mats_root}/LoadingDeckConcrete",
        "concrete_floor_02",
        tint_rgb=(0.82, 0.83, 0.84) if is_rain else (0.90, 0.90, 0.88),
        roughness_scale=0.62 if is_rain else 0.88,
        roughness_bias=0.05,
        clearcoat=0.35 if is_rain else 0.0,
        clearcoat_roughness=0.16,
        temp_c=20.5 if is_rain else 22.0,
        material_tag="loading_concrete",
    )
    mat_concrete_indoor = create_textured_pbr_material(
        stage,
        f"{mats_root}/IndoorConcreteBay",
        "concrete_floor_02",
        tint_rgb=(0.98, 0.97, 0.95),
        roughness_scale=0.72,
        roughness_bias=0.04,
        clearcoat=0.12,
        clearcoat_roughness=0.22,
        temp_c=21.5,
        material_tag="indoor_concrete",
    )
    mat_corrugated = create_textured_pbr_material(
        stage,
        f"{mats_root}/CorrugatedSteel",
        "corrugated_iron",
        tint_rgb=(0.80, 0.82, 0.84),
        roughness_scale=0.68,
        roughness_bias=0.08,
        metallic=0.72,
        temp_c=23.5,
        material_tag="corrugated_steel",
    )
    mat_cardboard = create_textured_pbr_material(
        stage,
        f"{mats_root}/ShippingCardboard",
        "cardboard_box_01",
        tint_rgb=(0.94, 0.90, 0.84),
        roughness_scale=0.92,
        roughness_bias=0.04,
        temp_c=22.5,
        material_tag="cardboard",
    )
    mat_rock = create_textured_pbr_material(
        stage,
        f"{mats_root}/NaturalRock",
        "rocky_terrain_02",
        tint_rgb=(0.86, 0.85, 0.83),
        roughness_scale=0.95,
        roughness_bias=0.04,
        temp_c=23.2,
        material_tag="rock",
    )
    mat_steel_dark = create_solid_pbr_material(
        stage, f"{mats_root}/StructuralSteelDark", (0.16, 0.18, 0.20), roughness=0.42, metallic=0.80, temp_c=24.0
    )
    mat_metal_light = create_solid_pbr_material(
        stage, f"{mats_root}/BrushedAluminum", (0.64, 0.66, 0.69), roughness=0.32, metallic=0.85, temp_c=23.0
    )
    mat_tugger_paint = create_solid_pbr_material(
        stage, f"{mats_root}/TuggerIndustrialPaint", (0.58, 0.42, 0.16), roughness=0.38, metallic=0.25, clearcoat=0.30, temp_c=33.5
    )
    mat_rubber = create_solid_pbr_material(
        stage, f"{mats_root}/IndustrialRubber", (0.09, 0.09, 0.10), roughness=0.82, metallic=0.0, temp_c=24.5
    )
    mat_leaf = create_solid_pbr_material(
        stage, f"{mats_root}/MutedAutumnLeaf", (0.34, 0.24, 0.14), roughness=0.78, metallic=0.0, temp_c=21.8
    )

    pmat_rigid = create_physx_material(stage, f"{mats_root}/PhysRigid", 0.80, 0.80, 0.0)
    pmat_query = create_physx_material(stage, f"{mats_root}/PhysQuery", patch_mu_query, patch_mu_query, 0.0)
    pmat_probe = create_physx_material(stage, f"{mats_root}/PhysProbe", patch_mu_probe, patch_mu_probe, 0.0)
    pmat_tote = create_physx_material(stage, f"{mats_root}/PhysSlidingTote", tote_base_mu, tote_base_mu, 0.0)

    # Outer surrounding terrain apron (below z=-0.06 outside arena so cameras never see a floating slab edge)
    _add_textured_box_mesh(
        stage, f"{root_path}/OuterTerrainApron", (15.0, 0.0, -0.14), (72.0, 60.0, 0.10), 4.0, mat_grass, None, enable_collision=False
    )

    # Zone 1: Outdoor Asphalt Trail & Muted Grass Verges [0..10 m] x [-9..9 m]
    _add_textured_box_mesh(
        stage, f"{root_path}/Mod1_OutdoorRoad", (5.0, 0.0, -0.05), (10.0, 12.0, 0.10), 2.8, mat_asphalt, pmat_rigid
    )
    _add_textured_box_mesh(
        stage, f"{root_path}/Mod1_CurbNorth", (5.0, 6.08, 0.03), (10.0, 0.18, 0.08), 1.5, mat_concrete_ext, pmat_rigid
    )
    _add_textured_box_mesh(
        stage, f"{root_path}/Mod1_CurbSouth", (5.0, -6.08, 0.03), (10.0, 0.18, 0.08), 1.5, mat_concrete_ext, pmat_rigid
    )
    _add_textured_box_mesh(
        stage, f"{root_path}/Mod1_VergeNorth", (5.0, 7.6, -0.03), (10.0, 2.9, 0.10), 2.4, mat_grass, pmat_rigid
    )
    _add_textured_box_mesh(
        stage, f"{root_path}/Mod1_VergeSouth", (5.0, -7.6, -0.03), (10.0, 2.9, 0.10), 2.4, mat_grass, pmat_rigid
    )

    # Zone 2: Covered Loading Transition [10..20 m] x [-9..9 m]
    _add_textured_box_mesh(
        stage, f"{root_path}/Mod2_TransitionDeck", (15.0, 0.0, -0.05), (10.0, 18.0, 0.10), 3.0, mat_concrete_ext, pmat_rigid
    )
    _add_textured_box_mesh(
        stage, f"{root_path}/Mod2_CanopyNorthRoof", (15.0, 6.2, 4.20), (10.0, 5.2, 0.14), 2.0, mat_corrugated, None, enable_collision=False
    )
    _add_box_prim(stage, f"{root_path}/Mod2_CanopyFascia", (15.0, 3.60, 4.18), (10.05, 0.12, 0.24), mat_steel_dark, enable_collision=False)
    for idx, (px, py) in enumerate(((10.4, 3.85), (19.6, 3.85), (10.4, 8.55), (19.6, 8.55))):
        _add_box_prim(stage, f"{root_path}/Mod2_CanopyPillar_{idx}", (px, py, 2.08), (0.18, 0.18, 4.16), mat_steel_dark, pmat_rigid)

    # Zone 3: Indoor Concrete Service Bay [20..30 m] x [-9..9 m]
    _add_textured_box_mesh(
        stage, f"{root_path}/Mod3_IndoorFloor", (25.0, 0.0, -0.05), (10.0, 18.0, 0.10), 3.0, mat_concrete_indoor, pmat_rigid
    )
    _add_textured_box_mesh(
        stage, f"{root_path}/Mod3_WallNorth", (25.0, 8.90, 1.90), (10.0, 0.20, 3.80), 2.4, mat_corrugated, pmat_rigid
    )
    _add_textured_box_mesh(
        stage, f"{root_path}/Mod3_WallSouth", (25.0, -8.90, 1.90), (10.0, 0.20, 3.80), 2.4, mat_corrugated, pmat_rigid
    )
    _add_textured_box_mesh(
        stage, f"{root_path}/Mod3_WallEast", (29.90, 0.0, 1.90), (0.20, 17.8, 3.80), 2.4, mat_corrugated, pmat_rigid
    )
    # Concrete lower plinth along bay walls
    _add_textured_box_mesh(
        stage, f"{root_path}/Mod3_DadoNorth", (25.0, 8.76, 0.42), (9.8, 0.10, 0.84), 2.0, mat_concrete_ext, None, enable_collision=False
    )
    _add_textured_box_mesh(
        stage, f"{root_path}/Mod3_DadoSouth", (25.0, -8.76, 0.42), (9.8, 0.10, 0.84), 2.0, mat_concrete_ext, None, enable_collision=False
    )

    # Regime 1: Wet Reflective Cobblestone Surface Patches (visually & physically distinct from asphalt)
    _add_textured_box_mesh(
        stage, f"{root_path}/QueryPatch_R1", (7.0, 0.0, 0.002), (2.0, 2.0, 0.004), 1.1, mat_wet_stone, pmat_query
    )
    _add_textured_box_mesh(
        stage, f"{root_path}/ProbePatch_R1", (7.0, -3.0, 0.002), (2.0, 2.0, 0.004), 1.1, mat_wet_stone, pmat_probe
    )
    _add_textured_box_mesh(
        stage, f"{root_path}/InterveningStrip", (7.0, -1.5, 0.002), (2.0, 1.0, 0.004), 1.1, mat_wet_stone, pmat_query
    )

    # Regime 2: 4x4 m Soft Mud/Soil Pit (rigid visual stand-in for external Chrono SCM wrench grid)
    soil_standin = _add_textured_box_mesh(
        stage, f"{root_path}/ChronoSCMSoilBed_RigidStandIn", (14.0, 0.0, 0.003), (4.0, 4.0, 0.006), 1.5, mat_mud_soil, pmat_rigid
    )
    soil_standin.GetPrim().CreateAttribute("embodied:physics_role", Sdf.ValueTypeNames.String).Set(
        "rigid_visual_stand_in_for_external_chrono_scm_wrench_grid"
    )
    # Recessed dark steel retaining border around the 4x4 m soil pit
    for tag, pos, sz in (
        ("N", (14.0, 2.04, 0.02), (4.16, 0.08, 0.04)),
        ("S", (14.0, -2.04, 0.02), (4.16, 0.08, 0.04)),
        ("W", (11.96, 0.0, 0.02), (0.08, 4.0, 0.04)),
        ("E", (16.04, 0.0, 0.02), (0.08, 4.0, 0.04)),
    ):
        _add_box_prim(stage, f"{root_path}/SoilPitCurb_{tag}", pos, sz, mat_steel_dark, enable_collision=False)

    # Regime 3: Ballasted Sliding Tote (exact BallastedToteSpec CoM, principal inertia & dedicated base_mu)
    tote_spec = BallastedToteSpec(
        mass_kg=float(tote_mass_kg),
        lateral_com_offset_m=float(tote_lateral_com_m),
        base_mu=float(tote_base_mu),
    )
    _add_ballasted_tote_prim(stage, f"{root_path}/SlidingTote_R3", (22.5, 0.0, 0.165), tote_spec, mat_cardboard, pmat_tote)

    # Grounded Industrial Props & NLOS Occluders (leaving central road corridor y in [-1.5, +1.5] open)
    # 1. Palletized Freight Stack (north side of road)
    _add_box_prim(stage, f"{root_path}/NLOS_CargoPalletBase", (5.2, 2.65, 0.07), (1.45, 1.05, 0.14), mat_steel_dark, pmat_rigid)
    _add_textured_box_mesh(
        stage, f"{root_path}/NLOS_CargoStack_A", (5.2, 2.65, 0.69), (1.36, 0.96, 1.10), 0.9, mat_corrugated, pmat_rigid
    )
    _add_textured_box_mesh(
        stage, f"{root_path}/NLOS_CargoStack_TopBox1", (4.92, 2.62, 1.62), (0.72, 0.72, 0.76), 0.65, mat_cardboard, pmat_rigid
    )
    _add_textured_box_mesh(
        stage, f"{root_path}/NLOS_CargoStack_TopBox2", (5.56, 2.70, 1.54), (0.52, 0.64, 0.60), 0.55, mat_cardboard, pmat_rigid,
        rotate_xyz_deg=(0.0, 0.0, 6.0),
    )

    # 2. Stone Planter & Natural Verge Hedge Barrier (south roadside)
    _add_textured_box_mesh(
        stage, f"{root_path}/NLOS_HedgeBarrier", (5.0, -4.75, 0.42), (1.80, 0.78, 0.84), 0.9, mat_rock, pmat_rigid
    )
    _add_textured_box_mesh(
        stage, f"{root_path}/NLOS_HedgeFoliage", (5.0, -4.75, 1.24), (1.68, 0.68, 0.82), 0.75, mat_grass, pmat_rigid
    )

    # 3. Corrugated Industrial Partition Wall at loading zone transition
    _add_textured_box_mesh(
        stage, f"{root_path}/NLOS_LCornerWall", (10.5, 3.45, 1.05), (0.36, 3.10, 2.10), 1.6, mat_corrugated, pmat_rigid
    )
    _add_box_prim(stage, f"{root_path}/NLOS_LCornerCap", (10.5, 3.45, 2.13), (0.42, 3.14, 0.07), mat_steel_dark, enable_collision=False)

    # 4. Realistic Industrial Utility Tugger Cart (positioned off-axis on north loading lane)
    tugger_xf = _build_utility_tugger_cart(
        stage,
        f"{root_path}/DynamicCrossTugger",
        pos_xy=(8.8, 3.25),
        yaw_deg=-102.0,
        mat_steel=mat_steel_dark,
        mat_paint=mat_tugger_paint,
        mat_rubber=mat_rubber,
        mat_metal_light=mat_metal_light,
        pmat_rigid=pmat_rigid,
    )

    # 5. Clutter & Wind Micro-Burst Actors (leaves, textured cardboard carton, 3D faceted boulder)
    clutter_prims: Dict[str, object] = {}
    leaf_specs = [
        (3.55, -0.55, 0.006, 22.0),
        (3.82, -0.22, 0.006, -38.0),
        (4.05, 0.18, 0.006, 65.0),
        (3.70, 0.48, 0.006, 130.0),
    ]
    for idx, (lx, ly, lz, lyaw) in enumerate(leaf_specs):
        clutter_prims[f"dry_leaf_{idx}"] = _add_autumn_leaf_mesh(
            stage, f"{root_path}/Clutter_DryLeaf_{idx}", (lx, ly, lz), mat_leaf, yaw_deg=lyaw
        )

    clutter_prims["light_carton"] = _add_textured_box_mesh(
        stage,
        f"{root_path}/Clutter_LightCarton",
        (4.35, -0.62, 0.12),
        (0.30, 0.24, 0.24),
        0.35,
        mat_cardboard,
        None,
        enable_collision=False,
        rotate_xyz_deg=(0.0, 0.0, 14.0),
    )
    clutter_prims["dense_rock"] = _add_faceted_rock_mesh(
        stage,
        f"{root_path}/Clutter_DenseRock",
        ground_xy=(4.40, 0.58),
        radii_xyz=(0.18, 0.15, 0.13),
        visual_mat=mat_rock,
        physics_mat=pmat_rigid,
        seed=101,
        enable_collision=True,
    )

    # Roadside natural boulders along verges for grounded scale cues
    for idx, (rx, ry, r_xyz, r_seed) in enumerate(
        (
            (2.2, 6.65, (0.32, 0.24, 0.19), 201),
            (7.8, 6.90, (0.28, 0.22, 0.17), 202),
            (3.1, -6.70, (0.34, 0.26, 0.20), 203),
            (8.6, -6.55, (0.25, 0.21, 0.15), 204),
        )
    ):
        _add_faceted_rock_mesh(
            stage,
            f"{root_path}/VergeBoulder_{idx}",
            ground_xy=(rx, ry),
            radii_xyz=r_xyz,
            visual_mat=mat_rock,
            physics_mat=None,
            seed=r_seed,
            enable_collision=False,
            ground_z=0.02,
        )

    return {
        "root_path": root_path,
        "lighting": lighting_info,
        "tugger_prim": tugger_xf.GetPrim(),
        "clutter_prims": clutter_prims,
        "query_patch_path": f"{root_path}/QueryPatch_R1",
        "probe_patch_path": f"{root_path}/ProbePatch_R1",
        "soil_standin_path": f"{root_path}/ChronoSCMSoilBed_RigidStandIn",
        "sliding_tote_path": f"{root_path}/SlidingTote_R3",
        "terrain_zones_xy": {
            "dry_asphalt": (1.5, 4.2, -4.5, 4.5),
            "wet_stone": (6.0, 8.0, -4.0, 1.0),
            "mud_soil": (12.0, 16.0, -2.0, 2.0),
            "grass_verge": (1.0, 9.0, 6.3, 8.8),
            "indoor_concrete": (20.5, 28.5, -5.0, 5.0),
        },
    }


def build_sc2i_agv_usd(
    stage,
    agv_root: str = "/World/SC2I_AGV_1",
    spawn_xyz: Tuple[float, float, float] = (2.0, -0.2, 0.260),
    yaw_deg: float = 0.0,
) -> str:
    """Build realistic multi-part industrial 4WD4WS SC2I AGV (55.0 kg total) in USD/PhysX.

    Preserves exact 1:1 physics parity with MuJoCo `envs/mujoco_assets.py` and
    `scripts/train_isaac_estimator.py`:
      - Chassis 47.0 kg + 4 x (0.2 kg susp + 0.6 kg knuckle + 1.2 kg wheel) = 55.0 kg
      - Z-prismatic suspension (+-30 mm, k=12,000 N/m, c=300 N*s/m)
      - Z-revolute steering (+-90 deg) + Y-revolute wheel drive
      - `r=0.10 m, w=0.06 m` Y-axis cylinder wheel colliders (at z_local=-0.16 m; flush on
        z=0.000 at spawn z=0.260 m).
    """
    from pxr import Gf, UsdGeom, UsdPhysics

    _ensure_xform(stage, agv_root, translate=spawn_xyz, rotate_xyz_deg=(0.0, 0.0, yaw_deg))
    UsdPhysics.ArticulationRootAPI.Apply(stage.GetPrimAtPath(agv_root))

    mat_anodized_dark = create_solid_pbr_material(
        stage, f"{agv_root}/MatAnodizedDark", (0.14, 0.16, 0.19), roughness=0.36, metallic=0.68, temp_c=32.5
    )
    mat_aluminum = create_solid_pbr_material(
        stage, f"{agv_root}/MatExtrudedAlu", (0.54, 0.57, 0.61), roughness=0.30, metallic=0.84, temp_c=27.0
    )
    mat_battery = create_solid_pbr_material(
        stage, f"{agv_root}/MatBatteryPack", (0.19, 0.22, 0.26), roughness=0.44, metallic=0.25, temp_c=36.5
    )
    mat_accent = create_solid_pbr_material(
        stage, f"{agv_root}/MatSafetyTrim", (0.72, 0.44, 0.10), roughness=0.42, metallic=0.15, temp_c=26.0
    )
    mat_carbon = create_solid_pbr_material(
        stage, f"{agv_root}/MatCarbonMast", (0.08, 0.09, 0.10), roughness=0.38, metallic=0.20, temp_c=26.0
    )
    mat_tire = create_solid_pbr_material(
        stage, f"{agv_root}/MatTire", (0.08, 0.08, 0.09), roughness=0.84, metallic=0.0, temp_c=27.5
    )
    mat_optics = create_solid_pbr_material(
        stage, f"{agv_root}/MatOpticalGlass", (0.03, 0.04, 0.06), roughness=0.06, metallic=0.10, clearcoat=0.95, temp_c=34.5
    )
    mat_radar = create_solid_pbr_material(
        stage, f"{agv_root}/MatRadarRadome", (0.18, 0.19, 0.21), roughness=0.48, metallic=0.10, temp_c=35.5
    )
    mat_spring = create_solid_pbr_material(
        stage, f"{agv_root}/MatDamperSpring", (0.58, 0.18, 0.12), roughness=0.36, metallic=0.60, temp_c=29.0
    )

    pmat_tire = create_physx_material(stage, f"{agv_root}/PhysTire", 0.90, 0.90, 0.0)
    pmat_bumper = create_physx_material(stage, f"{agv_root}/PhysBumper", 0.45, 0.45, 0.0)

    # Unscaled chassis RigidBody (47.0 kg)
    chassis_path = f"{agv_root}/chassis"
    chassis_xf = _ensure_xform(stage, chassis_path, translate=(0.0, 0.0, 0.0))
    UsdPhysics.RigidBodyAPI.Apply(chassis_xf.GetPrim())
    ch_mass = UsdPhysics.MassAPI.Apply(chassis_xf.GetPrim())
    ch_mass.CreateMassAttr(47.0)
    ch_mass.CreateCenterOfMassAttr(Gf.Vec3f(0.0, 0.0, 0.04))
    ch_mass.CreateDiagonalInertiaAttr(Gf.Vec3f(1.35, 2.10, 2.65))

    # Primary structural hull & bumper colliders (matching MJCF collision envelope 1:1)
    _add_box_prim(stage, f"{chassis_path}/body_box", (0.0, 0.0, 0.06), (0.72, 0.28, 0.14), mat_anodized_dark, pmat_bumper)
    _add_box_prim(stage, f"{chassis_path}/bumper", (0.468, 0.0, -0.04), (0.040, 0.48, 0.14), mat_aluminum, pmat_bumper)

    # Industrial visual dressing on chassis (non-colliding so kinematics/contacts stay 1:1)
    _add_box_prim(stage, f"{chassis_path}/upper_deck", (0.0, 0.0, 0.145), (0.82, 0.44, 0.032), mat_anodized_dark, enable_collision=False)
    _add_box_prim(stage, f"{chassis_path}/side_rail_l", (0.0, 0.225, 0.135), (0.84, 0.028, 0.042), mat_aluminum, enable_collision=False)
    _add_box_prim(stage, f"{chassis_path}/side_rail_r", (0.0, -0.225, 0.135), (0.84, 0.028, 0.042), mat_aluminum, enable_collision=False)
    _add_box_prim(stage, f"{chassis_path}/rear_bumper", (-0.435, 0.0, -0.02), (0.036, 0.46, 0.08), mat_aluminum, enable_collision=False)
    _add_box_prim(stage, f"{chassis_path}/front_safety_trim", (0.490, 0.0, -0.04), (0.008, 0.42, 0.036), mat_accent, enable_collision=False)
    _add_box_prim(stage, f"{chassis_path}/battery_pack", (-0.16, 0.0, 0.225), (0.34, 0.28, 0.13), mat_battery, enable_collision=False)
    _add_box_prim(stage, f"{chassis_path}/ipc_compute_box", (0.18, 0.0, 0.205), (0.22, 0.24, 0.09), mat_anodized_dark, enable_collision=False)

    # Carbon-fiber sensor mast + mounting plate
    _add_cylinder_prim(stage, f"{chassis_path}/carbon_mast", (0.10, 0.0, 0.34), 0.022, 0.36, "Z", mat_carbon)
    _add_box_prim(stage, f"{chassis_path}/mast_plate", (0.10, 0.0, 0.49), (0.14, 0.14, 0.012), mat_aluminum, enable_collision=False)

    # 32-beam spinning LiDAR puck (base + dark optical lens band + brushed cap)
    _add_cylinder_prim(stage, f"{chassis_path}/lidar_32", (0.10, 0.0, 0.54), 0.054, 0.082, "Z", mat_optics)
    _add_cylinder_prim(stage, f"{chassis_path}/lidar_base", (0.10, 0.0, 0.506), 0.056, 0.018, "Z", mat_anodized_dark)
    _add_cylinder_prim(stage, f"{chassis_path}/lidar_cap", (0.10, 0.0, 0.584), 0.055, 0.012, "Z", mat_aluminum)

    # 77 GHz 4D Imaging Radar module (bracket + radome + aluminum heatsink)
    _add_box_prim(stage, f"{chassis_path}/radar_4d", (0.22, 0.0, 0.31), (0.052, 0.125, 0.072), mat_radar, enable_collision=False)
    _add_box_prim(stage, f"{chassis_path}/radar_heatsink", (0.185, 0.0, 0.31), (0.022, 0.118, 0.068), mat_aluminum, enable_collision=False)

    # Stereo RGB-D camera bar (mounted at z_world ~ 0.65 m)
    _add_box_prim(stage, f"{chassis_path}/stereo_cam_bar", (0.17, 0.0, 0.39), (0.038, 0.165, 0.036), mat_anodized_dark, enable_collision=False)
    _add_cylinder_prim(stage, f"{chassis_path}/stereo_lens_l", (0.191, 0.048, 0.39), 0.011, 0.008, "X", mat_optics)
    _add_cylinder_prim(stage, f"{chassis_path}/stereo_lens_r", (0.191, -0.048, 0.39), 0.011, 0.008, "X", mat_optics)

    hx, hy = 0.325, 0.26
    for tag, cx, cy in (("fl", hx, hy), ("fr", hx, -hy), ("rl", -hx, hy), ("rr", -hx, -hy)):
        susp_path = f"{agv_root}/{tag}_susp_link"
        knuckle_path = f"{agv_root}/{tag}_knuckle"
        wheel_path = f"{agv_root}/{tag}_wheel"

        # Suspension strut housing on chassis above corner
        _add_cylinder_prim(stage, f"{chassis_path}/{tag}_strut_outer", (cx, cy * 0.78, -0.02), 0.020, 0.14, "Z", mat_spring)
        _add_cylinder_prim(stage, f"{chassis_path}/{tag}_strut_rod", (cx, cy * 0.78, -0.09), 0.011, 0.10, "Z", mat_aluminum)

        # Unscaled suspension carrier (0.2 kg) + steering knuckle (0.6 kg) = 0.8 kg unsprung carrier
        susp_xf = _ensure_xform(stage, susp_path, translate=(cx, cy, -0.16))
        UsdPhysics.RigidBodyAPI.Apply(susp_xf.GetPrim())
        smass = UsdPhysics.MassAPI.Apply(susp_xf.GetPrim())
        smass.CreateMassAttr(0.2)
        smass.CreateDiagonalInertiaAttr(Gf.Vec3f(0.001, 0.001, 0.001))

        kn_xf = _ensure_xform(stage, knuckle_path, translate=(cx, cy, -0.16))
        UsdPhysics.RigidBodyAPI.Apply(kn_xf.GetPrim())
        kmass = UsdPhysics.MassAPI.Apply(kn_xf.GetPrim())
        kmass.CreateMassAttr(0.6)
        kmass.CreateDiagonalInertiaAttr(Gf.Vec3f(0.003, 0.003, 0.003))
        _add_box_prim(stage, f"{knuckle_path}/knuckle_yoke", (0.0, 0.0, 0.045), (0.056, 0.088, 0.064), mat_aluminum, enable_collision=False)

        # Exact physics wheel cylinder (`r=0.10 m, h=0.06 m, axis="Y"`) + metallic rim hub visual
        cyl = UsdGeom.Cylinder.Define(stage, wheel_path)
        cyl.CreateRadiusAttr(0.10)
        cyl.CreateHeightAttr(0.06)
        cyl.CreateAxisAttr("Y")
        cyl.ClearXformOpOrder()
        cyl.AddTranslateOp().Set(Gf.Vec3d(cx, cy, -0.16))
        wprim = cyl.GetPrim()
        UsdPhysics.CollisionAPI.Apply(wprim)
        UsdPhysics.RigidBodyAPI.Apply(wprim)
        wmass = UsdPhysics.MassAPI.Apply(wprim)
        wmass.CreateMassAttr(1.2)
        wmass.CreateDiagonalInertiaAttr(Gf.Vec3f(0.007, 0.012, 0.007))
        bind_visual_and_physics_materials(wprim, mat_tire, pmat_tire)

        # Child metallic alloy rim & hub cap (non-colliding, rotates with wheel)
        _add_cylinder_prim(stage, f"{wheel_path}/alloy_rim", (0.0, 0.0, 0.0), 0.058, 0.064, "Y", mat_aluminum)
        _add_cylinder_prim(stage, f"{wheel_path}/center_hub", (0.0, 0.0, 0.0), 0.026, 0.068, "Y", mat_anodized_dark)

        # 1. Z-prismatic vertical wheel suspension (+-30 mm, k=12,000 N/m, c=300 N*s/m)
        pj = UsdPhysics.PrismaticJoint.Define(stage, f"{agv_root}/{tag}_susp_joint")
        pj.CreateAxisAttr("Z")
        pj.CreateBody0Rel().SetTargets([chassis_path])
        pj.CreateBody1Rel().SetTargets([susp_path])
        pj.CreateLocalPos0Attr().Set(Gf.Vec3f(cx, cy, -0.16))
        pj.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        pj.CreateLowerLimitAttr(-0.030)
        pj.CreateUpperLimitAttr(0.030)
        pdrv = UsdPhysics.DriveAPI.Apply(pj.GetPrim(), "linear")
        pdrv.CreateTypeAttr("force")
        pdrv.CreateStiffnessAttr(12000.0)
        pdrv.CreateDampingAttr(300.0)
        pdrv.CreateTargetPositionAttr(0.0)

        # 2. Z-revolute steering servo (+-90 deg)
        sj = UsdPhysics.RevoluteJoint.Define(stage, f"{agv_root}/{tag}_steer_joint")
        sj.CreateAxisAttr("Z")
        sj.CreateBody0Rel().SetTargets([susp_path])
        sj.CreateBody1Rel().SetTargets([knuckle_path])
        sj.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        sj.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        sj.CreateLowerLimitAttr(-90.0)
        sj.CreateUpperLimitAttr(90.0)
        sdrv = UsdPhysics.DriveAPI.Apply(sj.GetPrim(), "angular")
        sdrv.CreateTypeAttr("force")
        sdrv.CreateStiffnessAttr(180.0)
        sdrv.CreateDampingAttr(18.0)

        # 3. Y-revolute wheel drive
        wj = UsdPhysics.RevoluteJoint.Define(stage, f"{agv_root}/{tag}_wheel_joint")
        wj.CreateAxisAttr("Y")
        wj.CreateBody0Rel().SetTargets([knuckle_path])
        wj.CreateBody1Rel().SetTargets([wheel_path])
        wj.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        wj.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        wdrv = UsdPhysics.DriveAPI.Apply(wj.GetPrim(), "angular")
        wdrv.CreateTypeAttr("force")
        wdrv.CreateDampingAttr(12.0)

    return agv_root


def build_m350_drone_usd(
    stage,
    drone_root: str = "/World/DJI_M350_RTK",
    spawn_xyz: Tuple[float, float, float] = (4.8, 0.3, 2.85),
    yaw_deg: float = -22.0,
) -> str:
    """Build a realistic, true-to-scale DJI Matrice 350 RTK industrial quadrotor + Zenmuse H30T gimbal.

    True physical dimensions (`~0.89 m` diagonal wheelbase, `21-inch` / `0.53 m` propellers,
    carbon-fiber airframe, twin TB65 battery packs, dual RTK GNSS mushroom domes, T-shaped
    landing skids, and front-mounted 3-axis Zenmuse H30T optical/LWIR gimbal pod).
    """
    from pxr import Sdf

    root_xf = _ensure_xform(stage, drone_root, translate=spawn_xyz, rotate_xyz_deg=(0.0, 0.0, yaw_deg))
    quad_ref_usd = ASSETS_ROOT / "robots" / "m350" / "quadcopter.usd"
    if quad_ref_usd.is_file():
        root_xf.GetPrim().CreateAttribute("embodied:cached_reference_usd", Sdf.ValueTypeNames.String).Set(
            str(quad_ref_usd)
        )

    mat_carbon = create_solid_pbr_material(
        stage, f"{drone_root}/MatCarbonAirframe", (0.10, 0.11, 0.12), roughness=0.38, metallic=0.22, temp_c=36.0
    )
    mat_body_slate = create_solid_pbr_material(
        stage, f"{drone_root}/MatAvionicsShell", (0.16, 0.17, 0.19), roughness=0.42, metallic=0.28, temp_c=37.5
    )
    mat_alu = create_solid_pbr_material(
        stage, f"{drone_root}/MatCNCAlu", (0.58, 0.60, 0.64), roughness=0.28, metallic=0.86, temp_c=35.0
    )
    mat_rtk_white = create_solid_pbr_material(
        stage, f"{drone_root}/MatRTKDome", (0.82, 0.84, 0.86), roughness=0.35, metallic=0.05, temp_c=27.0
    )
    mat_optics = create_solid_pbr_material(
        stage, f"{drone_root}/MatGimbalOptics", (0.04, 0.05, 0.07), roughness=0.05, metallic=0.15, clearcoat=0.95, temp_c=35.0
    )
    mat_germanium = create_solid_pbr_material(
        stage, f"{drone_root}/MatLWIRGermanium", (0.18, 0.20, 0.26), roughness=0.08, metallic=0.85, temp_c=36.0
    )
    mat_prop_disc = create_solid_pbr_material(
        stage, f"{drone_root}/MatRotorBlurDisc", (0.12, 0.13, 0.15), roughness=0.50, metallic=0.05, opacity=0.20, temp_c=28.0
    )
    mat_nav_red = create_solid_pbr_material(
        stage, f"{drone_root}/MatNavRed", (0.75, 0.12, 0.10), roughness=0.30, emissive_rgb=(0.55, 0.06, 0.04), temp_c=32.0
    )
    mat_nav_green = create_solid_pbr_material(
        stage, f"{drone_root}/MatNavGreen", (0.10, 0.72, 0.18), roughness=0.30, emissive_rgb=(0.04, 0.48, 0.10), temp_c=32.0
    )

    # Central fuselage + rear twin TB65 hot-swap battery packs
    _add_box_prim(stage, f"{drone_root}/fuselage_core", (0.02, 0.0, 0.02), (0.34, 0.22, 0.105), mat_body_slate, enable_collision=False)
    _add_box_prim(stage, f"{drone_root}/fuselage_top_shell", (0.04, 0.0, 0.082), (0.28, 0.17, 0.036), mat_carbon, enable_collision=False)
    _add_box_prim(stage, f"{drone_root}/battery_tb65_l", (-0.17, 0.055, 0.025), (0.15, 0.082, 0.095), mat_carbon, enable_collision=False)
    _add_box_prim(stage, f"{drone_root}/battery_tb65_r", (-0.17, -0.055, 0.025), (0.15, 0.082, 0.095), mat_carbon, enable_collision=False)

    # Dual top RTK GNSS mushroom antennas + center top beacon
    for side, ay in (("l", 0.085), ("r", -0.085)):
        _add_cylinder_prim(stage, f"{drone_root}/rtk_stem_{side}", (-0.06, ay, 0.135), 0.008, 0.075, "Z", mat_carbon)
        _add_cylinder_prim(stage, f"{drone_root}/rtk_dome_{side}", (-0.06, ay, 0.178), 0.036, 0.020, "Z", mat_rtk_white)

    # 4 diagonal carbon-fiber arms (0.89 m diagonal motor-to-motor -> motor at (+-0.315, +-0.315))
    arm_specs = (
        ("fl", 1.0, 1.0, 45.0, mat_nav_green),
        ("fr", 1.0, -1.0, -45.0, mat_nav_red),
        ("rl", -1.0, 1.0, 135.0, mat_nav_red),
        ("rr", -1.0, -1.0, -135.0, mat_nav_red),
    )
    for tag, sx, sy, ang_deg, led_mat in arm_specs:
        mx, my = 0.315 * sx, 0.315 * sy
        _add_cylinder_prim(
            stage,
            f"{drone_root}/arm_{tag}",
            (0.54 * mx, 0.54 * my, 0.055),
            0.015,
            0.36,
            "X",
            mat_carbon,
            rotate_xyz_deg=(0.0, -6.0 * sx, ang_deg),
        )
        # Motor mount + brushless stator bell + LED under-cap
        _add_cylinder_prim(stage, f"{drone_root}/motor_bell_{tag}", (mx, my, 0.082), 0.036, 0.038, "Z", mat_alu)
        _add_cylinder_prim(stage, f"{drone_root}/motor_cap_{tag}", (mx, my, 0.106), 0.022, 0.012, "Z", mat_carbon)
        _add_cylinder_prim(stage, f"{drone_root}/nav_led_{tag}", (mx, my, 0.056), 0.014, 0.012, "Z", led_mat)
        # 21-inch twin-blade carbon propeller + subtle spinning rotor blur disc
        prop_yaw = ang_deg + 24.0
        _add_box_prim(
            stage,
            f"{drone_root}/prop_blade_{tag}",
            (mx, my, 0.108),
            (0.52, 0.034, 0.005),
            mat_carbon,
            enable_collision=False,
            rotate_xyz_deg=(0.0, 0.0, prop_yaw),
        )
        _add_cylinder_prim(stage, f"{drone_root}/rotor_disc_{tag}", (mx, my, 0.108), 0.262, 0.002, "Z", mat_prop_disc)

    # Twin T-shaped carbon landing gear skids
    for side, sy in (("l", 0.18), ("r", -0.18)):
        _add_cylinder_prim(
            stage, f"{drone_root}/leg_strut_{side}", (0.0, sy * 0.78, -0.145), 0.011, 0.28, "Z", mat_carbon,
            rotate_xyz_deg=(15.0 * (1.0 if sy > 0 else -1.0), 0.0, 0.0),
        )
        _add_cylinder_prim(stage, f"{drone_root}/skid_{side}", (0.0, sy, -0.28), 0.011, 0.44, "X", mat_carbon)

    # Front-mounted Zenmuse H30T 3-axis stabilized gimbal camera pod
    _add_cylinder_prim(stage, f"{drone_root}/gimbal_damper", (0.14, 0.0, -0.048), 0.032, 0.036, "Z", mat_alu)
    _add_box_prim(stage, f"{drone_root}/h30t_housing", (0.165, 0.0, -0.115), (0.125, 0.135, 0.110), mat_body_slate, enable_collision=False)
    # Multi-sensor turret lenses: zoom optical, wide optical, Germanium LWIR thermal
    _add_cylinder_prim(stage, f"{drone_root}/h30t_zoom_lens", (0.232, -0.028, -0.110), 0.026, 0.022, "X", mat_optics)
    _add_cylinder_prim(stage, f"{drone_root}/h30t_wide_lens", (0.230, 0.034, -0.092), 0.015, 0.016, "X", mat_optics)
    _add_cylinder_prim(stage, f"{drone_root}/h30t_lwir_lens", (0.231, 0.034, -0.134), 0.019, 0.018, "X", mat_germanium)

    return drone_root


def build_physx_calibration_panel(
    stage,
    panel_root: str = "/World/CalibPanel",
    origin_xyz: Tuple[float, float, float] = (16.5, -3.5, 0.50),
    damping_ns_per_m: float = 3200.0,
    stiffness_n_per_m: float = 80000.0,
    mass_kg: float = 2.0,
    max_travel_m: float = 0.020,
) -> Tuple[str, str]:
    """Build Regime 2B single-DoF vertical prismatic spring-damper panel in USD/PhysX.

    Uses an explicit fixed world anchor (`FixedJoint`) + unscaled `plate` `RigidBody`
    (with child `0.25x0.25x0.02 m` collider) so `UsdPhysics.PrismaticJoint` limits and
    linear spring-damper drives operate in exact unscaled meters (`z_eq = 5.0 mm @ 400 N`).
    """
    from pxr import Gf, UsdPhysics

    _ensure_xform(stage, panel_root, translate=(0.0, 0.0, 0.0))
    mat_panel = create_solid_pbr_material(stage, f"{panel_root}/MatPanel", (0.38, 0.44, 0.50), roughness=0.45, metallic=0.65, temp_c=22.5)
    pmat_panel = create_physx_material(stage, f"{panel_root}/PhysPanel", 0.60, 0.60, 0.0)

    ox, oy, oz = float(origin_xyz[0]), float(origin_xyz[1]), float(origin_xyz[2])
    anchor_path = f"{panel_root}/anchor"
    anchor_xf = _ensure_xform(stage, anchor_path, translate=(ox, oy, oz - 0.01))
    UsdPhysics.RigidBodyAPI.Apply(anchor_xf.GetPrim())
    fj = UsdPhysics.FixedJoint.Define(stage, f"{panel_root}/world_anchor_joint")
    fj.CreateBody1Rel().SetTargets([anchor_path])
    fj.CreateLocalPos0Attr().Set(Gf.Vec3f(ox, oy, oz - 0.01))
    fj.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))

    plate_path = f"{panel_root}/plate"
    plate_xf = _ensure_xform(stage, plate_path, translate=(ox, oy, oz - 0.01))
    UsdPhysics.RigidBodyAPI.Apply(plate_xf.GetPrim())
    pmass = UsdPhysics.MassAPI.Apply(plate_xf.GetPrim())
    pmass.CreateMassAttr(float(mass_kg))
    pmass.CreateDiagonalInertiaAttr(Gf.Vec3f(0.012, 0.012, 0.022))
    _add_box_prim(stage, f"{plate_path}/top_collider", (0.0, 0.0, 0.0), (0.25, 0.25, 0.02), mat_panel, pmat_panel)

    pj = UsdPhysics.PrismaticJoint.Define(stage, f"{panel_root}/z_slide_joint")
    pj.CreateAxisAttr("Z")
    pj.CreateBody0Rel().SetTargets([anchor_path])
    pj.CreateBody1Rel().SetTargets([plate_path])
    pj.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
    pj.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
    pj.CreateLowerLimitAttr(float(-max_travel_m))
    pj.CreateUpperLimitAttr(0.0005)
    drv = UsdPhysics.DriveAPI.Apply(pj.GetPrim(), "linear")
    drv.CreateTypeAttr("force")
    drv.CreateStiffnessAttr(float(stiffness_n_per_m))
    drv.CreateDampingAttr(float(damping_ns_per_m))
    drv.CreateTargetPositionAttr(0.0)
    return plate_path, f"{panel_root}/z_slide_joint"


def export_all_usd_assets(out_dir=None) -> Dict[str, str]:
    """Materialize photorealistic OpenUSD arena (`30x18 m` 3-zone facility),
    industrial 4WD4WS AGV, and DJI M350 RTK stages on disk under `/mnt/nas/zhiweiw/...`."""
    import glob
    import sys

    try:
        from pxr import Usd, UsdGeom
    except ImportError:
        for p in sorted(glob.glob("/mnt/nas/zhiweiw/envs/isaac_sim_4.5.0/exts*/omni.usd.libs*")):
            if p not in sys.path:
                sys.path.insert(0, p)
        try:
            from pxr import Usd, UsdGeom
        except ImportError as exc:
            raise ImportError(
                "OpenUSD `pxr` bindings require Isaac Sim's environment "
                "(invoke via `SKIP_VRAM_CHECK=1 docker/run_isaac.sh "
                "/mnt/nas/zhiweiw/envs/isaac_sim_4.5.0/python.sh envs/isaac_scene_builder.py`)."
            ) from exc

    raw_dir = Path(out_dir) if out_dir is not None else (PROJECT_ROOT / "assets" / "usd")
    usd_dir = _enforce_nas_containment(raw_dir)
    usd_dir.mkdir(parents=True, exist_ok=True)

    arena_path = _enforce_nas_containment(usd_dir / "arena_30x18_modular.usda")
    arena_stage = Usd.Stage.CreateNew(str(arena_path))
    UsdGeom.SetStageUpAxis(arena_stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(arena_stage, 1.0)
    build_modular_arena_30x18(arena_stage)
    build_m350_drone_usd(arena_stage, "/World/DJI_M350_RTK", spawn_xyz=(4.8, 0.3, 2.85))
    build_physx_calibration_panel(
        arena_stage, "/World/CalibPanel_Loam", (16.5, -3.5, 0.50), damping_ns_per_m=3200.0, stiffness_n_per_m=85000.0
    )
    build_physx_calibration_panel(
        arena_stage, "/World/CalibPanel_Mud", (16.5, -2.5, 0.50), damping_ns_per_m=9500.0, stiffness_n_per_m=28000.0
    )
    arena_stage.GetRootLayer().Save()

    agv_path = _enforce_nas_containment(usd_dir / "sc2i_agv_4wd4ws.usda")
    agv_stage = Usd.Stage.CreateNew(str(agv_path))
    UsdGeom.SetStageUpAxis(agv_stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(agv_stage, 1.0)
    build_sc2i_agv_usd(agv_stage)
    agv_stage.GetRootLayer().Save()

    return {"arena_usd": str(arena_path), "agv_usd": str(agv_path)}


if __name__ == "__main__":
    exported = export_all_usd_assets()
    print(f"[OK] Exported OpenUSD assets: {exported}")
