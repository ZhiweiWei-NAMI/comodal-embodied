#!/usr/bin/env python3
"""Blender 3.6/4.x Universal Scene Importer, PBR/Thermal Shader Builder & Multi-Format Exporter.

Consumes the exact `UniversalSceneSpec` JSON produced alongside MuJoCo 3.3.2 MJCF so
MuJoCo, Blender (Cycles), and Isaac Sim 4.5.0 share 1:1 world coordinates,
triangulated `.obj` geometry, Poly Haven 2K PBR textures, calibrated UAV/UGV cameras,
and physically consistent LWIR thermal radiance shading.

Usage (headless on workstation or Google Colab A100+):
    blender -b -P blender/import_u_physreuse_scene.py -- \
        --manifest assets/u_physreuse/scenes/cross_umwelt_offroad_v1.scene.json \
        --export-blend assets/u_physreuse/blender/cross_umwelt_offroad_v1.blend \
        --export-usd assets/u_physreuse/blender/cross_umwelt_offroad_v1.usda \
        --export-glb assets/u_physreuse/blender/cross_umwelt_offroad_v1.glb \
        --render-dir assets/u_physreuse/renders/blender_cycles \
        --samples 64
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import zlib
from pathlib import Path
from typing import Dict
from urllib.parse import quote

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from scene_manifest_schema import (
    hfov_to_focal_length_mm,
    load_scene_manifest,
    lookat_euler_basis,
    resolve_asset_path,
)


NAS_ROOT = Path("/mnt/nas/zhiweiw")
NAS_SCRATCH = NAS_ROOT / "scratch"
MIN_GPU_VRAM_MB = 4096


def _output_path(value):
    path = Path(value).resolve()
    if NAS_ROOT not in path.parents:
        raise ValueError(f"Output path must be inside {NAS_ROOT}: {path}")
    return path


def _usd_path(value):
    if not str(value).lower().endswith(".usda"):
        raise ValueError("--export-usd must end with .usda")
    path = _output_path(value)
    if path.suffix.lower() != ".usda":
        raise ValueError(f"--export-usd must resolve to a .usda path: {path}")
    return path


def _validate_destinations(args):
    for name in ("render_dir", "export_blend", "export_usd", "export_glb", "metrics_json"):
        value = getattr(args, name)
        if value:
            validate = _usd_path if name == "export_usd" else _output_path
            setattr(args, name, str(validate(value)))
    if args.render_dir and not args.metrics_json:
        args.metrics_json = str(_output_path(Path(args.render_dir) / "render_metrics.json"))


def _scratch_directory(path):
    try:
        path = Path(path).resolve()
        if NAS_SCRATCH not in path.parents:
            raise RuntimeError(f"NAS scratch directory resolves outside scratch: {path}")
        path.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise RuntimeError(f"Could not create or validate NAS scratch directory {path}: {exc}") from exc
    return path


def _configure_scratch():
    defaults = dict.fromkeys(("TMPDIR", "TEMP", "TMP"), "downloads")
    defaults.update({
        "XDG_CACHE_HOME": "blender_cache",
        "BLENDER_USER_CACHE": "blender_cache",
        "XDG_CONFIG_HOME": "blender_cache/config",
        "BLENDER_USER_RESOURCES": "blender_cache/verification_user",
        "CUDA_CACHE_PATH": "blender_cache/cuda",
        "OPTIX_CACHE_PATH": "blender_cache/optix",
    })
    for key, default in defaults.items():
        value = os.environ.get(key)
        try:
            path = Path(value).resolve() if value else NAS_SCRATCH / default
        except OSError as exc:
            raise RuntimeError(f"Could not validate NAS scratch directory for {key}: {exc}") from exc
        if NAS_SCRATCH not in path.parents:
            path = NAS_SCRATCH / default
        os.environ[key] = str(_scratch_directory(path))
    return os.environ["TMPDIR"]


def parse_args(argv: list[str]) -> argparse.Namespace:
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    parser = argparse.ArgumentParser(description="Build & render U-PhysReuse universal scene in Blender.")
    parser.add_argument("--manifest", required=True, help="Path to *.scene.json manifest.")
    parser.add_argument("--export-blend", default="", help="Optional output .blend path.")
    parser.add_argument("--export-usd", default="", help="Optional output .usda path (Isaac Sim compatible).")
    parser.add_argument("--export-glb", default="", help="Optional output .glb path.")
    parser.add_argument("--render-dir", default="", help="Optional directory to render RGB + LWIR frames.")
    parser.add_argument("--engine", default="CYCLES", choices=["CYCLES"])
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--device", choices=["auto", "cpu", "gpu", "optix", "cuda"], default="cpu")
    parser.add_argument("--min-gpu-vram-mb", type=int, default=4096)
    parser.add_argument("--cameras", default="", help="Comma-separated camera IDs. Empty renders all cameras.")
    parser.add_argument("--metrics-json", default="", help="Defaults to render_metrics.json in the render directory.")
    parser.add_argument("--use-gpu", action="store_true", help="Enable CUDA/OptiX Cycles GPU rendering if available.")
    parser.add_argument("--hdri-path", default="", help="Optional HDRI sky file.")
    parser.add_argument("--no-lwir-sensor-noise", action="store_true", help="Skip H30T sensor post-processing.")
    args = parser.parse_args(argv)
    if args.samples < 1:
        parser.error("--samples must be positive")
    if args.min_gpu_vram_mb < MIN_GPU_VRAM_MB:
        parser.error(f"--min-gpu-vram-mb must be at least {MIN_GPU_VRAM_MB} MiB")
    try:
        _validate_destinations(args)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
    return args


MESH_PATH_KEYS = (
    "blender_gltf_rel", "gltf_rel", "glb_rel", "blender_mesh_rel",
    "mesh_rel", "obj_rel", "mujoco_obj_rel",
)
PCI_ADDRESS = re.compile(r"(?<![0-9a-f])([0-9a-f]{4,8}):([0-9a-f]{2}):([0-9a-f]{2})(?:\.([0-7]))?(?![0-9a-f])")


def _pci_address(value):
    match = PCI_ADDRESS.search(value.lower())
    if match:
        domain, bus, slot, function = match.groups()
        return int(domain, 16), bus, slot, function or "0"
    return None


def _query_gpus(fields):
    result = subprocess.run(
        ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True, timeout=10,
    )
    return csv.reader(result.stdout.splitlines(), skipinitialspace=True)


def _visible_gpu_indices():
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        return None
    tokens = [token.strip() for token in visible.split(",")]
    uuids = {}
    if any(token.startswith("GPU-") for token in tokens):
        uuids = {uuid.strip(): index.strip() for index, uuid in _query_gpus("index,uuid")}
    indices = set()
    for token in tokens:
        if token.isdecimal():
            indices.add(str(int(token)))
        elif token.startswith("GPU-"):
            matches = [index for uuid, index in uuids.items() if uuid.startswith(token)]
            if len(matches) != 1:
                return set()
            indices.add(matches[0])
        else:
            return set()
    return indices


def _select_gpu(min_vram_mb):
    min_vram_mb = max(MIN_GPU_VRAM_MB, min_vram_mb)
    try:
        visible = _visible_gpu_indices()
        candidates = []
        for index, bus, free, name in _query_gpus("index,pci.bus_id,memory.free,name"):
            index, bus, free = index.strip(), bus.strip(), free.strip()
            if (visible is None or index in visible) and free.isdecimal() and _pci_address(bus):
                candidates.append((int(free), int(index), bus, name.strip()))
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        print(f"[Blender] nvidia-smi query failed. Using CPU: {exc}", file=sys.stderr)
        return None

    best = max(candidates, default=None)
    if best is None or best[0] < min_vram_mb:
        print(f"[Blender] No visible GPU has {min_vram_mb} MiB free. Using CPU.", file=sys.stderr)
        return None

    return best


def _ensure_cpu_niceness():
    current = os.nice(0)
    if current < 10:
        try:
            os.nice(10 - current)
        except OSError:
            # The effective niceness below determines whether CPU rendering is safe.
            pass
    effective = os.nice(0)
    if effective < 10:
        raise RuntimeError(f"CPU render requires niceness >= 10, got {effective}")


def _configure_cycles(bpy, scene, args, requested):
    if args.min_gpu_vram_mb < MIN_GPU_VRAM_MB:
        print(f"--min-gpu-vram-mb must be at least {MIN_GPU_VRAM_MB} MiB", file=sys.stderr)
        raise SystemExit(2)
    cycles = scene.cycles
    cycles.samples = args.samples
    cycles.device = "CPU"
    cycles.use_denoising = True
    cycles.denoiser = "OPENIMAGEDENOISE"
    cycles.use_adaptive_sampling = True
    cycles.adaptive_threshold = 0.02
    cycles.max_bounces = 4
    cycles.diffuse_bounces = 2
    cycles.glossy_bounces = 2
    cycles.transmission_bounces = 2
    cycles.transparent_max_bounces = 16
    if requested == "cpu":
        return "cpu", None

    best = _select_gpu(args.min_gpu_vram_mb)
    if best is None:
        return "cpu", None

    free, index, bus, name = best
    info = {"index": index, "pci_bus_id": bus, "free_vram_mb": free, "name": name}
    prefs = bpy.context.preferences.addons["cycles"].preferences
    backends = ("CUDA",) if requested == "cuda" else ("OPTIX", "CUDA")
    for backend in backends:
        try:
            prefs.compute_device_type = backend
            prefs.get_devices()
        except (RuntimeError, TypeError, ValueError) as exc:
            print(f"[Blender] Cycles {backend} unavailable: {exc}")
            continue
        chosen = None
        for device in prefs.devices:
            device.use = False
            if device.type == backend and _pci_address(device.id) == _pci_address(bus):
                chosen = device
        if chosen is None:
            print(f"[Blender] Cycles {backend} has no device at {bus}.")
            continue
        chosen.use = True
        cycles.device = "GPU"
        if backend == "OPTIX":
            cycles.denoiser = "OPTIX"
        print(f"[Blender] Cycles {backend} on GPU {index} ({name}, {bus}, {free} MiB free).")
        return backend.lower(), info

    print(f"[Blender] GPU {index} could not be enabled in Cycles. Using CPU.")
    return "cpu", info


def _require_finished(result, action):
    if "FINISHED" not in result:
        raise RuntimeError(f"{action} failed: {result}")


def _import_model(bpy, path):
    if path.suffix.lower() in {".gltf", ".glb"}:
        result = bpy.ops.import_scene.gltf(filepath=str(path))
    elif "obj_import" in dir(bpy.ops.wm):
        result = bpy.ops.wm.obj_import(filepath=str(path), forward_axis="Y", up_axis="Z")
    else:
        result = bpy.ops.import_scene.obj(filepath=str(path), axis_forward="Y", axis_up="Z")
    _require_finished(result, f"Import {path}")


def _scale_xyz(scale):
    return (scale,) * 3 if isinstance(scale, (int, float)) else tuple(scale)


def _place_object(obj, entry, dimensions=(1.0, 1.0, 1.0)):
    obj.location = entry.get("pos_xyz", (0.0, 0.0, 0.0))
    if "quat_wxyz" in entry:
        obj.rotation_mode = "QUATERNION"
        obj.rotation_quaternion = entry["quat_wxyz"]
    else:
        obj.rotation_euler = entry.get("euler_xyz_rad", (0.0, 0.0, entry.get("yaw_rad", 0.0)))
    scale_val = entry["scale_xyz"] if entry.get("scale_xyz") is not None else entry.get("scale", 1.0)
    obj.scale = tuple(a * b for a, b in zip(dimensions, _scale_xyz(scale_val)))


def _robot_material(bpy, name, part, pbr_mats):
    material = pbr_mats.get(part.get("material_id"))
    if material is not None:
        return material
    material = bpy.data.materials.new(name)
    rgba = part.get("rgba", (0.4, 0.4, 0.4, 1.0))
    material.diffuse_color = rgba
    material.use_nodes = True
    bsdf = material.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Alpha"].default_value = rgba[3]
    bsdf.inputs["Metallic"].default_value = float(part.get("metallic", 0.0))
    bsdf.inputs["Roughness"].default_value = float(part.get("roughness", 0.50))
    return material


def _capsule_mesh(bpy, name, radius, half_length):
    if half_length == 0:
        bpy.ops.mesh.primitive_uv_sphere_add(radius=radius)
        return bpy.context.object
    segments, hemisphere_steps = 32, 8
    vertices = [(0, 0, -half_length - radius)]
    for center, first_step in ((-half_length, -hemisphere_steps + 1), (half_length, 0)):
        for step in range(first_step, first_step + hemisphere_steps):
            latitude = math.pi * step / (2 * hemisphere_steps)
            ring_radius = radius * math.cos(latitude)
            z = center + radius * math.sin(latitude)
            for segment in range(segments):
                angle = 2 * math.pi * segment / segments
                vertices.append((ring_radius * math.cos(angle), ring_radius * math.sin(angle), z))
    vertices.append((0, 0, half_length + radius))
    faces = []
    last_ring = len(vertices) - 1 - segments
    for i in range(segments):
        j = (i + 1) % segments
        faces.append((0, 1 + j, 1 + i))
        for start in range(1, last_ring, segments):
            faces.append((start + i, start + j, start + segments + j, start + segments + i))
        faces.append((last_ring + i, last_ring + j, len(vertices) - 1))
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices, [], faces)
    for polygon in mesh.polygons:
        polygon.use_smooth = True
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def _staged_texture_name(mat_id, kind, source):
    suffix = source.suffix if kind == "normal_gl" else ".png"
    # Percent encoding preserves uniqueness for IDs containing path separators.
    return f"UPhys_{quote(mat_id, safe='')}_{kind}{suffix}"


def _srgb_to_linear(rgb):
    import numpy as np

    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(rgb):
    import numpy as np

    rgb = np.clip(rgb, 0, 1)
    return np.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * rgb ** (1 / 2.4) - 0.055)


def _stage_texture(bpy, source, destination, kind, mspec):
    import numpy as np

    if kind == "normal_gl":
        shutil.copyfile(source, destination)
        return

    image = bpy.data.images.load(str(source))
    try:
        # Read the stored samples directly so both transfer functions are explicit.
        image.colorspace_settings.name = "Non-Color"
        width, height = image.size
        pixels = np.empty((width * height, 4), dtype=np.float32)
        image.pixels.foreach_get(pixels.ravel())
        rgb = pixels[:, :3]
        if kind == "diffuse":
            linear = _srgb_to_linear(rgb)
            linear *= mspec.get("texture_tint", (1, 1, 1))
            rgb[:] = _linear_to_srgb(linear)
        else:
            to_min = 2.0 * mspec.get("roughness", 0.88) - 1.0
            rgb[:] = np.clip(to_min + (1.0 - to_min) * rgb, 0.0, 1.0)
        staged = bpy.data.images.new(destination.name, width, height, alpha=True, is_data=True)
        try:
            staged.pixels.foreach_set(pixels.ravel())
            staged.filepath_raw = str(destination)
            staged.file_format = "PNG"
            staged.save()
        finally:
            bpy.data.images.remove(staged)
    finally:
        bpy.data.images.remove(image)


def _math_node(nt, operation, a, b):
    node = nt.nodes.new("ShaderNodeMath")
    node.operation = operation
    for socket, value in zip(node.inputs, (a, b)):
        if isinstance(value, (float, int)):
            socket.default_value = value
        else:
            nt.links.new(value, socket)
    return node.outputs[0]


def _noise(nt, vector, scale):
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = scale
    nt.links.new(vector, noise.inputs["Vector"])
    return noise.outputs["Fac"]


def _feather_mask(nt, uv):
    separate = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(uv, separate.inputs[0])
    u, v = separate.outputs["X"], separate.outputs["Y"]
    x = _math_node(nt, "MINIMUM", u, _math_node(nt, "SUBTRACT", 1.0, u))
    y = _math_node(nt, "MINIMUM", v, _math_node(nt, "SUBTRACT", 1.0, v))
    edge = _math_node(nt, "MINIMUM", x, y)
    jitter = _math_node(nt, "SUBTRACT", _noise(nt, uv, 22.0), 0.5)
    distance = _math_node(nt, "ADD", edge, _math_node(nt, "MULTIPLY", jitter, 0.035))
    ramp = nt.nodes.new("ShaderNodeMapRange")
    ramp.interpolation_type = "SMOOTHSTEP"
    ramp.inputs["From Min"].default_value = 0.018
    ramp.inputs["From Max"].default_value = 0.14
    nt.links.new(distance, ramp.inputs["Value"])
    return ramp.outputs["Result"]


def _build_pbr_material(bpy, mat_id: str, mspec: dict, manifest: dict, manifest_path: Path, staged_dir: Path):
    mat = bpy.data.materials.new(name=f"UPhys_PBR_{mat_id}")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    mapping = nt.nodes.new("ShaderNodeMapping")
    uv_rep = mspec.get("uv_repeat", [4.0, 4.0])
    mapping.inputs["Scale"].default_value = (float(uv_rep[0]), float(uv_rep[1]), 1.0)
    nt.links.new(tex_coord.outputs["UV"], mapping.inputs["Vector"])

    bsdf.inputs["Roughness"].default_value = mspec.get("roughness", 0.88)
    bsdf.inputs["Base Color"].default_value = tuple(mspec.get("base_rgba", [0.4, 0.4, 0.4, 1.0]))
    for kind, socket in (("diffuse", "Base Color"), ("roughness", "Roughness"), ("normal_gl", "Normal")):
        rel = mspec.get(f"{kind}_rel")
        if not rel:
            continue
        source = resolve_asset_path(manifest, rel, manifest_path)
        if not source.is_file():
            continue
        destination = staged_dir / _staged_texture_name(mat_id, kind, source)
        _stage_texture(bpy, source, destination, kind, mspec)
        texture = nt.nodes.new("ShaderNodeTexImage")
        texture.label = kind
        texture.image = bpy.data.images.load(str(destination))
        texture.image.colorspace_settings.name = "sRGB" if kind == "diffuse" else "Non-Color"
        nt.links.new(mapping.outputs["Vector"], texture.inputs["Vector"])
        output = texture.outputs["Color"]
        if kind == "normal_gl":
            normal = nt.nodes.new("ShaderNodeNormalMap")
            nt.links.new(output, normal.inputs["Color"])
            output = normal.outputs["Normal"]
        nt.links.new(output, bsdf.inputs[socket])

    return mat


def _tile_texture(pixels, uv, repeat):
    import numpy as np

    height, width, _ = pixels.shape

    def axis(samples, size):
        position = np.remainder(samples, 1.0) * size - 0.5
        lower = np.floor(position).astype(int)
        return lower % size, (lower + 1) % size, (position - lower).astype(np.float32)

    x0, x1, u = axis(uv * repeat[0], width)
    y0, y1, v = axis(uv * repeat[1], height)
    u, v = u[None, :, None], v[:, None, None]
    lower = pixels[y0[:, None], x0] * (1 - u) + pixels[y0[:, None], x1] * u
    upper = pixels[y1[:, None], x0] * (1 - u) + pixels[y1[:, None], x1] * u
    return lower * (1 - v) + upper * v


def _feather_alpha(uv):
    import numpy as np

    # Mirror the value-noise field across both axes and taper jitter at the border.
    edge = np.minimum(uv, uv[::-1])
    distance = np.minimum(edge[:, None], edge)
    grid = np.random.default_rng(42).uniform(-1.0, 1.0, (13, 13))
    position = edge * 22
    index = position.astype(int)
    weight = position - index
    weight = weight * weight * (3 - 2 * weight)
    rows = grid[:, index] * (1 - weight) + grid[:, index + 1] * weight
    noise = rows[index] * (1 - weight[:, None]) + rows[index + 1] * weight[:, None]
    fade = np.clip((distance + 0.018 * noise * np.sin(np.pi * np.minimum(distance / 0.14, 1)))
                   / 0.14, 0, 1)
    return fade * fade * (3 - 2 * fade)


def _build_feathered_material(bpy, mat, mat_id, mspec, staged_dir):
    import numpy as np

    mat = mat.copy()
    mat.name = f"UPhys_PBR_{mat_id}_feathered"
    if hasattr(mat, "blend_method"):
        mat.blend_method = "BLEND"
    nt = mat.node_tree
    mapping = next(node for node in nt.nodes if node.type == "MAPPING")
    bsdf = next(node for node in nt.nodes if node.type == "BSDF_PRINCIPLED")
    mapping.inputs["Scale"].default_value = (1, 1, 1)
    repeat = mspec.get("uv_repeat", (4.0, 4.0))
    size = 1024
    uv = (np.arange(size, dtype=np.float64) + 0.5) / size
    textures = {node.label: node for node in nt.nodes if node.type == "TEX_IMAGE"}
    for kind in ("diffuse", "roughness", "normal_gl"):
        texture = textures.get(kind)
        if texture is None:
            if kind != "diffuse":
                continue
            texture = nt.nodes.new("ShaderNodeTexImage")
            nt.links.new(mapping.outputs["Vector"], texture.inputs["Vector"])
            nt.links.new(texture.outputs["Color"], bsdf.inputs["Base Color"])
            linear = np.asarray(bsdf.inputs["Base Color"].default_value[:3], dtype=np.float32)
            rgb = _linear_to_srgb(linear)
            tiled = np.broadcast_to(rgb, (size, size, 3))
        else:
            # Load a separate data image to read the staged samples without color conversion.
            image = bpy.data.images.load(texture.image.filepath, check_existing=False)
            try:
                image.colorspace_settings.name = "Non-Color"
                image.alpha_mode = "CHANNEL_PACKED"
                width, height = image.size
                pixels = np.empty((height, width, 4), dtype=np.float32)
                image.pixels.foreach_get(pixels.ravel())
            finally:
                bpy.data.images.remove(image)
            rgb = pixels[:, :, :3]
            if kind == "diffuse":
                tiled = _linear_to_srgb(_tile_texture(_srgb_to_linear(rgb), uv, repeat))
            else:
                tiled = _tile_texture(rgb, uv, repeat)

        color_type = 2
        if kind == "diffuse":
            tiled = np.dstack((tiled, _feather_alpha(uv)))
            color_type = 6
            nt.links.new(texture.outputs["Alpha"], bsdf.inputs["Alpha"])
        pixels = np.rint(np.clip(tiled, 0, 1) * 255).astype(np.uint8)
        destination = staged_dir / f"UPhys_{quote(mat_id, safe='')}_feathered_{kind}.png"
        # Blender's pixel buffer starts at the bottom, while PNG rows start at the top.
        _write_png(destination, pixels[::-1], 8, color_type)
        texture.image = bpy.data.images.load(str(destination))
        texture.image.colorspace_settings.name = "sRGB" if kind == "diffuse" else "Non-Color"
        texture.extension = "EXTEND"
    return mat


def _build_thermal_material(bpy, name, temp_c, ambient_c, feathered=False):
    mat = bpy.data.materials.new(name=f"UPhys_LWIR_{name}")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(_add_thermal_emission(nt, temp_c, ambient_c, feathered), out.inputs["Surface"])
    return mat


def _add_thermal_emission(nt, temp_c, ambient_c, feathered=False):
    emit = nt.nodes.new("ShaderNodeEmission")
    coord = nt.nodes.new("ShaderNodeTexCoord")
    position = coord.outputs["Object"]
    coarse = _noise(nt, position, 2.0)
    fine = _noise(nt, position, 27.0)
    detail = _math_node(nt, "ADD", _math_node(nt, "MULTIPLY", coarse, 0.7),
                        _math_node(nt, "MULTIPLY", fine, 0.3))
    detail = _math_node(nt, "MULTIPLY", _math_node(nt, "SUBTRACT", detail, 0.5), 90.0 / 65535.0)
    base = min(65535, max(0, round((temp_c + 273.15) * 100.0))) / 65535.0
    if feathered:
        ambient = min(65535, max(0, round((ambient_c + 273.15) * 100.0))) / 65535.0
        mask = _feather_mask(nt, coord.outputs["UV"])
        base = _math_node(nt, "ADD", ambient, _math_node(nt, "MULTIPLY", mask, base - ambient))
    temperature = _math_node(nt, "ADD", base, detail)
    nt.links.new(temperature, emit.inputs["Color"])
    return emit.outputs["Emission"]


def _thermal_slot_material(original, thermal, spec, clones):
    temp_c, ambient_c, feathered = spec
    if feathered or original is None or not original.use_nodes:
        return thermal
    if original.name.startswith("UPhys_PBR_") and original.name.endswith("_feathered"):
        return thermal

    key = original, thermal
    if key in clones:
        return clones[key]

    def cutout_alpha(node):
        if node.type == "BSDF_PRINCIPLED":
            alpha = node.inputs["Alpha"]
            if alpha.is_linked or alpha.default_value < 0.999:
                return alpha
        return None

    def principled_alpha(nt):
        for node in nt.nodes:
            alpha = cutout_alpha(node)
            if alpha is not None:
                return alpha
        return None

    def shader_source(socket):
        return socket.links[0].from_socket if socket.is_linked else None

    def transparent_chain(socket):
        if socket is None:
            return False
        node = socket.node
        return node.type == "BSDF_TRANSPARENT" or (
            node.type == "MIX_SHADER" and
            any(transparent_chain(shader_source(shader)) for shader in list(node.inputs)[1:])
        )

    nt = original.node_tree
    out = nt.get_output_node("CYCLES")
    has_chain = out is not None and transparent_chain(shader_source(out.inputs["Surface"]))
    if not has_chain and principled_alpha(nt) is None:
        return thermal

    clone = original.copy()
    clones[key] = clone
    nt = clone.node_tree
    out = nt.get_output_node("CYCLES") or nt.nodes.new("ShaderNodeOutputMaterial")
    emission = _add_thermal_emission(nt, temp_c, ambient_c)

    def masked_emission(alpha):
        if alpha is None:
            return emission
        transparent = nt.nodes.new("ShaderNodeBsdfTransparent")
        mix = nt.nodes.new("ShaderNodeMixShader")
        if alpha.is_linked:
            nt.links.new(shader_source(alpha), mix.inputs[0])
        else:
            mix.inputs[0].default_value = alpha.default_value
        nt.links.new(transparent.outputs["BSDF"], mix.inputs[1])
        nt.links.new(emission, mix.inputs[2])
        return mix.outputs[0]

    if has_chain:
        def replace_shader(socket):
            source = shader_source(socket)
            if source is None or source.node.type == "BSDF_TRANSPARENT":
                return
            if source.node.type == "MIX_SHADER":
                for shader in list(source.node.inputs)[1:]:
                    replace_shader(shader)
            else:
                nt.links.new(masked_emission(cutout_alpha(source.node)), socket)

        replace_shader(out.inputs["Surface"])
    else:
        nt.links.new(masked_emission(principled_alpha(nt)), out.inputs["Surface"])
    return clone


PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
USD_CAMERA = re.compile(r'^([ \t]*)def Camera "([^"]+)"[^\n]*\n(.*?)^\1}', re.M | re.S)


def _read_gray16_png(path):
    width, height, _, pixels = _decode_png(path.read_bytes(), path, {(16, 0): 2})
    return width, height, pixels


def _decode_png(data, source, formats):
    if data[:8] != PNG_SIGNATURE:
        raise ValueError(f"Invalid PNG signature in {source}")
    offset = 8
    compressed = []
    width = height = pixel_size = 0
    while offset + 12 <= len(data):
        size, kind = struct.unpack_from(">I4s", data, offset)
        payload = data[offset + 8:offset + 8 + size]
        offset += 12 + size
        if kind == b"IHDR":
            width, height, depth, color, compression, filtering, interlace = struct.unpack(">IIBBBBB", payload)
            pixel_size = formats.get((depth, color), 0)
            if not pixel_size or (compression, filtering, interlace) != (0, 0, 0):
                raise ValueError(f"Unexpected PNG format in {source}")
        elif kind == b"IDAT":
            compressed.append(payload)
        elif kind == b"IEND":
            break
    scanlines = zlib.decompress(b"".join(compressed))
    stride = width * pixel_size
    if not width or not height or len(scanlines) != (stride + 1) * height:
        raise ValueError(f"Invalid PNG scanline size in {source}")
    decoded = bytearray()
    previous = bytearray(stride)
    for offset in range(0, len(scanlines), stride + 1):
        method = scanlines[offset]
        row = bytearray(scanlines[offset + 1:offset + 1 + stride])
        if method not in range(5):
            raise ValueError(f"Unsupported PNG filter {method} in {source}")
        if method:
            for i, value in enumerate(row):
                left = row[i - pixel_size] if i >= pixel_size else 0
                above = previous[i]
                if method == 1:
                    predictor = left
                elif method == 2:
                    predictor = above
                elif method == 3:
                    predictor = (left + above) // 2
                else:
                    upper_left = previous[i - pixel_size] if i >= pixel_size else 0
                    da, db, dc = abs(above - upper_left), abs(left - upper_left), abs(left + above - 2 * upper_left)
                    predictor = left if da <= db and da <= dc else (above if db <= dc else upper_left)
                row[i] = (value + predictor) & 255
        decoded.extend(row)
        previous = row
    return width, height, pixel_size, decoded


def _write_png(path, pixels, depth, color_type):
    height, width = pixels.shape[:2]

    def chunk(kind, payload):
        return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", zlib.crc32(kind + payload))

    scanlines = b"".join(b"\0" + row.tobytes() for row in pixels)
    header = struct.pack(">IIBBBBB", width, height, depth, color_type, 0, 0, 0)
    path.write_bytes(PNG_SIGNATURE + chunk(b"IHDR", header) +
                     chunk(b"IDAT", zlib.compress(scanlines)) + chunk(b"IEND", b""))


def _write_gray16_png(path, pixels):
    _write_png(path, pixels.astype(">u2"), 16, 0)


def _apply_h30t_sensor(path):
    import numpy as np

    width, height, samples = _read_gray16_png(path)
    pixels = np.frombuffer(samples, dtype=">u2").reshape(height, width).astype(np.float32)
    sigma = 1.2
    radius = math.ceil(3 * sigma)
    weights = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    weights /= weights.sum()
    for axis in (0, 1):
        pad = [(0, 0), (0, 0)]
        pad[axis] = (radius, radius)
        padded = np.pad(pixels, pad, mode="edge")
        pixels = np.apply_along_axis(lambda row: np.convolve(row, weights, mode="valid"), axis, padded)
    rng = np.random.default_rng(42)
    pixels += rng.normal(0.0, 8.0, width)
    pixels += rng.normal(0.0, 5.0, pixels.shape)
    _write_gray16_png(path, np.clip(np.rint(pixels), 0, 65535))


def _patch_usda_cameras(path, cameras):
    def patch(match):
        _, cid, body = match.groups()
        if cid not in cameras:
            return match[0]
        width, height = cameras[cid]["resolution_wh"]
        horizontal = re.search(r"\bfloat horizontalAperture\s*=\s*(\S+)", body)
        if horizontal is None:
            raise ValueError(f"Missing horizontal aperture for {cid} in {path}")
        vertical = float(horizontal[1]) * height / width
        updated, count = re.subn(r"(\bfloat verticalAperture\s*=\s*)\S+",
                                 lambda value: f"{value[1]}{vertical:.10g}", body)
        if count != 1:
            raise ValueError(f"Expected one vertical aperture for {cid} in {path}")
        return match[0][:match.start(3) - match.start()] + updated + match[1] + "}"

    path.write_text(USD_CAMERA.sub(patch, path.read_text(encoding="utf-8")), encoding="utf-8")


def _read_glb(path):
    data = path.read_bytes()
    magic, version, length, json_size, kind = struct.unpack_from("<4sIII4s", data)
    end = 20 + json_size
    if (magic, version, length, kind) != (b"glTF", 2, len(data), b"JSON") or end > length:
        raise ValueError(f"Invalid GLB container in {path}")
    return json.loads(data[20:end]), data[end:]


def _patch_glb_cameras(path, cameras):
    gltf, remaining_chunks = _read_glb(path)
    for camera in gltf.get("cameras", []):
        spec = cameras.get(camera.get("name"))
        if spec is None:
            continue
        width, height = spec["resolution_wh"]
        aspect = width / height
        camera["perspective"]["aspectRatio"] = aspect
        camera["perspective"]["yfov"] = 2.0 * math.atan(math.tan(math.radians(spec["hfov_deg"]) / 2) / aspect)
    payload = json.dumps(gltf, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    payload += b" " * (-len(payload) % 4)
    header = struct.pack("<4sIII4s", b"glTF", 2, 20 + len(payload) + len(remaining_chunks), len(payload), b"JSON")
    path.write_bytes(header + payload + remaining_chunks)


def build_blender_scene(args: argparse.Namespace) -> None:
    import bpy
    from mathutils import Matrix, Vector

    if not bpy.app.tempdir or NAS_SCRATCH not in Path(bpy.app.tempdir).resolve().parents:
        raise RuntimeError(
            "Blender active tempdir is outside /mnt/nas/zhiweiw/scratch; "
            "set TMPDIR=/mnt/nas/zhiweiw/scratch/downloads or use blender/render_verification.sh"
        )
    _validate_destinations(args)
    started = time.perf_counter()
    manifest_path = Path(args.manifest).resolve()
    manifest = load_scene_manifest(manifest_path)
    render_paths = {}
    selected = {cid.strip() for cid in args.cameras.split(",") if cid.strip()}
    if args.render_dir:
        if unknown := selected - {spec["camera_id"] for spec in manifest["cameras"]}:
            raise ValueError(f"Unknown camera IDs: {', '.join(sorted(unknown))}")
        for spec in manifest["cameras"]:
            cid = spec["camera_id"]
            modality = spec.get("modality", "rgb")
            if (not selected or cid in selected) and modality in {"rgb", "lwir_16bit"}:
                suffix = "_raw16" if modality == "lwir_16bit" else ""
                render_paths[cid] = _output_path(Path(args.render_dir) / f"{cid}{suffix}.png")
    temporary_directory = _configure_scratch()
    bpy.context.preferences.filepaths.temporary_directory = temporary_directory

    # Reset Blender to empty scene in metric Z-up coordinates
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.temporary_directory = temporary_directory
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0

    # Build PBR & thermal material libraries
    staging_root = _scratch_directory(NAS_SCRATCH / "blender_cache" / "staged_textures")
    try:
        staged_dir = Path(tempfile.mkdtemp(prefix=f"{quote(manifest['scene_id'], safe='')}_", dir=staging_root))
    except OSError as exc:
        raise RuntimeError(f"Could not create texture staging directory in {staging_root}: {exc}") from exc
    pbr_mats: Dict[str, object] = {}
    for mid, mspec in manifest["materials"].items():
        pbr_mats[mid] = _build_pbr_material(bpy, mid, mspec, manifest, manifest_path, staged_dir)

    ambient_c = float(manifest.get("ambient_temp_c", 22.0))
    thermal_mats, thermal_specs = {}, {}

    def add_thermal_material(tkey, temp_c, feathered=False):
        thermal_specs[tkey] = (temp_c, ambient_c, feathered)
        thermal_mats[tkey] = _build_thermal_material(bpy, tkey, *thermal_specs[tkey])

    add_thermal_material("ground_base", ambient_c)
    add_thermal_material("robot_body", ambient_c + 8.0)

    # Base ground plane matching MuJoCo world bounds
    wx_min, wx_max = manifest["world_x_range_m"]
    wy_min, wy_max = manifest["world_y_range_m"]
    wx_mid, wy_mid = 0.5 * (wx_min + wx_max), 0.5 * (wy_min + wy_max)
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=(wx_mid, wy_mid, 0.0))
    ground = bpy.context.active_object
    ground.name = "ground_base"
    ground.scale = (wx_max - wx_min, wy_max - wy_min, 1.0)
    ground.data.materials.append(pbr_mats["ground_trail"])
    ground["u_phys_thermal_mat"] = "ground_base"

    prototypes = {}
    prototype_collections = {}

    def instantiate(entry, name, thermal_key, robot=False):
        paths = [entry[key] for key in MESH_PATH_KEYS if entry.get(key)]
        for rel in paths:
            try:
                path = resolve_asset_path(manifest, rel, manifest_path).resolve()
            except IndexError:
                # The schema's portable fallback assumes a nested manifest path.
                continue
            if path.suffix.lower() in {".gltf", ".glb", ".obj"} and path.is_file():
                break
        else:
            raise FileNotFoundError(f"No usable mesh file for {name}: {paths}")

        source_key = (path, None)
        if source_key not in prototypes:
            before = set(bpy.data.objects)
            try:
                _import_model(bpy, path)
                bpy.context.view_layer.update()
                imported = set(bpy.data.objects) - before
                # Capture the hierarchy relative to the asset's import origin.
                prototypes[source_key] = [
                    (obj.data, obj.matrix_world.copy())
                    for obj in sorted(imported, key=lambda obj: obj.name)
                    if obj.type == "MESH" and len(obj.data.polygons) > 0
                ]
            finally:
                for obj in set(bpy.data.objects) - before:
                    bpy.data.objects.remove(obj, do_unlink=True)

        template = prototypes[source_key]
        variant_key = None
        if not template:
            raise ValueError(f"Imported mesh file contains no renderable polygons for {name}: {path}")
        override = entry.get("override_material", False)
        material_id = entry.get("material_id")
        if override or any(not any(mesh.materials) for mesh, _ in template):
            variant_id = material_id if material_id in pbr_mats else None
            if robot and variant_id is None:
                variant_id = (
                    "rgba",
                    tuple(entry.get("rgba", (0.4, 0.4, 0.4, 1.0))),
                    float(entry.get("metallic", 0.0)),
                    float(entry.get("roughness", 0.50)),
                )
            if variant_id is not None:
                # A fallback may share a material ID with a forced override.
                # Keep their variants separate when only some source meshes have materials.
                variant_key = (variant_id, bool(override))
                key = (path, variant_key)
                if key not in prototypes:
                    material = (_robot_material(bpy, name, entry, pbr_mats)
                                if robot else pbr_mats[material_id])
                    variant = []
                    for mesh, transform in template:
                        if override or not any(mesh.materials):
                            mesh = mesh.copy()
                            mesh.materials.clear()
                            mesh.materials.append(material)
                        variant.append((mesh, transform))
                    prototypes[key] = variant
                template = prototypes[key]

        collection_key = (path, variant_key, thermal_key)
        if collection_key not in prototype_collections:
            proto_name = f"{name}_prototype"
            proto_collection = bpy.data.collections.new(proto_name)
            for index, (mesh, transform) in enumerate(template):
                obj = bpy.data.objects.new(f"{proto_name}_mesh_{index:02d}", mesh)
                proto_collection.objects.link(obj)
                obj.matrix_world = transform
                obj["u_phys_thermal_mat"] = thermal_key
            prototype_collections[collection_key] = proto_collection

        parent = bpy.data.objects.new(name, None)
        bpy.context.collection.objects.link(parent)
        parent.instance_type = "COLLECTION"
        parent.instance_collection = prototype_collections[collection_key]
        _place_object(parent, entry)
        return [parent]

    feathered_pbr = {}
    for z in manifest["trap_zones"]:
        zid = z["zone_id"]
        cx, cy, cz = z["center_xyz"]
        sx, sy, _ = z["size_xyz"]
        mid = z["material_id"]
        gtype = z["geometry_type"]
        temp_c = ambient_c + float(z["thermal_delta_c"])
        add_thermal_material(zid, temp_c)
        objects = []
        if gtype == "vegetation_canopy":
            offsets = manifest.get("vegetation_offsets")
            if offsets is None:
                offsets = [{"pos_xyz": (sx * (0.2 * i - 0.4), sy * (0.36 * j - 0.36), 0)}
                           for i in range(5) for j in range(3)]
            for i, instance in enumerate(offsets):
                tx, ty, tz = instance["pos_xyz"]
                placement = {**z, **instance, "pos_xyz": (cx + tx, cy + ty, cz + tz)}
                objects.extend(instantiate(placement, f"{zid}_tuft_{i:02d}", zid))
        elif gtype == "slope_ramp" or (gtype not in ("flat_patch", "drift_corridor")
                                      and any(z.get(key) for key in MESH_PATH_KEYS)):
            objects.extend(instantiate({"pos_xyz": z["center_xyz"], **z}, zid, zid))

        if gtype in ("vegetation_canopy", "flat_patch", "drift_corridor"):
            bpy.ops.mesh.primitive_plane_add(size=1.0, location=(cx, cy, 0.002))
            obj = bpy.context.active_object
            obj.name = f"{zid}_bed" if gtype == "vegetation_canopy" else f"{zid}_patch"
            obj.scale = (sx, sy, 1.0)
            bed_mid = "grass_bed" if gtype == "vegetation_canopy" and "grass_bed" in pbr_mats else mid
            if bed_mid not in feathered_pbr:
                feathered_pbr[bed_mid] = _build_feathered_material(
                    bpy, pbr_mats[bed_mid], bed_mid, manifest["materials"][bed_mid], staged_dir,
                )
            obj.data.materials.append(feathered_pbr[bed_mid])
            thermal_key = f"{zid}_feathered"
            add_thermal_material(thermal_key, temp_c, feathered=True)
            obj["u_phys_thermal_mat"] = thermal_key
            objects.append(obj)

        for obj in objects:
            obj["oracle_semantic"] = z["oracle_semantic"]
            obj["surface_mu"] = float(z["surface_mu"])

    for instance in (*manifest.get("static_boulders", []), *manifest.get("scenery_instances", [])):
        instantiate(instance, instance["id"], instance.get("thermal_mat", "ground_base"))

    for part in manifest.get("robot_visuals", []):
        name = "SC2I_" + part["id"]
        thermal_key = part.get("thermal_mat", "robot_body")
        kind = part.get("type")
        if kind == "mesh" or any(key in part for key in MESH_PATH_KEYS):
            instantiate(part, name, thermal_key, robot=True)
            continue

        if kind not in {"box", "cylinder", "sphere", "capsule"}:
            print(f"[Blender] Unsupported robot visual type for {name}: {kind}")
            continue
        size = part["size"]
        dimensions = (1.0, 1.0, 1.0)
        if kind == "box":
            bpy.ops.mesh.primitive_cube_add(size=2)
            dimensions = size
        elif kind == "cylinder":
            bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=size[0], depth=2 * size[1])
        elif kind == "sphere":
            bpy.ops.mesh.primitive_uv_sphere_add(radius=size[0])
        if kind == "capsule":
            obj = _capsule_mesh(bpy, name, size[0], size[1])
        else:
            obj = bpy.context.object
        obj.name = name
        _place_object(obj, part, dimensions)
        obj.data.materials.append(_robot_material(bpy, name, part, pbr_mats))
        obj["u_phys_thermal_mat"] = thermal_key

    az = math.radians(manifest["sun_azimuth_deg"])
    el = math.radians(manifest["sun_elevation_deg"])
    direction = Vector((-math.cos(el) * math.cos(az), -math.cos(el) * math.sin(az), -math.sin(el)))
    bpy.ops.object.light_add(type="SUN")
    sun = bpy.context.object
    sun.name = "UPhys_Sun"
    sun.data.energy = 2.0
    sun.data.color = (1.0, 0.93, 0.80)
    sun.data.angle = math.radians(4.0)
    sun.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    scene.world = bpy.data.worlds.new("Corridor_Sky")
    scene.world.use_nodes = True
    nt = scene.world.node_tree
    nt.nodes.clear()
    background = nt.nodes.new("ShaderNodeBackground")
    world_output = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(background.outputs["Background"], world_output.inputs["Surface"])
    sky_dir = Path(manifest.get("project_root") or SCRIPT_DIR.parent) / "assets" / "skies"
    sky_candidates = [sky_dir / "kloofendal_48d_partly_cloudy_4k.hdr", sky_dir / "noon_grass_4k.hdr"]
    if args.hdri_path:
        sky_candidates.insert(0, Path(args.hdri_path).expanduser())
    hdri = next((path for path in sky_candidates if path.is_file()), None)
    if hdri is not None:
        coord = nt.nodes.new("ShaderNodeTexCoord")
        mapping = nt.nodes.new("ShaderNodeMapping")
        mapping.inputs["Rotation"].default_value[2] = az
        environment = nt.nodes.new("ShaderNodeTexEnvironment")
        environment.image = bpy.data.images.load(str(hdri.resolve()))
        nt.links.new(coord.outputs["Generated"], mapping.inputs["Vector"])
        nt.links.new(mapping.outputs["Vector"], environment.inputs["Vector"])
        sky_color, sky_strength = environment.outputs["Color"], 0.85
    else:
        sky = nt.nodes.new("ShaderNodeTexSky")
        sky.sky_type = "NISHITA"
        sky.sun_disc = False
        sky.sun_elevation = el
        sky.sun_rotation = az
        sky_color, sky_strength = sky.outputs["Color"], 0.65
    nt.links.new(sky_color, background.inputs["Color"])
    background.inputs["Strength"].default_value = sky_strength
    bpy.ops.object.light_add(type="AREA", location=(-2.0, -4.0, 7.0))
    fill = bpy.context.object
    fill.name = "UPhys_Start_Fill"
    fill.data.energy = 520
    fill.data.size = 8
    fill.rotation_euler = (-fill.location).to_track_quat("-Z", "Y").to_euler()

    # Cameras strictly aligned with MuJoCo & UniversalSceneSpec
    cam_objs = {}
    for cspec in manifest["cameras"]:
        cid = cspec["camera_id"]
        cam_data = bpy.data.cameras.new(name=cid)
        cam_data.sensor_fit = "HORIZONTAL"
        width, height = cspec["resolution_wh"]
        cam_data.sensor_width = 36.0
        cam_data.sensor_height = 36.0 * height / width
        cam_data.lens = hfov_to_focal_length_mm(float(cspec["hfov_deg"]), 36.0)
        cam_data.clip_start = 0.05
        cam_data.clip_end = 300.0
        cam_obj = bpy.data.objects.new(cid, cam_data)
        bpy.context.collection.objects.link(cam_obj)
        col_x, col_y, col_z = lookat_euler_basis(
            tuple(cspec["pos_xyz"]),
            tuple(cspec["lookat_xyz"]),
            tuple(cspec["up_xyz"]),
        )
        px, py, pz = cspec["pos_xyz"]
        mat4 = Matrix((
            (col_x[0], col_y[0], col_z[0], px),
            (col_x[1], col_y[1], col_z[1], py),
            (col_x[2], col_y[2], col_z[2], pz),
            (0.0, 0.0, 0.0, 1.0),
        ))
        cam_obj.matrix_world = mat4
        cam_objs[cid] = (cam_obj, cspec)

    if cam_objs:
        scene.camera, default_view = cam_objs.get("overview_iso", next(iter(cam_objs.values())))
        scene.render.resolution_x, scene.render.resolution_y = default_view["resolution_wh"]

    scene.render.resolution_percentage = 100
    requested = "auto" if args.use_gpu and args.device == "cpu" else args.device
    scene.render.engine = "CYCLES"
    active, gpu_info = _configure_cycles(bpy, scene, args, requested)
    if active == "cpu":
        _ensure_cpu_niceness()

    camera_specs = {cid: spec for cid, (_, spec) in cam_objs.items()}
    exports = {}
    for kind, destination, operator, options in (
        ("blend", args.export_blend, bpy.ops.wm.save_as_mainfile, {}),
        ("usd", args.export_usd, bpy.ops.wm.usd_export, {"export_textures": True, "overwrite_textures": True, "relative_paths": True, "use_instancing": True}),
        ("glb", args.export_glb, bpy.ops.export_scene.gltf, {"export_format": "GLB", "export_cameras": True}),
    ):
        if destination:
            path = _usd_path(destination) if kind == "usd" else _output_path(destination)
            path.parent.mkdir(parents=True, exist_ok=True)
            _require_finished(operator(filepath=str(path), **options), f"Export {path}")
            if kind == "usd":
                _patch_usda_cameras(path, camera_specs)
            elif kind == "glb":
                _patch_glb_cameras(path, camera_specs)
            exports[kind] = str(path)
            print(f"[Blender] Exported {path}")

    timings, outputs = {}, {}
    metrics_path = Path(args.metrics_json).resolve() if args.metrics_json else None
    if args.render_dir:
        rdir = Path(args.render_dir).resolve()
        rdir.mkdir(parents=True, exist_ok=True)
        views = {cid: pair for cid, pair in cam_objs.items() if not selected or cid in selected}

        def render_pass(modality):
            for cid, (cam_obj, cspec) in views.items():
                if cspec.get("modality", "rgb") != modality:
                    continue
                scene.camera = cam_obj
                scene.render.resolution_x, scene.render.resolution_y = cspec["resolution_wh"]
                path = render_paths[cid]
                scene.render.filepath = str(path)
                start = time.perf_counter()
                _require_finished(bpy.ops.render.render(write_still=True), f"Render {cid}")
                if modality == "lwir_16bit" and not args.no_lwir_sensor_noise:
                    _apply_h30t_sensor(path)
                timings[cid] = time.perf_counter() - start
                outputs[cid] = str(path)
                print(f"[Blender] Rendered {path} in {timings[cid]:.2f}s")

        image = scene.render.image_settings
        render_properties = ("filepath", "resolution_x", "resolution_y")
        render_values = [getattr(scene.render, prop) for prop in render_properties]
        original_camera = scene.camera
        original_view = scene.view_settings.view_transform
        original_image = image.file_format, image.color_mode, image.color_depth
        try:
            scene.view_settings.view_transform = "Standard"
            image.file_format = "PNG"
            image.color_mode = "RGB"
            image.color_depth = "8"
            render_pass("rgb")

            if any(spec.get("modality") == "lwir_16bit" for _, spec in views.values()):
                original_meshes, thermal_meshes, alpha_thermal_mats = {}, {}, {}
                strength = background.inputs["Strength"]
                original_strength = strength.default_value
                cycles = scene.cycles
                cycle_properties = ("samples", "use_denoising", "denoiser", "max_bounces")
                cycle_values = [getattr(cycles, prop) for prop in cycle_properties]
                original_dither = scene.render.dither_intensity
                try:
                    for obj in bpy.data.objects:
                        if obj.type != "MESH":
                            continue
                        tkey = obj.get("u_phys_thermal_mat")
                        if tkey not in thermal_mats:
                            tkey = "ground_base"
                        thermal = thermal_mats[tkey]
                        original_meshes[obj] = obj.data
                        key = obj.data, thermal
                        if key not in thermal_meshes:
                            mesh = obj.data.copy()
                            thermal_meshes[key] = mesh
                            if mesh.materials:
                                for index, original in enumerate(obj.data.materials):
                                    mesh.materials[index] = _thermal_slot_material(
                                        original, thermal, thermal_specs[tkey], alpha_thermal_mats,
                                    )
                            else:
                                mesh.materials.append(thermal)
                        obj.data = thermal_meshes[key]
                    strength.default_value = 0.0
                    cycles.samples = 4
                    cycles.use_denoising = False
                    cycles.max_bounces = 0
                    scene.view_settings.view_transform = "Raw"
                    scene.render.dither_intensity = 0.0
                    image.color_mode = "BW"
                    image.color_depth = "16"
                    render_pass("lwir_16bit")
                finally:
                    for obj, mesh in original_meshes.items():
                        obj.data = mesh
                    for mesh in thermal_meshes.values():
                        bpy.data.meshes.remove(mesh)
                    for material in alpha_thermal_mats.values():
                        bpy.data.materials.remove(material)
                    strength.default_value = original_strength
                    for prop, value in zip(cycle_properties, cycle_values):
                        setattr(cycles, prop, value)
                    scene.render.dither_intensity = original_dither
        finally:
            scene.camera = original_camera
            scene.view_settings.view_transform = original_view
            image.file_format, image.color_mode, image.color_depth = original_image
            for prop, value in zip(render_properties, render_values):
                setattr(scene.render, prop, value)

    if metrics_path is not None:
        metrics = {
            "blender_version": bpy.app.version_string,
            "requested_device": requested,
            "active_device": active,
            "gpu_info": gpu_info,
            "samples": args.samples,
            "lwir_encoding": "centikelvin_uint16",
            "per_camera_seconds": timings,
            "total_seconds": time.perf_counter() - started,
            "exports": exports,
            "outputs": outputs,
        }
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    cli_args = parse_args(sys.argv)
    build_blender_scene(cli_args)
