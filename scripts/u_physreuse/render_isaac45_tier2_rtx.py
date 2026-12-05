#!/usr/bin/env python3
"""Render the canonical UniversalScene and RTX RGB/LWIR anchor pairs in Isaac Sim 4.5."""
from __future__ import annotations

import argparse
import csv
import fcntl
import io
import json
import math
import os
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import product
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import traceback

# Delay all third-party and Kit imports until the host guardrails have passed.
NAS_ROOT = Path("/mnt/nas/zhiweiw")
PROJECT_ROOT = Path(__file__).resolve().parents[2]
NAS_PROJECT = NAS_ROOT / "projects/embodied_sim"
BLENDER_REL = Path("assets/u_physreuse/renders/blender_real3d")
HOT_CACHE = Path("/tmp/zhiweiw_ov_cache")
MIB = 1024**2
MAX_PREVIEW_BYTES = 1_800_000
ALTITUDES = (25, 40, 55)
ANGLE_BUCKETS = ("0-30", "30-60", "60-90", "90-120")
RGB_CAMERAS = ("hero_closeup", "overview_iso", "uav_nadir_rgb", "ugv_fpv_rgb")
LWIR_CAMERA = "uav_nadir_lwir"
CAMERA_PATH = "/World/Tier2_ActiveCamera"
# Continuous priors used by build_phase1_real_sensor_cache.py.
SLIP_RISK = {
    "trap1_zoneA_compliant_sedge": 0.14,
    "trap1_zoneB_rigid_shrub": 0.84,
    "trap2_zoneA_dry_crust": 0.10,
    "trap2_zoneB_saturated_mud": 0.92,
    "trap3_zoneA_compacted_gravel": 0.16,
    "trap3_zoneB_loose_scree": 0.89,
}


def _resolve_safe_nas_dir(raw_path):
    path = Path(raw_path)
    if not path.is_absolute() or NAS_ROOT not in path.parents or ".." in path.parts:
        raise ValueError(f"Output must be an absolute descendant of {NAS_ROOT}: {path}")
    for component in (*reversed(path.parents), path):
        if component.is_symlink():
            raise ValueError(f"Symlink in output path: {component}")
        if component.exists() and not component.is_dir():
            raise ValueError(f"Output component is not a directory: {component}")
    if NAS_ROOT not in path.resolve().parents or path.resolve() != path:
        raise ValueError(f"Unsafe output directory: {path}")
    return path


def _host_audit():
    output = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,name,memory.free,memory.used,memory.total",
         "--format=csv,noheader,nounits"], text=True, timeout=10,
    )
    gpus = []
    for index, name, free, used, total in csv.reader(io.StringIO(output), skipinitialspace=True):
        row = dict(index=int(index), name=name.strip(), free_mib=int(free),
                   used_mib=int(used), total_mib=int(total))
        if (not row["name"] or row["index"] < 0 or row["total_mib"] <= 0
                or any(not 0 <= row[k] <= row["total_mib"] for k in ("free_mib", "used_mib"))):
            raise ValueError(f"Invalid nvidia-smi GPU row: {row}")
        gpus.append(row)
    if not gpus:
        raise ValueError("nvidia-smi returned no GPUs")

    if HOT_CACHE.is_symlink() or (HOT_CACHE.exists() and not HOT_CACHE.is_dir()):
        raise ValueError(f"Invalid hot cache directory: {HOT_CACHE}")
    cache_bytes = 0
    if HOT_CACHE.exists():
        output = subprocess.check_output(["du", "-s", "-B1", "--", str(HOT_CACHE)],
                                         text=True, timeout=30)
        cache_bytes = int(output.split()[0])
    root_free = shutil.disk_usage("/").free
    if not 0 <= cache_bytes <= 8192 * MIB:
        raise ValueError(f"Hot cache is {cache_bytes / MIB:.2f} MiB, limit is 8192 MiB")
    if root_free < 25 * 1024**3:
        raise ValueError(f"Root disk has {root_free / 1024**3:.2f} GiB free, minimum is 25 GiB")
    return dict(gpus=gpus, hot_cache_path=str(HOT_CACHE), hot_cache_mib=cache_bytes / MIB,
                root_free_bytes=root_free, root_free_gib=root_free / 1024**3)


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path,
                        default=NAS_ROOT / "data/u_physreuse_caches/isaac45_tier2_renders")
    parser.add_argument("--usd-path", type=Path, default=NAS_PROJECT / BLENDER_REL / "scene.usda")
    parser.add_argument("--manifest", type=Path, default=NAS_PROJECT /
                        "assets/u_physreuse/scenes/cross_umwelt_offroad_v1.scene.json")
    parser.add_argument("--blender-dir", type=Path, default=PROJECT_ROOT / BLENDER_REL)
    parser.add_argument("--renderer", choices=("PathTracing", "RayTracedLighting"), default="PathTracing")
    parser.add_argument("--spp", type=int, default=16, help="Path-tracing samples per pixel per subframe")
    parser.add_argument("--rt-subframes", type=int, default=8)
    parser.add_argument("--min-free-vram-mb", type=int, default=4096, metavar="MIB")
    parser.add_argument("--canonical-only", action="store_true")
    parser.add_argument("--num-sites", type=int, default=6)
    parser.add_argument("--runs-per-site", type=int, default=2)
    parser.add_argument("--seed", type=int, default=45)
    return parser


@dataclass(frozen=True)
class Pinhole:
    pos: tuple
    lookat: tuple
    up: tuple
    hfov: float
    width: int
    height: int

    @property
    def basis(self):
        return lookat_euler_basis(self.pos, self.lookat, self.up)

    @property
    def focal_px(self):
        return self.width / (2 * math.tan(math.radians(self.hfov) / 2))

    def world_to_pixel(self, xyz):
        """Return continuous pixel coordinates with the first pixel center at (0, 0)."""
        x, y, backward = np.asarray(self.basis) @ (np.asarray(xyz) - self.pos)
        depth = -backward
        if depth <= 0.05:
            return None
        return (float((self.width - 1) / 2 + self.focal_px * x / depth),
                float((self.height - 1) / 2 - self.focal_px * y / depth))

    def unproject(self, depth):
        x = (np.arange(self.width, dtype=np.float32) - (self.width - 1) / 2) / self.focal_px
        y = ((self.height - 1) / 2 - np.arange(self.height, dtype=np.float32)) / self.focal_px
        right, up, backward = np.asarray(self.basis, dtype=np.float32)
        ray = x[None, :, None] * right + y[:, None, None] * up - backward
        ray /= np.linalg.norm(ray, axis=2, keepdims=True)
        return np.asarray(self.pos, dtype=np.float32) + ray * depth[..., None]


def _set_transform(schema, basis, pos=(0.0, 0.0, 0.0)):
    rows = [(*axis, 0.0) for axis in basis] + [(*pos, 1.0)]
    mat = Gf.Matrix4d(*(float(v) for row in rows for v in row))
    xform = UsdGeom.Xformable(schema.GetPrim())
    attr = schema.GetPrim().GetAttribute("xformOp:transform:tier2")
    op = UsdGeom.XformOp(attr) if attr else xform.AddTransformOp(opSuffix="tier2")
    op.Set(mat)
    xform.SetXformOpOrder([op], resetXformStack=True)


def _define_lookat_camera(stage, cam_path, pos_xyz, lookat_xyz, up_xyz, hfov_deg, width, height):
    camera = UsdGeom.Camera.Define(stage, cam_path)
    camera.CreateProjectionAttr().Set(UsdGeom.Tokens.perspective)
    camera.CreateHorizontalApertureAttr().Set(36.0)
    camera.CreateVerticalApertureAttr().Set(36.0 * height / width)
    camera.CreateFocalLengthAttr().Set(18.0 / math.tan(math.radians(hfov_deg) / 2))
    camera.CreateClippingRangeAttr().Set(Gf.Vec2f(0.05, 250.0))
    _set_transform(camera, lookat_euler_basis(pos_xyz, lookat_xyz, up_xyz), pos_xyz)
    return camera


class Lighting:
    def __init__(self, stage, hdri):
        for path in ("/root/env_light", "/root/UPhys_Sun", "/root/UPhys_Start_Fill"):
            prim = stage.GetPrimAtPath(path)
            if prim:
                prim.SetActive(False)
        self.dome = UsdLux.DomeLight.Define(stage, "/World/Tier2_SkyDome")
        self.dome.CreateTextureFileAttr().Set(Sdf.AssetPath(str(hdri)))
        self.dome.CreateTextureFormatAttr().Set(UsdLux.Tokens.latlong)
        self.dome.CreateIntensityAttr().Set(1000.0)
        self.dome.CreateExposureAttr().Set(0.0)
        self.dome.GetPrim().CreateAttribute("inputs:visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(True)
        self.sun = UsdLux.DistantLight.Define(stage, "/World/Tier2_Sun")
        self.sun.CreateAngleAttr().Set(2.5)
        self.sun.CreateIntensityAttr().Set(2400.0)
        self.sun.CreateColorAttr().Set(Gf.Vec3f(1.0, 0.95, 0.86))

    def set(self, azimuth, elevation):
        az, el = map(math.radians, (azimuth, elevation))
        sun_ray = (-math.cos(el) * math.cos(az), -math.cos(el) * math.sin(az), -math.sin(el))
        _set_transform(self.sun, lookat_euler_basis((0, 0, 0), sun_ray, (0, 0, 1)))
        # Right-handed Z-up azimuth rotation for the 4K HDRI sky dome.
        angle = math.radians(azimuth)
        c, s = math.cos(angle), math.sin(angle)
        _set_transform(self.dome, ((c, s, 0), (-s, c, 0), (0, 0, 1)))


@dataclass
class Capture:
    rgb: np.ndarray
    depth: np.ndarray
    instances: np.ndarray
    labels: dict


class RtxCapture:
    """Keep one active render product at a time (pausing inactive resolutions instead of destroying mid-run)."""

    def __init__(self, stage, rep, subframes):
        self.stage = stage
        self.rep = rep
        self.subframes = subframes
        self.products = {}
        self.active_size = None

    def _get_product(self, size):
        if size not in self.products:
            rp = self.rep.create.render_product(CAMERA_PATH, size, force_new=True)
            annotators = [
                self.rep.AnnotatorRegistry.get_annotator("rgb"),
                self.rep.AnnotatorRegistry.get_annotator("distance_to_camera"),
                self.rep.AnnotatorRegistry.get_annotator("instance_id_segmentation",
                                                         init_params={"colorize": False}),
            ]
            for annotator in annotators:
                annotator.attach([rp])
            self.products[size] = (rp, annotators)
        if self.active_size != size:
            for other_size, (other_rp, _) in self.products.items():
                if hasattr(other_rp, "hydra_texture"):
                    other_rp.hydra_texture.set_updates_enabled(other_size == size)
            self.active_size = size
        return self.products[size]

    def close(self):
        for rp, annotators in self.products.values():
            try:
                if hasattr(rp, "hydra_texture"):
                    rp.hydra_texture.set_updates_enabled(False)
                for annotator in annotators:
                    annotator.detach([rp])
            except Exception:
                pass
        self.products.clear()
        self.active_size = None

    def render(self, camera):
        size = (camera.width, camera.height)
        _define_lookat_camera(self.stage, CAMERA_PATH, camera.pos, camera.lookat,
                              camera.up, camera.hfov, *size)
        _, annotators = self._get_product(size)

        shape = (camera.height, camera.width)
        # Flush temporal history cleanly on viewpoint change with a 1-subframe step.
        self.rep.orchestrator.step(rt_subframes=1, delta_time=0.0, pause_timeline=True)
        for _ in range(4):
            self.rep.orchestrator.step(rt_subframes=self.subframes, delta_time=0.0,
                                       pause_timeline=True)
            rgb, depth, ids = (a.get_data() for a in annotators)
            rgb, depth = np.asarray(rgb), np.asarray(depth)
            instances = np.asarray(ids.get("data")) if isinstance(ids, dict) else np.asarray(ids)
            labels = ids.get("info", {}).get("idToLabels") if isinstance(ids, dict) else None
            if (rgb.shape in ((*shape, 3), (*shape, 4)) and depth.shape in (shape, (*shape, 1))
                    and instances.shape in (shape, (*shape, 1)) and instances.dtype.kind in "iu"
                    and labels and np.any(np.isfinite(depth) & (depth > 0))):
                if rgb.dtype != np.uint8:
                    raise RuntimeError(f"Unexpected RTX RGB dtype: {rgb.dtype}")
                return Capture(rgb[..., :3].copy(), depth.reshape(shape).copy(),
                               instances.reshape(shape).copy(), dict(labels))
        raise RuntimeError(f"Incomplete RTX annotator data for camera at {camera.pos} ({size})")


class ThermalAOV:
    """Synthesize radiometric LWIR from RTX instance paths and radial distance."""

    def __init__(self, zones):
        self.zone_index = {zone.zone_id: i + 1 for i, zone in enumerate(zones)}
        self.zone_deltas = {zone.zone_id: zone.thermal_delta_c for zone in zones}

    def _surface(self, label):
        if isinstance(label, dict):
            label = label.get("primPath", label.get("path", ""))
        path = str(label)
        if not path.startswith("/root/"):
            return path.upper(), 0, 0.0
        prim = path.split("/")[2]
        for zone, index in self.zone_index.items():
            if prim == zone or prim.startswith(zone + "_"):
                return "zone", index, self.zone_deltas[zone]
        if prim.startswith("SC2I_"):
            return "robot", 0, 8.0
        if prim.startswith(("corridor_tree_", "corridor_undergrowth_")):
            return "foliage", 0, -0.8
        if prim.startswith(("boulder_", "corridor_rock_", "corridor_deadwood_")):
            return "rock", 0, 1.2
        return prim, 0, 0.0

    def classify(self, frame):
        ids, inverse = np.unique(frame.instances, return_inverse=True)
        zones = np.zeros(len(ids), dtype=np.uint8)
        offsets = np.zeros(len(ids), dtype=np.float32)
        ground = np.zeros(len(ids), dtype=bool)
        sky = np.zeros(len(ids), dtype=bool)
        for i, instance_id in enumerate(ids):
            label = frame.labels.get(str(int(instance_id)), frame.labels.get(int(instance_id), ""))
            kind, zones[i], offsets[i] = self._surface(label)
            ground[i] = kind == "ground_base"
            sky[i] = kind in ("BACKGROUND", "/BACKGROUND")
        raster = inverse.reshape(frame.depth.shape)
        valid = np.isfinite(frame.depth) & (frame.depth > 0) & (frame.depth <= 220)
        valid &= ~sky[raster]
        return np.where(valid, zones[raster], 0), offsets[raster], ground[raster] & valid, valid

    def render(self, frame, camera, ambient, rng, fpn_seed):
        zones, offsets, ground, valid = self.classify(frame)
        xyz = camera.unproject(np.where(valid, frame.depth, 0.0))
        x, y, z = xyz[ground].T
        offsets[ground] += 0.3 * np.sin(0.73 * x + 0.19 * z) * np.cos(0.61 * y - 0.13 * x)
        temp_c = ambient + np.where(valid, offsets, -15.0)
        sensor_range_m = float(np.linalg.norm(np.asarray(camera.lookat) - camera.pos))
        processed = apply_thermal_aov_postproc(
            temp_c, blur_sigma_px=1.2, fpn_std_c=0.08, netd_std_c=0.05, fog_visibility_m=150.0,
            sensor_range_m=sensor_range_m, rng=rng, fpn_seed=fpn_seed,
        )
        centikelvin = np.rint((processed.astype(np.float64) + 273.15) * 100.0)
        if not np.all(np.isfinite(centikelvin) & (centikelvin >= 0) & (centikelvin <= 65535)):
            raise RuntimeError("Thermal AOV exceeds the centi-Kelvin uint16 encoding")
        return centikelvin.astype(np.uint16), zones


def _save_png(image, path, *, limit=None, allow_resize=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    if limit is None:
        image.save(path, format="PNG", optimize=True, compress_level=9)
        return

    def encode(candidate):
        buffer = io.BytesIO()
        candidate.save(buffer, format="PNG", optimize=True, compress_level=9)
        return buffer.getvalue()

    data = encode(image)
    if len(data) >= limit and not allow_resize:
        # Keep the native RGB dimensions for exact geometric parity.
        data = encode(image.quantize(colors=256).convert("RGB"))
        if len(data) >= limit:
            pixels = np.asarray(image, dtype=np.uint8)
            for bits in (4, 3, 2, 1):
                levels = (1 << bits) - 1
                reduced = np.rint(np.rint(pixels.astype(np.float32) * levels / 255)
                                  * (255 / levels)).astype(np.uint8)
                data = encode(Image.fromarray(reduced))
                if len(data) < limit:
                    break
    while len(data) >= limit and allow_resize and min(image.size) > 64:
        image = image.resize(tuple(round(n * 0.90) for n in image.size), Image.Resampling.LANCZOS)
        data = encode(image)
    if len(data) >= limit:
        raise RuntimeError(f"{path.name} could not be encoded under {limit} bytes")
    path.write_bytes(data)


def _false_color(raw, ambient):
    palette = np.array([(0, 0, 4), (59, 15, 112), (140, 41, 129), (221, 81, 58),
                        (252, 165, 10), (252, 255, 164)])
    values = np.clip((raw.astype(np.float32) / 100 - 273.15 - ambient + 10) / 20, 0, 1)
    colors = np.stack([np.interp(values, np.linspace(0, 1, len(palette)), channel)
                       for channel in palette.T], axis=2).astype(np.uint8)
    return Image.fromarray(colors)


def _sheet(rows, columns, title=None):
    tile_w, tile_h, gutter, label_h = 560, 315, 12, 26
    header = 36 if title else 0
    canvas = Image.new("RGB", (columns * (tile_w + gutter) + gutter,
                               len(rows) * (tile_h + label_h + gutter) + gutter + header),
                       (17, 21, 27))
    draw = ImageDraw.Draw(canvas)
    if title:
        draw.text((gutter, 12), title, fill="white")
    for r, row in enumerate(rows):
        for c, (label, image) in enumerate(row):
            x, y = gutter + c * (tile_w + gutter), header + gutter + r * (tile_h + label_h + gutter)
            draw.text((x, y + 4), label, fill="white")
            thumb = image.copy()
            thumb.thumbnail((tile_w, tile_h), Image.Resampling.LANCZOS)
            canvas.paste(thumb, (x + (tile_w - thumb.width) // 2,
                                 y + label_h + (tile_h - thumb.height) // 2))
    return canvas


def _correlation(a, b):
    a, b = np.asarray(a, dtype=np.float64).ravel(), np.asarray(b, dtype=np.float64).ravel()
    a, b = a - a.mean(), b - b.mean()
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.clip(np.dot(a, b) / denom, -1, 1)) if denom else None


def _sobel_magnitude(image):
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    return np.hypot(sobel(gray, axis=0), sobel(gray, axis=1))


def _reference_image(path, *, raw=False):
    with Image.open(path) as image:
        if raw:
            if image.format != "PNG" or image.mode not in ("I", "I;16", "I;16B", "I;16L"):
                raise ValueError(f"Expected 16-bit thermal PNG: {path}")
            return np.asarray(image, dtype=np.uint16)
        return image.convert("RGB")


def _canonical_parity(out, blender, rgb, thermal, thermal_zones, aov, spec):
    if not blender.exists():
        return {"status": "unavailable", "blender_dir": str(blender)}
    report = {"status": "computed", "blender_dir": str(blender), "cameras": {}}
    rows = []
    for name in RGB_CAMERAS:
        ref = _reference_image(blender / f"{name}.png")
        image = rgb[name]
        same_size = ref.size == image.size
        metrics = {"blender_wh": ref.size, "isaac_wh": image.size, "dimensions_match": same_size}
        if name in ("hero_closeup", "uav_nadir_rgb"):
            metrics["sobel_ncc"] = (_correlation(_sobel_magnitude(ref), _sobel_magnitude(image))
                                    if same_size else None)
        report["cameras"][name] = metrics
        rows.append([(f"Blender OPTIX  |  {name}", ref), (f"Isaac RTX  |  {name}", image)])

    ref = _reference_image(blender / f"{LWIR_CAMERA}_raw16.png", raw=True)
    same_size = ref.shape == thermal.shape
    metrics = {"blender_wh": ref.shape[::-1], "isaac_wh": thermal.shape[::-1],
               "dimensions_match": same_size, "zone_means_c": {}}
    report["cameras"][LWIR_CAMERA] = metrics
    if same_size:
        a, b = [], []
        for zone in spec.trap_zones:
            if not zone.zone_id.startswith(("trap1_", "trap2_", "trap3_")):
                continue
            mask = thermal_zones == aov.zone_index[zone.zone_id]
            interior = binary_erosion(mask, iterations=2)
            mask = interior if np.count_nonzero(interior) >= 16 else mask
            if not mask.any():
                raise RuntimeError(f"Canonical LWIR parity has no visible pixels for {zone.zone_id}")
            a.append(float(thermal[mask].mean() / 100 - 273.15))
            b.append(float(ref[mask].mean() / 100 - 273.15))
            metrics["zone_means_c"][zone.zone_id] = {
                "isaac": a[-1], "blender": b[-1], "pixels": int(mask.sum()),
            }
        if len(a) != 6:
            raise RuntimeError(f"Expected six LWIR parity zones, found {len(a)}")
        metrics["pearson_r"] = _correlation(a, b)
        metrics["mae_c"] = float(np.mean(np.abs(np.asarray(a) - b)))
    else:
        metrics.update(pearson_r=None, mae_c=None)

    rows.append([("Blender OPTIX  |  nadir LWIR", _false_color(ref, spec.ambient_temp_c)),
                 ("Isaac RTX  |  nadir LWIR", _false_color(thermal, spec.ambient_temp_c))])
    _save_png(_sheet(rows, 2, "Blender 4.2 OPTIX / Isaac Sim 4.5.0 RTX"),
              out / "previews/isaac45_vs_blender42_parity.png",
              limit=MAX_PREVIEW_BYTES, allow_resize=True)
    return report


def _render_canonical(out, blender, renderer, lighting, aov, spec, seed):
    cameras = {camera.camera_id: camera for camera in spec.cameras}
    lighting.set(spec.sun_azimuth_deg, spec.sun_elevation_deg)
    rgb, durations = {}, {}
    for name in (*RGB_CAMERAS, LWIR_CAMERA):
        started = time.perf_counter()
        config = cameras[name]
        camera = Pinhole(config.pos_xyz, config.lookat_xyz, config.up_xyz, config.hfov_deg,
                         *config.resolution_wh)
        frame = renderer.render(camera)
        if name == LWIR_CAMERA:
            thermal, zones = aov.render(frame, camera, spec.ambient_temp_c,
                                        np.random.default_rng(seed), seed)
            _save_png(Image.fromarray(thermal), out / f"canonical/{name}_raw16.png")
            _save_png(_false_color(thermal, spec.ambient_temp_c),
                      out / f"canonical/{name}_preview.png", limit=MAX_PREVIEW_BYTES,
                      allow_resize=True)
        else:
            path = out / f"canonical/{name}.png"
            _save_png(Image.fromarray(frame.rgb), path, limit=MAX_PREVIEW_BYTES)
            rgb[name] = _reference_image(path)
        durations[name] = time.perf_counter() - started

    tiles = [(name.replace("_", " "), rgb[name]) for name in RGB_CAMERAS]
    _save_png(_sheet([tiles[:2], tiles[2:]], 2), out / "previews/isaac45_canonical_contact_sheet.png",
              limit=MAX_PREVIEW_BYTES, allow_resize=True)
    return _canonical_parity(out, blender, rgb, thermal, zones, aov, spec), durations


@dataclass(frozen=True)
class Anchor:
    anchor_id: str
    zone_id: str
    xyz: tuple
    radius: float


def _world_triangles(stage, root_path, xforms):
    root = stage.GetPrimAtPath(root_path)
    if not root:
        raise RuntimeError(f"Missing anchor surface {root_path}")
    triangles = []
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        transform = xforms.GetLocalToWorldTransform(prim)
        points = [tuple(transform.Transform(Gf.Vec3d(*point))) for point in mesh.GetPointsAttr().Get()]
        indices = mesh.GetFaceVertexIndicesAttr().Get()
        first = 0
        for count in mesh.GetFaceVertexCountsAttr().Get():
            face = indices[first:first + count]
            triangles.extend((points[face[0]], points[face[i]], points[face[i + 1]])
                             for i in range(1, count - 1))
            first += count
    if not triangles:
        raise RuntimeError(f"No mesh triangles for {root_path}")
    return np.asarray(triangles, dtype=np.float64)


def _surface_z(triangles, x, y):
    """Intersect a vertical line with authored world-space faces and take the upper hit."""
    a, b, c = triangles.transpose(1, 0, 2)
    ab, ac = b - a, c - a
    dx, dy = x - a[:, 0], y - a[:, 1]
    det = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
    good = np.abs(det) > 1e-12
    v = (dx[good] * ac[good, 1] - dy[good] * ac[good, 0]) / det[good]
    w = (ab[good, 0] * dy[good] - ab[good, 1] * dx[good]) / det[good]
    hit = (v >= -1e-8) & (w >= -1e-8) & (v + w <= 1 + 1e-8)
    if not hit.any():
        raise RuntimeError(f"No anchor surface hit at ({x}, {y})")
    return float((a[good, 2] + v * ab[good, 2] + w * ac[good, 2])[hit].max())


def _build_anchors(stage, zones):
    xforms = UsdGeom.XformCache()
    anchors = []
    for zone in zones:
        suffix = {"slope_ramp": "", "vegetation_canopy": "_bed",
                  "flat_patch": "_patch", "drift_corridor": "_patch"}[zone.geometry_type]
        triangles = _world_triangles(stage, f"/root/{zone.zone_id}{suffix}", xforms)
        cx, cy, _ = zone.center_xyz
        sx, sy, _ = zone.size_xyz
        half_x = min(0.32 * sx, 3.0)
        half_y = 0.23 * sy
        for i, (dx, dy) in enumerate(product((-half_x, half_x), (-half_y, half_y))):
            x, y = cx + dx, cy + dy
            anchors.append(Anchor(f"{zone.zone_id}_{i:02d}", zone.zone_id,
                                  (x, y, _surface_z(triangles, x, y)), min(half_x, half_y) * 0.65))
    if len(anchors) != 28 or len({anchor.xyz for anchor in anchors}) != 28:
        raise RuntimeError("Expected a grid of 28 distinct surface anchors on seven zones")
    return anchors


def _uav_cameras(rng, zones):
    # Both sides of the corridor, with near-nadir, medium and low oblique sightlines.
    group_x = [float(np.mean([zone.center_xyz[0] for zone in zones if zone.trap_group == group]))
               for group in dict.fromkeys(zone.trap_group for zone in zones)]
    flip = 180 if rng.random() < 0.5 else 0
    for x, altitude, (offset, bearing) in product(
        group_x, ALTITUDES, ((7, 0), (38, 75 + flip), (64, 280 - flip)),
    ):
        heading = math.radians(bearing + rng.uniform(-8, 8))
        horizontal = altitude * math.tan(math.radians(offset + rng.uniform(-2, 2)))
        eye = (float(np.clip(x + horizontal * math.cos(heading) + rng.uniform(-1, 1), 10, 76)),
               horizontal * math.sin(heading) + rng.uniform(-0.9, 0.9), float(altitude))
        target = (x + rng.uniform(-1.2, 1.2), rng.uniform(-1.1, 1.1), 0.0)
        yield Pinhole(eye, target, (0, 0, 1), 74.0, 512, 384), altitude


def _ugv_cameras(rng, zones, anchors):
    for zone in zones:
        cx, cy, _ = zone.center_xyz
        zone_anchors = [anchor for anchor in anchors if anchor.zone_id == zone.zone_id]
        cz = float(np.mean([anchor.xyz[2] for anchor in zone_anchors]))
        for bearing in range(0, 360, 60):
            angle = math.radians(bearing + rng.uniform(-9, 9))
            radius = rng.uniform(5.0, 6.6)
            # Keep the camera on the approach rather than inside the ramp/canopy.
            eye = (cx + radius * math.cos(angle), cy + radius * math.sin(angle), 0.65)
            target = (cx + rng.uniform(-0.7, 0.7), cy + rng.uniform(-0.6, 0.6), cz)
            yield Pinhole(eye, target, (0, 0, 1), 87.0, 512, 384), None


def _visible(camera, depth, anchors, *, surface_zones=None, zone_index=None):
    hits = {}
    for anchor in anchors:
        uv = camera.world_to_pixel(anchor.xyz)
        if uv is None or not (24 <= uv[0] <= camera.width - 1 - 24
                              and 24 <= uv[1] <= camera.height - 1 - 24):
            continue
        sightline = np.asarray(camera.pos) - anchor.xyz
        expected = float(np.linalg.norm(sightline))
        pixel = (round(uv[1]), round(uv[0]))
        if surface_zones is not None and surface_zones[pixel] != zone_index[anchor.zone_id]:
            continue
        observed = float(depth[pixel])
        if (math.isfinite(observed) and 0 < observed <= 220
                and abs(observed - expected) <= max(2.5, 0.15 * expected)):
            hits[anchor.anchor_id] = (uv, sightline / expected)
    return hits


@dataclass
class View:
    rgb: str
    lwir: str | None
    altitude: int | None
    hits: dict


def _capture_views(out, directory, cameras, renderer, aov, ambient, rng, fpn_seed, split_frames, anchors):
    views = []
    for index, (camera, altitude) in enumerate(cameras):
        frame = renderer.render(camera)
        kind = "uav" if altitude is not None else "ugv"
        stem = directory / f"{kind}_{index:03d}"
        rgb = stem.with_name(stem.name + "_rgb.png")
        _save_png(Image.fromarray(frame.rgb), out / rgb)
        split_frames.add(rgb.as_posix())
        lwir = None
        if altitude is not None:
            raw16, surface_zones = aov.render(frame, camera, ambient, rng, fpn_seed)
            lwir = stem.with_name(stem.name + "_lwir_raw16.png").as_posix()
            _save_png(Image.fromarray(raw16), out / lwir)
            split_frames.add(lwir)
        else:
            surface_zones, _, _, _ = aov.classify(frame)
        hits = _visible(camera, frame.depth, anchors, surface_zones=surface_zones,
                        zone_index=aov.zone_index)
        views.append(View(rgb.as_posix(), lwir, altitude, hits))
    return views


def _pair_rows(uavs, ugvs, anchors, zones, conditions):
    for uav, ugv in product(uavs, ugvs):
        for key in sorted(uav.hits.keys() & ugv.hits.keys()):
            uav_uv, uav_direction = uav.hits[key]
            ugv_uv, ugv_direction = ugv.hits[key]
            angle = math.degrees(math.acos(float(np.clip(uav_direction @ ugv_direction, -1, 1))))
            if angle > 120:
                continue
            anchor = anchors[key]
            zone = zones[anchor.zone_id]
            slip_risk = SLIP_RISK.get(zone.zone_id)
            yield {
                **conditions,
                "anchor_id": key, "zone_id": zone.zone_id, "oracle_semantic": zone.oracle_semantic,
                "anchor_xyz": anchor.xyz, "anchor_radius_m": anchor.radius,
                "uav_rgb_rel": uav.rgb, "uav_lwir_rel": uav.lwir, "uav_uv": uav_uv,
                "uav_altitude_m": uav.altitude, "ugv_rgb_rel": ugv.rgb, "ugv_uv": ugv_uv,
                "view_angle_diff_deg": angle, "angle_bucket": ANGLE_BUCKETS[min(3, int(angle // 30))],
                "latent_phys_targets": [zone.surface_mu, zone.bending_stiffness_n_per_m,
                                        zone.moisture_fraction, slip_risk if slip_risk is not None else 0.0],
                "latent_phys_valid_mask": [True, True, True, slip_risk is not None],
                "hazard_label": int(zone.is_hazardous_for_heavy_wheeled),
            }


def _balanced_pairs(rows, limit, rng):
    groups = defaultdict(list)
    for row in rows:
        key = (row["angle_bucket"], row["uav_altitude_m"], row["zone_id"])
        groups[key].append(row)
    for group in groups.values():
        rng.shuffle(group)
    # Round-robin across angle, altitude and zone strata without reusing any tuple.
    active = sorted(groups)
    emitted = 0
    while active and emitted < limit:
        next_round = []
        for key in active:
            yield groups[key].pop()
            emitted += 1
            if emitted == limit:
                return
            if groups[key]:
                next_round.append(key)
        active = next_round


def _render_dataset(out, renderer, lighting, aov, spec, anchors, args):
    zones = {zone.zone_id: zone for zone in spec.trap_zones}
    by_id = {anchor.anchor_id: anchor for anchor in anchors}
    splits = ("train", "eval")
    identities = {s: {k: set() for k in ("site_id", "run_id", "frame_path")} for s in splits}
    split_counts = dict.fromkeys(splits, 0)
    angles = {s: Counter(dict.fromkeys(ANGLE_BUCKETS, 0)) for s in splits}
    alts = {s: Counter(dict.fromkeys((f"{alt}m" for alt in ALTITUDES), 0)) for s in splits}
    zone_counts = {s: Counter(dict.fromkeys(zones, 0)) for s in splits}
    anchor_counts = {s: Counter(dict.fromkeys(by_id, 0)) for s in splits}
    runs = []
    pair_count = 0
    train_sites = min(args.num_sites - 1, math.ceil(args.num_sites * 2 / 3))
    run_count = args.num_sites * args.runs_per_site
    target_pairs = 3000
    with (out / "anchor_view_pairs.jsonl").open("w", encoding="utf-8") as pairs:
        for site_index, run_index in product(range(args.num_sites), range(args.runs_per_site)):
            started = time.perf_counter()
            split = "train" if site_index < train_sites else "eval"
            site_id = f"site_{site_index:03d}"
            run_id = f"{site_id}_run_{run_index:03d}"
            identities[split]["site_id"].add(site_id)
            identities[split]["run_id"].add(run_id)
            rng = np.random.default_rng(np.random.SeedSequence([args.seed, site_index, run_index, 1]))
            fpn_seed = int(rng.integers(0, 2**32))
            ambient = float(rng.uniform(16, 28))
            azimuth = float((spec.sun_azimuth_deg + site_index * 137.5078 + rng.uniform(-22, 22)) % 360)
            elevation = float(np.clip(spec.sun_elevation_deg + rng.uniform(-18, 18), 18, 69))
            conditions = dict(split=split, site_id=site_id, run_id=run_id, ambient_temp_c=ambient,
                              sun_azimuth_deg=azimuth, sun_elevation_deg=elevation)
            lighting.set(azimuth, elevation)
            directory = Path("frames") / split / site_id / run_id
            files = identities[split]["frame_path"]
            uavs = _capture_views(out, directory, _uav_cameras(rng, spec.trap_zones),
                                  renderer, aov, ambient, rng, fpn_seed, files, anchors)
            ugvs = _capture_views(out, directory, _ugv_cameras(rng, spec.trap_zones, anchors),
                                  renderer, aov, ambient, rng, fpn_seed, files, anchors)
            previous_count = pair_count
            remaining_runs = run_count - len(runs)
            quota = max(math.ceil(target_pairs / run_count),
                        math.ceil((target_pairs - pair_count) / remaining_runs))
            candidates = _pair_rows(uavs, ugvs, by_id, zones, conditions)
            for row in _balanced_pairs(candidates, quota, rng):
                pair_count += 1
                row["pair_id"] = f"pair_{pair_count:08d}"
                pairs.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
                split_counts[split] += 1
                angles[split][row["angle_bucket"]] += 1
                alts[split][f"{row['uav_altitude_m']}m"] += 1
                zone_counts[split][row["zone_id"]] += 1
                anchor_counts[split][row["anchor_id"]] += 1
            runs.append(dict(**conditions, sensor_fpn_seed=fpn_seed, uav_views=len(uavs),
                             ugv_views=len(ugvs), pairs=pair_count - previous_count,
                             seconds=time.perf_counter() - started))
            print(f"{split}/{run_id}: {runs[-1]['pairs']} verified pairs", flush=True)

    shared = {key: sorted(identities["train"][key] & identities["eval"][key])
              for key in identities["train"]}
    if any(shared.values()):
        raise RuntimeError(f"Train/eval leakage: {shared}")
    if pair_count < 2000:
        raise RuntimeError(f"Expected at least 2,000 verified anchor pairs, got {pair_count} ({split_counts})")
    for split in splits:
        for name, counts in (("view-angle", angles), ("altitude", alts), ("zone", zone_counts)):
            if not all(counts[split].values()):
                raise RuntimeError(f"Incomplete {split} {name} coverage: {dict(counts[split])}")
    return {
        "pair_count": pair_count, "pair_index": "anchor_view_pairs.jsonl",
        "split_counts": {s: dict(pairs=split_counts[s], sites=len(identities[s]["site_id"]),
                                 runs=len(identities[s]["run_id"]), frame_pngs=len(identities[s]["frame_path"]))
                         for s in splits},
        "zero_leakage": {"passed": True, "shared_site_ids": shared["site_id"],
                         "shared_run_ids": shared["run_id"], "shared_frame_paths": shared["frame_path"]},
        "angle_bucket_histograms": angles, "altitude_bucket_histograms": alts,
        "zone_histograms": zone_counts, "anchor_histograms": anchor_counts,
        "anchors": [vars(anchor) for anchor in anchors], "runs": runs,
        "site_definition": "Independent lighting, camera and sensor realizations of the canonical USD geometry",
        "latent_phys_target_order": ["mu", "stiffness_raw_N_m", "moisture", "slip_risk"],
        "hazard_label_embodiment": "heavy_wheeled",
    }


def _render(args, staging, out, pre_init, started):
    global np, Image, ImageDraw, Gf, Sdf, Usd, UsdGeom, UsdLux
    global binary_erosion, sobel, lookat_euler_basis, apply_thermal_aov_postproc

    sys.path.insert(0, str(PROJECT_ROOT))
    from blender.scene_manifest_schema import load_scene_manifest, lookat_euler_basis
    from envs.sensors_multimodal import apply_thermal_aov_postproc
    import numpy as np
    from PIL import Image, ImageDraw
    from scipy.ndimage import binary_erosion, sobel
    from u_physreuse.sim.universal_scene import UniversalSceneSpec

    load_scene_manifest(args.manifest)
    spec = UniversalSceneSpec.load_json(args.manifest)
    hdri = (PROJECT_ROOT / "assets/skies/kloofendal_48d_partly_cloudy_4k.hdr").resolve(strict=True)
    usd_path = args.usd_path.resolve(strict=True)
    if not usd_path.is_file():
        raise ValueError(f"USD stage is not a file: {usd_path}")

    from isaacsim import SimulationApp

    boot = time.perf_counter()
    sim_app = SimulationApp({
        "headless": True, "hide_ui": True, "multi_gpu": False,
        "active_gpu": pre_init["gpus"][0]["index"], "create_new_stage": False,
        "renderer": args.renderer, "anti_aliasing": 1, "denoiser": False,
        "samples_per_pixel_per_frame": args.spp, "width": 512, "height": 384,
    })
    failed = False
    try:
        app_seconds = time.perf_counter() - boot
        import carb
        import omni.replicator.core as rep
        import omni.usd
        from isaacsim.core.version import get_version
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux

        version_info = get_version()
        version = ".".join(map(str, version_info[2:5]))
        if version != "4.5.0":
            raise RuntimeError(f"Expected Isaac Sim 4.5.0, found {version_info}")
        stage_started = time.perf_counter()
        context = omni.usd.get_context()
        if not context.open_stage(str(usd_path)):
            raise RuntimeError(f"Could not open USD stage {usd_path}")
        deadline = time.monotonic() + 180
        while context.get_stage_loading_status()[2] > 0:
            if time.monotonic() >= deadline:
                raise RuntimeError(f"Timed out loading {usd_path}")
            sim_app.update()
        stage = context.get_stage()
        if stage is None or UsdGeom.GetStageUpAxis(stage) != "Z":
            raise RuntimeError("USD stage must be Z-up")
        if not abs(UsdGeom.GetStageMetersPerUnit(stage) - 1.0) < 1e-4:
            raise RuntimeError("USD stage must use meters")
        stage.SetEditTarget(Usd.EditTarget(stage.GetSessionLayer()))

        settings = carb.settings.get_settings()
        rtx_settings = {
            "/rtx/post/aa/op": 1,
            "/rtx/shadows/enabled": True,
            "/rtx/ambientOcclusion/enabled": True,
            "/rtx/indirectDiffuse/enabled": True,
            "/rtx/reflections/enabled": True,
            "/rtx/directLighting/sampledLighting/enabled": True,
            "/rtx/post/tonemap/op": 6,
            "/rtx/post/tonemap/cm2/exposure": 0.0,
            "/rtx/pathtracing/spp": args.spp,
            "/rtx/pathtracing/totalSpp": args.spp * args.rt_subframes,
            "/rtx/pathtracing/optixDenoiser/enabled": False,
        }
        for key, value in rtx_settings.items():
            settings.set(key, value)
        rep.orchestrator.set_capture_on_play(False)
        lighting = Lighting(stage, hdri)
        aov = ThermalAOV(spec.trap_zones)
        stage_seconds = time.perf_counter() - stage_started
        renderer = RtxCapture(stage, rep, args.rt_subframes)
        try:
            print(f"Rendering five canonical cameras with {args.renderer}", flush=True)
            canonical_started = time.perf_counter()
            parity, camera_seconds = _render_canonical(staging, args.blender_dir, renderer, lighting,
                                                       aov, spec, args.seed)
            canonical_seconds = time.perf_counter() - canonical_started
            dataset_started = time.perf_counter()
            dataset = None
            if not args.canonical_only:
                anchors = _build_anchors(stage, spec.trap_zones)
                dataset = _render_dataset(staging, renderer, lighting, aov, spec, anchors, args)
            dataset_seconds = time.perf_counter() - dataset_started if dataset is not None else None
            post_render = _host_audit()
        finally:
            renderer.close()

        previews = sorted(set((staging / "previews").glob("*.png")) |
                          set((staging / "canonical").glob("*_preview.png")))
        report = {
            "schema_version": "isaac45_tier2_rtx_v1", "isaac_sim_version": version,
            "canonical_only": args.canonical_only, "scene_id": spec.scene_id,
            "usd_path": str(usd_path), "scene_manifest": str(args.manifest.resolve()),
            "renderer": args.renderer, "spp_per_subframe": args.spp,
            "rt_subframes": args.rt_subframes, "rtx_settings": rtx_settings,
            "seed": args.seed, "thermal_encoding": "centikelvin_uint16",
            "pre_init": pre_init, "post_render": post_render, "min_free_vram_mib": args.min_free_vram_mb,
            "timings_s": dict(startup=app_seconds, stage=stage_seconds, canonical=canonical_seconds,
                              canonical_per_camera=camera_seconds, dataset=dataset_seconds,
                              total=time.perf_counter() - started),
            "canonical_parity": parity, "dataset": dataset,
            "previews": [dict(path=p.relative_to(staging).as_posix(), bytes=p.stat().st_size) for p in previews],
        }
        # Publish atomically BEFORE sim_app.close() because Kit fastShutdown may terminate the process.
        (staging / "isaac45_tier2_manifest.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )
        _publish(staging, out)
        shutil.rmtree(staging, ignore_errors=True)
        print(f"Wrote {out / 'isaac45_tier2_manifest.json'}", flush=True)
    except Exception:
        failed = True
        traceback.print_exc()
        sys.stderr.flush()
        raise
    finally:
        sim_app.close()
        if failed:
            os._exit(1)

    return report


def _publish(staging, out):
    manifest_name = "isaac45_tier2_manifest.json"
    files = [p.relative_to(staging) for p in staging.rglob("*") if p.is_file()]
    files.sort(key=lambda p: (p.name == manifest_name, p.as_posix()))
    for relative in files:
        dest = out / relative
        _resolve_safe_nas_dir(dest.parent)
        if dest.is_symlink() or (dest.exists() and not dest.is_file()):
            raise ValueError(f"Unsafe output file: {dest}")
    # A completed manifest is the publication marker.
    (out / manifest_name).unlink(missing_ok=True)
    for relative in files:
        dest = out / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        os.replace(staging / relative, dest)


def main():
    started = time.perf_counter()
    parser = _parser()
    args = parser.parse_args()
    if args.min_free_vram_mb < 4096:
        parser.error("--min-free-vram-mb must be at least 4096 MiB")
    if not 1 <= args.spp <= 32 or args.rt_subframes < 1 or args.seed < 0:
        parser.error("Require 1–32 spp, positive rt-subframes, and a nonnegative seed")
    if not args.canonical_only and (args.num_sites < 2 or args.runs_per_site < 1):
        parser.error("Full mode requires at least two sites and one run per site")
    try:
        out = _resolve_safe_nas_dir(args.out_dir)
        if not NAS_ROOT.is_dir():
            raise ValueError(f"NAS root is unavailable: {NAS_ROOT}")
        existing = next(path for path in (out, *out.parents) if path.exists())
        if existing.stat().st_dev == Path("/").stat().st_dev:
            raise ValueError(f"Output path is on the root filesystem: {out}")
        pre_init = _host_audit()
        gpu = pre_init["gpus"][0]
        if gpu["free_mib"] < args.min_free_vram_mb:
            raise ValueError(f"GPU {gpu['index']} has {gpu['free_mib']} MiB free, "
                             f"minimum is {args.min_free_vram_mb} MiB")
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        print(f"Pre-init guardrail failed: {exc}", file=sys.stderr)
        return 2

    out.mkdir(parents=True, exist_ok=True)
    _resolve_safe_nas_dir(out)
    fd = os.open(out, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with tempfile.TemporaryDirectory(prefix=".tier2-staging-", dir=out) as temp:
            staging = Path(temp)
            _render(args, staging, out, pre_init, started)
    finally:
        os.close(fd)
    return 0


if __name__ == "__main__":
    sys.exit(main())
