#!/usr/bin/env python3
"""Render the U-PhysReuse paper figures with the NAS mujoco332_cpu Python."""
from __future__ import annotations

import argparse
import copy
import csv
from decimal import Decimal, ROUND_HALF_UP
import fcntl
import json
import math
import os
from itertools import combinations, product
from pathlib import Path
import subprocess
import sys

# Imports from this repository must never create bytecode in the checkout.
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

from blender.scene_manifest_schema import (
    hfov_to_focal_length_mm,
    load_scene_manifest,
    lookat_euler_basis,
)

NAS = Path("/mnt/nas/zhiweiw")
SCRATCH = NAS / "scratch/paper_figures"
BLENDER = NAS / "tools/blender/current/blender"
IMPORTER = ROOT / "blender/import_u_physreuse_scene.py"
DEFAULT_MANIFEST = ROOT / "assets/u_physreuse/scenes/cross_umwelt_offroad_v1.scene.json"
DEFAULT_COHORT_YAML = ROOT / "configs/u_physreuse/embodiment_cohort.yaml"
DEFAULT_OUTPUT = ROOT / "assets/u_physreuse/renders"
TRAPS_OUTPUT = "fig_4traps_rgb_vs_lwir_plate.png"
COHORT_OUTPUT = "fig_robot_cohort_lineup.png"
MIN_K, MAX_K = 291.0, 300.5
INK, BORDER = "#1A1F2B", "#D8DEE7"
BLUE, AMBER = "#2563EB", "#D97706"
UP = (0, 0, 1)
TRAP_TITLES = (
    "Trap 1: Vegetation Compliance",
    "Trap 2: Bare Soil Bearing",
    "Trap 3: Granular Slope (17.5 deg)",
    "Trap 4: Corridor Overview & Drift",
)
TRAP_ZONES = (
    ("trap1_zoneB_rigid_shrub", "trap1_zoneA_compliant_sedge"),
    ("trap2_zoneB_saturated_mud", "trap2_zoneA_dry_crust"),
    ("trap3_zoneB_loose_scree", "trap3_zoneA_compacted_gravel"),
    ("trap4_composite_drift_corridor",),
)
ROBOTS = (
    ("jackal", "tracked_rover_light", "Jackal J100", "Light Rover", "Train/ID", (1.9, 4.05, 0), BLUE),
    ("go2", "go2_edu_scout", "Unitree Go2", "Light Quadruped", "Train/ID", (2.25, 2.55, 0), BLUE),
    ("husky", "sc2i_agv_4wd4ws", "Husky A200", "Medium 4WD UGV", "Train/ID", (2.45, 0.95, 0), BLUE),
    ("anymal", "quadruped_medium_anymalc", "ANYmal-C", "Medium Quadruped", "Train/ID", (2.45, -0.75, 0), BLUE),
    ("b2", "heavy_b2_quadruped_ood_extrap", "Unitree B2", "Heavy Quadruped", "OOD Extrap", (2.2, -2.45, 0), AMBER),
    ("warthog", "heavy_warthog_ugv_ood_extrap", "Warthog W200", "Heavy UGV", "OOD Extrap", (1.75, -4.45, 0), AMBER),
)


def load_cohort_masses(cohort_yaml=DEFAULT_COHORT_YAML):
    raw = yaml.safe_load(Path(cohort_yaml).read_text(encoding="utf-8"))
    embodiments = raw.get("embodiments") if isinstance(raw, dict) else None
    if not isinstance(embodiments, dict):
        raise ValueError(f"Invalid embodiment cohort YAML: {cohort_yaml}")
    masses = {}
    for _, embodiment, *_ in ROBOTS:
        entry = embodiments.get(embodiment)
        mu = entry.get("mu_16d") if isinstance(entry, dict) else None
        if (not isinstance(mu, list) or not mu or isinstance(mu[0], bool)
                or not isinstance(mu[0], (int, float)) or not math.isfinite(mu[0]) or mu[0] <= 0):
            raise ValueError(f"Missing finite positive mu_16d[0] mass for {embodiment} in {cohort_yaml}")
        masses[embodiment] = float(mu[0])
    return masses

# Matplotlib's 256-sample Inferno colormap (CC0), quantized to RGB8.
INFERNO = bytes.fromhex(
    "00000401000501010601010802010a02020c02020e03021004031204031405041706041907051b08051d09061f0a0722"
    "0b07240c08260d08290e092b10092d110a30120a32140b34150b37160b39180c3c190c3e1b0c411c0c431e0c451f0c48"
    "210c4a230c4c240c4f260c51280b53290b552b0b572d0b592f0a5b310a5c320a5e340a5f3609613809623909633b0964"
    "3d09653e0966400a67420a68440a68450a69470b6a490b6a4a0c6b4c0c6b4d0d6c4f0d6c510e6c520e6d540f6d550f6d"
    "57106e59106e5a116e5c126e5d126e5f136e61136e62146e64156e65156e67166e69166e6a176e6c186e6d186e6f196e"
    "71196e721a6e741a6e751b6e771c6d781c6d7a1d6d7c1d6d7d1e6d7f1e6c801f6c82206c84206b85216b87216b88226a"
    "8a226a8c23698d23698f24699025689225689326679526679727669827669a28659b29649d29649f2a63a02a63a22b62"
    "a32c61a52c60a62d60a82e5fa92e5eab2f5ead305dae305cb0315bb1325ab3325ab43359b63458b73557b93556ba3655"
    "bc3754bd3853bf3952c03a51c13a50c33b4fc43c4ec63d4dc73e4cc83f4bca404acb4149cc4248ce4347cf4446d04545"
    "d24644d34743d44842d54a41d74b3fd84c3ed94d3dda4e3cdb503bdd513ade5238df5337e05536e15635e25734e35933"
    "e45a31e55c30e65d2fe75e2ee8602de9612bea632aeb6429eb6628ec6726ed6925ee6a24ef6c23ef6e21f06f20f1711f"
    "f1731df2741cf3761bf37819f47918f57b17f57d15f67e14f68013f78212f78410f8850ff8870ef8890cf98b0bf98c0a"
    "f98e09fa9008fa9207fa9407fb9606fb9706fb9906fb9b06fb9d07fc9f07fca108fca309fca50afca60cfca80dfcaa0f"
    "fcac11fcae12fcb014fcb216fcb418fbb61afbb81dfbba1ffbbc21fbbe23fac026fac228fac42afac62df9c72ff9c932"
    "f9cb35f8cd37f8cf3af7d13df7d340f6d543f6d746f5d949f5db4cf4dd4ff4df53f4e156f3e35af3e55df2e661f2e865"
    "f2ea69f1ec6df1ed71f1ef75f1f179f2f27df2f482f3f586f3f68af4f88ef5f992f6fa96f8fb9af9fc9dfafda1fcffa4"
)


def checked_path(path, root=NAS):
    resolved = Path(path).expanduser().resolve()
    if root not in resolved.parents:
        raise ValueError(f"Path must be inside {root}: {resolved}")
    return resolved


def scratch_path(path):
    return checked_path(SCRATCH / path, SCRATCH)


def blender_environment():
    locations = {
        "TMPDIR": "tmp", "TEMP": "tmp", "TMP": "tmp",
        "XDG_CACHE_HOME": "cache", "BLENDER_USER_CACHE": "cache/blender",
        "XDG_CONFIG_HOME": "config", "BLENDER_USER_RESOURCES": "blender_user",
        "CUDA_CACHE_PATH": "cache/cuda", "OPTIX_CACHE_PATH": "cache/optix",
        "XDG_DATA_HOME": "data", "XDG_STATE_HOME": "state",
    }
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    for key, location in locations.items():
        path = scratch_path(location)
        path.mkdir(parents=True, exist_ok=True)
        env[key] = str(path)
    # The importer stages textures below its NAS_SCRATCH constant.
    scratch_path("blender_cache/staged_textures").mkdir(parents=True, exist_ok=True)
    return env


def select_gpu(min_vram_mb, env):
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,uuid,memory.free", "--format=csv,noheader,nounits"],
            check=True, capture_output=True, text=True, timeout=10, env=env,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"GPU query unavailable: {exc}", file=sys.stderr)
        return None
    devices = {
        int(index): (uuid, int(free))
        for index, uuid, free in csv.reader(result.stdout.splitlines(), skipinitialspace=True)
        if index.strip().isdecimal() and free.strip().isdecimal()
    }
    visible = env.get("CUDA_VISIBLE_DEVICES")
    allowed = set(devices)
    if visible is not None:
        allowed = set()
        for token in visible.split(","):
            token = token.strip()
            if token.isdecimal():
                allowed.add(int(token))
            elif token.startswith("GPU-"):
                matches = [idx for idx, (uuid, _) in devices.items() if uuid.startswith(token)]
                if len(matches) != 1:
                    break
                allowed.add(matches[0])
            else:
                break
    best = max(
        ((devices[idx][1], -idx) for idx in allowed & devices.keys()
         if devices[idx][1] >= min_vram_mb),
        default=None,
    )
    return None if best is None else -best[1]


def raw_frame(directory, spec):
    suffix = "_raw16" if spec["modality"] == "lwir_16bit" else ""
    return scratch_path(directory / f"{spec['camera_id']}{suffix}.png")


def render(scene, stem, args, base_env):
    manifest = scratch_path(f"manifests/{stem}.scene.json")
    raw_dir = scratch_path("traps_raw" if stem == "traps_plate" else "cohort_raw")
    metrics = scratch_path(raw_dir / "render_metrics.json")
    frames = [raw_frame(raw_dir, spec) for spec in scene["cameras"]]
    manifest.parent.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(scene, indent=2) + "\n", encoding="utf-8")

    env = base_env.copy()
    gpu = None if args.device == "cpu" else select_gpu(args.min_vram_mb, env)
    device = "cpu" if gpu is None else "auto"
    env["CUDA_VISIBLE_DEVICES"] = "" if gpu is None else str(gpu)
    prefix = ["nice", "-n", "10"] if gpu is None else []
    print(f"{stem}: rendering on {'CPU (nice +10)' if gpu is None else f'GPU {gpu}'}", flush=True)

    # Load the importer unchanged and scope its internally staged textures to paper scratch.
    bootstrap = (
        "import runpy, sys; from pathlib import Path; "
        f"sys.dont_write_bytecode = True; ns = runpy.run_path({str(IMPORTER)!r}); "
        f"build = ns['build_blender_scene']; build.__globals__['NAS_SCRATCH'] = Path({str(SCRATCH)!r}); "
        "build(ns['parse_args'](sys.argv))"
    )
    subprocess.run(
        [*prefix, str(BLENDER), "--background", "--factory-startup", "--disable-autoexec",
         "--python-exit-code", "1", "--python-expr", bootstrap, "--",
         "--manifest", str(manifest), "--render-dir", str(raw_dir), "--samples", str(args.samples),
         "--device", device, "--min-gpu-vram-mb", str(args.min_vram_mb)],
        cwd=scratch_path("tmp"), env=env, check=True,
    )
    recorded = json.loads(metrics.read_text(encoding="utf-8"))["outputs"]
    for spec, path in zip(scene["cameras"], frames):
        if recorded.get(spec["camera_id"]) != str(path) or not path.is_file():
            raise RuntimeError(f"Missing render for {spec['camera_id']}: {path}")
    return frames


def camera(camera_id, pos, target, hfov, resolution, modality="rgb"):
    return dict(camera_id=camera_id, role=camera_id, pos_xyz=pos, lookat_xyz=target,
                up_xyz=UP, hfov_deg=hfov, resolution_wh=resolution, modality=modality)


def camera_basis(spec):
    return np.array(lookat_euler_basis(spec["pos_xyz"], spec["lookat_xyz"], spec["up_xyz"]))


def project(spec, points):
    width, height = spec["resolution_wh"]
    focal_px = width * hfov_to_focal_length_mm(spec["hfov_deg"]) / 36
    local = (np.asarray(points) - spec["pos_xyz"]) @ camera_basis(spec).T
    depth = -local[..., 2]
    if np.any(depth <= 0.05):
        raise ValueError("Projection point is behind the near clipping plane")
    return local[..., :2] / depth[..., None] * (focal_px, -focal_px) + (width / 2, height / 2)


def ground_covered(spec, scene):
    right, up, back = camera_basis(spec)
    width, height = spec["resolution_wh"]
    half_width = 18 / hfov_to_focal_length_mm(spec["hfov_deg"])
    pos = np.array(spec["pos_xyz"])
    # A perspective footprint is a convex quadrilateral when all four rays descend.
    for x, y in product((-1, 1), repeat=2):
        ray = -back + x * half_width * right + y * half_width * height / width * up
        if ray[2] >= 0:
            return False
        gx, gy, _ = pos - ray * pos[2] / ray[2]
        if not (scene["world_x_range_m"][0] < gx < scene["world_x_range_m"][1]
                and scene["world_y_range_m"][0] < gy < scene["world_y_range_m"][1]):
            return False
    return True


def traps_scene(base):
    scene = copy.deepcopy(base)
    poses = [
        ((5.0, 0, 10.5), (12.2, 0, 0.2), 60),
        ((20.5, 0, 12.0), (28.2, 0, 0), 62),
        ((37.0, 0, 11.5), (46.2, 0, 0.45), 64),
    ]
    target = (52.0, 0, 0)
    for pos in ((22, -22, 34), (30, -18, 38), (48, -6, 53)):
        if ground_covered(camera("check", pos, target, 56, (960, 720)), scene):
            poses.append((pos, target, 56))
            break
    else:
        raise ValueError("The corridor view cannot fit within the manifest ground bounds")
    scene["cameras"] = [
        camera(f"trap{index}_{suffix}", *pose, (960, 720), modality)
        for index, pose in enumerate(poses, 1)
        for suffix, modality in (("rgb", "rgb"), ("lwir", "lwir_16bit"))
    ]
    return scene


def box_corners(low, high):
    return list(product(*zip(low, high)))


def cohort_scene(base, cohort_yaml=DEFAULT_COHORT_YAML):
    from u_physreuse.sim.robot_mesh_library import (
        _read_obj, _rotate, build_robot_visuals_manifest, get_robot_mesh_assembly,
    )

    masses = load_cohort_masses(cohort_yaml)
    scene = copy.deepcopy(base)
    spec = camera("cohort_lineup_rgb", (-6.7, -0.55, 2.05), (2.15, -0.55, 0.45), 68, (2400, 1080))
    scene["cameras"] = [spec]
    scene["robot_visuals"] = []
    callouts, bounds = [], []
    for tag, embodiment, name, role, split_label, pos, color in ROBOTS:
        subtitle = f"{role} ({masses[embodiment]:g} kg) | {split_label}"
        assembly = get_robot_mesh_assembly(embodiment)
        visuals = build_robot_visuals_manifest(embodiment, pos, math.radians(-145.0))
        lows, highs, screens = [], [], []
        for part, visual in zip(assembly.parts, visuals):
            vertices, _ = _read_obj(ROOT / part.mesh_rel)
            world = _rotate(visual["quat_wxyz"], vertices * visual["scale_xyz"]) + visual["pos_xyz"]
            lows.append(world.min(axis=0))
            highs.append(world.max(axis=0))
            screens.append(project(spec, world))
            scene["robot_visuals"].append({**visual, "id": f"{tag}_{visual['id']}"})
        low, high = np.min(lows, axis=0), np.max(highs, axis=0)
        bounds.append((name, low, high))
        enclosure = np.concatenate(screens)
        if np.any(enclosure < 0) or np.any(enclosure >= spec["resolution_wh"]):
            raise ValueError(f"{name} is clipped by the hero camera")
        top, bottom = project(spec, [(*pos[:2], high[2] + 0.08), pos])
        # Keep the leader above the projected enclosure, even when perspective
        # makes a closer corner sit higher in the image than the top-center.
        end_y = min(top[1], enclosure[:, 1].min() - 5)
        callouts.append((name, subtitle, color, top, bottom, end_y))

    for (a, low_a, high_a), (b, low_b, high_b) in combinations(bounds, 2):
        gap = np.maximum(0, np.maximum(low_a[:2] - high_b[:2], low_b[:2] - high_a[:2]))
        clearance = np.linalg.norm(gap)
        if clearance <= 0.35:
            raise ValueError(f"{a} and {b} require > 0.35 m clearance, measured {clearance:.3f} m")

    # The supplied scene has no scenery origins in this window. For another
    # manifest, inspect only eligible props and keep those clear of the lineup.
    for key in ("static_boulders", "scenery_instances"):
        scene[key] = [
            item for item in scene.get(key, [])
            if not obstructs_lineup(item, scene, spec, bounds, _read_obj)
        ]
    return scene, callouts


def obstructs_lineup(item, scene, spec, bounds, read_obj):
    x, y, _ = item["pos_xyz"]
    if not (-8 <= x <= 8 and -7 <= y <= 7):
        return False
    mesh = item.get("mujoco_obj_rel") or item.get("mesh_rel")
    if not mesh or Path(mesh).suffix.lower() != ".obj":
        raise ValueError(f"Cannot check lineup obstruction for {item['id']} without an OBJ proxy")
    vertices, _ = read_obj(Path(scene["project_root"]) / mesh)
    angle = item.get("yaw_rad", 0)
    c, s = math.cos(angle), math.sin(angle)
    world = (vertices * item.get("scale_xyz", item.get("scale", 1))) @ np.array(
        [(c, s, 0), (-s, c, 0), (0, 0, 1)]
    ) + item["pos_xyz"]
    low, high = world.min(axis=0), world.max(axis=0)
    front = (world - spec["pos_xyz"]) @ -camera_basis(spec)[2] > 0.05
    screen = project(spec, world[front]) if front.any() else None
    for _, robot_low, robot_high in bounds:
        if np.all(low <= robot_high) and np.all(robot_low <= high):
            return True
        if screen is not None and low[0] < robot_high[0]:
            robot = project(spec, box_corners(robot_low, robot_high))
            if np.all(screen.min(axis=0) <= robot.max(axis=0)) and np.all(robot.min(axis=0) <= screen.max(axis=0)):
                return True
    return False


def font(size, bold=False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/{name}", size)


def read_rgb(path, resolution):
    with Image.open(path) as image:
        if image.size != resolution or image.mode != "RGB":
            raise ValueError(f"Expected an RGB render at {resolution}: {path}")
        return image.copy()


def inferno(kelvin):
    lut = np.frombuffer(INFERNO, dtype=np.uint8).reshape(256, 3)
    index = np.rint(np.clip((kelvin - MIN_K) / (MAX_K - MIN_K), 0, 1) * 255).astype(np.uint8)
    return lut[index]


def thermal_panel(path, size):
    with Image.open(path) as image:
        if image.size != (960, 720) or image.mode not in ("I;16", "I;16B", "I;16L", "I"):
            raise ValueError(f"Expected a 960x720 unsigned 16-bit centikelvin PNG: {path}")
        kelvin = np.asarray(image, dtype=np.float32) / 100
    # Resample scalar temperatures before mapping them through the shared LUT.
    scaled = Image.fromarray(kelvin).resize(size, Image.Resampling.LANCZOS)
    return Image.fromarray(inferno(np.asarray(scaled)))


def trap_annotations(scene):
    zones = {zone["zone_id"]: zone for zone in scene["trap_zones"]}
    b1, a1 = (zones[key] for key in TRAP_ZONES[0])
    b2, a2 = (zones[key] for key in TRAP_ZONES[1])
    b3, a3 = (zones[key] for key in TRAP_ZONES[2])
    corridor = zones[TRAP_ZONES[3][0]]
    start, end = scene["drift_config"]["corridor_x_range_m"]
    physics = (
        (f"Zone B: Rigid Shrub (k={b1['bending_stiffness_n_per_m']:g} N/m)",
         f"Zone A: Pliable Sedge (k={a1['bending_stiffness_n_per_m']:g} N/m)"),
        (f"Zone B: Saturated Mud (mu={b2['surface_mu']:.2f})",
         f"Zone A: Dry Crust (mu={a2['surface_mu']:.2f})"),
        (f"Zone B: Loose Scree (mu={b3['surface_mu']:.2f})",
         f"Zone A: Compacted Gravel (mu={a3['surface_mu']:.2f})"),
        (f"Wet Mud Corridor (x={start:g}-{end:g} m, dT={corridor['thermal_delta_c']:+.1f} K)",),
    )

    def temperature(zone):
        delta = zone["thermal_delta_c"]
        kelvin = Decimal(str(scene["ambient_temp_c"])) + Decimal("273.15") + Decimal(str(delta))
        rounded = kelvin.quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
        return f"{rounded} K ({delta:+.1f} K)"

    thermal = [
        f"Zone B: {temperature(b)} vs Zone A: {temperature(a)}"
        for b, a in ((b1, a1), (b2, a2), (b3, a3))
    ]
    thermal.append(f"Corridor Drift: {temperature(corridor)}")
    return physics, thermal


def pill(image, label, left=None, right=None):
    face = font(19, bold=True)
    width = math.ceil(face.getlength(label)) + 26
    overlay = Image.new("RGBA", (width, 34))
    draw = ImageDraw.Draw(overlay)
    draw.rounded_rectangle((0, 0, width - 1, 33), radius=10, fill=(26, 31, 43, 218))
    draw.text((width / 2, 17), label, font=face, fill="white", anchor="mm")
    image.paste(overlay, (left if left is not None else right - width, 14), overlay)


def vertical_tag(canvas, label, center_x, center_y, height):
    tag = Image.new("RGB", (height, 50), "#F0F3F7")
    ImageDraw.Draw(tag).text((height / 2, 25), label, font=font(23, True), fill=INK, anchor="mm")
    canvas.paste(tag.transpose(Image.Transpose.ROTATE_90),
                 (center_x - 25, center_y - height // 2))


def colorbar(canvas, x, y, height):
    draw = ImageDraw.Draw(canvas)
    draw.text((x, y - 29), "Apparent Temp (K)", fill=INK, font=font(17, True))
    canvas.paste(Image.fromarray(inferno(np.linspace(MAX_K, MIN_K, height)[:, None]))
                 .resize((24, height), Image.Resampling.NEAREST), (x, y))
    draw.rectangle((x, y, x + 23, y + height - 1), outline=INK)
    for kelvin in (MAX_K, 300, 298, 295, 292, MIN_K):
        row = y + round((MAX_K - kelvin) / (MAX_K - MIN_K) * (height - 1))
        draw.line((x + 24, row, x + 32, row), fill=INK, width=2)
        draw.text((x + 39, row), f"{kelvin:g} K ({kelvin - 273.15:.1f} C)",
                  fill=INK, font=font(17), anchor="lm")


def compose_traps(scene, frames):
    w, h, gap, left = 640, 480, 18, 76
    rgb_y, thermal_y = 162, 668
    after_panels = left + 4 * w + 3 * gap
    canvas = Image.new("RGB", (after_panels + 232, 1210), "white")
    draw = ImageDraw.Draw(canvas)
    title = "U-PhysReuse: Visual-Geometric Isomorphism in RGB vs. Physical Separability in 16-bit LWIR"
    draw.text((left, 24), title, font=font(37, True), fill=INK)
    draw.line((left, 79, after_panels, 79), fill=BORDER, width=2)
    physics, thermal = trap_annotations(scene)
    vertical_tag(canvas, "Cycles RGB", 34, rgb_y + h // 2, h)
    vertical_tag(canvas, "16-bit H30T LWIR", 34, thermal_y + h // 2, h)

    for index, title in enumerate(TRAP_TITLES):
        x = left + index * (w + gap)
        draw.text((x, 93), title, font=font(25, True), fill=INK)
        draw.text((x, 128), " | ".join(physics[index]), font=font(17), fill=INK)
        rgb = read_rgb(frames[2 * index], (960, 720)).resize((w, h), Image.Resampling.LANCZOS)
        if index < 3:
            pill(rgb, "Zone B (Hazard)", left=14)
            pill(rgb, "Zone A (Safe)", right=w - 14)
        else:
            trigger = scene["drift_config"]["drift_trigger_x_m"]
            pill(rgb, f"Drift Trigger x={trigger:g} m", left=14)
        canvas.paste(rgb, (x, rgb_y))
        canvas.paste(thermal_panel(frames[2 * index + 1], (w, h)), (x, thermal_y))
        for y in (rgb_y, thermal_y):
            draw.rectangle((x - 1, y - 1, x + w, y + h), outline=BORDER)
        draw.text((x + w / 2, thermal_y + h + 23), thermal[index],
                  font=font(19), fill=INK, anchor="mm")
    colorbar(canvas, after_panels + 27, thermal_y + 53, 390)
    return canvas


def compose_cohort(frame, callouts):
    width, height = 2400, 1080
    margin, header, footer = 28, 192, 78
    canvas = Image.new("RGB", (width + 2 * margin, height + header + footer), "white")
    canvas.paste(read_rgb(frame, (width, height)), (margin, header))
    draw = ImageDraw.Draw(canvas)
    draw.text((margin, 19), "U-PhysReuse: Robot Cohort Lineup", fill=INK, font=font(42, True))
    draw.line((margin, 85, margin + width, 85), fill=BORDER, width=2)
    draw.rectangle((margin - 1, header - 1, margin + width, header + height), outline=BORDER)

    # Sort by the projected feet. Leader lines preserve this left-to-right order.
    ordered = sorted(callouts, key=lambda item: item[4][0])
    card_width = 383
    for index, (name, subtitle, color, top, _, end_y) in enumerate(ordered):
        left = margin + index * (width - card_width) / (len(ordered) - 1)
        center = left + card_width / 2
        anchor = (margin + top[0], header + end_y)
        elbow = (anchor[0], header)
        draw.line([(center, 172), elbow, anchor], fill="white", width=6)
        draw.line([(center, 172), elbow, anchor], fill=color, width=3)
        ax, ay = anchor
        draw.ellipse((ax - 4, ay - 4, ax + 4, ay + 4), fill=color, outline="white", width=1)
        draw.rounded_rectangle((left, 100, left + card_width, 172), radius=10,
                               fill="#F7F9FC", outline=BORDER, width=2)
        draw.rounded_rectangle((left + 12, 112, left + 19, 160), radius=3, fill=color)
        draw.text((left + 30, 108), name, fill=INK, font=font(27, True))
        draw.text((left + 30, 142), subtitle, fill=INK, font=font(16))

    y = header + height + 19
    x = margin
    legend_font = font(20, True)
    for label, color in (("Train / In-Distribution Cohort", BLUE),
                         ("Zero-Shot OOD Extrapolation Cohort", AMBER)):
        badge_width = math.ceil(legend_font.getlength(label)) + 57
        draw.rounded_rectangle((x, y, x + badge_width, y + 39), radius=12,
                               fill="#F7F9FC", outline=BORDER)
        draw.rounded_rectangle((x + 12, y + 13, x + 29, y + 26), radius=5, fill=color)
        draw.text((x + 40, y + 19), label, fill=INK, font=legend_font, anchor="lm")
        x += badge_width + 16
    return canvas


MAX_FIGURE_BYTES = 1_800_000  # Strictly < 1.8 MB (< 2 MB remote-view cap)


def save_figure(image, output, max_bytes=MAX_FIGURE_BYTES):
    # Keep the PNG encoder's work file in NAS scratch and publish only after success.
    staging = scratch_path(f"tmp/{output.name}")
    scales = (1.0, 0.92, 0.85, 0.78, 0.72, 0.66, 0.60, 0.55, 0.50)
    candidate = image
    for scale in scales:
        if scale < 1.0:
            w = max(1, round(image.width * scale))
            h = max(1, round(image.height * scale))
            candidate = image.resize((w, h), Image.Resampling.LANCZOS)
        candidate.save(staging, format="PNG", optimize=True, compress_level=9, dpi=(300, 300))
        size = staging.stat().st_size
        if size <= max_bytes:
            staging.replace(output)
            print(f"{output} ({candidate.width}x{candidate.height}, {size:,} B)", flush=True)
            return
    staging.unlink(missing_ok=True)
    raise RuntimeError(f"Could not compress {output.name} under {max_bytes:,} B")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--device", choices=("auto", "cpu", "gpu", "optix", "cuda"), default="auto",
                        help="CPU forces nice CPU rendering. GPU modes use guarded Blender auto.")
    parser.add_argument("--min-vram-mb", type=int, default=4096)
    parser.add_argument("--only", choices=("all", "traps", "cohort"), default="all")
    parser.add_argument("--cohort-yaml", type=Path, default=DEFAULT_COHORT_YAML)
    parser.add_argument("--reuse-render", action="store_true",
                        help="Reuse existing raw scratch render frames and re-composite labels only.")
    parser.add_argument("--max-bytes", type=int, default=MAX_FIGURE_BYTES,
                        help="Maximum PNG size in bytes (default 1,800,000 B < 1.8 MB).")
    args = parser.parse_args(argv)
    if args.min_vram_mb < 4096:
        parser.error("--min-vram-mb must be at least 4096")
    if args.samples < 1:
        parser.error("--samples must be positive")
    if args.max_bytes < 100_000:
        parser.error("--max-bytes must be at least 100000")

    try:
        out_dir = checked_path(args.out_dir)
        want_traps, want_cohort = args.only != "cohort", args.only != "traps"
        traps_output = checked_path(out_dir / TRAPS_OUTPUT, out_dir) if want_traps else None
        cohort_output = checked_path(out_dir / COHORT_OUTPUT, out_dir) if want_cohort else None
        checked_path(SCRATCH, NAS / "scratch")
        if SCRATCH.resolve() != SCRATCH:
            raise ValueError(f"Scratch root must resolve to {SCRATCH}")
        SCRATCH.mkdir(parents=True, exist_ok=True)
        # Fixed manifest and render names are shared by concurrent invocations.
        with scratch_path("render.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            env = blender_environment()
            manifest_path = args.manifest.resolve()
            base = load_scene_manifest(manifest_path)
            project = Path(base["project_root"]).expanduser() if base.get("project_root") else ROOT
            if not project.is_absolute():
                project = (Path.cwd() / project).resolve()
            base["project_root"] = str(project if project.is_dir() else ROOT)
            out_dir.mkdir(parents=True, exist_ok=True)
            if want_traps:
                scene = traps_scene(base)
                cached_traps = [
                    scratch_path(
                        f"traps_raw/{cam['camera_id']}{'_raw16' if cam.get('modality') == 'lwir_16bit' else ''}.png"
                    )
                    for cam in scene["cameras"]
                ]
                if args.reuse_render and all(p.is_file() for p in cached_traps):
                    frames = cached_traps
                else:
                    frames = render(scene, "traps_plate", args, env)
                save_figure(compose_traps(scene, frames), traps_output, max_bytes=args.max_bytes)
            if want_cohort:
                scene, callouts = cohort_scene(base, cohort_yaml=args.cohort_yaml)
                cached = scratch_path("cohort_raw/cohort_lineup_rgb.png")
                if args.reuse_render and cached.is_file():
                    frame = cached
                else:
                    frame, = render(scene, "cohort_lineup", args, env)
                save_figure(compose_cohort(frame, callouts), cohort_output, max_bytes=args.max_bytes)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
