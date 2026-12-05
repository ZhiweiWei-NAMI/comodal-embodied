#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project_dir="$(dirname -- "$script_dir")"
manifest="$project_dir/assets/u_physreuse/scenes/cross_umwelt_offroad_v1.scene.json"
render_dir="$project_dir/assets/u_physreuse/renders/blender_smoke"
export_blend=
export_usd=
export_glb=
metrics=
samples=32
device=auto
min_vram_mb=4096

usage() {
    cat <<'HELP'
Usage: render_verification.sh [--manifest PATH] [--render-dir|--out-dir DIR]
       [--export-blend PATH] [--export-usd PATH] [--export-glb PATH]
       [--metrics-json PATH] [--samples N]
       [--device auto|cpu|gpu|optix|cuda] [--min-vram-mb N]
HELP
}

while (($#)); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --manifest|--render-dir|--out-dir|--export-blend|--export-usd|--export-glb|--metrics-json|--samples|--device|--min-vram-mb)
            if (($# < 2)) || [[ -z "$2" || "$2" == --* ]]; then
                printf 'Missing value for %s\n' "$1" >&2
                exit 2
            fi
            case "$1" in
                --manifest) manifest="$2" ;;
                --render-dir|--out-dir) render_dir="$2" ;;
                --export-blend) export_blend="$2" ;;
                --export-usd) export_usd="$2" ;;
                --export-glb) export_glb="$2" ;;
                --metrics-json) metrics="$2" ;;
                --samples) samples="$2" ;;
                --device) device="$2" ;;
                --min-vram-mb) min_vram_mb="$2" ;;
            esac
            shift 2
            ;;
        *) printf 'Unknown option %s\n' "$1" >&2; usage >&2; exit 2 ;;
    esac
done

case "$device" in
    auto|cpu|gpu|optix|cuda) ;;
    *) printf 'Invalid device %s\n' "$device" >&2; exit 2 ;;
esac
if [[ ! "$samples" =~ ^[1-9][0-9]*$ || ! "$min_vram_mb" =~ ^[0-9]+$ ]]; then
    printf 'Samples must be a positive integer and minimum VRAM must be a nonnegative integer.\n' >&2
    exit 2
fi

# Normalize leading zeros before comparing decimal values in Bash.
min_vram_mb="${min_vram_mb#"${min_vram_mb%%[!0]*}"}"
if (( ${#min_vram_mb} < 4 )) || { (( ${#min_vram_mb} == 4 )) && [[ "$min_vram_mb" < 4096 ]]; }; then
    printf '%s\n' '--min-vram-mb must be at least 4096 MiB' >&2
    exit 2
fi

export TMPDIR=/mnt/nas/zhiweiw/scratch/downloads
export TEMP="$TMPDIR" TMP="$TMPDIR"
export XDG_CACHE_HOME=/mnt/nas/zhiweiw/scratch/blender_cache
export BLENDER_USER_CACHE=/mnt/nas/zhiweiw/scratch/blender_cache
export XDG_CONFIG_HOME="$XDG_CACHE_HOME/config"
export BLENDER_USER_RESOURCES="$XDG_CACHE_HOME/verification_user"
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export OPTIX_CACHE_PATH="$XDG_CACHE_HOME/optix"
export PYTHONDONTWRITEBYTECODE=1
export_blend="${export_blend:-$render_dir/scene.blend}"
export_usd="${export_usd:-$render_dir/scene.usda}"
export_glb="${export_glb:-$render_dir/scene.glb}"
metrics="${metrics:-$render_dir/render_metrics.json}"

resolved_paths="$(python3 -B - "$script_dir" "$render_dir" "$export_blend" "$export_usd" "$export_glb" "$metrics" <<'PYCODE'
import shlex
import sys
from argparse import Namespace

sys.path.insert(0, sys.argv[1])
from import_u_physreuse_scene import _configure_scratch, _validate_destinations

fields = ("render_dir", "export_blend", "export_usd", "export_glb", "metrics_json")
args = Namespace(**dict(zip(fields, sys.argv[2:])))
try:
    _validate_destinations(args)
except (ValueError, OSError, RuntimeError) as exc:
    print(exc, file=sys.stderr)
    raise SystemExit(2)
_configure_scratch()
# Emit Bash assignments with shell-quoted values so paths can contain newlines.
for field, variable in zip(fields, (*fields[:-1], "metrics")):
    print(f"{variable}={shlex.quote(getattr(args, field))}")
PYCODE
)"
eval "$resolved_paths"

if [[ -v BLENDER_BIN ]]; then
    blender_bin="$BLENDER_BIN"
else
    blender_bin=/mnt/nas/zhiweiw/tools/blender/current/blender
    if [[ ! -x "$blender_bin" ]]; then
        blender_bin="$(command -v blender || true)"
    fi
fi
if [[ -n "$blender_bin" && "$blender_bin" != */* ]]; then
    blender_bin="$(command -v -- "$blender_bin" || true)"
fi
if [[ ! -f "$blender_bin" || ! -x "$blender_bin" ]]; then
    printf 'Blender executable not found: %s\n' "$blender_bin" >&2
    exit 1
fi
"$blender_bin" --version

launch_device="$device"
launcher=()
if [[ "$device" != cpu ]]; then
    best_idx=
    if command -v nvidia-smi >/dev/null; then
        if ! best_idx="$(python3 - "$script_dir" "$min_vram_mb" <<'PY'
import sys

sys.path.insert(0, sys.argv[1])
from import_u_physreuse_scene import _select_gpu

selected = _select_gpu(int(sys.argv[2]))
if selected is not None:
    print(selected[1])
PY
        )"; then
            best_idx=
        fi
    fi
    if [[ -n "$best_idx" ]]; then
        export CUDA_VISIBLE_DEVICES="$best_idx"
        printf 'Selected GPU %s with at least %s MiB free.\n' "$best_idx" "$min_vram_mb"
    else
        printf 'No eligible GPU with %s MiB free. Running on CPU with nice -n 10.\n' "$min_vram_mb"
        launch_device=cpu
    fi
fi
if [[ "$launch_device" == cpu ]]; then
    launcher=(nice -n 10)
fi

"${launcher[@]}" "$blender_bin" --background --factory-startup --python-exit-code 1 \
    --python "$script_dir/import_u_physreuse_scene.py" -- \
    --manifest "$manifest" --render-dir "$render_dir" \
    --export-blend "$export_blend" --export-usd "$export_usd" --export-glb "$export_glb" \
    --device "$launch_device" --min-gpu-vram-mb "$min_vram_mb" --samples "$samples" \
    --metrics-json "$metrics"

python3 - "$script_dir" "$manifest" "$render_dir" "$export_blend" "$export_usd" "$export_glb" "$metrics" <<'PY'
import json
import math
from pathlib import Path
from urllib.parse import quote
import re
import statistics
import struct
import sys

sys.path.insert(0, sys.argv[1])
from import_u_physreuse_scene import (
    USD_CAMERA, _decode_png, _read_glb, _read_gray16_png, _staged_texture_name, resolve_asset_path,
)

manifest_path, render_dir, blend, usd, glb, metrics_path = map(Path, sys.argv[2:])


def require_file(path):
    if not path.is_file() or path.stat().st_size == 0:
        raise SystemExit(f"Missing or empty output: {path}")


for path in (blend, usd, glb, metrics_path):
    require_file(path)
manifest = json.loads(manifest_path.read_text())
metrics = json.loads(metrics_path.read_text())
for kind, path in (("blend", blend), ("usd", usd), ("glb", glb)):
    if metrics["exports"].get(kind) != str(path.resolve()):
        raise SystemExit(f"Export missing from render metrics: {path}")
if metrics.get("lwir_encoding") != "centikelvin_uint16":
    raise SystemExit("Render metrics must identify LWIR encoding as centikelvin_uint16")

materials = manifest["materials"]
usd_cameras = None
if usd.suffix.lower() == ".usda":
    usd_text = usd.read_text(encoding="utf-8")
    texture_paths = set(re.findall(r"asset inputs:file\s*=\s*@([^@]+)@", usd_text))
    texture_names = {}
    for texture_path in texture_paths:
        name = Path(texture_path).name
        if name in {"diffuse.jpg", "rough.jpg", "nor_gl.jpg"} or name in texture_names:
            raise SystemExit(f"Non-unique texture filename in {usd}: {texture_path}")
        texture_names[name] = texture_path
        if not (usd.parent / texture_path).is_file():
            raise SystemExit(f"Missing USD texture: {texture_path}")
    usd_material = re.compile(r'^([ \t]*)def Material "([^"]+)"[^\n]*\n(.*?)^\1}', re.M | re.S)
    for _, name, body in usd_material.findall(usd_text):
        if not name.startswith("UPhys_PBR_"):
            continue
        material_id = name[len("UPhys_PBR_"):]
        feathered = material_id.endswith("_feathered")
        if feathered:
            material_id = material_id[:-len("_feathered")]
        if material_id not in materials:
            continue
        bound_textures = {Path(path).name for path in re.findall(r"asset inputs:file\s*=\s*@([^@]+)@", body)}
        for kind in ("diffuse", "roughness", "normal_gl"):
            rel = materials[material_id].get(f"{kind}_rel")
            source = resolve_asset_path(manifest, rel, manifest_path) if rel else None
            if feathered and (kind == "diffuse" or (source and source.is_file())):
                expected = f"UPhys_{quote(material_id, safe='')}_feathered_{kind}.png"
            elif source and source.is_file():
                expected = _staged_texture_name(material_id, kind, source)
            else:
                continue
            if expected not in bound_textures:
                raise SystemExit(f"Missing distinct texture {expected} in USD material {name}")
        if feathered:
            diffuse_name = f"UPhys_{quote(material_id, safe='')}_feathered_diffuse.png"
            shader_pattern = r'^([ \t]*)def Shader "([^"]+)"[^\n]*\n(.*?)^\1}'
            texture_shaders = {
                shader for _, shader, shader_body in re.findall(shader_pattern, body, re.M | re.S)
                if any(Path(path).name == diffuse_name for path in
                       re.findall(r"asset inputs:file\s*=\s*@([^@]+)@", shader_body))
            }
            connected = set(re.findall(r"float inputs:opacity\.connect\s*=\s*<[^>]+/([^/<>]+)\.outputs:a>", body))
            if not texture_shaders & connected:
                raise SystemExit(f"Missing feathered diffuse alpha connection in USD material {name}")

    usd_cameras = {cid: body for _, cid, body in USD_CAMERA.findall(usd_text)}

gltf, chunks = _read_glb(glb)
expected_feathered = set()
for zone in manifest.get("trap_zones", []):
    geometry_type = zone["geometry_type"]
    if geometry_type in ("vegetation_canopy", "flat_patch", "drift_corridor"):
        bed_mid = ("grass_bed" if geometry_type == "vegetation_canopy" and "grass_bed" in materials
                   else zone["material_id"])
        expected_feathered.add(f"UPhys_PBR_{bed_mid}_feathered")

materials_by_name = {material.get("name"): material for material in gltf.get("materials", [])}
for name in sorted(expected_feathered):
    if name not in materials_by_name:
        raise SystemExit(f"Missing GLB feathered material {name}")
    material = materials_by_name[name]
    if material.get("alphaMode") != "BLEND":
        raise SystemExit(f"GLB feathered material {name} must use alphaMode BLEND")
    try:
        index = material["pbrMetallicRoughness"]["baseColorTexture"]["index"]
        image = gltf["images"][gltf["textures"][index]["source"]]
        view = gltf["bufferViews"][image["bufferView"]]
        size, kind = struct.unpack_from("<I4s", chunks)
        start = view.get("byteOffset", 0)
        end = start + view["byteLength"]
        if kind != b"BIN\0" or view["buffer"] != 0 or not 0 <= start < end <= size:
            raise ValueError("Invalid embedded base-color texture")
        _, _, stride, pixels = _decode_png(
            chunks[8 + start:8 + end], name, {(8, 4): 2, (8, 6): 4},
        )
        alpha = pixels[stride - 1::stride]
        if min(alpha) == 255 or max(alpha) == 0:
            raise ValueError("Base-color alpha lacks non-trivial feathering")
    except (KeyError, IndexError, ValueError, struct.error) as exc:
        raise SystemExit(f"Invalid GLB BLEND material {name}: {exc}") from exc

glb_cameras = {camera.get("name"): camera for camera in gltf.get("cameras", [])}
for camera in manifest["cameras"]:
    cid = camera["camera_id"]
    width, height = camera["resolution_wh"]
    aspect = width / height
    if usd_cameras is not None:
        usd_body = usd_cameras.get(cid, "")
        apertures = dict(re.findall(r"float (horizontalAperture|verticalAperture)\s*=\s*(\S+)", usd_body))
        if len(apertures) != 2 or not math.isclose(
                float(apertures["verticalAperture"]), float(apertures["horizontalAperture"]) / aspect,
                rel_tol=0, abs_tol=1e-4):
            raise SystemExit(f"Incorrect or missing USD camera apertures for {cid}")
    perspective = glb_cameras.get(cid, {}).get("perspective", {})
    yfov = 2.0 * math.atan(math.tan(math.radians(camera["hfov_deg"]) / 2) / aspect)
    for key, expected in (("aspectRatio", aspect), ("yfov", yfov)):
        if not math.isclose(perspective.get(key, math.nan), expected, rel_tol=0, abs_tol=1e-4):
            raise SystemExit(f"Incorrect or missing GLB camera {key} for {cid}")

timings = metrics["per_camera_seconds"]
for camera in manifest["cameras"]:
    camera_id = camera["camera_id"]
    modality = camera.get("modality", "rgb")
    if modality == "rgb":
        path, depth, color_type = render_dir / f"{camera_id}.png", 8, 2
    elif modality == "lwir_16bit":
        path, depth, color_type = render_dir / f"{camera_id}_raw16.png", 16, 0
    else:
        continue
    require_file(path)
    with path.open("rb") as image:
        header = image.read(26)
    if (header[:8] != b"\x89PNG\r\n\x1a\n" or header[12:16] != b"IHDR"
            or header[24:26] != bytes((depth, color_type))):
        raise SystemExit(f"Unexpected PNG format in {path}, expected depth {depth} and color type {color_type}")
    if modality == "lwir_16bit":
        width, height, pixels = _read_gray16_png(path)
        if [width, height] != camera["resolution_wh"]:
            raise SystemExit(f"Incorrect LWIR image dimensions in {path}: {width}x{height}")
        median = statistics.median(value for (value,) in struct.iter_unpack(">H", pixels))
        if not 27000 <= median <= 33000:
            raise SystemExit(f"Invalid LWIR median in {path}: {median:g} cK")
    if camera_id not in timings or metrics["outputs"].get(camera_id) != str(path.resolve()):
        raise SystemExit(f"Camera output missing from render metrics: {path}")

print(f"Verified Blender {metrics['blender_version']} | {metrics['active_device'].upper()} | "
      f"{metrics['samples']} RGB samples | {metrics['total_seconds']:.2f}s total")
for camera_id, seconds in timings.items():
    print(f"  {camera_id:<24} {seconds:7.2f}s")
PY
