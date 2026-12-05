"""Zero-dependency Universal Scene Manifest helper for Blender's embedded Python (`bpy`).

Allows Blender 3.6/4.x scripts to read the exact same `UniversalSceneSpec` JSON
exported by `u_physreuse/sim/universal_scene.py` without installing PyYAML or MuJoCo
inside Blender's bundled Python interpreter.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, Tuple


def load_scene_manifest(manifest_path: str | Path) -> Dict[str, object]:
    p = Path(manifest_path).resolve()
    data = json.loads(p.read_text(encoding="utf-8"))
    if not str(data.get("schema_version", "")).startswith("u_physreuse_universal_scene"):
        raise ValueError(f"Unsupported manifest schema: {data.get('schema_version')}")
    return data


def resolve_asset_path(manifest: Dict[str, object], rel_path: str, manifest_path: str | Path) -> Path:
    """Resolve an asset path relative to project_root (or fallback relative to manifest dir)."""
    root = Path(str(manifest.get("project_root", "")))
    candidate = root / rel_path
    if candidate.exists():
        return candidate
    # Portable fallback if copied to Colab / Google Drive / workstation
    fallback_root = Path(manifest_path).resolve().parents[3]
    alt = fallback_root / rel_path
    return alt


def hfov_to_focal_length_mm(hfov_deg: float, sensor_width_mm: float = 36.0) -> float:
    """Convert horizontal FOV (degrees) to Blender camera lens focal length (mm)."""
    return (0.5 * sensor_width_mm) / math.tan(math.radians(hfov_deg) * 0.5)


def lookat_euler_basis(
    pos_xyz: Tuple[float, float, float],
    lookat_xyz: Tuple[float, float, float],
    up_xyz: Tuple[float, float, float],
) -> Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]:
    """Return orthonormal 3x3 rotation columns (right, up, -forward) for Blender camera (-Z forward, +Y up)."""
    px, py, pz = pos_xyz
    lx, ly, lz = lookat_xyz
    ux, uy, uz = up_xyz
    fx, fy, fz = lx - px, ly - py, lz - pz
    fn = math.sqrt(fx * fx + fy * fy + fz * fz) or 1.0
    fx, fy, fz = fx / fn, fy / fn, fz / fn

    # right = normalize(forward x up)
    rx = fy * uz - fz * uy
    ry = fz * ux - fx * uz
    rz = fx * uy - fy * ux
    rn = math.sqrt(rx * rx + ry * ry + rz * rz)
    if rn < 1e-6:
        rx, ry, rz = 0.0, 1.0, 0.0
    else:
        rx, ry, rz = rx / rn, ry / rn, rz / rn

    # true_up = right x forward
    tx = ry * fz - rz * fy
    ty = rz * fx - rx * fz
    tz = rx * fy - ry * fx
    # Blender camera local +Z points backward (-forward)
    return (rx, ry, rz), (tx, ty, tz), (-fx, -fy, -fz)
