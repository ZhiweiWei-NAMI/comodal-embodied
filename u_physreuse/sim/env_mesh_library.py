"""Offline catalog and verification for the U-PhysReuse environment props."""

from __future__ import annotations

import argparse
import base64
import json
from dataclasses import dataclass
from functools import lru_cache
from math import isfinite
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import unquote
from xml.etree import ElementTree as ET

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXTERNAL_ENV_DIR = PROJECT_ROOT / "assets" / "u_physreuse" / "external_env"
DEFAULT_CATALOG_PATH = EXTERNAL_ENV_DIR / "catalog.json"
DISK_LIMIT = 500_000_000
Vector3 = tuple[float, float, float]


@dataclass(frozen=True)
class EnvMeshPart:
    name: str
    mujoco_obj_rel: str
    mujoco_diffuse_png_rel: str
    triangle_count: int


@dataclass(frozen=True)
class EnvPropSpec:
    asset_id: str
    name: str
    category: str
    role_tags: tuple[str, ...]
    license: str
    source_url: str
    blender_gltf_rel: str
    mujoco_obj_rel: str
    mujoco_diffuse_png_rel: str
    mujoco_parts: tuple[EnvMeshPart, ...]
    pbr_textures: Dict[str, tuple[str, ...]]
    bbox_min_xyz: Vector3
    bbox_max_xyz: Vector3
    bbox_size_xyz: Vector3
    ground_z_offset: float
    recommended_scale: float
    scale_range: tuple[float, float]
    raw_triangle_count: int
    mujoco_triangle_count: int
    disk_bytes: int


def _is_real_number(value: object) -> bool:
    try:
        return isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value)
    except OverflowError:
        return False


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_sequence_of(value, predicate, *, length=None) -> bool:
    return (isinstance(value, (list, tuple)) and (length is None or len(value) == length)
            and all(predicate(item) for item in value))


def _is_path(value: object) -> bool:
    return isinstance(value, str) and bool(value)


def _validate_spec(prop: EnvPropSpec) -> None:
    for field in ("bbox_min_xyz", "bbox_max_xyz", "bbox_size_xyz"):
        if not _is_sequence_of(getattr(prop, field), _is_real_number, length=3):
            raise ValueError(f"{field} must contain three finite numbers")
    for low, high, size in zip(prop.bbox_min_xyz, prop.bbox_max_xyz, prop.bbox_size_xyz):
        extent_error = abs((high - low) - size)
        if low > high or extent_error > 1e-4:
            raise ValueError("Inconsistent bounding box")
    if max(prop.bbox_size_xyz) <= 0:
        raise ValueError("Bounding box must have a positive extent")
    if (not _is_real_number(prop.ground_z_offset)
            or abs(prop.ground_z_offset + prop.bbox_min_xyz[2]) > 1e-4):
        raise ValueError("ground_z_offset must negate the bounding box minimum Z")

    if not _is_sequence_of(prop.scale_range, _is_real_number, length=2):
        raise ValueError("scale_range must contain two finite numbers")
    lo, hi = prop.scale_range
    if not 0 < lo <= hi:
        raise ValueError("scale_range must be positive and ordered")
    if not _is_real_number(prop.recommended_scale) or not lo <= prop.recommended_scale <= hi:
        raise ValueError("recommended_scale must fall within scale_range")

    for field, minimum in (("raw_triangle_count", 1), ("mujoco_triangle_count", 100),
                           ("disk_bytes", 1)):
        value = getattr(prop, field)
        if not _is_int(value) or value < minimum:
            raise ValueError(f"{field} must be an integer of at least {minimum}")
    for field in ("blender_gltf_rel", "mujoco_obj_rel", "mujoco_diffuse_png_rel"):
        if not _is_path(getattr(prop, field)):
            raise ValueError(f"{field} must be a non-empty path string")

    if not prop.mujoco_parts or not _is_sequence_of(
        prop.mujoco_parts, lambda part: isinstance(part, EnvMeshPart)
    ):
        raise ValueError("mujoco_parts must contain at least one EnvMeshPart")
    for part in prop.mujoco_parts:
        if not isinstance(part.name, str) or not part.name.strip():
            raise ValueError("MuJoCo part name must be a non-empty string")
        if not _is_path(part.mujoco_obj_rel) or not _is_path(part.mujoco_diffuse_png_rel):
            raise ValueError(f"{part.name}: MuJoCo paths must be non-empty strings")
        if not _is_int(part.triangle_count) or part.triangle_count <= 0:
            raise ValueError(f"{part.name}: triangle_count must be a positive integer")
    if not isinstance(prop.pbr_textures, dict) or any(
        not isinstance(kind, str) or not _is_sequence_of(paths, _is_path)
        for kind, paths in prop.pbr_textures.items()
    ):
        raise ValueError("pbr_textures must map strings to sequences of path strings")


def load_env_catalog(
    catalog_path: str | Path = DEFAULT_CATALOG_PATH,
) -> Dict[str, EnvPropSpec]:
    catalog = json.loads(Path(catalog_path).read_text())
    if not isinstance(catalog, dict) or not isinstance(catalog.get("assets"), dict):
        raise ValueError("Catalog assets must be a JSON object")
    result = {}
    for asset_id, row in catalog["assets"].items():
        try:
            if not isinstance(row, dict) or asset_id != row.get("asset_id"):
                raise ValueError("Catalog key and asset_id must match")
            fields = dict(row)
            parts = fields.get("mujoco_parts")
            if not _is_sequence_of(parts, lambda part: isinstance(part, dict)):
                raise ValueError("mujoco_parts must be a sequence of objects")
            fields["mujoco_parts"] = tuple(EnvMeshPart(**part) for part in parts)
            prop = EnvPropSpec(**fields)
            _validate_spec(prop)

            if not _is_sequence_of(prop.role_tags, lambda tag: isinstance(tag, str)):
                raise ValueError("role_tags must be a sequence of strings")
            for key in ("role_tags", "bbox_min_xyz", "bbox_max_xyz", "bbox_size_xyz", "scale_range"):
                fields[key] = tuple(fields[key])
            fields["pbr_textures"] = {kind: tuple(paths) for kind, paths in prop.pbr_textures.items()}
            result[asset_id] = EnvPropSpec(**fields)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{asset_id}: {exc}") from exc
    return result


@lru_cache(maxsize=1)
def _default_catalog() -> Dict[str, EnvPropSpec]:
    return load_env_catalog()


def get_env_prop(asset_id: str) -> EnvPropSpec:
    return _default_catalog()[asset_id]


def list_env_props(
    category: Optional[str] = None, role_tag: Optional[str] = None,
) -> List[EnvPropSpec]:
    return [
        prop for prop in _default_catalog().values()
        if (category is None or prop.category == category)
        and (role_tag is None or role_tag in prop.role_tags)
    ]


def get_role_defaults() -> Dict[str, List[str]]:
    roles = {
        "trap1_vegetation": "trap1_vegetation",
        "corridor_trees": "forest_boundary",
        "corridor_boulders": "corridor_boulder",
        "forest_deadwood": "forest_deadwood",
        "undergrowth": "undergrowth",
    }
    return {role: [prop.asset_id for prop in list_env_props(role_tag=tag)]
            for role, tag in roles.items()}


def _existing_file(relative_path: str) -> Path:
    if not _is_path(relative_path):
        raise ValueError(f"Expected a non-empty project-relative path string: {relative_path!r}")
    path = (PROJECT_ROOT / relative_path).resolve()
    if not path.is_relative_to(PROJECT_ROOT) or Path(relative_path).is_absolute():
        raise ValueError(f"Expected a project-relative path: {relative_path}")
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"Missing or empty file: {relative_path}")
    return path


def _check_gltf(path: Path) -> None:
    doc = json.loads(path.read_text())
    asset = doc.get("asset") if isinstance(doc, dict) else None
    if not isinstance(asset, dict) or not str(asset.get("version", "")).startswith("2."):
        raise ValueError(f"{path.name}: expected a glTF 2 asset")
    for field in ("scenes", "nodes", "meshes", "buffers"):
        entries = doc.get(field)
        if not isinstance(entries, list) or not entries or not all(isinstance(e, dict) for e in entries):
            raise ValueError(f"{path.name}: {field} must be a non-empty list of objects")
    for scene in doc["scenes"]:
        nodes = scene.get("nodes")
        if not isinstance(nodes, list) or not nodes or not all(_is_int(n) and 0 <= n < len(doc["nodes"]) for n in nodes):
            raise ValueError(f"{path.name}: scene must reference valid node indices")
    for mesh in doc["meshes"]:
        prims = mesh.get("primitives")
        if not isinstance(prims, list) or not prims or not all(isinstance(p, dict) for p in prims):
            raise ValueError(f"{path.name}: mesh must have a non-empty primitives list")

    directory = path.parent.resolve()
    buffer_views = doc.get("bufferViews", [])
    if not isinstance(buffer_views, list):
        raise ValueError(f"{path.name}: bufferViews must be a list")

    for entry in doc["buffers"]:
        byte_length = entry.get("byteLength")
        if not _is_int(byte_length) or byte_length <= 0:
            raise ValueError(f"{path.name}: buffer must specify positive byteLength")
        uri = entry.get("uri")
        if not _is_path(uri):
            raise ValueError(f"{path.name}: glTF buffer must specify a non-empty URI")
        if uri.startswith("data:"):
            if "," not in uri:
                raise ValueError(f"{path.name}: malformed data URI in buffers")
            header, payload = uri.split(",", 1)
            raw = base64.b64decode(payload, validate=True) if ";base64" in header else unquote(payload).encode()
            if len(raw) < byte_length:
                raise ValueError(f"{path.name}: data URI buffer smaller than byteLength")
            continue
        resource = (directory / unquote(uri)).resolve()
        if not resource.is_relative_to(directory) or not resource.is_relative_to(PROJECT_ROOT):
            raise ValueError(f"{path.name}: URI escapes the glTF directory: {uri}")
        if not resource.is_file() or (size := resource.stat().st_size) < byte_length:
            raise ValueError(f"{path.name}: missing or truncated buffer resource: {uri}")

    images = doc.get("images", [])
    if not isinstance(images, list) or not all(isinstance(e, dict) for e in images):
        raise ValueError(f"{path.name}: images must be a list of objects")
    for entry in images:
        if "uri" in entry:
            uri = entry["uri"]
            if not _is_path(uri):
                raise ValueError(f"{path.name}: invalid URI in images")
            if uri.startswith("data:"):
                if "," not in uri:
                    raise ValueError(f"{path.name}: malformed data URI in images")
                continue
            resource = (directory / unquote(uri)).resolve()
            if not resource.is_relative_to(directory) or not resource.is_relative_to(PROJECT_ROOT):
                raise ValueError(f"{path.name}: URI escapes the glTF directory: {uri}")
            if not resource.is_file() or resource.stat().st_size == 0:
                raise ValueError(f"{path.name}: missing or empty image resource: {uri}")
        else:
            bv = entry.get("bufferView")
            if not _is_int(bv) or not 0 <= bv < len(buffer_views):
                raise ValueError(f"{path.name}: image must specify a valid URI or bufferView")


def _check_obj(path: Path, min_tris: int = 100, max_tris: int = 8500) -> int:
    import numpy as np

    values = {"v": [], "vt": [], "vn": []}
    faces = []
    widths = {"v": 3, "vt": 2, "vn": 3}
    with path.open() as obj:
        for line_number, line in enumerate(obj, 1):
            tokens = line.split("#", 1)[0].split()
            if not tokens:
                continue
            kind, *fields = tokens
            if kind in widths:
                row = tuple(map(float, fields))
                if len(row) != widths[kind] or not all(map(isfinite, row)):
                    raise ValueError(f"{path.name}:{line_number}: invalid {kind} record")
                values[kind].append(row)
            elif kind == "f":
                if len(fields) != 3:
                    raise ValueError(f"{path.name}:{line_number}: expected triangular face")
                corners = [tuple(map(int, field.split("/"))) for field in fields]
                if any(len(corner) != 3 or min(corner) < 1 for corner in corners):
                    raise ValueError(f"{path.name}:{line_number}: invalid 1-based face index")
                faces.append(corners)
    if not min_tris <= len(faces) <= max_tris:
        raise ValueError(f"{path.name}: expected {min_tris:,}–{max_tris:,} triangles, found {len(faces)}")
    indices = np.asarray(faces)
    if (indices > [len(values[key]) for key in widths]).any():
        raise ValueError(f"{path.name}: face index exceeds OBJ data")
    a, b, c = np.asarray(values["v"])[indices[:, :, 0] - 1].transpose(1, 0, 2)
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
    if not np.isfinite(area).all() or (area < 1e-10).any():
        raise ValueError(f"{path.name}: degenerate face")
    return len(faces)


def _check_mujoco(obj: Path, png: Path) -> None:
    import mujoco

    root = ET.Element("mujoco")
    assets = ET.SubElement(root, "asset")
    ET.SubElement(assets, "mesh", name="prop", file="prop.obj", inertia="shell")
    ET.SubElement(assets, "texture", name="diffuse", type="2d", file="diffuse.png")
    ET.SubElement(assets, "material", name="surface", texture="diffuse")
    # Foliage cards and other thin visual meshes do not need collision hulls.
    ET.SubElement(ET.SubElement(root, "worldbody"), "geom", type="mesh", mesh="prop",
                  material="surface", contype="0", conaffinity="0")
    messages: list[str] = []
    previous = mujoco.get_mju_user_warning()
    mujoco.set_mju_user_warning(messages.append)
    try:
        model = mujoco.MjModel.from_xml_string(
            ET.tostring(root, encoding="unicode"),
            {"prop.obj": obj.read_bytes(), "diffuse.png": png.read_bytes()},
        )
        data = mujoco.MjData(model)
        for _ in range(5):
            mujoco.mj_step(model, data)
        if messages or any(warning.number for warning in data.warning):
            raise ValueError(f"{obj.name}: MuJoCo raised warnings: {messages}")
    finally:
        mujoco.set_mju_user_warning(previous)


def verify_env_library(
    catalog_path: str | Path = DEFAULT_CATALOG_PATH,
) -> Dict[str, object]:
    import mujoco

    errors: List[str] = []
    verified: List[str] = []
    disk_bytes = sum(path.stat().st_size for path in EXTERNAL_ENV_DIR.rglob("*") if path.is_file())
    if disk_bytes >= DISK_LIMIT:
        errors.append(f"Library size {disk_bytes} bytes must be below {DISK_LIMIT} bytes")
    if mujoco.__version__ != "3.3.2":
        errors.append(f"Expected MuJoCo 3.3.2, found {mujoco.__version__}")
    try:
        catalog = load_env_catalog(catalog_path)
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        errors.append(f"Cannot load catalog: {exc}")
        catalog = {}
    else:
        if not catalog:
            errors.append("Catalog contains no assets")
    for prop in catalog.values():
        asset_errors = []
        try:
            gltf_path = _existing_file(prop.blender_gltf_rel)
            _check_gltf(gltf_path)
        except (OSError, ValueError, TypeError, RuntimeError) as exc:
            asset_errors.append(str(exc))
        for paths in prop.pbr_textures.values():
            for path in paths:
                try:
                    _existing_file(path)
                except (OSError, ValueError, TypeError, RuntimeError) as exc:
                    asset_errors.append(str(exc))
        meshes = [EnvMeshPart(prop.name, prop.mujoco_obj_rel, prop.mujoco_diffuse_png_rel,
                              prop.mujoco_triangle_count), *prop.mujoco_parts]
        for index, mesh in enumerate(meshes):
            try:
                obj = _existing_file(mesh.mujoco_obj_rel)
                png = _existing_file(mesh.mujoco_diffuse_png_rel)
                if _check_obj(obj, min_tris=100 if index == 0 else 1) != mesh.triangle_count:
                    raise ValueError(f"{obj.name}: triangle count differs from catalog")
                _check_mujoco(obj, png)
            except (OSError, ValueError, TypeError, RuntimeError, mujoco.FatalError) as exc:
                asset_errors.append(f"{mesh.name}: {exc}")
        if asset_errors:
            errors.extend(f"{prop.asset_id}: {error}" for error in asset_errors)
        else:
            verified.append(prop.asset_id)
    return {
        "ok": not errors,
        "mujoco_version": mujoco.__version__,
        "asset_count": len(catalog),
        "verified_count": len(verified),
        "verified_assets": verified,
        "disk_bytes": disk_bytes,
        "disk_limit_bytes": DISK_LIMIT,
        "errors": errors,
    }


def _main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Validate all assets and step MuJoCo")
    args = parser.parse_args()
    if args.verify:
        result = verify_env_library()
    else:
        try:
            catalog = load_env_catalog()
            result = {"ok": True, "asset_count": len(catalog), "asset_ids": list(catalog)}
        except (OSError, ValueError, TypeError, KeyError) as exc:
            result = {"ok": False, "errors": [str(exc)]}
    print(json.dumps(result, indent=2))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(_main())
