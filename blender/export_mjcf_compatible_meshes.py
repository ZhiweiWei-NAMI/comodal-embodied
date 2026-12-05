#!/usr/bin/env python3
"""Blender -> MuJoCo 3.3.2 & Isaac Sim 4.5.0 Universal Mesh Normalizer & Exporter.

Converts any `.blend` / `.glb` / `.fbx` / `.obj` asset authored in Blender into
clean, triangulated, right-handed +Z-up metric `.obj` and `.stl` meshes with
applied transforms, validated bounding box, and optional scale normalization so
MuJoCo (`<mesh file="..."/>`) and Isaac Sim / OpenUSD consume identical geometry.

Usage:
    blender -b input_asset.blend -P blender/export_mjcf_compatible_meshes.py -- \
        --out-dir assets/u_physreuse/meshes/exported \
        --target-max-dim 0.0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def parse_args(argv: list[str]) -> argparse.Namespace:
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    parser = argparse.ArgumentParser(description="Export Blender mesh objects for MuJoCo 3.3.2 & Isaac Sim.")
    parser.add_argument("--out-dir", required=True, help="Output directory for normalized .obj/.stl meshes.")
    parser.add_argument("--target-max-dim", type=float, default=0.0, help="Optional max bbox extent (m); 0 keeps metric scale.")
    parser.add_argument("--export-stl", action="store_true", help="Also emit binary .stl alongside .obj.")
    return parser.parse_args(argv)


def main() -> None:
    import bpy
    import bmesh

    args = parse_args(sys.argv)
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    bpy.context.scene.unit_settings.system = "METRIC"
    bpy.context.scene.unit_settings.scale_length = 1.0

    manifest = []
    mesh_objs = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    for obj in mesh_objs:
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)

        if args.target_max_dim > 0.0:
            max_dim = max(obj.dimensions)
            if max_dim > 1e-6:
                s = args.target_max_dim / max_dim
                obj.scale = (s, s, s)
                bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)

        # Ensure triangulated geometry for MuJoCo convex hull / mesh collision parity
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        bmesh.ops.triangulate(bm, faces=bm.faces[:])
        bm.to_mesh(obj.data)
        bm.free()

        safe_name = "".join(c if (c.isalnum() or c in "_-") else "_" for c in obj.name)
        obj_path = out_dir / f"{safe_name}.obj"
        if hasattr(bpy.ops.wm, "obj_export"):
            bpy.ops.wm.obj_export(
                filepath=str(obj_path),
                export_selected_objects=True,
                export_triangulated_mesh=True,
                export_uv=True,
                forward_axis="Y",
                up_axis="Z",
            )
        else:
            bpy.ops.export_scene.obj(
                filepath=str(obj_path),
                use_selection=True,
                use_triangles=True,
                axis_forward="Y",
                axis_up="Z",
            )

        entry = {
            "name": safe_name,
            "obj_path": str(obj_path),
            "dimensions_xyz_m": [round(float(d), 5) for d in obj.dimensions],
            "num_vertices": len(obj.data.vertices),
            "num_triangles": len(obj.data.polygons),
        }
        if args.export_stl:
            stl_path = out_dir / f"{safe_name}.stl"
            if hasattr(bpy.ops.wm, "stl_export"):
                bpy.ops.wm.stl_export(filepath=str(stl_path), export_selected_objects=True)
            else:
                bpy.ops.export_mesh.stl(filepath=str(stl_path), use_selection=True)
            entry["stl_path"] = str(stl_path)

        manifest.append(entry)
        print(f"[Blender->MuJoCo] Exported {safe_name} ({entry['num_triangles']} tris) -> {obj_path}")

    meta_path = out_dir / "exported_meshes_manifest.json"
    meta_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[Blender->MuJoCo] Wrote manifest -> {meta_path}")


if __name__ == "__main__":
    main()
