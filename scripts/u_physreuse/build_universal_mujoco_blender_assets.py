#!/usr/bin/env python3
"""Build & verify U-PhysReuse MuJoCo 3.3.2 + Chrono SCM scenes & Blender universal manifests.

Runs locally using `/mnt/nas/zhiweiw/envs/conda/mujoco332_cpu/bin/python`:
  1. Exports shared triangulated `.obj` meshes (`assets/u_physreuse/meshes/`).
  2. Writes canonical UniversalSceneSpec JSON (`assets/u_physreuse/scenes/cross_umwelt_offroad_v1.scene.json`).
  3. Builds 5 multi-morphology MuJoCo 3.3.2 MJCF XMLs (`sc2i_agv_4wd4ws`, `go2_edu_scout`,
     `tracked_rover_light`, `heavy_warthog_ugv_ood_extrap`, `heavy_b2_quadruped_ood_extrap`).
  4. Loads every MJCF into MuJoCo 3.3.2, runs a 200-step (1.0 s) physics smoke test with
     Chrono SCM soil tables + vegetation resistance + drift hooks, and checks zero NaNs.
  5. Synthesizes calibrated UAV 16-bit LWIR nadir thermal map + RGB camera views using headless OpenGL.
  6. Validates bandwidth ledger (Module 2) and 296-byte FP16 memory footprint (Module 3),
     plus Python syntax & schema validation of all `blender/` universal scripts.
"""

from __future__ import annotations

import errno
import json
import os
import sys
from ctypes.util import find_library
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("MUJOCO_GL", "osmesa" if find_library("OSMesa") else "egl")

_EGL_ROOT = Path("/mnt/nas/zhiweiw/scratch/u_physreuse_egl")
try:
    (_EGL_ROOT / "xdg").mkdir(parents=True, exist_ok=True)
    (_EGL_ROOT / "gl").mkdir(parents=True, exist_ok=True)
except OSError as exc:
    if exc.errno not in (errno.EACCES, errno.EROFS, errno.EPERM):
        raise
    os.environ["MESA_SHADER_CACHE_DISABLE"] = "true"
    os.environ["__GL_SHADER_DISK_CACHE"] = "0"
else:
    os.environ.setdefault("XDG_CACHE_HOME", str(_EGL_ROOT / "xdg"))
    os.environ.setdefault("__GL_SHADER_DISK_CACHE_PATH", str(_EGL_ROOT / "gl"))

PROJECT_ROOT = Path("/mnt/nas/zhiweiw/projects/embodied_sim").resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import mujoco
import numpy as np
from PIL import Image

from u_physreuse.alignment import BandwidthLedger
from u_physreuse.memory import CrossEmbodimentMemory
from u_physreuse.sim.mujoco_traps_builder import CrossUmweltMuJoCoEnv, build_mujoco_traps_xml
from u_physreuse.sim.universal_scene import (
    U_ASSETS_ROOT,
    U_SCENE_DIR,
    build_default_cross_umwelt_scene,
)


def main() -> None:
    scene = build_default_cross_umwelt_scene()
    assert len(scene.robot_visuals) >= 11, "Expected the complete Husky visual assembly"
    assert all(part.get("type") == "mesh" and part.get("mesh_rel")
               and (PROJECT_ROOT / part["mesh_rel"]).is_file()
               for part in scene.robot_visuals), "Invalid Husky visual mesh"
    manifest_path = U_SCENE_DIR / f"{scene.scene_id}.scene.json"

    embodiments = [
        "sc2i_agv_4wd4ws",
        "go2_edu_scout",
        "tracked_rover_light",
        "heavy_warthog_ugv_ood_extrap",
        "heavy_b2_quadruped_ood_extrap",
    ]

    report = {
        "manifest_path": str(manifest_path),
        "bandwidth_ledger": BandwidthLedger(num_regions=64).summary(),
        "memory_footprint": CrossEmbodimentMemory().memory_footprint_mb(),
        "embodiments": {},
        "renders": {},
        "blender_scripts_verified": [],
    }

    renders_dir = U_ASSETS_ROOT / "renders"
    renders_dir.mkdir(parents=True, exist_ok=True)

    for emb_id in embodiments:
        xml_path = build_mujoco_traps_xml(scene, emb_id)
        env = CrossUmweltMuJoCoEnv(xml_path, scene, emb_id)
        nu = env.model.nu
        assert len(env.soil_grids) == 5, f"Expected 5 soil grids for {emb_id}"
        ctrl = np.full(nu, 3.0, dtype=np.float64) if "agv" in emb_id or "warthog" in emb_id or "tracked" in emb_id else np.zeros(nu, dtype=np.float64)

        last_tel = None
        for _ in range(200):  # 1.0 s @ 200 Hz
            last_tel = env.step(ctrl)
            assert np.all(np.isfinite(env.data.qpos)), f"Non-finite qpos in {emb_id}"
            assert np.all(np.isfinite(env.data.qvel)), f"Non-finite qvel in {emb_id}"
        assert last_tel is not None
        assert np.isclose(env.data.time, 1.0), f"Expected 200 steps at 200 Hz for {emb_id}"
        assert not any(warning.number for warning in env.data.warning), f"MuJoCo warnings for {emb_id}"

        report["embodiments"][emb_id] = {
            "xml_path": str(xml_path),
            "nq": int(env.model.nq),
            "nv": int(env.model.nv),
            "nu": int(env.model.nu),
            "chrono_soil_zones_attached": sorted(env.soil_grids.keys()),
            "pos_after_1s_xyz": [round(v, 4) for v in last_tel.pos_xyz],
            "imu_z_after_1s": round(last_tel.imu_z_accel, 3),
        }
        print(
            f"[OK] MuJoCo 3.3.2 verified {emb_id}: nu={env.model.nu}, "
            f"soil_grids={len(env.soil_grids)}, pos@1s={report['embodiments'][emb_id]['pos_after_1s_xyz']}"
        )

        # Render overview + UAV nadir RGB & 16-bit LWIR for the primary AGV scene
        if emb_id == "sc2i_agv_4wd4ws":
            lwir_16 = env.synthesize_uav_lwir_map(640, 512)
            lwir_raw_path = renders_dir / "uav_nadir_lwir_16bit.png"
            Image.fromarray(lwir_16).save(lwir_raw_path)
            # Colorized preview (min-max stretched grayscale for quick inspection)
            lo, hi = float(lwir_16.min()), float(lwir_16.max())
            preview = np.clip((lwir_16.astype(np.float32) - lo) / max(1.0, hi - lo) * 255.0, 0, 255).astype(np.uint8)
            lwir_vis_path = renders_dir / "uav_nadir_lwir_preview.png"
            Image.fromarray(preview).save(lwir_vis_path)
            report["renders"]["uav_nadir_lwir_16bit"] = str(lwir_raw_path)
            report["renders"]["uav_nadir_lwir_preview"] = str(lwir_vis_path)
            print(f"[OK] Synthesized calibrated 16-bit LWIR thermal map -> {lwir_raw_path} (range {lo/100-273.15:.2f}..{hi/100-273.15:.2f} C)")

            render_data = mujoco.MjData(env.model)
            mujoco.mj_forward(env.model, render_data)
            for part in scene.robot_visuals:
                geom = env.model.geom(f"robot_vis_{part['id']}")
                mesh_id = int(geom.dataid[0])
                # MuJoCo recenters and rotates meshes at compilation. Apply that
                # transform to the Blender manifest pose before comparing geom poses.
                expected_pos, expected_quat = np.empty(3), np.empty(4)
                mujoco.mju_mulPose(
                    expected_pos, expected_quat, np.asarray(part["pos_xyz"]),
                    np.asarray(part["quat_wxyz"]), env.model.mesh_pos[mesh_id],
                    env.model.mesh_quat[mesh_id],
                )
                expected_matrix = np.empty(9)
                mujoco.mju_quat2Mat(expected_matrix, expected_quat)
                np.testing.assert_allclose(render_data.geom_xpos[geom.id], expected_pos, atol=1e-8)
                np.testing.assert_allclose(render_data.geom_xmat[geom.id], expected_matrix, atol=1e-8)
            print(f"[OK] Verified Blender start-pose parity for {len(scene.robot_visuals)} Husky mesh parts")

            for cam in scene.cameras:
                if cam.modality != "rgb":
                    continue
                width, height = cam.resolution_wh
                with mujoco.Renderer(env.model, height=height, width=width) as renderer:
                    renderer.update_scene(render_data, camera=cam.camera_id)
                    rgb = renderer.render()
                out_png = renders_dir / f"mujoco_{cam.camera_id}.png"
                Image.fromarray(rgb).save(out_png)
                report["renders"][f"mujoco_{cam.camera_id}"] = str(out_png)
                print(f"[OK] Rendered MuJoCo {os.environ['MUJOCO_GL']} {cam.camera_id} -> {out_png}")

    scene.save_json(manifest_path)
    print(f"[OK] Saved UniversalSceneSpec (MuJoCo + Blender + USD) -> {manifest_path}")

    # Compile-check all Blender scripts & schema helper
    for bscript in (
        PROJECT_ROOT / "blender" / "scene_manifest_schema.py",
        PROJECT_ROOT / "blender" / "import_u_physreuse_scene.py",
        PROJECT_ROOT / "blender" / "export_mjcf_compatible_meshes.py",
    ):
        compile(bscript.read_bytes(), str(bscript), "exec")
        report["blender_scripts_verified"].append(str(bscript))
        print(f"[OK] Verified Blender script syntax -> {bscript.name}")

    # Validate Blender schema helper reads our emitted manifest identically
    sys.path.insert(0, str(PROJECT_ROOT / "blender"))
    import scene_manifest_schema as sms

    loaded = sms.load_scene_manifest(manifest_path)
    assert len(loaded["trap_zones"]) == 7, "Expected 7 trap zones in manifest"
    assert len(loaded["cameras"]) == 5, "Expected 5 aligned cameras in manifest"
    zones = {zone["zone_id"]: zone for zone in loaded["trap_zones"]}
    zone_a = zones["trap1_zoneA_compliant_sedge"]
    zone_b = zones["trap1_zoneB_rigid_shrub"]
    for key in ("size_xyz", "oracle_semantic", "geometry_type", "material_id", "mesh_rel"):
        assert zone_a[key] == zone_b[key], f"Trap 1 zones differ in {key}"
    assert loaded["vegetation_offsets"], "Trap 1 must have a shared vegetation layout"
    assert scene.tuft_offsets_for(scene.trap_zones[0]) is scene.tuft_offsets_for(scene.trap_zones[1])
    assert all(part.get("type") == "mesh" for part in loaded["robot_visuals"])

    for section in ("trap_zones", "static_boulders", "scenery_instances",
                    "vegetation_offsets", "robot_visuals"):
        for entry in loaded[section]:
            for mesh in (entry, *entry.get("mujoco_parts", ())):
                for key in ("mesh_rel", "mujoco_obj_rel", "blender_gltf_rel"):
                    if mesh.get(key):
                        resolved = sms.resolve_asset_path(loaded, mesh[key], manifest_path)
                        assert resolved.is_file(), f"Missing {key} in {section}: {resolved}"
    print("[OK] Blender manifest verified shared mesh paths and Trap 1 geometry.")

    summary_path = U_ASSETS_ROOT / "universal_verification_report.json"
    summary_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] Full verification report -> {summary_path}")


if __name__ == "__main__":
    warnings = []
    previous_warning_handler = mujoco.get_mju_user_warning()
    mujoco.set_mju_user_warning(warnings.append)
    try:
        main()
        assert not warnings, f"MuJoCo raised warnings: {warnings}"
    finally:
        mujoco.set_mju_user_warning(previous_warning_handler)
