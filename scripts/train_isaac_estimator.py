#!/usr/bin/env python3
"""Genuine Isaac Sim 4.5.0 PhysX 4WD4WS AGV Scout Training Dataset Generator (Gate 5).

Runs inside `docker/run_isaac.sh` when GPU free VRAM >= 4096 MiB. Steps the articulated
OpenUSD `SC2I_AGV_1` (`build_sc2i_agv_usd`) in Isaac Sim 4.5.0 PhysX at 200 Hz (`dt=0.005 s`)
across `mu in {0.25, 0.50, 0.80}` (8 domain-randomized trials per class = 24 PhysX runs)
under the identical 3.8 s wrench-balanced X-shear scout protocol (`[+w, -w, -w, +w]`),
recording 100 Hz proprioceptive `[shear_plateau_torque_nm, slip_rms]` features to
`/mnt/nas/zhiweiw/projects/embodied_sim/assets/isaac_physx_scout_train.json`.

This allows `freeze_disjoint_friction_estimator()` in `run_acceptance_gates.py` to fit on
genuine Isaac Sim 4.5.0 PhysX (`training_domain = "Isaac_Sim_4.5.0_PhysX_AGV"`) and transfer
zero-shot onto MuJoCo 3.3.2 Newton & PGS test domains.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

NAS_USER_ROOT = Path("/mnt/nas/zhiweiw").resolve()
PROJECT_ROOT = Path("/mnt/nas/zhiweiw/projects/embodied_sim")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _enforce_pre_init_vram(min_free_mib: int = 4096) -> None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        rows = [line.strip() for line in out.splitlines() if line.strip()]
        if not rows:
            raise RuntimeError("empty nvidia-smi output")
        free_mib = int(rows[0].split(",")[1].strip())
    except Exception as exc:
        print(f"[ERROR] Pre-init GPU VRAM check failed ({exc}). Aborting.", file=sys.stderr)
        sys.exit(2)
    if free_mib < min_free_mib:
        print(
            f"[ERROR] Visible GPU has {free_mib} MiB free (< {min_free_mib} MiB guardrail). Aborting.",
            file=sys.stderr,
        )
        sys.exit(2)


def main() -> None:
    t0 = time.perf_counter()
    min_vram_mib = int(os.environ.get("MIN_FREE_VRAM_MIB", "4096"))
    if min_vram_mib < 4096:
        print(f"[ERROR] MIN_FREE_VRAM_MIB={min_vram_mib} violates 4096 MiB policy floor.", file=sys.stderr)
        sys.exit(1)
    _enforce_pre_init_vram(min_vram_mib)
    out_file = (PROJECT_ROOT / "assets" / "isaac_physx_scout_train.json").resolve()
    if NAS_USER_ROOT not in out_file.parents:
        raise ValueError(f"Output path '{out_file}' escapes '{NAS_USER_ROOT}'.")
    out_file.parent.mkdir(parents=True, exist_ok=True)

    from isaacsim import SimulationApp

    sim_app = SimulationApp({"headless": True, "hide_ui": True})

    import numpy as np
    import omni.usd
    from isaacsim.core.api import World
    from isaacsim.core.prims import SingleArticulation
    from isaacsim.core.utils.types import ArticulationAction
    from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics, UsdShade

    from envs.isaac_scene_builder import (
        _add_box_prim,
        build_sc2i_agv_usd,
        create_decoupled_visual_material,
        create_physx_material,
    )

    world = World(stage_units_in_meters=1.0, physics_dt=0.005, rendering_dt=0.05)
    stage = omni.usd.get_context().get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)

    mat_floor = create_decoupled_visual_material(stage, "/World/MatFloor", (0.28, 0.30, 0.34), 0.75, 0.0, 0.0, 0.35)
    pmat_patch = create_physx_material(stage, "/World/PhysPatch", 0.25, 0.25, 0.0)
    floor_cube = _add_box_prim(stage, "/World/GroundPatch", (1.0, 0.0, -0.05), (12.0, 12.0, 0.10), mat_floor, pmat_patch)
    floor_prim = floor_cube.GetPrim()

    wheel_mount_drop_m = 0.160  # matches build_sc2i_agv_usd knuckle local Z (-0.160 m)
    wheel_r = 0.100             # matches build_sc2i_agv_usd tire cylinder radius (0.100 m)
    spawn_clearance_m = 0.002
    agv_spawn_z_m = wheel_mount_drop_m + wheel_r + spawn_clearance_m  # 0.262 m (wheel bottoms 2 mm above z=0)

    agv_path = build_sc2i_agv_usd(stage, "/World/SC2I_AGV_Train", spawn_xyz=(0.0, 0.0, agv_spawn_z_m))
    chassis_prim = stage.GetPrimAtPath(f"{agv_path}/chassis")
    mass_api = UsdPhysics.MassAPI(chassis_prim)

    # Set motor drive max effort = 14 N*m on wheel joints and 45 N*m on steer joints (matching MJCF 1:1)
    wheel_joint_names = ["fl_wheel_joint", "fr_wheel_joint", "rl_wheel_joint", "rr_wheel_joint"]
    steer_joint_names = ["fl_steer_joint", "fr_steer_joint", "rl_steer_joint", "rr_steer_joint"]
    for jn in steer_joint_names:
        jprim = stage.GetPrimAtPath(f"{agv_path}/{jn}")
        drv = UsdPhysics.DriveAPI.Get(jprim, "angular")
        drv.CreateMaxForceAttr(45.0)
    for jn in wheel_joint_names:
        jprim = stage.GetPrimAtPath(f"{agv_path}/{jn}")
        drv = UsdPhysics.DriveAPI.Get(jprim, "angular")
        # Disable implicit joint drive so explicit pre-step torque via set_joint_efforts() is exact
        drv.CreateStiffnessAttr(0.0)
        drv.CreateDampingAttr(0.0)
        PhysxSchema.PhysxJointAPI.Apply(jprim).CreateJointFrictionAttr(0.0)

    agv = SingleArticulation(prim_path=agv_path, name="sc2i_agv_train")
    world.scene.add(agv)
    world.reset()

    dof_names = list(agv.dof_names)
    steer_idxs = [dof_names.index(jn) for jn in steer_joint_names]
    wheel_idxs = [dof_names.index(jn) for jn in wheel_joint_names]

    rng = np.random.default_rng(20260501)
    mu_levels = (0.25, 0.50, 0.80)
    trials_per_level = 8
    dt = 0.005
    dt_rec = 0.010
    kv_drive = 12.0
    wheel_b_nom = 0.15
    wheel_j_nom = 0.032

    samples = []
    phys_mat_api = UsdPhysics.MaterialAPI(pmat_patch.GetPrim())

    for cls_idx, mu_gt in enumerate(mu_levels):
        phys_mat_api.GetStaticFrictionAttr().Set(float(mu_gt))
        phys_mat_api.GetDynamicFrictionAttr().Set(float(mu_gt))
        UsdShade.MaterialBindingAPI.Apply(floor_prim).Bind(
            pmat_patch, UsdShade.Tokens.weakerThanDescendants, "physics"
        )

        for tr in range(trials_per_level):
            c_mass = float(rng.uniform(44.2, 49.8))
            b_visc = float(rng.uniform(0.10, 0.24))
            mass_api.GetMassAttr().Set(c_mass)

            world.reset()
            agv.set_world_pose(position=np.array([0.0, 0.0, agv_spawn_z_m], dtype=np.float32))
            agv.set_linear_velocity(np.zeros(3, dtype=np.float32))
            agv.set_angular_velocity(np.zeros(3, dtype=np.float32))
            agv.set_joint_positions(np.zeros(len(dof_names), dtype=np.float32))
            agv.set_joint_velocities(np.zeros(len(dof_names), dtype=np.float32))
            for _ in range(15):
                world.step(render=False)

            v_cmd_curr = 0.0
            accel_limit = 1.8
            probe_speed_mps = 0.55
            shear_omega_max = 2.5
            prev_w_vels = np.zeros(4, dtype=np.float64)
            plateau_trqs = []
            slips = []

            steer_idx_arr = np.asarray(steer_idxs, dtype=np.int32)
            wheel_idx_arr = np.asarray(wheel_idxs, dtype=np.int32)
            steer_zero_action = ArticulationAction(
                joint_positions=np.zeros(len(steer_idxs), dtype=np.float32),
                joint_indices=steer_idx_arr,
            )

            n_steps = int(round(3.8 / dt))
            for step in range(n_steps):
                t = step * dt
                if t < 1.20:
                    dv = np.clip(probe_speed_mps - v_cmd_curr, -accel_limit * dt, accel_limit * dt)
                    v_cmd_curr += dv
                    omega_all = np.full(4, v_cmd_curr / wheel_r)
                elif t < 1.50:
                    v_cmd_curr = max(0.0, v_cmd_curr - 2.4 * dt)
                    omega_all = np.full(4, v_cmd_curr / wheel_r)
                elif t < 2.25:
                    v_cmd_curr = 0.0
                    w_mag = shear_omega_max * min(1.0, (t - 1.50) / 0.40)
                    omega_all = np.array([+w_mag, -w_mag, -w_mag, +w_mag], dtype=np.float64)
                elif t < 2.40:
                    v_cmd_curr = 0.0
                    w_mag = shear_omega_max * max(0.0, 1.0 - (t - 2.25) / 0.15)
                    omega_all = np.array([+w_mag, -w_mag, -w_mag, +w_mag], dtype=np.float64)
                else:
                    dv = np.clip(-probe_speed_mps - v_cmd_curr, -accel_limit * dt, accel_limit * dt)
                    v_cmd_curr += dv
                    omega_all = np.full(4, v_cmd_curr / wheel_r)

                agv.apply_action(steer_zero_action)

                # Compute exact actuator motor torque + axle viscous drag from PRE-STEP wheel velocity
                pre_jvels = np.asarray(agv.get_joint_velocities(), dtype=np.float64)
                pre_w_vels = np.array([pre_jvels[wi] for wi in wheel_idxs], dtype=np.float64)
                w_trqs_applied = np.clip(kv_drive * (omega_all - pre_w_vels), -14.0, 14.0)
                wheel_efforts = (w_trqs_applied - b_visc * pre_w_vels).astype(np.float32)
                agv.set_joint_efforts(wheel_efforts, joint_indices=wheel_idx_arr)

                world.step(render=False)

                if step % 2 == 0:
                    jvels_now = np.asarray(agv.get_joint_velocities(), dtype=np.float64)
                    w_vels_clean = np.array([jvels_now[wi] for wi in wheel_idxs], dtype=np.float64)

                    w_vels_meas = w_vels_clean + rng.normal(0.0, 0.035, size=4)
                    w_trqs_meas = w_trqs_applied + rng.normal(0.0, 0.08, size=4)
                    w_alpha = (w_vels_meas - prev_w_vels) / dt_rec if step > 0 else np.zeros(4, dtype=np.float64)
                    prev_w_vels = w_vels_meas.copy()

                    tau_gnd_4 = w_trqs_meas - wheel_b_nom * w_vels_meas - wheel_j_nom * w_alpha
                    mean_abs_gnd_trq = float(np.mean(np.abs(tau_gnd_4)))
                    v_wheel_abs = float(np.mean(np.abs(w_vels_meas)) * wheel_r)
                    lin_v = np.asarray(agv.get_linear_velocity(), dtype=np.float64)
                    slip = (v_wheel_abs - abs(float(lin_v[0]))) / max(v_wheel_abs, 0.15)
                    slips.append(float(slip))
                    if 1.95 <= t <= 2.24:
                        plateau_trqs.append(mean_abs_gnd_trq)

            feat_trq = float(np.mean(plateau_trqs))
            feat_slip = float(np.sqrt(np.mean(np.square(slips))))
            samples.append(
                {
                    "class_idx": int(cls_idx),
                    "mu_gt": float(mu_gt),
                    "trial_idx": int(tr),
                    "trial": int(tr),
                    "chassis_mass_kg": round(c_mass, 3),
                    "wheel_damping": round(b_visc, 4),
                    "shear_plateau_torque_nm": round(feat_trq, 5),
                    "slip_rms": round(feat_slip, 5),
                }
            )
        cls_trqs = [s["shear_plateau_torque_nm"] for s in samples if s["class_idx"] == cls_idx]
        cls_slips = [s["slip_rms"] for s in samples if s["class_idx"] == cls_idx]
        print(
            f"[INFO] Isaac Sim 4.5.0 PhysX mu={mu_gt:.2f}: "
            f"plateau_trq={np.mean(cls_trqs):.2f}+-{np.std(cls_trqs):.2f} Nm, "
            f"slip_rms={np.mean(cls_slips):.3f}+-{np.std(cls_slips):.3f}"
        )

    payload = {
        "training_domain": "Isaac_Sim_4.5.0_PhysX_AGV",
        "isaac_sim_version": "4.5.0",
        "physics_dt_s": dt,
        "telemetry_hz": 100,
        "mu_levels": list(mu_levels),
        "trials_per_level": trials_per_level,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "samples": samples,
    }
    raw_bytes = json.dumps(payload, indent=2, sort_keys=True).encode("utf-8")
    out_file.write_bytes(raw_bytes)
    sha_file = out_file.with_suffix(".json.sha256")
    sha_file.write_text(hashlib.sha256(raw_bytes).hexdigest() + "\n", encoding="utf-8")
    print(f"[OK] Saved 24 genuine Isaac Sim 4.5.0 PhysX AGV scout training runs -> {out_file}")
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
