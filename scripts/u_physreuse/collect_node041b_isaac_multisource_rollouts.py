#!/usr/bin/env python3
"""Stage A (`node_041b`) — Collect Genuine Multi-Source Isaac Lab 2.1.0 PhysX 5 Rollouts.

Collects real PhysX 5 contact rollouts from one specified source quadruped (`a1_rough`,
`go2_flat`, or `anymal_c_rough`) across training courses (`seed < 100`, mathematically
parity-disjoint from evaluation courses `seed >= 100`). Zero humanoid data, zero target
embodiments, zero hardcoded failure rules, zero post-fall telemetry contamination.

Records exact PhysX 5 articulation geometry (mass, mass-weighted standing CoM height,
support width/length, Hof et al. 2005 XCoM v_crit) directly from the live simulation.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PRETRAINED_ROOT = Path("/mnt/nas/zhiweiw/data/isaac_pretrained")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--source_robot", type=str, required=True, choices=["a1_rough", "go2_flat", "anymal_c_rough"])
parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
parser.add_argument("--train_courses_per_seed", type=int, default=2)
parser.add_argument("--out_json", type=str, required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import gymnasium as gym
import numpy as np
import torch
from rsl_rl.runners import OnPolicyRunner

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg

from u_physreuse.real_sim.isaac_hetero_nav import (
    ISAAC_SLAB_BAND_CXS,
    ISAAC_SLAB_LAT_CYS,
    ISAAC_SURFACE_LIBRARY,
    build_randomized_isaac_course,
    course_to_slab_surface_grid,
    query_isaac_surface_at,
)

SOURCE_ROBOT_SPECS: Dict[str, Dict[str, str]] = {
    "a1_rough": {
        "task_id": "Isaac-Velocity-Rough-Unitree-A1-v0",
        "usd_path": str(PRETRAINED_ROOT / "robots/Unitree/A1/a1.usd"),
        "checkpoint_path": str(PRETRAINED_ROOT / "checkpoints/Isaac-Velocity-Rough-Unitree-A1-v0/checkpoint.pt"),
        "foot_regex": ".*_foot",
    },
    "go2_flat": {
        "task_id": "Isaac-Velocity-Flat-Unitree-Go2-v0",
        "usd_path": str(PROJECT_ROOT / "assets/robots/go2/go2.usd"),
        "checkpoint_path": str(PRETRAINED_ROOT / "checkpoints/Isaac-Velocity-Flat-Unitree-Go2-v0/checkpoint.pt"),
        "foot_regex": ".*_foot",
    },
    "anymal_c_rough": {
        "task_id": "Isaac-Velocity-Rough-Anymal-C-v0",
        "usd_path": str(PRETRAINED_ROOT / "robots/ANYbotics/ANYmal-C/anymal_c.usd"),
        "checkpoint_path": str(PRETRAINED_ROOT / "checkpoints/Isaac-Velocity-Rough-Anymal-C-v0/checkpoint.pt"),
        "foot_regex": ".*FOOT",
    },
}


def _wrap_angle(a: float) -> float:
    return float((a + math.pi) % (2.0 * math.pi) - math.pi)


def add_course_static_slabs(env_cfg: Any, prefix: str, course: Any, y_off: float, z_top: float = 0.05) -> None:
    def _slab(name: str, cx: float, cy: float, sx: float, sy: float, surf_name: str) -> None:
        sc = ISAAC_SURFACE_LIBRARY[surf_name]
        setattr(
            env_cfg.scene,
            f"{prefix}_{name}",
            AssetBaseCfg(
                prim_path=f"{{ENV_REGEX_NS}}/{prefix}_{name}",
                spawn=sim_utils.CuboidCfg(
                    size=(sx, sy, 0.10),
                    collision_props=sim_utils.CollisionPropertiesCfg(),
                    physics_material=sim_utils.RigidBodyMaterialCfg(
                        static_friction=float(sc.static_friction),
                        dynamic_friction=float(sc.dynamic_friction),
                        restitution=0.0,
                        friction_combine_mode="multiply",
                    ),
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=sc.rgb_base),
                ),
                init_state=AssetBaseCfg.InitialStateCfg(pos=(cx, cy + y_off, z_top - 0.05)),
            ),
        )

    _slab("start", -6.4, 0.0, 4.8, 9.0, "dry_firm")
    _slab("goal", +9.75, 0.0, 3.5, 9.0, "dry_firm")
    grid = course_to_slab_surface_grid(course)
    for b_i, cx in enumerate(ISAAC_SLAB_BAND_CXS):
        for l_i, cy in enumerate(ISAAC_SLAB_LAT_CYS):
            _slab(f"b{b_i}_l{l_i}", cx, cy, 2.0, 4.5, grid[b_i][l_i])


def main() -> None:
    t0 = time.perf_counter()
    torch.set_num_threads(1)
    spec = SOURCE_ROBOT_SPECS[args.source_robot]
    Z_TOP = 0.05
    num_envs = 4  # (0.45, -2.25), (0.45, +2.25), (0.95, -2.25), (0.95, +2.25)

    course_specs = []
    for s in args.seeds:
        assert int(s) < 100, f"Training seed must be < 100 for strict parity disjointness, got {s}"
        for c_i in range(args.train_courses_per_seed):
            course = build_randomized_isaac_course(seed=int(s), course_idx=c_i)
            course_specs.append((int(s), c_i, course))

    env_cfg = parse_env_cfg(spec["task_id"], device="cuda:0", num_envs=num_envs)
    agent_cfg = load_cfg_from_registry(spec["task_id"], "rsl_rl_cfg_entry_point")
    env_cfg.scene.env_spacing = max(28.0, len(course_specs) * 12.5 + 12.0)
    env_cfg.scene.robot.spawn.usd_path = spec["usd_path"]
    env_cfg.observations.policy.enable_corruption = False
    for k in ("push_robot", "base_external_force_torque", "add_base_mass", "physics_material"):
        if hasattr(env_cfg.events, k):
            setattr(env_cfg.events, k, None)
    if hasattr(env_cfg, "curriculum") and hasattr(env_cfg.curriculum, "terrain_levels"):
        env_cfg.curriculum.terrain_levels = None
    env_cfg.events.reset_base.params["pose_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (0.0, 0.0)}
    env_cfg.commands.base_velocity.resampling_time_range = (1e6, 1e6)
    env_cfg.commands.base_velocity.heading_command = False
    env_cfg.commands.base_velocity.rel_standing_envs = 0.0
    env_cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
    env_cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
    env_cfg.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
    env_cfg.scene.terrain.terrain_type = "plane"
    env_cfg.scene.terrain.terrain_generator = None
    env_cfg.episode_length_s = 600.0

    if hasattr(env_cfg.scene, "height_scanner") and env_cfg.scene.height_scanner is not None:
        off = env_cfg.scene.height_scanner.offset.pos
        env_cfg.scene.height_scanner.offset.pos = (off[0], off[1], off[2] - Z_TOP)

    base_z = float(env_cfg.scene.robot.init_state.pos[2]) + Z_TOP
    env_cfg.scene.robot.init_state.pos = (-6.8, 0.0, base_z)

    arena_y_offs = [idx * 12.0 for idx in range(len(course_specs))]
    for idx, (_, _, course) in enumerate(course_specs):
        add_course_static_slabs(env_cfg, f"tr{idx}", course, y_off=arena_y_offs[idx], z_top=Z_TOP)

    raw_env = gym.make(spec["task_id"], cfg=env_cfg)
    env = RslRlVecEnvWrapper(raw_env, clip_actions=getattr(agent_cfg, "clip_actions", None))
    unwrapped = env.unwrapped
    robot = unwrapped.scene["robot"]
    contact_sensor = unwrapped.scene["contact_forces"]

    rmats = robot.root_physx_view.get_material_properties().clone()
    rmats[:, :, 0] = 1.00
    rmats[:, :, 1] = 1.00
    rmats[:, :, 2] = 0.0
    robot.root_physx_view.set_material_properties(rmats, torch.arange(num_envs, dtype=torch.int32))

    foot_ids, foot_names = robot.find_bodies(spec["foot_regex"])
    foot_contact_ids, _ = contact_sensor.find_bodies(spec["foot_regex"])
    foot_ids_t = torch.tensor(foot_ids, device="cuda:0", dtype=torch.long)
    foot_cids_t = torch.tensor(foot_contact_ids, device="cuda:0", dtype=torch.long)

    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device="cuda:0")
    runner.load(spec["checkpoint_path"])
    policy = runner.get_inference_policy(device="cuda:0")

    obs, _ = env.get_observations()
    origins = unwrapped.scene.env_origins
    probes = [(0.45, -2.25), (0.45, +2.25), (0.95, -2.25), (0.95, +2.25)]
    records_by_seed: Dict[str, List[Dict[str, Any]]] = {str(s): [] for s in args.seeds}

    measured_geom: Dict[str, float] = {}

    with torch.inference_mode():
        for idx, (s, c_i, course) in enumerate(course_specs):
            y_off = arena_y_offs[idx]
            unwrapped.episode_length_buf.zero_()
            robot.write_joint_state_to_sim(robot.data.default_joint_pos.clone(), torch.zeros_like(robot.data.default_joint_vel))
            rs = robot.data.default_root_state.clone()
            for e_i, (_, y_lane) in enumerate(probes):
                rs[e_i, 0] = origins[e_i, 0] - 6.8
                rs[e_i, 1] = origins[e_i, 1] + y_off + y_lane
                rs[e_i, 2] = origins[e_i, 2] + base_z
                rs[e_i, 3] = 1.0
                rs[e_i, 4:] = 0.0
            robot.write_root_state_to_sim(rs)

            # Settle standing on dry start apron (25 steps = 0.50 s)
            for _ in range(25):
                cmd = unwrapped.command_manager.get_command("base_velocity")
                cmd.zero_()
                obs = unwrapped.observation_manager.compute_group("policy")
                obs, _, _, _ = env.step(policy(obs))

            if not measured_geom:
                masses = robot.root_physx_view.get_masses()[0].cpu().numpy()
                total_mass = float(np.sum(masses))
                bpos = robot.data.body_com_pos_w[0].cpu().numpy()
                com_z = float(np.sum(masses * (bpos[:, 2] - Z_TOP)) / max(total_mass, 1e-6))
                fpos = robot.data.body_pos_w[0, foot_ids_t, :2].cpu().numpy()
                sup_w = float(np.max(fpos[:, 1]) - np.min(fpos[:, 1]))
                sup_l = float(np.max(fpos[:, 0]) - np.min(fpos[:, 0]))
                v_crit_hof = 0.5 * sup_w * math.sqrt(9.81 / max(com_z, 0.05))
                measured_geom = {
                    "mass_kg": round(total_mass, 4),
                    "com_height_m": round(com_z, 4),
                    "support_width_m": round(sup_w, 4),
                    "support_length_m": round(sup_l, 4),
                    "v_crit_hof_mps": round(v_crit_hof, 4),
                    "w_over_h": round(sup_w / max(com_z, 0.05), 4),
                    "num_feet": len(foot_ids),
                    "num_dof": int(robot.num_joints),
                }

            ever_fell = torch.zeros(num_envs, dtype=torch.bool, device="cuda:0")
            logged_fall = [False] * num_envs
            slip_accum = torch.zeros(num_envs, device="cuda:0")
            power_accum = torch.zeros(num_envs, device="cuda:0")
            vx_accum = torch.zeros(num_envs, device="cuda:0")
            valid_sub_cnt = torch.zeros(num_envs, device="cuda:0")
            last_alive_x = torch.full((num_envs,), -6.8, device="cuda:0")
            last_alive_y = torch.tensor([p[1] for p in probes], device="cuda:0", dtype=torch.float32)
            win_steps = 0

            # 800 steps = 16.0 s @ 50 Hz
            for st_i in range(800):
                rel_x = robot.data.root_pos_w[:, 0] - origins[:, 0]
                rel_y = (robot.data.root_pos_w[:, 1] - origins[:, 1]) - y_off
                q = robot.data.root_quat_w
                yaw = torch.atan2(2.0 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1.0 - 2.0 * (q[:, 2] ** 2 + q[:, 3] ** 2))
                cmd = unwrapped.command_manager.get_command("base_velocity")
                w_list = []
                for e_i, (v_p, y_lane) in enumerate(probes):
                    des_h = math.atan2(y_lane - float(rel_y[e_i]), 3.0)
                    yerr = _wrap_angle(des_h - float(yaw[e_i]))
                    w_val = float(max(-0.85, min(0.85, 1.3 * yerr)))
                    w_list.append(w_val)
                    cmd[e_i, 0] = v_p
                    cmd[e_i, 1] = 0.0
                    cmd[e_i, 2] = w_val

                obs = unwrapped.observation_manager.compute_group("policy")
                obs, _, dones, extras = env.step(policy(obs))
                time_outs = extras.get("time_outs", torch.zeros_like(dones))
                nat = (dones > 0) & (time_outs <= 0)
                ever_fell |= nat
                alive_b = ~ever_fell

                last_alive_x = torch.where(alive_b, rel_x, last_alive_x)
                last_alive_y = torch.where(alive_b, rel_y, last_alive_y)

                f_vel_xy = torch.linalg.norm(robot.data.body_lin_vel_w[:, foot_ids_t, :2], dim=-1)
                f_fz = contact_sensor.data.net_forces_w[:, foot_cids_t, 2].clamp(min=0.0)
                st_slip = (f_vel_xy * f_fz).sum(dim=-1) / f_fz.sum(dim=-1).clamp(min=1e-3)
                mech_p = (robot.data.applied_torque * robot.data.joint_vel).abs().sum(dim=-1)
                vx_b = robot.data.root_lin_vel_b[:, 0]

                zero_v = torch.zeros_like(st_slip)
                slip_accum += torch.where(alive_b, st_slip, zero_v)
                power_accum += torch.where(alive_b, mech_p, zero_v)
                vx_accum += torch.where(alive_b, vx_b, zero_v)
                valid_sub_cnt += alive_b.float()
                win_steps += 1

                if win_steps == 20:
                    denom = valid_sub_cnt.clamp(min=1.0)
                    mean_slip = (slip_accum / denom).cpu().numpy()
                    mean_p = (power_accum / denom).cpu().numpy()
                    mean_vx = (vx_accum / denom).cpu().numpy()
                    valid_np = valid_sub_cnt.cpu().numpy()
                    fell_np = ever_fell.cpu().numpy()
                    ax_np = last_alive_x.cpu().numpy()
                    ay_np = last_alive_y.cpu().numpy()

                    for e_i, (v_p, _) in enumerate(probes):
                        if valid_np[e_i] <= 0.0:
                            continue
                        if fell_np[e_i] and logged_fall[e_i]:
                            continue
                        cx_val = float(ax_np[e_i])
                        cy_val = float(ay_np[e_i])
                        if -4.0 <= cx_val <= 8.0 and abs(cy_val) <= 4.3:
                            surf_gt = query_isaac_surface_at(course, cx_val, cy_val).name
                            records_by_seed[str(s)].append({
                                "source_embodiment": args.source_robot,
                                "seed": int(s),
                                "course_idx": int(c_i),
                                "course_id": course.course_id,
                                "x": round(cx_val, 3),
                                "y": round(cy_val, 3),
                                "v_cmd": float(v_p),
                                "w_cmd": round(float(w_list[e_i]), 4),
                                "vx_actual": round(float(mean_vx[e_i]), 4),
                                "stance_slip_mps": round(float(mean_slip[e_i]), 4),
                                "mech_power_w": round(float(mean_p[e_i]), 2),
                                "fell_natural": bool(fell_np[e_i]),
                                "surface_gt_audit_only": surf_gt,
                            })
                        if fell_np[e_i]:
                            logged_fall[e_i] = True

                    slip_accum.zero_()
                    power_accum.zero_()
                    vx_accum.zero_()
                    valid_sub_cnt.zero_()
                    win_steps = 0

    out_payload = {
        "source_embodiment": args.source_robot,
        "task_id": spec["task_id"],
        "measured_geometry": measured_geom,
        "seeds": [int(s) for s in args.seeds],
        "train_courses_per_seed": int(args.train_courses_per_seed),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "records_by_seed": records_by_seed,
        "counts_by_seed": {k: len(v) for k, v in records_by_seed.items()},
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(f"STAGE_A_OK {args.source_robot}: geom={measured_geom} counts={out_payload['counts_by_seed']} elapsed={out_payload['elapsed_sec']}s", flush=True)

    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
