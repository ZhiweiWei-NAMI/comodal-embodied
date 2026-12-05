#!/usr/bin/env python3
"""Headless Isaac Lab 2.1.0 Locomotion Reference Evaluator (`walk.pt` 10x20s).

Runs inside `docker/run_isaac.sh` when GPU free VRAM >= 4096 MiB (enforcing >= 1024 MiB
runtime reserve). Evaluates upstream `TienKung-Lab/Exported_policy/walk.pt` across the
exact 10x20s `cmd_schedule` used in MuJoCo 3.3.2 Gate 1B, with:
  - Single-component `--run-id` validation and `/mnt/nas/zhiweiw` output containment
  - Pre-init `>= 4096 MiB` free GPU VRAM check before `SimulationApp`
  - `terrain_type = "plane"`, `cfg.scene.seed = 42`, `cfg.noise.add_noise = False`
  - Zero domain-randomization reset jitter (`pose_range={}`, `velocity_range={}`,
    `position_range=(1.0, 1.0)`, `add_base_mass=None`, `push_robot=None`, `mu=1.0`)
  - Unified left-foot vertical contact force (`> 10.0 N`, 0.25 s debounce) cadence

Writes `/mnt/nas/zhiweiw/data/episodes/<run_id>/isaac_tiangong_parity.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

NAS_USER_ROOT = Path("/mnt/nas/zhiweiw").resolve()


def _validate_run_out_dir(run_id: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run_id or ""):
        raise ValueError(f"Invalid --run-id='{run_id}': must match ^[A-Za-z0-9_-]+$ (single safe path component).")
    out_dir = (Path("/mnt/nas/zhiweiw/data/episodes") / run_id).resolve()
    if out_dir != NAS_USER_ROOT and NAS_USER_ROOT not in out_dir.parents:
        raise ValueError(f"Output directory '{out_dir}' escapes '{NAS_USER_ROOT}'.")
    return out_dir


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
    parser = argparse.ArgumentParser(description="Evaluate Tiangong walk.pt in Isaac Lab 2.1.0.")
    parser.add_argument("--run-id", type=str, default="realistic_v1")
    args = parser.parse_args()

    out_dir = _validate_run_out_dir(args.run_id)
    min_vram_mib = int(os.environ.get("MIN_FREE_VRAM_MIB", "4096"))
    if min_vram_mib < 4096:
        print(f"[ERROR] MIN_FREE_VRAM_MIB={min_vram_mib} violates 4096 MiB policy floor.", file=sys.stderr)
        sys.exit(1)
    _enforce_pre_init_vram(min_vram_mib)
    out_dir.mkdir(parents=True, exist_ok=True)

    os.chdir("/mnt/nas/zhiweiw/envs/tienkung_lab")

    from isaacsim import SimulationApp

    sim_app = SimulationApp({"headless": True, "hide_ui": True})

    import numpy as np
    import torch
    from legged_lab.envs.tienkung.tienkung_env import TienKungEnv
    from legged_lab.envs.tienkung.walk_cfg import TienKungWalkFlatEnvCfg

    cfg = TienKungWalkFlatEnvCfg()
    cfg.scene.seed = 42
    cfg.scene.num_envs = 1
    cfg.scene.terrain_type = "plane"
    cfg.scene.terrain_generator = None
    cfg.scene.max_episode_length_s = 40.0
    cfg.noise.add_noise = False
    cfg.commands.heading_command = False
    cfg.commands.rel_standing_envs = 0.0
    cfg.commands.resampling_time_range = (45.0, 45.0)
    cfg.commands.ranges.lin_vel_y = (0.0, 0.0)
    cfg.commands.ranges.ang_vel_z = (0.0, 0.0)
    cfg.domain_rand.action_delay.enable = False

    # Eliminate all startup & reset domain randomization for deterministic +X parity audit
    if hasattr(cfg.domain_rand.events, "push_robot"):
        cfg.domain_rand.events.push_robot = None
    if hasattr(cfg.domain_rand.events, "add_base_mass"):
        cfg.domain_rand.events.add_base_mass = None
    if hasattr(cfg.domain_rand.events, "physics_material") and cfg.domain_rand.events.physics_material is not None:
        cfg.domain_rand.events.physics_material.params["static_friction_range"] = (1.0, 1.0)
        cfg.domain_rand.events.physics_material.params["dynamic_friction_range"] = (1.0, 1.0)
        cfg.domain_rand.events.physics_material.params["restitution_range"] = (0.0, 0.0)
    if hasattr(cfg.domain_rand.events, "reset_base") and cfg.domain_rand.events.reset_base is not None:
        cfg.domain_rand.events.reset_base.params["pose_range"] = {}
        cfg.domain_rand.events.reset_base.params["velocity_range"] = {}
    if hasattr(cfg.domain_rand.events, "reset_robot_joints") and cfg.domain_rand.events.reset_robot_joints is not None:
        cfg.domain_rand.events.reset_robot_joints.params["position_range"] = (1.0, 1.0)
        cfg.domain_rand.events.reset_robot_joints.params["velocity_range"] = (0.0, 0.0)

    env = TienKungEnv(cfg=cfg, headless=True)
    policy_path = Path("/mnt/nas/zhiweiw/envs/tienkung_lab/Exported_policy/walk.pt")
    policy = torch.jit.load(str(policy_path), map_location=env.device)
    policy.eval()

    cmd_schedule = [0.45, 0.50, 0.55, 0.60, 0.50, 0.55, 0.60, 0.48, 0.52, 0.58]
    n_steps = int(round(20.0 / env.step_dt))  # 1000 policy steps @ 50 Hz
    speeds = []
    cadences = []
    falls = 0

    l_foot_sensor_ids, _ = env.contact_sensor.find_bodies("ankle_roll_l_link")
    l_idx = int(l_foot_sensor_ids[0])

    with torch.no_grad():
        for vx_cmd in cmd_schedule:
            env.command_generator.cfg.ranges.lin_vel_x = (float(vx_cmd), float(vx_cmd))
            env.reset(torch.tensor([0], device=env.device, dtype=torch.long))
            env.command_generator.vel_command_b[:, 0] = float(vx_cmd)
            env.command_generator.vel_command_b[:, 1] = 0.0
            env.command_generator.vel_command_b[:, 2] = 0.0
            actor_obs, _ = env.compute_observations()
            traj = []
            left_contacts = []
            fell = False
            for step in range(n_steps):
                act = policy(actor_obs)[:, :20]
                actor_obs, _, reset_buf, _ = env.step(act)

                root_pos = env.robot.data.root_pos_w[0].detach().cpu().numpy()
                if bool(reset_buf[0].item()) or float(root_pos[2]) < 0.58:
                    fell = True
                    break
                env.command_generator.vel_command_b[:, 0] = float(vx_cmd)
                env.command_generator.vel_command_b[:, 1] = 0.0
                env.command_generator.vel_command_b[:, 2] = 0.0
                t_s = (step + 1) * float(env.step_dt)
                traj.append((t_s, float(root_pos[0]), float(root_pos[1]), float(root_pos[2])))
                fz_l = float(env.contact_sensor.data.net_forces_w[0, l_idx, 2].detach().cpu().item())
                left_contacts.append(1 if fz_l > 10.0 else 0)

            if fell:
                falls += 1
            arr = np.asarray(traj, dtype=np.float64)
            steady_mask = arr[:, 0] >= 2.0 if len(arr) else np.zeros(0, dtype=bool)
            steady = arr[steady_mask] if len(arr) else arr
            if len(steady) < 2:
                speeds.append(None)
                cadences.append(None)
                continue
            mean_vx = float((steady[-1, 1] - steady[0, 1]) / max(steady[-1, 0] - steady[0, 0], 1e-6))
            lc = np.asarray(left_contacts, dtype=np.int32)[steady_mask]
            t_st = arr[steady_mask, 0]
            rising_times = []
            last_t = -10.0
            for k in range(1, len(lc)):
                if lc[k] == 1 and lc[k - 1] == 0 and (t_st[k] - last_t) >= 0.25:
                    rising_times.append(float(t_st[k]))
                    last_t = float(t_st[k])
            eff_dur = float(steady[-1, 0] - steady[0, 0])
            cad_hz = float((2.0 * len(rising_times)) / eff_dur) if eff_dur > 1e-6 else None
            speeds.append(mean_vx)
            cadences.append(cad_hz)

    valid_speeds = [x for x in speeds if x is not None]
    valid_cadences = [x for x in cadences if x is not None]
    payload = {
        "engine": "IsaacLab_2.1.0_IsaacSim_4.5.0",
        "embodiment": "tienkung2_lite_20dof_walk_pt",
        "trials": len(cmd_schedule),
        "valid_trials": len(valid_speeds),
        "falls": int(falls),
        "cmd_schedule_mps": cmd_schedule,
        "per_trial_vx_mps": [round(float(x), 4) if x is not None else None for x in speeds],
        "per_trial_cadence_hz": [round(float(x), 4) if x is not None else None for x in cadences],
        "mean_vx_mps": round(float(np.mean(valid_speeds)), 4) if len(valid_speeds) == len(cmd_schedule) else None,
        "mean_cadence_hz": round(float(np.mean(valid_cadences)), 4) if len(valid_cadences) == len(cmd_schedule) else None,
    }
    out_file = out_dir / "isaac_tiangong_parity.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[OK] Saved Isaac Lab 2.1.0 Tiangong reference -> {out_file}: {payload}")
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
