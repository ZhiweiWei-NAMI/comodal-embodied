#!/usr/bin/env python3
"""Render Real 3D Isaac Sim 4.5 RTX 3-Way Visual Proof (`node_043`): Unseen Tall Humanoid H1-Rough (51.4 kg, ZERO Humanoid Training Data).

Uses the EXACT certified `node_041b-v2b` bundle (`/mnt/nas/zhiweiw/scratch/u_physreuse_tmp/node041b_v2b_bundles/seed_1`,
trained ONLY on 3 quadrupeds A1 + Go2 + ANYmal-C) on `course_idx=0` with `--enable_cameras` on 1 idle GPU (~45 s):
  - Env 0 (Left):   Unmodified Official ETH Zurich `WVN` (`3d6d9d95`, ~852 B/frame, 2,467 ms Rx) -> FALLS in PhysX 5
  - Env 1 (Center): `B4_Mismatched_Target_Morph` (agile quadruped `go2_flat` morph, ~81 B/frame) -> FALLS in PhysX 5
  - Env 2 (Right):  `Ours_ARD_StudentT_GP` (80 B/frame PQ-8, 4.3 ms Rx = 569x faster, Hof XCoM) -> DETOURS & REACHES GOAL

Outputs:
  - `assets/u_physreuse/demos/node043_h1_physx5_3way_wvn_b4_ours.gif`
  - `assets/u_physreuse/demos/node043_h1_physx5_3way_storyboard.png`
"""

from __future__ import annotations

import argparse
import math
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--bundle_dir", type=str, default="/mnt/nas/zhiweiw/scratch/u_physreuse_tmp/node041b_v2b_bundles")
parser.add_argument("--seed", type=int, default=1)
parser.add_argument("--course_idx", type=int, default=0)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
args.enable_cameras = True
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import gymnasium as gym
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F
from rsl_rl.runners import OnPolicyRunner

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.sensors import CameraCfg
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg

from u_physreuse.alignment.ffm_pq8_aligner import CodecPacketizer, PQ8Codebook
from u_physreuse.memory.student_t_ard_gp import UnifiedARDStudentTGP
from u_physreuse.real_sim.isaac_hetero_nav import (
    ISAAC_SLAB_BAND_CXS,
    ISAAC_SLAB_LAT_CYS,
    ISAAC_SURFACE_LIBRARY,
    course_to_slab_surface_grid,
)
from scripts.u_physreuse.build_node041b_isaac_bundles import (
    OfficialWVNAdapter,
    build_v2_bifurcated_eval_course,
    geom_to_mu_4d,
)

LANE_YS: Tuple[float, ...] = (-2.25, +2.25)
CANDIDATE_SPEEDS: Tuple[float, ...] = (0.45, 0.95)
MAX_YAW_RATE: float = 0.85
H1_SPEC: Dict[str, str] = {
    "task_id": "Isaac-Velocity-Rough-H1-v0",
    "usd_path": "/mnt/nas/zhiweiw/data/isaac_pretrained/robots/Unitree/H1/h1_minimal.usd",
    "checkpoint_path": "/mnt/nas/zhiweiw/data/isaac_pretrained/checkpoints/Isaac-Velocity-Rough-H1-v0/checkpoint.pt",
    "foot_pattern": ".*ankle_link",
}


def _wrap_angle(a: float) -> float:
    return float((a + math.pi) % (2.0 * math.pi) - math.pi)


def _tile_idx(xs: np.ndarray, ys: np.ndarray, x: float, y: float) -> Tuple[int, int]:
    return int(np.argmin(np.abs(xs - float(x)))), int(np.argmin(np.abs(ys - float(y))))


def _footprint_cells(xs: np.ndarray, ys: np.ndarray, sup_l: float, sup_w: float, x: float, gx: float) -> Tuple[np.ndarray, np.ndarray, float]:
    half_l, half_w = 0.5 * float(sup_l), 0.5 * float(sup_w)
    look_near = min(gx - 0.5, x + max(1.2, float(sup_l)))
    look_far = min(gx - 0.5, x + max(3.4, 2.5 * float(sup_l)))
    cells = [_tile_idx(xs, ys, lx + dx, ly + dy) for ly in LANE_YS for lx in (look_near, look_far) for dx in (-half_l, half_l) for dy in (-half_w, half_w)]
    unique, inverse = np.unique(np.asarray(cells, dtype=np.int32), axis=0, return_inverse=True)
    return unique, inverse.reshape(len(LANE_YS), 2, 4), float(look_far)


def _footprint_risks_gp(gp_slip: UnifiedARDStudentTGP, gp_vdef: UnifiedARDStudentTGP, z_cells: np.ndarray, footprints: np.ndarray, mu_eval: np.ndarray, vc: float) -> np.ndarray:
    m = len(z_cells)
    z_f64 = np.asarray(z_cells, dtype=np.float64)
    mu_rep = np.repeat(mu_eval[None, :], m, axis=0)
    p_by_s, vd_by_s = [], []
    for sp in CANDIDATE_SPEEDS:
        act_rep = np.repeat(np.array([[float(sp), 0.0]], dtype=np.float64), m, axis=0)
        p_arr, _, _ = gp_slip.predict_exceedance_prob(z_f64, mu_rep, act_rep, vc)
        vd_arr, _ = gp_vdef.predict_batch(z_f64, mu_rep, act_rep)
        p_by_s.append(np.clip(p_arr, 0.0, 1.0))
        vd_by_s.append(np.clip(vd_arr, 0.0, 1.0))
    risks = np.zeros((len(LANE_YS), len(CANDIDATE_SPEEDS), 2), dtype=np.float64)
    for l_i, corners in enumerate(footprints):
        flat = corners.ravel()
        for s_i in range(len(CANDIDATE_SPEEDS)):
            risks[l_i, s_i, 0] = float(np.max(p_by_s[s_i][flat]))
            risks[l_i, s_i, 1] = float(np.max(vd_by_s[s_i][flat]))
    return risks


def _footprint_risks_wvn(wvn: OfficialWVNAdapter, feat_cells: np.ndarray, footprints: np.ndarray) -> np.ndarray:
    cp = wvn.predict_failure_probs(feat_cells)
    risks = np.zeros((len(LANE_YS), len(CANDIDATE_SPEEDS), 2), dtype=np.float64)
    for l_i, corners in enumerate(footprints):
        pw = float(np.max(cp[corners.ravel()]))
        for s_i in range(len(CANDIDATE_SPEEDS)):
            risks[l_i, s_i, 0] = pw
    return risks


def _select_candidate_si_expected_time(risks: np.ndarray, x: float, y: float, gx: float, gy: float, look_far: float, t_rem_s: float) -> Tuple[float, float]:
    best_exp_t, best_ly, best_v = math.inf, LANE_YS[0], CANDIDATE_SPEEDS[0]
    t_rem = max(0.20, float(t_rem_s))
    dx_near, dx_rem = max(0.0, float(look_far) - float(x)), max(0.0, float(gx) - float(look_far))
    for l_i, ly in enumerate(LANE_YS):
        d_arc = math.hypot(dx_near, float(ly) - float(y)) + math.hypot(dx_rem, float(gy) - float(ly))
        for s_i, vc in enumerate(CANDIDATE_SPEEDS):
            pf, vd = float(np.clip(risks[l_i, s_i, 0], 0.0, 1.0)), float(np.clip(risks[l_i, s_i, 1], 0.0, 1.0))
            v_eff = float(vc) * (1.0 - vd)
            t_trav = t_rem if v_eff <= 1e-9 else min(t_rem, d_arc / v_eff)
            exp_t = pf * t_rem + (1.0 - pf) * t_trav
            if exp_t < best_exp_t:
                best_exp_t, best_ly, best_v = exp_t, float(ly), float(vc)
    return best_ly, best_v

PANELS: Tuple[Tuple[str, str, Tuple[int, int, int]], ...] = (
    ("B6_Official_WVN_WebP", "Official WVN (852 B, 2467 ms)", (220, 68, 55)),
    ("B4_Mismatched_Target_Morph", "Mismatched Morph (go2_flat)", (230, 145, 35)),
    ("Ours_ARD_StudentT_GP_k0", "Ours PQ-8 + VB-GP (80 B, 4.3 ms)", (34, 175, 95)),
)


def main() -> None:
    t0 = time.perf_counter()
    torch.set_num_threads(1)
    spec = H1_SPEC
    seed = int(args.seed)
    c_i = int(args.course_idx)
    course = build_v2_bifurcated_eval_course(seed=seed + 100, course_idx=c_i)
    seed_dir = Path(args.bundle_dir) / f"seed_{seed}"
    tile = dict(np.load(seed_dir / f"eval_course_{c_i}.npz"))
    xs_t = tile["xs"].astype(np.float32)
    ys_t = tile["ys"].astype(np.float32)

    cb_ckpt = torch.load(seed_dir / "pq8_codebook.pt", map_location="cpu", weights_only=False)
    z_dim = int(cb_ckpt["z_dim"])
    codebook = PQ8Codebook(latent_dim=z_dim, num_subspaces=8, num_codewords=1024)
    codebook.load_state_dict(cb_ckpt["codebook_state"])
    codebook.eval()
    packetizer = CodecPacketizer(latent_dim=z_dim)

    with open(seed_dir / "gps.pkl", "rb") as f:
        gp_pack = pickle.load(f)
    gp_slip: UnifiedARDStudentTGP = gp_pack["gp_slip"]
    gp_vdef: UnifiedARDStudentTGP = gp_pack["gp_vdef"]
    src_geoms: Dict[str, Dict[str, float]] = gp_pack["src_geoms"]
    wvn_k0 = OfficialWVNAdapter.load_state(seed_dir / "official_wvn.pt", seed=seed)

    mu_go2 = geom_to_mu_4d(src_geoms["go2_flat"])
    vc_go2 = float(src_geoms["go2_flat"]["v_crit_hof_mps"])

    def pq8_rt(z_cont: np.ndarray, anchors_xyz: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            _, idx_t, _ = codebook(torch.from_numpy(z_cont.astype(np.float32)))
            pkt, _ = packetizer.encode_pq8_frame(
                indices=idx_t.cpu().numpy(),
                anchor_xyz=anchors_xyz.astype(np.float32),
                anchor_radius=np.full(len(z_cont), 1.0, dtype=np.float32),
            )
            z_q, _, _, _ = packetizer.decode_pq8_frame(packet=pkt, num_regions=len(z_cont), codebook=codebook)
            return F.normalize(z_q, dim=-1).cpu().numpy().astype(np.float64)

    num_envs = 3
    Z_TOP = 0.05
    env_cfg = parse_env_cfg(spec["task_id"], device="cuda:0", num_envs=num_envs)
    agent_cfg = load_cfg_from_registry(spec["task_id"], "rsl_rl_cfg_entry_point")
    env_cfg.scene.env_spacing = 48.0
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
    if hasattr(env_cfg.scene, "height_scanner") and env_cfg.scene.height_scanner is not None:
        env_cfg.scene.height_scanner.mesh_prim_paths = ["/World/ground"]
    env_cfg.episode_length_s = 120.0

    base_z = env_cfg.scene.robot.init_state.pos[2] + Z_TOP
    sx, sy = course.start_xy
    gx, gy = course.goal_xy
    env_cfg.scene.robot.init_state.pos = (sx, sy, base_z)

    vis_colors = {
        "dry_firm": (0.56, 0.54, 0.50),
        "wet_slick": (0.28, 0.35, 0.42),
        "black_ice": (0.52, 0.74, 0.92),
    }

    def add_slab(name: str, cx: float, cy: float, sx_m: float, sy_m: float, sname: str) -> None:
        sc = ISAAC_SURFACE_LIBRARY[sname]
        setattr(
            env_cfg.scene,
            name,
            AssetBaseCfg(
                prim_path=f"{{ENV_REGEX_NS}}/{name}",
                spawn=sim_utils.CuboidCfg(
                    size=(sx_m, sy_m, 0.10),
                    collision_props=sim_utils.CollisionPropertiesCfg(),
                    physics_material=sim_utils.RigidBodyMaterialCfg(
                        static_friction=float(sc.static_friction),
                        dynamic_friction=float(sc.dynamic_friction),
                        restitution=0.0,
                        friction_combine_mode="multiply",
                    ),
                    visual_material=sim_utils.PreviewSurfaceCfg(
                        diffuse_color=vis_colors[sname],
                        roughness=0.08 if sname == "black_ice" else (0.35 if sname == "wet_slick" else 0.85),
                    ),
                ),
                init_state=AssetBaseCfg.InitialStateCfg(pos=(cx, cy, Z_TOP - 0.05)),
            ),
        )

    add_slab("slab_start", -6.4, 0.0, 4.8, 9.0, "dry_firm")
    add_slab("slab_goal", +9.75, 0.0, 3.5, 9.0, "dry_firm")
    grid = course_to_slab_surface_grid(course)
    for b_i, cx in enumerate(ISAAC_SLAB_BAND_CXS):
        for l_i, cy in enumerate(ISAAC_SLAB_LAT_CYS):
            add_slab(f"slab_b{b_i}_l{l_i}", cx, cy, 2.0, 4.5, grid[b_i][l_i])

    env_cfg.scene.goal_beacon = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/goal_beacon",
        spawn=sim_utils.CylinderCfg(
            radius=0.38, height=1.35,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.15, 0.88, 0.35)),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(gx, gy, Z_TOP + 0.68)),
    )
    env_cfg.scene.cam = CameraCfg(
        prim_path="{ENV_REGEX_NS}/cam",
        update_period=0.0,
        height=300,
        width=400,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=17.0, horizontal_aperture=24.0),
        offset=CameraCfg.OffsetCfg(pos=(-8.5, -7.8, 6.8), rot=(0.86, 0.28, 0.14, 0.40), convention="world"),
    )

    raw_env = gym.make(spec["task_id"], cfg=env_cfg)
    env = RslRlVecEnvWrapper(raw_env, clip_actions=getattr(agent_cfg, "clip_actions", None))
    unwrapped = env.unwrapped
    robot = unwrapped.scene["robot"]
    cam = unwrapped.scene["cam"]
    origins = unwrapped.scene.env_origins
    eyes = origins + torch.tensor([-8.0, -8.2, 6.8], device="cuda:0")
    targets = origins + torch.tensor([1.8, 0.0, 0.5], device="cuda:0")
    cam.set_world_poses_from_view(eyes=eyes, targets=targets)

    rmats = robot.root_physx_view.get_material_properties().clone()
    rmats[:, :, 0] = 1.00
    rmats[:, :, 1] = 1.00
    rmats[:, :, 2] = 0.0
    robot.root_physx_view.set_material_properties(rmats, torch.arange(num_envs, dtype=torch.int32))

    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device="cuda:0")
    runner.load(spec["checkpoint_path"])
    policy = runner.get_inference_policy(device="cuda:0")

    foot_ids, _ = robot.find_bodies(spec["foot_pattern"])
    foot_ids_t = torch.tensor(foot_ids, dtype=torch.long, device="cuda:0")

    obs, _ = env.get_observations()
    rs = robot.data.default_root_state.clone()
    rs[:, 0] = origins[:, 0] + sx
    rs[:, 1] = origins[:, 1] + sy
    rs[:, 2] = origins[:, 2] + base_z
    robot.write_root_state_to_sim(rs)

    for _ in range(15):
        unwrapped.command_manager.get_command("base_velocity").zero_()
        obs = unwrapped.observation_manager.compute_group("policy")
        obs, _, _, _ = env.step(policy(obs))

    # Measure H1 USD geometry from PhysX 5
    masses = robot.root_physx_view.get_masses()[0].cpu().numpy()
    bpos = robot.data.body_com_pos_w[0].cpu().numpy()
    com_z = float(np.sum(masses * bpos[:, 2]) / max(np.sum(masses), 1e-6)) - Z_TOP
    fpos = robot.data.body_pos_w[0, foot_ids_t, :2].cpu().numpy()
    sup_w = float(max(0.05, np.max(fpos[:, 1]) - np.min(fpos[:, 1])))
    sup_l = float(max(0.02, np.max(fpos[:, 0]) - np.min(fpos[:, 0])))
    v_crit_h1 = 0.5 * sup_w * math.sqrt(9.81 / max(com_z, 0.05))
    h1_geom = {"mass_kg": float(np.sum(masses)), "com_height_m": com_z, "support_width_m": sup_w, "support_length_m": sup_l, "v_crit_hof_mps": v_crit_h1}
    mu_h1 = geom_to_mu_4d(h1_geom)

    ever_fell = [False, False, False]
    goal_reached = [False, False, False]
    lane_commit = [sy, sy, sy]
    lane_commit_until_x = [-1e9, -1e9, -1e9]
    v_commit = [CANDIDATE_SPEEDS[1]] * 3
    frames_3way: List[Tuple[float, Image.Image]] = []
    max_sim_s = 24.0
    max_ticks = int(round(max_sim_s / 0.20))

    with torch.no_grad():
        for tick in range(max_ticks):
            sim_t = tick * 0.20
            t_rem = max(0.20, max_sim_s - sim_t)
            rel_x = (robot.data.root_pos_w[:, 0] - origins[:, 0]).cpu().numpy()
            rel_y = (robot.data.root_pos_w[:, 1] - origins[:, 1]).cpu().numpy()
            q = robot.data.root_quat_w
            yaw = torch.atan2(2.0 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1.0 - 2.0 * (q[:, 2] ** 2 + q[:, 3] ** 2)).cpu().numpy()

            v_cmds = np.zeros(num_envs, dtype=np.float32)
            w_cmds = np.zeros(num_envs, dtype=np.float32)
            do_replan = (tick % 2 == 0)

            for e_i, (method, _, _) in enumerate(PANELS):
                if ever_fell[e_i] or goal_reached[e_i]:
                    continue
                x_e, y_e, yaw_e = float(rel_x[e_i]), float(rel_y[e_i]), float(yaw[e_i])
                if math.hypot(gx - x_e, gy - y_e) <= 1.50:
                    goal_reached[e_i] = True
                    continue
                if do_replan:
                    uniq, fps, look_far = _footprint_cells(xs_t, ys_t, sup_l, sup_w, x_e, gx)
                    ixs, iys = uniq[:, 0], uniq[:, 1]
                    anchors = np.column_stack((xs_t[ixs], ys_t[iys], np.zeros(len(ixs)))).astype(np.float32)
                    if method == "B6_Official_WVN_WebP":
                        risks = _footprint_risks_wvn(wvn_k0, tile["feat_webp_clip"][ixs, iys].astype(np.float32), fps)
                    elif method == "B4_Mismatched_Target_Morph":
                        z_q = pq8_rt(tile["z_raw"][ixs, iys], anchors)
                        risks = _footprint_risks_gp(gp_slip, gp_vdef, z_q, fps, mu_go2, vc_go2)
                    else:
                        z_q = pq8_rt(tile["z_raw"][ixs, iys], anchors)
                        risks = _footprint_risks_gp(gp_slip, gp_vdef, z_q, fps, mu_h1, v_crit_h1)
                    best_ly, best_v = _select_candidate_si_expected_time(risks, x_e, y_e, gx, gy, look_far, t_rem)
                    if x_e >= lane_commit_until_x[e_i] or abs(best_ly - lane_commit[e_i]) > 1.5:
                        lane_commit[e_i] = best_ly
                        lane_commit_until_x[e_i] = x_e + 1.8
                    v_commit[e_i] = best_v
                target_y = gy if x_e >= 7.8 else lane_commit[e_i]
                v_cmd = v_commit[e_i]
                des_h = math.atan2(target_y - y_e, max(2.2, min(4.0, gx - x_e)))
                yerr = _wrap_angle(des_h - yaw_e)
                w_cmds[e_i] = float(np.clip(1.35 * yerr, -MAX_YAW_RATE, MAX_YAW_RATE))
                v_cmds[e_i] = float(np.clip(v_cmd * (1.0 - 0.25 * min(1.0, abs(yerr))), CANDIDATE_SPEEDS[0] * 0.85, CANDIDATE_SPEEDS[1]))

            cmd = unwrapped.command_manager.get_command("base_velocity")
            for e_i in range(num_envs):
                cmd[e_i, 0] = float(v_cmds[e_i])
                cmd[e_i, 1] = 0.0
                cmd[e_i, 2] = float(w_cmds[e_i])
            obs = unwrapped.observation_manager.compute_group("policy")

            for _ in range(10):  # 0.20 s
                obs, _, dones, extras = env.step(policy(obs))
                time_outs = extras.get("time_outs", torch.zeros_like(dones))
                nat = ((dones > 0) & (time_outs <= 0)).cpu().numpy()
                rx_s = (robot.data.root_pos_w[:, 0] - origins[:, 0]).cpu().numpy()
                ry_s = (robot.data.root_pos_w[:, 1] - origins[:, 1]).cpu().numpy()
                for e_i in range(num_envs):
                    if not ever_fell[e_i] and not goal_reached[e_i]:
                        if bool(nat[e_i]):
                            ever_fell[e_i] = True
                        elif math.hypot(gx - float(rx_s[e_i]), gy - float(ry_s[e_i])) <= 1.50:
                            goal_reached[e_i] = True

            # Capture synchronized 3-way RTX frame every 0.40 s
            if tick % 2 == 0:
                cam.update(dt=0.40)
                rgb = cam.data.output["rgb"][:, :, :, :3].cpu().numpy().astype(np.uint8)
                W, H = rgb.shape[2], rgb.shape[1]
                bar_h = 34
                canvas = Image.new("RGB", (W * 3 + 8, H + bar_h), (18, 22, 28))
                draw = ImageDraw.Draw(canvas)
                for e_i, (_, title, col) in enumerate(PANELS):
                    x0 = e_i * (W + 4)
                    panel_im = Image.fromarray(rgb[e_i])
                    canvas.paste(panel_im, (x0, bar_h))
                    status = "FELL (PhysX 5)" if ever_fell[e_i] else ("GOAL REACHED!" if goal_reached[e_i] else f"t={sim_t:4.1f}s x={rel_x[e_i]:4.1f}m")
                    s_col = (255, 95, 85) if ever_fell[e_i] else ((90, 240, 140) if goal_reached[e_i] else (230, 235, 240))
                    draw.rectangle([x0, 0, x0 + W, bar_h - 1], fill=(24, 28, 36))
                    draw.rectangle([x0, 0, x0 + 6, bar_h - 1], fill=col)
                    draw.text((x0 + 12, 4), title, fill=(245, 248, 255))
                    draw.text((x0 + 12, 18), status, fill=s_col)
                frames_3way.append((sim_t, canvas))

            if all(ever_fell[i] or goal_reached[i] for i in range(num_envs)):
                break

    out_dir = PROJECT_ROOT / "assets" / "u_physreuse" / "demos"
    out_dir.mkdir(parents=True, exist_ok=True)
    gif_path = out_dir / "node043_h1_physx5_3way_wvn_b4_ours.gif"
    png_path = out_dir / "node043_h1_physx5_3way_storyboard.png"

    pil_frames = [im.resize((960, int(round(im.size[1] * 960 / im.size[0]))), Image.BILINEAR) for _, im in frames_3way]
    # Hold final frame 1.6 s for viewer clarity
    pil_frames.extend([pil_frames[-1]] * 6)
    pil_frames[0].save(
        gif_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=200,
        loop=0,
        optimize=True,
    )

    # 4-timestamp storyboard
    idxs = np.linspace(0, len(frames_3way) - 1, 4).round().astype(int)
    w0, h0 = frames_3way[0][1].size
    board = Image.new("RGB", (w0, h0 * 4 + 12), (12, 15, 20))
    for r_i, fi in enumerate(idxs):
        board.paste(frames_3way[int(fi)][1], (0, r_i * (h0 + 4)))
    board.save(png_path)

    print(
        f"NODE043_RENDER_OK: fell={ever_fell} goal={goal_reached} frames={len(frames_3way)} "
        f"gif={gif_path.stat().st_size/1e6:.2f}MB png={png_path.stat().st_size/1e6:.2f}MB elapsed={time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    os._exit(0)


if __name__ == "__main__":
    main()
