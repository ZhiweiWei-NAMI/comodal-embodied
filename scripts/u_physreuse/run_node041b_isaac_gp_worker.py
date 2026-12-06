#!/usr/bin/env python3
"""Stage C Worker (`node_041b-v2`) — 12-Arm Parallel Isaac Lab 2.1.0 PhysX 5 Closed-Loop Evaluator.

Evaluates ONE unseen held-out target embodiment (`g1_flat`, `g1_rough`, `h1_rough`, `go2_rough`, or
`anymal_d_flat`) for one seed across 4 unseen parity-disjoint multi-friction PhysX 5 courses
(`seed + 100`) with ALL 12 arms stepping in parallel inside a single PhysX 5 launch:

  0: B0_Blind_Local             (0 B, direct goal pursuit at 0.95 m/s)
  1: B1_Permuted_Outcomes       (PQ-8 wire, VB ARD GP fit on permuted source outcomes)
  2: B2_MultiRegion_WebP_CLIP   (real Pillow WebP bytes, z_webp -> VB ARD GP)
  3: B3_Uniform_Conservative    (0 B decoupled, direct goal pursuit at 0.45 m/s)
  4: B4_Mismatched_Target_Morph (PQ-8 wire, VB ARD GP evaluated with a mismatched source morphology)
  5: B5_Source_Evaluated_32B_Scalar (16 B scalar probabilities averaged across all three sources)
  6: B6_Official_WVN_WebP       (unmodified official wild_visual_navigation 3d6d9d95, k=0)
  7: B6_Official_WVN_k3         (unmodified official wild_visual_navigation 3d6d9d95, online k<=3)
  8: Ours_ARD_StudentT_GP_k0    (bit-exact PQ-8 + certified VB ARD Student-t GP + Hof 2005 XCoM)
  9: Ours_ARD_StudentT_GP_k3    (same + Csato & Opper 2002 online target contact updates, k<=3)
 10: Poison30_Ours_StudentT_GP  (from-scratch refit under 30% uniform Byzantine +2.5 m/s sensor spikes)
 11: Poison30_Gaussian_GP       (from-scratch Gaussian GP refit under identical 30% poisoning)

ALL comparable arms share:
  - Identical 4-corner physical footprint lookup `(+-support_length/2, +-support_width/2)`,
  - Identical zero-magic-number SI Expected Mission Time decision rule (units: seconds),
  - Identical official command envelope `CANDIDATE_SPEEDS = (0.45, 0.95)` m/s, `max_yaw = 0.85` rad/s,
  - ZERO hardcoded failure rules, ZERO cheat forces, ZERO post-fall telemetry contamination.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import pickle
import struct
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PRETRAINED_ROOT = Path("/mnt/nas/zhiweiw/data/isaac_pretrained")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--embodiment", type=str, required=True, choices=["g1_flat", "g1_rough", "h1_rough", "go2_rough", "anymal_d_flat"])
parser.add_argument("--seed", type=int, required=True)
parser.add_argument("--bundle_dir", type=str, default="/mnt/nas/zhiweiw/scratch/u_physreuse_tmp/node041b_v2_bundles")
parser.add_argument("--courses_per_seed", type=int, default=4)
parser.add_argument("--max_sim_s", type=float, default=28.0)
parser.add_argument("--out_json", type=str, required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F
from rsl_rl.runners import OnPolicyRunner

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg

from scripts.u_physreuse.build_node041b_isaac_bundles import (
    SOURCE_ROBOTS,
    VELOCITY_DEFICIT_CMD_FLOOR_MPS,
    OfficialWVNAdapter,
    build_v2_bifurcated_eval_course,
    geom_to_mu_4d,
    wvn_official_traversability,
)
from u_physreuse.alignment.ffm_pq8_aligner import CodecPacketizer, PQ8Codebook
from u_physreuse.memory.student_t_ard_gp import UnifiedARDStudentTGP
from u_physreuse.real_sim.isaac_hetero_nav import (
    ISAAC_SLAB_BAND_CXS,
    ISAAC_SLAB_LAT_CYS,
    ISAAC_SURFACE_LIBRARY,
    course_to_slab_surface_grid,
)

TARGET_SPECS: Dict[str, Dict[str, str]] = {
    "g1_flat": {
        "task_id": "Isaac-Velocity-Flat-G1-v0",
        "usd_path": str(PRETRAINED_ROOT / "robots/Unitree/G1/g1_minimal.usd"),
        "checkpoint_path": str(PRETRAINED_ROOT / "checkpoints/Isaac-Velocity-Flat-G1-v0/checkpoint.pt"),
        "foot_regex": ".*ankle_roll_link",
    },
    "g1_rough": {
        "task_id": "Isaac-Velocity-Rough-G1-v0",
        "usd_path": str(PRETRAINED_ROOT / "robots/Unitree/G1/g1_minimal.usd"),
        "checkpoint_path": str(PRETRAINED_ROOT / "checkpoints/Isaac-Velocity-Rough-G1-v0/checkpoint.pt"),
        "foot_regex": ".*ankle_roll_link",
    },
    "h1_rough": {
        "task_id": "Isaac-Velocity-Rough-H1-v0",
        "usd_path": str(PRETRAINED_ROOT / "robots/Unitree/H1/h1_minimal.usd"),
        "checkpoint_path": str(PRETRAINED_ROOT / "checkpoints/Isaac-Velocity-Rough-H1-v0/checkpoint.pt"),
        "foot_regex": ".*ankle_link",
    },
    "go2_rough": {
        "task_id": "Isaac-Velocity-Rough-Unitree-Go2-v0",
        "usd_path": str(PROJECT_ROOT / "assets/robots/go2/go2.usd"),
        "checkpoint_path": str(PRETRAINED_ROOT / "checkpoints/Isaac-Velocity-Rough-Unitree-Go2-v0/checkpoint.pt"),
        "foot_regex": ".*_foot",
    },
    "anymal_d_flat": {
        "task_id": "Isaac-Velocity-Flat-Anymal-D-v0",
        "usd_path": str(PRETRAINED_ROOT / "robots/ANYbotics/ANYmal-D/anymal_d_minimal.usd"),
        "checkpoint_path": str(PRETRAINED_ROOT / "checkpoints/Isaac-Velocity-Flat-Anymal-D-v0/checkpoint.pt"),
        "foot_regex": ".*FOOT",
    },
}

METHODS: Tuple[str, ...] = (
    "B0_Blind_Local",
    "B1_Permuted_Outcomes",
    "B2_MultiRegion_WebP_CLIP",
    "B3_Uniform_Conservative",
    "B4_Mismatched_Target_Morph",
    "B5_Source_Evaluated_32B_Scalar",
    "B6_Official_WVN_WebP",
    "B6_Official_WVN_k3",
    "Ours_ARD_StudentT_GP_k0",
    "Ours_ARD_StudentT_GP_k3",
    "Poison30_Ours_StudentT_GP",
    "Poison30_Gaussian_GP",
)

LANE_YS: Tuple[float, ...] = (-2.25, +2.25)
CANDIDATE_SPEEDS: Tuple[float, ...] = (0.45, 0.95)
MAX_YAW_RATE: float = 0.85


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


def _tile_idx(xs: np.ndarray, ys: np.ndarray, x: float, y: float) -> Tuple[int, int]:
    ix = int(np.argmin(np.abs(xs - float(x))))
    iy = int(np.argmin(np.abs(ys - float(y))))
    return ix, iy


def _footprint_cells(
    xs: np.ndarray,
    ys: np.ndarray,
    support_length_m: float,
    support_width_m: float,
    x: float,
    gx: float,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Map each candidate lane's near/far 4 physical footprint corners to unique tile indices."""
    half_l = 0.5 * float(support_length_m)
    half_w = 0.5 * float(support_width_m)
    look_near = min(gx - 0.5, x + max(1.2, float(support_length_m)))
    look_far = min(gx - 0.5, x + max(3.4, 2.5 * float(support_length_m)))
    cells = [
        _tile_idx(xs, ys, lx + dx, ly + dy)
        for ly in LANE_YS
        for lx in (look_near, look_far)
        for dx in (-half_l, half_l)
        for dy in (-half_w, half_w)
    ]
    unique, inverse = np.unique(np.asarray(cells, dtype=np.int32), axis=0, return_inverse=True)
    return unique, inverse.reshape(len(LANE_YS), 2, 4), float(look_far)


def _footprint_risks_gp(
    gp_slip: UnifiedARDStudentTGP,
    gp_vdef: UnifiedARDStudentTGP | None,
    z_cells: np.ndarray,
    footprints: np.ndarray,
    mu_eval: np.ndarray,
    v_crit_eval: float,
) -> np.ndarray:
    """Evaluate exact VB Student-t GP exceedance probability & velocity deficit on all footprint corners."""
    m = len(z_cells)
    z_f64 = np.asarray(z_cells, dtype=np.float64)
    mu_rep = np.repeat(mu_eval[None, :], m, axis=0)

    p_fail_by_s: List[np.ndarray] = []
    vdef_by_s: List[np.ndarray] = []
    for vc in CANDIDATE_SPEEDS:
        act_rep = np.repeat(np.array([[float(vc), 0.0]], dtype=np.float64), m, axis=0)
        p_arr, _, _ = gp_slip.predict_exceedance_prob(z_f64, mu_rep, act_rep, v_crit_eval)
        p_fail_by_s.append(np.clip(p_arr, 0.0, 1.0))
        if gp_vdef is not None:
            vd_arr, _ = gp_vdef.predict_batch(z_f64, mu_rep, act_rep)
            vdef_by_s.append(np.clip(vd_arr, 0.0, 1.0))

    risks = np.zeros((len(LANE_YS), len(CANDIDATE_SPEEDS), 2), dtype=np.float64)
    for l_i, corners in enumerate(footprints):
        flat = corners.ravel()
        for s_i in range(len(CANDIDATE_SPEEDS)):
            risks[l_i, s_i, 0] = float(np.max(p_fail_by_s[s_i][flat]))
            if gp_vdef is not None:
                risks[l_i, s_i, 1] = float(np.max(vdef_by_s[s_i][flat]))
    return risks


def _footprint_risks_wvn(
    wvn: OfficialWVNAdapter,
    feat_cells: np.ndarray,
    footprints: np.ndarray,
) -> np.ndarray:
    """Evaluate unmodified official WVN failure probability on the identical 4-corner footprint."""
    cell_p_fail = wvn.predict_failure_probs(feat_cells)
    risks = np.zeros((len(LANE_YS), len(CANDIDATE_SPEEDS), 2), dtype=np.float64)
    for l_i, corners in enumerate(footprints):
        p_worst = float(np.max(cell_p_fail[corners.ravel()]))
        for s_i in range(len(CANDIDATE_SPEEDS)):
            risks[l_i, s_i, 0] = p_worst
            risks[l_i, s_i, 1] = 0.0
    return risks


def _select_candidate_si_expected_time(
    risks: np.ndarray,
    x: float,
    y: float,
    gx: float,
    gy: float,
    look_x_far: float,
    t_rem_s: float,
) -> Tuple[float, float]:
    """Zero-magic-number SI Bayesian Expected Mission Time decision rule (units: seconds)."""
    best_exp_t = math.inf
    best_ly = LANE_YS[0]
    best_v = CANDIDATE_SPEEDS[0]
    t_rem = max(0.20, float(t_rem_s))
    dx_near = max(0.0, float(look_x_far) - float(x))
    dx_rem = max(0.0, float(gx) - float(look_x_far))
    for l_i, ly in enumerate(LANE_YS):
        d_arc = math.hypot(dx_near, float(ly) - float(y)) + math.hypot(dx_rem, float(gy) - float(ly))
        for s_i, vc in enumerate(CANDIDATE_SPEEDS):
            p_fail = float(np.clip(risks[l_i, s_i, 0], 0.0, 1.0))
            vdef = float(np.clip(risks[l_i, s_i, 1], 0.0, 1.0))
            v_eff = float(vc) * (1.0 - vdef)
            t_trav = t_rem if v_eff <= 1e-9 else min(t_rem, d_arc / v_eff)
            exp_t = p_fail * t_rem + (1.0 - p_fail) * t_trav
            if exp_t < best_exp_t:
                best_exp_t, best_ly, best_v = exp_t, float(ly), float(vc)
    return best_ly, best_v


def main() -> None:
    t0 = time.perf_counter()
    torch.set_num_threads(1)
    spec = TARGET_SPECS[args.embodiment]
    seed = int(args.seed)
    seed_dir = Path(args.bundle_dir) / f"seed_{seed}"

    # Load Stage B PQ-8 codebook, certified VB ARD Student-t GPs, and unmodified Official WVN
    cb_ckpt = torch.load(seed_dir / "pq8_codebook.pt", map_location="cpu", weights_only=False)
    z_dim = int(cb_ckpt["z_dim"])
    codebook = PQ8Codebook(latent_dim=z_dim, num_subspaces=8, num_codewords=1024)
    codebook.load_state_dict(cb_ckpt["codebook_state"])
    codebook.eval()
    codebook_perm = PQ8Codebook(latent_dim=z_dim, num_subspaces=8, num_codewords=1024)
    codebook_perm.load_state_dict(cb_ckpt["codebook_perm_state"])
    codebook_perm.eval()
    packetizer = CodecPacketizer(latent_dim=z_dim)

    with open(seed_dir / "gps.pkl", "rb") as f:
        gp_pack = pickle.load(f)
    gp_slip: UnifiedARDStudentTGP = gp_pack["gp_slip"]
    gp_vdef: UnifiedARDStudentTGP = gp_pack["gp_vdef"]
    gp_slip_perm: UnifiedARDStudentTGP = gp_pack["gp_slip_perm"]
    gp_vdef_perm: UnifiedARDStudentTGP = gp_pack["gp_vdef_perm"]
    gp_slip_p30_st: UnifiedARDStudentTGP = gp_pack["gp_slip_p30_st"]
    gp_slip_p30_gauss: UnifiedARDStudentTGP = gp_pack["gp_slip_p30_gauss"]
    src_geoms: Dict[str, Dict[str, float]] = gp_pack["src_geoms"]

    # Online-mutable clones for k<=3 arms (reset cleanly per (emb, seed) run, causal across courses!)
    gp_slip_k3 = copy.deepcopy(gp_slip)
    gp_vdef_k3 = copy.deepcopy(gp_vdef)

    wvn_k0 = OfficialWVNAdapter.load_state(seed_dir / "official_wvn.pt", seed=seed)
    wvn_k3 = wvn_k0.clone()

    source_morphologies = {
        robot: (geom_to_mu_4d(src_geoms[robot]), float(src_geoms[robot]["v_crit_hof_mps"]))
        for robot in SOURCE_ROBOTS
    }
    if args.embodiment == "go2_rough":
        h1_geom = {"mass_kg": 51.437, "com_height_m": 1.0059, "support_width_m": 0.3966, "v_crit_hof_mps": 0.6193}
        mismatch_source = "h1_rough"
        mu_mismatch, v_crit_mismatch = geom_to_mu_4d(h1_geom), float(h1_geom["v_crit_hof_mps"])
    else:
        mismatch_source = "go2_flat"
        mu_mismatch, v_crit_mismatch = source_morphologies["go2_flat"]

    def pq8_roundtrip(
        z_cont: np.ndarray, anchors_xyz: np.ndarray, cb: PQ8Codebook = codebook
    ) -> Tuple[np.ndarray, int]:
        with torch.no_grad():
            _, idx_t, _ = cb(torch.from_numpy(z_cont.astype(np.float32)))
            pkt, stats = packetizer.encode_pq8_frame(
                indices=idx_t.cpu().numpy(),
                anchor_xyz=anchors_xyz.astype(np.float32),
                anchor_radius=np.full(len(z_cont), 1.0, dtype=np.float32),
            )
            z_q, _, _, _ = packetizer.decode_pq8_frame(packet=pkt, num_regions=len(z_cont), codebook=cb)
            z_out = F.normalize(z_q, dim=-1).cpu().numpy().astype(np.float64)
        return z_out, int(stats["actual_bytes"])

    # Unseen evaluation courses (seed + 100 -> strictly parity-disjoint from training seed < 100!)
    eval_courses = [build_v2_bifurcated_eval_course(seed=seed + 100, course_idx=c_i) for c_i in range(args.courses_per_seed)]
    eval_tiles = [dict(np.load(seed_dir / f"eval_course_{c_i}.npz")) for c_i in range(args.courses_per_seed)]

    num_envs = len(METHODS)
    Z_TOP = 0.05
    env_cfg = parse_env_cfg(spec["task_id"], device="cuda:0", num_envs=num_envs)
    agent_cfg = load_cfg_from_registry(spec["task_id"], "rsl_rl_cfg_entry_point")
    env_cfg.scene.env_spacing = max(28.0, args.courses_per_seed * 12.5 + 12.0)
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

    arena_y_offs = [c_i * 12.0 for c_i in range(args.courses_per_seed)]
    for c_i, course in enumerate(eval_courses):
        add_course_static_slabs(env_cfg, f"ev{c_i}", course, y_off=arena_y_offs[c_i], z_top=Z_TOP)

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

    foot_ids, _ = robot.find_bodies(spec["foot_regex"])
    foot_cids, _ = contact_sensor.find_bodies(spec["foot_regex"])
    foot_ids_t = torch.tensor(foot_ids, device="cuda:0", dtype=torch.long)
    foot_cids_t = torch.tensor(foot_cids, device="cuda:0", dtype=torch.long)

    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device="cuda:0")
    runner.load(spec["checkpoint_path"])
    policy = runner.get_inference_policy(device="cuda:0")

    obs, _ = env.get_observations()
    origins = unwrapped.scene.env_origins

    plan_interval = 10  # 0.20 s @ 50 Hz
    max_ticks = int(round(float(args.max_sim_s) / 0.20))

    MAX_K3_WRITES = 3
    gp_k3_writes = 0
    wvn_k3_writes = 0
    idx_gp_k3 = METHODS.index("Ours_ARD_StudentT_GP_k3")
    idx_wvn_k3 = METHODS.index("B6_Official_WVN_k3")

    target_geom: Dict[str, float] = {}
    mu_tgt: np.ndarray = np.zeros(4, dtype=np.float64)
    v_crit_tgt: float = 0.6

    episodes_out: List[Dict[str, Any]] = []

    with torch.no_grad():
        for c_i, course in enumerate(eval_courses):
            y_off = arena_y_offs[c_i]
            tile = eval_tiles[c_i]
            xs_t = tile["xs"]
            ys_t = tile["ys"]
            sx, sy = course.start_xy
            gx, gy = course.goal_xy

            unwrapped.episode_length_buf.zero_()
            robot.write_joint_state_to_sim(robot.data.default_joint_pos.clone(), torch.zeros_like(robot.data.default_joint_vel))
            rs = robot.data.default_root_state.clone()
            rs[:, 0] = origins[:, 0] + sx
            rs[:, 1] = origins[:, 1] + y_off + sy
            rs[:, 2] = origins[:, 2] + base_z
            rs[:, 3] = 1.0
            rs[:, 4:] = 0.0
            robot.write_root_state_to_sim(rs)

            # Settle standing on dry start apron (25 steps = 0.50 s)
            for _ in range(25):
                cmd = unwrapped.command_manager.get_command("base_velocity")
                cmd.zero_()
                obs = unwrapped.observation_manager.compute_group("policy")
                obs, _, dones, extras = env.step(policy(obs))
                time_outs = extras.get("time_outs", torch.zeros_like(dones))
                if ((dones > 0) & (time_outs <= 0)).any():
                    raise RuntimeError(f"Environment fell during settling for seed {seed}, course {c_i}")

            if not target_geom:
                masses = robot.root_physx_view.get_masses()[0].cpu().numpy()
                total_mass = float(np.sum(masses))
                bpos = robot.data.body_com_pos_w[0].cpu().numpy()
                com_z = float(np.sum(masses * (bpos[:, 2] - Z_TOP)) / max(total_mass, 1e-6))
                fpos = robot.data.body_pos_w[0, foot_ids_t, :2].cpu().numpy()
                sup_w = float(np.max(fpos[:, 1]) - np.min(fpos[:, 1]))
                sup_l = float(np.max(fpos[:, 0]) - np.min(fpos[:, 0]))
                v_crit_tgt = 0.5 * sup_w * math.sqrt(9.81 / max(com_z, 0.05))
                target_geom = {
                    "mass_kg": round(total_mass, 4),
                    "com_height_m": round(com_z, 4),
                    "support_width_m": round(sup_w, 4),
                    "support_length_m": round(sup_l, 4),
                    "v_crit_hof_mps": round(v_crit_tgt, 4),
                    "w_over_h": round(sup_w / max(com_z, 0.05), 4),
                    "num_feet": len(foot_ids),
                    "num_dof": int(robot.num_joints),
                }
                mu_tgt = geom_to_mu_4d(target_geom)

            ever_fell = [False] * num_envs
            goal_reached = [False] * num_envs
            episode_duration_s = [float(args.max_sim_s)] * num_envs
            final_x = [sx] * num_envs
            total_wire_bytes = [0] * num_envs
            active_ticks = [0] * num_envs
            planning_frames = [0] * num_envs
            slips_log: List[List[float]] = [[] for _ in range(num_envs)]
            energy_j = [0.0] * num_envs
            speeds_log: List[List[float]] = [[] for _ in range(num_envs)]
            detour_ticks = [0] * num_envs
            lane_commit = [sy] * num_envs
            lane_commit_until_x = [-1e9] * num_envs
            v_commit = [CANDIDATE_SPEEDS[1]] * num_envs

            for tick in range(max_ticks):
                sim_t = tick * 0.20
                t_rem = max(0.20, float(args.max_sim_s) - sim_t)
                rel_x_np = (robot.data.root_pos_w[:, 0] - origins[:, 0]).cpu().numpy()
                rel_y_np = ((robot.data.root_pos_w[:, 1] - origins[:, 1]) - y_off).cpu().numpy()
                q = robot.data.root_quat_w
                yaw_np = torch.atan2(
                    2.0 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]),
                    1.0 - 2.0 * (q[:, 2] ** 2 + q[:, 3] ** 2),
                ).cpu().numpy()

                v_cmds = np.zeros(num_envs, dtype=np.float32)
                w_cmds = np.zeros(num_envs, dtype=np.float32)

                all_done = True
                do_replan = (tick % 2 == 0)  # 2.5 Hz high-level experience planning, 5 Hz steering
                for e_i, method in enumerate(METHODS):
                    if ever_fell[e_i] or goal_reached[e_i]:
                        continue
                    x_e = float(rel_x_np[e_i])
                    y_e = float(rel_y_np[e_i])
                    yaw_e = float(yaw_np[e_i])
                    final_x[e_i] = x_e

                    if math.hypot(gx - x_e, gy - y_e) <= 1.50:
                        goal_reached[e_i] = True
                        episode_duration_s[e_i] = sim_t
                        continue
                    all_done = False
                    active_ticks[e_i] += 1

                    if method == "B0_Blind_Local":
                        target_y = gy
                        v_cmd = CANDIDATE_SPEEDS[1]
                    elif method == "B3_Uniform_Conservative":
                        # Strictly decoupled 0 B baseline (zero sensor / GP queries)
                        target_y = gy
                        v_cmd = CANDIDATE_SPEEDS[0]
                    else:
                        if do_replan:
                            uniq_cells, footprints, look_far = _footprint_cells(
                                xs_t, ys_t,
                                target_geom["support_length_m"],
                                target_geom["support_width_m"],
                                x_e, gx,
                            )
                            ixs = uniq_cells[:, 0]
                            iys = uniq_cells[:, 1]
                            anchors = np.column_stack((xs_t[ixs], ys_t[iys], np.zeros(len(ixs)))).astype(np.float32)
                            planning_frames[e_i] += 1

                            if method == "B2_MultiRegion_WebP_CLIP":
                                z_cells = tile["z_webp"][ixs, iys].astype(np.float64)
                                wb = int(np.sum(tile["webp_bytes"][ixs, iys]))
                                total_wire_bytes[e_i] += wb
                                risks = _footprint_risks_gp(gp_slip, gp_vdef, z_cells, footprints, mu_tgt, v_crit_tgt)
                            elif method in ("B6_Official_WVN_WebP", "B6_Official_WVN_k3"):
                                feat_cells = tile["feat_webp_clip"][ixs, iys].astype(np.float32)
                                wb = int(np.sum(tile["webp_bytes"][ixs, iys]))
                                total_wire_bytes[e_i] += wb
                                wvn_use = wvn_k3 if method == "B6_Official_WVN_k3" else wvn_k0
                                risks = _footprint_risks_wvn(wvn_use, feat_cells, footprints)
                            elif method == "B5_Source_Evaluated_32B_Scalar":
                                z_src_raw = tile["z_raw"][ixs, iys].astype(np.float64)
                                source_p_fail = [
                                    _footprint_risks_gp(gp_slip, None, z_src_raw, footprints, mu_src, v_crit_src)[:, :, 0]
                                    for mu_src, v_crit_src in source_morphologies.values()
                                ]
                                mean_s = np.mean(source_p_fail, axis=0)
                                scalar_packet = struct.pack("4f", *mean_s.ravel())
                                total_wire_bytes[e_i] += len(scalar_packet)
                                risks = np.zeros((*mean_s.shape, 2), dtype=np.float64)
                                risks[:, :, 0] = np.asarray(struct.unpack("4f", scalar_packet)).reshape(mean_s.shape)
                            elif method == "B1_Permuted_Outcomes":
                                z_q_cells, pq_b = pq8_roundtrip(tile["z_perm_raw"][ixs, iys], anchors, codebook_perm)
                                total_wire_bytes[e_i] += pq_b
                                risks = _footprint_risks_gp(gp_slip_perm, gp_vdef_perm, z_q_cells, footprints, mu_tgt, v_crit_tgt)
                            else:
                                z_raw_cells = tile["z_raw"][ixs, iys]
                                z_q_cells, pq_b = pq8_roundtrip(z_raw_cells, anchors)
                                total_wire_bytes[e_i] += pq_b
                                if method == "B4_Mismatched_Target_Morph":
                                    risks = _footprint_risks_gp(gp_slip, gp_vdef, z_q_cells, footprints, mu_mismatch, v_crit_mismatch)
                                elif method == "Ours_ARD_StudentT_GP_k0":
                                    risks = _footprint_risks_gp(gp_slip, gp_vdef, z_q_cells, footprints, mu_tgt, v_crit_tgt)
                                elif method == "Ours_ARD_StudentT_GP_k3":
                                    risks = _footprint_risks_gp(gp_slip_k3, gp_vdef_k3, z_q_cells, footprints, mu_tgt, v_crit_tgt)
                                elif method == "Poison30_Ours_StudentT_GP":
                                    risks = _footprint_risks_gp(gp_slip_p30_st, gp_vdef, z_q_cells, footprints, mu_tgt, v_crit_tgt)
                                elif method == "Poison30_Gaussian_GP":
                                    risks = _footprint_risks_gp(gp_slip_p30_gauss, gp_vdef, z_q_cells, footprints, mu_tgt, v_crit_tgt)
                                else:
                                    raise ValueError(f"Unknown method: {method}")

                            best_ly, best_v = _select_candidate_si_expected_time(
                                risks, x_e, y_e, gx, gy, look_far, t_rem
                            )
                            if x_e >= lane_commit_until_x[e_i] or abs(best_ly - lane_commit[e_i]) > 1.5:
                                lane_commit[e_i] = best_ly
                                lane_commit_until_x[e_i] = x_e + 1.8
                            v_commit[e_i] = best_v

                        target_y = gy if x_e >= 7.8 else lane_commit[e_i]
                        v_cmd = v_commit[e_i]
                        if abs(target_y - sy) > 1.6:
                            detour_ticks[e_i] += 1

                    des_h = math.atan2(target_y - y_e, max(2.2, min(4.0, gx - x_e)))
                    yerr = _wrap_angle(des_h - yaw_e)
                    w_cmd = float(np.clip(1.35 * yerr, -MAX_YAW_RATE, MAX_YAW_RATE))
                    v_exec = float(np.clip(v_cmd * (1.0 - 0.25 * min(1.0, abs(yerr))), CANDIDATE_SPEEDS[0] * 0.85, CANDIDATE_SPEEDS[1]))
                    v_cmds[e_i] = v_exec
                    w_cmds[e_i] = w_cmd
                    speeds_log[e_i].append(v_exec)

                if all_done:
                    break

                cmd = unwrapped.command_manager.get_command("base_velocity")
                for e_i in range(num_envs):
                    cmd[e_i, 0] = float(v_cmds[e_i])
                    cmd[e_i, 1] = 0.0
                    cmd[e_i, 2] = float(w_cmds[e_i])
                obs = unwrapped.observation_manager.compute_group("policy")

                tick_slip_t = torch.zeros(num_envs, device="cuda:0")
                tick_p_t = torch.zeros(num_envs, device="cuda:0")
                tick_vx_t = torch.zeros(num_envs, device="cuda:0")
                valid_sub_t = torch.zeros(num_envs, device="cuda:0")
                sub_fell_t = torch.tensor(ever_fell, dtype=torch.bool, device="cuda:0")
                sub_done_t = torch.tensor(goal_reached, dtype=torch.bool, device="cuda:0")
                last_alive_x_t = torch.from_numpy(rel_x_np.astype(np.float32)).to("cuda:0")
                last_alive_y_t = torch.from_numpy(rel_y_np.astype(np.float32)).to("cuda:0")

                for _ in range(plan_interval):
                    actions = policy(obs)
                    obs, _, dones, extras = env.step(actions)
                    time_outs = extras.get("time_outs", torch.zeros_like(dones))
                    nat = (dones > 0) & (time_outs <= 0)
                    alive_mask = (~sub_fell_t) & (~sub_done_t)

                    cur_rx_t = robot.data.root_pos_w[:, 0] - origins[:, 0]
                    cur_ry_t = (robot.data.root_pos_w[:, 1] - origins[:, 1]) - y_off
                    reached_sub = alive_mask & (torch.hypot(gx - cur_rx_t, gy - cur_ry_t) <= 1.50)
                    sub_done_t |= reached_sub
                    new_fall = nat & (~sub_done_t)
                    sub_fell_t |= new_fall
                    alive_mask &= ~new_fall
                    last_alive_x_t = torch.where(alive_mask, cur_rx_t, last_alive_x_t)
                    last_alive_y_t = torch.where(alive_mask, cur_ry_t, last_alive_y_t)

                    f_vel_xy = torch.linalg.norm(robot.data.body_lin_vel_w[:, foot_ids_t, :2], dim=-1)
                    f_fz = contact_sensor.data.net_forces_w[:, foot_cids_t, 2].clamp(min=0.0)
                    st_slip_t = (f_vel_xy * f_fz).sum(dim=-1) / f_fz.sum(dim=-1).clamp(min=1e-3)
                    mech_p_t = (robot.data.applied_torque * robot.data.joint_vel).abs().sum(dim=-1)
                    vx_b_t = robot.data.root_lin_vel_b[:, 0]

                    zero_v = torch.zeros_like(st_slip_t)
                    tick_slip_t += torch.where(alive_mask, st_slip_t, zero_v)
                    tick_p_t += torch.where(alive_mask, mech_p_t, zero_v)
                    tick_vx_t += torch.where(alive_mask, vx_b_t, zero_v)
                    valid_sub_t += alive_mask.float()

                sub_fell_np = sub_fell_t.cpu().numpy()
                sub_done_np = sub_done_t.cpu().numpy()
                valid_sub_np = valid_sub_t.cpu().numpy()
                denom_np = np.maximum(valid_sub_np, 1.0)
                tick_slip = tick_slip_t.cpu().numpy() / denom_np
                tick_p = tick_p_t.cpu().numpy() / denom_np
                tick_vx = tick_vx_t.cpu().numpy() / denom_np
                alive_x_np = last_alive_x_t.cpu().numpy()
                alive_y_np = last_alive_y_t.cpu().numpy()

                prev_fell = list(ever_fell)
                for e_i in range(num_envs):
                    if not ever_fell[e_i] and not goal_reached[e_i]:
                        energy_j[e_i] += float(tick_p[e_i]) * (float(valid_sub_np[e_i]) * 0.02)
                        if bool(sub_fell_np[e_i]):
                            ever_fell[e_i] = True
                            episode_duration_s[e_i] = sim_t + float(valid_sub_np[e_i]) * 0.02
                            final_x[e_i] = float(alive_x_np[e_i])

                for e_i in range(num_envs):
                    newly_fell_e = ever_fell[e_i] and (not prev_fell[e_i])
                    if (not goal_reached[e_i]) and (valid_sub_np[e_i] > 0.0) and ((not ever_fell[e_i]) or newly_fell_e):
                        slips_log[e_i].append(float(tick_slip[e_i]))
                    if sub_done_np[e_i] and not goal_reached[e_i]:
                        goal_reached[e_i] = True
                        episode_duration_s[e_i] = sim_t + float(valid_sub_np[e_i]) * 0.02
                        final_x[e_i] = float(alive_x_np[e_i])

                # Strictly causal online update for Ours_ARD_StudentT_GP_k3 (Csato & Opper 2002, k<=3)
                newly_fell_gp = ever_fell[idx_gp_k3] and (not prev_fell[idx_gp_k3])
                if (
                    gp_k3_writes < MAX_K3_WRITES
                    and (not goal_reached[idx_gp_k3])
                    and (valid_sub_np[idx_gp_k3] > 0.0)
                    and (((not ever_fell[idx_gp_k3]) and (tick % 15 == 10)) or newly_fell_gp)
                    and (-4.0 <= float(alive_x_np[idx_gp_k3]) <= 8.0 and abs(float(alive_y_np[idx_gp_k3])) <= 4.3)
                ):
                    ix, iy = _tile_idx(xs_t, ys_t, float(alive_x_np[idx_gp_k3]), float(alive_y_np[idx_gp_k3]))
                    z_q_here, wb_extra = pq8_roundtrip(
                        tile["z_raw"][ix, iy][None, :],
                        np.array([[float(xs_t[ix]), float(ys_t[iy]), 0.0]], dtype=np.float32),
                    )
                    total_wire_bytes[idx_gp_k3] += wb_extra
                    act_obs = np.array([float(v_cmds[idx_gp_k3]), abs(float(w_cmds[idx_gp_k3]))], dtype=np.float64)
                    obs_slip_val = max(0.0, float(tick_slip[idx_gp_k3]))
                    y_vdef_obs = float(np.clip((float(v_cmds[idx_gp_k3]) - float(tick_vx[idx_gp_k3])) / max(float(v_cmds[idx_gp_k3]), VELOCITY_DEFICIT_CMD_FLOOR_MPS), 0.0, 1.0))
                    gp_slip_k3.add_online_observation(z_q_here[0], mu_tgt, act_obs, obs_slip_val)
                    gp_vdef_k3.add_online_observation(z_q_here[0], mu_tgt, act_obs, y_vdef_obs)
                    gp_k3_writes += 1

                # Strictly causal online fine-tuning for B6_Official_WVN_k3 (identical k<=3 budget!)
                newly_fell_wvn = ever_fell[idx_wvn_k3] and (not prev_fell[idx_wvn_k3])
                if (
                    wvn_k3_writes < MAX_K3_WRITES
                    and (not goal_reached[idx_wvn_k3])
                    and ((valid_sub_np[idx_wvn_k3] > 0.0) or newly_fell_wvn)
                    and (((not ever_fell[idx_wvn_k3]) and (tick % 15 == 10)) or newly_fell_wvn)
                    and (-4.0 <= float(alive_x_np[idx_wvn_k3]) <= 8.0 and abs(float(alive_y_np[idx_wvn_k3])) <= 4.3)
                ):
                    ix, iy = _tile_idx(xs_t, ys_t, float(alive_x_np[idx_wvn_k3]), float(alive_y_np[idx_wvn_k3]))
                    total_wire_bytes[idx_wvn_k3] += int(tile["webp_bytes"][ix, iy])
                    trav_obs = wvn_official_traversability(
                        float(v_cmds[idx_wvn_k3]), float(tick_vx[idx_wvn_k3]), newly_fell_wvn,
                    )
                    with torch.enable_grad():
                        wvn_k3.add_online_observation(tile["feat_webp_clip"][ix, iy], trav_obs, online_steps=50)
                    wvn_k3_writes += 1

            req_dx = max(1.0, gx - sx)
            print(
                f"  [{args.embodiment} s={seed} c={c_i}] reach={[int(g) for g in goal_reached]} fell={[int(f) for f in ever_fell]} t={time.perf_counter()-t0:.1f}s",
                flush=True,
            )
            for e_i, method in enumerate(METHODS):
                net_dx = float(final_x[e_i] - sx)
                episodes_out.append({
                    "embodiment": args.embodiment,
                    "task_id": spec["task_id"],
                    "course_id": course.course_id,
                    "seed": seed,
                    "course_idx": c_i,
                    "method": method,
                    "goal_reached": bool(goal_reached[e_i]),
                    "fell_natural": bool(ever_fell[e_i]),
                    "survived": bool(not ever_fell[e_i]),
                    "net_progress_m": round(net_dx, 3),
                    "progress_ratio": round(float(np.clip(net_dx / req_dx, 0.0, 1.0)), 4),
                    "episode_duration_s": round(float(episode_duration_s[e_i]), 2),
                    "time_to_goal_s": round(float(episode_duration_s[e_i]), 2) if goal_reached[e_i] else None,
                    "mean_stance_slip_mps": round(float(np.mean(slips_log[e_i])) if slips_log[e_i] else 0.0, 4),
                    "max_stance_slip_mps": round(float(np.max(slips_log[e_i])) if slips_log[e_i] else 0.0, 4),
                    "total_mech_energy_kj": round(float(energy_j[e_i] / 1000.0), 3),
                    "mean_cmd_speed_mps": round(float(np.mean(speeds_log[e_i])) if speeds_log[e_i] else 0.0, 3),
                    "detour_ratio": round(float(detour_ticks[e_i] / max(1, len(speeds_log[e_i]))), 3),
                    "total_wire_bytes": int(total_wire_bytes[e_i]),
                    "active_control_ticks": int(active_ticks[e_i]),
                    "planning_frames": int(planning_frames[e_i]),
                    "mean_wire_bytes_per_planning_frame": round(float(total_wire_bytes[e_i] / max(1, planning_frames[e_i])), 2) if planning_frames[e_i] > 0 else 0.0,
                    "episodic_writes_cumulative": int(gp_k3_writes) if method == "Ours_ARD_StudentT_GP_k3" else (int(wvn_k3_writes) if method == "B6_Official_WVN_k3" else 0),
                })

    out_payload = {
        "embodiment": args.embodiment,
        "b4_mismatch_embodiment": mismatch_source,
        "task_id": spec["task_id"],
        "measured_geometry": target_geom,
        "seed": seed,
        "courses_per_seed": int(args.courses_per_seed),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "episodes": episodes_out,
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")

    print(f"\n=== NODE041B_WORKER_DONE: {args.embodiment} seed={seed} ({out_payload['elapsed_sec']}s) ===", flush=True)
    for m in METHODS:
        sub = [e for e in episodes_out if e["method"] == m]
        sr = 100.0 * sum(1 for e in sub if e["goal_reached"]) / max(1, len(sub))
        fl = 100.0 * sum(1 for e in sub if e["fell_natural"]) / max(1, len(sub))
        sl = float(np.mean([e["mean_stance_slip_mps"] for e in sub]))
        wb = float(np.mean([e["mean_wire_bytes_per_planning_frame"] for e in sub]))
        print(f"  {m:30s} | reach={sr:5.1f}% | fall={fl:5.1f}% | slip={sl:.3f}m/s | B={wb:6.1f}", flush=True)

    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
