"""Refactored Headless, Name-Indexed MuJoCo 3.3.2 Sim2Sim & Multi-Morphology Harness.

Implements genuine 200 Hz physics / 50 Hz control / 100 Hz telemetry runners with
100% state-only physics (ZERO action-label or command-value branching in contact/soil
mechanics, exact body/point world velocities via `mj_objectVelocity(..., mjOBJ_XBODY, ..., 0)`,
full 6D soil wrench projection via `mj_applyFT`, solved per-wheel normal loads, and
explicit recipient-subtree tote contact force/impulse logging):
  1. `NameIndexedTiangongRunner`: Tiangong 2.0 (`tienkung2_lite` 20-DoF `walk.pt` policy)
     with exact name-indexed sensors/actuators, signed world-Z (>10 N) debounced cadence,
     full-trajectory byte-parity logging, and post-probe 5-box regime rollouts.
  2. `UnitreeGo2EduRunner`: 12-DoF articulated Unitree Go2 EDU quadruped with closed-loop
     50 Hz diagonal trot + IMU attitude stabilization and 3D paw-clearance soil/tote physics.
  3. `SC2IAGVRunner`: 4-steer + 4-drive SC2I Omnidirectional AGV supporting bounded 3.8 s
     k=1 contact probes (wrench-balanced X-shear `[+w, -w, -w, +w]` for friction, tote
     nudge, and Chrono SCM rutting drag) and post-probe recipient transit rollouts.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import mujoco
import numpy as np

from envs.physics_regimes import DeformableSoilGrid


TIENKUNG_MUJOCO_JOINTS = [
    "hip_roll_l_joint",
    "hip_pitch_l_joint",
    "hip_yaw_l_joint",
    "knee_pitch_l_joint",
    "ankle_pitch_l_joint",
    "ankle_roll_l_joint",
    "hip_roll_r_joint",
    "hip_pitch_r_joint",
    "hip_yaw_r_joint",
    "knee_pitch_r_joint",
    "ankle_pitch_r_joint",
    "ankle_roll_r_joint",
    "shoulder_pitch_l_joint",
    "shoulder_roll_l_joint",
    "shoulder_yaw_l_joint",
    "elbow_pitch_l_joint",
    "shoulder_pitch_r_joint",
    "shoulder_roll_r_joint",
    "shoulder_yaw_r_joint",
    "elbow_pitch_r_joint",
]

TIENKUNG_MUJOCO_ACTUATORS = [f"{j}1" for j in TIENKUNG_MUJOCO_JOINTS]

TIENKUNG_MUJOCO_TO_ISAAC = [
    0, 6, 12, 16, 1, 7, 13, 17, 2, 8, 14, 18, 3, 9, 15, 19, 4, 10, 5, 11
]
TIENKUNG_ISAAC_TO_MUJOCO = [
    0, 4, 8, 12, 16, 18, 1, 5, 9, 13, 17, 19, 2, 6, 10, 14, 3, 7, 11, 15
]
TIENKUNG_DEFAULT_DOF_POS = np.array(
    [0, -0.5, 0, 1.0, -0.5, 0, 0, -0.5, 0, 1.0, -0.5, 0, 0, 0.1, 0.0, -0.3, 0, -0.1, 0.0, -0.3],
    dtype=np.float64,
)


def _quat_rotate_inverse_xyzw(q_xyzw: np.ndarray, v: np.ndarray) -> np.ndarray:
    q_w = q_xyzw[3]
    q_vec = q_xyzw[:3]
    a = v * (2.0 * q_w * q_w - 1.0)
    b = np.cross(q_vec, v) * q_w * 2.0
    c = q_vec * np.dot(q_vec, v) * 2.0
    return a - b + c


def _quat_wxyz_to_rpy(q_wxyz: np.ndarray) -> Tuple[float, float, float]:
    w, x, y, z = float(q_wxyz[0]), float(q_wxyz[1]), float(q_wxyz[2]), float(q_wxyz[3])
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.asin(sinp)
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return roll, pitch, yaw


def _sensor_slice(model: mujoco.MjModel, sensor_name: str) -> slice:
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, sensor_name)
    if sid < 0:
        raise KeyError(f"MuJoCo sensor '{sensor_name}' not found in model")
    adr = int(model.sensor_adr[sid])
    dim = int(model.sensor_dim[sid])
    return slice(adr, adr + dim)


def _body_world_linvel(model: mujoco.MjModel, data: mujoco.MjData, body_id: int) -> np.ndarray:
    """Return true 3D linear velocity `[vx, vy, vz]` at body frame origin `xpos[body_id]`
    in world coordinates via `mj_objectVelocity(..., mjOBJ_XBODY, ..., flg_local=0)`."""
    vel6 = np.zeros(6, dtype=np.float64)
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_XBODY, int(body_id), vel6, 0)
    return vel6[3:6].copy()


def _point_world_linvel(
    model: mujoco.MjModel, data: mujoco.MjData, body_id: int, point_world: np.ndarray
) -> np.ndarray:
    """Return exact 3D linear velocity of rigid-body point `point_world` in world coordinates."""
    vel6 = np.zeros(6, dtype=np.float64)
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_XBODY, int(body_id), vel6, 0)
    r_arm = np.asarray(point_world, dtype=np.float64) - data.xpos[int(body_id)]
    return vel6[3:6] + np.cross(vel6[0:3], r_arm)


def _apply_soil_wrench_at_point(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    body_id: int,
    point_world: np.ndarray,
    force_world: np.ndarray,
    torque_world: np.ndarray,
) -> None:
    """Project full 6D `(force_world, torque_world)` acting at `point_world` on `body_id`
    into generalized forces `data.qfrc_applied` via `mujoco.mj_applyFT`."""
    mujoco.mj_applyFT(
        model,
        data,
        np.asarray(force_world, dtype=np.float64),
        np.asarray(torque_world, dtype=np.float64),
        np.asarray(point_world, dtype=np.float64),
        int(body_id),
        data.qfrc_applied,
    )


def _subtree_geom_ids(model: mujoco.MjModel, root_body_id: int) -> Set[int]:
    """Collect all geom IDs belonging to `root_body_id` and its kinematic descendants."""
    body_set: Set[int] = {int(root_body_id)}
    changed = True
    while changed:
        changed = False
        for bid in range(1, model.nbody):
            if bid not in body_set and int(model.body_parentid[bid]) in body_set:
                body_set.add(bid)
                changed = True
    return {gid for gid in range(model.ngeom) if int(model.geom_bodyid[gid]) in body_set}


def _restore_tote_freejoint_qpos7(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    tote_qpos7: Optional[Sequence[float]],
) -> None:
    """Restore exact full-precision 7-element freejoint `qpos` `[x, y, z, qw, qx, qy, qz]`
    of `tote_root` (with zero `qvel[6]`) when branching from scout probe to recipient.
    Raises `ValueError` if supplied `tote_qpos7` or `tote_root` joint is invalid."""
    if tote_qpos7 is None:
        return
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "tote_root")
    if jid < 0 or int(model.jnt_type[jid]) != int(mujoco.mjtJoint.mjJNT_FREE):
        raise ValueError("Model lacks a valid mjJNT_FREE 'tote_root' joint required to restore tote_qpos7.")
    arr7 = np.asarray(tote_qpos7, dtype=np.float64)
    if arr7.shape != (7,) or not bool(np.all(np.isfinite(arr7))):
        raise ValueError(f"Invalid tote_qpos7 (expected finite 7-vector, got shape={arr7.shape}).")
    qnorm = float(np.linalg.norm(arr7[3:7]))
    if abs(qnorm - 1.0) > 1e-3:
        raise ValueError(f"Invalid non-unit quaternion in tote_qpos7 (norm={qnorm}).")
    arr7 = arr7.copy()
    arr7[3:7] /= qnorm
    qadr = int(model.jnt_qposadr[jid])
    vadr = int(model.jnt_dofadr[jid])
    data.qpos[qadr : qadr + 7] = arr7
    data.qvel[vadr : vadr + 6] = 0.0
    mujoco.mj_forward(model, data)


def _geom_normal_force_z(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    geom_ids: Set[int],
    partner_geom_ids: Optional[Set[int]] = None,
) -> float:
    """Sum signed world +Z normal contact force (`c_wrench[0] * con.frame[2]`) acting ON `geom_ids`,
    optionally restricted to contacts against `partner_geom_ids`."""
    fz_total = 0.0
    c_wrench = np.zeros(6, dtype=np.float64)
    for ic in range(data.ncon):
        con = data.contact[ic]
        if int(con.efc_address) < 0:
            continue
        g1, g2 = int(con.geom1), int(con.geom2)
        in1 = g1 in geom_ids
        in2 = g2 in geom_ids
        if not in1 and not in2:
            continue
        if in2 and not in1:
            if partner_geom_ids is not None and g1 not in partner_geom_ids:
                continue
            mujoco.mj_contactForce(model, data, ic, c_wrench)
            fz_total += float(c_wrench[0]) * float(con.frame[2])
        elif in1 and not in2:
            if partner_geom_ids is not None and g2 not in partner_geom_ids:
                continue
            mujoco.mj_contactForce(model, data, ic, c_wrench)
            fz_total -= float(c_wrench[0]) * float(con.frame[2])
    return fz_total


def _tote_robot_contact_force_n(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    tote_body_id: int,
    robot_geom_ids: Set[int],
) -> float:
    """Sum 3D contact force magnitude [N] strictly over contacts between `tote_body` and `robot_geom_ids`."""
    if tote_body_id < 0:
        return 0.0
    f_tot = 0.0
    c_wrench = np.zeros(6, dtype=np.float64)
    for ic in range(data.ncon):
        con = data.contact[ic]
        g1, g2 = int(con.geom1), int(con.geom2)
        b1, b2 = int(model.geom_bodyid[g1]), int(model.geom_bodyid[g2])
        if (b1 == tote_body_id and g2 in robot_geom_ids) or (b2 == tote_body_id and g1 in robot_geom_ids):
            mujoco.mj_contactForce(model, data, ic, c_wrench)
            f_tot += float(np.linalg.norm(c_wrench[:3]))
    return f_tot


class NameIndexedTiangongRunner:
    """Headless, deterministic, name-indexed MuJoCo 3.3.2 runner for Tiangong 2.0 `walk.pt`."""

    def __init__(
        self,
        xml_path: Path,
        policy_path: Path,
        dt: float = 0.005,
        decimation: int = 4,
        gait_cycle: float = 0.85,
        disable_sensor_noise: bool = False,
    ):
        import torch

        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.model.opt.timestep = dt
        if disable_sensor_noise:
            self.model.sensor_noise[:] = 0.0
        self.data = mujoco.MjData(self.model)

        self.dt = dt
        self.decimation = decimation
        self.policy_dt = dt * decimation
        self.action_scale = 0.25
        self.clip_obs = 100.0
        self.clip_act = 100.0
        self.num_obs_step = 75
        self.history_len = 10
        self.gait_cycle = gait_cycle
        self.phase_ratio = np.array([0.38, 0.38], dtype=np.float64)
        self.phase_offset = np.array([0.38, 0.88], dtype=np.float64)

        self.policy = torch.jit.load(str(policy_path), map_location="cpu")
        self.policy.eval()

        self.jpos_slices = [_sensor_slice(self.model, f"tk_jpos_{j}") for j in TIENKUNG_MUJOCO_JOINTS]
        self.jvel_slices = [_sensor_slice(self.model, f"tk_jvel_{j}") for j in TIENKUNG_MUJOCO_JOINTS]
        self.ori_slice = _sensor_slice(self.model, "orientation")
        self.gyro_slice = _sensor_slice(self.model, "angular-velocity")
        self.pos_slice = _sensor_slice(self.model, "position")
        self.act_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, aname)
            for aname in TIENKUNG_MUJOCO_ACTUATORS
        ]
        if any(aid < 0 for aid in self.act_ids):
            raise KeyError("Missing one or more Tiangong actuators by name")

        self.base_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "Base_link")
        self.l_ankle_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "ankle_roll_l_link")
        self.r_ankle_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "ankle_roll_r_link")
        self.tote_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "tote_body")
        self.robot_geom_ids = _subtree_geom_ids(self.model, self.base_body_id)
        self.l_foot_geoms = {
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "toe1_left"),
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "toe2_left"),
        }
        self.r_foot_geoms = {
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "toe1_right"),
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "toe2_right"),
        }
        self.jnt_qpos_adrs = [
            int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, j)])
            for j in TIENKUNG_MUJOCO_JOINTS
        ]
        self.agv_act_ids = [
            i
            for i in range(self.model.nu)
            if (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or "").startswith("agv_")
        ]

    def reset(self, init_xy: Tuple[float, float] = (0.0, 0.0), seed: int = 0) -> None:
        _ = seed
        mujoco.mj_resetData(self.model, self.data)
        root_jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "root")
        qadr = int(self.model.jnt_qposadr[root_jid])
        self.data.qpos[qadr + 0] = init_xy[0]
        self.data.qpos[qadr + 1] = init_xy[1]
        self.data.qpos[qadr + 2] = 1.00
        for idx, adr in enumerate(self.jnt_qpos_adrs):
            self.data.qpos[adr] = TIENKUNG_DEFAULT_DOF_POS[idx]
        mujoco.mj_forward(self.model, self.data)

        self.action = np.zeros(20, dtype=np.float64)
        self.obs_history = np.zeros(self.num_obs_step * self.history_len, dtype=np.float32)
        self.step_count = 0
        self.gait_phase = np.zeros(2, dtype=np.float64)

    def _get_obs(self, cmd_vel: np.ndarray) -> np.ndarray:
        dof_pos = np.array([self.data.sensordata[s][0] for s in self.jpos_slices], dtype=np.float64)
        dof_vel = np.array([self.data.sensordata[s][0] for s in self.jvel_slices], dtype=np.float64)
        ang_vel = self.data.sensordata[self.gyro_slice].astype(np.float64)
        quat_wxyz = self.data.sensordata[self.ori_slice].astype(np.float64)
        quat_xyzw = quat_wxyz[[1, 2, 3, 0]]
        proj_grav = _quat_rotate_inverse_xyzw(quat_xyzw, np.array([0.0, 0.0, -1.0]))

        obs = np.concatenate(
            [
                ang_vel,
                proj_grav,
                cmd_vel,
                (dof_pos - TIENKUNG_DEFAULT_DOF_POS)[TIENKUNG_MUJOCO_TO_ISAAC],
                dof_vel[TIENKUNG_MUJOCO_TO_ISAAC],
                np.clip(self.action, -self.clip_act, self.clip_act),
                np.sin(2.0 * np.pi * self.gait_phase),
                np.cos(2.0 * np.pi * self.gait_phase),
                self.phase_ratio,
            ],
            axis=0,
        ).astype(np.float32)

        self.obs_history = np.roll(self.obs_history, shift=-self.num_obs_step)
        self.obs_history[-self.num_obs_step :] = obs
        return np.clip(self.obs_history, -self.clip_obs, self.clip_obs)

    def run_episode(
        self,
        duration_s: float = 20.0,
        cmd_vel: Tuple[float, float, float] = (0.55, 0.0, 0.0),
        soil_grid: Optional[DeformableSoilGrid] = None,
        seed: int = 0,
        record_full_obs_act: bool = False,
        target_goal_x: Optional[float] = None,
        bypass_arc: bool = False,
        stop_at_goal: bool = False,
        initial_tote_qpos7: Optional[Sequence[float]] = None,
    ) -> Dict[str, object]:
        import torch

        self.reset(seed=seed)
        _restore_tote_freejoint_qpos7(self.model, self.data, initial_tote_qpos7)
        base_cmd = np.array(cmd_vel, dtype=np.float64)
        n_policy_steps = int(round(duration_s / self.policy_dt))

        has_tote = self.tote_body_id >= 0
        init_tote_y = float(self.data.xpos[self.tote_body_id][1]) if has_tote else 0.0
        init_tote_yaw = 0.0
        if has_tote:
            tq0 = self.data.xquat[self.tote_body_id]
            init_tote_yaw = math.atan2(
                2.0 * (tq0[0] * tq0[3] + tq0[1] * tq0[2]), 1.0 - 2.0 * (tq0[2] ** 2 + tq0[3] ** 2)
            )

        obs_log = []
        act_log = []
        base_traj = []
        fell = False
        fall_time_s = None
        left_contacts = []
        goal_reached_time_s = None
        stopping_phase = False
        max_x_reached = 0.0
        max_abs_y = 0.0
        slip_integral = 0.0
        max_tote_contact_n = 0.0
        tote_impulse_ns = 0.0
        max_tote_spin_rad = 0.0
        max_tote_lat_m = 0.0
        corridor_violation = False

        vx_stop_curr = float(base_cmd[0])
        with torch.no_grad():
            for _ in range(n_policy_steps):
                pos_now = self.data.xpos[self.base_body_id].copy()
                quat_wxyz = self.data.sensordata[self.ori_slice].astype(np.float64)
                _, _, yaw = _quat_wxyz_to_rpy(quat_wxyz)

                bvel_now = _body_world_linvel(self.model, self.data, self.base_body_id)
                brake_lead_m = max(0.20, 1.05 * max(0.0, float(bvel_now[0])))
                if stop_at_goal and target_goal_x is not None and float(pos_now[0]) >= target_goal_x - brake_lead_m:
                    stopping_phase = True

                if stopping_phase:
                    vx_stop_curr = max(0.0, vx_stop_curr - 1.2 * self.policy_dt)
                    yaw_err = math.atan2(math.sin(-yaw), math.cos(-yaw))
                    cmd = np.array([vx_stop_curr, 0.0, np.clip(0.6 * yaw_err, -0.30, 0.30)], dtype=np.float64)
                elif bypass_arc and target_goal_x is not None:
                    u_prog = np.clip(float(pos_now[0]) / max(target_goal_x - 0.15, 1.0), 0.0, 1.0)
                    y_des = 1.95 * math.sin(math.pi * u_prog)
                    dy_dx = 1.95 * (math.pi / max(target_goal_x - 0.15, 1.0)) * math.cos(math.pi * u_prog)
                    yaw_des = math.atan2(dy_dx, 1.0) + 0.42 * (y_des - float(pos_now[1]))
                    yaw_err = math.atan2(math.sin(yaw_des - yaw), math.cos(yaw_des - yaw))
                    cmd = np.array([base_cmd[0], 0.0, np.clip(0.95 * yaw_err, -0.38, 0.38)], dtype=np.float64)
                else:
                    yaw_des = -0.25 * float(pos_now[1])
                    yaw_err = math.atan2(math.sin(yaw_des - yaw), math.cos(yaw_des - yaw))
                    cmd = np.array(
                        [base_cmd[0], base_cmd[1], base_cmd[2] + (np.clip(0.5 * yaw_err, -0.20, 0.20) if target_goal_x is not None else 0.0)],
                        dtype=np.float64,
                    )

                obs = self._get_obs(cmd)
                act = self.policy(torch.from_numpy(obs.copy())).numpy()[:20]
                self.action = np.clip(act, -self.clip_act, self.clip_act)

                if record_full_obs_act:
                    obs_log.append(obs.copy())
                    act_log.append(self.action.copy())

                target_mj = self.action[TIENKUNG_ISAAC_TO_MUJOCO] * self.action_scale + TIENKUNG_DEFAULT_DOF_POS

                for _ in range(self.decimation):
                    for aid, val in zip(self.act_ids, target_mj):
                        self.data.ctrl[aid] = val
                    for agv_aid in self.agv_act_ids:
                        self.data.ctrl[agv_aid] = 0.0

                    self.data.xfrc_applied[:] = 0.0
                    self.data.qfrc_applied[:] = 0.0
                    if soil_grid is not None:
                        for ankle_bid, f_geoms in (
                            (self.l_ankle_body_id, self.l_foot_geoms),
                            (self.r_ankle_body_id, self.r_foot_geoms),
                        ):
                            apos = self.data.xpos[ankle_bid].copy()
                            ax, ay, az = float(apos[0]), float(apos[1]), float(apos[2])
                            if not soil_grid.contains_xy(ax, ay):
                                continue
                            fz_foot = min(_geom_normal_force_z(self.model, self.data, f_geoms), 950.0)
                            pt_sole = np.array([ax, ay, 0.0], dtype=np.float64)
                            sole_v = _point_world_linvel(self.model, self.data, ankle_bid, pt_sole)
                            if fz_foot > 15.0:
                                z_eq = soil_grid.static_sinkage_for_load(fz_foot, 0.075, 0.065)
                                f_soil, t_soil, _ = soil_grid.compute_footprint_wrench(
                                    np.array([ax, ay, -z_eq]),
                                    sole_v,
                                    0.075,
                                    0.065,
                                    self.dt,
                                    surface_z=0.0,
                                    update_rut=True,
                                )
                                sink_scale = max(0.0, (z_eq - 0.005) / 0.010)
                                fx_a = float(np.clip(sink_scale * float(f_soil[0]), -110.0, 110.0))
                                fy_a = float(np.clip(sink_scale * float(f_soil[1]), -110.0, 110.0))
                                v_tan = math.hypot(float(sole_v[0]), float(sole_v[1]))
                                fz_suction = -min(
                                    95.0,
                                    3200.0 * max(0.0, z_eq - 0.012) * max(0.0, float(sole_v[2]) + 0.40 * v_tan),
                                )
                                t_app = np.clip(sink_scale * t_soil, -25.0, 25.0)
                                _apply_soil_wrench_at_point(
                                    self.model,
                                    self.data,
                                    ankle_bid,
                                    apos,
                                    np.array([fx_a, fy_a, fz_suction], dtype=np.float64),
                                    t_app,
                                )
                            else:
                                # Swing/lift-off boot submergence inside plastic mud rut (state-only)
                                rut_here = soil_grid.query_rut_depth(ax, ay)
                                sole_bottom_z = az - 0.057
                                submergence = 0.90 * rut_here - sole_bottom_z
                                if submergence > 0.004:
                                    f_snag, t_snag, _ = soil_grid.compute_footprint_wrench(
                                        np.array([ax, ay, -submergence]),
                                        sole_v,
                                        0.075,
                                        0.065,
                                        self.dt,
                                        surface_z=0.0,
                                        update_rut=False,
                                    )
                                    v_tan = math.hypot(float(sole_v[0]), float(sole_v[1]))
                                    snag_gain = min(2.2, submergence / 0.018)
                                    fx_s = float(np.clip(snag_gain * float(f_snag[0]), -135.0, 135.0))
                                    fy_s = float(np.clip(snag_gain * float(f_snag[1]), -135.0, 135.0))
                                    fz_s = -min(85.0, 2800.0 * submergence * max(0.0, float(sole_v[2]) + 0.35 * v_tan))
                                    _apply_soil_wrench_at_point(
                                        self.model,
                                        self.data,
                                        ankle_bid,
                                        apos,
                                        np.array([fx_s, fy_s, fz_s], dtype=np.float64),
                                        np.clip(snag_gain * t_snag, -20.0, 20.0),
                                    )

                    mujoco.mj_step(self.model, self.data)

                    for ankle_bid, f_geoms in (
                        (self.l_ankle_body_id, self.l_foot_geoms),
                        (self.r_ankle_body_id, self.r_foot_geoms),
                    ):
                        if _geom_normal_force_z(self.model, self.data, f_geoms) > 25.0:
                            apos_s = self.data.xpos[ankle_bid]
                            pt_s = np.array([float(apos_s[0]), float(apos_s[1]), 0.0], dtype=np.float64)
                            fv = _point_world_linvel(self.model, self.data, ankle_bid, pt_s)
                            v_slip = max(0.0, math.hypot(float(fv[0]), float(fv[1])) - 0.08)
                            slip_integral += v_slip * self.dt

                    if has_tote:
                        f_tote = _tote_robot_contact_force_n(
                            self.model, self.data, self.tote_body_id, self.robot_geom_ids
                        )
                        max_tote_contact_n = max(max_tote_contact_n, f_tote)
                        tote_impulse_ns += f_tote * self.dt
                        tpos_now = self.data.xpos[self.tote_body_id]
                        tq = self.data.xquat[self.tote_body_id]
                        tyaw = math.atan2(
                            2.0 * (tq[0] * tq[3] + tq[1] * tq[2]), 1.0 - 2.0 * (tq[2] ** 2 + tq[3] ** 2)
                        )
                        dyaw = abs(math.atan2(math.sin(tyaw - init_tote_yaw), math.cos(tyaw - init_tote_yaw)))
                        max_tote_spin_rad = max(max_tote_spin_rad, dyaw)
                        max_tote_lat_m = max(max_tote_lat_m, abs(float(tpos_now[1]) - init_tote_y))

                self.step_count += 1
                t_phase = self.step_count * self.policy_dt / self.gait_cycle
                self.gait_phase[0] = (t_phase + self.phase_offset[0]) % 1.0
                self.gait_phase[1] = (t_phase + self.phase_offset[1]) % 1.0

                pos = self.data.xpos[self.base_body_id].copy()
                max_x_reached = max(max_x_reached, float(pos[0]))
                max_abs_y = max(max_abs_y, abs(float(pos[1])))
                if abs(float(pos[1])) > 3.20:
                    corridor_violation = True
                base_traj.append((float(self.data.time), float(pos[0]), float(pos[1]), float(pos[2])))

                lf_fz = _geom_normal_force_z(self.model, self.data, self.l_foot_geoms)
                left_contacts.append(1 if lf_fz > 10.0 else 0)

                quat_now = self.data.sensordata[self.ori_slice].astype(np.float64)
                r_now, p_now, _ = _quat_wxyz_to_rpy(quat_now)
                if pos[2] < 0.58 or abs(r_now) > 0.95 or abs(p_now) > 0.95:
                    fell = True
                    fall_time_s = float(self.data.time)
                    break

                if target_goal_x is not None and goal_reached_time_s is None:
                    if stop_at_goal:
                        bvel = _body_world_linvel(self.model, self.data, self.base_body_id)
                        if stopping_phase and float(pos[0]) >= target_goal_x - 0.12 and math.hypot(bvel[0], bvel[1]) < 0.18:
                            goal_reached_time_s = float(self.data.time)
                            break
                    elif float(pos[0]) >= target_goal_x:
                        goal_reached_time_s = float(self.data.time)
                        break

        arr = np.asarray(base_traj, dtype=np.float64)
        steady_mask = arr[:, 0] >= min(2.0, duration_s * 0.25) if len(arr) else np.zeros(0, dtype=bool)
        steady = arr[steady_mask] if len(arr) else arr
        if len(steady) >= 2:
            mean_vx = float((steady[-1, 1] - steady[0, 1]) / max(steady[-1, 0] - steady[0, 0], 1e-6))
        else:
            mean_vx = 0.0

        if len(steady) >= 2:
            lc = np.asarray(left_contacts, dtype=np.int32)[steady_mask]
            t_st = arr[steady_mask, 0]
            rising_times = []
            last_t = -10.0
            for k in range(1, len(lc)):
                if lc[k] == 1 and lc[k - 1] == 0 and (t_st[k] - last_t) >= 0.25:
                    rising_times.append(float(t_st[k]))
                    last_t = float(t_st[k])
            eff_dur = max(float(t_st[-1] - t_st[0]), 1e-6)
            cadence_hz = float((2.0 * len(rising_times)) / eff_dur)
        else:
            cadence_hz = 0.0

        brake_overrun_m = max(0.0, max_x_reached - (target_goal_x + 0.15)) if (stop_at_goal and target_goal_x is not None) else 0.0

        return {
            "fell": fell,
            "fall_time_s": fall_time_s,
            "goal_reached_time_s": goal_reached_time_s,
            "sim_elapsed_s": float(self.data.time),
            "final_x_m": float(arr[-1, 1]) if len(arr) else 0.0,
            "final_y_m": float(arr[-1, 2]) if len(arr) else 0.0,
            "final_z_m": float(arr[-1, 3]) if len(arr) else 0.0,
            "max_x_m": float(max_x_reached),
            "max_abs_y_m": float(max_abs_y),
            "brake_overrun_m": float(brake_overrun_m),
            "slip_integral_s": float(slip_integral),
            "max_tote_contact_n": float(max_tote_contact_n),
            "tote_impulse_ns": float(tote_impulse_ns),
            "max_tote_spin_rad": float(max_tote_spin_rad),
            "max_tote_lat_m": float(max_tote_lat_m),
            "corridor_violation": bool(corridor_violation),
            "mean_vx_mps": mean_vx,
            "cadence_hz": cadence_hz,
            "full_obs": np.asarray(obs_log, dtype=np.float32) if record_full_obs_act else np.zeros((0, 750), dtype=np.float32),
            "full_act": np.asarray(act_log, dtype=np.float64) if record_full_obs_act else np.zeros((0, 20), dtype=np.float64),
            "trajectory": arr,
        }


class UnitreeGo2EduRunner:
    """Headless MuJoCo 3.3.2 runner for the 12-DoF articulated Unitree Go2 EDU quadruped."""

    LEGS = ("FL", "FR", "RL", "RR")
    NOMINAL_STAND = {
        "FL": (0.05, 0.80, -1.56),
        "FR": (-0.05, 0.80, -1.56),
        "RL": (0.05, 0.80, -1.56),
        "RR": (-0.05, 0.80, -1.56),
    }

    def __init__(self, xml_path: Path, dt: float = 0.005, decimation: int = 4, disable_sensor_noise: bool = False):
        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.model.opt.timestep = dt
        if disable_sensor_noise:
            self.model.sensor_noise[:] = 0.0
        self.data = mujoco.MjData(self.model)
        self.dt = dt
        self.decimation = decimation
        self.policy_dt = dt * decimation

        self.act_map: Dict[Tuple[str, str], int] = {}
        self.jnt_qadr_map: Dict[Tuple[str, str], int] = {}
        self.foot_touch_slices: Dict[str, slice] = {}
        self.calf_body_ids: Dict[str, int] = {}
        self.foot_site_ids: Dict[str, int] = {}
        for leg in self.LEGS:
            for jtag in ("hip_joint", "thigh_joint", "calf_joint"):
                jname = f"go2_{leg}_{jtag}"
                aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{jname}_act")
                jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jname)
                self.act_map[(leg, jtag)] = aid
                self.jnt_qadr_map[(leg, jtag)] = int(self.model.jnt_qposadr[jid])
            self.foot_touch_slices[leg] = _sensor_slice(self.model, f"go2_{leg}_foot_force")
            self.calf_body_ids[leg] = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"go2_{leg}_calf_link")
            self.foot_site_ids[leg] = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, f"go2_{leg}_foot_site")

        self.trunk_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "go2_trunk")
        self.tote_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "tote_body")
        self.robot_geom_ids = _subtree_geom_ids(self.model, self.trunk_bid)
        self.quat_slice = _sensor_slice(self.model, "go2_imu_quat")
        self.gyro_slice = _sensor_slice(self.model, "go2_imu_gyro")
        self.linvel_slice = _sensor_slice(self.model, "go2_imu_linvel")

    def reset(self, init_xy: Tuple[float, float] = (0.0, 0.0)) -> None:
        mujoco.mj_resetData(self.model, self.data)
        root_jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "go2_root")
        qadr = int(self.model.jnt_qposadr[root_jid])
        self.data.qpos[qadr + 0] = init_xy[0]
        self.data.qpos[qadr + 1] = init_xy[1]
        self.data.qpos[qadr + 2] = 0.326
        for leg in self.LEGS:
            h0, t0, c0 = self.NOMINAL_STAND[leg]
            self.data.qpos[self.jnt_qadr_map[(leg, "hip_joint")]] = h0
            self.data.qpos[self.jnt_qadr_map[(leg, "thigh_joint")]] = t0
            self.data.qpos[self.jnt_qadr_map[(leg, "calf_joint")]] = c0
            self.data.ctrl[self.act_map[(leg, "hip_joint")]] = h0
            self.data.ctrl[self.act_map[(leg, "thigh_joint")]] = t0
            self.data.ctrl[self.act_map[(leg, "calf_joint")]] = c0
        mujoco.mj_forward(self.model, self.data)
        for _ in range(40):
            mujoco.mj_step(self.model, self.data)
        self.data.time = 0.0

    def run_episode(
        self,
        duration_s: float = 20.0,
        cmd_vx: float = 0.65,
        gait_freq_hz: float = 2.6,
        cautious_mode: bool = False,
        soil_grid: Optional[DeformableSoilGrid] = None,
        target_goal_x: Optional[float] = None,
        bypass_arc: bool = False,
        lateral_reposition: bool = False,
        initial_tote_qpos7: Optional[Sequence[float]] = None,
    ) -> Dict[str, object]:
        self.reset(init_xy=(0.0, 0.0))
        _restore_tote_freejoint_qpos7(self.model, self.data, initial_tote_qpos7)
        n_psteps = int(round(duration_s / self.policy_dt))

        has_tote = self.tote_bid >= 0
        init_tote_y = float(self.data.xpos[self.tote_bid][1]) if has_tote else 0.0
        init_tote_yaw = 0.0
        if has_tote:
            tq0 = self.data.xquat[self.tote_bid]
            init_tote_yaw = math.atan2(
                2.0 * (tq0[0] * tq0[3] + tq0[1] * tq0[2]), 1.0 - 2.0 * (tq0[2] ** 2 + tq0[3] ** 2)
            )

        fell = False
        fall_time_s = None
        goal_reached_time_s = None
        traj = []
        fl_contacts = []
        max_x_reached = 0.0
        max_abs_y = 0.0
        slip_integral = 0.0
        max_tote_contact_n = 0.0
        tote_impulse_ns = 0.0
        max_tote_spin_rad = 0.0
        max_tote_lat_m = 0.0
        corridor_violation = False

        phase_off = {"FL": 0.0, "RR": 0.0, "FR": math.pi, "RL": math.pi}

        for pstep in range(n_psteps):
            t_now = pstep * self.policy_dt
            pos_now = self.data.xpos[self.trunk_bid].copy()
            quat_wxyz = self.data.sensordata[self.quat_slice].astype(np.float64)
            gyro = self.data.sensordata[self.gyro_slice].astype(np.float64)
            roll, pitch, yaw = _quat_wxyz_to_rpy(quat_wxyz)

            vy_crab = 0.0
            if bypass_arc and target_goal_x is not None:
                x_cur = float(pos_now[0])
                ramp_x = 0.85
                y_lane = 1.55
                if x_cur <= 0.0:
                    y_des, dy_dx = 0.0, 0.0
                elif x_cur >= ramp_x:
                    y_des, dy_dx = y_lane, 0.0
                else:
                    u_prog = x_cur / ramp_x
                    y_des = 0.5 * y_lane * (1.0 - math.cos(math.pi * u_prog))
                    dy_dx = 0.5 * y_lane * (math.pi / ramp_x) * math.sin(math.pi * u_prog)
                yaw_des = math.atan2(dy_dx, 1.0) + 0.65 * (y_des - float(pos_now[1]))
                vy_crab = float(np.clip(0.95 * (y_des - float(pos_now[1])), -0.32, 0.32))
            elif lateral_reposition and target_goal_x is not None:
                u_loc = np.clip(float(pos_now[0]) / 2.80, 0.0, 1.0)
                y_des = 0.68 * math.sin(math.pi * u_loc) if float(pos_now[0]) <= 2.80 else 0.0
                dy_dx = (0.68 * (math.pi / 2.80) * math.cos(math.pi * u_loc)) if float(pos_now[0]) <= 2.80 else 0.0
                yaw_des = math.atan2(dy_dx, 1.0) + 0.70 * (y_des - float(pos_now[1]))
            else:
                yaw_des = -0.35 * float(pos_now[1])

            yaw_err = math.atan2(math.sin(yaw_des - yaw), math.cos(yaw_des - yaw))
            wz_steer = float(np.clip(1.05 * yaw_err - 0.12 * gyro[2], -0.60, 0.60))

            ramp = min(1.0, t_now / 0.50)
            stride_amp = (0.23 if cautious_mode else 0.26) * np.clip(cmd_vx / 0.65, 0.35, 1.45) * ramp
            lift_amp = (0.64 if cautious_mode else 0.42) * ramp
            freq = 2.85 if cautious_mode else gait_freq_hz

            pitch_fb = -0.45 * pitch - 0.06 * gyro[1]
            roll_fb = -0.40 * roll - 0.05 * gyro[0]

            targets = {}
            for leg in self.LEGS:
                h0, t0, c0 = self.NOMINAL_STAND[leg]
                phi = 2.0 * math.pi * freq * t_now + phase_off[leg]
                s_phi = math.sin(phi)
                swing = max(0.0, s_phi)
                stance = max(0.0, -s_phi)
                side_sign = -1.0 if leg in ("FL", "RL") else +1.0
                leg_stride = stride_amp * np.clip(1.0 + 0.35 * side_sign * wz_steer, 0.55, 1.20)
                d_thigh = +leg_stride * math.cos(phi) - (0.12 * swing) + pitch_fb
                d_calf = -lift_amp * swing + 0.06 * stance
                crab_hip = -0.32 * vy_crab * math.cos(phi)
                d_hip = roll_fb + crab_hip + (0.10 * wz_steer if leg in ("FL", "FR") else -0.10 * wz_steer)
                targets[(leg, "hip_joint")] = h0 + d_hip
                targets[(leg, "thigh_joint")] = t0 + d_thigh
                targets[(leg, "calf_joint")] = c0 + d_calf

            for _ in range(self.decimation):
                for k_act, val in targets.items():
                    self.data.ctrl[self.act_map[k_act]] = val

                self.data.xfrc_applied[:] = 0.0
                self.data.qfrc_applied[:] = 0.0
                if soil_grid is not None:
                    for leg in self.LEGS:
                        f_paw = min(float(self.data.sensordata[self.foot_touch_slices[leg]][0]), 90.0)
                        cbid = self.calf_body_ids[leg]
                        paw_xyz = self.data.site_xpos[self.foot_site_ids[leg]].copy()
                        px, py, pz = float(paw_xyz[0]), float(paw_xyz[1]), float(paw_xyz[2])
                        if not soil_grid.contains_xy(px, py):
                            continue
                        paw_v = _point_world_linvel(self.model, self.data, cbid, paw_xyz)
                        if f_paw > 5.0:
                            z_eq = soil_grid.static_sinkage_for_load(f_paw, 0.028, 0.028)
                            f_soil, t_soil, _ = soil_grid.compute_footprint_wrench(
                                np.array([px, py, -z_eq]),
                                paw_v,
                                0.028,
                                0.028,
                                self.dt,
                                surface_z=0.0,
                                update_rut=True,
                            )
                            sink_u = max(0.0, (z_eq - 0.012) / 0.020)
                            scale_s = 0.15 + 0.90 * sink_u
                            f_app = np.array(
                                [
                                    float(np.clip(scale_s * f_soil[0], -28.0, 28.0)),
                                    float(np.clip(scale_s * f_soil[1], -28.0, 28.0)),
                                    0.0,
                                ],
                                dtype=np.float64,
                            )
                            _apply_soil_wrench_at_point(
                                self.model,
                                self.data,
                                cbid,
                                paw_xyz,
                                f_app,
                                np.clip(scale_s * t_soil, -4.0, 4.0),
                            )
                        else:
                            rut_here = soil_grid.query_rut_depth(px, py)
                            paw_bottom_z = pz - 0.022
                            submergence = 0.92 * rut_here - paw_bottom_z
                            if submergence > 0.002:
                                f_snag, t_snag, _ = soil_grid.compute_footprint_wrench(
                                    np.array([px, py, -submergence]),
                                    paw_v,
                                    0.028,
                                    0.028,
                                    self.dt,
                                    surface_z=0.0,
                                    update_rut=False,
                                )
                                snag_scale = min(2.6, 1.15 + submergence / 0.015)
                                f_app = np.array(
                                    [
                                        float(np.clip(snag_scale * f_snag[0], -36.0, 36.0)),
                                        float(np.clip(snag_scale * f_snag[1], -36.0, 36.0)),
                                        0.0,
                                    ],
                                    dtype=np.float64,
                                )
                                _apply_soil_wrench_at_point(
                                    self.model,
                                    self.data,
                                    cbid,
                                    paw_xyz,
                                    f_app,
                                    np.clip(snag_scale * t_snag, -3.5, 3.5),
                                )

                mujoco.mj_step(self.model, self.data)

                for leg in self.LEGS:
                    if float(self.data.sensordata[self.foot_touch_slices[leg]][0]) > 8.0:
                        paw_pt = self.data.site_xpos[self.foot_site_ids[leg]]
                        cv = _point_world_linvel(self.model, self.data, self.calf_body_ids[leg], paw_pt)
                        v_slip = max(0.0, math.hypot(float(cv[0]), float(cv[1])) - 0.12)
                        slip_integral += 0.25 * v_slip * self.dt

                if has_tote:
                    f_tote = _tote_robot_contact_force_n(self.model, self.data, self.tote_bid, self.robot_geom_ids)
                    max_tote_contact_n = max(max_tote_contact_n, f_tote)
                    tote_impulse_ns += f_tote * self.dt
                    tpos_now = self.data.xpos[self.tote_bid]
                    tq = self.data.xquat[self.tote_bid]
                    tyaw = math.atan2(
                        2.0 * (tq[0] * tq[3] + tq[1] * tq[2]), 1.0 - 2.0 * (tq[2] ** 2 + tq[3] ** 2)
                    )
                    dyaw = abs(math.atan2(math.sin(tyaw - init_tote_yaw), math.cos(tyaw - init_tote_yaw)))
                    max_tote_spin_rad = max(max_tote_spin_rad, dyaw)
                    max_tote_lat_m = max(max_tote_lat_m, abs(float(tpos_now[1]) - init_tote_y))

            pos = self.data.xpos[self.trunk_bid].copy()
            max_x_reached = max(max_x_reached, float(pos[0]))
            max_abs_y = max(max_abs_y, abs(float(pos[1])))
            if abs(float(pos[1])) > 3.20:
                corridor_violation = True
            traj.append((float(self.data.time), float(pos[0]), float(pos[1]), float(pos[2])))
            fl_fz = float(self.data.sensordata[self.foot_touch_slices["FL"]][0])
            fl_contacts.append(1 if fl_fz > 5.0 else 0)

            q_now = self.data.sensordata[self.quat_slice].astype(np.float64)
            r_n, p_n, _ = _quat_wxyz_to_rpy(q_now)
            if pos[2] < 0.16 or abs(r_n) > 1.05 or abs(p_n) > 1.05:
                fell = True
                fall_time_s = float(self.data.time)
                break

            if target_goal_x is not None and float(pos[0]) >= target_goal_x and goal_reached_time_s is None:
                goal_reached_time_s = float(self.data.time)
                break

        arr = np.asarray(traj, dtype=np.float64)
        steady_mask = arr[:, 0] >= min(2.0, duration_s * 0.25) if len(arr) else np.zeros(0, dtype=bool)
        steady = arr[steady_mask] if len(arr) else arr
        mean_vx = (
            float((steady[-1, 1] - steady[0, 1]) / max(steady[-1, 0] - steady[0, 0], 1e-6))
            if len(steady) >= 2
            else 0.0
        )
        if len(steady) >= 2:
            fc = np.asarray(fl_contacts, dtype=np.int32)[steady_mask]
            t_st = arr[steady_mask, 0]
            rising_times = []
            last_t = -10.0
            for idx in range(1, len(fc)):
                if fc[idx] == 1 and fc[idx - 1] == 0 and (t_st[idx] - last_t) >= 0.16:
                    rising_times.append(float(t_st[idx]))
                    last_t = float(t_st[idx])
            cadence_hz = float((2.0 * len(rising_times)) / max(float(t_st[-1] - t_st[0]), 1e-6))
        else:
            cadence_hz = 0.0

        return {
            "fell": fell,
            "fall_time_s": fall_time_s,
            "goal_reached_time_s": goal_reached_time_s,
            "sim_elapsed_s": float(self.data.time),
            "final_x_m": float(arr[-1, 1]) if len(arr) else 0.0,
            "final_y_m": float(arr[-1, 2]) if len(arr) else 0.0,
            "final_z_m": float(arr[-1, 3]) if len(arr) else 0.0,
            "max_x_m": float(max_x_reached),
            "max_abs_y_m": float(max_abs_y),
            "slip_integral_s": float(slip_integral),
            "max_tote_contact_n": float(max_tote_contact_n),
            "tote_impulse_ns": float(tote_impulse_ns),
            "max_tote_spin_rad": float(max_tote_spin_rad),
            "max_tote_lat_m": float(max_tote_lat_m),
            "corridor_violation": bool(corridor_violation),
            "mean_vx_mps": mean_vx,
            "cadence_hz": cadence_hz,
            "trajectory": arr,
        }


class SC2IAGVRunner:
    """Headless MuJoCo 3.3.2 runner for the 4-steer + 4-drive SC2I Omnidirectional AGV.

    Supports bounded 3.8 s k=1 contact probes (wrench-balanced X-shear `[+w, -w, -w, +w]`
    for friction, tote nudge, and Chrono SCM rutting drag) and post-probe recipient rollouts.
    """

    WHEEL_VISC_B_NOM = 0.15
    WHEEL_J_NOM = 0.032
    NOMINAL_TOTAL_MASS_KG = 55.0

    def __init__(self, xml_path: Path, wheel_radius_m: float = 0.10, dt: float = 0.005):
        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.model.opt.timestep = dt
        self.data = mujoco.MjData(self.model)
        self.wheel_r = wheel_radius_m
        self.dt = dt

        self.tags = ("fl", "fr", "rl", "rr")
        self.steer_act_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"agv_{t}_steer_act")
            for t in self.tags
        ]
        self.wheel_act_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"agv_{t}_wheel_act")
            for t in self.tags
        ]
        self.knuckle_body_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"agv_{t}_knuckle")
            for t in self.tags
        ]
        self.wheel_body_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"agv_{t}_wheel_body")
            for t in self.tags
        ]
        self.wheel_tire_geom_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"agv_{t}_tire")
            for t in self.tags
        ]
        self.wheel_vel_slices = [_sensor_slice(self.model, f"agv_{t}_wheel_vel") for t in self.tags]
        self.wheel_trq_slices = [_sensor_slice(self.model, f"agv_{t}_wheel_trq") for t in self.tags]
        self.quat_slice = _sensor_slice(self.model, "agv_imu_quat")
        self.gyro_slice = _sensor_slice(self.model, "agv_imu_gyro")
        self.acc_slice = _sensor_slice(self.model, "agv_imu_acc")
        self.linvel_slice = _sensor_slice(self.model, "agv_imu_linvel")
        self.chassis_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "agv_chassis")
        self.tote_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "tote_body")
        self.test_patch_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "test_patch")
        self.robot_geom_ids = _subtree_geom_ids(self.model, self.chassis_body_id)
        self.ground_geom_ids: Set[int] = {
            gid
            for gid in range(self.model.ngeom)
            if int(self.model.geom_bodyid[gid]) == 0
            and (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or "").startswith(
                ("floor", "ground_", "test_patch", "bypass_")
            )
        }

    def _inject_solved_wheel_soil_wrenches(self, soil_grid: Optional[DeformableSoilGrid]) -> None:
        """Compute Chrono SCM wheel-soil sinkage, Bekker rolling/bulldozing resistance, and 6D
        reaction wrenches using each wheel's solved vertical ground contact load `fz_wheel`
        (pure state-only mechanics; never updating ruts when airborne)."""
        self.data.xfrc_applied[:] = 0.0
        self.data.qfrc_applied[:] = 0.0
        if soil_grid is None:
            return
        for kbid, wbid, tgid in zip(self.knuckle_body_ids, self.wheel_body_ids, self.wheel_tire_geom_ids):
            fz_raw = _geom_normal_force_z(
                self.model,
                self.data,
                {int(tgid)},
                partner_geom_ids=self.ground_geom_ids,
            )
            if fz_raw <= 5.0:
                continue
            fz_wheel = min(fz_raw, 210.0)
            wpos = self.data.xpos[wbid].copy()
            if not soil_grid.contains_xy(float(wpos[0]), float(wpos[1])):
                continue
            # Hub linear velocity represents translational advance of the rolling footprint across the soil
            hub_vel = _body_world_linvel(self.model, self.data, wbid)
            z_eq = soil_grid.static_sinkage_for_load(fz_wheel, 0.055, 0.055)
            f_soil, t_soil, _ = soil_grid.compute_footprint_wrench(
                np.array([wpos[0], wpos[1], -z_eq]),
                hub_vel,
                0.055,
                0.055,
                self.dt,
                surface_z=0.0,
                update_rut=True,
            )
            v_xy = math.hypot(float(hub_vel[0]), float(hub_vel[1]))
            sink_ratio = z_eq / self.wheel_r
            f_bekker = fz_wheel * (24.0 * (sink_ratio ** 2) * (v_xy ** 2))
            ux = float(hub_vel[0]) / max(v_xy, 1e-4)
            uy = float(hub_vel[1]) / max(v_xy, 1e-4)
            fx_tot = float(np.clip(float(f_soil[0]) - f_bekker * ux, -145.0, 145.0))
            fy_tot = float(np.clip(float(f_soil[1]) - f_bekker * uy, -145.0, 145.0))
            _apply_soil_wrench_at_point(
                self.model,
                self.data,
                kbid,
                wpos,
                np.array([fx_tot, fy_tot, 0.0], dtype=np.float64),
                np.clip(t_soil, -8.0, 8.0),
            )

    def _all_tires_actively_contacting_test_patch(self, patch_x_bounds: Tuple[float, float]) -> bool:
        """Verify all 4 tires lie inside `patch_x_bounds` AND have active contacts with `test_patch`."""
        if self.test_patch_geom_id < 0:
            return False
        active_tires: Set[int] = set()
        for ic in range(self.data.ncon):
            con = self.data.contact[ic]
            if int(con.efc_address) < 0:
                continue
            g1, g2 = int(con.geom1), int(con.geom2)
            if g1 == self.test_patch_geom_id:
                active_tires.add(g2)
            elif g2 == self.test_patch_geom_id:
                active_tires.add(g1)
        for wbid, tgid in zip(self.wheel_body_ids, self.wheel_tire_geom_ids):
            wx = float(self.data.xpos[wbid][0])
            if not (patch_x_bounds[0] + 0.03 <= wx <= patch_x_bounds[1] - 0.03):
                return False
            if int(tgid) not in active_tires:
                return False
        return True

    def run_scout_probe_3p8s(
        self,
        accel_limit: float = 1.8,
        probe_speed_mps: float = 0.55,
        friction_shear: bool = False,
        shear_omega_max_rads: float = 2.5,
        patch_x_bounds: Tuple[float, float] = (-1.0, 2.55),
        soil_grid: Optional[DeformableSoilGrid] = None,
        rng_seed: int = 0,
    ) -> Dict[str, object]:
        """Run bounded 3.8 s k=1 scout probe with 100 Hz proprioceptive telemetry."""
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        # Settle tire-ground normal contact for 10 steps before t=0
        for _ in range(10):
            mujoco.mj_step(self.model, self.data)
        self.data.time = 0.0
        rng = np.random.default_rng(rng_seed)

        total_s = 3.8
        n_steps = int(round(total_s / self.dt))
        v_cmd_curr = 0.0
        records = []
        prev_w_vels = np.zeros(4, dtype=np.float64)
        dt_rec = 2.0 * self.dt
        on_patch_valid = True

        for step in range(n_steps):
            t = step * self.dt
            for sid in self.steer_act_ids:
                self.data.ctrl[sid] = 0.0

            if friction_shear:
                # Wrench-balanced X-shear (`[+w, -w, -w, +w]` on FL, FR, RL, RR) during [1.50, 2.40) s
                if t < 1.20:
                    v_target = probe_speed_mps
                    dv = np.clip(v_target - v_cmd_curr, -accel_limit * self.dt, accel_limit * self.dt)
                    v_cmd_curr += dv
                    omega_all = np.full(4, v_cmd_curr / self.wheel_r)
                elif t < 1.50:
                    v_cmd_curr = max(0.0, v_cmd_curr - 2.4 * self.dt)
                    omega_all = np.full(4, v_cmd_curr / self.wheel_r)
                elif t < 2.25:
                    v_cmd_curr = 0.0
                    ramp_u = min(1.0, (t - 1.50) / 0.40)
                    w_mag = shear_omega_max_rads * ramp_u
                    omega_all = np.array([+w_mag, -w_mag, -w_mag, +w_mag], dtype=np.float64)
                elif t < 2.40:
                    v_cmd_curr = 0.0
                    rel_u = max(0.0, 1.0 - (t - 2.25) / 0.15)
                    w_mag = shear_omega_max_rads * rel_u
                    omega_all = np.array([+w_mag, -w_mag, -w_mag, +w_mag], dtype=np.float64)
                else:
                    v_target = -probe_speed_mps
                    dv = np.clip(v_target - v_cmd_curr, -accel_limit * self.dt, accel_limit * self.dt)
                    v_cmd_curr += dv
                    omega_all = np.full(4, v_cmd_curr / self.wheel_r)
                for wid, w_cmd in zip(self.wheel_act_ids, omega_all):
                    self.data.ctrl[wid] = float(w_cmd)
            else:
                if t < 1.6:
                    v_target = probe_speed_mps
                elif t < 2.2:
                    v_target = 0.0
                else:
                    v_target = -probe_speed_mps
                dv = np.clip(v_target - v_cmd_curr, -accel_limit * self.dt, accel_limit * self.dt)
                v_cmd_curr += dv
                omega_cmd = v_cmd_curr / self.wheel_r
                for wid in self.wheel_act_ids:
                    self.data.ctrl[wid] = omega_cmd

            self._inject_solved_wheel_soil_wrenches(soil_grid)
            mujoco.mj_step(self.model, self.data)

            if friction_shear and (1.50 <= t < 2.40):
                if not self._all_tires_actively_contacting_test_patch(patch_x_bounds):
                    on_patch_valid = False

            if step % 2 == 0:
                w_vels_clean = np.array([self.data.sensordata[s][0] for s in self.wheel_vel_slices], dtype=np.float64)
                w_trqs_clean = np.array([self.data.sensordata[s][0] for s in self.wheel_trq_slices], dtype=np.float64)
                w_vels_meas = w_vels_clean + rng.normal(0.0, 0.035, size=4)
                w_trqs_meas = w_trqs_clean + rng.normal(0.0, 0.08, size=4)

                w_alpha = (w_vels_meas - prev_w_vels) / dt_rec if step > 0 else np.zeros(4, dtype=np.float64)
                prev_w_vels = w_vels_meas.copy()

                tau_gnd_4 = w_trqs_meas - self.WHEEL_VISC_B_NOM * w_vels_meas - self.WHEEL_J_NOM * w_alpha
                mean_abs_gnd_trq = float(np.mean(np.abs(tau_gnd_4)))
                signed_gnd_trq = float(np.mean(tau_gnd_4))

                v_wheel_lin = float(np.mean(w_vels_meas) * self.wheel_r)
                v_wheel_abs = float(np.mean(np.abs(w_vels_meas)) * self.wheel_r)
                v_body_x = float(self.data.sensordata[self.linvel_slice][0])
                slip = (v_wheel_abs - abs(v_body_x)) / max(v_wheel_abs, 0.15)
                acc = self.data.sensordata[self.acc_slice]
                gyro = self.data.sensordata[self.gyro_slice]
                cpos = self.data.xpos[self.chassis_body_id]

                tote_x, tote_y, tote_yaw = 0.0, 0.0, 0.0
                if self.tote_body_id >= 0:
                    tpos = self.data.xpos[self.tote_body_id]
                    tote_x = float(tpos[0])
                    tote_y = float(tpos[1])
                    tquat = self.data.xquat[self.tote_body_id]
                    tote_yaw = float(
                        math.atan2(
                            2.0 * (tquat[0] * tquat[3] + tquat[1] * tquat[2]),
                            1.0 - 2.0 * (tquat[2] * tquat[2] + tquat[3] * tquat[3]),
                        )
                    )
                records.append(
                    {
                        "t": float(t),
                        "x": float(cpos[0]),
                        "y": float(cpos[1]),
                        "v_cmd": float(v_cmd_curr),
                        "v_wheel": v_wheel_lin,
                        "v_body": v_body_x,
                        "slip_ratio": float(slip),
                        "mean_torque_nm": signed_gnd_trq,
                        "mean_abs_ground_torque_nm": mean_abs_gnd_trq,
                        "imu_ax": float(acc[0]),
                        "imu_gz": float(gyro[2]),
                        "tote_x": tote_x,
                        "tote_y": tote_y,
                        "tote_yaw_rad": tote_yaw,
                    }
                )

        plateau_trqs = [r["mean_abs_ground_torque_nm"] for r in records if 1.95 <= r["t"] <= 2.24]
        fwd_steady_trqs = [r["mean_abs_ground_torque_nm"] for r in records if 0.55 <= r["t"] <= 1.50]
        shear_plateau_nm = float(np.mean(plateau_trqs)) if plateau_trqs else 0.0
        fwd_mean_trq_nm = float(np.mean(fwd_steady_trqs)) if fwd_steady_trqs else 0.0
        fwd_impulse_nms = float(np.sum([r["mean_abs_ground_torque_nm"] * dt_rec for r in records if r["t"] <= 1.60]))
        trq_peak = float(np.max([r["mean_abs_ground_torque_nm"] for r in records]))
        slip_rms = float(np.sqrt(np.mean([r["slip_ratio"] ** 2 for r in records])))
        n_wheel_nom = self.NOMINAL_TOTAL_MASS_KG * 9.81 / 4.0
        mu_hat_first_principles = shear_plateau_nm / max(n_wheel_nom * self.wheel_r, 1e-6)

        tote_jnt_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "tote_root")
        final_tote_qpos7: Optional[List[float]] = None
        if tote_jnt_id >= 0:
            tqadr = int(self.model.jnt_qposadr[tote_jnt_id])
            final_tote_qpos7 = [float(x) for x in self.data.qpos[tqadr : tqadr + 7]]

        return {
            "records": records,
            "on_patch_valid": bool(on_patch_valid),
            "shear_plateau_torque_nm": shear_plateau_nm,
            "mu_hat_coulomb": float(mu_hat_first_principles),
            "forward_mean_torque_nm": fwd_mean_trq_nm,
            "forward_impulse_nms": fwd_impulse_nms,
            "peak_torque_nm": trq_peak,
            "slip_rms": slip_rms,
            "max_x_m": float(max(r["x"] for r in records)),
            "final_tote_x": float(records[-1]["tote_x"]) if records else 0.0,
            "final_tote_y": float(records[-1]["tote_y"]) if records else 0.0,
            "final_tote_yaw_rad": float(records[-1]["tote_yaw_rad"]) if records else 0.0,
            "final_tote_qpos7": final_tote_qpos7,
        }

    def run_recipient_rollout(
        self,
        action_mode: str,
        target_goal_x: float = 4.6,
        max_duration_s: float = 15.0,
        soil_grid: Optional[DeformableSoilGrid] = None,
        initial_tote_qpos7: Optional[Sequence[float]] = None,
    ) -> Dict[str, object]:
        """Execute a genuine MuJoCo 3.3.2 AGV recipient action rollout (`direct_nominal`,
        `direct_slow`, or `rigid_bypass`) in an identical world with pure state-only physics."""
        if action_mode not in ("direct_nominal", "direct_slow", "rigid_bypass"):
            raise ValueError(f"Unknown AGV action_mode='{action_mode}'")

        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        for _ in range(10):
            mujoco.mj_step(self.model, self.data)
        _restore_tote_freejoint_qpos7(self.model, self.data, initial_tote_qpos7)
        self.data.time = 0.0

        nom_speed = 2.25 if action_mode == "direct_nominal" else (1.55 if action_mode == "rigid_bypass" else 1.05)
        accel_lim = 4.2 if action_mode in ("direct_nominal", "rigid_bypass") else 1.40
        brake_dist_m = 0.56 if action_mode == "direct_nominal" else (0.30 if action_mode == "rigid_bypass" else 0.14)
        n_steps = int(round(max_duration_s / self.dt))

        has_tote = self.tote_body_id >= 0
        init_tote_y = float(self.data.xpos[self.tote_body_id][1]) if has_tote else 0.0
        init_tote_yaw = 0.0
        if has_tote:
            tq0 = self.data.xquat[self.tote_body_id]
            init_tote_yaw = math.atan2(
                2.0 * (tq0[0] * tq0[3] + tq0[1] * tq0[2]), 1.0 - 2.0 * (tq0[2] ** 2 + tq0[3] ** 2)
            )

        v_curr = 0.0
        reached_time_s = None
        braking_started = False
        max_x_reached = 0.0
        max_abs_y = 0.0
        slip_integral = 0.0
        max_yaw_err = 0.0
        max_tote_contact_n = 0.0
        tote_impulse_ns = 0.0
        max_tote_spin_rad = 0.0
        max_tote_lat_m = 0.0
        corridor_violation = False
        traj = []

        for step in range(n_steps):
            t = step * self.dt
            cpos = self.data.xpos[self.chassis_body_id].copy()
            cquat = self.data.sensordata[self.quat_slice].astype(np.float64)
            _, _, yaw = _quat_wxyz_to_rpy(cquat)

            if float(cpos[0]) >= target_goal_x - brake_dist_m:
                braking_started = True

            if action_mode == "rigid_bypass":
                x_cur = float(cpos[0])
                ramp_x = 1.25
                y_lane = 1.75
                if x_cur <= 0.0:
                    y_des, dy_dx = 0.0, 0.0
                elif x_cur >= ramp_x:
                    y_des, dy_dx = y_lane, 0.0
                else:
                    u_prog = x_cur / ramp_x
                    y_des = 0.5 * y_lane * (1.0 - math.cos(math.pi * u_prog))
                    dy_dx = 0.5 * y_lane * (math.pi / ramp_x) * math.sin(math.pi * u_prog)
                heading_des = math.atan2(dy_dx, 1.0) + 0.85 * (y_des - float(cpos[1]))
            else:
                heading_des = -0.45 * float(cpos[1])

            yaw_err = math.atan2(math.sin(heading_des - yaw), math.cos(heading_des - yaw))
            max_yaw_err = max(max_yaw_err, abs(yaw_err))
            steer_f = float(np.clip(1.25 * yaw_err, -0.72, 0.72))
            steer_r = float(np.clip(-0.42 * yaw_err, -0.40, 0.40))
            self.data.ctrl[self.steer_act_ids[0]] = steer_f
            self.data.ctrl[self.steer_act_ids[1]] = steer_f
            self.data.ctrl[self.steer_act_ids[2]] = steer_r
            self.data.ctrl[self.steer_act_ids[3]] = steer_r

            v_target = 0.0 if braking_started else nom_speed
            decel = 6.5 if braking_started else accel_lim
            dv = np.clip(v_target - v_curr, -decel * self.dt, accel_lim * self.dt)
            v_curr += dv
            for wid in self.wheel_act_ids:
                self.data.ctrl[wid] = v_curr / self.wheel_r

            self._inject_solved_wheel_soil_wrenches(soil_grid)
            mujoco.mj_step(self.model, self.data)

            cpos_after = self.data.xpos[self.chassis_body_id]
            max_x_reached = max(max_x_reached, float(cpos_after[0]))
            max_abs_y = max(max_abs_y, abs(float(cpos_after[1])))
            if abs(float(cpos_after[1])) > 3.20:
                corridor_violation = True
            if step % 4 == 0:
                traj.append((float(self.data.time), float(cpos_after[0]), float(cpos_after[1]), float(cpos_after[2])))

            if has_tote:
                f_tote = _tote_robot_contact_force_n(
                    self.model, self.data, self.tote_body_id, self.robot_geom_ids
                )
                max_tote_contact_n = max(max_tote_contact_n, f_tote)
                tote_impulse_ns += f_tote * self.dt
                tpos_now = self.data.xpos[self.tote_body_id]
                tq = self.data.xquat[self.tote_body_id]
                tyaw = math.atan2(
                    2.0 * (tq[0] * tq[3] + tq[1] * tq[2]), 1.0 - 2.0 * (tq[2] ** 2 + tq[3] ** 2)
                )
                dyaw = abs(math.atan2(math.sin(tyaw - init_tote_yaw), math.cos(tyaw - init_tote_yaw)))
                max_tote_spin_rad = max(max_tote_spin_rad, dyaw)
                max_tote_lat_m = max(max_tote_lat_m, abs(float(tpos_now[1]) - init_tote_y))

            w_vels = np.array([self.data.sensordata[s][0] for s in self.wheel_vel_slices], dtype=np.float64)
            v_w = float(np.mean(np.abs(w_vels)) * self.wheel_r)
            v_b = float(np.linalg.norm(_body_world_linvel(self.model, self.data, self.chassis_body_id)[:2]))
            slip = abs(v_w - v_b) / max(max(v_w, v_b), 0.25)
            slip_integral += slip * self.dt

            if braking_started and v_b < 0.08 and v_curr < 0.02 and t > 1.2:
                if float(cpos_after[0]) >= target_goal_x - 0.15:
                    reached_time_s = float(self.data.time)
                traj.append((float(self.data.time), float(cpos_after[0]), float(cpos_after[1]), float(cpos_after[2])))
                break

        stalled = reached_time_s is None
        transit_s = reached_time_s if reached_time_s is not None else max_duration_s
        brake_overrun_m = max(0.0, max_x_reached - (target_goal_x + 0.03))
        arr = np.asarray(traj, dtype=np.float64)
        return {
            "reached_goal": not stalled,
            "transit_time_s": float(transit_s),
            "sim_elapsed_s": float(self.data.time),
            "slip_integral_s": float(slip_integral),
            "brake_overrun_m": float(brake_overrun_m),
            "max_abs_y_m": float(max_abs_y),
            "max_yaw_err_rad": float(max_yaw_err),
            "max_tote_contact_n": float(max_tote_contact_n),
            "tote_impulse_ns": float(tote_impulse_ns),
            "max_tote_spin_rad": float(max_tote_spin_rad),
            "max_tote_lat_m": float(max_tote_lat_m),
            "corridor_violation": bool(corridor_violation),
            "final_x_m": float(arr[-1, 1]) if len(arr) else float(max_x_reached),
            "final_y_m": float(arr[-1, 2]) if len(arr) else 0.0,
            "max_x_m": float(max_x_reached),
            "trajectory": arr,
        }


def run_spring_damper_step_load_test(
    xml_path: Path,
    load_n: float = 400.0,
    load_duration_s: float = 1.00,
    recovery_duration_s: float = 0.60,
) -> Dict[str, object]:
    """Run Regime 2B 0 -> 400 N load + release test in MuJoCo 3.3.2 on the calibration panel."""
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    dt = float(model.opt.timestep)
    plate_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "panel_plate")
    z_slice = _sensor_slice(model, "panel_z_pos")

    plate_weight_n = float(model.body_mass[plate_bid] * 9.81)
    n_load = int(round(load_duration_s / dt))
    n_rec = int(round(recovery_duration_s / dt))

    t_list = []
    z_mm_list = []

    for step in range(n_load + n_rec):
        t = (step + 1) * dt
        data.xfrc_applied[:] = 0.0
        if step < n_load:
            data.xfrc_applied[plate_bid, 2] = plate_weight_n - load_n
        else:
            data.xfrc_applied[plate_bid, 2] = plate_weight_n
        mujoco.mj_step(model, data)
        z_m = float(data.sensordata[z_slice][0])
        t_list.append(round(t, 4))
        z_mm_list.append(-z_m * 1000.0)

    z_eq_mm = float(z_mm_list[n_load - 1])
    target_z = z_eq_mm / math.e
    tau_ms = recovery_duration_s * 1000.0
    for idx in range(n_load, len(z_mm_list)):
        if z_mm_list[idx] <= target_z:
            tau_ms = (t_list[idx] - t_list[n_load - 1]) * 1000.0
            break

    return {
        "static_sinkage_mm": z_eq_mm,
        "recovery_tau_ms": float(tau_ms),
        "t_s": t_list,
        "sinkage_mm": z_mm_list,
    }
