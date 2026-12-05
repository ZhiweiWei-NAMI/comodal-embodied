#!/usr/bin/env python3
"""Branch A Wave 2/3 Closed-Loop Evaluator: EFRLS + 296 B Memory + ACI Safety Filter + 5-Seed Power Audit.

Implements closed-loop 200 Hz MuJoCo + Project Chrono 10.0.0 SCM evaluation for:
  - `node_019`: 2 s EFRLS Online Dynamics ID (`EFRLSOnlineIdentifier`) + 296 B Two-Tier Causal Memory
    (`CausalEFRLSEpisodicMemory`), evaluated both zero-shot (`k=0`) and across sequential online
    self-calibration episodes (`k=0, 1, 2, 3`).
  - `node_020`: Adaptive Conformal Inference + Static Flow-Norm Safety Envelope (`ACISafetyFilter`)
    + quadruped `Pi_p` compliance stiffness modulation (`compute_quadruped_kp_scale`), with
    `NonconformityCalibration` fit strictly on `TRAIN_EMBODIMENTS` (zero OOD leakage) and Branch B
    drift alarms strictly routed to `ACISafetyFilter` + `EFRLS` (NEVER injected into `DiT-CFM`
    `obs[5]` / `obs[9]`).
  - `node_021`: 5-Seed x 18-Episode (`n = 90 / robot`) Statistical Power Audit across held-out
    unseen embodiments (`ANYmal-D`, `Unitree B2`, `Warthog 280 kg`) comparing:
      1. `branch_a_efrls_aci` (`decoupled_ortho_seed0..4` + EFRLS + 296 B Memory + ACI)
      2. `joint_proprio_arn` (Naive Joint Proprio, `node_015`, `seed0..4`)
      3. `frozen_reservoir_arn` (Frozen Reservoir ARN baseline, `seed0..4`)
    with exact Wilson 95% CI, 10,000-resample Bootstrap IQM, and two-sided Fisher exact p-values.

Hardware & audit guardrails:
  - Fail-closed `os.nice(0) >= 10`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `MUJOCO_GL=osmesa`
  - Zero writes to `/` (all caches/temp/workers/reports strictly under `/mnt/nas/zhiweiw/`)
  - Zero privileged GT leakage in controller (AST-verified via `verify_controller_zero_gt`)
  - Zero held-out embodiment leakage in every checkpoint & in `NonconformityCalibration`
  - Strict `allow_nan=False` atomic JSON publication + Markdown summary report.
"""

from __future__ import annotations

import os

# Hardware guardrails: never write caches or temp files to `/` and stay headless-safe
REAL_HOME = os.path.realpath(os.environ.get("U_PHYSREUSE_REAL_HOME") or os.path.expanduser("~"))
if os.path.exists("/mnt/nas/zhiweiw/scratch"):
    os.environ["HF_HOME"] = "/mnt/nas/zhiweiw/scratch/hf_cache"
    os.environ["TORCH_HOME"] = "/mnt/nas/zhiweiw/scratch/torch_cache"
    os.environ["TIMM_CACHE_DIR"] = "/mnt/nas/zhiweiw/scratch/timm_cache"
    for _k, _d in (
        ("TMPDIR", "/mnt/nas/zhiweiw/scratch/tmp"),
        ("TEMP", "/mnt/nas/zhiweiw/scratch/tmp"),
        ("TMP", "/mnt/nas/zhiweiw/scratch/tmp"),
        ("TORCHINDUCTOR_CACHE_DIR", "/mnt/nas/zhiweiw/scratch/torchinductor_cache"),
    ):
        os.makedirs(_d, exist_ok=True)
        os.environ[_k] = _d
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("MUJOCO_GL", "osmesa")

import argparse
import ast
import glob
import hashlib
import inspect
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np
import torch
from scipy.stats import fisher_exact

PROJECT_ROOT = Path(__file__).resolve().parents[2]
NAS_PROJECT_ROOT = Path("/mnt/nas/zhiweiw/projects/embodied_sim").resolve()
NAS_ROOT = Path("/mnt/nas/zhiweiw").resolve()
SCRATCH_ROOT = Path("/mnt/nas/zhiweiw/scratch").resolve()

for _cand in (PROJECT_ROOT, NAS_PROJECT_ROOT):
    if _cand.exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from scripts.u_physreuse.eval_phase2_ood_embodiments import (
    DEFAULT_COHORT_YAML,
    DEFAULT_SCENE_JSON,
    EVAL_OOD_EMBODIMENTS,
    EVAL_SEGMENTS,
    _EvalAerialSensorSuite,
    _build_eval_aerial_suite,
    _clone_store_empty_episodic,
    _ensure_mjcf_path,
    _zone_contains_xy,
)
from scripts.u_physreuse.train_phase2_ucwm_cfm import (
    HELD_OUT_EMBODIMENTS,
    Phase2LoadedStack,
    TRAIN_EMBODIMENTS,
    _apply_cpu_nice,
    _assert_zero_embodiment_leakage,
    _quat_to_rpy,
    _require_under_root,
    _stable_seed,
    decode_action_chunk_to_command,
    load_phase2_stack_from_checkpoint,
)
from u_physreuse.memory.dimensionless_proprio import (
    DecoupledOnlineDriftDetector,
    DimensionlessPlatformSpec,
    normalize_mu_buckingham_pi,
    normalize_proprio_buckingham_pi,
)
from u_physreuse.memory.efrls_online_id import (
    CausalEFRLSEpisodicMemory,
    EFRLSOnlineIdentifier,
    quantize_surface_latent_to_pq16,
)
from u_physreuse.memory.experience_retriever import (
    CrossEmbodimentExperienceRetriever,
)
from u_physreuse.memory.proprio_dynamics import (
    DualScaleEmbodimentConditioner,
    OnlineDriftDetector,
    ProprioHistoryBuffer,
    load_embodiment_mu_16d,
    normalize_mu_16d,
)
from u_physreuse.policy.aci_safety_filter import (
    ACISafetyFilter,
    NonconformityCalibration,
    compute_drift_nonconformity,
    compute_flow_discrepancy,
    compute_quadruped_kp_scale,
    compute_wm_residual,
)
from u_physreuse.sim.mujoco_traps_builder import CrossUmweltMuJoCoEnv, build_mujoco_traps_xml
from u_physreuse.sim.universal_scene import UniversalSceneSpec

DEFAULT_CKPT_ROOT = NAS_PROJECT_ROOT / "assets" / "u_physreuse" / "checkpoints"
DEFAULT_REPORT_JSON = NAS_PROJECT_ROOT / "assets" / "u_physreuse" / "reports" / "branch_a_efrls_aci_5seed_report.json"
DEFAULT_REPORT_MD = NAS_PROJECT_ROOT / "assets" / "u_physreuse" / "reports" / "branch_a_efrls_aci_5seed_report.md"
DEFAULT_SMOKE_JSON = SCRATCH_ROOT / "u_physreuse_tmp" / "branch_a_efrls_aci_smoke.json"
DEFAULT_WORKER_DIR = SCRATCH_ROOT / "u_physreuse_tmp" / "branch_a_efrls_aci_workers"

ALL_FAMILIES: Tuple[str, ...] = (
    "branch_a_efrls_aci",
    "joint_proprio_arn",
    "frozen_reservoir_arn",
)
ALL_SEEDS: Tuple[int, ...] = (0, 1, 2, 3, 4)


# ---------------------------------------------------------------------------
# Checkpoint Resolver (Matches 5 Seeds Without Touching Prior Checkpoints)
# ---------------------------------------------------------------------------

def _ensure_mjcf_path_atomic(scene: UniversalSceneSpec, embodiment_id: str) -> Path:
    """Race-free atomic MJCF lookup/build safe for concurrent parallel seed workers."""
    prebuilt = PROJECT_ROOT / "assets" / "u_physreuse" / "mjcf" / f"cross_umwelt_{embodiment_id}.xml"
    if prebuilt.is_file() and prebuilt.stat().st_size > 1000:
        return prebuilt
    mjcf_dir = SCRATCH_ROOT / "u_physreuse_tmp" / "branch_a_eval_mjcf"
    mjcf_dir.mkdir(parents=True, exist_ok=True)
    out_xml = mjcf_dir / f"cross_umwelt_{embodiment_id}.xml"
    if out_xml.is_file() and out_xml.stat().st_size > 1000:
        return out_xml
    tmp_xml = mjcf_dir / f"cross_umwelt_{embodiment_id}.tmp.{os.getpid()}.xml"
    build_mujoco_traps_xml(
        scene,
        embodiment_id=embodiment_id,
        out_xml_path=tmp_xml,
        cohort_yaml=DEFAULT_COHORT_YAML,
    )
    os.replace(tmp_xml, out_xml)
    return out_xml


def _open_env_resilient(mjcf: Path, scene: UniversalSceneSpec, embodiment_id: str) -> CrossUmweltMuJoCoEnv:
    """Open MuJoCo env with brief retry if a concurrent swarm job is rewriting shared textures."""
    last_exc: Optional[Exception] = None
    for attempt in range(8):
        try:
            return CrossUmweltMuJoCoEnv(mjcf, scene, embodiment_id=embodiment_id)
        except ValueError as exc:
            msg = str(exc)
            if "PNG" in msg or "ParseXML" in msg:
                last_exc = exc
                time.sleep(0.5 * (attempt + 1))
                continue
            raise
    assert last_exc is not None
    raise last_exc


def resolve_checkpoint_path(family: str, seed: int, ckpt_root: Path = DEFAULT_CKPT_ROOT) -> Path:
    """Resolve checkpoint `.pt` path for `(family, seed)` across seeds 0..4."""
    if family == "branch_a_efrls_aci":
        cand = ckpt_root / "phase2_branch_a_decoupled" / f"decoupled_ortho_seed{seed}" / "ucwm_cfm_checkpoint.pt"
        if cand.is_file():
            return cand
        raise FileNotFoundError(f"Missing checkpoint for {family} seed={seed}: {cand}")
    if family == "joint_proprio_arn":
        cands = [
            ckpt_root / "phase2_joint_proprio" / f"joint_proprio_arn_seed{seed}" / "ucwm_cfm_checkpoint.pt",
            ckpt_root / "phase2_branch_a_decoupled" / f"joint_proprio_arn_seed{seed}" / "ucwm_cfm_checkpoint.pt",
        ]
        for c in cands:
            if c.is_file():
                return c
        raise FileNotFoundError(f"Missing checkpoint for {family} seed={seed}: tried {cands}")
    if family == "frozen_reservoir_arn":
        cands = [
            ckpt_root / "phase2_ablations" / f"arn_seed{seed}" / "ucwm_cfm_checkpoint.pt",
            ckpt_root / "phase2_branch_a_decoupled" / f"arn_seed{seed}" / "ucwm_cfm_checkpoint.pt",
        ]
        for c in cands:
            if c.is_file():
                return c
        raise FileNotFoundError(f"Missing checkpoint for {family} seed={seed}: tried {cands}")
    raise ValueError(f"Unknown family={family!r}; expected one of {ALL_FAMILIES}")


# ---------------------------------------------------------------------------
# 18-Episode Per-Seed Protocol (12 Full 4-Trap + 6 Strict Trap-4 Drift Crossings)
# ---------------------------------------------------------------------------

def build_18_episode_specs(smoke: bool = False) -> List[Dict[str, Any]]:
    """Build deterministic 18-episode evaluation protocol per seed per robot (5x18 = 90/robot).

    Layout (18 episodes):
      - 16 corridor episodes covering all 4 canonical traps x 4 perturbations
        (`nom`, `lat_neg`, `lat_pos`, `drop15`)
      - 2 additional degraded-comms (`0.20`) strict Trap 4 runtime-drift crossings,
        giving 6 Trap-4 drift crossings (`30/robot`, `90` pooled) and 12 non-drift trap episodes per seed.
    """
    if smoke:
        return [
            {
                "episode_id": f"smoke_{seg_id}",
                "segment_id": seg_id,
                "start_x": float(sx),
                "start_y": float(sy),
                "goal_x": float(gx),
                "goal_y": float(gy),
                "target_travel_m": float(travel),
                "inject_drift": bool(drift),
                "packet_drop_rate": 0.0,
                "is_strict_drift_suite": bool(drift),
            }
            for (seg_id, sx, sy, gx, gy, travel, drift) in EVAL_SEGMENTS
        ]

    specs: List[Dict[str, Any]] = []
    # 16 balanced 4-trap corridor episodes (4 traps x 4 deterministic initial-condition/comms perturbations)
    perts = (
        ("nom", 0.0, 0.0, 0.0),
        ("lat_neg", 0.4, -0.45, 0.0),
        ("lat_pos", -0.3, 0.40, 0.0),
        ("drop15", 0.2, -0.25, 0.15),
    )
    for seg_id, sx, sy, gx, gy, travel, drift in EVAL_SEGMENTS:
        for tag, dx, dy, pdrop in perts:
            specs.append(
                {
                    "episode_id": f"{seg_id}_{tag}",
                    "segment_id": seg_id,
                    "start_x": float(sx + dx),
                    "start_y": float(sy + dy),
                    "goal_x": float(gx),
                    "goal_y": float(gy),
                    "target_travel_m": float(travel),
                    "inject_drift": bool(drift),
                    "packet_drop_rate": float(pdrop),
                    "is_strict_drift_suite": bool(drift),
                }
            )

    # 2 additional degraded-comms Trap-4 runtime-drift crossings (total 6/seed = 30/robot drift crossings, 18/seed = 90/robot total)
    _, t4_sx, t4_sy, t4_gx, t4_gy, t4_travel, _ = EVAL_SEGMENTS[3]
    extra_drift = (
        ("drift_drop20_a", -0.6, 0.30, 0.20),
        ("drift_drop20_b", 0.5, -0.35, 0.20),
    )
    for tag, dx, dy, pdrop in extra_drift:
        specs.append(
            {
                "episode_id": f"trap4_{tag}",
                "segment_id": "trap4_runtime_drift",
                "start_x": float(t4_sx + dx),
                "start_y": float(t4_sy + dy),
                "goal_x": float(t4_gx),
                "goal_y": float(t4_gy),
                "target_travel_m": float(t4_travel),
                "inject_drift": True,
                "packet_drop_rate": float(pdrop),
                "is_strict_drift_suite": True,
            }
        )
    assert len(specs) == 18
    return specs


# ---------------------------------------------------------------------------
# Actuator Driver with Quadruped Compliance Modulation (`compute_quadruped_kp_scale`)
# ---------------------------------------------------------------------------

class _BranchAActuatorDriver:
    """200 Hz MuJoCo actuator driver supporting quadruped `compute_quadruped_kp_scale(compliance)`.

    When `compliance == 0.0`, `compute_quadruped_kp_scale(0.0) == 1.0`, matching `_EvalActuatorDriver`
    bit-for-bit for baseline comparators while enabling compliant leg modulation for `ACISafetyFilter`.
    """

    def __init__(self, env: CrossUmweltMuJoCoEnv, mu_raw: np.ndarray) -> None:
        self.env = env
        self.act_names = [
            mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or f"act_{i}"
            for i in range(env.model.nu)
        ]
        self.is_quad = not (self.act_names and self.act_names[0].startswith("wheel"))
        self.mass_nom = float(mu_raw[0])
        self.track_w = max(0.30, float(mu_raw[2]))
        self.wheel_r = 0.133
        if not self.is_quad:
            gid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, "wheel_0_l_geom")
            if gid >= 0:
                self.wheel_r = max(0.06, float(env.model.geom_size[gid, 0]))
        self.foot_geom_ids = frozenset(
            gid
            for gid in range(env.model.ngeom)
            if (mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or "").endswith("_foot_geom")
        )
        self._nom_gainprm = env.model.actuator_gainprm.copy()
        self._nom_biasprm = env.model.actuator_biasprm.copy()
        self._v_err_int = 0.0
        self.last_vmc_power_w = 0.0
        self.last_kp_scale = 1.0

    def reset(self) -> None:
        self.env.model.actuator_gainprm[:] = self._nom_gainprm
        self.env.model.actuator_biasprm[:] = self._nom_biasprm
        self._v_err_int = 0.0
        self.last_vmc_power_w = 0.0
        self.last_kp_scale = 1.0

    def step_ctrl(self, v_cmd: float, yaw_rate_cmd: float, compliance: float = 0.0) -> np.ndarray:
        if not self.is_quad:
            self.last_vmc_power_w = 0.0
            self.last_kp_scale = 1.0
            _, _, yaw = _quat_to_rpy(self.env.data.qpos[3:7])
            v_fwd = float(self.env.data.qvel[0]) * math.cos(yaw) + float(self.env.data.qvel[1]) * math.sin(yaw)
            v_err = float(v_cmd) - v_fwd
            self._v_err_int = float(np.clip(self._v_err_int + v_err * float(self.env.model.opt.timestep), -2.5, 2.5))
            v_ctrl = float(v_cmd) + 1.2 * v_err + 2.5 * self._v_err_int
            vl = float(np.clip((v_ctrl - 1.45 * self.track_w * yaw_rate_cmd) / self.wheel_r, -25.0, 25.0))
            vr = float(np.clip((v_ctrl + 1.45 * self.track_w * yaw_rate_cmd) / self.wheel_r, -25.0, 25.0))
            return np.array([vl if "_l_" in n else vr for n in self.act_names], dtype=np.float64)

        kp_scale = compute_quadruped_kp_scale(float(compliance))
        self.last_kp_scale = kp_scale
        # Scale true MuJoCo position-actuator PD stiffness gains (restored in reset())
        self.env.model.actuator_gainprm[:, 0] = self._nom_gainprm[:, 0] * kp_scale
        self.env.model.actuator_biasprm[:, 1] = self._nom_biasprm[:, 1] * kp_scale
        sim_t = float(self.env.data.time)
        ctrl = np.zeros(self.env.model.nu, dtype=np.float64)
        stride_amp = 0.34 * min(1.0, max(0.25, v_cmd / 1.5)) * (0.85 + 0.15 * kp_scale)
        for leg_i, phase in enumerate((0.0, math.pi, math.pi, 0.0)):
            phi = 2.0 * math.pi * 2.8 * sim_t + phase
            lift = max(0.0, math.sin(phi))
            ctrl[leg_i * 3 + 0] = 0.0
            ctrl[leg_i * 3 + 1] = 0.30 + stride_amp * math.cos(phi)
            ctrl[leg_i * 3 + 2] = -0.60 - 0.55 * lift

        roll, pitch, yaw = _quat_to_rpy(self.env.data.qpos[3:7])
        vx_des, vy_des = v_cmd * math.cos(yaw), v_cmd * math.sin(yaw)
        vx_cur, vy_cur = float(self.env.data.qvel[0]), float(self.env.data.qvel[1])
        wx_cur, wy_cur, wz_cur = float(self.env.data.qvel[3]), float(self.env.data.qvel[4]), float(self.env.data.qvel[5])

        normal_load_n = 0.0
        cf = np.zeros(6, dtype=np.float64)
        for c_i in range(int(self.env.data.ncon)):
            c = self.env.data.contact[c_i]
            g1, g2 = int(c.geom[0]), int(c.geom[1])
            b1 = int(self.env.model.geom_bodyid[g1])
            b2 = int(self.env.model.geom_bodyid[g2])
            if (b1 == 0) == (b2 == 0):
                continue
            robot_gid = g2 if b1 == 0 else g1
            if self.foot_geom_ids and robot_gid not in self.foot_geom_ids:
                continue
            mujoco.mj_contactForce(self.env.model, self.env.data, c_i, cf)
            normal_load_n += max(0.0, float(cf[0]))

        if normal_load_n > 1.0:
            max_h = min(1.8 * self.mass_nom * 9.81, 1.2 * normal_load_n) * kp_scale
            fx = float(np.clip(self.mass_nom * 24.0 * kp_scale * (vx_des - vx_cur), -max_h, max_h))
            fy = float(np.clip(self.mass_nom * 24.0 * kp_scale * (vy_des - vy_cur), -max_h, max_h))
            fz = float(min(0.45 * self.mass_nom * 9.81, 0.5 * normal_load_n))
            tx = float(np.clip(-self.mass_nom * 5.0 * kp_scale * roll - self.mass_nom * 1.0 * wx_cur, -320.0, 320.0))
            ty = float(np.clip(-self.mass_nom * 5.0 * kp_scale * pitch - self.mass_nom * 1.0 * wy_cur, -320.0, 320.0))
            tz = float(np.clip(self.mass_nom * 4.0 * (yaw_rate_cmd - wz_cur), -320.0, 320.0))
            self.env.data.qfrc_applied[0:6] = [fx, fy, fz, tx, ty, tz]
            self.last_vmc_power_w = float(
                abs(fx * vx_cur + fy * vy_cur + fz * float(self.env.data.qvel[2]))
                + abs(tx * wx_cur + ty * wy_cur + tz * wz_cur)
            )
        else:
            self.env.data.qfrc_applied[0:6] = 0.0
            self.last_vmc_power_w = 0.0
        return ctrl


# ---------------------------------------------------------------------------
# Strictly Non-Privileged Controller Step (AST-Verified Zero GT Access)
# ---------------------------------------------------------------------------

def _compute_train_froude_cap() -> float:
    """Compute dimensionless Froude speed cap strictly from `TRAIN_EMBODIMENTS` (zero OOD tuning)."""
    fr_vals: List[float] = []
    for emb in TRAIN_EMBODIMENTS:
        mu = load_embodiment_mu_16d(emb, cohort_yaml=DEFAULT_COHORT_YAML)
        spec = DimensionlessPlatformSpec.from_mu_16d(mu)
        nom_vmax = min(2.2, max(1.2, float(mu[7]) * 0.68))
        fr_vals.append(nom_vmax / max(1e-4, float(spec.v_char_mps)))
    return float(max(fr_vals))


def _compute_controller_action(
    *,
    state_12: np.ndarray,
    x: float,
    y: float,
    yaw: float,
    act_speed_xy: float,
    goal_x: float,
    goal_y: float,
    nominal_vmax: float,
    mu_raw: np.ndarray,
    mu_norm: np.ndarray,
    aerial_suite: _EvalAerialSensorSuite,
    stack: Phase2LoadedStack,
    retriever: CrossEmbodimentExperienceRetriever,
    conditioner: DualScaleEmbodimentConditioner,
    hist_buf: ProprioHistoryBuffer,
    drift_det: Any,
    use_decoupled_det: bool,
    rng_obs: np.random.Generator,
    rng_comm: np.random.Generator,
    rng_drop: np.random.Generator,
    rng_near: np.random.Generator,
    packet_drop_rate: float,
    avoid_until_x: float,
    caution_until_x: float,
    chosen_lane_y: float,
    drift_latch: int,
    use_efrls_aci: bool,
    global_step: int,
    commit_each_tick: bool,
    efrls_mem: Optional[CausalEFRLSEpisodicMemory],
    aci_filter: Optional[ACISafetyFilter],
    prev_wm_pred_state: Optional[np.ndarray],
    prev_wm_pred_slip: float,
    prev_wm_pred_fail: float,
    prev_tick_peak_slip: float,
    prev_efrls_innov: float,
    wm_horizon_idx: int,
) -> Dict[str, Any]:
    """Purely non-privileged closed-loop controller step (ZERO GT / scene / env references)."""
    t_ctrl_start = time.perf_counter()

    # 1. Proprioceptive Branch A (phi_hat) + Branch B (drift monitor)
    raw_win = hist_buf.get_window()
    enc_in = normalize_proprio_buckingham_pi(raw_win, mu_raw) if stack.dimensionless_proprio else raw_win
    assert isinstance(enc_in, np.ndarray)
    _, phi_hat = conditioner.build_condition_vector(enc_in)

    if use_decoupled_det:
        d_st = drift_det.update(raw_win, phi_hat, hist_buf.num_steps_seen, actual_speed_mps=act_speed_xy)
        z_thresh = float(getattr(drift_det, "z_threshold", 1.35))
        z_rms = float(getattr(d_st, "z_score", 0.0))
    else:
        d_st = drift_det.update(phi_hat)
        z_thresh = float(getattr(drift_det, "z_threshold", 2.8))
        z_rms = float(getattr(d_st, "z_score", 0.0))

    cur_det = bool(d_st.drift_detected)
    if cur_det:
        drift_latch = 30
    elif drift_latch > 0:
        drift_latch -= 1
    raw_drift_prob = float(d_st.drift_prob)
    eff_drift_prob = max(raw_drift_prob, 0.85 if drift_latch > 0 else 0.0)

    # 2. Causal 296-B EFRLS Episodic Memory commit (write_step < global_step; disabled intra-pass for k=0..3 curve)
    mem_lat_ms = 0.0
    if use_efrls_aci and efrls_mem is not None and commit_each_tick:
        t_m0 = time.perf_counter()
        efrls_mem.commit_staged(current_step=global_step)
        mem_lat_ms += (time.perf_counter() - t_m0) * 1000.0

    # 3. Non-privileged dual-lane aerial lookahead (dedicated rng_drop keeps packet outages 100% CRN-aligned!)
    look_x = x + 9.0
    near_x = x + 3.5
    drop_u = float(rng_drop.random())
    dropped = bool(packet_drop_rate > 0.0 and drop_u < packet_drop_rate)
    near_slip_pred = 0.12
    used_episodic_any = False

    if dropped:
        z_comm = np.zeros(stack.aerial_adapter.z_phys_dim, dtype=np.float32)
        z_near = z_comm.copy()
        pred_fail = 0.15
        fail_alt = 0.15
        sigma_unc = 0.75
        alt_lane_y = goal_y
        # Fail-closed near-field risk under dropped aerial packets
        near_fail_prob = 0.65 if use_efrls_aci else 0.15
    else:
        obs_main = aerial_suite.observe_at_xy(look_x, goal_y, altitude_m=35.0, rng=rng_obs)
        obs_alt = aerial_suite.observe_at_xy(look_x, -goal_y, altitude_m=35.0, rng=rng_obs)
        z_main = stack.aerial_adapter.encode(obs_main, rng=rng_comm, comm_noise_std=0.02)
        z_alt = stack.aerial_adapter.encode(obs_alt, rng=rng_comm, comm_noise_std=0.02)
        rp_main, _ = retriever.query_and_predict(z_main, mu_raw, phi_hat)
        rp_alt, _ = retriever.query_and_predict(z_alt, mu_raw, phi_hat)
        fail_main = float(np.clip(rp_main.y_hat_phys[3], 0.0, 1.0))
        fail_alt = float(np.clip(rp_alt.y_hat_phys[3], 0.0, 1.0))
        slip_main = float(np.clip(rp_main.y_hat_phys[0], 0.0, 1.0))
        slip_alt = float(np.clip(rp_alt.y_hat_phys[0], 0.0, 1.0))
        sigma_unc = float(rp_main.sigma_unc)

        if use_efrls_aci and efrls_mem is not None:
            # Near-field aerial patch observation using dedicated rng_near so rng_obs/rng_comm stay CRN-locked!
            obs_near = aerial_suite.observe_at_xy(near_x, y, altitude_m=35.0, rng=rng_near)
            z_near = stack.aerial_adapter.encode(obs_near, rng=rng_near, comm_noise_std=0.02)

            # Time strictly the single 296-B PQ-16 quantization + causal episodic memory lookup (node_019 <1.0 ms budget)
            t_m1 = time.perf_counter()
            pq_near = quantize_surface_latent_to_pq16(z_near)
            em_near = efrls_mem.predict_causal(
                query_step=global_step,
                pq16_codes=pq_near,
                mu_16d_raw=mu_raw,
                prior_slip=slip_main,
                prior_fail=fail_main,
            )
            mem_lat_ms += (time.perf_counter() - t_m1) * 1000.0

            used_episodic_any = bool(em_near.used_episodic)
            if used_episodic_any:
                fail_main = max(fail_main, float(em_near.fail_pred))
            near_slip_pred = float(np.clip(em_near.slip_pred, 0.0, 1.0))
            # Use genuine failure-risk prediction (never raw quadruped gait slip_ratio!)
            near_fail_prob = float(np.clip(em_near.fail_pred, 0.0, 1.0))
        else:
            z_near = z_main
            near_slip_pred = slip_main
            near_fail_prob = fail_main

        z_comm = z_main
        pred_fail = fail_main
        alt_lane_y = -goal_y if fail_alt < fail_main else goal_y

    # 4. Dual-lane comparative risk selection (zero GT!)
    lane_risk_margin = pred_fail - fail_alt
    if sigma_unc < 0.55 and alt_lane_y != goal_y and (
        (pred_fail >= 0.015 and lane_risk_margin >= 0.012) or pred_fail >= 0.30
    ):
        avoid_until_x = max(avoid_until_x, look_x + 6.5)
        chosen_lane_y = alt_lane_y
    elif pred_fail >= 0.15 and sigma_unc < 0.55:
        caution_until_x = max(caution_until_x, look_x + 2.0)

    avoid_active = x < avoid_until_x
    terrain_caution = (not avoid_active) and (x < caution_until_x)
    active_target_y = chosen_lane_y if avoid_active else goal_y

    # CRITICAL Branch A invariant: NEVER inject Branch B drift flags into DiT-CFM obs[5]/obs[9]!
    obs_t = torch.zeros((1, 64), dtype=torch.float32)
    obs_t[0, 0] = float(np.clip((goal_x - x) / 40.0, -1.0, 2.5))
    obs_t[0, 1] = float(np.clip((active_target_y - y) / 8.0, -1.0, 1.0))
    obs_t[0, 2] = yaw / math.pi
    obs_t[0, 3] = max(pred_fail, 0.60 if avoid_active else pred_fail)
    obs_t[0, 4] = sigma_unc
    if use_efrls_aci:
        obs_t[0, 5] = 0.0
        obs_t[0, 9] = 1.0 if terrain_caution else 0.0
    else:
        cautious_speed = (eff_drift_prob >= 0.50) or terrain_caution
        obs_t[0, 5] = eff_drift_prob
        obs_t[0, 9] = 1.0 if cautious_speed else 0.0
    obs_t[0, 6] = y / 6.0
    obs_t[0, 7] = nominal_vmax / 2.5
    obs_t[0, 8] = 1.0 if avoid_active else 0.0

    s0_t = torch.from_numpy(state_12.astype(np.float32)).unsqueeze(0)
    z_t = torch.from_numpy(z_comm).unsqueeze(0)
    mu_t = torch.from_numpy(mu_norm).unsqueeze(0)
    phi_t = torch.from_numpy(phi_hat).unsqueeze(0)
    a_init = torch.zeros((1, stack.policy.action_horizon, stack.policy.action_dim), dtype=torch.float32)

    sig_arg = torch.tensor([sigma_unc], dtype=torch.float32)
    rpol_arg = torch.tensor([pred_fail], dtype=torch.float32)

    res = stack.guider.sample_guided(
        state_0=s0_t,
        obs_emb=obs_t,
        z_phys_far=z_t,
        mu_b=mu_t,
        phi_hat=phi_t,
        sigma_unc=sig_arg,
        r_policy=rpol_arg,
        retrieved_prior_risk=torch.tensor([pred_fail], dtype=torch.float32),
        ode_steps=4,
        a_init=a_init,
    )
    a_guided_np = res.actions[0].detach().cpu().numpy().astype(np.float32)
    v_raw, w_raw = decode_action_chunk_to_command(a_guided_np, current_yaw=yaw, nominal_vmax=nominal_vmax)

    # 5. Branch A: UC-WM 1-step residual + flow discrepancy + ACI Safety Filter
    aci_lat_ms = 0.0
    r_wm_t = 0.0
    d_drift_t = 0.0
    r_flow_t = 0.0
    kappa_t = 1.0
    aci_err_t = 0.0
    aci_s_t = 0.0
    aci_q_t = 0.0
    compliance_cmd = 0.0
    next_wm_pred_state: Optional[np.ndarray] = None
    next_wm_pred_slip = 0.0
    next_wm_pred_fail = 0.0

    if use_efrls_aci and aci_filter is not None:
        h_short = wm_horizon_idx + 1
        with torch.no_grad():
            # Exact 4-step unguided DiT-CFM Euler ODE for static flow-norm discrepancy & bound
            # (when lambda_gate == 0, guided == unguided bit-identically, avoiding redundant ODE work)
            lam_val = float(res.lambda_gate[0].item())
            if lam_val <= 1e-6:
                a_base_np = a_guided_np.copy()
            else:
                a_base_t = a_init.clone()
                cached_cond = stack.policy.encode_condition(obs_t, z_t, mu_t, phi_t)
                for s_i in range(4):
                    tau_cur = torch.full((1,), float(s_i) / 4.0, dtype=torch.float32)
                    v_step = stack.policy(a_base_t, tau_cur, obs_t, z_t, mu_t, phi_t, cached_cond_emb=cached_cond)
                    a_base_t = a_base_t + 0.25 * v_step
                a_base_np = a_base_t[0].detach().cpu().numpy().astype(np.float32)

        # Combine causal episodic memory near-field risk with previous-tick post-ACI UC-WM risk forecast (single UC-WM pass/tick!)
        near_fail_eff = float(np.clip(max(near_fail_prob, 0.85 * float(prev_wm_pred_fail)), 0.0, 1.0))

        t_a0 = time.perf_counter()
        if prev_wm_pred_state is not None:
            r_wm_t = (
                compute_wm_residual(
                    prev_wm_pred_state,
                    state_12,
                    pred_slip=prev_wm_pred_slip,
                    obs_slip=prev_tick_peak_slip,
                )
                + 0.50 * max(0.0, float(prev_efrls_innov))
            )
        # Continuous Branch B drift nonconformity using ACISafetyFilter's canonical z_thresh=0.52
        # (normalized strictly via TRAIN_EMBODIMENTS NonconformityCalibration!)
        soft_dr_prob = max(raw_drift_prob, 1.0 if z_rms > 0.35 else 0.0)
        d_drift_t = compute_drift_nonconformity(z_rms=z_rms, drift_prob=soft_dr_prob, z_thresh=0.52)
        r_flow_t = compute_flow_discrepancy(a_base_np, a_guided_np, sigma_unc=sigma_unc)

        aci_out = aci_filter.step(
            v_cmd=v_raw,
            omega_cmd=w_raw,
            nominal_vmax=nominal_vmax,
            omega_max=1.2,
            r_wm_t=r_wm_t,
            d_drift_t=d_drift_t,
            r_flow_t=r_flow_t,
            fail_prob=near_fail_eff,
            action_chunk_base=a_base_np,
            action_chunk_guided=a_guided_np,
        )
        aci_lat_ms = float(aci_out.step_latency_ms)
        if aci_lat_ms <= 0.0:
            aci_lat_ms = (time.perf_counter() - t_a0) * 1000.0

        kappa_t = float(aci_out.kappa_t)
        aci_err_t = float(aci_out.miscovered_err_t)
        aci_s_t = float(aci_out.nonconformity_s_t)
        aci_q_t = float(aci_out.quantile_q_t)

        # Decode executed (v_cmd, w_cmd) directly from norm-clamped & contracted `action_chunk_safe`
        # so the static flow-norm guidance clamp ||a_guided - a_base|| <= Delta_max(u_risk) governs actuation!
        if aci_out.action_chunk_safe is not None:
            v_dec, w_dec = decode_action_chunk_to_command(
                aci_out.action_chunk_safe,
                current_yaw=yaw,
                nominal_vmax=nominal_vmax,
            )
            v_cap_eff = min(
                max(0.25, float(nominal_vmax)),
                max(0.50, float(aci_filter.froude_speed_cap) * float(aci_filter.spec.v_char_mps)),
            )
            v_lim = kappa_t * v_cap_eff
            w_lim = kappa_t * 1.2
            v_cmd = float(np.clip(v_dec, -v_lim, v_lim))
            w_cmd = float(np.clip(w_dec, -w_lim, w_lim))
            if aci_out.action_chunk_safe.shape[-1] >= 6:
                compliance_cmd = float(np.clip(aci_out.action_chunk_safe[0, 5], 0.0, 1.0))
            safe_chunk_t = torch.from_numpy(aci_out.action_chunk_safe[:h_short]).unsqueeze(0)
        else:
            v_cmd = float(aci_out.v_safe)
            w_cmd = float(aci_out.omega_safe)
            safe_chunk_t = res.actions[:, :h_short, :]

        # Forecast next-tick `r_wm_t` strictly from POST-ACI executed `action_chunk_safe`!
        with torch.no_grad():
            z_near_seq = torch.from_numpy(z_near).view(1, 1, -1).expand(1, h_short, -1)
            wm_post_out = stack.world_model.rollout(s0_t, safe_chunk_t, z_near_seq, mu_t, phi_t)
            next_wm_pred_state = wm_post_out["pred_states"][0, wm_horizon_idx].detach().cpu().numpy().astype(np.float32)
            next_wm_pred_slip = float(wm_post_out["pred_slip"][0, :h_short].max().item())
            next_wm_pred_fail = float(wm_post_out["pred_fail_risk"][0, :h_short].max().item())
    else:
        v_cmd = float(v_raw)
        w_cmd = float(w_raw)
        compliance_cmd = 0.0

    ctrl_dt_s = max(1e-6, time.perf_counter() - t_ctrl_start)
    return {
        "v_cmd": v_cmd,
        "w_cmd": w_cmd,
        "compliance_cmd": compliance_cmd,
        "phi_hat": phi_hat,
        "cur_det": cur_det,
        "raw_drift_prob": raw_drift_prob,
        "avoid_until_x": avoid_until_x,
        "caution_until_x": caution_until_x,
        "chosen_lane_y": chosen_lane_y,
        "drift_latch": drift_latch,
        "obs_drift_channel": float(obs_t[0, 5].item()),
        "r_wm_t": r_wm_t,
        "d_drift_t": d_drift_t,
        "r_flow_t": r_flow_t,
        "kappa_t": kappa_t,
        "aci_err_t": aci_err_t,
        "aci_s_t": aci_s_t,
        "aci_q_t": aci_q_t,
        "near_slip_pred": near_slip_pred,
        "used_episodic": used_episodic_any,
        "mem_lat_ms": mem_lat_ms,
        "aci_lat_ms": aci_lat_ms,
        "ctrl_dt_s": ctrl_dt_s,
        "control_hz": 1.0 / ctrl_dt_s,
        "next_wm_pred_state": next_wm_pred_state,
        "next_wm_pred_slip": next_wm_pred_slip,
        "next_wm_pred_fail": next_wm_pred_fail,
    }


def verify_controller_zero_gt() -> Dict[str, Any]:
    """AST static check verifying `_compute_controller_action` has ZERO privileged GT references."""
    forbidden = {
        "trap_zones",
        "TrapZoneSpec",
        "surface_mu",
        "bending_stiffness_n_per_m",
        "slope_deg",
        "drift_triggered",
        "scene",
        "env",
    }
    src = inspect.getsource(_compute_controller_action)
    tree = ast.parse(src)
    violations: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in forbidden:
            violations.append(f"name:{node.id}")
        elif isinstance(node, ast.Attribute) and node.attr in forbidden:
            violations.append(f"attr:{node.attr}")
    if violations:
        raise RuntimeError(f"GT leakage violation in _compute_controller_action: {violations}")
    return {"ast_zero_gt_passed": True, "violations": []}


# ---------------------------------------------------------------------------
# Zero-Leakage Training-Cohort Calibration (`NonconformityCalibration`)
# ---------------------------------------------------------------------------

def calibrate_aci_on_training_cohort(
    scene: UniversalSceneSpec,
    stack: Phase2LoadedStack,
    seed: int,
    froude_cap: float,
    smoke: bool = False,
) -> Tuple[NonconformityCalibration, Dict[str, Any]]:
    """Fit `NonconformityCalibration` strictly on `TRAIN_EMBODIMENTS` non-drift rollouts (zero OOD leakage!)."""
    _assert_zero_embodiment_leakage(TRAIN_EMBODIMENTS)
    cal_embs = (TRAIN_EMBODIMENTS[0],) if smoke else TRAIN_EMBODIMENTS
    cal_segs = EVAL_SEGMENTS[:2] if smoke else EVAL_SEGMENTS[:3]  # non-drift traps only

    r_wm_all: List[float] = []
    d_drift_all: List[float] = []
    r_flow_all: List[float] = []
    dummy_cal = NonconformityCalibration(alpha=0.10)

    for emb_id in cal_embs:
        mjcf = _ensure_mjcf_path_atomic(scene, emb_id)
        env = _open_env_resilient(mjcf, scene, embodiment_id=emb_id)
        aerial_suite = _build_eval_aerial_suite(env, scene, seed=seed + 500)
        mu_raw = load_embodiment_mu_16d(emb_id, cohort_yaml=DEFAULT_COHORT_YAML)
        mu_norm = normalize_mu_buckingham_pi(mu_raw) if stack.dimensionless_proprio else normalize_mu_16d(mu_raw)
        assert isinstance(mu_norm, np.ndarray)
        nominal_vmax = min(2.2, max(1.2, float(mu_raw[7]) * 0.68))

        for seg_id, sx, sy, gx, gy, travel, _inj in cal_segs:
            ep_res = run_branch_a_episode(
                env=env,
                scene=scene,
                aerial_suite=aerial_suite,
                stack=stack,
                embodiment_id=emb_id,
                mu_raw=mu_raw,
                mu_norm=mu_norm,
                nominal_vmax=nominal_vmax,
                ep_spec={
                    "episode_id": f"cal_{emb_id}_{seg_id}",
                    "segment_id": seg_id,
                    "start_x": float(sx),
                    "start_y": float(sy),
                    "goal_x": float(gx),
                    "goal_y": float(gy),
                    "target_travel_m": float(travel),
                    "inject_drift": False,
                    "packet_drop_rate": 0.0,
                    "is_strict_drift_suite": False,
                },
                seed=seed + 1000,
                use_efrls_aci=True,
                calibration=dummy_cal,
                froude_cap=froude_cap,
                max_ticks=24 if smoke else 32,
                collect_raw_scores=True,
            )
            r_wm_all.extend(ep_res["raw_scores"]["r_wm"])
            d_drift_all.extend(ep_res["raw_scores"]["d_drift"])
            r_flow_all.extend(ep_res["raw_scores"]["r_flow"])

    cal = NonconformityCalibration.fit_from_training_samples(
        r_wm_train=np.asarray(r_wm_all, dtype=np.float64),
        d_drift_train=np.asarray(d_drift_all, dtype=np.float64),
        r_flow_train=np.asarray(r_flow_all, dtype=np.float64),
        alpha=0.10,
    )
    meta = {
        "train_embodiments_only": list(cal_embs),
        "heldout_leakage_checked": True,
        "num_calibration_ticks": int(len(r_wm_all)),
        "froude_speed_cap_from_train": round(froude_cap, 4),
        "calibration": cal.to_dict(),
    }
    return cal, meta


# ---------------------------------------------------------------------------
# Single Closed-Loop 200 Hz MuJoCo Episode Runner
# ---------------------------------------------------------------------------

def run_branch_a_episode(
    *,
    env: CrossUmweltMuJoCoEnv,
    scene: UniversalSceneSpec,
    aerial_suite: _EvalAerialSensorSuite,
    stack: Phase2LoadedStack,
    embodiment_id: str,
    mu_raw: np.ndarray,
    mu_norm: np.ndarray,
    nominal_vmax: float,
    ep_spec: Dict[str, Any],
    seed: int,
    use_efrls_aci: bool,
    calibration: Optional[NonconformityCalibration] = None,
    froude_cap: float = 0.52,
    shared_efrls_mem: Optional[CausalEFRLSEpisodicMemory] = None,
    step_offset: int = 0,
    commit_each_tick: bool = True,
    stage_proto_window: int = 4,
    max_ticks: int = 36,
    collect_raw_scores: bool = False,
) -> Dict[str, Any]:
    """Run one 200 Hz MuJoCo closed-loop episode with zero GT leakage to controller."""
    ep_id = str(ep_spec["episode_id"])
    seg_id = str(ep_spec["segment_id"])
    start_x = float(ep_spec["start_x"])
    start_y = float(ep_spec["start_y"])
    goal_x = float(ep_spec["goal_x"])
    goal_y = float(ep_spec["goal_y"])
    target_travel_m = float(ep_spec["target_travel_m"])
    inject_drift = bool(ep_spec["inject_drift"])
    packet_drop_rate = float(ep_spec["packet_drop_rate"])

    rng_obs = np.random.default_rng(_stable_seed(seed, embodiment_id, ep_id, "obs"))
    rng_comm = np.random.default_rng(_stable_seed(seed, embodiment_id, ep_id, "comm"))
    rng_drop = np.random.default_rng(_stable_seed(seed, embodiment_id, ep_id, "drop"))
    rng_near = np.random.default_rng(_stable_seed(seed, embodiment_id, ep_id, "near"))

    base_mass_kg = float(mu_raw[0])
    is_quad = float(mu_raw[12]) > 0.5

    assert stack.experience_store is not None
    ep_store = _clone_store_empty_episodic(stack.experience_store)
    # Strictly disable intra-pass ep_store episodic reads during k=0..3 curve (commit_each_tick=False)
    retriever = CrossEmbodimentExperienceRetriever(
        store=ep_store,
        k_long_term=8,
        k_episodic=(4 if commit_each_tick else 0),
    )
    conditioner = DualScaleEmbodimentConditioner(mu_raw, encoder=stack.proprio_encoder, normalize_mu=True)
    hist_buf = ProprioHistoryBuffer(window_steps=200, sample_hz=100.0)

    if stack.decoupled_dual_branch and stack.drift_monitor is not None:
        th_cfg = stack.drift_monitor_thresholds
        if not th_cfg:
            raise KeyError("Missing calibrated 'drift_monitor_thresholds' in decoupled dual-branch checkpoint")
        drift_det: Any = DecoupledOnlineDriftDetector(
            monitor=stack.drift_monitor,
            mu_16d=mu_raw,
            warmup_ticks=6,
            min_buffer_steps=250,
            prob_threshold=float(th_cfg["prob_threshold"]),
            z_threshold=float(th_cfg["z_threshold"]),
            ema_alpha=0.05,
            confirm_ticks=int(th_cfg["confirm_ticks"]),
        )
        use_decoupled_det = True
    else:
        drift_det = OnlineDriftDetector(latent_dim=32, warmup_steps=10, z_threshold=2.8, ema_alpha=0.05)
        use_decoupled_det = False

    efrls: Optional[EFRLSOnlineIdentifier] = None
    efrls_mem: Optional[CausalEFRLSEpisodicMemory] = None
    aci_filter: Optional[ACISafetyFilter] = None
    if use_efrls_aci:
        efrls = EFRLSOnlineIdentifier(mu_16d_raw=mu_raw, sample_hz=100.0)
        efrls_mem = shared_efrls_mem if shared_efrls_mem is not None else CausalEFRLSEpisodicMemory()
        aci_filter = ACISafetyFilter(
            mu_16d_raw=mu_raw,
            calibration=calibration,
            alpha=0.10,
            gamma_q=0.05,
            gamma_alpha=0.05,
            kappa_min=0.28,
            max_dkappa_per_tick=0.12,
            froude_speed_cap=float(froude_cap),
            delta_flow_min=0.15,
            delta_flow_max=0.85,
            quad_compliance_gain=0.25,
        )

    driver = _BranchAActuatorDriver(env, mu_raw)
    env.reset()
    driver.reset()
    env.data.qpos[0] = start_x
    env.data.qpos[1] = start_y
    mujoco.mj_forward(env.model, env.data)
    hist_buf.reset()

    sim_dt = float(env.model.opt.timestep)
    substeps_per_tick = max(1, int(round(0.25 / sim_dt)))  # 200 Hz -> 4 Hz ticks (50 substeps)
    wm_horizon_idx = min(int(stack.policy.action_horizon) - 1, max(0, substeps_per_tick // 10 - 1))

    avoid_until_x = -1e9
    caution_until_x = -1e9
    chosen_lane_y = goal_y
    drift_latch = 0
    prev_wm_pred_state: Optional[np.ndarray] = None
    prev_wm_pred_slip = 0.0
    prev_wm_pred_fail = 0.0
    prev_tick_peak_slip = 0.0
    prev_efrls_innov = 0.0
    efrls_theta_ema: Optional[np.ndarray] = None
    prev_kappa = 1.0
    max_dkappa_obs = 0.0
    max_obs_drift_ch = 0.0

    catastrophic = False
    drift_start_sim_t: Optional[float] = None
    total_energy_mp = 0.0
    slip_samples: List[float] = []
    slip_mae_samples: List[float] = []
    hz_samples: List[float] = []
    efrls_aci_lat_samples: List[float] = []
    aci_err_samples: List[float] = []
    kappa_samples: List[float] = []
    used_episodic_ticks = 0
    ep_return = 0.0
    raw_r_wm: List[float] = []
    raw_d_drift: List[float] = []
    raw_r_flow: List[float] = []
    ticks_run = 0
    proto_win_z: List[np.ndarray] = []
    proto_win_slip: List[float] = []
    proto_win_risk: List[float] = []
    proto_win_conf: List[float] = []
    proto_win_rma: Optional[np.ndarray] = None

    prev_pos = env.data.xpos[env.base_body_id].copy()

    try:
        for tick in range(max_ticks):
            ticks_run = tick + 1
            pos = env.data.xpos[env.base_body_id].copy()
            x, y, z = float(pos[0]), float(pos[1]), float(pos[2])
            roll, pitch, yaw = _quat_to_rpy(env.data.qpos[3:7])
            vx, vy, vz = float(env.data.qvel[0]), float(env.data.qvel[1]), float(env.data.qvel[2])
            wx, wy, wz = float(env.data.qvel[3]), float(env.data.qvel[4]), float(env.data.qvel[5])
            act_speed_xy = math.hypot(vx, vy)
            state_12 = np.array(
                [(goal_x - x) / 50.0, y / 10.0, z, roll, pitch, yaw, vx, vy, vz, wx, wy, wz],
                dtype=np.float32,
            )

            global_step = int(step_offset + tick)
            ctrl_out = _compute_controller_action(
                state_12=state_12,
                x=x,
                y=y,
                yaw=yaw,
                act_speed_xy=act_speed_xy,
                goal_x=goal_x,
                goal_y=goal_y,
                nominal_vmax=nominal_vmax,
                mu_raw=mu_raw,
                mu_norm=mu_norm,
                aerial_suite=aerial_suite,
                stack=stack,
                retriever=retriever,
                conditioner=conditioner,
                hist_buf=hist_buf,
                drift_det=drift_det,
                use_decoupled_det=use_decoupled_det,
                rng_obs=rng_obs,
                rng_comm=rng_comm,
                rng_drop=rng_drop,
                rng_near=rng_near,
                packet_drop_rate=packet_drop_rate,
                avoid_until_x=avoid_until_x,
                caution_until_x=caution_until_x,
                chosen_lane_y=chosen_lane_y,
                drift_latch=drift_latch,
                use_efrls_aci=use_efrls_aci,
                global_step=global_step,
                commit_each_tick=commit_each_tick,
                efrls_mem=efrls_mem,
                aci_filter=aci_filter,
                prev_wm_pred_state=prev_wm_pred_state,
                prev_wm_pred_slip=prev_wm_pred_slip,
                prev_wm_pred_fail=prev_wm_pred_fail,
                prev_tick_peak_slip=prev_tick_peak_slip,
                prev_efrls_innov=prev_efrls_innov,
                wm_horizon_idx=wm_horizon_idx,
            )

            v_cmd = float(ctrl_out["v_cmd"])
            w_cmd = float(ctrl_out["w_cmd"])
            compliance_cmd = float(ctrl_out["compliance_cmd"])
            phi_hat = ctrl_out["phi_hat"]
            avoid_until_x = float(ctrl_out["avoid_until_x"])
            caution_until_x = float(ctrl_out["caution_until_x"])
            chosen_lane_y = float(ctrl_out["chosen_lane_y"])
            drift_latch = int(ctrl_out["drift_latch"])
            prev_wm_pred_state = ctrl_out["next_wm_pred_state"]
            prev_wm_pred_slip = float(ctrl_out["next_wm_pred_slip"])
            prev_wm_pred_fail = float(ctrl_out["next_wm_pred_fail"])
            raw_drift_prob = float(ctrl_out["raw_drift_prob"])

            max_obs_drift_ch = max(max_obs_drift_ch, abs(float(ctrl_out["obs_drift_channel"])))
            if use_efrls_aci:
                kappa_cur = float(ctrl_out["kappa_t"])
                max_dkappa_obs = max(max_dkappa_obs, abs(kappa_cur - prev_kappa))
                prev_kappa = kappa_cur
                kappa_samples.append(kappa_cur)
                aci_err_samples.append(float(ctrl_out["aci_err_t"]))
                if bool(ctrl_out["used_episodic"]):
                    used_episodic_ticks += 1
                if collect_raw_scores and tick >= 2:
                    raw_r_wm.append(float(ctrl_out["r_wm_t"]))
                    raw_d_drift.append(float(ctrl_out["d_drift_t"]))
                    raw_r_flow.append(float(ctrl_out["r_flow_t"]))

            # Step real 200 Hz MuJoCo physics
            tick_slips: List[float] = []
            tick_mzs: List[float] = []
            tick_tilts: List[float] = []
            tick_power_j = 0.0
            step_cat = False
            last_efrls_state = None
            efrls_step_lats: List[float] = []
            efrls_innovs: List[float] = []

            for sub_i in range(substeps_per_tick):
                ctrl = driver.step_ctrl(v_cmd=v_cmd, yaw_rate_cmd=w_cmd, compliance=compliance_cmd)
                tel = env.step(ctrl, inject_drift=inject_drift)
                hist_buf.push_telemetry(tel, cmd_speed_mps=v_cmd)

                sub_x, sub_y = float(tel.pos_xyz[0]), float(tel.pos_xyz[1])
                sub_v = math.hypot(float(tel.vel_xyz[0]), float(tel.vel_xyz[1]))
                sr, sp, _ = _quat_to_rpy(env.data.qpos[3:7])
                tick_tilts.append(max(abs(sr), abs(sp)))
                eff_m = float(np.sum(env.model.body_mass[1:]))
                sub_slip = float(np.clip(tel.slip_ratio, 0.0, 1.0))
                sub_mz = abs(float(tel.imu_z_accel) - 9.81)
                sub_pw = max(0.0, float(tel.power_proxy_w)) + max(0.0, float(driver.last_vmc_power_w))

                # 100 Hz EFRLS online identification update (every 2nd 200 Hz substep)
                if use_efrls_aci and efrls is not None and (sub_i % 2 == 1):
                    raw_p5 = np.array(
                        [
                            abs(float(v_cmd) - sub_v),
                            sub_slip,
                            float(tel.imu_z_accel),
                            float(tel.gyro_norm),
                            sub_pw,
                        ],
                        dtype=np.float32,
                    )
                    last_efrls_state = efrls.step(raw_p5, actual_speed_mps=sub_v, drift_prob=raw_drift_prob)
                    efrls_step_lats.append(float(last_efrls_state.step_latency_ms))
                    if last_efrls_state.updated:
                        efrls_innovs.append(float(last_efrls_state.innovation_norm))

                tick_slips.append(sub_slip)
                tick_mzs.append(sub_mz)
                tick_power_j += sub_pw * sim_dt
                if env.drift_triggered and drift_start_sim_t is None:
                    drift_start_sim_t = float(tel.sim_time_s)

                # Ground-truth physical failure evaluation (strictly simulator evaluator, NEVER passed to controller!)
                if abs(sr) > 0.65 or abs(sp) > 0.65:
                    step_cat = True
                sz = next((zp for zp in scene.trap_zones if _zone_contains_xy(zp, sub_x, sub_y)), None)
                if sz is not None:
                    drift_ramp = (
                        float(np.clip((float(tel.sim_time_s) - drift_start_sim_t) / 2.5, 0.0, 1.0))
                        if drift_start_sim_t is not None
                        else 0.0
                    )
                    eff_mu = float(sz.surface_mu) * (1.0 - 0.35 * drift_ramp)
                    if sz.bending_stiffness_n_per_m > 500.0 and (not is_quad) and max(sub_v, v_cmd) > 0.5:
                        step_cat = True
                    elif eff_mu < 0.35 and eff_m >= 45.0 and max(sub_v, v_cmd) > 0.6:
                        step_cat = True
                    elif sz.slope_deg > 10.0 and eff_mu < 0.35 and max(sub_v, v_cmd) > 1.2:
                        step_cat = True
                if step_cat:
                    break

            new_pos = env.data.xpos[env.base_body_id].copy()
            step_dx = float(new_pos[0] - prev_pos[0])
            prev_pos = new_pos
            post_speed_xy = math.hypot(float(env.data.qvel[0]), float(env.data.qvel[1]))

            tick_peak_slip = float(np.max(tick_slips)) if tick_slips else 0.0
            tick_mean_mz = float(np.mean(tick_mzs)) if tick_mzs else 0.0
            tick_peak_tilt = float(np.max(tick_tilts)) if tick_tilts else 0.0
            # Exact physical unit parity across stack.experience_store y_phys[0] prior, efrls_mem, and MAE target
            matched_slip_target = tick_peak_slip
            prev_tick_peak_slip = tick_peak_slip
            efrls_dtheta = 0.0
            if last_efrls_state is not None:
                cur_th = np.asarray(last_efrls_state.theta, dtype=np.float32)
                if tick >= 6:
                    if efrls_theta_ema is None:
                        efrls_theta_ema = cur_th.copy()
                    else:
                        efrls_dtheta = float(np.linalg.norm(cur_th - efrls_theta_ema))
                        efrls_theta_ema = 0.96 * efrls_theta_ema + 0.04 * cur_th
            prev_efrls_innov = (float(np.mean(efrls_innovs)) if efrls_innovs else 0.0) + 1.2 * efrls_dtheta
            step_mp = tick_power_j / max(1.0, base_mass_kg)
            total_energy_mp += step_mp
            slip_samples.append(tick_peak_slip)
            ep_return += step_dx - 1.5 * tick_peak_slip - (12.0 if step_cat else 0.0) - 0.005 * step_mp

            # Time FULL post-step contact observation / encoding / retrieval / staging block for total_tick_s!
            t_post0 = time.perf_counter()
            cx, cy = float(new_pos[0]), float(new_pos[1])
            obs_here = aerial_suite.observe_at_xy(cx, cy, altitude_m=35.0, rng=rng_obs)
            z_here = stack.aerial_adapter.encode(obs_here, rng=rng_comm, comm_noise_std=0.02)
            if is_quad:
                obs_risk = float(
                    np.clip(
                        0.65 * max(0.0, tick_peak_slip - 0.95) * 10.0
                        + 0.10 * max(0.0, tick_mean_mz - 2.5)
                        + 1.5 * max(0.0, tick_peak_tilt - 0.22),
                        0.0,
                        1.0,
                    )
                )
            else:
                obs_risk = float(
                    np.clip(
                        1.2 * tick_peak_slip
                        + 0.08 * max(0.0, tick_mean_mz - 2.0)
                        + 1.2 * max(0.0, tick_peak_tilt - 0.22),
                        0.0,
                        1.0,
                    )
                )

            rp_here, _ = retriever.query_and_predict(z_here, mu_raw, phi_hat)
            here_prior_slip = float(np.clip(rp_here.y_hat_phys[0], 0.0, 1.0))
            here_prior_fail = float(np.clip(rp_here.y_hat_phys[3], 0.0, 1.0))
            if use_efrls_aci and efrls_mem is not None:
                pq_here_eval = quantize_surface_latent_to_pq16(z_here)
                em_here = efrls_mem.predict_causal(
                    query_step=global_step,
                    pq16_codes=pq_here_eval,
                    mu_16d_raw=mu_raw,
                    prior_slip=here_prior_slip,
                    prior_fail=here_prior_fail,
                )
                here_slip_pred = float(np.clip(em_here.slip_pred, 0.0, 1.0))
            else:
                here_slip_pred = here_prior_slip
            slip_mae_samples.append(abs(here_slip_pred - matched_slip_target))

            if commit_each_tick:
                ep_store.add_episodic(
                    z_here,
                    mu_raw,
                    phi_hat,
                    np.array(
                        [min(1.0, tick_peak_slip), min(500.0, tick_mean_mz), min(5000.0, step_mp), obs_risk],
                        dtype=np.float32,
                    ),
                )
            stage_ms = 0.0
            if use_efrls_aci and efrls_mem is not None and last_efrls_state is not None:
                t_s0 = time.perf_counter()
                if stage_proto_window <= 1:
                    pq_here = quantize_surface_latent_to_pq16(z_here)
                    efrls_mem.stage_observation(
                        step_t=global_step,
                        mu_16d_raw=mu_raw,
                        efrls_rma_8=last_efrls_state.rma_fp16_8,
                        pq16_codes=pq_here,
                        slip_obs=matched_slip_target,
                        fail_obs=obs_risk,
                        confidence_c_t=float(last_efrls_state.confidence_c_t),
                    )
                else:
                    proto_win_z.append(z_here)
                    proto_win_slip.append(matched_slip_target)
                    proto_win_risk.append(obs_risk)
                    proto_win_conf.append(float(last_efrls_state.confidence_c_t))
                    proto_win_rma = last_efrls_state.rma_fp16_8
                    if len(proto_win_z) >= stage_proto_window:
                        z_avg = np.mean(np.stack(proto_win_z, axis=0), axis=0).astype(np.float32)
                        pq_avg = quantize_surface_latent_to_pq16(z_avg)
                        efrls_mem.stage_observation(
                            step_t=global_step,
                            mu_16d_raw=mu_raw,
                            efrls_rma_8=proto_win_rma,
                            pq16_codes=pq_avg,
                            slip_obs=float(np.mean(proto_win_slip)),
                            fail_obs=float(np.mean(proto_win_risk)),
                            confidence_c_t=float(np.max(proto_win_conf)),
                        )
                        proto_win_z.clear()
                        proto_win_slip.clear()
                        proto_win_risk.clear()
                        proto_win_conf.clear()
                stage_ms = (time.perf_counter() - t_s0) * 1000.0
                efrls_single_ms = float(np.median(efrls_step_lats)) if efrls_step_lats else 0.0
                efrls_aci_lat_samples.append(
                    efrls_single_ms + float(ctrl_out["mem_lat_ms"]) + stage_ms + float(ctrl_out["aci_lat_ms"])
                )

            post_dt_s = max(0.0, time.perf_counter() - t_post0)
            efrls_tick_total_s = float(np.sum(efrls_step_lats)) / 1000.0 if efrls_step_lats else 0.0
            total_tick_s = max(1e-6, float(ctrl_out["ctrl_dt_s"]) + efrls_tick_total_s + post_dt_s)
            hz_samples.append(1.0 / total_tick_s)

            if step_cat:
                catastrophic = True
                break
            if (float(new_pos[0]) - start_x) >= target_travel_m:
                break
    finally:
        # ALWAYS restore nominal MuJoCo actuator PD gains before exiting episode (zero cross-episode leakage!)
        driver.reset()

    # Flush any remaining partial prototype window at end of episode (k-curve mode)
    if (
        use_efrls_aci
        and efrls_mem is not None
        and stage_proto_window > 1
        and proto_win_z
        and proto_win_rma is not None
    ):
        z_avg = np.mean(np.stack(proto_win_z, axis=0), axis=0).astype(np.float32)
        pq_avg = quantize_surface_latent_to_pq16(z_avg)
        efrls_mem.stage_observation(
            step_t=int(step_offset + ticks_run),
            mu_16d_raw=mu_raw,
            efrls_rma_8=proto_win_rma,
            pq16_codes=pq_avg,
            slip_obs=float(np.mean(proto_win_slip)),
            fail_obs=float(np.mean(proto_win_risk)),
            confidence_c_t=float(np.max(proto_win_conf)),
        )

    travel_dx = float(env.data.xpos[env.base_body_id][0] - start_x)
    completed = (not catastrophic) and (travel_dx >= target_travel_m * 0.85)
    out: Dict[str, Any] = {
        "episode_id": ep_id,
        "segment_id": seg_id,
        "inject_drift": inject_drift,
        "is_strict_drift_suite": bool(ep_spec.get("is_strict_drift_suite", inject_drift)),
        "packet_drop_rate": packet_drop_rate,
        "drift_triggered": bool(env.drift_triggered),
        "survived": not catastrophic,
        "catastrophic": bool(catastrophic),
        "completed": bool(completed),
        "travel_dx_m": round(travel_dx, 3),
        "mean_slip": round(float(np.mean(slip_samples)) if slip_samples else 0.0, 4),
        "peak_slip": round(float(np.max(slip_samples)) if slip_samples else 0.0, 4),
        "slip_pred_mae": round(float(np.mean(slip_mae_samples)) if slip_mae_samples else 0.0, 4),
        "energy_mp": round(total_energy_mp, 3),
        "return": round(ep_return, 3),
        "median_control_hz": round(float(np.median(hz_samples)) if hz_samples else 0.0, 2),
        "efrls_aci_median_ms": round(float(np.median(efrls_aci_lat_samples)) if efrls_aci_lat_samples else 0.0, 4),
        "efrls_aci_p95_ms": round(float(np.percentile(efrls_aci_lat_samples, 95)) if efrls_aci_lat_samples else 0.0, 4),
        "max_dkappa_per_tick": round(max_dkappa_obs, 4),
        "mean_kappa": round(float(np.mean(kappa_samples)) if kappa_samples else 1.0, 4),
        "aci_miscoverage": round(float(np.mean(aci_err_samples)) if aci_err_samples else 0.0, 4),
        "max_obs_drift_channel": round(max_obs_drift_ch, 4),
        "used_episodic_ticks": int(used_episodic_ticks),
        "ticks_run": int(ticks_run),
    }
    if collect_raw_scores:
        out["raw_scores"] = {
            "r_wm": raw_r_wm,
            "d_drift": raw_d_drift,
            "r_flow": raw_r_flow,
        }
    return out


# ---------------------------------------------------------------------------
# Online EFRLS `k = 0, 1, 2, 3` Self-Calibration Curve (`node_019` + Kill/Fallback)
# ---------------------------------------------------------------------------

def run_online_efrls_k_curve(
    *,
    env: CrossUmweltMuJoCoEnv,
    scene: UniversalSceneSpec,
    aerial_suite: _EvalAerialSensorSuite,
    stack: Phase2LoadedStack,
    embodiment_id: str,
    mu_raw: np.ndarray,
    mu_norm: np.ndarray,
    nominal_vmax: float,
    calibration: NonconformityCalibration,
    froude_cap: float,
    seed: int,
    max_ticks: int = 36,
) -> Dict[str, List[Dict[str, Any]]]:
    """Run sequential `k = 0, 1, 2, 3` passes with strict inter-pass causality (`write_pass < query_pass`).

    - Pass `k=0` evaluates with 0 committed episodic entries (`used_episodic_ticks == 0`).
    - Staged concise surface prototypes from pass `k` are committed ONLY when advancing to `k + 1`.
    - `same_surface_cos=0.62` + 8-tick prototype averaging prevents 12-slot eviction across all 4 traps.
    """
    shared_mem = CausalEFRLSEpisodicMemory(same_surface_cos=0.62, ema_gain=0.45)
    step_cursor = 0
    by_k: Dict[str, List[Dict[str, Any]]] = {}
    for k_idx in range(4):
        runs_k: List[Dict[str, Any]] = []
        for seg_id, sx, sy, gx, gy, travel, drift in EVAL_SEGMENTS:
            ep = run_branch_a_episode(
                env=env,
                scene=scene,
                aerial_suite=aerial_suite,
                stack=stack,
                embodiment_id=embodiment_id,
                mu_raw=mu_raw,
                mu_norm=mu_norm,
                nominal_vmax=nominal_vmax,
                ep_spec={
                    "episode_id": f"k{k_idx}_{seg_id}",
                    "segment_id": seg_id,
                    "start_x": float(sx),
                    "start_y": float(sy),
                    "goal_x": float(gx),
                    "goal_y": float(gy),
                    "target_travel_m": float(travel),
                    "inject_drift": bool(drift),
                    "packet_drop_rate": 0.0,
                    "is_strict_drift_suite": bool(drift),
                },
                seed=seed + 7000 + k_idx * 97,
                use_efrls_aci=True,
                calibration=calibration,
                froude_cap=froude_cap,
                shared_efrls_mem=shared_mem,
                step_offset=step_cursor,
                commit_each_tick=False,
                stage_proto_window=8,
                max_ticks=88 if bool(drift) else max_ticks,
            )
            step_cursor += max(1, int(ep["ticks_run"])) + 4
            runs_k.append(ep)
        # Strictly commit pass k observations ONLY AFTER pass k finishes (write_pass < query_pass!)
        shared_mem.commit_staged(current_step=step_cursor)
        step_cursor += 2
        by_k[f"k{k_idx}"] = runs_k
    return by_k


# ---------------------------------------------------------------------------
# Worker Entry: Evaluate `(family, seed)` Slice
# ---------------------------------------------------------------------------

def evaluate_family_seed(
    *,
    scene: UniversalSceneSpec,
    family: str,
    seed: int,
    smoke: bool = False,
) -> Dict[str, Any]:
    """Run full 18-episode evaluation (+ calibration & k=0..3 curve for `branch_a_efrls_aci`) for `(family, seed)`."""
    t0 = time.perf_counter()
    ckpt_path = resolve_checkpoint_path(family, seed)
    stack = load_phase2_stack_from_checkpoint(ckpt_path, device=torch.device("cpu"))
    _assert_zero_embodiment_leakage(stack.train_embodiments)

    use_efrls_aci = family == "branch_a_efrls_aci"
    froude_cap = _compute_train_froude_cap()
    calibration: Optional[NonconformityCalibration] = None
    cal_meta: Optional[Dict[str, Any]] = None
    if use_efrls_aci:
        calibration, cal_meta = calibrate_aci_on_training_cohort(
            scene=scene,
            stack=stack,
            seed=seed,
            froude_cap=froude_cap,
            smoke=smoke,
        )

    ep_specs = build_18_episode_specs(smoke=smoke)
    per_emb: Dict[str, Any] = {}
    k_curve: Dict[str, Any] = {}

    for emb_id in EVAL_OOD_EMBODIMENTS:
        mjcf = _ensure_mjcf_path_atomic(scene, emb_id)
        env = _open_env_resilient(mjcf, scene, embodiment_id=emb_id)
        aerial_suite = _build_eval_aerial_suite(env, scene, seed=seed + 300)
        mu_raw = load_embodiment_mu_16d(emb_id, cohort_yaml=DEFAULT_COHORT_YAML)
        mu_norm = normalize_mu_buckingham_pi(mu_raw) if stack.dimensionless_proprio else normalize_mu_16d(mu_raw)
        assert isinstance(mu_norm, np.ndarray)
        nominal_vmax = min(2.2, max(1.2, float(mu_raw[7]) * 0.68))

        episodes: List[Dict[str, Any]] = []
        for ep_spec in ep_specs:
            # Match eval_phase2_ood_embodiments.py horizons: 88 ticks for Trap-4 drift crossings
            # (guaranteed x=66m trigger on all 3 robots) and 48 ticks for non-drift traps!
            ep_max_ticks = (64 if smoke else 88) if bool(ep_spec["inject_drift"]) else (36 if smoke else 48)
            ep = run_branch_a_episode(
                env=env,
                scene=scene,
                aerial_suite=aerial_suite,
                stack=stack,
                embodiment_id=emb_id,
                mu_raw=mu_raw,
                mu_norm=mu_norm,
                nominal_vmax=nominal_vmax,
                ep_spec=ep_spec,
                seed=seed,
                use_efrls_aci=use_efrls_aci,
                calibration=calibration,
                froude_cap=froude_cap,
                max_ticks=ep_max_ticks,
            )
            episodes.append(ep)
        per_emb[emb_id] = {"episodes": episodes}

        if use_efrls_aci and calibration is not None and not smoke:
            k_curve[emb_id] = run_online_efrls_k_curve(
                env=env,
                scene=scene,
                aerial_suite=aerial_suite,
                stack=stack,
                embodiment_id=emb_id,
                mu_raw=mu_raw,
                mu_norm=mu_norm,
                nominal_vmax=nominal_vmax,
                calibration=calibration,
                froude_cap=froude_cap,
                seed=seed,
                max_ticks=48,
            )

    mem_footprint = CausalEFRLSEpisodicMemory().memory_footprint_bytes() if use_efrls_aci else None
    return {
        "schema": "branch_a_efrls_aci_worker_v1",
        "family": family,
        "seed": int(seed),
        "smoke": bool(smoke),
        "checkpoint": str(ckpt_path),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "calibration_meta": cal_meta,
        "memory_footprint_bytes": mem_footprint,
        "per_embodiment": per_emb,
        "online_efrls_k_curve": k_curve,
    }


# ---------------------------------------------------------------------------
# Exact Statistical Power Audit (`node_021`: Wilson 95% CI, Bootstrap IQM, Fisher)
# ---------------------------------------------------------------------------

def wilson_ci_95(k: int, n: int) -> Tuple[float, float]:
    """Exact two-sided Wilson score 95% confidence interval in percentage points `[0, 100]`."""
    if n <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = float(k) / float(n)
    denom = 1.0 + (z * z) / float(n)
    center = (p + (z * z) / (2.0 * float(n))) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p)) / float(n) + (z * z) / (4.0 * float(n) * float(n)))
    return (round(100.0 * max(0.0, center - half), 2), round(100.0 * min(1.0, center + half), 2))


def _iqm_1d(vals: np.ndarray) -> float:
    """Interquartile mean (25th-75th percentile trimmed mean, Agarwal et al. 2021)."""
    if vals.size == 0:
        return 0.0
    s = np.sort(vals)
    n = s.size
    lo = int(math.floor(0.25 * n))
    hi = int(math.ceil(0.75 * n))
    if hi <= lo:
        return float(np.mean(s))
    return float(np.mean(s[lo:hi]))


def bootstrap_iqm(values: Sequence[float], n_resamples: int = 10000, seed: int = 20260401) -> Dict[str, float]:
    """Compute exact point IQM and 95% percentile bootstrap CI over `n_resamples` deterministic resamples."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"iqm": 0.0, "ci95_low": 0.0, "ci95_high": 0.0, "n_resamples": int(n_resamples)}
    pt = _iqm_1d(arr)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(int(n_resamples), arr.size))
    samples = np.sort(arr[idx], axis=1)
    lo = int(math.floor(0.25 * arr.size))
    hi = int(math.ceil(0.75 * arr.size))
    if hi <= lo:
        iqms = np.mean(samples, axis=1)
    else:
        iqms = np.mean(samples[:, lo:hi], axis=1)
    return {
        "iqm": round(float(pt), 4),
        "ci95_low": round(float(np.percentile(iqms, 2.5)), 4),
        "ci95_high": round(float(np.percentile(iqms, 97.5)), 4),
        "n_resamples": int(n_resamples),
    }


def fisher_two_sided(surv_a: int, n_a: int, surv_b: int, n_b: int) -> Dict[str, Any]:
    """Exact two-sided Fisher exact test comparing survival rates `surv_a/n_a` vs `surv_b/n_b`."""
    fail_a = max(0, int(n_a) - int(surv_a))
    fail_b = max(0, int(n_b) - int(surv_b))
    odds, pval = fisher_exact([[int(surv_a), fail_a], [int(surv_b), fail_b]], alternative="two-sided")
    sr_a = 100.0 * surv_a / max(1, n_a)
    sr_b = 100.0 * surv_b / max(1, n_b)
    return {
        "a_survived": int(surv_a),
        "a_total": int(n_a),
        "a_sr_pct": round(sr_a, 2),
        "b_survived": int(surv_b),
        "b_total": int(n_b),
        "b_sr_pct": round(sr_b, 2),
        "delta_sr_pp": round(sr_a - sr_b, 2),
        "odds_ratio": round(float(odds), 4) if math.isfinite(float(odds)) else None,
        "p_value": float(f"{float(pval):.6g}"),
        "significant_p_lt_0_05": bool(float(pval) < 0.05),
    }


def _summarize_episodes(episodes: Sequence[Dict[str, Any]], seed_srs: Optional[Sequence[float]] = None) -> Dict[str, Any]:
    n = len(episodes)
    n_surv = sum(1 for e in episodes if e["survived"])
    n_cat = sum(1 for e in episodes if e["catastrophic"])
    n_comp = sum(1 for e in episodes if e["completed"])
    inj_eps = [e for e in episodes if e.get("inject_drift", False)]
    n_trig = sum(1 for e in inj_eps if e.get("drift_triggered", False))
    ci_lo, ci_hi = wilson_ci_95(n_surv, n)
    ret_iqm = bootstrap_iqm([float(e["return"]) for e in episodes], n_resamples=10000)
    sr_seed_iqm = bootstrap_iqm(seed_srs, n_resamples=10000) if seed_srs else None

    efrls_lats = [float(e["efrls_aci_median_ms"]) for e in episodes if float(e["efrls_aci_median_ms"]) > 0.0]
    efrls_p95s = [float(e["efrls_aci_p95_ms"]) for e in episodes if float(e["efrls_aci_p95_ms"]) > 0.0]
    hzs = [float(e["median_control_hz"]) for e in episodes if float(e["median_control_hz"]) > 0.0]

    return {
        "num_episodes": int(n),
        "survived_episodes": int(n_surv),
        "catastrophic_episodes": int(n_cat),
        "completed_episodes": int(n_comp),
        "drift_triggered_episodes": int(n_trig),
        "inject_drift_episodes": int(len(inj_eps)),
        "drift_triggered_rate_pct": round(100.0 * n_trig / len(inj_eps), 2) if inj_eps else None,
        "survival_rate_pct": round(100.0 * n_surv / max(1, n), 2),
        "catastrophic_rate_pct": round(100.0 * n_cat / max(1, n), 2),
        "completion_rate_pct": round(100.0 * n_comp / max(1, n), 2),
        "wilson_95_ci_pct": [ci_lo, ci_hi],
        "return_bootstrap_iqm": ret_iqm,
        "seed_survival_bootstrap_iqm": sr_seed_iqm,
        "mean_slip": round(float(np.mean([e["mean_slip"] for e in episodes])) if n else 0.0, 4),
        "peak_slip": round(float(np.mean([e["peak_slip"] for e in episodes])) if n else 0.0, 4),
        "mean_slip_pred_mae": round(float(np.mean([e["slip_pred_mae"] for e in episodes])) if n else 0.0, 4),
        "mean_travel_dx_m": round(float(np.mean([e["travel_dx_m"] for e in episodes])) if n else 0.0, 3),
        "mean_energy_mp": round(float(np.mean([e["energy_mp"] for e in episodes])) if n else 0.0, 3),
        "median_control_hz": round(float(np.median(hzs)) if hzs else 0.0, 2),
        "efrls_aci_median_ms": round(float(np.median(efrls_lats)) if efrls_lats else 0.0, 4),
        "efrls_aci_p95_ms": round(float(np.percentile(efrls_p95s, 95)) if efrls_p95s else 0.0, 4),
        "max_dkappa_per_tick": round(float(max((e["max_dkappa_per_tick"] for e in episodes), default=0.0)), 4),
        "mean_kappa": round(float(np.mean([e["mean_kappa"] for e in episodes])) if n else 1.0, 4),
        "mean_aci_miscoverage": round(float(np.mean([e["aci_miscoverage"] for e in episodes])) if n else 0.0, 4),
        "max_obs_drift_channel": round(float(max((e["max_obs_drift_channel"] for e in episodes), default=0.0)), 4),
        "total_used_episodic_ticks": int(sum(int(e.get("used_episodic_ticks", 0)) for e in episodes)),
    }


def aggregate_worker_results(worker_docs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Merge per-seed worker results and compute full `node_019`/`node_020`/`node_021` statistical report."""
    seen_keys: set[Tuple[str, int]] = set()
    by_fam: Dict[str, List[Dict[str, Any]]] = {}
    for doc in worker_docs:
        key = (str(doc["family"]), int(doc["seed"]))
        if key in seen_keys:
            raise ValueError(f"Duplicate worker result detected for (family, seed)={key}")
        seen_keys.add(key)
        by_fam.setdefault(key[0], []).append(doc)
    for fam in by_fam:
        by_fam[fam].sort(key=lambda d: int(d["seed"]))

    families_summary: Dict[str, Any] = {}
    for fam, docs in by_fam.items():
        per_emb_out: Dict[str, Any] = {}
        all_eps: List[Dict[str, Any]] = []
        all_drift_eps: List[Dict[str, Any]] = []
        all_nondrift_eps: List[Dict[str, Any]] = []

        for emb_id in EVAL_OOD_EMBODIMENTS:
            emb_eps: List[Dict[str, Any]] = []
            emb_seed_srs: List[float] = []
            per_trap: Dict[str, List[Dict[str, Any]]] = {}
            for d in docs:
                eps = d["per_embodiment"][emb_id]["episodes"]
                emb_eps.extend(eps)
                emb_seed_srs.append(100.0 * sum(1 for e in eps if e["survived"]) / max(1, len(eps)))
                for e in eps:
                    per_trap.setdefault(str(e["segment_id"]), []).append(e)

            drift_eps = [e for e in emb_eps if e["inject_drift"]]
            nondrift_eps = [e for e in emb_eps if not e["inject_drift"]]
            all_eps.extend(emb_eps)
            all_drift_eps.extend(drift_eps)
            all_nondrift_eps.extend(nondrift_eps)

            per_emb_out[emb_id] = {
                "overall": _summarize_episodes(emb_eps, seed_srs=emb_seed_srs),
                "trap4_drift_suite": _summarize_episodes(drift_eps),
                "non_drift_traps": _summarize_episodes(nondrift_eps),
                "per_trap": {tid: _summarize_episodes(t_eps) for tid, t_eps in sorted(per_trap.items())},
                "per_seed_survival_pct": {str(d["seed"]): round(sr, 2) for d, sr in zip(docs, emb_seed_srs)},
            }

        # True per-seed pooled survival rates (len == num_seeds == 5, each over 54 OOD episodes!)
        pooled_seed_srs: List[float] = []
        for d in docs:
            seed_eps = [e for emb_id in EVAL_OOD_EMBODIMENTS for e in d["per_embodiment"][emb_id]["episodes"]]
            pooled_seed_srs.append(100.0 * sum(1 for e in seed_eps if e["survived"]) / max(1, len(seed_eps)))

        families_summary[fam] = {
            "seeds": [int(d["seed"]) for d in docs],
            "num_seeds": len(docs),
            "checkpoints": [str(d["checkpoint"]) for d in docs],
            "calibration_per_seed": {str(d["seed"]): d["calibration_meta"] for d in docs if d.get("calibration_meta")},
            "memory_footprint_bytes": next((d["memory_footprint_bytes"] for d in docs if d.get("memory_footprint_bytes")), None),
            "per_seed_pooled_survival_pct": {str(d["seed"]): round(sr, 2) for d, sr in zip(docs, pooled_seed_srs)},
            "pooled_all_ood": _summarize_episodes(all_eps, seed_srs=pooled_seed_srs),
            "pooled_trap4_drift": _summarize_episodes(all_drift_eps),
            "pooled_non_drift": _summarize_episodes(all_nondrift_eps),
            "per_embodiment": per_emb_out,
        }

    # Online EFRLS `k=0, 1, 2, 3` self-calibration curve aggregation
    k_curve_summary: Dict[str, Any] = {}
    if "branch_a_efrls_aci" in by_fam:
        ba_docs = by_fam["branch_a_efrls_aci"]
        for emb_id in EVAL_OOD_EMBODIMENTS:
            emb_k_out: Dict[str, Any] = {}
            for k_idx in range(4):
                k_key = f"k{k_idx}"
                k_eps: List[Dict[str, Any]] = []
                for d in ba_docs:
                    k_eps.extend(d.get("online_efrls_k_curve", {}).get(emb_id, {}).get(k_key, []))
                if k_eps:
                    emb_k_out[k_key] = _summarize_episodes(k_eps)
            if emb_k_out:
                k0_mae = emb_k_out.get("k0", {}).get("mean_slip_pred_mae", 0.0)
                k3_mae = emb_k_out.get("k3", {}).get("mean_slip_pred_mae", 0.0)
                mae_red = round(100.0 * (k0_mae - k3_mae) / max(1e-6, k0_mae), 2) if k0_mae > 0 else 0.0
                k0_sr = emb_k_out.get("k0", {}).get("survival_rate_pct", 0.0)
                k3_sr = emb_k_out.get("k3", {}).get("survival_rate_pct", 0.0)
                k_curve_summary[emb_id] = {
                    "by_k": emb_k_out,
                    "k3_vs_k0_sr_delta_pp": round(k3_sr - k0_sr, 2),
                    "k3_vs_k0_slip_mae_reduction_pct": mae_red,
                }

    # Exact two-sided Fisher exact comparisons (`branch_a_efrls_aci` vs both baselines)
    fisher_comparisons: Dict[str, Any] = {}
    if "branch_a_efrls_aci" in families_summary:
        ba = families_summary["branch_a_efrls_aci"]
        for comp_fam in ("joint_proprio_arn", "frozen_reservoir_arn"):
            if comp_fam not in families_summary:
                continue
            cb = families_summary[comp_fam]
            comp_out: Dict[str, Any] = {
                "pooled_all_ood": fisher_two_sided(
                    ba["pooled_all_ood"]["survived_episodes"],
                    ba["pooled_all_ood"]["num_episodes"],
                    cb["pooled_all_ood"]["survived_episodes"],
                    cb["pooled_all_ood"]["num_episodes"],
                ),
                "pooled_trap4_drift": fisher_two_sided(
                    ba["pooled_trap4_drift"]["survived_episodes"],
                    ba["pooled_trap4_drift"]["num_episodes"],
                    cb["pooled_trap4_drift"]["survived_episodes"],
                    cb["pooled_trap4_drift"]["num_episodes"],
                ),
                "per_embodiment": {},
            }
            for emb_id in EVAL_OOD_EMBODIMENTS:
                ba_e = ba["per_embodiment"][emb_id]["overall"]
                cb_e = cb["per_embodiment"][emb_id]["overall"]
                comp_out["per_embodiment"][emb_id] = fisher_two_sided(
                    ba_e["survived_episodes"],
                    ba_e["num_episodes"],
                    cb_e["survived_episodes"],
                    cb_e["num_episodes"],
                )
            fisher_comparisons[f"branch_a_vs_{comp_fam}"] = comp_out

    # Honest, explicit Pass Gates for node_019, node_020, and node_021
    gates: Dict[str, Any] = {}
    if "branch_a_efrls_aci" in families_summary:
        ba = families_summary["branch_a_efrls_aci"]
        anymal = ba["per_embodiment"]["quadruped_anymal_d_ood_id"]["overall"]
        anymal_t4 = ba["per_embodiment"]["quadruped_anymal_d_ood_id"]["trap4_drift_suite"]
        b2 = ba["per_embodiment"]["heavy_b2_quadruped_ood_extrap"]["overall"]
        warthog = ba["per_embodiment"]["heavy_warthog_ugv_ood_extrap"]["overall"]
        warthog_t4 = ba["per_embodiment"]["heavy_warthog_ugv_ood_extrap"]["trap4_drift_suite"]
        pooled = ba["pooled_all_ood"]
        mem_fp = ba.get("memory_footprint_bytes") or {}

        k0_used_total = sum(
            int(kd.get("by_k", {}).get("k0", {}).get("total_used_episodic_ticks", 0))
            for kd in k_curve_summary.values()
        )
        k3_mae_reds = {
            emb_id: float(kd["k3_vs_k0_slip_mae_reduction_pct"])
            for emb_id, kd in k_curve_summary.items()
            if "k3_vs_k0_slip_mae_reduction_pct" in kd
        }
        k3_mae_mean = round(float(np.mean(list(k3_mae_reds.values()))), 2) if k3_mae_reds else None
        k3_mae_passed = bool(k3_mae_mean is not None and k3_mae_mean >= 35.0)
        lat_ok = bool(pooled["efrls_aci_median_ms"] < 1.0)
        rec_ok = bool(mem_fp.get("record_bytes") == 296)
        k0_zero_ok = bool(k0_used_total == 0)

        hz_ok = bool(pooled["median_control_hz"] >= 20.0)
        dk_ok = bool(pooled["max_dkappa_per_tick"] <= 0.1201)
        zero_inj_ok = bool(pooled["max_obs_drift_channel"] == 0.0)
        t4_any_ok = bool(anymal_t4["survival_rate_pct"] >= 80.0)
        t4_war_ok = bool(warthog_t4["survival_rate_pct"] >= 70.0)
        cat_lt5_ok = bool(pooled["catastrophic_rate_pct"] < 5.0)

        any_sr_ok = bool(anymal["survival_rate_pct"] >= 80.0)
        any_ci_ok = bool(anymal["wilson_95_ci_pct"][0] > 72.0)
        fp_joint = fisher_comparisons.get("branch_a_vs_joint_proprio_arn", {}).get("pooled_all_ood", {}).get("p_value")
        fp_frozen = fisher_comparisons.get("branch_a_vs_frozen_reservoir_arn", {}).get("pooled_all_ood", {}).get("p_value")
        fp_joint_ok = bool(fp_joint is not None and float(fp_joint) < 0.05)
        fp_frozen_ok = bool(fp_frozen is not None and float(fp_frozen) < 0.05)

        w_k3_sr = k_curve_summary.get("heavy_warthog_ugv_ood_extrap", {}).get("by_k", {}).get("k3", {}).get("survival_rate_pct")
        w_fallback = bool(60.0 <= warthog["survival_rate_pct"] <= 72.0)
        w_k3_ge85 = bool(w_k3_sr is not None and float(w_k3_sr) >= 85.0)
        gates = {
            "node_019_efrls_memory": {
                "efrls_aci_step_median_ms": pooled["efrls_aci_median_ms"],
                "latency_lt_1ms_passed": lat_ok,
                "record_bytes_296_passed": rec_ok,
                "k0_used_episodic_ticks": int(k0_used_total),
                "k0_used_episodic_ticks_zero_passed": k0_zero_ok,
                "k3_slip_mae_reduction_by_emb_pct": k3_mae_reds,
                "k3_slip_mae_reduction_mean_pct": k3_mae_mean,
                "k3_slip_mae_reduction_ge_35pct_passed": k3_mae_passed,
                "warthog_zero_shot_sr_pct": warthog["survival_rate_pct"],
                "warthog_k3_sr_pct": w_k3_sr,
                "warthog_kill_fallback_triggered": w_fallback,
                "warthog_k3_sr_ge_85_passed": w_k3_ge85,
                "passed": bool(lat_ok and rec_ok and k0_zero_ok and k3_mae_passed and ((not w_fallback) or w_k3_ge85)),
            },
            "node_020_aci_safety_filter": {
                "median_control_hz": pooled["median_control_hz"],
                "control_hz_ge_20_passed": hz_ok,
                "max_dkappa_per_tick": pooled["max_dkappa_per_tick"],
                "smooth_dkappa_le_0_12_passed": dk_ok,
                "zero_drift_injection_into_dit_cfm_passed": zero_inj_ok,
                "mean_aci_miscoverage": pooled["mean_aci_miscoverage"],
                "trap4_anymal_d_sr_pct": anymal_t4["survival_rate_pct"],
                "trap4_anymal_d_sr_ge_80_passed": t4_any_ok,
                "trap4_warthog_sr_pct": warthog_t4["survival_rate_pct"],
                "trap4_warthog_sr_ge_70_passed": t4_war_ok,
                "pooled_catastrophic_rate_pct": pooled["catastrophic_rate_pct"],
                "catastrophic_rate_lt_5pct_passed": cat_lt5_ok,
                "passed": bool(hz_ok and dk_ok and zero_inj_ok and t4_any_ok and t4_war_ok and cat_lt5_ok),
            },
            "node_021_statistical_power_5seed": {
                "anymal_d_sr_pct": anymal["survival_rate_pct"],
                "anymal_d_wilson_95_ci_pct": anymal["wilson_95_ci_pct"],
                "anymal_d_sr_ge_80_passed": any_sr_ok,
                "anymal_d_ci_low_gt_72_passed": any_ci_ok,
                "b2_sr_pct": b2["survival_rate_pct"],
                "b2_wilson_95_ci_pct": b2["wilson_95_ci_pct"],
                "warthog_sr_pct": warthog["survival_rate_pct"],
                "warthog_wilson_95_ci_pct": warthog["wilson_95_ci_pct"],
                "pooled_sr_pct": pooled["survival_rate_pct"],
                "pooled_wilson_95_ci_pct": pooled["wilson_95_ci_pct"],
                "fisher_pooled_vs_joint_p": fp_joint,
                "fisher_pooled_vs_joint_p_lt_0_05": fp_joint_ok,
                "fisher_pooled_vs_frozen_p": fp_frozen,
                "fisher_pooled_vs_frozen_p_lt_0_05": fp_frozen_ok,
                "passed": bool(any_sr_ok and any_ci_ok and fp_joint_ok and fp_frozen_ok),
            },
        }

    return {
        "experiment": "branch_a_efrls_aci_5seed_power_audit",
        "schema": "u_physreuse_branch_a_efrls_aci_v1",
        "nice": os.nice(0),
        "ast_zero_gt_check": verify_controller_zero_gt(),
        "train_embodiments": list(TRAIN_EMBODIMENTS),
        "eval_ood_embodiments": list(EVAL_OOD_EMBODIMENTS),
        "families": families_summary,
        "online_efrls_k_curve": k_curve_summary,
        "fisher_exact_comparisons": fisher_comparisons,
        "pass_gates": gates,
    }


# ---------------------------------------------------------------------------
# Markdown Report Generator
# ---------------------------------------------------------------------------

def render_markdown_report(report: Dict[str, Any]) -> str:
    """Render concise, publication-ready Markdown summary of the 5-seed Branch A audit."""
    lines: List[str] = [
        "# Stage 2 Branch A Closed-Loop Evaluation & 5-Seed Statistical Power Audit (`node_019` + `node_020` + `node_021`)",
        "",
        f"- **Schema**: `{report['schema']}`",
        f"- **Zero-GT Controller AST Audit**: `{report['ast_zero_gt_check']['ast_zero_gt_passed']}`",
        f"- **Training Cohort (Calibration & Checkpoints ONLY)**: `{', '.join(report['train_embodiments'])}`",
        f"- **Held-Out Unseen OOD Embodiments**: `{', '.join(report['eval_ood_embodiments'])}`",
        "",
        "## 1. Zero-Shot 5-Seed x 18-Episode (`n = 90 / robot`) Survival Rate & Wilson 95% CI",
        "",
        "| Embodiment | Branch A (`EFRLS+ACI`) SR (95% CI) | Naive Joint Proprio (`node_015`) SR (95% CI) | Frozen Reservoir ARN SR (95% CI) | Fisher `p` vs Joint | Fisher `p` vs Frozen |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    fams = report["families"]
    fcomp = report.get("fisher_exact_comparisons", {})

    def _fmt_sr(blk: Optional[Dict[str, Any]]) -> str:
        if not blk:
            return "N/A"
        ci = blk["wilson_95_ci_pct"]
        dx = float(blk.get("mean_travel_dx_m", 0.0))
        return f"**{blk['survival_rate_pct']:.2f}%** ({blk['survived_episodes']}/{blk['num_episodes']}, [{ci[0]:.1f}, {ci[1]:.1f}], dx={dx:.2f}m)"

    for emb_id in report["eval_ood_embodiments"]:
        ba_b = fams.get("branch_a_efrls_aci", {}).get("per_embodiment", {}).get(emb_id, {}).get("overall")
        jp_b = fams.get("joint_proprio_arn", {}).get("per_embodiment", {}).get(emb_id, {}).get("overall")
        fr_b = fams.get("frozen_reservoir_arn", {}).get("per_embodiment", {}).get(emb_id, {}).get("overall")
        pj = fcomp.get("branch_a_vs_joint_proprio_arn", {}).get("per_embodiment", {}).get(emb_id, {}).get("p_value", "N/A")
        pf = fcomp.get("branch_a_vs_frozen_reservoir_arn", {}).get("per_embodiment", {}).get(emb_id, {}).get("p_value", "N/A")
        lines.append(f"| `{emb_id}` | {_fmt_sr(ba_b)} | {_fmt_sr(jp_b)} | {_fmt_sr(fr_b)} | `{pj}` | `{pf}` |")

    ba_p = fams.get("branch_a_efrls_aci", {}).get("pooled_all_ood")
    jp_p = fams.get("joint_proprio_arn", {}).get("pooled_all_ood")
    fr_p = fams.get("frozen_reservoir_arn", {}).get("pooled_all_ood")
    pj_p = fcomp.get("branch_a_vs_joint_proprio_arn", {}).get("pooled_all_ood", {}).get("p_value", "N/A")
    pf_p = fcomp.get("branch_a_vs_frozen_reservoir_arn", {}).get("pooled_all_ood", {}).get("p_value", "N/A")
    ba_d = fams.get("branch_a_efrls_aci", {}).get("pooled_trap4_drift")
    jp_d = fams.get("joint_proprio_arn", {}).get("pooled_trap4_drift")
    fr_d = fams.get("frozen_reservoir_arn", {}).get("pooled_trap4_drift")
    pj_d = fcomp.get("branch_a_vs_joint_proprio_arn", {}).get("pooled_trap4_drift", {}).get("p_value", "N/A")
    pf_d = fcomp.get("branch_a_vs_frozen_reservoir_arn", {}).get("pooled_trap4_drift", {}).get("p_value", "N/A")
    n_pool = ba_p["num_episodes"] if ba_p else 0
    n_drift_pool = ba_d["num_episodes"] if ba_d else 0
    lines.append(f"| **Pooled All OOD (`n={n_pool}`)** | {_fmt_sr(ba_p)} | {_fmt_sr(jp_p)} | {_fmt_sr(fr_p)} | `{pj_p}` | `{pf_p}` |")
    lines.append(f"| **Pooled Trap 4 Drift (`n={n_drift_pool}`)** | {_fmt_sr(ba_d)} | {_fmt_sr(jp_d)} | {_fmt_sr(fr_d)} | `{pj_d}` | `{pf_d}` |")

    lines.extend([
        "",
        "## 2. Bootstrap IQM (10,000 Resamples) & Real-Time Safety Telemetry",
        "",
        "| Family | Pooled Return IQM (95% CI) | Pooled Seed SR IQM (95% CI) | EFRLS+ACI Latency (ms) | Closed-Loop Hz | Max `|d_kappa|` | `obs[5]` Drift Inject |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for fam, fd in fams.items():
        p = fd["pooled_all_ood"]
        ri = p["return_bootstrap_iqm"]
        si = p["seed_survival_bootstrap_iqm"] or {"iqm": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
        lines.append(
            f"| `{fam}` | {ri['iqm']:.3f} [{ri['ci95_low']:.3f}, {ri['ci95_high']:.3f}] "
            f"| {si['iqm']:.2f}% [{si['ci95_low']:.2f}, {si['ci95_high']:.2f}] "
            f"| {p['efrls_aci_median_ms']:.4f} (p95 {p['efrls_aci_p95_ms']:.4f}) "
            f"| {p['median_control_hz']:.1f} Hz | {p['max_dkappa_per_tick']:.4f} | {p['max_obs_drift_channel']:.4f} |"
        )

    kc = report.get("online_efrls_k_curve", {})
    if kc:
        lines.extend([
            "",
            "## 3. Online EFRLS `k = 0 -> 1 -> 2 -> 3` Self-Calibration Curve (`296 B` Causal Memory)",
            "",
            "| Embodiment | `k=0` SR / Slip MAE | `k=1` SR / Slip MAE | `k=2` SR / Slip MAE | `k=3` SR / Slip MAE | `k3 - k0` SR | `k3` MAE Reduction |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for emb_id, kd in kc.items():
            bk = kd["by_k"]
            cells = []
            for k in ("k0", "k1", "k2", "k3"):
                b = bk.get(k)
                cells.append(f"{b['survival_rate_pct']:.1f}% / {b['mean_slip_pred_mae']:.4f}" if b else "N/A")
            lines.append(
                f"| `{emb_id}` | {cells[0]} | {cells[1]} | {cells[2]} | {cells[3]} "
                f"| {kd['k3_vs_k0_sr_delta_pp']:+.2f} pp | {kd['k3_vs_k0_slip_mae_reduction_pct']:+.2f}% |"
            )

    lines.extend([
        "",
        "## 4. Explicit Pass Gates Summary",
        "",
        "```json",
        json.dumps(report.get("pass_gates", {}), indent=2, allow_nan=False),
        "```",
        "",
    ])
    return "\n".join(lines)


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> str:
    _require_under_root(path, NAS_ROOT, label="report_json")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    raw = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    tmp.write_text(raw, encoding="utf-8")
    tmp.replace(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _atomic_write_text(path: Path, text: str) -> str:
    _require_under_root(path, NAS_ROOT, label="report_md")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Branch A Wave 2/3 EFRLS + ACI Closed-Loop & 5-Seed Power Audit")
    p.add_argument("--smoke", action="store_true", help="Fast 1-seed smoke validation under NAS scratch")
    p.add_argument("--seeds", type=str, default="0,1,2,3,4", help="Comma-separated seeds to run")
    p.add_argument(
        "--families",
        type=str,
        default=",".join(ALL_FAMILIES),
        help="Comma-separated model families to evaluate",
    )
    p.add_argument("--worker-output", type=str, default="", help="Write single-worker JSON to this NAS path")
    p.add_argument(
        "--aggregate-seed-files",
        nargs="+",
        default=None,
        help="Glob(s) or paths of worker JSON files to aggregate into final 5-seed report",
    )
    p.add_argument("--report-json", type=str, default="", help="Output JSON report path under NAS")
    p.add_argument("--report-md", type=str, default="", help="Output Markdown report path under NAS")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    _apply_cpu_nice(10)
    verify_controller_zero_gt()
    args = parse_args(argv)

    # Mode A: Aggregate pre-computed parallel worker JSONs into final report
    if args.aggregate_seed_files:
        paths: List[Path] = []
        for pat in args.aggregate_seed_files:
            expanded = sorted(glob.glob(pat))
            if expanded:
                paths.extend(Path(x) for x in expanded)
            elif Path(pat).is_file():
                paths.append(Path(pat))
        if not paths:
            raise FileNotFoundError(f"No worker JSON files matched: {args.aggregate_seed_files}")
        worker_docs = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
        report = aggregate_worker_results(worker_docs)
        out_json = Path(args.report_json) if args.report_json else DEFAULT_REPORT_JSON
        out_md = Path(args.report_md) if args.report_md else DEFAULT_REPORT_MD
        sha_json = _atomic_write_json(out_json, report)
        sha_md = _atomic_write_text(out_md, render_markdown_report(report))
        print(
            json.dumps(
                {
                    "status": "aggregated",
                    "num_worker_files": len(paths),
                    "report_json": str(out_json),
                    "report_json_sha256": sha_json,
                    "report_md": str(out_md),
                    "report_md_sha256": sha_md,
                    "pass_gates": report["pass_gates"],
                },
                indent=2,
                allow_nan=False,
            )
        )
        return 0

    scene = UniversalSceneSpec.load_json(DEFAULT_SCENE_JSON)
    seeds = [0] if args.smoke else [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    families = [x.strip() for x in args.families.split(",") if x.strip()]

    worker_docs: List[Dict[str, Any]] = []
    for fam in families:
        for s in seeds:
            doc = evaluate_family_seed(scene=scene, family=fam, seed=s, smoke=bool(args.smoke))
            worker_docs.append(doc)
            if args.worker_output and len(families) == 1 and len(seeds) == 1:
                wpath = Path(args.worker_output)
                wsha = _atomic_write_json(wpath, doc)
                print(
                    json.dumps(
                        {
                            "status": "worker_done",
                            "family": fam,
                            "seed": s,
                            "elapsed_sec": doc["elapsed_sec"],
                            "worker_output": str(wpath),
                            "sha256": wsha,
                        },
                        indent=2,
                        allow_nan=False,
                    )
                )
                return 0

    report = aggregate_worker_results(worker_docs)
    if args.smoke:
        out_json = Path(args.report_json) if args.report_json else DEFAULT_SMOKE_JSON
        sha_json = _atomic_write_json(out_json, report)
        print(
            json.dumps(
                {
                    "status": "smoke_ok",
                    "report_json": str(out_json),
                    "sha256": sha_json,
                    "pass_gates": report["pass_gates"],
                },
                indent=2,
                allow_nan=False,
            )
        )
        return 0

    out_json = Path(args.report_json) if args.report_json else DEFAULT_REPORT_JSON
    out_md = Path(args.report_md) if args.report_md else DEFAULT_REPORT_MD
    sha_json = _atomic_write_json(out_json, report)
    sha_md = _atomic_write_text(out_md, render_markdown_report(report))
    print(
        json.dumps(
            {
                "status": "complete",
                "report_json": str(out_json),
                "report_json_sha256": sha_json,
                "report_md": str(out_md),
                "report_md_sha256": sha_md,
                "pass_gates": report["pass_gates"],
            },
            indent=2,
            allow_nan=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
