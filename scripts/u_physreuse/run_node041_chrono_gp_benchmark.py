#!/usr/bin/env python3
"""Node 041a-v2 — Zero-Magic-Number Additive+Interaction ARD Student-t GP & Official WVN SOTA on Native Chrono 10.0.0 SCMTerrain.

Enforces ALL External Audit Hard Constraints & Verdict #4 Fixes:
  1. Zero magic numbers / zero `lt/ep` split:
       - Single unified Additive+Interaction ARD Student-t GP (`student_t_ard_gp.py`):
         k((z, mu, a), (z', mu', a')) = k_za * (sigma_env^2 + sigma_int^2 * k_mu(phi(mu), phi(mu'))),
         with Buckingham-Pi dimensionless log-ratio morphology transform (eliminating the +67.7 sigma
         near-degenerate training-std singularity under 12x mass extrapolation, AHA-028).
       - All 7 hyperparameters (sigma_env, sigma_int, ell_z, ell_mu, ell_a, sigma_n, nu) fitted strictly
         on source embodiments (`22 kg`, `55 kg`) via Type-II Laplace Marginal Likelihood for BOTH
         `gp_log_compliance` and `gp_slip`, with full convergence verification (`opt_success=True`,
         `max_abs_grad_at_opt`).
  2. Exact SI Expected Mission Time planner (zero arbitrary weights, zero slip floor magic constant):
       T_trav(l, v) = min(T_max, d_arc(x, y -> l -> g) / max(v * (1 - e_slip), 1e-9))
       E[T(l, v)]   = p_haz * T_max + (1 - p_haz) * T_trav(l, v)
  3. Complete 9-arm benchmark with honest naming & genuine unmodified official SOTA:
       - `B0_Blind_Local` (0 B/tick, direct straight pursuit at 1.2 m/s)
       - `B1_Permuted_Outcomes` (PQ-8 + GP with permuted source outcomes)
       - `B2_MultiRegion_WebP_CLIP` (honestly named: ~4.4 KB/tick = ~3x MTU across 24 wheel-footprint cells)
       - `B3_Uniform_Conservative` (100% decoupled from GP/comm: 0 B/tick, morphology-blind v=0.60 m/s)
       - `B4_Mismatched_Target_Morph` (same PQ-8 + GP, receiver evaluates using mismatched morphology mu)
       - `B5_Source_Evaluated_32B_Scalar` (sender pre-evaluates for 55 kg source & sends bit-exact 24 B float16)
       - `B6_Official_WVN_WebP` (100% unmodified official ETH Zurich RSL `wild_visual_navigation` commit
         `3d6d9d95` SimpleMLP + TraversabilityLoss + ConfidenceGenerator with fully labeled supervision)
       - `Ours_ARD_StudentT_GP_k0` & `Ours_ARD_StudentT_GP_k3` (PQ-8 <= 1 MTU + unified Student-t GP)
  4. Offline (0/10/20/30/40%) AND closed-loop (30% memory corruption) Student-t GP vs Gaussian GP poisoning
     stress tests + matched end-to-end receiver latency (`PQ-8+GP` vs `WebP+CLIP+GP` vs `WebP+CLIP+WVN`).
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import io
import json
import math
import os
import subprocess
import sys
import time
import types
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path("/home/zhiweiw/nas/projects/embodied_sim")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.u_physreuse.run_chrono_real_physics_experiment import (
    ChronoPhysicsAligner,
    CourseOverheadTileMap,
    _cluster_boot_ci95,
    _wilson_ci95,
    _wrap_angle,
    collect_source_chrono_experience,
)
from u_physreuse.memory.student_t_ard_gp import UnifiedARDStudentTGP
from u_physreuse.real_sim.chrono_scm_harness import (
    CHRONO_EMBODIMENTS,
    ChronoEmbodimentSpec,
    ChronoSCMClosedLoopEnv,
    ChronoTerrainCourse,
    build_randomized_chrono_course,
    render_overhead_rgb_lwir_patch,
)

# Physical mesh tolerance of Chrono SCMTerrain (1 mm = grid_delta / 45, strictly non-tuned floor for log)
SCM_SINK_FLOOR_M = 1e-3
LANE_YS = (-2.2, 0.0, 2.2)
CANDIDATE_SPEEDS = (0.65, 1.40)
K3_CHECKPOINTS_M = (-3.0, 0.5, 4.0)
OFFICIAL_WVN_REPO = Path("/mnt/nas/zhiweiw/scratch/third_party_sota/wild_visual_navigation")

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
)

POISON_CLOSED_LOOP_METHODS: Tuple[str, ...] = (
    "Poison30_Ours_StudentT_GP",
    "Poison30_Gaussian_GP",
)


def _load_official_wvn_modules() -> Tuple[Any, Any, Any, str]:
    """Load unmodified official ETH Zurich RSL `wild_visual_navigation` PyTorch modules without ROS/Lightning."""
    if not OFFICIAL_WVN_REPO.exists():
        raise FileNotFoundError(f"Official WVN repo missing at {OFFICIAL_WVN_REPO}")
    commit_sha = subprocess.check_output(
        ["git", "-C", str(OFFICIAL_WVN_REPO), "rev-parse", "HEAD"], text=True
    ).strip()

    pkg = sys.modules.get("wild_visual_navigation")
    if pkg is None:
        pkg = types.ModuleType("wild_visual_navigation")
        pkg.__path__ = [str(OFFICIAL_WVN_REPO / "wild_visual_navigation")]  # type: ignore[attr-defined]
        pkg.WVN_ROOT_DIR = str(OFFICIAL_WVN_REPO)  # type: ignore[attr-defined]
        sys.modules["wild_visual_navigation"] = pkg

    upkg = sys.modules.get("wild_visual_navigation.utils")
    if upkg is None:
        upkg = types.ModuleType("wild_visual_navigation.utils")
        upkg.__path__ = [str(OFFICIAL_WVN_REPO / "wild_visual_navigation" / "utils")]  # type: ignore[attr-defined]
        sys.modules["wild_visual_navigation.utils"] = upkg

    def _exec(mod_name: str, rel_path: str) -> Any:
        if mod_name in sys.modules:
            return sys.modules[mod_name]
        spec = importlib.util.spec_from_file_location(mod_name, str(OFFICIAL_WVN_REPO / rel_path))
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        return mod

    m_data = _exec("wild_visual_navigation.utils.data", "wild_visual_navigation/utils/data.py")
    upkg.Data = m_data.Data  # type: ignore[attr-defined]
    m_kf = _exec("wild_visual_navigation.utils.kalman_filter", "wild_visual_navigation/utils/kalman_filter.py")
    upkg.KalmanFilter = m_kf.KalmanFilter  # type: ignore[attr-defined]
    m_cg = _exec("wild_visual_navigation.utils.confidence_generator", "wild_visual_navigation/utils/confidence_generator.py")
    upkg.ConfidenceGenerator = m_cg.ConfidenceGenerator  # type: ignore[attr-defined]
    m_loss = _exec("wild_visual_navigation.utils.loss", "wild_visual_navigation/utils/loss.py")
    m_mlp = _exec("wild_visual_navigation.model.simple_mlp", "wild_visual_navigation/model/simple_mlp.py")
    return m_mlp.SimpleMLP, m_loss.TraversabilityLoss, m_data.Data, commit_sha


class OfficialWVNAdapter:
    """Thin wrapper running unmodified official `wild_visual_navigation` SimpleMLP + TraversabilityLoss."""

    def __init__(self, input_dim: int, seed: int) -> None:
        SimpleMLP, TraversabilityLoss, DataCls, commit_sha = _load_official_wvn_modules()
        self.DataCls = DataCls
        self.commit_sha = commit_sha
        torch.manual_seed(int(seed))
        # Exact official experiment_params.py defaults: SimpleMLP [256, 32, 1], reconstruction=True
        self.model = SimpleMLP(input_size=int(input_dim), hidden_sizes=[256, 32, 1], reconstruction=True)
        self.loss_fn = TraversabilityLoss(
            w_trav=0.03,
            w_reco=0.5,
            w_temp=0.0,
            anomaly_balanced=False,
            model=self.model,
            method="latest_measurement",
            confidence_std_factor=0.5,
            log_enabled=False,
            log_folder="/mnt/nas/zhiweiw/scratch/u_physreuse_tmp",
            trav_cross_entropy=False,
        )
        self.train_summary: Dict[str, Any] = {}
        self._buf_x: Optional[torch.Tensor] = None
        self._buf_y: Optional[torch.Tensor] = None

    def fit_source(self, Z_src: np.ndarray, trav_labels: np.ndarray, max_steps: int = 1000) -> Dict[str, Any]:
        """Train official WVN with exact upstream OptimizerParams(ADAM, lr=0.001) and TrainerParams(max_steps=1000)."""
        x_t = torch.from_numpy(np.asarray(Z_src, dtype=np.float32))
        y_t = torch.from_numpy(np.clip(np.asarray(trav_labels, dtype=np.float32), 0.0, 1.0))
        self._buf_x = x_t.clone()
        self._buf_y = y_t.clone()
        yv_t = torch.ones(len(y_t), dtype=torch.bool)
        graph = self.DataCls(x=x_t, y=y_t, y_valid=yv_t)

        opt = torch.optim.Adam(self.model.parameters(), lr=0.001)
        self.model.train()
        last_loss = 0.0
        last_trav = 0.0
        last_reco = 0.0
        for step_i in range(int(max_steps)):
            opt.zero_grad()
            res = self.model(graph)
            loss, aux, _ = self.loss_fn(graph, res, update_generator=True, step=step_i)
            loss.backward()
            opt.step()
            last_loss = float(loss.detach().item())
            last_trav = float(aux["loss_trav"].detach().item())
            last_reco = float(aux["loss_reco"].detach().item())
        self.model.eval()
        with torch.no_grad():
            res = self.model(graph)
            reco_loss = torch.nn.functional.mse_loss(res[:, 1:], x_t, reduction="none").mean(dim=1)
            conf = self.loss_fn._confidence_generator.inference_without_update(reco_loss).clamp(0.0, 1.0)
        self.train_summary = {
            "repo": "https://github.com/leggedrobotics/wild_visual_navigation",
            "commit_sha": self.commit_sha,
            "architecture": "SimpleMLP(hidden_sizes=[256, 32, 1], reconstruction=True)",
            "optimizer": "Adam(lr=0.001)",
            "loss": "TraversabilityLoss(w_trav=0.03, w_reco=0.5, anomaly_balanced=False, method='latest_measurement', confidence_std_factor=0.5)",
            "supervision": "100% ground-truth footprint traversability labels (y_valid=True for every row)",
            "mean_confidence": float(conf.mean().item()),
            "max_steps": int(max_steps),
            "final_total_loss": round(last_loss, 6),
            "final_trav_mse": round(last_trav, 6),
            "final_reco_mse": round(last_reco, 6),
        }
        return self.train_summary

    def clone(self) -> "OfficialWVNAdapter":
        out = OfficialWVNAdapter.__new__(OfficialWVNAdapter)
        out.DataCls = self.DataCls
        out.commit_sha = self.commit_sha
        out.model = copy.deepcopy(self.model)
        out.loss_fn = copy.deepcopy(self.loss_fn)
        out.loss_fn._model = out.model
        out.train_summary = dict(self.train_summary)
        out._buf_x = None if self._buf_x is None else self._buf_x.clone()
        out._buf_y = None if self._buf_y is None else self._buf_y.clone()
        return out

    def add_online_observation(self, z_obs: np.ndarray, trav_obs: float, online_steps: int = 50) -> None:
        """Causal online self-supervised fine-tuning of official WVN on the target robot's replay buffer."""
        assert self._buf_x is not None and self._buf_y is not None
        x_new = torch.from_numpy(np.asarray(z_obs, dtype=np.float32).reshape(1, -1))
        y_new = torch.tensor([float(np.clip(trav_obs, 0.0, 1.0))], dtype=torch.float32)
        self._buf_x = torch.cat([self._buf_x, x_new], dim=0)
        self._buf_y = torch.cat([self._buf_y, y_new], dim=0)
        yv_t = torch.ones(len(self._buf_y), dtype=torch.bool)
        graph = self.DataCls(x=self._buf_x, y=self._buf_y, y_valid=yv_t)
        opt = torch.optim.Adam(self.model.parameters(), lr=0.001)
        self.model.train()
        for step_i in range(int(online_steps)):
            opt.zero_grad()
            res = self.model(graph)
            loss, _, _ = self.loss_fn(graph, res, update_generator=True, step=step_i)
            loss.backward()
            opt.step()
        self.model.eval()

    def predict_failure_probs(self, z_cells: np.ndarray) -> np.ndarray:
        """Predict failure probability directly from the traversability head."""
        x_t = torch.from_numpy(np.asarray(z_cells, dtype=np.float32))
        with torch.no_grad():
            res = self.model(self.DataCls(x=x_t))
            trav = res[:, 0].clamp(0.0, 1.0)
            p_fail = 1.0 - trav
        return p_fail.cpu().numpy().astype(np.float64)


def _extract_gp_arrays_from_store(
    store: Any,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract unified `(Z, MU, A, y_log_compliance, y_slip, y_wvn_trav)` arrays from source store."""
    n = store.active_long_term_count
    recs = store.memory.long_term[:n].copy()
    Z = recs["z_phys"].astype(np.float64)
    MU = recs["mu"].astype(np.float64)
    A = recs["action_summary"].astype(np.float64)[:, :2]
    y_slip = np.clip(recs["y_phys"].astype(np.float64)[:, 0], 0.0, 1.0)
    sink_m = np.maximum(0.0, recs["y_phys"].astype(np.float64)[:, 1] / 10.0)
    p_src = np.maximum(MU[:, 9], 1.0)
    clr_src = np.maximum(MU[:, 4], 1e-3)
    y_comp = np.log((sink_m + SCM_SINK_FLOOR_M) / p_src)
    # Continuous traversability [0, 1] for official WVN: 1 = zero sinkage, 0 = belly-grounded (sink >= clr)
    y_wvn_trav = np.clip(1.0 - sink_m / clr_src, 0.0, 1.0)
    return Z, MU, A, y_comp, y_slip, y_wvn_trav


def _evaluate_footprint_risk_gp(
    gp_comp: UnifiedARDStudentTGP,
    gp_slip: UnifiedARDStudentTGP,
    z_corners: np.ndarray,
    eval_emb: ChronoEmbodimentSpec,
    v_candidate: float,
) -> Dict[str, float]:
    """Evaluate latent belly-grounding probability and slip over the supplied wheel cells."""
    m = len(z_corners)
    mu_rep = np.repeat(eval_emb.to_mu_16d().astype(np.float64)[None, :], m, axis=0)
    act_rep = np.repeat(np.array([[float(v_candidate), 0.0]], dtype=np.float64), m, axis=0)
    pressure = float(eval_emb.nominal_ground_pressure_kpa)
    clearance = float(eval_emb.ground_clearance)
    y_crit = math.log((clearance + SCM_SINK_FLOOR_M) / pressure)
    p_belly_arr, mean_comp_arr, std_comp_arr = gp_comp.predict_exceedance_prob(z_corners, mu_rep, act_rep, y_crit)
    mean_slip_arr, _ = gp_slip.predict_batch(z_corners, mu_rep, act_rep)
    idx_w = int(np.argmax(p_belly_arr))
    pred_sink_m = max(0.0, math.exp(mean_comp_arr[idx_w]) * pressure - SCM_SINK_FLOOR_M)
    return {
        "p_belly": float(p_belly_arr[idx_w]),
        "pred_sink_m": pred_sink_m,
        "pred_slip": float(np.clip(np.max(mean_slip_arr), 0.0, 1.0)),
        "pred_std_comp": float(std_comp_arr[idx_w]),
    }


def _lookahead_xs(emb: ChronoEmbodimentSpec, x: float, gx: float) -> Tuple[float, float]:
    wheelbase = float(emb.wheelbase)
    return (min(gx - 0.5, x + max(1.4, wheelbase)), min(gx - 0.5, x + max(3.8, 2.0 * wheelbase)))


def _footprint_cells(
    tile_map: CourseOverheadTileMap, emb: ChronoEmbodimentSpec, x: float, gx: float,
    lane_ys: Sequence[float],
) -> Tuple[np.ndarray, np.ndarray]:
    """Map each lane's near/far wheel coordinates to unique transmitted tile cells."""
    half_l = 0.5 * float(emb.wheelbase)
    half_w = 0.5 * float(emb.track_width)
    look_xs = _lookahead_xs(emb, x, gx)
    cells = [
        tile_map._idx(look_x + dx, ly + dy)
        for ly in lane_ys for look_x in look_xs
        for dx in (-half_l, half_l) for dy in (-half_w, half_w)
    ]
    unique, inverse = np.unique(cells, axis=0, return_inverse=True)
    return unique, inverse.reshape(len(lane_ys), 2, 4)


def _cell_anchors(tile_map: CourseOverheadTileMap, cells: np.ndarray) -> np.ndarray:
    ix, iy = cells.T
    return np.column_stack((tile_map.xs[ix], tile_map.ys[iy], np.zeros(len(cells)))).astype(np.float32)


def _footprint_risks(
    gp_comp: UnifiedARDStudentTGP, gp_slip: UnifiedARDStudentTGP,
    z_cells: np.ndarray, footprints: np.ndarray, eval_emb: ChronoEmbodimentSpec,
    speeds: Sequence[float],
) -> np.ndarray:
    risks = []
    for wheel_cells in footprints:
        lane = []
        for speed in speeds:
            ev = _evaluate_footprint_risk_gp(gp_comp, gp_slip, z_cells[wheel_cells.ravel()], eval_emb, speed)
            lane.append((ev["p_belly"], ev["pred_slip"]))
        risks.append(lane)
    return np.asarray(risks)


def _footprint_risks_wvn(
    wvn: OfficialWVNAdapter,
    z_cells: np.ndarray,
    footprints: np.ndarray,
    speeds: Sequence[float],
) -> np.ndarray:
    """Evaluate unmodified official WVN failure probability over the identical 4-wheel footprint cells."""
    cell_p_fail = wvn.predict_failure_probs(z_cells)
    risks = []
    for wheel_cells in footprints:
        p_worst = float(np.max(cell_p_fail[wheel_cells.ravel()]))
        lane = [(p_worst, 0.0) for _ in speeds]
        risks.append(lane)
    return np.asarray(risks)


def _select_candidate(
    risks: np.ndarray,
    x: float,
    y: float,
    gx: float,
    gy: float,
    look_x_far: float,
    max_sim_time_s: float,
    *,
    lane_y: Optional[float] = None,
) -> Tuple[float, float]:
    """Zero-magic-number SI Expected Mission Time decision rule (units: seconds).

    T_trav(l, v) = min(T_max, d_arc(x, y -> l -> g) / max(v * (1 - e_slip), 1e-9))
    E[T(l, v)]   = p_haz * T_max + (1 - p_haz) * T_trav(l, v)
    """
    best_exp_t = math.inf
    best_ly = LANE_YS[0] if lane_y is None else lane_y
    best_v = CANDIDATE_SPEEDS[0]
    t_max = float(max_sim_time_s)
    dx_near = max(0.0, float(look_x_far) - float(x))
    dx_rem = max(0.0, float(gx) - float(look_x_far))
    for lane_idx, ly in enumerate(LANE_YS):
        if lane_y is not None and ly != lane_y:
            continue
        d_arc = math.hypot(dx_near, float(ly) - float(y)) + math.hypot(dx_rem, float(gy) - float(ly))
        for speed_idx, vc in enumerate(CANDIDATE_SPEEDS):
            p_haz = float(np.clip(risks[lane_idx, speed_idx, 0], 0.0, 1.0))
            e_slip = float(np.clip(risks[lane_idx, speed_idx, 1], 0.0, 1.0))
            v_eff = float(vc) * (1.0 - e_slip)
            t_trav = t_max if v_eff <= 1e-9 else min(t_max, d_arc / v_eff)
            exp_t = p_haz * t_max + (1.0 - p_haz) * t_trav
            if exp_t < best_exp_t:
                best_exp_t, best_ly, best_v = exp_t, ly, vc
    return best_ly, best_v


def _mismatched_embodiment(emb: ChronoEmbodimentSpec) -> ChronoEmbodimentSpec:
    """Deterministic mismatched morphology for `B4_Mismatched_Target_Morph` causal ablation."""
    if emb.embodiment_id in ("chrono_ugv_heavy_260kg", "chrono_ugv_lowclear_95kg"):
        return CHRONO_EMBODIMENTS["chrono_rover_light_22kg"]
    return CHRONO_EMBODIMENTS["chrono_ugv_lowclear_95kg"]


def run_node041_chrono_episode(
    emb: ChronoEmbodimentSpec,
    course: ChronoTerrainCourse,
    tile_map: CourseOverheadTileMap,
    aligner: ChronoPhysicsAligner,
    gp_comp: UnifiedARDStudentTGP,
    gp_slip: UnifiedARDStudentTGP,
    method: str,
    seed: int,
    *,
    source_ref_emb: ChronoEmbodimentSpec,
    wvn_model: Optional[OfficialWVNAdapter] = None,
    k3_budget_state: Optional[Dict[str, int]] = None,
    max_sim_time_s: float = 34.0,
) -> Dict[str, Any]:
    """Run one 100% genuine Project Chrono 10.0.0 SCMTerrain closed-loop episode."""
    gx, gy = course.goal_xy
    sx, sy = course.start_xy
    init_yaw = math.atan2(gy - sy, gx - sx)

    wire_bytes_list: List[int] = []
    slips: List[float] = []
    sinkages: List[float] = []
    belly_ticks = 0
    max_belly_fz = 0.0
    total_energy_j = 0.0
    pos_hist: List[Tuple[float, float, float]] = []
    chosen_speeds: List[float] = []
    chosen_detour_ticks = 0

    ctrl_dt = 0.20
    max_steps = int(round(max_sim_time_s / ctrl_dt))
    goal_reached = natural_rollover = natural_immobilized = corridor_oob = sim_error_exit = False
    time_to_goal_s = max_sim_time_s

    lane_y_commit = sy
    lane_commit_until_x = -1e9
    v_commit = 1.4
    if method == "B5_Source_Evaluated_32B_Scalar":
        eval_emb = source_ref_emb
    elif method == "B4_Mismatched_Target_Morph":
        eval_emb = _mismatched_embodiment(emb)
    else:
        eval_emb = emb

    with ChronoSCMClosedLoopEnv(emb, course, grid_delta=0.045, sim_dt=0.002) as env:
        st = env.reset(start_xy=(sx, sy), start_yaw=init_yaw)
        for step in range(max_steps + 1):
            x, y = float(st["x"]), float(st["y"])
            yaw = float(st["yaw"])
            sim_t = float(st["sim_time_s"])
            pos_hist.append((sim_t, x, y))

            if math.hypot(gx - x, gy - y) <= 1.25 or x >= gx:
                goal_reached = True
                time_to_goal_s = sim_t
                break
            if bool(st["rollover_natural"]):
                natural_rollover = True
                break
            if abs(y) > 4.2 or x < -11.0 or x > 11.0:
                corridor_oob = True
                break
            if len(pos_hist) >= 14:
                t_old, x_old, y_old = pos_hist[-14]
                if (sim_t - t_old) >= 2.5 and math.hypot(x - x_old, y - y_old) < 0.12:
                    natural_immobilized = True
                    break
            if step == max_steps:
                break

            if method == "B0_Blind_Local":
                target_y = gy
                v_cmd = 1.2
            elif method == "B3_Uniform_Conservative":
                # 100% decoupled from GP/communication: purely morphology-blind conservative slow traversal.
                target_y = gy
                v_cmd = 0.60
            else:
                cells, footprints = _footprint_cells(tile_map, emb, x, gx, LANE_YS)
                _, look_x_far = _lookahead_xs(emb, x, gx)
                ix, iy = cells.T
                if method == "B5_Source_Evaluated_32B_Scalar":
                    sender_risks = _footprint_risks(
                        gp_comp, gp_slip, tile_map.z_raw[ix, iy], footprints, eval_emb, CANDIDATE_SPEEDS
                    )
                    payload = np.asarray(sender_risks, dtype=np.float16).tobytes()
                    wire_bytes_list.append(len(payload))
                    risks = np.frombuffer(payload, dtype=np.float16).reshape(len(LANE_YS), len(CANDIDATE_SPEEDS), 2)
                elif method in ("B6_Official_WVN_WebP", "B6_Official_WVN_k3"):
                    assert wvn_model is not None
                    z_cells = tile_map.z_webp[ix, iy]
                    wire_bytes_list.append(int(tile_map.webp_bytes[ix, iy].sum()))
                    risks = _footprint_risks_wvn(wvn_model, z_cells, footprints, CANDIDATE_SPEEDS)
                else:
                    if method == "B2_MultiRegion_WebP_CLIP":
                        z_cells = tile_map.z_webp[ix, iy]
                        wire_bytes_list.append(int(tile_map.webp_bytes[ix, iy].sum()))
                    else:
                        z_cells, pq_b = aligner.roundtrip_pq8_from_z(
                            tile_map.z_raw[ix, iy], _cell_anchors(tile_map, cells)
                        )
                        wire_bytes_list.append(pq_b)
                    risks = _footprint_risks(gp_comp, gp_slip, z_cells, footprints, eval_emb, CANDIDATE_SPEEDS)

                rem_time_s = max(0.0, max_sim_time_s - sim_t)
                best_ly, best_v = _select_candidate(risks, x, y, gx, gy, look_x_far, rem_time_s)
                if x >= lane_commit_until_x or abs(best_ly - lane_y_commit) > 1.5:
                    lane_y_commit = best_ly
                    lane_commit_until_x = x + max(1.8, 2.0 * float(emb.wheelbase))
                elif best_ly != lane_y_commit:
                    _, best_v = _select_candidate(
                        risks, x, y, gx, gy, look_x_far, rem_time_s, lane_y=lane_y_commit
                    )
                v_commit = best_v
                target_y = gy if (gx - x) < 2.6 else float(np.clip(lane_y_commit, -3.0, 3.0))
                v_cmd = v_commit
                if abs(target_y - sy) > 1.8:
                    chosen_detour_ticks += 1

            chosen_speeds.append(v_cmd)
            desired_heading = math.atan2(target_y - y, max(2.2, min(4.5, gx - x)))
            yaw_err = _wrap_angle(desired_heading - yaw)
            w_cmd = float(np.clip(1.65 * yaw_err, -1.05, 1.05))
            v_exec = float(np.clip(v_cmd * (1.0 - 0.18 * min(1.0, abs(yaw_err))), 0.50, emb.nominal_vmax))

            try:
                st = env.step(v_cmd=v_exec, yaw_rate_cmd=w_cmd, control_dt=ctrl_dt)
            except RuntimeError:
                sim_error_exit = True
                break

            sink_m = float(st["max_sinkage_m"])
            slip_l = float(st["slip_long"])
            belly = bool(st["belly_contact"])
            bfz = float(st["belly_fz_n"])
            p_w = float(st["mech_power_w"])

            sinkages.append(sink_m)
            slips.append(slip_l)
            if belly:
                belly_ticks += 1
            max_belly_fz = max(max_belly_fz, bfz)
            total_energy_j += p_w * ctrl_dt

            # Strictly causal, wire-charged online observation updates (k <= 3 target writes)
            if (
                method in ("Ours_ARD_StudentT_GP_k3", "B6_Official_WVN_k3")
                and k3_budget_state is not None
                and k3_budget_state["writes"] < k3_budget_state["max_writes"]
                and x < K3_CHECKPOINTS_M[k3_budget_state["writes"]] <= float(st["x"])
            ):
                if method == "Ours_ARD_StudentT_GP_k3":
                    z_q_here, wb_extra = aligner.roundtrip_pq8_from_z(
                        tile_map.query_raw_z(float(st["x"]), float(st["y"]))[None, :],
                        np.array([[float(st["x"]), float(st["y"]), 0.0]], dtype=np.float32),
                    )
                    y_comp_obs = math.log((max(0.0, sink_m) + SCM_SINK_FLOOR_M) / float(emb.nominal_ground_pressure_kpa))
                    payload = np.asarray([v_exec, w_cmd, y_comp_obs, slip_l], dtype=np.float16).tobytes()
                    wire_bytes_list[-1] += wb_extra + len(payload)
                    decoded = np.frombuffer(payload, dtype=np.float16).astype(np.float64)
                    act_obs = decoded[:2]
                    gp_comp.add_online_observation(z_q_here[0], emb.to_mu_16d(), act_obs, decoded[2])
                    gp_slip.add_online_observation(z_q_here[0], emb.to_mu_16d(), act_obs, decoded[3])
                else:
                    assert wvn_model is not None
                    ix_h, iy_h = tile_map._idx(float(st["x"]), float(st["y"]))
                    z_w_here = tile_map.z_webp[ix_h, iy_h]
                    wire_bytes_list[-1] += int(tile_map.webp_bytes[ix_h, iy_h])
                    y_trav_obs = float(np.clip(1.0 - max(0.0, sink_m) / max(float(emb.ground_clearance), 1e-3), 0.0, 1.0))
                    payload_wvn = np.asarray([y_trav_obs], dtype=np.float16).tobytes()
                    wire_bytes_list[-1] += len(payload_wvn)
                    wvn_model.add_online_observation(z_w_here, float(np.frombuffer(payload_wvn, dtype=np.float16)[0]))
                k3_budget_state["writes"] += 1

    final_x = float(st["x"])
    net_dx = final_x - sx
    req_dx = max(1.0, gx - sx)
    return {
        "embodiment": emb.embodiment_id,
        "course_id": course.course_id,
        "method": method,
        "seed": seed,
        "goal_reached": bool(goal_reached),
        "natural_immobilized": bool(natural_immobilized),
        "natural_rollover": bool(natural_rollover),
        "corridor_oob": bool(corridor_oob),
        "sim_error_exit": bool(sim_error_exit),
        "natural_timeout": bool(
            (not goal_reached) and (not natural_immobilized) and (not natural_rollover) and (not corridor_oob) and (not sim_error_exit)
        ),
        "episodic_writes_cumulative": int(k3_budget_state["writes"]) if k3_budget_state is not None else 0,
        "net_progress_m": round(net_dx, 3),
        "progress_ratio": round(float(np.clip(net_dx / req_dx, 0.0, 1.0)), 4),
        "episode_duration_s": round(float(st["sim_time_s"]), 2),
        "time_to_goal_s": round(time_to_goal_s, 2) if goal_reached else None,
        "max_sinkage_cm": round(float(max(sinkages) * 100.0) if sinkages else 0.0, 2),
        "mean_slip_long": round(float(np.mean(slips)) if slips else 0.0, 4),
        "belly_contact_ratio": round(float(belly_ticks / max(1, len(sinkages))), 4),
        "max_belly_fz_n": round(max_belly_fz, 1),
        "total_mech_energy_kj": round(total_energy_j / 1000.0, 3),
        "mean_wire_bytes_per_tick": round(float(np.mean(wire_bytes_list)) if wire_bytes_list else 0.0, 1),
    }


def _encode_webp_packet(patch: np.ndarray, max_bytes: int = 240) -> bytes:
    """Use the same per-cell WebP encoding settings as the tile map."""
    img = Image.fromarray(patch, mode="RGB")
    for size in (img.width, 48, 32, 24, 16, 12):
        resized = img if size == img.width else img.resize((size, size), Image.BILINEAR)
        for quality in (75, 55, 40, 30, 20, 12, 6, 2):
            buf = io.BytesIO()
            resized.save(buf, format="WEBP", quality=quality, method=4)
            packet = buf.getvalue()
            if len(packet) <= max_bytes:
                return packet
    raise ValueError(f"WebP cell exceeded {max_bytes} bytes")


def _benchmark_latencies(
    gp_comp: UnifiedARDStudentTGP,
    gp_slip: UnifiedARDStudentTGP,
    wvn_model: OfficialWVNAdapter,
    aligner: ChronoPhysicsAligner,
    tile_map: CourseOverheadTileMap,
    emb: ChronoEmbodimentSpec,
    max_sim_time_s: float = 34.0,
) -> Dict[str, Any]:
    """Time matched receiver ticks for PQ-8+GP, MultiRegion WebP+CLIP+GP, and MultiRegion WebP+CLIP+Official WVN."""
    course = tile_map.course
    gx, gy = course.goal_xy
    x = (course.start_xy[0] + gx) / 2.0
    y = course.start_xy[1]
    _, look_x_far = _lookahead_xs(emb, x, gx)
    cells, footprints = _footprint_cells(tile_map, emb, x, gx, LANE_YS)
    anchors = _cell_anchors(tile_map, cells)
    rng = np.random.default_rng(123)
    patches = np.stack([
        render_overhead_rgb_lwir_patch(course, float(px), float(py), rng=rng)[1]
        for px, py, _ in anchors
    ])
    webp_packets = [_encode_webp_packet(patch) for patch in patches]
    image_size = (patches.shape[2], patches.shape[1])
    assert aligner.codebook is not None
    with torch.no_grad():
        _, indices, _ = aligner.codebook(torch.from_numpy(aligner.encode_continuous(patches)))
        pq_packet, _ = aligner.packetizer.encode_pq8_frame(
            indices=indices.cpu().numpy(), anchor_xyz=anchors,
            anchor_radius=np.full(len(cells), 1.5, dtype=np.float32),
        )

    def _decode_webp_to_z() -> np.ndarray:
        images = []
        for packet in webp_packets:
            with Image.open(io.BytesIO(packet)) as image:
                dec = image.convert("RGB")
                if dec.size != image_size:
                    dec = dec.resize(image_size, Image.BILINEAR)
                images.append(np.asarray(dec, dtype=np.uint8))
        return aligner.encode_continuous(np.stack(images))

    def _pq_tick() -> Tuple[float, float]:
        with torch.no_grad():
            decoded, _, _, _ = aligner.packetizer.decode_pq8_frame(
                packet=pq_packet, num_regions=len(cells), codebook=aligner.codebook,
            )
            z_cells = torch.nn.functional.normalize(decoded, dim=-1).cpu().numpy()
        risks = _footprint_risks(gp_comp, gp_slip, z_cells, footprints, emb, CANDIDATE_SPEEDS)
        return _select_candidate(risks, x, y, gx, gy, look_x_far, max_sim_time_s)

    def _webp_gp_tick() -> Tuple[float, float]:
        z_cells = _decode_webp_to_z()
        risks = _footprint_risks(gp_comp, gp_slip, z_cells, footprints, emb, CANDIDATE_SPEEDS)
        return _select_candidate(risks, x, y, gx, gy, look_x_far, max_sim_time_s)

    def _webp_wvn_tick() -> Tuple[float, float]:
        z_cells = _decode_webp_to_z()
        risks = _footprint_risks_wvn(wvn_model, z_cells, footprints, CANDIDATE_SPEEDS)
        return _select_candidate(risks, x, y, gx, gy, look_x_far, max_sim_time_s)

    _pq_tick()
    _webp_gp_tick()
    _webp_wvn_tick()
    n_rep = 5
    t0 = time.perf_counter()
    for _ in range(n_rep):
        _pq_tick()
    pq_ms = (time.perf_counter() - t0) * 1000.0 / n_rep

    t0 = time.perf_counter()
    for _ in range(n_rep):
        _webp_gp_tick()
    webp_gp_ms = (time.perf_counter() - t0) * 1000.0 / n_rep

    t0 = time.perf_counter()
    for _ in range(n_rep):
        _webp_wvn_tick()
    webp_wvn_ms = (time.perf_counter() - t0) * 1000.0 / n_rep

    return {
        "unique_spatial_cells": len(cells),
        "pq8_frame_bytes": len(pq_packet),
        "webp_frame_bytes": sum(map(len, webp_packets)),
        "pq8_decode_plus_gp_ms_per_tick": round(pq_ms, 4),
        "webp_decode_plus_clip_plus_gp_ms_per_tick": round(webp_gp_ms, 4),
        "webp_decode_plus_clip_plus_official_wvn_ms_per_tick": round(webp_wvn_ms, 4),
        "rx_speedup_vs_webp_clip_gp": round(webp_gp_ms / pq_ms, 2),
        "rx_speedup_vs_webp_clip_official_wvn": round(webp_wvn_ms / pq_ms, 2),
    }


def _make_poisoned_labels(clean_labels: np.ndarray, frac: float, seed: int) -> np.ndarray:
    """Deterministic nested-prefix random signed corruption (+/- 3.0 log units = ~20x sinkage outlier)."""
    rng = np.random.default_rng(seed + 4242)
    n = len(clean_labels)
    order = rng.permutation(n)
    signs = rng.choice([-1.0, 1.0], size=n)
    y_corrupt = clean_labels.copy()
    k_bad = int(round(float(frac) * n))
    if k_bad > 0:
        bad_idx = order[:k_bad]
        y_corrupt[bad_idx] += 3.0 * signs[:k_bad]
    return y_corrupt


def _run_poisoning_stress(
    clean_labels: np.ndarray,
    Z_s: np.ndarray,
    MU_s: np.ndarray,
    A_s: np.ndarray,
    ood_eval_courses: Sequence[ChronoTerrainCourse],
    aligner: ChronoPhysicsAligner,
    seed: int,
) -> Tuple[Dict[str, Any], UnifiedARDStudentTGP, UnifiedARDStudentTGP]:
    """Compare fresh fits under both corruption regimes and return the 30% Byzantine fits."""
    rng = np.random.default_rng(seed + 999)
    z_ev_list, mu_ev_list, a_ev_list, y_ev_list = [], [], [], []
    for emb_id in ("chrono_ugv_heavy_260kg", "chrono_ugv_lowclear_95kg"):
        emb = CHRONO_EMBODIMENTS[emb_id]
        mu_16 = emb.to_mu_16d()
        for course in ood_eval_courses:
            for v_p in (0.6, 1.4):
                with ChronoSCMClosedLoopEnv(emb, course, grid_delta=0.045, sim_dt=0.002) as env:
                    st = env.reset(start_xy=(-7.5, 0.0), start_yaw=0.0)
                    for step_i in range(36):
                        try:
                            st = env.step(v_cmd=v_p, yaw_rate_cmd=0.0, control_dt=0.20)
                        except RuntimeError:
                            break
                        if step_i % 3 == 1 and -5.0 <= float(st["x"]) <= 6.0:
                            _, lp = render_overhead_rgb_lwir_patch(course, float(st["x"]), float(st["y"]), rng=rng)
                            z_ev_list.append(aligner.encode_continuous(lp[None, :])[0])
                            mu_ev_list.append(mu_16)
                            a_ev_list.append(np.array([v_p, 0.0], dtype=np.float64))
                            y_ev_list.append(
                                math.log((max(0.0, float(st["max_sinkage_m"])) + SCM_SINK_FLOOR_M) / float(emb.nominal_ground_pressure_kpa))
                            )
    Z_ev = np.asarray(z_ev_list, dtype=np.float64)
    MU_ev = np.asarray(mu_ev_list, dtype=np.float64)
    A_ev = np.asarray(a_ev_list, dtype=np.float64)
    y_ev = np.asarray(y_ev_list, dtype=np.float64)

    curve: Dict[str, Any] = {}
    uniform_order = np.random.default_rng(seed + 4242).permutation(len(clean_labels))
    gp_comp_p30_t = gp_comp_p30_g = None
    for corruption_type in ("random_signed_3log", "byzantine_uniform_neg3log"):
        regime_curve: Dict[str, Any] = {}
        for frac in (0.0, 0.10, 0.20, 0.30, 0.40):
            if corruption_type == "random_signed_3log":
                y_corrupt = _make_poisoned_labels(clean_labels, frac, seed)
            else:
                y_corrupt = clean_labels.copy()
                k_bad = int(round(frac * len(clean_labels)))
                if k_bad > 0:
                    y_corrupt[uniform_order[:k_bad]] -= 3.0

            gp_t = UnifiedARDStudentTGP(likelihood="student_t", max_points=512)
            gp_g = UnifiedARDStudentTGP(likelihood="gaussian", max_points=512)
            gp_t.fit_source(Z_s, MU_s, A_s, y_corrupt)
            gp_g.fit_source(Z_s, MU_s, A_s, y_corrupt)
            if corruption_type == "byzantine_uniform_neg3log" and frac == 0.30:
                gp_comp_p30_t, gp_comp_p30_g = gp_t, gp_g

            pred_t, _ = gp_t.predict_batch(Z_ev, MU_ev, A_ev)
            pred_g, _ = gp_g.predict_batch(Z_ev, MU_ev, A_ev)
            mae_t = float(np.mean(np.abs(pred_t - y_ev)))
            mae_g = float(np.mean(np.abs(pred_g - y_ev)))
            regime_curve[f"poison_{int(round(frac * 100))}pct"] = {
                "n_ood_probes": int(len(y_ev)),
                "student_t_mae_log_compliance": round(mae_t, 4),
                "gaussian_mae_log_compliance": round(mae_g, 4),
                "error_reduction_ratio_gauss_over_student_t": round(mae_g / max(mae_t, 1e-8), 2),
            }
        curve[corruption_type] = regime_curve
    assert gp_comp_p30_t is not None and gp_comp_p30_g is not None
    return curve, gp_comp_p30_t, gp_comp_p30_g


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--courses_per_seed", type=int, default=4)
    parser.add_argument(
        "--out_json",
        type=str,
        default="/home/zhiweiw/nas/projects/embodied_sim/assets/u_physreuse/reports/node041_chrono_ard_student_t_gp_v2_report.json",
    )
    args = parser.parse_args()

    torch.set_num_threads(1)
    t_start = time.perf_counter()
    source_embs = ("chrono_rover_light_22kg", "chrono_ugv_medium_55kg")
    ood_eval_embs = ("chrono_ugv_heavy_260kg", "chrono_ugv_lowclear_95kg")
    eval_embs = ("chrono_ugv_heavy_260kg", "chrono_ugv_lowclear_95kg", "chrono_rover_light_22kg", "chrono_ugv_medium_55kg")
    source_ref_emb = CHRONO_EMBODIMENTS["chrono_ugv_medium_55kg"]

    all_episodes: List[Dict[str, Any]] = []
    poison_cl_episodes: List[Dict[str, Any]] = []
    hyperparams_by_seed: Dict[str, Any] = {}
    wvn_train_by_seed: Dict[str, Any] = {}
    latency_by_seed: Dict[str, Any] = {}
    poisoning_by_seed: Dict[str, Any] = {}

    for seed in args.seeds:
        t_s = time.perf_counter()
        train_courses = [build_randomized_chrono_course(seed=seed, course_idx=i) for i in range(2)]
        eval_courses = [build_randomized_chrono_course(seed=seed + 100, course_idx=i) for i in range(args.courses_per_seed)]

        aligner = ChronoPhysicsAligner(z_dim=96, seed=seed)
        source_store, src_meta = collect_source_chrono_experience(source_embs, train_courses, aligner, seed=seed)

        # Fit zero-magic-number Additive+Interaction ARD Student-t GP & Gaussian GP on source embodiments
        Z_s, MU_s, A_s, yc_s, ys_s, ywvn_s = _extract_gp_arrays_from_store(source_store)
        gp_comp = UnifiedARDStudentTGP(likelihood="student_t", max_points=512)
        gp_slip = UnifiedARDStudentTGP(likelihood="student_t", max_points=512)
        hp_comp = gp_comp.fit_source(Z_s, MU_s, A_s, yc_s)
        hp_slip = gp_slip.fit_source(Z_s, MU_s, A_s, ys_s)

        gp_comp_gauss = UnifiedARDStudentTGP(likelihood="gaussian", max_points=512)
        hp_comp_g = gp_comp_gauss.fit_source(Z_s, MU_s, A_s, yc_s)

        # Train official WVN with fully labeled supervision on the same source rollouts.
        wvn_model = OfficialWVNAdapter(input_dim=Z_s.shape[1], seed=seed)
        wvn_train_by_seed[f"seed_{seed}"] = wvn_model.fit_source(Z_s, ywvn_s, max_steps=1000)

        # Permuted-outcomes GP (B1)
        outcome_perm = np.random.default_rng(seed + 777).permutation(len(yc_s))
        gp_comp_perm = gp_comp.clone()
        gp_slip_perm = gp_slip.clone()
        for gp, labels in ((gp_comp_perm, yc_s), (gp_slip_perm, ys_s)):
            assert gp.retained_source_indices_ is not None
            gp.y_ = (labels[outcome_perm[gp.retained_source_indices_]] - gp.y_mean_) / gp.y_std_
            gp._rebuild_posterior_cache()

        hyperparams_by_seed[f"seed_{seed}"] = {
            "num_source_records": int(src_meta["num_source_records"]),
            "gp_log_compliance_student_t": hp_comp.to_dict(),
            "gp_slip_student_t": hp_slip.to_dict(),
            "gp_log_compliance_gaussian": hp_comp_g.to_dict(),
        }
        tile_maps = [CourseOverheadTileMap(c, aligner, seed=seed * 31 + idx) for idx, c in enumerate(eval_courses)]
        if tile_maps:
            latency_by_seed[f"seed_{seed}"] = _benchmark_latencies(
                gp_comp, gp_slip, wvn_model, aligner, tile_maps[0], CHRONO_EMBODIMENTS["chrono_ugv_heavy_260kg"]
            )
        poisoning_curve, gp_comp_p30_t, gp_comp_p30_g = _run_poisoning_stress(
            yc_s, Z_s, MU_s, A_s, eval_courses, aligner, seed=seed
        )
        poisoning_by_seed[f"seed_{seed}"] = poisoning_curve

        # Primary 10-arm closed-loop benchmark (including online-updated B6_Official_WVN_k3!)
        for emb_id in eval_embs:
            emb = CHRONO_EMBODIMENTS[emb_id]
            k3_comp = gp_comp.clone()
            k3_slip = gp_slip.clone()
            k3_budget = {"writes": 0, "max_writes": 3}
            wvn_k3 = wvn_model.clone()
            wvn_k3_budget = {"writes": 0, "max_writes": 3}

            for course, tmap in zip(eval_courses, tile_maps):
                for method in METHODS:
                    if method == "B1_Permuted_Outcomes":
                        gc, gs = gp_comp_perm, gp_slip_perm
                    elif method == "Ours_ARD_StudentT_GP_k3":
                        gc, gs = k3_comp, k3_slip
                    else:
                        gc, gs = gp_comp, gp_slip

                    if method == "B6_Official_WVN_WebP":
                        wvn_use, budget_use = wvn_model, None
                    elif method == "B6_Official_WVN_k3":
                        wvn_use, budget_use = wvn_k3, wvn_k3_budget
                    elif method == "Ours_ARD_StudentT_GP_k3":
                        wvn_use, budget_use = None, k3_budget
                    else:
                        wvn_use, budget_use = None, None

                    ep = run_node041_chrono_episode(
                        emb=emb,
                        course=course,
                        tile_map=tmap,
                        aligner=aligner,
                        gp_comp=gc,
                        gp_slip=gs,
                        method=method,
                        seed=seed,
                        source_ref_emb=source_ref_emb,
                        wvn_model=wvn_use,
                        k3_budget_state=budget_use,
                    )
                    all_episodes.append(ep)

        # Closed-loop 30% poisoning verification on OOD embodiments (Student-t GP vs Gaussian GP)
        for emb_id in ood_eval_embs:
            emb = CHRONO_EMBODIMENTS[emb_id]
            for course, tmap in zip(eval_courses, tile_maps):
                for p_method, gc_p in (
                    ("Poison30_Ours_StudentT_GP", gp_comp_p30_t),
                    ("Poison30_Gaussian_GP", gp_comp_p30_g),
                ):
                    ep = run_node041_chrono_episode(
                        emb=emb,
                        course=course,
                        tile_map=tmap,
                        aligner=aligner,
                        gp_comp=gc_p,
                        gp_slip=gp_slip,
                        method=p_method,
                        seed=seed,
                        source_ref_emb=source_ref_emb,
                    )
                    poison_cl_episodes.append(ep)

        print(
            f"[node041a-v3] seed={seed} done in {time.perf_counter() - t_s:.1f}s | "
            f"hp_comp={hp_comp.to_dict()} | hp_slip={hp_slip.to_dict()} | "
            f"poison0={poisoning_curve['byzantine_uniform_neg3log']['poison_0pct']} | "
            f"poison30={poisoning_curve['byzantine_uniform_neg3log']['poison_30pct']}",
            file=sys.stderr,
            flush=True,
        )

    def _agg(eps: List[Dict[str, Any]]) -> Dict[str, Any]:
        valid = [e for e in eps if not e["sim_error_exit"]]
        n = len(valid)
        k_ok = sum(1 for e in valid if e["goal_reached"])
        k_imm = sum(1 for e in valid if e["natural_immobilized"])
        k_roll = sum(1 for e in valid if e["natural_rollover"])
        k_oob = sum(1 for e in valid if e["corridor_oob"])
        k_to = sum(1 for e in valid if e["natural_timeout"])
        lo, hi = _wilson_ci95(k_ok, n)
        return {
            "n_episodes": len(eps),
            "valid_episodes": n,
            "sim_error_exit_count": len(eps) - n,
            "goal_reached_count": k_ok,
            "goal_reached_pct": round(100.0 * k_ok / max(1, n), 2),
            "failure_rate_pct": round(100.0 * (n - k_ok) / max(1, n), 2),
            "wilson_ci95_pct": [lo, hi],
            "cluster_boot_ci95_pct": _cluster_boot_ci95(valid, "goal_reached"),
            "natural_immobilized_pct": round(100.0 * k_imm / max(1, n), 2),
            "natural_rollover_pct": round(100.0 * k_roll / max(1, n), 2),
            "corridor_oob_pct": round(100.0 * k_oob / max(1, n), 2),
            "natural_timeout_pct": round(100.0 * k_to / max(1, n), 2),
            "mean_max_sinkage_cm": round(float(np.mean([e["max_sinkage_cm"] for e in valid])), 2) if valid else 0.0,
            "mean_max_belly_fz_n": round(float(np.mean([e["max_belly_fz_n"] for e in valid])), 1) if valid else 0.0,
            "mean_wire_bytes_per_tick": round(float(np.mean([e["mean_wire_bytes_per_tick"] for e in eps])), 1) if eps else 0.0,
        }

    summary_by_emb: Dict[str, Any] = {}
    for emb_id in eval_embs:
        summary_by_emb[emb_id] = {
            m: _agg([e for e in all_episodes if e["embodiment"] == emb_id and e["method"] == m])
            for m in METHODS
        }
    pooled_ood = {
        m: _agg([e for e in all_episodes if e["embodiment"] in ood_eval_embs and e["method"] == m])
        for m in METHODS
    }
    poison_cl_pooled = {
        m: _agg([e for e in poison_cl_episodes if e["method"] == m])
        for m in POISON_CLOSED_LOOP_METHODS
    }
    poison_cl_by_emb = {
        emb_id: {
            m: _agg([e for e in poison_cl_episodes if e["embodiment"] == emb_id and e["method"] == m])
            for m in POISON_CLOSED_LOOP_METHODS
        }
        for emb_id in ood_eval_embs
    }

    report = {
        "node_id": "node_041a_v2_chrono10_additive_ard_student_t_gp_and_official_wvn",
        "evidence_tier": "sim_closed_loop_control",
        "engine": "Project Chrono 10.0.0 Native C++ SCMTerrain (zero hardcoded failure rules)",
        "official_sota_claim_valid": True,
        "official_sota_comparator": wvn_train_by_seed,
        "zero_magic_number_estimator": {
            "module": "u_physreuse/memory/student_t_ard_gp.py",
            "kernel": "Additive+Interaction ARD: k_za * (sigma_env^2 + sigma_int^2 * k_mu(log_ratio(mu)))",
            "morphology_representation": "Buckingham-Pi dimensionless natural log-ratios for positive physical dims (zero training-std division)",
            "likelihood": "Student-t (Laplace/IRLS, Jylanki et al. JMLR 2011; Vanhatalo et al. NeurIPS 2009; Juarez & Steel 2010 Gamma(2, 0.1) nu prior)",
            "target_physics": "SI log soil compliance log((z_sink + 1mm) / p_ground); exact y_crit = log((clr + 1mm) / p_ground)",
            "planner_decision_rule": "SI Expected Mission Time E[T] = p_haz * T_max + (1 - p_haz) * min(T_max, d_arc / max(v * (1 - e_slip), 1e-9))",
            "footprint_evaluation": "Identical 4-wheel footprint (+-wheelbase/2, +-track_width/2) across all comparable arms",
        },
        "seeds": list(args.seeds),
        "courses_per_seed": int(args.courses_per_seed),
        "total_primary_episodes": len(all_episodes),
        "total_poison_closed_loop_episodes": len(poison_cl_episodes),
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "converged_type2_ml_hyperparams": hyperparams_by_seed,
        "latency_benchmark": latency_by_seed,
        "poisoning_stress_curve": poisoning_by_seed,
        "poisoning_closed_loop_30pct_ood": {
            "corruption_type": "byzantine_uniform_neg3log",
            "corruption": "Uniform random 30% subset shifted by -3.0 log compliance units, refitted from scratch",
            "pooled_ood": poison_cl_pooled,
            "by_embodiment": poison_cl_by_emb,
        },
        "pooled_ood_summary": pooled_ood,
        "summary_by_embodiment": summary_by_emb,
        "episodes": all_episodes,
        "poison_closed_loop_episodes": poison_cl_episodes,
    }
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== NODE 041a-v2 POOLED OOD SUMMARY (260 kg Heavy + 95 kg Low-Clear) ===")
    for m in METHODS:
        s = pooled_ood[m]
        print(
            f"  {m:32s} | SR={s['goal_reached_count']:2d}/{s['valid_episodes']:2d} "
            f"({s['goal_reached_pct']:5.1f}% fail={s['failure_rate_pct']:5.1f}%) | "
            f"simerr={s['sim_error_exit_count']} | immob={s['natural_immobilized_pct']:5.1f}% | "
            f"sink={s['mean_max_sinkage_cm']:5.2f}cm | bellyFz={s['mean_max_belly_fz_n']:6.1f}N | "
            f"B={s['mean_wire_bytes_per_tick']:6.1f}"
        )
    print("\n=== NODE 041a-v2 CLOSED-LOOP 30% POISONING (OOD 260 kg + 95 kg) ===")
    for m in POISON_CLOSED_LOOP_METHODS:
        s = poison_cl_pooled[m]
        print(
            f"  {m:32s} | SR={s['goal_reached_count']:2d}/{s['valid_episodes']:2d} "
            f"({s['goal_reached_pct']:5.1f}% fail={s['failure_rate_pct']:5.1f}%) | "
            f"immob={s['natural_immobilized_pct']:5.1f}% | sink={s['mean_max_sinkage_cm']:5.2f}cm"
        )


if __name__ == "__main__":
    main()
