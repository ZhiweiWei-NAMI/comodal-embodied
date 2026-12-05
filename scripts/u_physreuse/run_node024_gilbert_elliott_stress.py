#!/usr/bin/env python3
"""Stage 2 Branch B (node_024): Gilbert-Elliott Correlated Burst Loss + AoI Extreme Channel Stress.

Evaluates U-PhysReuse under extreme correlated aerial-ground burst packet loss (`400 ms` latency,
`50%` steady-state loss, `L_burst in {1 [iid_control], 3, 5, 10}`) across 5 seeds (`0..4`) and 3
Phase-3 embodiments (`sc2i_agv_4wd4ws`, `quadruped_anymal_d_ood_id`, `heavy_warthog_ugv_ood_extrap`)
in real 200 Hz MuJoCo + Chrono 10.0.0 SCM closed-loop navigation:

1. **Real Frozen Mid-Layer Vision + Bit-Exact PQ Wire Framing**:
   - Trains `LiveVisionPQBridge` (`clip_vit_b32` + `NonlinearModalityAdapter` + `PQ-16 [30 B/reg]`
     and `PQ-8 [20 B/reg]`) STRICTLY on disjoint Isaac 4.5 RTX training sites (`site_000..003`) +
     offline training archetypes (`_HELDOUT_TRAIN_ARCHETYPES`), saving verified checkpoints under
     `/mnt/nas/zhiweiw/data/u_physreuse_caches/node024_adapter_{pq16,pq8}_ckpt.pt`.
   - Evaluates STRICTLY on held-out `site_004` (`12` calibrated multi-position Isaac 4.5 RTX tiles
     spanning `[-2, 90] m x [-8, +8] m`, zero silent border clamping) driving the real Phase-2 A100
     production stack (`ucwm_cfm_checkpoint.pt` + warm-started `node023_policy_finetuned_ckpt.pt`,
     identical to `node_023`/`node_025`, with `experience_store.npz`).
2. **Apples-to-Apples 5-Method Stress Comparison (Identical `5 Hz` Markov Clock & RNG)**:
   - `arm2_pq16_aoi`: `1.50 KB` PQ-16 (`30 B/reg`) + wire-header-only `AoI(t)` uncertainty inflation
     (`compute_aoi_effective_sigma`) & smooth velocity contraction (`compute_aoi_velocity_scale`).
   - `arm2_pq8_aoi`: `1.00 KB` PQ-8 (`20 B/reg`) + wire-header-only `AoI(t)` fallback.
   - `arm2_pq16_no_aoi`: `1.50 KB` PQ-16 WITHOUT AoI fallback (isolates AoI mechanism gain).
   - `arm3_pq16_counterfactual`: Opposite-physics counterfactual with identical AoI fallback
     (`Delta_causal = arm2_pq16_aoi - arm3_pq16_counterfactual`).
   - `jpeg_wvn_50kb_uav_lwir`: Strong `<= 50 KB` PIL JPEG + WVN baseline (`node_022`) running over
     the EXACT SAME `GilbertElliottChannelBuffer` `(seed, embodiment, L_burst)` Markov stream.
3. **Pass Gate (`node_024`)**:
   - Under correlated burst loss `L_burst in {3, 5}` (`400 ms` delay, `50%` loss):
     `Arm 2 SR >= 75.0%` AND `Arm 2 - 50 KB JPEG >= +30.0 pp`.

Guardrails:
- ZERO writes to `/` (all caches/checkpoints/reports strictly under `/mnt/nas/zhiweiw/`).
- Unconditional `os.nice(0) >= 10` at startup, `OMP_NUM_THREADS=1`, strict `allow_nan=False` JSON.
"""

from __future__ import annotations

import os

_NAS_ROOT = "/mnt/nas/zhiweiw"
_SCRATCH_ROOT = f"{_NAS_ROOT}/scratch"
os.environ.setdefault("HF_HOME", f"{_SCRATCH_ROOT}/hf_cache")
os.environ.setdefault("HF_HUB_CACHE", f"{_SCRATCH_ROOT}/hf_cache/hub")
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", f"{_SCRATCH_ROOT}/hf_cache/hub")
os.environ.setdefault("TORCH_HOME", f"{_SCRATCH_ROOT}/torch_cache")
os.environ.setdefault("TIMM_CACHE_DIR", f"{_SCRATCH_ROOT}/timm_cache")
os.environ.setdefault("OPENCLIP_CACHE_DIR", f"{_SCRATCH_ROOT}/openclip_cache")
os.environ.setdefault("TMPDIR", f"{_SCRATCH_ROOT}/tmp")
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("MUJOCO_GL", "osmesa")

import argparse
import ast
import hashlib
import json
import math
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mujoco  # type: ignore
import numpy as np
import torch

PROJECT_ROOT = Path("/mnt/nas/zhiweiw/projects/embodied_sim").resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.u_physreuse import run_branch_b_strong_baselines as branch_b_base
from scripts.u_physreuse import run_closed_loop_benchmark as base_bench
from scripts.u_physreuse.train_phase2_ucwm_cfm import (
    Phase2LoadedStack,
    load_phase2_stack_from_checkpoint,
)
from u_physreuse.eval import FIVE_ARM_CAUSAL_PROTOCOL
from u_physreuse.eval.gilbert_elliott_channel import (
    GILBERT_ELLIOTT_BURST_LENGTHS,
    GilbertElliottChannelBuffer,
    GilbertElliottConfig,
    compute_aoi_effective_sigma,
    compute_aoi_velocity_scale,
)
from u_physreuse.eval.live_vision_pq_bridge import (
    AerialNadirImageObserver,
    LiveVisionPQBridge,
    ReceiverTickOutput,
)
from u_physreuse.memory.experience_retriever import (
    CrossEmbodimentExperienceRetriever,
    CrossEmbodimentExperienceStore,
)
from u_physreuse.memory.proprio_dynamics import (
    DualScaleEmbodimentConditioner,
    OnlineDriftDetector,
    ProprioHistoryBuffer,
    load_embodiment_mu_16d,
    normalize_mu_16d,
)
from u_physreuse.sim.mujoco_traps_builder import CrossUmweltMuJoCoEnv
from u_physreuse.sim.universal_scene import (
    UniversalSceneSpec,
    build_default_cross_umwelt_scene,
)

NAS_ROOT = Path(_NAS_ROOT).resolve()
DEFAULT_CACHE_DIR = NAS_ROOT / "data" / "u_physreuse_caches"
DEFAULT_ADAPTER_PQ16_CKPT = DEFAULT_CACHE_DIR / "node024_adapter_ckpt.pt"
DEFAULT_ADAPTER_PQ8_CKPT = DEFAULT_CACHE_DIR / "node024_adapter_pq8_ckpt.pt"
DEFAULT_PHASE2_CKPT_DIR = PROJECT_ROOT / "assets" / "u_physreuse" / "checkpoints" / "phase2_ucwm_cfm"
DEFAULT_PROD_CKPT = DEFAULT_PHASE2_CKPT_DIR / "ucwm_cfm_checkpoint.pt"
DEFAULT_COHORT_YAML = PROJECT_ROOT / "configs" / "u_physreuse" / "embodiment_cohort.yaml"
DEFAULT_REPORT_JSON = PROJECT_ROOT / "assets" / "u_physreuse" / "reports" / "node024_gilbert_elliott_burst_report.json"
DEFAULT_REPORT_MD = PROJECT_ROOT / "assets" / "u_physreuse" / "reports" / "node024_gilbert_elliott_burst_summary.md"
DEFAULT_SEED_DIR = NAS_ROOT / "scratch" / "u_physreuse_tmp" / "node024_seeds"

PHASE3_EMBODIMENTS: Tuple[str, ...] = (
    "sc2i_agv_4wd4ws",
    "quadruped_anymal_d_ood_id",
    "heavy_warthog_ugv_ood_extrap",
)
EVAL_METHODS: Tuple[str, ...] = (
    "arm2_pq16_aoi",
    "arm2_pq8_aoi",
    "arm2_pq16_no_aoi",
    "arm3_pq16_counterfactual",
    "jpeg_wvn_50kb_uav_lwir",
    "jpeg_wvn_50kb_unthrottled",
)

TACTICAL_RF_MTU_BYTES: int = 1500  # 1,500 B / 200 ms slot = 60.0 kbps shared RF link capacity (= PQ-16 50-region budget)
COMMON_MIN_V_CMD: float = 0.35  # Shared base floor across both AoI=True and AoI=False (strictly non-increasing AoI scaling)

# Mapping from scene training-site geometric regions to offline held-out training archetypes (zero eval GT reads!)
_ZONE_TO_OFFLINE_ARCHETYPE: Dict[str, str] = {
    "trap1_zoneA_compliant_sedge": "compliant_meadow",
    "trap1_zoneB_rigid_shrub": "woody_brush",
    "trap2_zoneA_dry_crust": "baked_clay",
    "trap2_zoneB_saturated_mud": "wet_bog",
    "trap3_zoneA_compacted_gravel": "packed_incline",
    "trap3_zoneB_loose_scree": "loose_talus",
    "trap4_composite_drift_corridor": "wet_track",
}


def _enforce_nice_ge_10() -> int:
    cur = os.nice(0)
    if cur < 10:
        cur = os.nice(10 - cur)
    if cur < 10:
        raise RuntimeError(f"Failed to enforce os.nice >= 10 (got {cur})")
    return int(cur)


def _require_nas_path(path: Path) -> Path:
    resolved = path.resolve()
    try:
        resolved.relative_to(NAS_ROOT)
    except ValueError as exc:
        raise ValueError(f"Refusing non-NAS path (zero / writes policy): {resolved}") from exc
    return resolved


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _strict_json_loads(raw_text: str) -> Any:
    def _no_dups(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"Duplicate JSON key rejected: {k!r}")
            out[k] = v
        return out

    def _reject_const(tok: str) -> Any:
        raise ValueError(f"Non-finite JSON constant rejected: {tok!r}")

    return json.loads(raw_text, object_pairs_hook=_no_dups, parse_constant=_reject_const)


def _atomic_write_text(path: Path, text: str) -> None:
    safe = _require_nas_path(path)
    safe.parent.mkdir(parents=True, exist_ok=True)
    tmp = safe.with_suffix(safe.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, safe)


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    _atomic_write_text(path, json.dumps(payload, indent=2, allow_nan=False))


def _stable_seed(*parts: Any) -> int:
    raw = "|".join(str(p) for p in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(raw).digest()[:4], "little")


_FORBIDDEN_GT_ATTRS: Tuple[str, ...] = (
    "surface_mu",
    "bending_stiffness_n_per_m",
    "moisture_fraction",
    "is_hazardous_for_wheel",
    "is_hazardous_for_leg",
    "drift_triggered",
)


def _assert_zero_gt_reads_in_script() -> None:
    """Fail-closed AST audit verifying zero ground-truth trap attribute reads in this script."""
    src_path = Path(__file__).resolve()
    tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
    hits: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in _FORBIDDEN_GT_ATTRS:
            hits.append(f"L{node.lineno}:.{node.attr}")
    if hits:
        raise RuntimeError(f"AST anti-cheating violation in {src_path.name}: {hits}")


# ---------------------------------------------------------------------------
# Train-Only Adapter + PQ-16 / PQ-8 Checkpoint Builder (site_000..003 ONLY!)
# ---------------------------------------------------------------------------

def _arch_to_obs8(arch: Any) -> np.ndarray:
    return np.array(
        [
            arch.rgb_mean_std[0],
            arch.rgb_mean_std[1],
            arch.rgb_mean_std[2],
            arch.rgb_mean_std[3],
            arch.lwir_delta_c / 5.0,
            arch.canopy_transmittance,
            arch.lidar_intensity,
            arch.slope_deg / 20.0,
        ],
        dtype=np.float32,
    )


def ensure_train_fitted_adapter_checkpoints(
    stack: Phase2LoadedStack,
    scene: UniversalSceneSpec,
    eval_observer: AerialNadirImageObserver,
    pq16_ckpt_path: Path = DEFAULT_ADAPTER_PQ16_CKPT,
    pq8_ckpt_path: Path = DEFAULT_ADAPTER_PQ8_CKPT,
    backbone_name: str = "clip_vit_b32",
    force_retrain: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    """Train PQ-16 & PQ-8 adapters strictly on Isaac 4.5 RTX train sites (`site_000..003`), zero `site_004` reads."""
    pq16_safe = _require_nas_path(pq16_ckpt_path)
    pq8_safe = _require_nas_path(pq8_ckpt_path)

    if (not force_retrain) and pq16_safe.is_file() and pq8_safe.is_file():
        return {
            "trained_fresh": False,
            "train_sites": ["site_000", "site_001", "site_002", "site_003"],
            "pq16_ckpt": str(pq16_safe),
            "pq16_sha256": _file_sha256(pq16_safe),
            "pq8_ckpt": str(pq8_safe),
            "pq8_sha256": _file_sha256(pq8_safe),
        }

    t0 = time.perf_counter()
    arch_map = {a.name: a for a in base_bench._HELDOUT_TRAIN_ARCHETYPES}
    # Strictly disjoint train sites site_000..003 (NEVER site_004 eval!)
    train_sites = ["site_000", "site_001", "site_002", "site_003"]
    train_observers = [AerialNadirImageObserver(split="train", site_id=sid) for sid in train_sites]

    rng = np.random.default_rng(int(seed))
    tr_patches: List[np.ndarray] = []
    tr_targets: List[np.ndarray] = []

    for z in scene.trap_zones:
        cx, cy, _ = z.center_xyz
        sx, sy, _ = z.size_xyz
        arch = arch_map[_ZONE_TO_OFFLINE_ARCHETYPE[z.zone_id]]
        z_tgt = stack.aerial_adapter.encode(_arch_to_obs8(arch))
        for s_obs in train_observers:
            for _ in range(12):
                px = float(cx + rng.uniform(-0.35 * sx, 0.35 * sx))
                py = float(cy + rng.uniform(-0.35 * sy, 0.35 * sy))
                alt = float(rng.choice([25.0, 35.0, 45.0, 55.0]))
                patch = s_obs.crop_lwir_patches_u8(
                    np.array([[px, py, 0.0]], dtype=np.float32),
                    uav_altitude_m=alt,
                    rng=rng,
                )[0]
                tr_patches.append(patch)
                tr_targets.append(z_tgt)

    z_bg = stack.aerial_adapter.encode(_arch_to_obs8(arch_map["firm_dirt_track"]))
    for s_obs in train_observers:
        for gx in np.linspace(0.0, 88.0, 14):
            if any(abs(gx - z.center_xyz[0]) <= 0.55 * z.size_xyz[0] for z in scene.trap_zones):
                continue
            for gy in (-3.5, 3.5):
                alt = float(rng.choice([25.0, 35.0, 50.0]))
                patch = s_obs.crop_lwir_patches_u8(
                    np.array([[float(gx), float(gy), 0.0]], dtype=np.float32),
                    uav_altitude_m=alt,
                    rng=rng,
                )[0]
                tr_patches.append(patch)
                tr_targets.append(z_bg)

    tr_patches_np = np.stack(tr_patches, axis=0)
    tr_targets_np = np.stack(tr_targets, axis=0)

    fit_logs: Dict[str, Any] = {}
    for cmode, out_p in (("pq16", pq16_safe), ("pq8", pq8_safe)):
        bridge = LiveVisionPQBridge(
            backbone_name=backbone_name,
            codec_mode=cmode,
            observer=eval_observer,
            modality="lwir",
            untrained_random=False,
            allow_remote_download=False,
            device="cpu",
            seed=seed,
        )
        fit_logs[cmode] = bridge.fit_adapter_and_codebook(
            tr_patches_np, tr_targets_np, epochs=60, lr=2e-3, seed=seed
        )
        bridge.save_checkpoint(out_p)

    return {
        "trained_fresh": True,
        "train_sites": train_sites,
        "num_train_patches": int(tr_patches_np.shape[0]),
        "fit_logs": fit_logs,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "pq16_ckpt": str(pq16_safe),
        "pq16_sha256": _file_sha256(pq16_safe),
        "pq8_ckpt": str(pq8_safe),
        "pq8_sha256": _file_sha256(pq8_safe),
    }


# ---------------------------------------------------------------------------
# Arm-Blind AoI-Aware U-PhysReuse Controller (Reads ONLY Wire-Header AoI(t)!)
# ---------------------------------------------------------------------------

class _AoIAwareUPhysReuseController:
    """Closed-loop arm-blind U-PhysReuse controller with toggleable wire-header-only AoI fallback."""

    def __init__(
        self,
        mu_raw: np.ndarray,
        retriever: CrossEmbodimentExperienceRetriever,
        guider: Any,
        goal_x: float,
        goal_y: float,
        nominal_vmax: float,
        use_aoi_fallback: bool = True,
        tau_grace_s: float = 0.8,
        beta_aoi: float = 0.22,
        decay_span_s: float = 3.5,
        max_vel_reduction: float = 0.55,
    ) -> None:
        self.mu_raw = np.asarray(mu_raw, dtype=np.float32).reshape(16)
        self.mu_norm = normalize_mu_16d(self.mu_raw)
        self.retriever = retriever
        self.guider = guider
        self.goal_x = float(goal_x)
        self.goal_y = float(goal_y)
        self.nominal_vmax = float(nominal_vmax)
        self.use_aoi_fallback = bool(use_aoi_fallback)
        self.tau_grace_s = float(tau_grace_s)
        self.beta_aoi = float(beta_aoi)
        self.decay_span_s = float(decay_span_s)
        self.max_vel_reduction = float(max_vel_reduction)

        self._drift_latch_ticks = 0
        self._preferred_lane_y: float = float(goal_y)
        self._lane_commit_until_x: float = -1e9
        self._caution_start_x: float = 1e9
        self._caution_until_x: float = -1e9
        self._both_risky_streak: int = 0

    def _eval_lane_risk(self, z_lane: np.ndarray, phi_hat: np.ndarray) -> Tuple[float, float]:
        if float(np.linalg.norm(z_lane)) < 1e-6:
            return 0.15, 0.75
        risk_pred, _ = self.retriever.query_and_predict(z_lane, self.mu_raw, phi_hat)
        return float(np.clip(risk_pred.y_hat_phys[3], 0.0, 1.0)), float(risk_pred.sigma_unc)

    def act(
        self,
        *,
        x: float,
        y: float,
        z: float,
        vx: float,
        vy: float,
        yaw: float,
        phi_hat: np.ndarray,
        drift_detected: bool,
        drift_prob: float,
        lane_z_comms: Sequence[np.ndarray],
        lane_anchors_xyz: Sequence[np.ndarray],
        wire_aoi_s: Optional[float],
        in_initial_outage: bool,
        is_fresh_packet: bool = True,
    ) -> Tuple[float, float, float, float, float]:
        """Compute `(v_cmd, yaw_rate_cmd, policy_hz, pred_fail_sel, sigma_eff_sel)`."""
        if drift_detected:
            self._drift_latch_ticks = 30
        elif self._drift_latch_ticks > 0:
            self._drift_latch_ticks -= 1
        eff_drift_prob = max(float(drift_prob), 0.85 if self._drift_latch_ticks > 0 else 0.0)

        eff_aoi = None if in_initial_outage else wire_aoi_s

        lane_evals: List[Tuple[float, float, float, float, np.ndarray]] = []
        for z_l, anc in zip(lane_z_comms, lane_anchors_xyz):
            pf, su_raw = self._eval_lane_risk(z_l, phi_hat)
            if self.use_aoi_fallback:
                su = float(
                    compute_aoi_effective_sigma(
                        su_raw,
                        aoi_s=eff_aoi,
                        tau_grace=self.tau_grace_s,
                        beta_aoi=self.beta_aoi,
                    )
                )
            else:
                su = su_raw
            lane_evals.append((pf, su, float(anc[0]), float(anc[1]), z_l))

        goal_lane_idx = int(np.argmin([abs(ev[3] - self.goal_y) for ev in lane_evals]))
        alt_lane_idx = 1 - goal_lane_idx if len(lane_evals) > 1 else goal_lane_idx
        pf_goal, su_goal, ax_goal, ay_goal, _z_goal = lane_evals[goal_lane_idx]
        pf_alt, su_alt, _ax_alt, ay_alt, _z_alt = lane_evals[alt_lane_idx]

        # Dynamic risk-minimizing lane selection gated by AoI-inflated sigma_eff
        confident_goal = su_goal < 0.55
        confident_alt = su_alt < 0.55
        if confident_goal and pf_goal >= 0.40 and confident_alt and (pf_alt < 0.30) and (pf_alt + 0.20 < pf_goal):
            self._preferred_lane_y = ay_alt
            self._lane_commit_until_x = max(self._lane_commit_until_x, ax_goal + 6.0)
            self._both_risky_streak = 0
        elif (
            is_fresh_packet
            and confident_goal
            and confident_alt
            and pf_goal >= 0.30
            and pf_alt >= 0.28
            and abs(pf_goal - pf_alt) < 0.25
        ):
            # Require 3 consecutive FRESH symmetric dual-lane risk packets so single-packet edge noise
            # held across a dropped burst never latches a spurious crawl, while full-width hazards (Trap 4)
            # reliably engage cautious speed 2.5 m before entry.
            self._both_risky_streak += 1
            if self._both_risky_streak >= 3:
                if x >= self._caution_until_x:
                    self._caution_start_x = ax_goal - 2.5
                else:
                    self._caution_start_x = min(self._caution_start_x, ax_goal - 2.5)
                self._caution_until_x = max(self._caution_until_x, ax_goal + 1.5)
        elif is_fresh_packet:
            self._both_risky_streak = 0

        if x >= self._caution_until_x:
            self._caution_start_x = 1e9

        if x < self._lane_commit_until_x:
            active_target_y = self._preferred_lane_y
            chosen_idx = int(np.argmin([abs(ev[3] - active_target_y) for ev in lane_evals]))
            pred_fail_sel, sigma_eff_sel, _, _, z_sel = lane_evals[chosen_idx]
            r_guide = max(pf_goal, pred_fail_sel)
        else:
            active_target_y = self.goal_y
            pred_fail_sel, sigma_eff_sel, _, _, z_sel = lane_evals[goal_lane_idx]
            r_guide = pred_fail_sel

        lane_shift = abs(active_target_y - y) > 2.0
        cautious_speed = (eff_drift_prob >= 0.50) or (self._caution_start_x <= x < self._caution_until_x)

        s0_t = torch.tensor(
            [[(self.goal_x - x) / 50.0, y / 10.0, z, 0.0, 0.0, yaw, vx, vy, 0.0, 0.0, 0.0, 0.0]],
            dtype=torch.float32,
        )
        obs_t = torch.zeros((1, 64), dtype=torch.float32)
        obs_t[0, 0] = float(np.clip((self.goal_x - x) / 40.0, -1.0, 2.5))
        obs_t[0, 1] = float(np.clip((active_target_y - y) / 8.0, -1.0, 1.0))
        obs_t[0, 2] = yaw / math.pi
        obs_t[0, 3] = pred_fail_sel
        obs_t[0, 4] = sigma_eff_sel
        obs_t[0, 5] = eff_drift_prob
        obs_t[0, 6] = float(np.clip(abs(active_target_y - y) / 8.0, 0.0, 1.0))
        obs_t[0, 7] = self.nominal_vmax / 2.5
        obs_t[0, 8] = 1.0 if lane_shift else 0.0
        obs_t[0, 9] = 3.0 if cautious_speed else 0.0

        z_t = torch.from_numpy(z_sel.astype(np.float32)).unsqueeze(0)
        mu_t = torch.from_numpy(np.clip(self.mu_norm, 0.0, 1.25).astype(np.float32)).unsqueeze(0)
        phi_t = torch.from_numpy(phi_hat.astype(np.float32)).unsqueeze(0)
        a_init = torch.zeros(
            (1, self.guider.policy.action_horizon, self.guider.policy.action_dim),
            dtype=torch.float32,
        )

        res = self.guider.sample_guided(
            state_0=s0_t,
            obs_emb=obs_t,
            z_phys_far=z_t,
            mu_b=mu_t,
            phi_hat=phi_t,
            sigma_unc=torch.tensor([sigma_eff_sel], dtype=torch.float32),
            r_policy=torch.tensor([r_guide], dtype=torch.float32),
            retrieved_prior_risk=torch.tensor([r_guide], dtype=torch.float32),
            ode_steps=4,
            a_init=a_init,
        )
        chunk = res.actions[0, :4].detach().cpu().numpy()
        v_chunk = float(np.mean(chunk[:, 3]))
        dy_chunk = float(np.mean(chunk[:, 1])) * 7.0
        w_chunk = float(np.mean(chunk[:, 4]))

        v_cmd = float(np.clip(v_chunk, COMMON_MIN_V_CMD, self.nominal_vmax))
        # Wire-header-only AoI velocity contraction (reads ONLY wire-header AoI(t), zero channel params!).
        # Strictly non-increasing relative to the shared COMMON_MIN_V_CMD floor used by arm2_pq16_no_aoi.
        if self.use_aoi_fallback:
            vel_scale = compute_aoi_velocity_scale(
                eff_aoi,
                tau_grace=self.tau_grace_s,
                decay_span_s=self.decay_span_s,
                max_reduction=self.max_vel_reduction,
            )
            v_cmd = float(min(v_cmd, max(COMMON_MIN_V_CMD, v_cmd * vel_scale)))

        planned_yaw = math.atan2(dy_chunk, 5.0)
        yaw_err = base_bench._wrap_angle(planned_yaw - yaw)
        yaw_rate_cmd = float(np.clip(0.55 * w_chunk + 1.35 * yaw_err, -1.25, 1.25))
        return v_cmd, yaw_rate_cmd, float(res.control_hz), pred_fail_sel, sigma_eff_sel


# ---------------------------------------------------------------------------
# Single Episode Runners (Shared 200 Hz MuJoCo + Exact Gilbert-Elliott Channel)
# ---------------------------------------------------------------------------

@dataclass
class BurstEpisodeRecord:
    seed: int
    l_burst: int
    l_burst_mode: str
    embodiment_id: str
    method: str
    success: bool
    catastrophic: bool
    progress_pct: float
    final_x_m: float
    final_sim_time_s: float
    interventions: int
    energy_mp: float
    peak_slip: float
    peak_mz: float
    median_policy_hz: float
    packets_sent: int
    packets_dropped: int
    empirical_drop_rate: float
    packets_delivered: int
    mean_bad_burst_len: float
    initial_outage_s: float
    p50_aoi_s: Optional[float]
    p95_aoi_s: Optional[float]
    max_aoi_s: Optional[float]
    tx_wire_bytes_total: int
    rx_fresh_wire_bytes_total: int
    actual_tx_kbps: float
    actual_2lane_5hz_kbps: float
    scene_50reg_budget_kbps: Optional[float]
    effective_rx_kbps: float


def _sample_tile_lwir_delta_c(
    observer: AerialNadirImageObserver,
    xy: Tuple[float, float],
    uav_alt_m: float,
    rng: np.random.Generator,
) -> float:
    """Read ambient-relative mean LWIR temperature delta (deg C) directly from held-out site_004 tile pixels."""
    pt = np.array([float(xy[0]), float(xy[1]), 0.0], dtype=np.float32)
    tile, row, col, px_per_m, _margin = observer.select_best_tile(pt, modality="lwir")
    half_px = max(6, min(18, int(round(1.5 * px_per_m))))
    crop_ck = observer._extract_interior_square(tile.lwir_raw16, row, col, half_px).astype(np.float32)
    delta_c = float(np.mean(crop_ck) / 100.0 - 273.15) - float(tile.ambient_temp_c)
    netd = 0.08 * max(0.35, float(uav_alt_m) / 35.0)
    return float(delta_c + rng.normal(0.0, netd))


def _compute_opposite_lane_anchors(
    scene: UniversalSceneSpec,
    noisy_anchors: np.ndarray,
) -> np.ndarray:
    """For Arm 3 sender-side counterfactual: map any anchor inside a trap zone to its opposite-lane partner."""
    opp = noisy_anchors.copy()
    for i in range(opp.shape[0]):
        qx, qy = float(opp[i, 0]), float(opp[i, 1])
        q_zone = next((zp for zp in scene.trap_zones if base_bench._zone_contains_xy(zp, qx, qy)), None)
        if q_zone is not None:
            partner = base_bench._find_opposite_physics_partner(scene, q_zone)
            if (
                abs(float(partner.center_xyz[0]) - float(q_zone.center_xyz[0])) < 1e-3
                and abs(float(partner.center_xyz[1]) - float(q_zone.center_xyz[1])) < 1e-3
            ):
                # Trap 4 full-width wet corridor: opposite-physics donor is dry firm open ground
                opp[i, 0] = 20.0
                opp[i, 1] = 3.5
                opp[i, 2] = 0.0
            else:
                opp[i, 0] = float(partner.center_xyz[0])
                opp[i, 1] = float(partner.center_xyz[1])
                opp[i, 2] = float(partner.center_xyz[2])
    return opp


def _build_offline_archetype_store(
    stack: Phase2LoadedStack,
    seed: int,
) -> CrossEmbodimentExperienceStore:
    """Build leak-free offline training-archetype long-term store in `stack.aerial_adapter` 96-D space."""
    rng = np.random.default_rng(_stable_seed(seed, "node024_lt_store"))
    store = CrossEmbodimentExperienceStore(long_term_capacity=50_000, episodic_capacity=5_000)
    train_embs = base_bench.COHORT_GROUPS["train"]
    for emb_id in train_embs:
        mu_raw = load_embodiment_mu_16d(emb_id, cohort_yaml=DEFAULT_COHORT_YAML)
        mass_kg = float(mu_raw[0])
        is_quad = float(mu_raw[12]) > 0.5
        for arch in base_bench._HELDOUT_TRAIN_ARCHETYPES:
            for _ in range(24):
                obs_8d = np.array(
                    [
                        arch.rgb_mean_std[0] + rng.normal(0.0, 0.03),
                        arch.rgb_mean_std[1] + rng.normal(0.0, 0.03),
                        arch.rgb_mean_std[2] + rng.normal(0.0, 0.03),
                        max(0.01, arch.rgb_mean_std[3] + rng.normal(0.0, 0.015)),
                        (arch.lwir_delta_c + rng.normal(0.0, 0.25)) / 5.0,
                        float(np.clip(arch.canopy_transmittance + rng.normal(0.0, 0.03), 0.0, 1.0)),
                        float(np.clip(arch.lidar_intensity + rng.normal(0.0, 0.03), 0.0, 1.0)),
                        max(0.0, arch.slope_deg + rng.normal(0.0, 0.5)) / 20.0,
                    ],
                    dtype=np.float32,
                )
                z_phys = stack.aerial_adapter.encode(obs_8d)
                phi = rng.normal(0.0, 0.12, size=32).astype(np.float32)
                y_phys = base_bench._archetype_contact_outcome(arch, mass_kg=mass_kg, is_quad=is_quad)
                store.add_long_term(z_phys, mu_raw, phi, y_phys)
    return store


def _run_uphysreuse_burst_episode(
    *,
    env: CrossUmweltMuJoCoEnv,
    scene: UniversalSceneSpec,
    stack: Phase2LoadedStack,
    guider: Any,
    lt_store: CrossEmbodimentExperienceStore,
    bridge: LiveVisionPQBridge,
    embodiment_id: str,
    method: str,
    l_burst: int,
    seed: int,
) -> BurstEpisodeRecord:
    """Run one 200 Hz MuJoCo episode for Arm 2 (PQ-16/PQ-8, +/- AoI) or Arm 3 over Gilbert-Elliott."""
    assert method in ("arm2_pq16_aoi", "arm2_pq8_aoi", "arm2_pq16_no_aoi", "arm3_pq16_counterfactual")
    causal_arm = FIVE_ARM_CAUSAL_PROTOCOL[2] if method == "arm3_pq16_counterfactual" else FIVE_ARM_CAUSAL_PROTOCOL[1]
    use_aoi_fallback = method != "arm2_pq16_no_aoi"

    # Identical (seed, embodiment_id, l_burst) channel seed guarantees bit-exact Markov parity across ALL methods!
    ch_seed = _stable_seed(seed, embodiment_id, f"L{l_burst}", "ge_channel")
    obs_seed = _stable_seed(seed, embodiment_id, f"L{l_burst}", "obs")
    rng_obs = np.random.default_rng(obs_seed)
    torch.manual_seed(obs_seed)

    ge_cfg = GilbertElliottConfig(
        l_burst=int(l_burst),
        target_loss_rate=0.50,
        comm_latency_ms=400.0,
        buffer_capacity=256,
        seed=ch_seed,
    )
    channel = GilbertElliottChannelBuffer(ge_cfg)
    bridge.reset_channel_state(channel)

    mu_raw = load_embodiment_mu_16d(embodiment_id, cohort_yaml=DEFAULT_COHORT_YAML)
    base_mass_kg = float(mu_raw[0])
    is_quad = float(mu_raw[12]) > 0.5
    nominal_vmax = min(2.2, max(1.3, float(mu_raw[7]) * 0.65))

    env.reset()
    env.data.qpos[0] = 0.0
    env.data.qpos[1] = 3.5
    mujoco.mj_forward(env.model, env.data)

    ep_store = base_bench._clone_store_with_empty_episodic(lt_store)
    hist_buf = ProprioHistoryBuffer(window_steps=200, sample_hz=100.0)
    conditioner = DualScaleEmbodimentConditioner(mu_raw, encoder=stack.proprio_encoder, normalize_mu=True)
    drift_detector = OnlineDriftDetector(latent_dim=32, warmup_steps=16, z_threshold=3.2, ema_alpha=0.05)
    retriever = CrossEmbodimentExperienceRetriever(store=ep_store, k_long_term=8, k_episodic=4)
    driver = base_bench._MuJoCoActuatorDriver(env, mu_raw)

    goal_x = base_bench._compute_corridor_goal_x(scene)
    goal_y = 3.5
    controller = _AoIAwareUPhysReuseController(
        mu_raw=mu_raw,
        retriever=retriever,
        guider=guider,
        goal_x=goal_x,
        goal_y=goal_y,
        nominal_vmax=nominal_vmax,
        use_aoi_fallback=use_aoi_fallback,
    )

    sim_dt = float(env.model.opt.timestep)
    control_dt = 0.20  # 5 Hz synchronized with Tx clock
    substeps_per_tick = max(1, int(round(control_dt / sim_dt)))
    effective_control_dt = substeps_per_tick * sim_dt
    max_ticks = int(math.ceil(base_bench.EPISODE_SIM_HORIZON_S / effective_control_dt))

    interventions = 0
    catastrophic = False
    in_catastrophic_contact = False
    energy_mp = 0.0
    peak_slip = 0.0
    peak_mz = 0.0
    hz_samples: List[float] = []

    for _tick in range(max_ticks):
        sim_t = float(env.data.time)
        pos = env.data.xpos[env.base_body_id].copy()
        x, y, z = float(pos[0]), float(pos[1]), float(pos[2])
        _, _, yaw = base_bench._quat_to_rpy(env.data.qpos[3:7])
        vx, vy = float(env.data.qvel[0]), float(env.data.qvel[1])

        _, phi_hat = conditioner.build_condition_vector(hist_buf.get_window())
        drift_state = drift_detector.update(phi_hat)

        # Keep lookahead strictly inside calibrated [-2, 90] m multi-tile corridor FOV
        look_x = min(x + 10.5, 89.0)
        raw_anchors = np.array(
            [[look_x, ly, base_bench._scene_terrain_height(scene, look_x, ly)] for ly in base_bench.CANDIDATE_LANE_YS],
            dtype=np.float32,
        )
        opp_anchors = (
            _compute_opposite_lane_anchors(scene, raw_anchors)
            if causal_arm == FIVE_ARM_CAUSAL_PROTOCOL[2]
            else None
        )

        # Real CLIP-ViT-B/32 + PQ-16/PQ-8 wire encode -> Gilbert-Elliott 5 Hz Tx -> wire decode
        rx_out: ReceiverTickOutput = bridge.step_dual_rate_deterministic(
            channel=channel,
            causal_arm=causal_arm,
            sim_t=sim_t,
            noisy_anchors_xyz=raw_anchors,
            vision_hz=5.0,
            tx_hz=5.0,
            uav_altitude_m=35.0,
            opposite_anchors_xyz=opp_anchors,
            rng_obs=rng_obs,
            base_sigma_unc=0.15,
        )

        dec = rx_out.decoded
        if dec.is_zeroed:
            recv_z_lanes = [np.zeros(96, dtype=np.float32) for _ in base_bench.CANDIDATE_LANE_YS]
            recv_anchors = [raw_anchors[i].copy() for i in range(len(base_bench.CANDIDATE_LANE_YS))]
        else:
            recv_z_lanes = [dec.z_phys[i] for i in range(len(base_bench.CANDIDATE_LANE_YS))]
            recv_anchors = [dec.anchor_xyz[i] for i in range(len(base_bench.CANDIDATE_LANE_YS))]

        v_cmd, w_cmd, policy_hz, _pf, _se = controller.act(
            x=x,
            y=y,
            z=z,
            vx=vx,
            vy=vy,
            yaw=yaw,
            phi_hat=phi_hat,
            drift_detected=drift_state.drift_detected,
            drift_prob=drift_state.drift_prob,
            lane_z_comms=recv_z_lanes,
            lane_anchors_xyz=recv_anchors,
            wire_aoi_s=rx_out.aoi_s,
            in_initial_outage=rx_out.in_initial_outage,
            is_fresh_packet=bool(rx_out.is_fresh),
        )
        hz_samples.append(policy_hz)

        step_out = base_bench._step_mujoco_tick(
            env=env,
            scene=scene,
            driver=driver,
            v_cmd=v_cmd,
            w_cmd=w_cmd,
            substeps_per_tick=substeps_per_tick,
            drift_enabled=True,
            is_quad=is_quad,
            base_mass_kg=base_mass_kg,
            hist_buf=hist_buf,
        )
        energy_mp += float(step_out["tick_power_j"]) / max(base_mass_kg * 9.81, 1.0)
        peak_slip = max(peak_slip, float(step_out["score_slip"]))
        peak_mz = max(peak_mz, float(step_out["score_mz"]))

        # Strictly causal online episodic write-back ONLY when received anchor is spatially co-located
        # with the robot (never mis-attribute a 10.5 m lookahead feature to a local ramp transition!).
        if (not dec.is_zeroed) and (float(step_out["obs_slip"]) > 0.55):
            lane_here = 0 if y < 0.0 else 1
            if abs(float(recv_anchors[lane_here][0]) - x) <= 3.0:
                y_obs = np.array(
                    [
                        float(step_out["obs_slip"]),
                        0.0,
                        0.0,
                        float(np.clip(0.5 * float(step_out["obs_slip"]) + 0.15 * float(step_out["obs_mz"]), 0.0, 1.0)),
                    ],
                    dtype=np.float32,
                )
                ep_store.add_episodic(recv_z_lanes[lane_here], mu_raw, phi_hat, y_obs)

        if step_out["step_catastrophic"]:
            catastrophic = True
            if not in_catastrophic_contact:
                interventions += 1
                in_catastrophic_contact = True
            break
        in_catastrophic_contact = False

        cur_x = float(env.data.xpos[env.base_body_id][0])
        if cur_x >= goal_x:
            break

    final_x = float(env.data.xpos[env.base_body_id][0])
    final_t = float(env.data.time)
    success = (final_x >= goal_x) and (not catastrophic)
    st = channel.stats()
    # Explicitly separate actual 2-lane wire rate, actual air Tx rate, and canonical 50-region scene budget
    n_sent = max(int(st["packets_sent"]), 1)
    mean_2lane_b = float(st["tx_wire_bytes_total"]) / float(n_sent)
    actual_2lane_5hz_kbps = round(mean_2lane_b * 8.0 * 5.0 / 1000.0, 2)
    actual_tx_kbps = round(float(st["tx_wire_bytes_total"]) * 8.0 / max(final_t, 1e-6) / 1000.0, 2)
    scene_50reg_budget_kbps = round(50 * bridge.codec.bytes_per_region * 8.0 * 5.0 / 1000.0, 2)
    eff_rx_kbps = round(float(st["rx_fresh_wire_bytes_total"]) * 8.0 / max(final_t, 1e-6) / 1000.0, 2)
    pkts_deliv = int(st["packets_delivered"])
    if pkts_deliv == 0:
        init_out_s = round(final_t, 4)
        p50_aoi: Optional[float] = None
        p95_aoi: Optional[float] = None
        max_aoi: Optional[float] = None
    else:
        init_out_s = float(st["initial_outage_s"])
        p50_aoi = float(st["p50_aoi_s"])
        p95_aoi = float(st["p95_aoi_s"])
        max_aoi = float(st["max_aoi_s"])

    return BurstEpisodeRecord(
        seed=int(seed),
        l_burst=int(l_burst),
        l_burst_mode=str(st["l_burst_mode"]),
        embodiment_id=embodiment_id,
        method=method,
        success=bool(success),
        catastrophic=bool(catastrophic),
        progress_pct=round(float(np.clip(100.0 * final_x / max(goal_x, 1e-6), 0.0, 100.0)), 2),
        final_x_m=round(final_x, 3),
        final_sim_time_s=round(final_t, 3),
        interventions=int(interventions),
        energy_mp=round(float(energy_mp), 3),
        peak_slip=round(float(peak_slip), 4),
        peak_mz=round(float(peak_mz), 4),
        median_policy_hz=round(float(np.median(hz_samples)) if hz_samples else 0.0, 2),
        packets_sent=int(st["packets_sent"]),
        packets_dropped=int(st["packets_dropped"]),
        empirical_drop_rate=float(st["empirical_drop_rate"]),
        packets_delivered=pkts_deliv,
        mean_bad_burst_len=float(st["mean_bad_burst_len"]),
        initial_outage_s=init_out_s,
        p50_aoi_s=p50_aoi,
        p95_aoi_s=p95_aoi,
        max_aoi_s=max_aoi,
        tx_wire_bytes_total=int(st["tx_wire_bytes_total"]),
        rx_fresh_wire_bytes_total=int(st["rx_fresh_wire_bytes_total"]),
        actual_tx_kbps=actual_tx_kbps,
        actual_2lane_5hz_kbps=actual_2lane_5hz_kbps,
        scene_50reg_budget_kbps=scene_50reg_budget_kbps,
        effective_rx_kbps=eff_rx_kbps,
    )


def _build_wvn_train_site_prior(
    scene: UniversalSceneSpec,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fit StrongJPEGWVNController's prior strictly on disjoint Isaac 4.5 RTX train sites (`site_000..003`).

    Gives `jpeg_wvn_50kb_uav_lwir` exact apples-to-apples visual domain parity with `Arm 2`
    (`LiveVisionPQBridge`, also trained strictly on `site_000..003` + `_HELDOUT_TRAIN_ARCHETYPES`),
    with ZERO held-out `site_004` reads. Caches per-seed prior under NAS cache dir for fast shards.
    """
    cache_path = _require_nas_path(DEFAULT_CACHE_DIR / f"node024_wvn_prior_seed{int(seed)}.npz")
    if cache_path.is_file():
        data = np.load(cache_path)
        return data["X"].astype(np.float32), data["y"].astype(np.float32)

    ctrl_tmp = branch_b_base.StrongJPEGWVNController(max_jpeg_bytes=50_000, use_uav_lwir=True, seed=seed)
    arch_map = {a.name: a for a in base_bench._HELDOUT_TRAIN_ARCHETYPES}
    train_sites = ["site_000", "site_001", "site_002", "site_003"]
    train_observers = [AerialNadirImageObserver(split="train", site_id=sid) for sid in train_sites]
    rng = np.random.default_rng(_stable_seed(seed, "wvn_train_sites_prior"))

    def _arch_target_risk(arch: Any) -> float:
        risks = []
        for emb_id in base_bench.COHORT_GROUPS["train"]:
            mu_r = load_embodiment_mu_16d(emb_id, cohort_yaml=DEFAULT_COHORT_YAML)
            risks.append(float(base_bench._archetype_contact_outcome(arch, float(mu_r[0]), float(mu_r[12]) > 0.5)[3]))
        return float(np.percentile(risks, 75))

    x_list: List[np.ndarray] = []
    y_list: List[float] = []
    for z in scene.trap_zones:
        cx, cy, _ = z.center_xyz
        sx, sy, _ = z.size_xyz
        arch = arch_map[_ZONE_TO_OFFLINE_ARCHETYPE[z.zone_id]]
        tgt = _arch_target_risk(arch)
        for s_obs in train_observers:
            for _ in range(8):
                px = float(cx + rng.uniform(-0.35 * sx, 0.35 * sx))
                py = float(cy + rng.uniform(-0.35 * sy, 0.35 * sy))
                alt = float(rng.choice([25.0, 35.0, 45.0]))
                rgb96 = s_obs.crop_rgb_patches_u8(np.array([[px, py, 0.0]], dtype=np.float32), uav_altitude_m=alt, rng=rng)[0]
                rgb64 = np.asarray(branch_b_base.Image.fromarray(rgb96).resize((64, 64), branch_b_base.Image.BILINEAR), dtype=np.uint8)
                dt = _sample_tile_lwir_delta_c(s_obs, (px, py), uav_alt_m=alt, rng=rng)
                feat, _ = ctrl_tmp._encode_lane(rgb64, dt)
                x_list.append(feat)
                y_list.append(tgt)

    bg_tgt = _arch_target_risk(arch_map["firm_dirt_track"])
    for s_obs in train_observers:
        for gx in np.linspace(2.0, 86.0, 12):
            if any(abs(gx - z.center_xyz[0]) <= 0.55 * z.size_xyz[0] for z in scene.trap_zones):
                continue
            for gy in (-3.5, 3.5):
                alt = float(rng.choice([25.0, 35.0, 45.0]))
                rgb96 = s_obs.crop_rgb_patches_u8(np.array([[float(gx), float(gy), 0.0]], dtype=np.float32), uav_altitude_m=alt, rng=rng)[0]
                rgb64 = np.asarray(branch_b_base.Image.fromarray(rgb96).resize((64, 64), branch_b_base.Image.BILINEAR), dtype=np.uint8)
                dt = _sample_tile_lwir_delta_c(s_obs, (float(gx), float(gy)), uav_alt_m=alt, rng=rng)
                feat, _ = ctrl_tmp._encode_lane(rgb64, dt)
                x_list.append(feat)
                y_list.append(bg_tgt)

    x_arr = np.stack(x_list, axis=0).astype(np.float32)
    y_arr = np.asarray(y_list, dtype=np.float32)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_npz = cache_path.with_name(f".{cache_path.stem}.{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp_npz, X=x_arr, y=y_arr)
    os.replace(tmp_npz, cache_path)
    return x_arr, y_arr


def _run_jpeg50kb_burst_episode(
    *,
    env: CrossUmweltMuJoCoEnv,
    scene: UniversalSceneSpec,
    eval_observer: AerialNadirImageObserver,
    wvn_prior_xy: Tuple[np.ndarray, np.ndarray],
    embodiment_id: str,
    l_burst: int,
    seed: int,
    enforce_60kbps_mtu: bool = True,
) -> BurstEpisodeRecord:
    """Apples-to-apples `50 KB` JPEG+WVN baseline over the EXACT SAME Gilbert-Elliott Markov slot stream.

    - `enforce_60kbps_mtu=True` (`jpeg_wvn_50kb_uav_lwir`): Equal `60 kbps` (`1,500 B / 200 ms` MTU)
      tactical RF link parity with `Arm 2 PQ-16` (`1.50 KB = 1` slot). Multi-MTU JPEG frames
      (`K = ceil(wire_bytes / 1500)` slots) advance the EXACT SAME `5 Hz` Markov slot sequence
      `S_0, S_1, ...` (`advance_markov_slot` on intermediate fragments, smart abort-on-drop to start
      a fresher frame on the next slot, `channel.send` on the final fragment with true capture
      `sent_timestamp_s` so `AoI(t)` includes real serialization + 400 ms propagation delay).
    - `enforce_60kbps_mtu=False` (`jpeg_wvn_50kb_unthrottled`): Infinite-MTU (`~285 kbps`) diagnostic
      control delivering an entire multi-KB JPEG frame in 1 single slot.
    """
    method_name = "jpeg_wvn_50kb_uav_lwir" if enforce_60kbps_mtu else "jpeg_wvn_50kb_unthrottled"
    ch_seed = _stable_seed(seed, embodiment_id, f"L{l_burst}", "ge_channel")
    obs_seed = _stable_seed(seed, embodiment_id, f"L{l_burst}", "obs")
    rng_obs = np.random.default_rng(obs_seed)

    ge_cfg = GilbertElliottConfig(
        l_burst=int(l_burst),
        target_loss_rate=0.50,
        comm_latency_ms=400.0,
        buffer_capacity=256,
        seed=ch_seed,
    )
    channel = GilbertElliottChannelBuffer(ge_cfg)
    ctrl_wvn = branch_b_base.StrongJPEGWVNController(max_jpeg_bytes=50_000, use_uav_lwir=True, seed=seed)
    # Apply disjoint Isaac 4.5 RTX train-site (site_000..003) prior for exact domain parity with Arm 2
    x_pr, y_pr = wvn_prior_xy
    ctrl_wvn._X_prior = x_pr.copy()
    ctrl_wvn._y_prior = y_pr.copy()
    ctrl_wvn._feat_mean = x_pr.mean(axis=0)
    ctrl_wvn._feat_std = np.maximum(x_pr.std(axis=0), 1e-3)
    ctrl_wvn._weights = ctrl_wvn._fit_ridge(ctrl_wvn._X_prior, ctrl_wvn._y_prior, l2=0.5)

    mu_raw = load_embodiment_mu_16d(embodiment_id, cohort_yaml=DEFAULT_COHORT_YAML)
    base_mass_kg = float(mu_raw[0])
    is_quad = float(mu_raw[12]) > 0.5
    nominal_vmax = min(2.2, max(1.3, float(mu_raw[7]) * 0.65))

    env.reset()
    env.data.qpos[0] = 0.0
    env.data.qpos[1] = 3.5
    mujoco.mj_forward(env.model, env.data)

    driver = base_bench._MuJoCoActuatorDriver(env, mu_raw)
    goal_x = base_bench._compute_corridor_goal_x(scene)
    sim_dt = float(env.model.opt.timestep)
    control_dt = 0.20  # 5 Hz Tx clock identical to Arm 2/3
    substeps_per_tick = max(1, int(round(control_dt / sim_dt)))
    effective_control_dt = substeps_per_tick * sim_dt
    max_ticks = int(math.ceil(base_bench.EPISODE_SIM_HORIZON_S / effective_control_dt))

    interventions = 0
    catastrophic = False
    in_catastrophic_contact = False
    energy_mp = 0.0
    peak_slip = 0.0
    peak_mz = 0.0
    hz_samples: List[float] = []
    frame_bytes_list: List[int] = []
    obs_stall = 0.0
    # Multi-slot causal UDP MTU serializer state (strictly used when enforce_60kbps_mtu=True;
    # ZERO instant 0 ms drop NACK — radiates all K = ceil(wire_bytes / 1500) fragments blindly over 400 ms link!)
    in_flight_pkt: Optional[Dict[str, Any]] = None
    in_flight_slots_rem: int = 0
    in_flight_bytes_rem: int = 0
    in_flight_corrupted: bool = False

    for _tick in range(max_ticks):
        sim_t = float(env.data.time)
        pos = env.data.xpos[env.base_body_id].copy()
        x, y = float(pos[0]), float(pos[1])
        _, _, yaw = base_bench._quat_to_rpy(env.data.qpos[3:7])

        if (not enforce_60kbps_mtu) or (in_flight_pkt is None):
            look_x = min(x + 10.5, 89.0)
            pts_lanes = np.array([[look_x, -3.5, 0.0], [look_x, 3.5, 0.0]], dtype=np.float32)
            rgb_patches = eval_observer.crop_rgb_patches_u8(pts_lanes, uav_altitude_m=35.0, rng=rng_obs)
            rgb_neg = rgb_patches[0][::1, ::1][:64, :64] if rgb_patches.shape[1] == 64 else np.asarray(
                branch_b_base.Image.fromarray(rgb_patches[0]).resize((64, 64), branch_b_base.Image.BILINEAR),
                dtype=np.uint8,
            )
            rgb_pos = np.asarray(
                branch_b_base.Image.fromarray(rgb_patches[1]).resize((64, 64), branch_b_base.Image.BILINEAR),
                dtype=np.uint8,
            )
            dt_neg = _sample_tile_lwir_delta_c(eval_observer, (look_x, -3.5), uav_alt_m=35.0, rng=rng_obs)
            dt_pos = _sample_tile_lwir_delta_c(eval_observer, (look_x, 3.5), uav_alt_m=35.0, rng=rng_obs)

            pkt = ctrl_wvn.encode_uav_jpeg_packet(
                lane_rgb_crops=(rgb_neg, rgb_pos),
                lane_lwir_deltas=(dt_neg, dt_pos),
                look_x=look_x,
                sent_timestamp_s=sim_t,
            )
            frame_bytes_list.append(int(pkt["wire_bytes"]))
            if not enforce_60kbps_mtu:
                channel.send(sim_t, pkt, wire_bytes=int(pkt["wire_bytes"]))
            else:
                in_flight_pkt = pkt
                in_flight_bytes_rem = int(pkt["wire_bytes"])
                in_flight_slots_rem = max(1, int(math.ceil(in_flight_bytes_rem / float(TACTICAL_RF_MTU_BYTES))))
                in_flight_corrupted = False

        if enforce_60kbps_mtu and in_flight_pkt is not None:
            frag_bytes = min(TACTICAL_RF_MTU_BYTES, in_flight_bytes_rem)
            if in_flight_slots_rem > 1:
                slot_good = channel.advance_markov_slot(sim_t)
                channel.tx_wire_bytes_total += frag_bytes
                in_flight_corrupted = in_flight_corrupted or (not slot_good)
                in_flight_slots_rem -= 1
                in_flight_bytes_rem -= frag_bytes
            else:
                if in_flight_corrupted:
                    # Final fragment still radiated blindly over 400 ms one-way link; receiver discards corrupted frame
                    channel.advance_markov_slot(sim_t)
                    channel.tx_wire_bytes_total += frag_bytes
                else:
                    # All previous K-1 fragments succeeded; transmit final fragment K and credit full frame bytes on RX
                    prev_tx_bytes = int(channel.tx_wire_bytes_total)
                    full_frame_bytes = int(in_flight_pkt["wire_bytes"])
                    channel.send(sim_t, in_flight_pkt, wire_bytes=full_frame_bytes)
                    # Avoid double-counting fragments 1..K-1 already radiated in tx_wire_bytes_total
                    channel.tx_wire_bytes_total = prev_tx_bytes + frag_bytes
                in_flight_pkt = None
                in_flight_slots_rem = 0
                in_flight_bytes_rem = 0
                in_flight_corrupted = False

        t_act = time.perf_counter()
        rx = channel.receive_with_aoi(sim_t)
        fresh_pkt = rx.payload if rx.is_fresh else None
        h_lo = base_bench._scene_terrain_height(scene, x - 0.5, y)
        h_hi = base_bench._scene_terrain_height(scene, x + 0.5, y)
        local_slope_deg = float(math.degrees(math.atan(abs(h_hi - h_lo))))
        v_cmd, w_cmd, _wb = ctrl_wvn.act(
            x=x,
            y=y,
            yaw=yaw,
            nominal_vmax=nominal_vmax,
            obs_stall=obs_stall,
            fresh_packet=fresh_pkt,
            local_slope_deg=local_slope_deg,
        )
        hz_samples.append(1.0 / max(time.perf_counter() - t_act, 1e-6))

        step_out = base_bench._step_mujoco_tick(
            env=env,
            scene=scene,
            driver=driver,
            v_cmd=v_cmd,
            w_cmd=w_cmd,
            substeps_per_tick=substeps_per_tick,
            drift_enabled=True,
            is_quad=is_quad,
            base_mass_kg=base_mass_kg,
            hist_buf=None,
        )
        energy_mp += float(step_out["tick_power_j"]) / max(base_mass_kg * 9.81, 1.0)
        peak_slip = max(peak_slip, float(step_out["score_slip"]))
        peak_mz = max(peak_mz, float(step_out["score_mz"]))

        v_act = math.hypot(float(env.data.qvel[0]), float(env.data.qvel[1]))
        obs_stall = float(np.clip(1.0 - v_act / max(v_cmd, 0.25), 0.0, 1.0))
        # Strictly channel-received online contact update (zero unbuffered UAV side-channel)
        here_rgb = np.zeros((64, 64, 3), dtype=np.uint8)
        ctrl_wvn.update_online_contact(here_rgb, y, float(step_out["obs_slip"]), obs_stall, is_quad)

        if step_out["step_catastrophic"]:
            catastrophic = True
            if not in_catastrophic_contact:
                interventions += 1
                in_catastrophic_contact = True
            break
        in_catastrophic_contact = False

        if float(env.data.xpos[env.base_body_id][0]) >= goal_x:
            break

    final_x = float(env.data.xpos[env.base_body_id][0])
    final_t = float(env.data.time)
    success = (final_x >= goal_x) and (not catastrophic)
    st = channel.stats()
    mean_fb = float(np.mean(frame_bytes_list)) if frame_bytes_list else 0.0
    actual_2lane_5hz_kbps = round(mean_fb * 8.0 * 5.0 / 1000.0, 2)
    actual_tx_kbps = round(float(st["tx_wire_bytes_total"]) * 8.0 / max(final_t, 1e-6) / 1000.0, 2)
    eff_rx_kbps = round(float(st["rx_fresh_wire_bytes_total"]) * 8.0 / max(final_t, 1e-6) / 1000.0, 2)
    pkts_deliv = int(st["packets_delivered"])
    if pkts_deliv == 0:
        init_out_s = round(final_t, 4)
        p50_aoi: Optional[float] = None
        p95_aoi: Optional[float] = None
        max_aoi: Optional[float] = None
    else:
        init_out_s = float(st["initial_outage_s"])
        p50_aoi = float(st["p50_aoi_s"])
        p95_aoi = float(st["p95_aoi_s"])
        max_aoi = float(st["max_aoi_s"])

    return BurstEpisodeRecord(
        seed=int(seed),
        l_burst=int(l_burst),
        l_burst_mode=str(st["l_burst_mode"]),
        embodiment_id=embodiment_id,
        method=method_name,
        success=bool(success),
        catastrophic=bool(catastrophic),
        progress_pct=round(float(np.clip(100.0 * final_x / max(goal_x, 1e-6), 0.0, 100.0)), 2),
        final_x_m=round(final_x, 3),
        final_sim_time_s=round(final_t, 3),
        interventions=int(interventions),
        energy_mp=round(float(energy_mp), 3),
        peak_slip=round(float(peak_slip), 4),
        peak_mz=round(float(peak_mz), 4),
        median_policy_hz=round(float(np.median(hz_samples)) if hz_samples else 0.0, 2),
        packets_sent=int(st["packets_sent"]),
        packets_dropped=int(st["packets_dropped"]),
        empirical_drop_rate=float(st["empirical_drop_rate"]),
        packets_delivered=pkts_deliv,
        mean_bad_burst_len=float(st["mean_bad_burst_len"]),
        initial_outage_s=init_out_s,
        p50_aoi_s=p50_aoi,
        p95_aoi_s=p95_aoi,
        max_aoi_s=max_aoi,
        tx_wire_bytes_total=int(st["tx_wire_bytes_total"]),
        rx_fresh_wire_bytes_total=int(st["rx_fresh_wire_bytes_total"]),
        actual_tx_kbps=actual_tx_kbps,
        actual_2lane_5hz_kbps=actual_2lane_5hz_kbps,
        scene_50reg_budget_kbps=None,
        effective_rx_kbps=eff_rx_kbps,
    )


# ---------------------------------------------------------------------------
# Per-Seed Runner & 5-Seed Statistical Aggregator (Bootstrap 95% CI + Markdown)
# ---------------------------------------------------------------------------

def run_single_seed(
    *,
    seed: int,
    burst_lengths: Sequence[int],
    embodiments: Sequence[str],
    methods: Sequence[str],
    pq16_ckpt: Path,
    pq8_ckpt: Path,
    backbone_name: str = "clip_vit_b32",
) -> Dict[str, Any]:
    _enforce_nice_ge_10()
    t0 = time.perf_counter()
    scene = build_default_cross_umwelt_scene()
    stack = load_phase2_stack_from_checkpoint(
        ckpt_path=DEFAULT_PROD_CKPT,
        store_path=DEFAULT_PHASE2_CKPT_DIR / "experience_store.npz",
        device=torch.device("cpu"),
        require_store=True,
    )
    saved = torch.load(
        "/mnt/nas/zhiweiw/data/u_physreuse_caches/node023_policy_finetuned_ckpt.pt",
        map_location="cpu",
        weights_only=False,
    )
    if saved.get("base_prod_ckpt_sha256") != _file_sha256(DEFAULT_PROD_CKPT):
        raise AssertionError("Warm-started policy checkpoint is missing the matching production checkpoint SHA-256")
    stack.policy.load_state_dict(saved["policy_state_dict"])
    stack.policy.eval()
    stack.policy.requires_grad_(False)

    eval_observer = AerialNadirImageObserver(split="eval", site_id="site_004")

    # Ensure train-fitted site_000..003 checkpoints exist (never touches site_004 during training!)
    ckpt_info = ensure_train_fitted_adapter_checkpoints(
        stack=stack,
        scene=scene,
        eval_observer=eval_observer,
        pq16_ckpt_path=pq16_ckpt,
        pq8_ckpt_path=pq8_ckpt,
        backbone_name=backbone_name,
        seed=42,
    )

    bridge_pq16 = LiveVisionPQBridge(
        backbone_name=backbone_name,
        codec_mode="pq16",
        observer=eval_observer,
        modality="lwir",
        untrained_random=False,
        allow_remote_download=False,
        device="cpu",
        adapter_checkpoint=pq16_ckpt,
        seed=seed,
    )
    bridge_pq8 = LiveVisionPQBridge(
        backbone_name=backbone_name,
        codec_mode="pq8",
        observer=eval_observer,
        modality="lwir",
        untrained_random=False,
        allow_remote_download=False,
        device="cpu",
        adapter_checkpoint=pq8_ckpt,
        seed=seed,
    )

    lt_store = _build_offline_archetype_store(stack, seed=seed)
    needs_wvn = any(m in ("jpeg_wvn_50kb_uav_lwir", "jpeg_wvn_50kb_unthrottled") for m in methods)
    wvn_prior_xy = _build_wvn_train_site_prior(scene, seed=seed) if needs_wvn else None
    envs: Dict[str, CrossUmweltMuJoCoEnv] = {}
    for emb_id in embodiments:
        cand_a = PROJECT_ROOT / "assets" / "u_physreuse" / "mjcf" / f"cross_umwelt_{emb_id}.xml"
        cand_b = NAS_ROOT / "scratch" / "u_physreuse_tmp" / "mjcf" / f"cross_umwelt_{emb_id}.xml"
        if cand_a.is_file():
            xml_path = cand_a
        elif cand_b.is_file():
            xml_path = cand_b
        else:
            xml_path = base_bench._ensure_mjcf_path(scene, emb_id)
        envs[emb_id] = CrossUmweltMuJoCoEnv(xml_path, scene, embodiment_id=emb_id)

    episodes: List[Dict[str, Any]] = []
    for lb in burst_lengths:
        for emb_id in embodiments:
            env = envs[emb_id]
            for meth in methods:
                if meth in ("jpeg_wvn_50kb_uav_lwir", "jpeg_wvn_50kb_unthrottled"):
                    assert wvn_prior_xy is not None
                    rec = _run_jpeg50kb_burst_episode(
                        env=env,
                        scene=scene,
                        eval_observer=eval_observer,
                        wvn_prior_xy=wvn_prior_xy,
                        embodiment_id=emb_id,
                        l_burst=int(lb),
                        seed=int(seed),
                        enforce_60kbps_mtu=(meth == "jpeg_wvn_50kb_uav_lwir"),
                    )
                else:
                    br = bridge_pq8 if meth == "arm2_pq8_aoi" else bridge_pq16
                    rec = _run_uphysreuse_burst_episode(
                        env=env,
                        scene=scene,
                        stack=stack,
                        guider=stack.guider,
                        lt_store=lt_store,
                        bridge=br,
                        embodiment_id=emb_id,
                        method=meth,
                        l_burst=int(lb),
                        seed=int(seed),
                    )
                episodes.append(asdict(rec))
                p95_s = f"{rec.p95_aoi_s:.2f}s" if rec.p95_aoi_s is not None else "N/A"
                max_s = f"{rec.max_aoi_s:.2f}s" if rec.max_aoi_s is not None else "N/A"
                print(
                    f"[seed={seed} L={lb:2d} {emb_id:28s} {meth:24s}] "
                    f"SR={int(rec.success)} prog={rec.progress_pct:5.1f}% cat={int(rec.catastrophic)} "
                    f"drop={rec.empirical_drop_rate:.3f} tx={rec.actual_tx_kbps:5.1f}kbps p95_aoi={p95_s} max_aoi={max_s}",
                    flush=True,
                )

    return {
        "seed": int(seed),
        "backbone": backbone_name,
        "burst_lengths": [int(lb) for lb in burst_lengths],
        "embodiments": list(embodiments),
        "methods": list(methods),
        "provenance": {
            "phase2_ckpt_sha256": _file_sha256(DEFAULT_PHASE2_CKPT_DIR / "ucwm_cfm_checkpoint.pt"),
            "experience_store_sha256": _file_sha256(DEFAULT_PHASE2_CKPT_DIR / "experience_store.npz"),
            "pq16_adapter_sha256": ckpt_info["pq16_sha256"],
            "pq8_adapter_sha256": ckpt_info["pq8_sha256"],
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "episodes": episodes,
    }


def _bootstrap_ci95(values: Sequence[float], n_boot: int = 2000, seed: int = 2026) -> Tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0
    if arr.size == 1 or float(np.std(arr)) < 1e-12:
        v = round(float(arr[0]), 2)
        return v, v
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return round(float(lo), 2), round(float(hi), 2)


def aggregate_seed_reports(
    seed_reports: Sequence[Dict[str, Any]],
    out_json: Path = DEFAULT_REPORT_JSON,
    out_md: Path = DEFAULT_REPORT_MD,
) -> Dict[str, Any]:
    """Aggregate multi-seed Gilbert-Elliott burst reports with per-L_burst metrics, CIs, & pass gates."""
    if not seed_reports:
        raise ValueError("No seed reports to aggregate")

    # Verify identical provenance across all seeds
    ref_prov = seed_reports[0]["provenance"]
    for sr in seed_reports[1:]:
        if sr["provenance"] != ref_prov:
            raise ValueError(f"Provenance mismatch across seeds: {sr['provenance']} != {ref_prov}")

    all_eps: List[Dict[str, Any]] = []
    seen_ep_keys: set[Tuple[int, int, str, str]] = set()
    seeds = sorted(set(int(r["seed"]) for r in seed_reports))
    for r in sorted(seed_reports, key=lambda x: (int(x["seed"]), tuple(x.get("burst_lengths", [])))):
        expected_shard_keys = {
            (int(r["seed"]), lb, emb_id, method)
            for lb in r["burst_lengths"]
            for emb_id in r["embodiments"]
            for method in r["methods"]
        }
        shard_ep_keys: set[Tuple[int, int, str, str]] = set()
        for ep in r["episodes"]:
            ep_key = (int(ep["seed"]), int(ep["l_burst"]), str(ep["embodiment_id"]), str(ep["method"]))
            if ep_key in seen_ep_keys:
                raise ValueError(f"Duplicate episode key detected during aggregation: {ep_key}")
            seen_ep_keys.add(ep_key)
            shard_ep_keys.add(ep_key)
            all_eps.append(ep)
        if shard_ep_keys != expected_shard_keys:
            raise ValueError(
                f"Episode key mismatch for seed {r['seed']}: "
                f"missing={sorted(expected_shard_keys - shard_ep_keys)}, "
                f"extra={sorted(shard_ep_keys - expected_shard_keys)}"
            )

    burst_lengths = sorted(set(int(e["l_burst"]) for e in all_eps))
    methods = [m for m in EVAL_METHODS if any(e["method"] == m for e in all_eps)]
    embodiments = [e_id for e_id in PHASE3_EMBODIMENTS if any(e["embodiment_id"] == e_id for e in all_eps)]

    expected_ep_keys = {
        (seed, lb, emb_id, method)
        for seed in seeds
        for lb in burst_lengths
        for emb_id in embodiments
        for method in methods
    }
    if seen_ep_keys != expected_ep_keys:
        raise ValueError(
            f"Aggregate episode key mismatch: missing={sorted(expected_ep_keys - seen_ep_keys)}, "
            f"extra={sorted(seen_ep_keys - expected_ep_keys)}"
        )

    by_l_burst: Dict[str, Any] = {}
    per_lb_seed_sr_maps: Dict[int, Dict[str, Dict[int, float]]] = {}
    for lb in burst_lengths:
        lb_key = f"L_burst={lb}"
        lb_eps = [e for e in all_eps if int(e["l_burst"]) == lb]
        meth_summary: Dict[str, Any] = {}
        per_seed_sr_map: Dict[str, Dict[int, float]] = {}

        for m in methods:
            m_eps = [e for e in lb_eps if e["method"] == m]
            seed_sr_dict: Dict[int, float] = {}
            seed_cats = []
            seed_progs = []
            for s in seeds:
                se = [e for e in m_eps if int(e["seed"]) == s]
                if se:
                    seed_sr_dict[s] = 100.0 * float(np.mean([1.0 if e["success"] else 0.0 for e in se]))
                    seed_cats.append(100.0 * float(np.mean([1.0 if e["catastrophic"] else 0.0 for e in se])))
                    seed_progs.append(float(np.mean([e["progress_pct"] for e in se])))
            per_seed_sr_map[m] = seed_sr_dict
            seed_srs = [seed_sr_dict[s] for s in sorted(seed_sr_dict.keys())]
            ddof = 1 if len(seed_srs) > 1 else 0
            sr_ci = _bootstrap_ci95(seed_srs, seed=2026 + lb)

            deliv_eps = [e for e in m_eps if int(e["packets_delivered"]) > 0 and e["p50_aoi_s"] is not None]
            zero_deliv_n = len(m_eps) - len(deliv_eps)
            p50_mean = round(float(np.mean([float(e["p50_aoi_s"]) for e in deliv_eps])), 4) if deliv_eps else None
            p95_mean = round(float(np.mean([float(e["p95_aoi_s"]) for e in deliv_eps])), 4) if deliv_eps else None
            max_mean = round(float(np.mean([float(e["max_aoi_s"]) for e in deliv_eps])), 4) if deliv_eps else None
            # Effective staleness over ALL episodes (uses p95 AoI when delivered, else full episode blackout final_sim_time_s)
            eff_stale = [
                float(e["p95_aoi_s"]) if (int(e["packets_delivered"]) > 0 and e["p95_aoi_s"] is not None) else float(e["final_sim_time_s"])
                for e in m_eps
            ]
            s50_vals = [float(e["scene_50reg_budget_kbps"]) for e in m_eps if e.get("scene_50reg_budget_kbps") is not None]

            meth_summary[m] = {
                "num_episodes": len(m_eps),
                "num_seeds_covered": len(seed_sr_dict),
                "zero_delivery_episodes": int(zero_deliv_n),
                "delivery_episode_rate_pct": round(100.0 * len(deliv_eps) / max(len(m_eps), 1), 2),
                "sr_pct_mean": round(float(np.mean(seed_srs)), 2),
                "sr_pct_std": round(float(np.std(seed_srs, ddof=ddof)), 2),
                "sr_ci95_pct": [sr_ci[0], sr_ci[1]],
                "catastrophic_pct_mean": round(float(np.mean(seed_cats)), 2),
                "catastrophic_pct_std": round(float(np.std(seed_cats, ddof=ddof)), 2),
                "progress_pct_mean": round(float(np.mean(seed_progs)), 2),
                "empirical_drop_rate_mean": round(float(np.mean([e["empirical_drop_rate"] for e in m_eps])), 4),
                "mean_bad_burst_len": round(float(np.mean([e["mean_bad_burst_len"] for e in m_eps])), 3),
                "initial_outage_s_mean": round(float(np.mean([e["initial_outage_s"] for e in m_eps])), 4),
                "p50_aoi_s_mean": p50_mean,
                "p95_aoi_s_mean": p95_mean,
                "max_aoi_s_mean": max_mean,
                "effective_staleness_s_mean": round(float(np.mean(eff_stale)), 4),
                "actual_tx_kbps": round(float(np.mean([e["actual_tx_kbps"] for e in m_eps])), 2),
                "actual_2lane_5hz_kbps": round(float(np.mean([e["actual_2lane_5hz_kbps"] for e in m_eps])), 2),
                "scene_50reg_budget_kbps": round(float(np.mean(s50_vals)), 2) if s50_vals else None,
                "effective_rx_kbps": round(float(np.mean([e["effective_rx_kbps"] for e in m_eps])), 2),
                "energy_mp_mean": round(float(np.mean([e["energy_mp"] for e in m_eps])), 2),
                "median_policy_hz": round(float(np.median([e["median_policy_hz"] for e in m_eps])), 2),
                "per_embodiment_sr_pct": {
                    eid: round(
                        100.0 * float(np.mean([1.0 if e["success"] else 0.0 for e in m_eps if e["embodiment_id"] == eid])),
                        2,
                    )
                    for eid in embodiments
                },
            }

        per_lb_seed_sr_maps[lb] = per_seed_sr_map

        # Paired seed-level contrasts strictly aligned by explicit seed ID (never positional zip!)
        def _paired_diff(ma: str, mb: str) -> Optional[List[float]]:
            if ma not in per_seed_sr_map or mb not in per_seed_sr_map:
                return None
            common = sorted(set(per_seed_sr_map[ma].keys()) & set(per_seed_sr_map[mb].keys()))
            if len(common) != len(seeds):
                raise ValueError(f"Incomplete paired seed coverage for {ma} vs {mb} at L={lb}: {common} != {seeds}")
            return [per_seed_sr_map[ma][s] - per_seed_sr_map[mb][s] for s in common]

        contrasts: Dict[str, Any] = {}
        dc = _paired_diff("arm2_pq16_aoi", "arm3_pq16_counterfactual")
        if dc is not None:
            contrasts["delta_causal_pq16_pp"] = round(float(np.mean(dc)), 2)
            contrasts["delta_causal_pq16_ci95_pp"] = list(_bootstrap_ci95(dc, seed=3000 + lb))
        dj = _paired_diff("arm2_pq16_aoi", "jpeg_wvn_50kb_uav_lwir")
        if dj is not None:
            contrasts["arm2_pq16_minus_jpeg50kb_pp"] = round(float(np.mean(dj)), 2)
            contrasts["arm2_pq16_minus_jpeg50kb_ci95_pp"] = list(_bootstrap_ci95(dj, seed=4000 + lb))
        dju = _paired_diff("arm2_pq16_aoi", "jpeg_wvn_50kb_unthrottled")
        if dju is not None:
            contrasts["arm2_pq16_minus_jpeg_unthrottled_pp"] = round(float(np.mean(dju)), 2)
            contrasts["arm2_pq16_minus_jpeg_unthrottled_ci95_pp"] = list(_bootstrap_ci95(dju, seed=4500 + lb))
        dj8 = _paired_diff("arm2_pq8_aoi", "jpeg_wvn_50kb_uav_lwir")
        if dj8 is not None:
            contrasts["arm2_pq8_minus_jpeg50kb_pp"] = round(float(np.mean(dj8)), 2)
        da = _paired_diff("arm2_pq16_aoi", "arm2_pq16_no_aoi")
        if da is not None:
            contrasts["aoi_fallback_gain_pp"] = round(float(np.mean(da)), 2)
            contrasts["aoi_fallback_gain_ci95_pp"] = list(_bootstrap_ci95(da, seed=5000 + lb))

        by_l_burst[lb_key] = {
            "l_burst": lb,
            "l_burst_mode": "iid_control" if lb == 1 else "markov_burst",
            "comm_latency_ms": 400.0,
            "target_loss_rate": 0.50,
            "methods": meth_summary,
            "contrasts": contrasts,
        }

    # Evaluate node_024 Pass Gate strictly on L_burst in {3, 5} requiring >= 5 seeds & full coverage for BOTH Arm 2 & JPEG
    min_required_seeds = 5
    full_seed_coverage = len(seeds) >= min_required_seeds and len(embodiments) == len(PHASE3_EMBODIMENTS)
    gate_checks: Dict[str, Any] = {}
    all_gate_ok = (
        full_seed_coverage
        and {1, 3, 5, 10}.issubset(set(burst_lengths))
        and set(embodiments) == set(PHASE3_EMBODIMENTS)
        and set(methods) == set(EVAL_METHODS)
        and len(all_eps) == len(seeds) * len(burst_lengths) * len(embodiments) * len(methods)
    )
    for lb in (3, 5):
        k = f"L_burst={lb}"
        if k not in by_l_burst:
            all_gate_ok = False
            continue
        m_dict = by_l_burst[k]["methods"]
        has_jpg = (
            full_seed_coverage
            and ("jpeg_wvn_50kb_uav_lwir" in m_dict)
            and (m_dict["jpeg_wvn_50kb_uav_lwir"]["num_seeds_covered"] == len(seeds))
            and (m_dict["jpeg_wvn_50kb_uav_lwir"]["num_episodes"] == len(seeds) * len(PHASE3_EMBODIMENTS))
        )
        has_pq16 = (
            full_seed_coverage
            and ("arm2_pq16_aoi" in m_dict)
            and (m_dict["arm2_pq16_aoi"]["num_seeds_covered"] == len(seeds))
            and (m_dict["arm2_pq16_aoi"]["num_episodes"] == len(seeds) * len(PHASE3_EMBODIMENTS))
        )
        has_pq8 = (
            full_seed_coverage
            and ("arm2_pq8_aoi" in m_dict)
            and (m_dict["arm2_pq8_aoi"]["num_seeds_covered"] == len(seeds))
            and (m_dict["arm2_pq8_aoi"]["num_episodes"] == len(seeds) * len(PHASE3_EMBODIMENTS))
        )
        if not has_jpg:
            all_gate_ok = False
            gate_checks[k] = {
                "missing_jpeg_baseline_or_seeds": True,
                "min_required_seeds": min_required_seeds,
                "observed_seeds": len(seeds),
                "passed_pq16": False,
                "passed_pq8": False,
            }
            continue
        sr_jpg = float(m_dict["jpeg_wvn_50kb_uav_lwir"]["sr_pct_mean"])
        sr_pq16 = float(m_dict["arm2_pq16_aoi"]["sr_pct_mean"]) if has_pq16 else 0.0
        sr_pq8 = float(m_dict["arm2_pq8_aoi"]["sr_pct_mean"]) if has_pq8 else 0.0
        seed_sr_map = per_lb_seed_sr_maps[lb]
        jpeg_seed_sr = seed_sr_map["jpeg_wvn_50kb_uav_lwir"]
        lead_pq16 = round(float(np.mean([
            seed_sr_map["arm2_pq16_aoi"][s] - jpeg_seed_sr[s] for s in seeds
        ])), 2) if has_pq16 else 0.0
        lead_pq8 = round(float(np.mean([
            seed_sr_map["arm2_pq8_aoi"][s] - jpeg_seed_sr[s] for s in seeds
        ])), 2) if has_pq8 else 0.0
        passed_pq16 = bool(has_pq16 and sr_pq16 >= 75.0 and lead_pq16 >= 30.0)
        passed_pq8 = bool(has_pq8 and sr_pq8 >= 75.0 and lead_pq8 >= 30.0)
        gate_checks[k] = {
            "arm2_pq16_sr_pct": sr_pq16,
            "arm2_pq8_sr_pct": sr_pq8,
            "jpeg50kb_sr_pct": sr_jpg,
            "lead_pq16_vs_jpeg50kb_pp": lead_pq16,
            "lead_pq8_vs_jpeg50kb_pp": lead_pq8,
            "passed_pq16": passed_pq16,
            "passed_pq8": passed_pq8,
        }
        if not (passed_pq16 or passed_pq8):
            all_gate_ok = False

    report = {
        "benchmark": "Stage 2 Branch B (node_024): Gilbert-Elliott Correlated Burst Loss + AoI Stress",
        "backbone": seed_reports[0]["backbone"],
        "seeds": seeds,
        "num_seeds": len(seeds),
        "total_episodes": len(all_eps),
        "embodiments": embodiments,
        "burst_lengths": burst_lengths,
        "channel_spec": {
            "comm_latency_ms": 400.0,
            "target_loss_rate": 0.50,
            "tx_hz": 5.0,
            "shared_rf_mtu_bytes": TACTICAL_RF_MTU_BYTES,
            "shared_rf_capacity_kbps": round(TACTICAL_RF_MTU_BYTES * 8.0 * 5.0 / 1000.0, 1),
            "common_min_v_cmd_mps": COMMON_MIN_V_CMD,
            "aoi_fallback_params": {
                "tau_grace_s": 0.8,
                "beta_aoi": 0.22,
                "decay_span_s": 3.5,
                "max_vel_reduction": 0.55,
            },
        },
        "provenance": ref_prov,
        "pass_gate": {
            "target_arm2_sr_pct_L3_L5": 75.0,
            "target_lead_vs_jpeg50kb_pp_L3_L5": 30.0,
            "by_regime": gate_checks,
            "passed": bool(all_gate_ok and len(gate_checks) == 2),
        },
        "by_l_burst": by_l_burst,
        "episodes": all_eps,
    }
    _atomic_write_json(out_json, report)

    # Render concise Markdown summary table with explicitly separated bitrate columns & blackout-safe AoI
    lines = [
        "# Stage 2 Branch B (`node_024`): Gilbert-Elliott Burst Loss + AoI Stress Summary",
        "",
        f"- **Channel**: `400 ms` latency, `50%` steady loss, `5 Hz` Tx clock (`1,500 B` MTU = `60.0 kbps` shared RF link), `L_burst in {burst_lengths}`",
        f"- **Design**: `{len(seeds)}` seeds (`{seeds}`) × `{len(embodiments)}` embodiments × `{len(methods)}` methods = **`{len(all_eps)}` real 200 Hz MuJoCo + Chrono 10.0.0 SCM episodes** (`CLIP-ViT-B/32` on held-out `site_004` tiles, adapters & WVN priors fitted strictly on `site_000..003`).",
        f"- **Pass Gate (`L_burst in {{3, 5}}`: `Arm 2 >= 75%` & `>= +30 pp` vs `50 KB JPEG`)**: **`{'PASS' if report['pass_gate']['passed'] else 'FAIL'}`**",
        "",
        "| `L_burst` | Mode | Method | 2-Lane 5 Hz | Air Tx | 50-Reg Budget | SR (%) | Cat (%) | Drop | Deliv Ep% | Delivered AoI p50 / p95 / Max (s) | Δ vs 50 KB JPEG | Δ_causal |",
        "| :---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |",
    ]
    for lb in burst_lengths:
        k = f"L_burst={lb}"
        blk = by_l_burst[k]
        c = blk["contrasts"]
        for m in methods:
            ms = blk["methods"][m]
            d_jpg = f"{c['arm2_pq16_minus_jpeg50kb_pp']:+.1f} pp" if (m == "arm2_pq16_aoi" and "arm2_pq16_minus_jpeg50kb_pp" in c) else (
                f"{c['arm2_pq8_minus_jpeg50kb_pp']:+.1f} pp" if (m == "arm2_pq8_aoi" and "arm2_pq8_minus_jpeg50kb_pp" in c) else "—"
            )
            d_cau = f"{c['delta_causal_pq16_pp']:+.1f} pp" if (m == "arm2_pq16_aoi" and "delta_causal_pq16_pp" in c) else "—"
            s50_str = f"{ms['scene_50reg_budget_kbps']:.1f} kbps" if ms["scene_50reg_budget_kbps"] is not None else "—"
            if ms["p50_aoi_s_mean"] is not None:
                aoi_str = f"{ms['p50_aoi_s_mean']:.2f} / {ms['p95_aoi_s_mean']:.2f} / {ms['max_aoi_s_mean']:.2f}"
            else:
                aoi_str = "N/A (0 deliv)"
            lines.append(
                f"| `{lb}` | `{blk['l_burst_mode']}` | `{m}` | {ms['actual_2lane_5hz_kbps']:.2f} kbps | "
                f"{ms['actual_tx_kbps']:.2f} kbps | {s50_str} | "
                f"**{ms['sr_pct_mean']:.2f} ± {ms['sr_pct_std']:.2f}** | {ms['catastrophic_pct_mean']:.1f} | "
                f"{ms['empirical_drop_rate_mean']:.3f} | {ms['delivery_episode_rate_pct']:.1f}% | "
                f"{aoi_str} | {d_jpg} | {d_cau} |"
            )
    _atomic_write_text(out_md, "\n".join(lines) + "\n")
    return report


def main() -> None:
    _enforce_nice_ge_10()
    _assert_zero_gt_reads_in_script()
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description="Stage 2 Branch B (node_024): Gilbert-Elliott Burst Loss + AoI Stress")
    parser.add_argument("--seeds", type=str, default="0,1,2,3,4")
    parser.add_argument("--burst-lengths", type=str, default="1,3,5,10")
    parser.add_argument("--embodiments", type=str, default=",".join(PHASE3_EMBODIMENTS))
    parser.add_argument("--methods", type=str, default=",".join(EVAL_METHODS))
    parser.add_argument("--backbone", type=str, default="clip_vit_b32")
    parser.add_argument("--pq16-ckpt", type=Path, default=DEFAULT_ADAPTER_PQ16_CKPT)
    parser.add_argument("--pq8-ckpt", type=Path, default=DEFAULT_ADAPTER_PQ8_CKPT)
    parser.add_argument("--seed-out-dir", type=Path, default=DEFAULT_SEED_DIR)
    parser.add_argument("--shard-tag", type=str, default="", help="Optional shard suffix for parallel (seed,L) jobs")
    parser.add_argument("--out-json", type=Path, default=DEFAULT_REPORT_JSON)
    parser.add_argument("--out-md", type=Path, default=DEFAULT_REPORT_MD)
    parser.add_argument("--prepare-adapters-only", action="store_true")
    parser.add_argument("--force-retrain-adapters", action="store_true")
    parser.add_argument("--aggregate-seed-files", type=str, default="", help="Comma-separated per-seed JSON paths")
    parser.add_argument("--smoke", action="store_true", help="Fast 1-seed, L_burst={3,5}, sc2i smoke test")
    args = parser.parse_args()

    if args.prepare_adapters_only:
        scene = build_default_cross_umwelt_scene()
        stack = load_phase2_stack_from_checkpoint(
            ckpt_path=DEFAULT_PHASE2_CKPT_DIR / "ucwm_cfm_checkpoint.pt",
            store_path=DEFAULT_PHASE2_CKPT_DIR / "experience_store.npz",
            device=torch.device("cpu"),
            require_store=True,
        )
        eval_obs = AerialNadirImageObserver(split="eval", site_id="site_004")
        info = ensure_train_fitted_adapter_checkpoints(
            stack=stack,
            scene=scene,
            eval_observer=eval_obs,
            pq16_ckpt_path=args.pq16_ckpt,
            pq8_ckpt_path=args.pq8_ckpt,
            backbone_name=args.backbone,
            force_retrain=args.force_retrain_adapters,
            seed=42,
        )
        print(json.dumps(info, indent=2, allow_nan=False))
        return

    if args.aggregate_seed_files:
        paths = [Path(p.strip()) for p in args.aggregate_seed_files.split(",") if p.strip()]
        seed_reps = [_strict_json_loads(p.read_text(encoding="utf-8")) for p in paths]
        agg = aggregate_seed_reports(seed_reps, out_json=args.out_json, out_md=args.out_md)
        print(json.dumps(agg["pass_gate"], indent=2, allow_nan=False))
        return

    if args.smoke:
        seeds = [0]
        burst_lengths = [3, 5]
        embodiments = ["sc2i_agv_4wd4ws"]
        methods = list(EVAL_METHODS)
        out_json = NAS_ROOT / "scratch" / "u_physreuse_tmp" / "node024_smoke.json"
        out_md = NAS_ROOT / "scratch" / "u_physreuse_tmp" / "node024_smoke.md"
    else:
        seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
        burst_lengths = [int(b.strip()) for b in args.burst_lengths.split(",") if b.strip()]
        embodiments = [e.strip() for e in args.embodiments.split(",") if e.strip()]
        methods = [m.strip() for m in args.methods.split(",") if m.strip()]
        out_json = args.out_json
        out_md = args.out_md

    seed_reps: List[Dict[str, Any]] = []
    for s in seeds:
        rep_s = run_single_seed(
            seed=s,
            burst_lengths=burst_lengths,
            embodiments=embodiments,
            methods=methods,
            pq16_ckpt=args.pq16_ckpt,
            pq8_ckpt=args.pq8_ckpt,
            backbone_name=args.backbone,
        )
        tag_suf = f"_{args.shard_tag}" if args.shard_tag else ""
        seed_out = _require_nas_path(args.seed_out_dir) / f"node024_seed{s}{tag_suf}.json"
        _atomic_write_json(seed_out, rep_s)
        seed_reps.append(rep_s)

    if len(seeds) > 1 or args.smoke:
        agg = aggregate_seed_reports(seed_reps, out_json=out_json, out_md=out_md)
        print(json.dumps(agg["pass_gate"], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
