#!/usr/bin/env python3
"""Phase 2 Multi-Embodiment Offline MuJoCo Data Collector & UC-WM (ARN) + DiT-CFM Trainer.

Owns:
  1. Leak-free multi-embodiment 200 Hz MuJoCo + Chrono SCM trajectory collection across
     ONLY the 3 training ground families (`sc2i_agv_4wd4ws`, `tracked_rover_light`,
     `quadruped_medium_anymalc`), strictly holding out `eval_id` and `eval_extrap`
     embodiments and using training-site terrain layouts disjoint from eval traps
     (with real `vegetation_canopy`, `flat_patch`, `slope_ramp`, and `drift_corridor`
     physics and curriculum spawns covering all terrain regimes + runtime drift).
  2. Non-privileged aerial sensor suite (rendered overhead RGB crops + calibrated 16-bit
     LWIR thermal map + pre-scanned LiDAR DSM/transmittance/intensity raster) feeding
     the exact `AerialLatentAdapter` feature pipeline used at inference, plus strictly
     non-privileged `obs_64` built from leave-one-episode-out memory retrieval and
     `OnlineDriftDetector` on `phi_hat` (zero GT or `env.drift_triggered` leakage).
  3. Jointly trains `UmweltConditionedWorldModel` (`UC-WM`) with `AdaptiveRewardNormalizer` (ARN)
     and `DiTCFMPolicy` (`pi_CFM`), supporting `--smoke` (isolated scratch output dir),
     local CPU/GPU via `select_compute_device`, and `--colab-session u_physreuse_a100_b2`
     (tensor-only remote A100 training without MuJoCo/`envs` dependencies).
  4. Atomically publishes full-stack checkpoints (`UC-WM`, `DiT-CFM`, `ProprioDynamicsEncoder`,
     `AerialLatentAdapter`, full `ARN` state, and 296-B FP16 `CrossEmbodimentExperienceStore`)
     ONLY AFTER full-stack reload & verification pass.
"""

from __future__ import annotations

import os

# Hardware safety: never write caches or temp files to `/`
REAL_HOME = os.path.realpath(os.environ.get("U_PHYSREUSE_REAL_HOME") or os.path.expanduser("~"))
if os.path.exists("/mnt/nas/zhiweiw/scratch") and os.environ.get("U_PHYSREUSE_COLAB_WORKER") != "1":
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
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import argparse
from collections import deque
from dataclasses import dataclass
import hashlib
import json
import math
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[2]
NAS_PROJECT_ROOT = Path("/mnt/nas/zhiweiw/projects/embodied_sim").resolve()
NAS_ROOT = Path("/mnt/nas/zhiweiw").resolve()
SCRATCH_ROOT = Path("/mnt/nas/zhiweiw/scratch").resolve()
SESSION_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

for root_cand in (PROJECT_ROOT, NAS_PROJECT_ROOT):
    if root_cand.exists() and str(root_cand) not in sys.path:
        sys.path.insert(0, str(root_cand))

# Tensor-only & inference imports (ZERO mujoco or envs.physics_regimes at module import time)
from u_physreuse.memory import (
    ACTION_CONDITIONED_EXPERIENCE_DTYPE,
    ACTION_SUMMARY_DIM,
    EXPERIENCE_DTYPE,
)
from u_physreuse.memory.experience_retriever import (
    CrossEmbodimentExperienceRetriever,
    CrossEmbodimentExperienceStore,
)
from u_physreuse.memory.dimensionless_proprio import (
    DecoupledOnlineDriftDetector,
    SpectralSimNormControlEncoder,
    TemporalConvDriftMonitor,
    normalize_mu_buckingham_pi,
    normalize_proprio_buckingham_pi,
    train_branch_b_drift_monitor,
)
from u_physreuse.memory.proprio_dynamics import (
    DualScaleEmbodimentConditioner,
    OnlineDriftDetector,
    ProprioDynamicsEncoder,
    ProprioHistoryBuffer,
    load_embodiment_mu_16d,
    normalize_mu_16d,
)
from u_physreuse.perception.midlayer_extractor import (
    CameraExtrinsicsIntrinsics,
    select_compute_device,
)
from u_physreuse.policy import ConfidenceGateConfig
from u_physreuse.policy.uc_wm_cfm import (
    AdaptiveRewardNormalizer,
    ConfidenceGatedFlowGuidance,
    DiTCFMPolicy,
    UmweltConditionedWorldModel,
)

DEFAULT_COHORT_YAML = PROJECT_ROOT / "configs" / "u_physreuse" / "embodiment_cohort.yaml"
DEFAULT_SCENE_JSON = PROJECT_ROOT / "assets" / "u_physreuse" / "scenes" / "cross_umwelt_offroad_v1.scene.json"
DEFAULT_OUTPUT_DIR = NAS_PROJECT_ROOT / "assets" / "u_physreuse" / "checkpoints" / "phase2_ucwm_cfm"
DEFAULT_SMOKE_OUTPUT_DIR = SCRATCH_ROOT / "u_physreuse_tmp" / "phase2_ucwm_cfm_smoke"
DEFAULT_SCRATCH_TMP = SCRATCH_ROOT / "u_physreuse_tmp" / "phase2_collector"
DEFAULT_COLAB_BIN = Path("/mnt/nas/zhiweiw/envs/conda/colab_py312/bin/colab")
DEFAULT_DAEMON_DIR = SCRATCH_ROOT / "logs" / "colab_daemon"
DEFAULT_PROXY_SCRIPT = Path(REAL_HOME) / ".config" / "proxy" / "env.sh"

HARD_MIN_COLAB_VRAM_MIB = 38_000
LIVE_SESSION_STATES = frozenset({"ACTIVE_READY", "GPU_READY_GDRIVE_MOUNT_PENDING"})

# Exact observable 8-D aerial sensor schema shared with `run_closed_loop_benchmark.py`:
#   [mean_r, mean_g, mean_b, gray_std, lwir_delta_c/5.0, canopy_transmittance, lidar_intensity, slope_deg/20.0]
AERIAL_OBS_DIM = 8
AERIAL_OBS_CENTER = np.array([0.34, 0.34, 0.28, 0.10, 0.05, 0.78, 0.60, 0.20], dtype=np.float32)
AERIAL_OBS_SCALE = np.array([0.18, 0.18, 0.18, 0.08, 0.45, 0.30, 0.18, 0.35], dtype=np.float32)
AERIAL_PROJ_SEED_TAG = "u_physreuse_aerial_proj_v2"

TRAIN_EMBODIMENTS: Tuple[str, ...] = (
    "sc2i_agv_4wd4ws",
    "tracked_rover_light",
    "quadruped_medium_anymalc",
)
HELD_OUT_EMBODIMENTS: Tuple[str, ...] = (
    "quadruped_anymal_d_ood_id",
    "wheeled_var_track_ood_id",
    "heavy_warthog_ugv_ood_extrap",
    "heavy_b2_quadruped_ood_extrap",
    "tiangong2_pro_biped_optional",
)
TRAIN_TERRAIN_GROUPS: Tuple[str, ...] = (
    "train_veg",
    "train_soil",
    "train_granular",
    "train_drift",
)


# ---------------------------------------------------------------------------
# Core Safety, Math, Aerial Adapter, and Action Decoder Utilities
# ---------------------------------------------------------------------------

def _apply_cpu_nice(min_nice: int = 10) -> int:
    """Enforce and verify nice >= min_nice on local CPU workers (fail closed if < min_nice)."""
    try:
        cur = os.nice(0)
        if cur < min_nice:
            os.nice(min_nice - cur)
        actual = os.nice(0)
    except OSError as exc:
        raise RuntimeError(f"Failed to enforce CPU niceness >= {min_nice}: {exc}") from exc
    if actual < min_nice:
        raise RuntimeError(f"CPU niceness enforcement failed: nice={actual} < {min_nice}")
    return actual


def _stable_seed(*parts: Any) -> int:
    digest = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).digest()
    return int.from_bytes(digest[:4], byteorder="little", signed=False) & 0x7FFFFFFF


def _require_under_root(path: Path, allowed_root: Path, label: str) -> Path:
    resolved = path.expanduser().resolve(strict=False)
    root_res = allowed_root.expanduser().resolve(strict=False)
    if os.path.commonpath([str(resolved), str(root_res)]) != str(root_res):
        raise ValueError(f"Refusing {label} outside {root_res}: {resolved}")
    return resolved


def _assert_zero_embodiment_leakage(embodiment_ids: Sequence[str]) -> None:
    """Hard assertion that ONLY training-cohort embodiments appear in Phase 2 training data."""
    found = set(str(e) for e in embodiment_ids)
    leaked = found & set(HELD_OUT_EMBODIMENTS)
    if leaked:
        raise AssertionError(f"Held-out embodiment leakage detected in Phase 2 training data: {sorted(leaked)}")
    unknown = found - set(TRAIN_EMBODIMENTS)
    if unknown:
        raise AssertionError(f"Non-training embodiment detected in Phase 2 training data: {sorted(unknown)}")


def _quat_to_rpy(q: np.ndarray) -> Tuple[float, float, float]:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x))))
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return roll, pitch, yaw


def _wrap_angle(a: float) -> float:
    return float((a + math.pi) % (2.0 * math.pi) - math.pi)


def decode_action_chunk_to_command(
    action_chunk: np.ndarray,
    current_yaw: float,
    nominal_vmax: float,
    horizon_slice: int = 4,
) -> Tuple[float, float]:
    """Exact chunk-to-command decoder matching `run_closed_loop_benchmark.py` (`_UPhysReuseController.act`).

    Action channel schema: `[dx, dy_norm, yaw_err, v_long, yaw_rate, compliance]`.
    """
    arr = np.asarray(action_chunk, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2 or arr.shape[1] < 5:
        raise ValueError(f"Expected action_chunk shape (H, >=5) or (>=5,), got {arr.shape}")
    sub = arr[: max(1, min(int(horizon_slice), arr.shape[0]))]
    v_chunk = float(np.mean(sub[:, 3]))
    dy_chunk = float(np.mean(sub[:, 1])) * 7.0
    w_chunk = float(np.mean(sub[:, 4]))

    v_cmd = float(np.clip(v_chunk, 0.25, float(nominal_vmax)))
    planned_yaw = math.atan2(dy_chunk, 5.0)
    yaw_err = _wrap_angle(planned_yaw - float(current_yaw))
    yaw_rate_cmd = float(np.clip(0.55 * w_chunk + 1.35 * yaw_err, -1.25, 1.25))
    return v_cmd, yaw_rate_cmd


def build_default_aerial_proj_mat(z_phys_dim: int = 96) -> np.ndarray:
    """Deterministic FFM projection matrix identical to `run_closed_loop_benchmark.py`."""
    rng_proj = np.random.default_rng(_stable_seed(AERIAL_PROJ_SEED_TAG))
    return (rng_proj.normal(0.0, 1.0, size=(AERIAL_OBS_DIM, int(z_phys_dim))) / math.sqrt(AERIAL_OBS_DIM)).astype(
        np.float32
    )


class AerialLatentAdapter:
    """Serializable observable-aerial -> 96-D `z_phys` encoder matching `run_closed_loop_benchmark.py`."""

    def __init__(
        self,
        proj_mat: Optional[np.ndarray] = None,
        obs_center: Optional[np.ndarray] = None,
        obs_scale: Optional[np.ndarray] = None,
        default_comm_noise_std: float = 0.02,
    ) -> None:
        self.proj_mat = (
            np.asarray(proj_mat, dtype=np.float32).copy()
            if proj_mat is not None
            else build_default_aerial_proj_mat(96)
        )
        self.obs_center = (
            np.asarray(obs_center, dtype=np.float32).copy()
            if obs_center is not None
            else AERIAL_OBS_CENTER.copy()
        )
        self.obs_scale = (
            np.asarray(obs_scale, dtype=np.float32).copy()
            if obs_scale is not None
            else AERIAL_OBS_SCALE.copy()
        )
        self.default_comm_noise_std = float(default_comm_noise_std)
        if self.proj_mat.ndim != 2 or self.proj_mat.shape[0] != AERIAL_OBS_DIM:
            raise ValueError(f"Expected proj_mat shape ({AERIAL_OBS_DIM}, D), got {self.proj_mat.shape}")
        self.z_phys_dim = int(self.proj_mat.shape[1])

    def encode(
        self,
        obs_8d: np.ndarray,
        rng: Optional[np.random.Generator] = None,
        comm_noise_std: float = 0.0,
    ) -> np.ndarray:
        """Project strictly observable 8-D aerial sensor vector into 96-D FFM-aligned physical latent."""
        obs = np.asarray(obs_8d, dtype=np.float32).reshape(AERIAL_OBS_DIM)
        centered = (obs - self.obs_center) / self.obs_scale
        z = np.tanh(centered @ self.proj_mat).astype(np.float32)
        if rng is not None and comm_noise_std > 0.0:
            z = z + rng.normal(0.0, float(comm_noise_std), size=z.shape).astype(np.float32)
        norm = max(float(np.linalg.norm(z)), 1e-6)
        return ((z / norm) * (math.sqrt(self.z_phys_dim) / 4.0)).astype(np.float32)

    def state_dict(self) -> Dict[str, Any]:
        return {
            "proj_mat": self.proj_mat.astype(np.float32),
            "obs_center": self.obs_center.astype(np.float32),
            "obs_scale": self.obs_scale.astype(np.float32),
            "default_comm_noise_std": float(self.default_comm_noise_std),
            "proj_seed_tag": AERIAL_PROJ_SEED_TAG,
        }

    @classmethod
    def from_state_dict(cls, state: Dict[str, Any]) -> "AerialLatentAdapter":
        return cls(
            proj_mat=np.asarray(state["proj_mat"], dtype=np.float32),
            obs_center=np.asarray(state["obs_center"], dtype=np.float32),
            obs_scale=np.asarray(state["obs_scale"], dtype=np.float32),
            default_comm_noise_std=float(state.get("default_comm_noise_std", 0.02)),
        )


def serialize_arn_state(arn: AdaptiveRewardNormalizer) -> Dict[str, Any]:
    """Serialize complete `AdaptiveRewardNormalizer` configuration, quantile stats, and buffers."""
    return {
        "window_size": int(arn.window_size),
        "ema_alpha": float(arn.ema_alpha),
        "min_span": float(arn.min_span),
        "warmup_samples": int(arn.warmup_samples),
        "stats": {str(k): [float(v[0]), float(v[1]), float(v[2])] for k, v in arn._stats.items()},
        "buffers": {str(k): [float(x) for x in buf] for k, buf in arn._buffers.items()},
    }


def deserialize_arn_state(state: Dict[str, Any]) -> AdaptiveRewardNormalizer:
    """Restore an `AdaptiveRewardNormalizer` with identical stats and rolling buffers."""
    arn = AdaptiveRewardNormalizer(
        window_size=int(state.get("window_size", 2048)),
        ema_alpha=float(state.get("ema_alpha", 0.25)),
        min_span=float(state.get("min_span", 1e-3)),
        warmup_samples=int(state.get("warmup_samples", 16)),
    )
    for emb_id, vals in (state.get("buffers") or {}).items():
        arn._buffers[str(emb_id)] = deque((float(x) for x in vals), maxlen=arn.window_size)
    for emb_id, q in (state.get("stats") or {}).items():
        arn._stats[str(emb_id)] = (float(q[0]), float(q[1]), float(q[2]))
    return arn


def load_experience_store_npz(
    store_path: Path,
    long_term_capacity: int = 50_000,
    episodic_capacity: int = 5_000,
) -> CrossEmbodimentExperienceStore:
    """Load saved 296-byte (legacy) or 304-byte (action-conditioned) FP16 `experience_store.npz`."""
    npz = np.load(str(store_path), allow_pickle=False)
    rec_bytes = int(npz["record_bytes"][0])
    if rec_bytes == EXPERIENCE_DTYPE.itemsize:
        is_ac = False
        records = np.asarray(npz["long_term_records"], dtype=EXPERIENCE_DTYPE)
    elif rec_bytes == ACTION_CONDITIONED_EXPERIENCE_DTYPE.itemsize:
        is_ac = True
        records = np.asarray(npz["long_term_records"], dtype=ACTION_CONDITIONED_EXPERIENCE_DTYPE)
    else:
        raise ValueError(
            f"Experience store record_bytes={rec_bytes} not in ({EXPERIENCE_DTYPE.itemsize}, {ACTION_CONDITIONED_EXPERIENCE_DTYPE.itemsize})"
        )
    n_lt = int(npz["long_term_count"][0])
    if n_lt != len(records):
        raise ValueError(f"Experience store count mismatch: long_term_count={n_lt} vs len={len(records)}")
    cap = max(int(long_term_capacity), max(1, n_lt))
    store = CrossEmbodimentExperienceStore(
        long_term_capacity=cap,
        episodic_capacity=int(episodic_capacity),
        action_conditioned=is_ac,
    )
    if n_lt > 0:
        act_b = records["action_summary"].astype(np.float32) if is_ac else None
        store.add_long_term_batch(
            records["z_phys"].astype(np.float32),
            records["mu"].astype(np.float32),
            records["phi_hat"].astype(np.float32),
            records["y_phys"].astype(np.float32),
            action_summary=act_b,
        )
    store.warmup_index()
    return store


@dataclass
class Phase2LoadedStack:
    """Complete reloaded inference stack required by `run_closed_loop_benchmark.py`."""

    world_model: UmweltConditionedWorldModel
    policy: DiTCFMPolicy
    guider: ConfidenceGatedFlowGuidance
    proprio_encoder: Union[ProprioDynamicsEncoder, SpectralSimNormControlEncoder]
    aerial_adapter: AerialLatentAdapter
    arn: AdaptiveRewardNormalizer
    experience_store: Optional[CrossEmbodimentExperienceStore]
    retriever: Optional[CrossEmbodimentExperienceRetriever]
    train_mean_z: np.ndarray
    train_embodiments: Tuple[str, ...]
    model_config: Dict[str, Any]
    gate_config: ConfidenceGateConfig
    decode_action_chunk_to_command: Callable[..., Tuple[float, float]] = decode_action_chunk_to_command
    drift_monitor: Optional[TemporalConvDriftMonitor] = None
    drift_monitor_thresholds: Optional[Dict[str, float]] = None
    dimensionless_proprio: bool = False
    decoupled_dual_branch: bool = False
    branch_a_frozen_ortho: bool = False


# ---------------------------------------------------------------------------
# Lazy Local-Only MuJoCo Collector & Non-Privileged Aerial Sensor Suite
# ---------------------------------------------------------------------------

def _import_local_sim_deps() -> Tuple[Any, Any, Any, Any, Any, Any, Any, Any]:
    """Lazy-import MuJoCo + simulator dependencies ONLY for local data collection."""
    os.environ.setdefault("MUJOCO_GL", "osmesa")
    import mujoco  # type: ignore
    from scipy.ndimage import gaussian_filter  # type: ignore
    from u_physreuse.eval.baselines import build_pose_indexed_aerial_crop_fn
    from u_physreuse.sim.mujoco_traps_builder import (
        CrossUmweltMuJoCoEnv,
        _surface_height_at,
        build_mujoco_traps_xml,
    )
    from u_physreuse.sim.universal_scene import (
        CameraSpec,
        PBRMaterialSpec,
        TrapZoneSpec,
        UniversalSceneSpec,
        export_universal_meshes,
    )

    return (
        mujoco,
        gaussian_filter,
        build_pose_indexed_aerial_crop_fn,
        CrossUmweltMuJoCoEnv,
        _surface_height_at,
        build_mujoco_traps_xml,
        (CameraSpec, PBRMaterialSpec, TrapZoneSpec, UniversalSceneSpec),
        export_universal_meshes,
    )


def _zone_contains_xy(z: Any, x: float, y: float) -> bool:
    return (
        abs(x - float(z.center_xyz[0])) <= 0.5 * float(z.size_xyz[0])
        and abs(y - float(z.center_xyz[1])) <= 0.5 * float(z.size_xyz[1])
    )


def build_disjoint_training_scene(site_idx: int, seed: int) -> Any:
    """Construct a training-site `UniversalSceneSpec` disjoint from eval corridor traps.

    Uses real `vegetation_canopy` (stiffness/drag physics), `flat_patch` (Chrono SCM soil),
    `slope_ramp` (3D inclined ramp colliders + Chrono SCM), and `drift_corridor` (runtime
    payload/friction/torque drift), plus calibrated overhead RGB/LWIR cameras.
    """
    _, _, _, _, _, _, (CameraSpec, PBRMaterialSpec, TrapZoneSpec, UniversalSceneSpec), export_universal_meshes = (
        _import_local_sim_deps()
    )
    rng = np.random.default_rng(_stable_seed("train_site", site_idx, seed))
    mesh_map = export_universal_meshes()

    def _rel_if_exists(rel: str) -> str:
        return rel if (PROJECT_ROOT / rel).is_file() else ""

    materials: Dict[str, Any] = {
        "ground_trail": PBRMaterialSpec(
            material_id="ground_trail",
            polyhaven_id="",
            diffuse_rel=_rel_if_exists("assets/u_physreuse/textures/corridor_ground.png"),
            normal_gl_rel="",
            roughness_rel="",
            mjcf_png_rel=_rel_if_exists("assets/u_physreuse/textures/corridor_ground.png"),
            uv_repeat=(1.0, 1.0),
            roughness=0.96,
            base_rgba=(0.36, 0.36, 0.34, 1.0),
        ),
        "tall_grass": PBRMaterialSpec(
            material_id="tall_grass",
            polyhaven_id="grass_path_2",
            diffuse_rel=_rel_if_exists("assets/pbr_textures/grass_path_2/diffuse.jpg"),
            normal_gl_rel="",
            roughness_rel="",
            mjcf_png_rel=_rel_if_exists("assets/pbr_textures/_mjcf_png/grass.png"),
            uv_repeat=(1.0, 1.0),
            texture_tint=(0.34, 0.63, 0.23),
            base_rgba=(0.24, 0.39, 0.19, 1.0),
        ),
        "grass_bed": PBRMaterialSpec(
            material_id="grass_bed",
            polyhaven_id="grass_path_2",
            diffuse_rel="",
            normal_gl_rel="",
            roughness_rel="",
            mjcf_png_rel=_rel_if_exists("assets/pbr_textures/_mjcf_png/grass.png"),
            uv_repeat=(1.0, 1.0),
            texture_tint=(0.24, 0.39, 0.19),
            base_rgba=(0.24, 0.39, 0.19, 1.0),
        ),
        "bare_mud": PBRMaterialSpec(
            material_id="bare_mud",
            polyhaven_id="brown_mud_02",
            diffuse_rel=_rel_if_exists("assets/pbr_textures/brown_mud_02/diffuse.jpg"),
            normal_gl_rel="",
            roughness_rel="",
            mjcf_png_rel=_rel_if_exists("assets/pbr_textures/_mjcf_png/mud.png"),
            uv_repeat=(1.75, 1.15),
            texture_tint=(0.91, 0.83, 0.70),
            roughness=0.94,
            base_rgba=(0.33, 0.26, 0.19, 1.0),
        ),
        "gravel_slope": PBRMaterialSpec(
            material_id="gravel_slope",
            polyhaven_id="rocky_terrain_02",
            diffuse_rel=_rel_if_exists("assets/u_physreuse/textures/rocky_terrain_02.png"),
            normal_gl_rel="",
            roughness_rel="",
            mjcf_png_rel=_rel_if_exists("assets/u_physreuse/textures/rocky_terrain_02.png"),
            uv_repeat=(1.0, 1.0),
            texture_tint=(0.94, 0.87, 0.78),
            base_rgba=(0.45, 0.43, 0.39, 1.0),
        ),
    }

    # Disjoint training patches along a 60 m corridor (distinct x/y locations, slopes & physics from eval)
    y_flip = -1.0 if (site_idx % 2 == 1) else 1.0
    veg_x = 9.5 + float(rng.uniform(-0.8, 0.8))
    soil_x = 21.0 + float(rng.uniform(-1.0, 1.0))
    slope_x = 34.5 + float(rng.uniform(-0.8, 0.8))

    zones = [
        # Vegetation compliance pair (real vegetation_canopy drag/stiffness physics)
        TrapZoneSpec(
            zone_id=f"tr_s{site_idx}_compliant_meadow",
            trap_group="train_veg",
            oracle_semantic="tall_grass",
            center_xyz=(veg_x, -3.0 * y_flip, 0.0),
            size_xyz=(6.0, 4.0, 0.62),
            material_id="tall_grass",
            geometry_type="vegetation_canopy",
            mesh_rel=mesh_map["trap1_vegetation_tuft"],
            surface_mu=float(rng.uniform(0.68, 0.76)),
            bending_stiffness_n_per_m=float(rng.uniform(14.0, 26.0)),
            drag_damping_ns_per_m=24.0,
            moisture_fraction=0.14,
            thermal_delta_c=-0.5,
            canopy_transmittance=0.68,
            lidar_intensity_mean=0.64,
            is_hazardous_for_heavy_wheeled=False,
            is_hazardous_for_light_rover=False,
        ),
        TrapZoneSpec(
            zone_id=f"tr_s{site_idx}_woody_brush",
            trap_group="train_veg",
            oracle_semantic="tall_grass",
            center_xyz=(veg_x, 3.0 * y_flip, 0.0),
            size_xyz=(6.0, 4.0, 0.62),
            material_id="tall_grass",
            geometry_type="vegetation_canopy",
            mesh_rel=mesh_map["trap1_vegetation_tuft"],
            surface_mu=0.64,
            bending_stiffness_n_per_m=float(rng.uniform(1450.0, 1900.0)),
            drag_damping_ns_per_m=420.0,
            moisture_fraction=0.12,
            thermal_delta_c=1.7,
            canopy_transmittance=0.16,
            lidar_intensity_mean=0.64,
            is_hazardous_for_heavy_wheeled=True,
            is_hazardous_for_light_rover=True,
        ),
        # Bare soil bearing pair (Chrono SCM deformable soil)
        TrapZoneSpec(
            zone_id=f"tr_s{site_idx}_baked_clay",
            trap_group="train_soil",
            oracle_semantic="mud",
            center_xyz=(soil_x, -3.0 * y_flip, 0.0),
            size_xyz=(7.0, 4.0, 0.02),
            material_id="bare_mud",
            geometry_type="flat_patch",
            surface_mu=float(rng.uniform(0.74, 0.82)),
            chrono_soil_profile="compact_dry_loam",
            moisture_fraction=0.09,
            thermal_delta_c=3.5,
            canopy_transmittance=1.0,
            lidar_intensity_mean=0.67,
            is_hazardous_for_heavy_wheeled=False,
            is_hazardous_for_light_rover=False,
        ),
        TrapZoneSpec(
            zone_id=f"tr_s{site_idx}_wet_bog",
            trap_group="train_soil",
            oracle_semantic="mud",
            center_xyz=(soil_x, 3.0 * y_flip, 0.0),
            size_xyz=(7.0, 4.0, 0.02),
            material_id="bare_mud",
            geometry_type="flat_patch",
            surface_mu=float(rng.uniform(0.20, 0.28)),
            chrono_soil_profile="wet_soft_mud_sand",
            moisture_fraction=0.84,
            thermal_delta_c=-3.3,
            canopy_transmittance=1.0,
            lidar_intensity_mean=0.64,
            is_hazardous_for_heavy_wheeled=True,
            is_hazardous_for_light_rover=True,
        ),
        # Granular slope pair (real 3D slope_ramp colliders + Chrono SCM; 15.0 deg disjoint from eval 17.5 deg)
        TrapZoneSpec(
            zone_id=f"tr_s{site_idx}_packed_incline",
            trap_group="train_granular",
            oracle_semantic="gravel_slope",
            center_xyz=(slope_x, -3.0 * y_flip, 0.0),
            size_xyz=(10.0, 4.5, 1.01),
            material_id="gravel_slope",
            geometry_type="slope_ramp",
            mesh_rel=mesh_map["trap3_slope_ramp"],
            slope_deg=15.0,
            surface_mu=float(rng.uniform(0.72, 0.78)),
            chrono_soil_profile="compact_dry_loam",
            moisture_fraction=0.11,
            thermal_delta_c=2.4,
            canopy_transmittance=1.0,
            lidar_intensity_mean=0.73,
            is_hazardous_for_heavy_wheeled=False,
            is_hazardous_for_light_rover=False,
        ),
        TrapZoneSpec(
            zone_id=f"tr_s{site_idx}_loose_talus",
            trap_group="train_granular",
            oracle_semantic="gravel_slope",
            center_xyz=(slope_x, 3.0 * y_flip, 0.0),
            size_xyz=(10.0, 4.5, 1.01),
            material_id="gravel_slope",
            geometry_type="slope_ramp",
            mesh_rel=mesh_map["trap3_slope_ramp"],
            slope_deg=15.0,
            surface_mu=float(rng.uniform(0.24, 0.30)),
            chrono_soil_profile="loose_dry_sand",
            moisture_fraction=0.11,
            thermal_delta_c=4.5,
            canopy_transmittance=1.0,
            lidar_intensity_mean=0.33,
            is_hazardous_for_heavy_wheeled=True,
            is_hazardous_for_light_rover=True,
        ),
        # Runtime drift corridor
        TrapZoneSpec(
            zone_id=f"tr_s{site_idx}_drift_corridor",
            trap_group="train_drift",
            oracle_semantic="mixed_corridor",
            center_xyz=(49.0, 0.0, 0.0),
            size_xyz=(14.0, 9.0, 0.02),
            material_id="bare_mud",
            geometry_type="drift_corridor",
            surface_mu=0.50,
            chrono_soil_profile="wet_soft_mud_sand",
            moisture_fraction=0.56,
            thermal_delta_c=-1.6,
            canopy_transmittance=1.0,
            lidar_intensity_mean=0.65,
            is_hazardous_for_heavy_wheeled=True,
            is_hazardous_for_light_rover=False,
        ),
    ]

    # Calibrated overhead UAV cameras covering 100% of the training corridor x in [-3, 64] m
    cameras = [
        CameraSpec(
            camera_id="uav_nadir_rgb",
            role="uav_rgb",
            pos_xyz=(16.0, 0.0, 35.0),
            lookat_xyz=(16.0, 0.0, 0.0),
            up_xyz=(1.0, 0.0, 0.0),
            resolution_wh=(640, 480),
            hfov_deg=72.0,
            modality="rgb",
        ),
        CameraSpec(
            camera_id="uav_nadir_rgb_east",
            role="uav_rgb",
            pos_xyz=(44.0, 0.0, 35.0),
            lookat_xyz=(44.0, 0.0, 0.0),
            up_xyz=(1.0, 0.0, 0.0),
            resolution_wh=(640, 480),
            hfov_deg=72.0,
            modality="rgb",
        ),
        CameraSpec(
            camera_id="uav_nadir_lwir",
            role="uav_lwir",
            pos_xyz=(29.0, 0.0, 50.0),
            lookat_xyz=(29.0, 0.0, 0.0),
            up_xyz=(1.0, 0.0, 0.0),
            resolution_wh=(640, 512),
            hfov_deg=84.0,
            modality="lwir_16bit",
        ),
    ]

    return UniversalSceneSpec(
        scene_id=f"train_site_{site_idx:02d}",
        world_size_xy_m=(90.0, 40.0),
        world_x_range_m=(-5.0, 85.0),
        world_y_range_m=(-20.0, 20.0),
        materials=materials,
        trap_zones=zones,
        cameras=cameras,
        drift_config={
            "drift_trigger_x_m": 42.0,
            "corridor_x_range_m": [42.0, 56.0],
            "drift_events": {
                "payload_surge_ratio": [0.25, 0.50],
                "mud_tire_friction_decay": 0.35,
                "mud_tire_decay_duration_s": 45.0,
                "quadruped_front_leg_torque_scale": 0.45,
            },
        },
    )


class _OverheadLidarRaster:
    """Pre-scanned overhead LiDAR DSM / canopy-transmittance / reflectance raster.

    Generated once at site setup from aerial geometry & LiDAR return physics; at query time,
    `sample(x, y, ...)` reads ONLY the blurred/noisy sensor raster with zero `TrapZoneSpec` access.
    """

    def __init__(
        self,
        x_min: float,
        y_min: float,
        res_m: float,
        height_grid: np.ndarray,
        slope_deg_grid: np.ndarray,
        trans_grid: np.ndarray,
        intensity_grid: np.ndarray,
    ) -> None:
        self.x_min = float(x_min)
        self.y_min = float(y_min)
        self.res_m = float(res_m)
        self.height_grid = height_grid
        self.slope_deg_grid = slope_deg_grid
        self.trans_grid = trans_grid
        self.intensity_grid = intensity_grid

    @classmethod
    def from_scene(cls, scene: Any, resolution_m: float = 0.25, seed: int = 42) -> "_OverheadLidarRaster":
        _, gaussian_filter, _, _, _surface_height_at, _, _, _ = _import_local_sim_deps()
        rng = np.random.default_rng(_stable_seed("lidar_raster", scene.scene_id, seed))
        x_min, x_max = -4.0, 68.0
        y_min, y_max = -12.0, 12.0
        xs = np.arange(x_min, x_max + 0.5 * resolution_m, resolution_m, dtype=np.float32)
        ys = np.arange(y_min, y_max + 0.5 * resolution_m, resolution_m, dtype=np.float32)
        nx, ny = len(xs), len(ys)

        height_grid = np.zeros((nx, ny), dtype=np.float32)
        trans_grid = np.full((nx, ny), 1.0, dtype=np.float32)
        intensity_grid = np.full((nx, ny), 0.68, dtype=np.float32)

        for z in scene.trap_zones:
            cx, cy, _ = z.center_xyz
            hx, hy = 0.5 * float(z.size_xyz[0]), 0.5 * float(z.size_xyz[1])
            ix = np.where(np.abs(xs - cx) <= hx)[0]
            iy = np.where(np.abs(ys - cy) <= hy)[0]
            if ix.size == 0 or iy.size == 0:
                continue
            trans_grid[np.ix_(ix, iy)] = float(z.canopy_transmittance)
            intensity_grid[np.ix_(ix, iy)] = float(z.lidar_intensity_mean)
            if z.geometry_type == "slope_ramp":
                for i in ix:
                    xv = float(xs[i])
                    for j in iy:
                        yv = float(ys[j])
                        height_grid[i, j] = max(height_grid[i, j], float(_surface_height_at(z, xv, yv)))

        # Compute observable DSM slope strictly via finite-difference elevation gradient
        dz_dx, dz_dy = np.gradient(height_grid, resolution_m)
        slope_deg_grid = np.degrees(np.arctan(np.hypot(dz_dx, dz_dy))).astype(np.float32)

        # Simulate finite aerial LiDAR beam footprint & sensor noise
        sigma_px = max(0.6, 0.30 / resolution_m)
        slope_deg_grid = np.clip(
            gaussian_filter(slope_deg_grid, sigma=sigma_px) + rng.normal(0.0, 0.25, size=slope_deg_grid.shape),
            0.0,
            45.0,
        ).astype(np.float32)
        trans_grid = np.clip(
            gaussian_filter(trans_grid, sigma=sigma_px) + rng.normal(0.0, 0.015, size=trans_grid.shape),
            0.0,
            1.0,
        ).astype(np.float32)
        intensity_grid = np.clip(
            gaussian_filter(intensity_grid, sigma=sigma_px) + rng.normal(0.0, 0.015, size=intensity_grid.shape),
            0.0,
            1.0,
        ).astype(np.float32)

        return cls(
            x_min=x_min,
            y_min=y_min,
            res_m=resolution_m,
            height_grid=height_grid,
            slope_deg_grid=slope_deg_grid,
            trans_grid=trans_grid,
            intensity_grid=intensity_grid,
        )

    def _index(self, x: float, y: float) -> Tuple[int, int]:
        ix = int(np.clip(round((float(x) - self.x_min) / self.res_m), 0, self.height_grid.shape[0] - 1))
        iy = int(np.clip(round((float(y) - self.y_min) / self.res_m), 0, self.height_grid.shape[1] - 1))
        return ix, iy

    def sample_height(self, x: float, y: float) -> float:
        ix, iy = self._index(x, y)
        return float(self.height_grid[ix, iy])

    def sample_channels(
        self,
        x: float,
        y: float,
        altitude_m: float,
        rng: np.random.Generator,
    ) -> Tuple[float, float, float]:
        """Return `(canopy_transmittance, lidar_intensity, slope_deg)` strictly from pre-scanned raster."""
        ix, iy = self._index(x, y)
        alt_scale = max(0.6, float(altitude_m) / 35.0)
        canopy_trans = float(np.clip(float(self.trans_grid[ix, iy]) + rng.normal(0.0, 0.02 * alt_scale), 0.0, 1.0))
        lidar_int = float(np.clip(float(self.intensity_grid[ix, iy]) + rng.normal(0.0, 0.02 * alt_scale), 0.0, 1.0))
        slope_deg = float(max(0.0, float(self.slope_deg_grid[ix, iy]) + rng.normal(0.0, 0.35 * alt_scale)))
        return canopy_trans, lidar_int, slope_deg


class _TrainingAerialSensorSuite:
    """Strictly non-privileged aerial sensor observer for training-site rollouts.

    Structurally holds ZERO reference to `scene.trap_zones` or any GT physical labels.
    Reads ONLY rendered overhead RGB frames, calibrated 16-bit LWIR thermal map, and
    pre-scanned overhead LiDAR raster, outputting the exact 8-D observable vector used by
    `run_closed_loop_benchmark.py`.
    """

    def __init__(
        self,
        lwir_cam: Any,
        ambient_temp_c: float,
        crop_fn: Callable[[float, float], Optional[np.ndarray]],
        lwir_map_ck: np.ndarray,
        lidar_raster: _OverheadLidarRaster,
    ) -> None:
        self.ambient_temp_c = float(ambient_temp_c)
        self.crop_fn = crop_fn
        self.lwir_map_ck = np.asarray(lwir_map_ck, dtype=np.uint16)
        self.lidar_raster = lidar_raster
        self._lwir_proj = CameraExtrinsicsIntrinsics(
            pos_xyz=tuple(float(v) for v in lwir_cam.pos_xyz),
            lookat_xyz=tuple(float(v) for v in lwir_cam.lookat_xyz),
            up_xyz=tuple(float(v) for v in lwir_cam.up_xyz),
            width=int(self.lwir_map_ck.shape[1]),
            height=int(self.lwir_map_ck.shape[0]),
            hfov_deg=float(lwir_cam.hfov_deg),
        )

    def _sample_lwir_delta_c(self, x: float, y: float) -> float:
        z_g = self.lidar_raster.sample_height(x, y)
        right, true_up, forward = self._lwir_proj.basis()
        rel = np.array([x, y, z_g], dtype=np.float64) - np.asarray(self._lwir_proj.pos_xyz, dtype=np.float64)
        z_depth = float(np.dot(rel, forward))
        if z_depth > 1e-3:
            f = self._lwir_proj.focal_px()
            u = 0.5 * self._lwir_proj.width + f * (float(np.dot(rel, right)) / z_depth)
            v = 0.5 * self._lwir_proj.height - f * (float(np.dot(rel, true_up)) / z_depth)
            if 2.0 <= u < self._lwir_proj.width - 2.0 and 2.0 <= v < self._lwir_proj.height - 2.0:
                iu, iv = int(round(u)), int(round(v))
                patch = self.lwir_map_ck[iv - 2 : iv + 3, iu - 2 : iu + 3].astype(np.float64)
                temp_c = float(np.mean(patch)) / 100.0 - 273.15
                return temp_c - self.ambient_temp_c
        return 0.0

    def observe_at_xy(
        self,
        x: float,
        y: float,
        altitude_m: float,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Return strictly observable 8-D aerial sensor vector matching `run_closed_loop_benchmark.py`."""
        alt_scale = max(0.6, float(altitude_m) / 35.0)
        crop = self.crop_fn(x, y)
        if crop is not None and crop.size > 0:
            crop_f = crop.astype(np.float32) / 255.0
            mean_rgb = crop_f.mean(axis=(0, 1))
            gray = crop_f.mean(axis=-1)
            gray_std = float(gray.std()) / math.sqrt(alt_scale)
            rgb_feats = np.array(
                [float(mean_rgb[0]), float(mean_rgb[1]), float(mean_rgb[2]), gray_std],
                dtype=np.float32,
            )
        else:
            # Neutral uninformative out-of-frustum fallback (never inspects scene.trap_zones!)
            rgb_noisy = np.clip(
                np.array([0.35, 0.36, 0.34], dtype=np.float32) + rng.normal(0.0, 0.02 * alt_scale, size=3),
                0.0,
                1.0,
            ).astype(np.float32)
            rgb_feats = np.array(
                [float(rgb_noisy[0]), float(rgb_noisy[1]), float(rgb_noisy[2]), 0.10 / math.sqrt(alt_scale)],
                dtype=np.float32,
            )

        lwir_delta = self._sample_lwir_delta_c(x, y) + float(rng.normal(0.0, 0.08 * alt_scale))
        canopy_trans, lidar_int, slope_deg = self.lidar_raster.sample_channels(x, y, altitude_m=altitude_m, rng=rng)

        return np.array(
            [
                rgb_feats[0],
                rgb_feats[1],
                rgb_feats[2],
                rgb_feats[3],
                lwir_delta / 5.0,
                canopy_trans,
                lidar_int,
                slope_deg / 20.0,
            ],
            dtype=np.float32,
        )


def _build_site_aerial_sensor_suite(env: Any, scene: Any, seed: int) -> _TrainingAerialSensorSuite:
    """Render overhead RGB frames via MuJoCo + synthesize 16-bit LWIR + pre-scan LiDAR raster."""
    mujoco, _, build_pose_indexed_aerial_crop_fn, _, _, _, _, _ = _import_local_sim_deps()

    # Park robot outside overhead camera frustum so terrain-only aerial maps are rendered
    saved_qpos = env.data.qpos.copy()
    saved_qvel = env.data.qvel.copy()
    env.data.qpos[0] = -40.0
    env.data.qpos[1] = -35.0
    mujoco.mj_forward(env.model, env.data)

    overhead_frames: List[Tuple[np.ndarray, Any]] = []
    rgb_cams = [c for c in scene.cameras if c.modality == "rgb"]
    for cam in rgb_cams:
        w, h = int(cam.resolution_wh[0]), int(cam.resolution_wh[1])
        renderer = mujoco.Renderer(env.model, height=h, width=w)
        try:
            renderer.update_scene(env.data, camera=cam.camera_id)
            img = renderer.render().copy()
        finally:
            renderer.close()
        overhead_frames.append((img, cam))

    env.data.qpos[:] = saved_qpos
    env.data.qvel[:] = saved_qvel
    mujoco.mj_forward(env.model, env.data)

    crop_fn = build_pose_indexed_aerial_crop_fn(scene, overhead_frames=overhead_frames, patch_hw=(64, 64))
    lwir_cam = next(c for c in scene.cameras if c.camera_id == "uav_nadir_lwir")
    lwir_map_ck = env.synthesize_uav_lwir_map(
        width=int(lwir_cam.resolution_wh[0]),
        height=int(lwir_cam.resolution_wh[1]),
        seed=_stable_seed(seed, scene.scene_id, "lwir"),
    )
    lidar_raster = _OverheadLidarRaster.from_scene(scene, resolution_m=0.25, seed=seed)
    return _TrainingAerialSensorSuite(
        lwir_cam=lwir_cam,
        ambient_temp_c=float(scene.ambient_temp_c),
        crop_fn=crop_fn,
        lwir_map_ck=lwir_map_ck,
        lidar_raster=lidar_raster,
    )


class _RolloutActuatorDriver:
    """200 Hz MuJoCo actuator controller for wheeled, tracked, and 12-DoF quadrupeds."""

    def __init__(self, env: Any, mu_raw: np.ndarray) -> None:
        mujoco, *_ = _import_local_sim_deps()
        self._mujoco = mujoco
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
        self._v_err_int = 0.0
        self._last_vmc_power_w = 0.0

    def step_ctrl(self, v_cmd: float, yaw_rate_cmd: float) -> np.ndarray:
        if not self.is_quad:
            self._last_vmc_power_w = 0.0
            _, _, yaw = _quat_to_rpy(self.env.data.qpos[3:7])
            v_fwd = float(self.env.data.qvel[0]) * math.cos(yaw) + float(self.env.data.qvel[1]) * math.sin(yaw)
            v_err = float(v_cmd) - v_fwd
            self._v_err_int = float(np.clip(self._v_err_int + v_err * float(self.env.model.opt.timestep), -2.5, 2.5))
            v_ctrl = float(v_cmd) + 1.2 * v_err + 2.5 * self._v_err_int
            vl = float(np.clip((v_ctrl - 1.45 * self.track_w * yaw_rate_cmd) / self.wheel_r, -25.0, 25.0))
            vr = float(np.clip((v_ctrl + 1.45 * self.track_w * yaw_rate_cmd) / self.wheel_r, -25.0, 25.0))
            return np.array([vl if "_l_" in n else vr for n in self.act_names], dtype=np.float64)

        sim_t = float(self.env.data.time)
        ctrl = np.zeros(self.env.model.nu, dtype=np.float64)
        stride_amp = 0.34 * min(1.0, max(0.25, v_cmd / 1.5))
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
        # Gate VMC assist on actual ground contact so no unphysical midair thrust is applied
        has_ground_contact = False
        for c_i in range(int(self.env.data.ncon)):
            c = self.env.data.contact[c_i]
            b1 = int(self.env.model.geom_bodyid[int(c.geom[0])])
            b2 = int(self.env.model.geom_bodyid[int(c.geom[1])])
            if (b1 == 0) != (b2 == 0):
                has_ground_contact = True
                break
        if has_ground_contact:
            max_f = 2.1 * self.mass_nom * 9.81
            fx = float(np.clip(self.mass_nom * 26.0 * (vx_des - vx_cur), -max_f, max_f))
            fy = float(np.clip(self.mass_nom * 26.0 * (vy_des - vy_cur), -max_f, max_f))
            fz = float(0.45 * self.mass_nom * 9.81)
            tx = float(np.clip(-self.mass_nom * 5.5 * roll - self.mass_nom * 1.1 * wx_cur, -340.0, 340.0))
            ty = float(np.clip(-self.mass_nom * 5.5 * pitch - self.mass_nom * 1.1 * wy_cur, -340.0, 340.0))
            tz = float(np.clip(self.mass_nom * 4.5 * (yaw_rate_cmd - wz_cur), -340.0, 340.0))
            vmc_w = np.array([fx, fy, fz, tx, ty, tz], dtype=np.float64)
            self.env.data.qfrc_applied[0:6] = vmc_w
            self._last_vmc_power_w = float(
                abs(fx * vx_cur + fy * vy_cur + fz * float(self.env.data.qvel[2]))
                + abs(tx * wx_cur + ty * wy_cur + tz * wz_cur)
            )
        else:
            self.env.data.qfrc_applied[0:6] = 0.0
            self._last_vmc_power_w = 0.0
        return ctrl


def _select_episode_spawn(
    scene: Any,
    regime_idx: int,
    lane_variant: int,
) -> Tuple[float, float, float, float, str, str]:
    """Select curriculum spawn `(start_x, start_y, goal_x, goal_y, regime, mode)` across all terrain regimes.

    Cycles across `train_veg`, `train_soil`, `train_granular` (`slope_ramp`), and `train_drift`,
    covering both safe and hazardous lanes and alternating contact-probe vs oracle-demo episodes.
    """
    regime = TRAIN_TERRAIN_GROUPS[regime_idx % len(TRAIN_TERRAIN_GROUPS)]
    zones = [z for z in scene.trap_zones if z.trap_group == regime]
    drift_trigger_x = float(scene.drift_config.get("drift_trigger_x_m", 42.0))

    if regime == "train_drift":
        # Spawn ~1.6 m ahead of drift_trigger_x so OnlineDriftDetector finishes 16-step warmup
        # BEFORE crossing trigger_x and then experiences sustained post-drift physics.
        start_x = drift_trigger_x - 1.6
        start_y = -1.5 if (lane_variant % 2 == 0) else 1.5
        goal_x = 62.0
        goal_y = start_y
        mode = "probe" if (lane_variant % 2 == 0) else "demo"
        return start_x, start_y, goal_x, goal_y, regime, mode

    # Pick hazardous vs safe zone lane based on lane_variant
    haz_zones = [z for z in zones if z.is_hazardous_for_heavy_wheeled or z.is_hazardous_for_light_rover]
    safe_zones = [z for z in zones if z not in haz_zones]
    if lane_variant % 3 == 0 and haz_zones:
        target_zone = haz_zones[0]
        mode = "probe"  # Real physical contact with hazardous patch (for memory + UC-WM)
    elif lane_variant % 3 == 1 and haz_zones:
        target_zone = haz_zones[0]
        mode = "demo"  # Approach hazardous patch and execute safe teacher detour (for DiT-CFM)
    elif safe_zones:
        target_zone = safe_zones[0]
        mode = "demo"
    else:
        target_zone = zones[0]
        mode = "probe"

    front_edge_x = float(target_zone.center_xyz[0]) - 0.5 * float(target_zone.size_xyz[0])
    # Demo approaches slightly earlier so lookahead triggers detour cleanly; probe enters patch quickly
    lead_m = 2.6 if mode == "demo" else 1.1
    start_x = max(0.0, front_edge_x - lead_m)
    start_y = float(target_zone.center_xyz[1])
    goal_x = max(float(target_zone.center_xyz[0]) + 15.0, 58.0)
    goal_y = start_y
    return start_x, start_y, goal_x, goal_y, regime, mode


def _build_nonprivileged_obs_sequence(
    ep_record: Dict[str, Any],
    retriever: Optional[CrossEmbodimentExperienceRetriever],
    rng: np.random.Generator,
    drop_prob: float = 0.12,
) -> Tuple[List[np.ndarray], List[np.ndarray], int]:
    """Build strictly non-privileged `obs_64` sequence matching `run_closed_loop_benchmark.py`.

    Uses ONLY:
      - Observable lookahead aerial latent `z_look` (with optional packet-drop zeroing -> high uncertainty),
      - Leave-one-episode-out `CrossEmbodimentExperienceRetriever` `(pred_fail, sigma_unc)`,
      - `OnlineDriftDetector` on `phi_hat` (NEVER `env.drift_triggered` or GT zone physics!).
    """
    mu_raw = ep_record["mu_raw"]
    vmax = float(ep_record["vmax"])
    goal_x = float(ep_record["goal_x"])
    goal_y = float(ep_record["goal_y"])
    xs = ep_record["xs"]
    ys = ep_record["ys"]
    yaws = ep_record["yaws"]
    look_xs = ep_record["look_xs"]
    z_looks = ep_record["z_looks"]
    phi_hats = ep_record["phi_hats"]

    drift_detector = OnlineDriftDetector(latent_dim=32, warmup_steps=16, z_threshold=3.2, ema_alpha=0.05)
    drift_latch_ticks = 0
    avoid_until_x = -1e9
    caution_until_x = -1e9
    drift_detected_steps = 0

    obs_list: List[np.ndarray] = []
    z_policy_list: List[np.ndarray] = []

    for k in range(len(xs)):
        x = float(xs[k])
        y = float(ys[k])
        yaw = float(yaws[k])
        look_x = float(look_xs[k])
        phi_hat = phi_hats[k]

        drift_state = drift_detector.update(phi_hat)
        if drift_state.drift_detected:
            drift_latch_ticks = 30
            drift_detected_steps += 1
        elif drift_latch_ticks > 0:
            drift_latch_ticks -= 1
        eff_drift_prob = max(float(drift_state.drift_prob), 0.85 if drift_latch_ticks > 0 else 0.0)

        # Simulate occasional aerial packet drop / high uncertainty so policy trains on sigma_unc > 0.60 too
        if float(rng.random()) < drop_prob or retriever is None:
            z_comm = np.zeros_like(z_looks[k])
            pred_fail = 0.15
            sigma_unc = 0.75
        else:
            z_comm = z_looks[k]
            if float(np.linalg.norm(z_comm)) < 1e-6:
                pred_fail = 0.15
                sigma_unc = 0.75
            else:
                risk_pred, _ = retriever.query_and_predict(z_comm, mu_raw, phi_hat)
                pred_fail = float(np.clip(risk_pred.y_hat_phys[3], 0.0, 1.0))
                sigma_unc = float(risk_pred.sigma_unc)

        if pred_fail >= 0.40 and sigma_unc < 0.55:
            avoid_until_x = max(avoid_until_x, look_x + 6.0)
        elif pred_fail >= 0.20 and sigma_unc < 0.55:
            caution_until_x = max(caution_until_x, look_x + 1.5)

        avoid_active = x < avoid_until_x
        cautious_speed = (eff_drift_prob >= 0.50) or ((not avoid_active) and (x < caution_until_x))
        detour_y = -3.5 if goal_y >= 0.0 else 3.5
        active_target_y = detour_y if avoid_active else goal_y

        # Exact 10-channel obs_64 schema matching `run_closed_loop_benchmark.py:883-894`
        obs_64 = np.zeros(64, dtype=np.float32)
        obs_64[0] = float(np.clip((goal_x - x) / 40.0, -1.0, 2.5))
        obs_64[1] = float(np.clip((active_target_y - y) / 8.0, -1.0, 1.0))
        obs_64[2] = yaw / math.pi
        obs_64[3] = max(pred_fail, 0.60 if avoid_active else pred_fail)
        obs_64[4] = sigma_unc
        obs_64[5] = eff_drift_prob
        obs_64[6] = y / 6.0
        obs_64[7] = vmax / 2.5
        obs_64[8] = 1.0 if avoid_active else 0.0
        obs_64[9] = 1.0 if cautious_speed else 0.0

        obs_list.append(obs_64)
        z_policy_list.append(z_comm.astype(np.float32))

    return obs_list, z_policy_list, drift_detected_steps


def collect_mujoco_training_dataset(
    proprio_encoder: ProprioDynamicsEncoder,
    aerial_adapter: Optional[AerialLatentAdapter] = None,
    episodes_per_embodiment: int = 4,
    control_steps_per_episode: int = 80,
    action_horizon: int = 16,
    seed: int = 42,
    scratch_tmp_dir: Path = DEFAULT_SCRATCH_TMP,
    action_conditioned_memory: bool = True,
) -> Tuple[Dict[str, np.ndarray], CrossEmbodimentExperienceStore, AerialLatentAdapter, Dict[str, Any]]:
    """Collect real 200 Hz MuJoCo trajectories strictly across `TRAIN_EMBODIMENTS`."""
    _apply_cpu_nice(min_nice=10)
    mujoco, _, _, CrossUmweltMuJoCoEnv, _, build_mujoco_traps_xml, _, _ = _import_local_sim_deps()

    safe_tmp = _require_under_root(scratch_tmp_dir, SCRATCH_ROOT, label="scratch_tmp_dir")
    safe_tmp.mkdir(parents=True, exist_ok=True)

    adapter = aerial_adapter or AerialLatentAdapter()
    proprio_encoder.eval()

    substeps_per_ctrl = 10  # 200 Hz MuJoCo -> 20 Hz control logging
    raw_episodes: List[Dict[str, Any]] = []
    zone_group_contact_steps: Dict[str, int] = {g: 0 for g in TRAIN_TERRAIN_GROUPS}
    hazard_contact_steps = 0
    safe_contact_steps = 0
    drift_triggered_steps = 0
    per_emb_counts: Dict[str, int] = {e: 0 for e in TRAIN_EMBODIMENTS}

    # Pass 1: Execute real 200 Hz MuJoCo rollouts across all training embodiments & terrain regimes
    for emb_idx, emb_id in enumerate(TRAIN_EMBODIMENTS):
        mu_raw = load_embodiment_mu_16d(emb_id, cohort_yaml=DEFAULT_COHORT_YAML)
        mu_norm = normalize_mu_16d(mu_raw)
        base_mass_kg = float(mu_raw[0])
        is_quad = float(mu_raw[12]) > 0.5
        vmax = min(2.2, max(1.2, float(mu_raw[7]) * 0.68))

        conditioner = DualScaleEmbodimentConditioner(mu_raw, encoder=proprio_encoder, normalize_mu=True)
        hist_buf = ProprioHistoryBuffer(window_steps=200, sample_hz=100.0)

        for ep_i in range(episodes_per_embodiment):
            site_idx = ep_i + emb_idx * 7
            scene = build_disjoint_training_scene(site_idx=site_idx, seed=seed)
            xml_path = safe_tmp / f"train_{emb_id}_ep{ep_i}.xml"
            build_mujoco_traps_xml(scene, embodiment_id=emb_id, out_xml_path=xml_path, cohort_yaml=DEFAULT_COHORT_YAML)
            env = CrossUmweltMuJoCoEnv(xml_path, scene, emb_id)
            aerial_suite = _build_site_aerial_sensor_suite(env, scene, seed=_stable_seed(seed, emb_id, ep_i))

            ep_rng = np.random.default_rng(_stable_seed(seed, emb_id, ep_i))
            global_ep_idx = emb_idx * episodes_per_embodiment + ep_i
            if episodes_per_embodiment >= len(TRAIN_TERRAIN_GROUPS):
                regime_idx = ep_i % len(TRAIN_TERRAIN_GROUPS)
                lane_variant = (ep_i + emb_idx) % 3
            else:
                regime_idx = global_ep_idx % len(TRAIN_TERRAIN_GROUPS)
                lane_variant = global_ep_idx // len(TRAIN_TERRAIN_GROUPS)
            start_x, start_y, goal_x, goal_y, regime, mode = _select_episode_spawn(
                scene, regime_idx=regime_idx, lane_variant=lane_variant
            )

            env.reset()
            env.data.qpos[0] = start_x
            env.data.qpos[1] = start_y
            mujoco.mj_forward(env.model, env.data)

            hist_buf.reset()
            driver = _RolloutActuatorDriver(env, mu_raw)
            run_id = f"train_run_{emb_id}_{ep_i:02d}_{regime}_{mode}"

            def _read_state_12() -> np.ndarray:
                p = env.data.xpos[env.base_body_id]
                r, pit, yw = _quat_to_rpy(env.data.qpos[3:7])
                return np.array(
                    [
                        (goal_x - float(p[0])) / 50.0,
                        float(p[1]) / 10.0,
                        float(p[2]),
                        r,
                        pit,
                        yw,
                        float(env.data.qvel[0]),
                        float(env.data.qvel[1]),
                        float(env.data.qvel[2]),
                        float(env.data.qvel[3]),
                        float(env.data.qvel[4]),
                        float(env.data.qvel[5]),
                    ],
                    dtype=np.float32,
                )

            ep_states: List[np.ndarray] = [_read_state_12()]
            ep_xs: List[float] = []
            ep_ys: List[float] = []
            ep_yaws: List[float] = []
            ep_look_xs: List[float] = []
            ep_z_looks: List[np.ndarray] = []
            ep_z_contacts: List[np.ndarray] = []
            ep_phis: List[np.ndarray] = []
            ep_proprio_wins: List[np.ndarray] = []
            ep_drift_flags: List[float] = []
            ep_acts: List[np.ndarray] = []
            ep_slips: List[float] = []
            ep_fails: List[float] = []
            ep_energies: List[float] = []
            ep_rews: List[float] = []
            ep_lt_z: List[np.ndarray] = []
            ep_lt_mu: List[np.ndarray] = []
            ep_lt_phi: List[np.ndarray] = []
            ep_lt_proprio: List[np.ndarray] = []
            ep_lt_act: List[np.ndarray] = []
            ep_lt_y: List[np.ndarray] = []

            sim_dt = float(env.model.opt.timestep)
            ctrl_dt = substeps_per_ctrl * sim_dt
            total_ctrl = control_steps_per_episode + action_horizon

            for _step in range(total_ctrl):
                pre_pos = env.data.xpos[env.base_body_id].copy()
                pre_x, pre_y = float(pre_pos[0]), float(pre_pos[1])
                _, _, pre_yaw = _quat_to_rpy(env.data.qpos[3:7])

                # Strictly observable lookahead aerial latent (NO TrapZoneSpec access!)
                look_x = pre_x + 3.5
                look_y = goal_y
                obs_look_8d = aerial_suite.observe_at_xy(look_x, look_y, altitude_m=35.0, rng=ep_rng)
                z_look = adapter.encode(obs_look_8d, rng=ep_rng, comm_noise_std=0.02)

                # Encode proprioceptive latent phi_hat from rolling 2s @ 100 Hz window
                win_pre = hist_buf.get_window().astype(np.float32)
                _, phi_hat = conditioner.build_condition_vector(win_pre)

                # Privileged training-site teacher decision confined STRICTLY to demonstration action targets
                avoid_hazard_demo = False
                cautious_demo = False
                if mode == "demo":
                    look_zone_teacher = next(
                        (zp for zp in scene.trap_zones if _zone_contains_xy(zp, look_x, pre_y)),
                        None,
                    )
                    if look_zone_teacher is not None:
                        avoid_hazard_demo = (
                            (look_zone_teacher.bending_stiffness_n_per_m > 500.0 and not is_quad)
                            or (look_zone_teacher.surface_mu < 0.35 and base_mass_kg >= 45.0)
                            or (look_zone_teacher.slope_deg > 10.0 and look_zone_teacher.surface_mu < 0.35)
                        )
                        cautious_demo = (not avoid_hazard_demo) and (look_zone_teacher.surface_mu < 0.55)
                    if env.drift_triggered:
                        cautious_demo = True

                detour_y = -3.5 if goal_y >= 0.0 else 3.5
                if avoid_hazard_demo:
                    tgt_y = detour_y
                    v_tgt = 0.68 * vmax
                elif cautious_demo:
                    tgt_y = goal_y
                    v_tgt = 0.46
                else:
                    tgt_y = goal_y
                    v_tgt = 0.92 * vmax

                des_yaw = math.atan2(tgt_y - pre_y, 5.0)
                yaw_err = _wrap_angle(des_yaw - pre_yaw)
                w_tgt = float(np.clip(2.2 * yaw_err, -1.15, 1.15))
                compliance = 0.25 if (avoid_hazard_demo or cautious_demo) else 0.80

                act_6 = np.array(
                    [
                        v_tgt * 0.1,
                        float(np.clip(tgt_y - pre_y, -7.0, 7.0)) / 7.0,
                        yaw_err,
                        v_tgt,
                        w_tgt,
                        compliance,
                    ],
                    dtype=np.float32,
                )

                # Decode executed command using the EXACT same chunk-to-command decoder as benchmark inference
                v_cmd, w_cmd = decode_action_chunk_to_command(act_6, current_yaw=pre_yaw, nominal_vmax=vmax)

                # Step 200 Hz MuJoCo physics for 50 ms (10 substeps -> 20 Hz) and evaluate post-action physics
                slips_sub: List[float] = []
                mzs_sub: List[float] = []
                pws_sub: List[float] = []
                sub_fail_any = False
                contact_zones_seen: List[Any] = []

                for _ in range(substeps_per_ctrl):
                    ctrl = driver.step_ctrl(v_cmd=v_cmd, yaw_rate_cmd=w_cmd)
                    tel = env.step(ctrl, inject_drift=True)
                    hist_buf.push_telemetry(tel, cmd_speed_mps=v_cmd)

                    sub_x, sub_y = float(tel.pos_xyz[0]), float(tel.pos_xyz[1])
                    sub_vx, sub_vy = float(tel.vel_xyz[0]), float(tel.vel_xyz[1])
                    sub_actual_v = math.hypot(sub_vx, sub_vy)
                    sub_roll, sub_pitch, _ = _quat_to_rpy(env.data.qpos[3:7])
                    eff_mass_kg = float(np.sum(env.model.body_mass[1:]))

                    sub_zone = next((zp for zp in scene.trap_zones if _zone_contains_xy(zp, sub_x, sub_y)), None)
                    sub_slip = float(np.clip(tel.slip_ratio, 0.0, 1.0))
                    sub_mz = abs(float(tel.imu_z_accel) - 9.81)
                    sub_pw = max(0.0, float(tel.power_proxy_w)) + max(0.0, float(driver._last_vmc_power_w))

                    if abs(sub_roll) > 0.65 or abs(sub_pitch) > 0.65:
                        sub_fail_any = True

                    if sub_zone is not None:
                        contact_zones_seen.append(sub_zone)
                        eff_mu = float(sub_zone.surface_mu) * (0.65 if env.drift_triggered else 1.0)
                        if sub_zone.bending_stiffness_n_per_m > 500.0 and (not is_quad) and max(sub_actual_v, v_cmd) > 0.5:
                            sub_fail_any = True
                        elif eff_mu < 0.35 and eff_mass_kg >= 45.0 and max(sub_actual_v, v_cmd) > 0.6:
                            sub_fail_any = True
                        elif sub_zone.slope_deg > 10.0 and eff_mu < 0.35 and max(sub_actual_v, v_cmd) > 1.2:
                            sub_fail_any = True

                    slips_sub.append(sub_slip)
                    mzs_sub.append(sub_mz)
                    pws_sub.append(sub_pw)

                # Strictly post-action state, displacement progress, failure, and contact footprint
                post_pos = env.data.xpos[env.base_body_id].copy()
                post_x, post_y = float(post_pos[0]), float(post_pos[1])
                step_dx = post_x - pre_x
                progress_vx = step_dx / max(1e-6, ctrl_dt)

                mean_slip = float(np.mean(slips_sub))
                peak_slip = float(np.max(slips_sub))
                mean_mz = float(np.mean(mzs_sub))
                mean_pw = float(np.mean(pws_sub))
                energy_mp = mean_pw / max(1.0, base_mass_kg)
                cat_fail = 1.0 if sub_fail_any else 0.0

                # Track real physical terrain & drift coverage
                if env.drift_triggered:
                    drift_triggered_steps += 1
                if contact_zones_seen:
                    last_z = contact_zones_seen[-1]
                    if last_z.trap_group in zone_group_contact_steps:
                        zone_group_contact_steps[last_z.trap_group] += 1
                    if last_z.is_hazardous_for_heavy_wheeled or last_z.is_hazardous_for_light_rover:
                        hazard_contact_steps += 1
                    else:
                        safe_contact_steps += 1

                # Unnormalized physical reward strictly from executed post-action displacement, slip, failure, power
                step_rew = (base_mass_kg * 0.25) * (progress_vx * 1.5 - 1.2 * mean_slip - 3.0 * cat_fail) - 0.01 * mean_pw

                # Key contact footprint `(contact_x, contact_y)` to strictly observable aerial latent `z_contact`
                contact_x = 0.5 * (pre_x + post_x)
                contact_y = 0.5 * (pre_y + post_y)
                obs_contact_8d = aerial_suite.observe_at_xy(contact_x, contact_y, altitude_m=35.0, rng=ep_rng)
                z_contact = adapter.encode(obs_contact_8d, rng=ep_rng, comm_noise_std=0.02)
                win_post = hist_buf.get_window().astype(np.float32)
                _, phi_hat_post = conditioner.build_condition_vector(win_post)

                ep_states.append(_read_state_12())
                ep_xs.append(pre_x)
                ep_ys.append(pre_y)
                ep_yaws.append(pre_yaw)
                ep_look_xs.append(look_x)
                ep_z_looks.append(z_look)
                ep_z_contacts.append(z_contact)
                ep_phis.append(phi_hat)
                ep_proprio_wins.append(win_pre)
                # Training-only auxiliary supervision label for joint ProprioDynamicsEncoder training (NEVER in obs_64)
                ep_drift_flags.append(1.0 if env.drift_triggered else 0.0)
                ep_acts.append(act_6)
                ep_slips.append(peak_slip)
                ep_fails.append(cat_fail)
                ep_energies.append(energy_mp)
                ep_rews.append(float(step_rew))

                # Long-term memory record keyed to ACTUAL contact footprint `z_contact`
                contact_risk = 1.0 if cat_fail > 0.5 else float(np.clip(1.6 * peak_slip, 0.0, 0.34))
                y_rec = np.array(
                    [
                        float(np.clip(peak_slip, 0.0, 1.0)),
                        float(np.clip(mean_mz, 0.0, 500.0)),
                        float(np.clip(energy_mp, 0.0, 5000.0)),
                        contact_risk,
                    ],
                    dtype=np.float32,
                )
                ep_lt_z.append(z_contact)
                ep_lt_mu.append(mu_raw)
                act_summary_4 = np.array(
                    [
                        float(v_cmd),
                        float(w_cmd),
                        float(ctrl_dt),
                        1.0 if is_quad else 0.0,
                    ],
                    dtype=np.float32,
                )
                ep_lt_phi.append(phi_hat_post)
                ep_lt_proprio.append(win_post)
                ep_lt_act.append(act_summary_4)
                ep_lt_y.append(y_rec)

            raw_episodes.append(
                {
                    "emb_id": emb_id,
                    "mu_raw": mu_raw,
                    "mu_norm": mu_norm,
                    "vmax": vmax,
                    "goal_x": goal_x,
                    "goal_y": goal_y,
                    "site_id": scene.scene_id,
                    "run_id": run_id,
                    "regime": regime,
                    "mode": mode,
                    "states": ep_states,  # length total_ctrl + 1
                    "xs": ep_xs,
                    "ys": ep_ys,
                    "yaws": ep_yaws,
                    "look_xs": ep_look_xs,
                    "z_looks": ep_z_looks,
                    "z_contacts": ep_z_contacts,
                    "phi_hats": ep_phis,
                    "proprio_wins": ep_proprio_wins,
                    "drift_flags": ep_drift_flags,
                    "acts": ep_acts,
                    "slips": ep_slips,
                    "fails": ep_fails,
                    "energies": ep_energies,
                    "rews": ep_rews,
                    "lt_z": np.stack(ep_lt_z, axis=0),
                    "lt_mu": np.stack(ep_lt_mu, axis=0),
                    "lt_phi": np.stack(ep_lt_phi, axis=0),
                    "lt_proprio": np.stack(ep_lt_proprio, axis=0),
                    "lt_act": np.stack(ep_lt_act, axis=0),
                    "lt_y": np.stack(ep_lt_y, axis=0),
                }
            )

    # Populate full long-term experience store strictly from training contact-footprint records
    all_lt_z = np.concatenate([ep["lt_z"] for ep in raw_episodes], axis=0)
    all_lt_mu = np.concatenate([ep["lt_mu"] for ep in raw_episodes], axis=0)
    all_lt_phi = np.concatenate([ep["lt_phi"] for ep in raw_episodes], axis=0)
    all_lt_proprio = np.concatenate([ep["lt_proprio"] for ep in raw_episodes], axis=0)
    all_lt_act = np.concatenate([ep["lt_act"] for ep in raw_episodes], axis=0)
    all_lt_y = np.concatenate([ep["lt_y"] for ep in raw_episodes], axis=0)

    store = CrossEmbodimentExperienceStore(
        long_term_capacity=max(50_000, int(len(all_lt_z))),
        episodic_capacity=5_000,
        action_conditioned=bool(action_conditioned_memory),
    )
    store.add_long_term_batch(
        all_lt_z,
        all_lt_mu,
        all_lt_phi,
        all_lt_y,
        action_summary=all_lt_act if bool(action_conditioned_memory) else None,
    )
    store.warmup_index()

    # Pass 2: Build strictly non-privileged `obs_64` via leave-one-episode-out retrieval + OnlineDriftDetector
    all_states: List[np.ndarray] = []
    all_obs: List[np.ndarray] = []
    all_z_phys: List[np.ndarray] = []
    all_z_contact_seq: List[np.ndarray] = []
    all_mu_norm: List[np.ndarray] = []
    all_phi_hat: List[np.ndarray] = []
    all_proprio_seq: List[np.ndarray] = []
    all_drift_flag: List[float] = []
    all_action_chunks: List[np.ndarray] = []
    all_next_states: List[np.ndarray] = []
    all_slip_seq: List[np.ndarray] = []
    all_fail_seq: List[np.ndarray] = []
    all_energy_seq: List[np.ndarray] = []
    all_rewards: List[float] = []
    all_emb_ids: List[str] = []
    all_site_ids: List[str] = []
    all_run_ids: List[str] = []
    total_drift_detected_steps = 0

    for ep_idx, ep in enumerate(raw_episodes):
        other_eps = [raw_episodes[j] for j in range(len(raw_episodes)) if j != ep_idx]
        if other_eps:
            loo_z = np.concatenate([o["lt_z"] for o in other_eps], axis=0)
            loo_mu = np.concatenate([o["lt_mu"] for o in other_eps], axis=0)
            loo_phi = np.concatenate([o["lt_phi"] for o in other_eps], axis=0)
            loo_act = np.concatenate([o["lt_act"] for o in other_eps], axis=0)
            loo_y = np.concatenate([o["lt_y"] for o in other_eps], axis=0)
            loo_store = CrossEmbodimentExperienceStore(
                long_term_capacity=max(1024, int(len(loo_z))),
                episodic_capacity=256,
                action_conditioned=bool(action_conditioned_memory),
            )
            loo_store.add_long_term_batch(
                loo_z, loo_mu, loo_phi, loo_y,
                action_summary=loo_act if bool(action_conditioned_memory) else None,
            )
            loo_store.warmup_index()
            retriever_loo: Optional[CrossEmbodimentExperienceRetriever] = CrossEmbodimentExperienceRetriever(
                store=loo_store, k_long_term=8, k_episodic=4
            )
        else:
            retriever_loo = None

        obs_rng = np.random.default_rng(_stable_seed(seed, ep["run_id"], "nonpriv_obs"))
        ep_obs, ep_z_policy, ep_drift_det = _build_nonprivileged_obs_sequence(
            ep, retriever=retriever_loo, rng=obs_rng, drop_prob=0.12
        )
        total_drift_detected_steps += ep_drift_det

        # Build H-step windows with exact interval alignment:
        #   - action[t : t+H] drives interval [t : t+H] (slip, fail, energy, z_contact)
        #   - next_states are states[t+1 : t+1+H] resulting from action[t : t+H]
        for t in range(control_steps_per_episode):
            all_states.append(ep["states"][t])
            all_obs.append(ep_obs[t])
            all_z_phys.append(ep_z_policy[t])
            all_z_contact_seq.append(np.stack(ep["z_contacts"][t : t + action_horizon], axis=0))
            all_mu_norm.append(ep["mu_norm"])
            all_phi_hat.append(ep["phi_hats"][t])
            all_proprio_seq.append(ep["proprio_wins"][t])
            all_drift_flag.append(float(ep["drift_flags"][t]))
            all_action_chunks.append(np.stack(ep["acts"][t : t + action_horizon], axis=0))
            all_next_states.append(np.stack(ep["states"][t + 1 : t + 1 + action_horizon], axis=0))
            all_slip_seq.append(np.array(ep["slips"][t : t + action_horizon], dtype=np.float32))
            all_fail_seq.append(np.array(ep["fails"][t : t + action_horizon], dtype=np.float32))
            all_energy_seq.append(np.array(ep["energies"][t : t + action_horizon], dtype=np.float32))
            all_rewards.append(float(np.mean(ep["rews"][t : t + action_horizon])))
            all_emb_ids.append(ep["emb_id"])
            all_site_ids.append(ep["site_id"])
            all_run_ids.append(ep["run_id"])
            per_emb_counts[ep["emb_id"]] += 1

    _assert_zero_embodiment_leakage(all_emb_ids)

    # Verify terrain & drift coverage whenever multi-segment collection is run
    if episodes_per_embodiment >= 2:
        missing_groups = [g for g, cnt in zone_group_contact_steps.items() if cnt <= 0]
        if missing_groups:
            raise AssertionError(
                f"Training collection missed terrain contact coverage for groups: {missing_groups}; "
                f"counts={zone_group_contact_steps}"
            )
        if drift_triggered_steps <= 0:
            raise AssertionError("Training collection recorded 0 drift_triggered_steps; drift coverage missing.")

    train_mean_z = np.mean(all_lt_z, axis=0).astype(np.float32)

    dataset = {
        "states_0": np.stack(all_states, axis=0).astype(np.float32),
        "obs_emb": np.stack(all_obs, axis=0).astype(np.float32),
        "z_phys": np.stack(all_z_phys, axis=0).astype(np.float32),
        "z_phys_contact_seq": np.stack(all_z_contact_seq, axis=0).astype(np.float32),
        "mu_norm": np.stack(all_mu_norm, axis=0).astype(np.float32),
        "phi_hat": np.stack(all_phi_hat, axis=0).astype(np.float32),
        "proprio_seq": np.stack(all_proprio_seq, axis=0).astype(np.float32),
        "drift_flag": np.asarray(all_drift_flag, dtype=np.float32),
        "store_proprio_seq": all_lt_proprio.astype(np.float32),
        "action_chunks": np.stack(all_action_chunks, axis=0).astype(np.float32),
        "next_states": np.stack(all_next_states, axis=0).astype(np.float32),
        "slip_seq": np.stack(all_slip_seq, axis=0).astype(np.float32),
        "fail_seq": np.stack(all_fail_seq, axis=0).astype(np.float32),
        "energy_seq": np.stack(all_energy_seq, axis=0).astype(np.float32),
        "rewards": np.asarray(all_rewards, dtype=np.float32),
        "embodiment_ids": np.asarray(all_emb_ids, dtype=str),
        "site_ids": np.asarray(all_site_ids, dtype=str),
        "run_ids": np.asarray(all_run_ids, dtype=str),
        "train_mean_z": train_mean_z,
    }
    meta = {
        "num_samples": int(len(all_states)),
        "num_episodes": int(len(raw_episodes)),
        "train_embodiments": list(TRAIN_EMBODIMENTS),
        "heldout_embodiments": list(HELD_OUT_EMBODIMENTS),
        "per_embodiment_samples": per_emb_counts,
        "store_records": int(store.active_long_term_count),
        "store_footprint_mb": store.memory_footprint_mb(),
        "coverage": {
            "zone_group_contact_steps": zone_group_contact_steps,
            "hazard_contact_steps": int(hazard_contact_steps),
            "safe_contact_steps": int(safe_contact_steps),
            "drift_triggered_steps": int(drift_triggered_steps),
            "drift_detected_steps": int(total_drift_detected_steps),
        },
    }
    return dataset, store, adapter, meta


# ---------------------------------------------------------------------------
# Joint UC-WM (with ARN) + DiT-CFM Trainer
# ---------------------------------------------------------------------------

def _resolve_training_device(
    device: Optional[Union[str, torch.device]] = None,
    remote_colab: bool = False,
) -> torch.device:
    """Resolve compute device with strict local guardrails (`select_compute_device` + `nice >= 10`)."""
    if remote_colab:
        if os.environ.get("U_PHYSREUSE_COLAB_WORKER") != "1":
            raise RuntimeError("remote_colab=True is reserved for remote Colab A100 workers.")
        if device is not None:
            return torch.device(device)
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # ALL local execution routes through `select_compute_device` (<=12 GiB cap, >=4 GiB free reserve)
    prefer_gpu = True if device is None else (torch.device(device).type != "cpu")
    dev = select_compute_device(
        prefer_gpu=prefer_gpu,
        min_free_vram_gb=4.0,
        max_vram_gb=12.0,
        requested_device=device,
    )
    if dev.type == "cpu":
        _apply_cpu_nice(min_nice=10)
    return dev


def reencode_experience_store_phi(
    store: CrossEmbodimentExperienceStore,
    proprio_encoder: Union[ProprioDynamicsEncoder, SpectralSimNormControlEncoder],
    store_proprio_seq: np.ndarray,
    batch_size: int = 256,
    dimensionless_proprio: bool = False,
) -> CrossEmbodimentExperienceStore:
    """Rebuild long-term experience store with `phi_hat` re-encoded by a trained or Branch A encoder."""
    n_lt = store.active_long_term_count
    if len(store_proprio_seq) != n_lt:
        raise ValueError(f"store_proprio_seq length {len(store_proprio_seq)} != store records {n_lt}")
    lt = store.memory.long_term[:n_lt]
    mu_raw_lt = lt["mu"].astype(np.float32)
    seq_in = (
        normalize_proprio_buckingham_pi(store_proprio_seq, mu_raw_lt)
        if dimensionless_proprio
        else np.asarray(store_proprio_seq, dtype=np.float32)
    )
    assert isinstance(seq_in, np.ndarray)
    proprio_encoder.eval()
    phi_chunks: List[np.ndarray] = []
    for start in range(0, n_lt, batch_size):
        phi_chunks.append(proprio_encoder.encode_numpy(seq_in[start : start + batch_size]))
    new_phi = np.concatenate(phi_chunks, axis=0).astype(np.float32) if phi_chunks else np.zeros((0, 32), dtype=np.float32)
    is_ac_store = bool(getattr(store, "action_conditioned", False))
    rebuilt = CrossEmbodimentExperienceStore(
        long_term_capacity=len(store.memory.long_term),
        episodic_capacity=len(store.memory.episodic),
        action_conditioned=is_ac_store,
    )
    if n_lt > 0:
        act_lt = lt["action_summary"].astype(np.float32) if is_ac_store else None
        rebuilt.add_long_term_batch(
            lt["z_phys"].astype(np.float32),
            mu_raw_lt,
            new_phi,
            lt["y_phys"].astype(np.float32),
            action_summary=act_lt,
        )
    rebuilt.warmup_index()
    return rebuilt


def _build_mu_raw_per_sample(emb_ids: Sequence[str]) -> np.ndarray:
    cache: Dict[str, np.ndarray] = {
        e: load_embodiment_mu_16d(e, cohort_yaml=DEFAULT_COHORT_YAML) for e in TRAIN_EMBODIMENTS
    }
    return np.stack([cache[str(e)] for e in emb_ids], axis=0).astype(np.float32)


def train_ucwm_cfm_joint(
    dataset: Dict[str, np.ndarray],
    epochs: int = 30,
    batch_size: int = 64,
    lr: float = 3e-3,
    wm_hidden_dim: int = 64,
    dit_d_model: int = 48,
    dit_n_layers: int = 2,
    seed: int = 42,
    device: Optional[Union[str, torch.device]] = None,
    remote_colab: bool = False,
    disable_arn: bool = False,
    train_proprio_encoder: bool = False,
    proprio_encoder: Optional[Union[ProprioDynamicsEncoder, SpectralSimNormControlEncoder]] = None,
    dimensionless_proprio: bool = False,
    decoupled_dual_branch: bool = False,
    branch_a_frozen_ortho: bool = False,
    drift_monitor: Optional[TemporalConvDriftMonitor] = None,
) -> Tuple[UmweltConditionedWorldModel, DiTCFMPolicy, AdaptiveRewardNormalizer, Dict[str, Any]]:
    """Jointly train `UC-WM` (with optional ARN), `DiTCFMPolicy`, and optional proprio/dual-branch encoders."""
    if epochs < 1 or batch_size < 1:
        raise ValueError(f"epochs and batch_size must be >= 1, got epochs={epochs}, batch_size={batch_size}")
    _assert_zero_embodiment_leakage(dataset["embodiment_ids"].tolist())
    torch.manual_seed(seed)
    np.random.seed(seed)

    dev = _resolve_training_device(device=device, remote_colab=remote_colab)
    use_dim_pi = bool(dimensionless_proprio or decoupled_dual_branch)

    wm = UmweltConditionedWorldModel(
        state_dim=12,
        action_dim=6,
        z_phys_dim=96,
        mu_dim=16,
        phi_dim=32,
        hidden_dim=wm_hidden_dim,
    ).to(dev)
    pol = DiTCFMPolicy(
        obs_dim=64,
        z_phys_dim=96,
        mu_dim=16,
        phi_dim=32,
        action_horizon=16,
        action_dim=6,
        d_model=dit_d_model,
        n_heads=4,
        n_layers=dit_n_layers,
    ).to(dev)

    emb_ids = dataset["embodiment_ids"].tolist()
    mu_raw_all = _build_mu_raw_per_sample(emb_ids) if (use_dim_pi or decoupled_dual_branch) else None

    proprio_net: Optional[Union[ProprioDynamicsEncoder, SpectralSimNormControlEncoder]] = None
    aux_slip_head: Optional[nn.Linear] = None
    branch_a_trainable = False
    if decoupled_dual_branch:
        if "proprio_seq" not in dataset or "drift_flag" not in dataset:
            raise ValueError("decoupled_dual_branch=True requires 'proprio_seq' and 'drift_flag' in dataset")
        proprio_net = SpectralSimNormControlEncoder(
            in_channels=5,
            latent_dim=32,
            hidden_dim=48,
            simplex_dim=8,
            window_steps=200,
            frozen_orthogonal=bool(branch_a_frozen_ortho),
        ).to(dev)
        if proprio_encoder is not None and isinstance(proprio_encoder, SpectralSimNormControlEncoder):
            proprio_net.load_state_dict(proprio_encoder.state_dict(), strict=True)
        branch_a_trainable = not bool(branch_a_frozen_ortho)
    elif use_dim_pi and not decoupled_dual_branch and not train_proprio_encoder and "proprio_seq" in dataset:
        # Standalone --dimensionless-proprio: prepare frozen proprio_net on device for Buckingham-Pi encoding
        proprio_net = ProprioDynamicsEncoder(in_channels=5, latent_dim=32, hidden_dim=48, window_steps=200).to(dev)
        if proprio_encoder is not None and isinstance(proprio_encoder, ProprioDynamicsEncoder):
            proprio_net.load_state_dict(proprio_encoder.state_dict(), strict=True)
        proprio_net.eval()
        for p in proprio_net.parameters():
            p.requires_grad_(False)
    elif train_proprio_encoder:
        if "proprio_seq" not in dataset or "drift_flag" not in dataset:
            raise ValueError("train_proprio_encoder=True requires 'proprio_seq' and 'drift_flag' in dataset")
        proprio_net = ProprioDynamicsEncoder().to(dev)
        if proprio_encoder is not None and isinstance(proprio_encoder, ProprioDynamicsEncoder):
            proprio_net.load_state_dict(proprio_encoder.state_dict(), strict=True)
        aux_slip_head = nn.Linear(proprio_net.latent_dim, 1).to(dev)

    arn = AdaptiveRewardNormalizer(window_size=2048, ema_alpha=0.25, warmup_samples=8)
    raw_rewards = np.asarray(dataset["rewards"], dtype=np.float32)
    if disable_arn:
        # Ablation control: raw physical rewards directly clipped to [-3, 3] without per-embodiment ARN scaling
        norm_rewards = np.clip(raw_rewards, -3.0, 3.0).astype(np.float32)
    else:
        norm_rewards = arn.normalize_batch(raw_rewards, emb_ids, update_stats=True, center="median", clip_range=(-3.0, 3.0))
    # Advantage weights in [0.4, 2.5] so ARN balances gradients evenly across small vs heavy platforms
    adv_weights = np.exp(0.35 * norm_rewards).astype(np.float32)
    adv_weights = np.clip(adv_weights, 0.4, 2.5)

    n = int(dataset["states_0"].shape[0])
    s0_t = torch.from_numpy(dataset["states_0"]).to(dev)
    obs_t = torch.from_numpy(dataset["obs_emb"]).to(dev)
    z_pol_t = torch.from_numpy(dataset["z_phys"]).to(dev)
    z_wm_t = (
        torch.from_numpy(dataset["z_phys_contact_seq"]).to(dev)
        if "z_phys_contact_seq" in dataset
        else z_pol_t
    )
    if use_dim_pi:
        assert mu_raw_all is not None
        mu_pi_np = normalize_mu_buckingham_pi(mu_raw_all)
        assert isinstance(mu_pi_np, np.ndarray)
        mu_t = torch.from_numpy(mu_pi_np).to(dev)
    else:
        mu_t = torch.from_numpy(dataset["mu_norm"]).to(dev)
    phi_t = torch.from_numpy(dataset["phi_hat"]).to(dev)
    act_t = torch.from_numpy(dataset["action_chunks"]).to(dev)
    nxt_t = torch.from_numpy(dataset["next_states"]).to(dev)
    slip_t = torch.from_numpy(dataset["slip_seq"]).to(dev)
    fail_t = torch.from_numpy(dataset["fail_seq"]).to(dev)
    eng_t = torch.from_numpy(dataset["energy_seq"]).to(dev)
    wt_t = torch.from_numpy(adv_weights).to(dev)

    proprio_t: Optional[torch.Tensor] = None
    drift_t: Optional[torch.Tensor] = None
    drift_ep_pairs: List[Tuple[np.ndarray, np.ndarray]] = []
    nom_ep_indices: List[np.ndarray] = []
    mon_b: Optional[TemporalConvDriftMonitor] = None
    bb_metrics: Dict[str, float] = {}
    if decoupled_dual_branch:
        assert mu_raw_all is not None and proprio_net is not None
        pi_seq_np = normalize_proprio_buckingham_pi(
            np.asarray(dataset["proprio_seq"], dtype=np.float32),
            mu_raw_all,
        )
        assert isinstance(pi_seq_np, np.ndarray)
        proprio_t = torch.from_numpy(pi_seq_np).to(dev)
        if not branch_a_trainable:
            proprio_net.eval()
            with torch.no_grad():
                phi_chunks_init = [proprio_net(proprio_t[s : s + 256], return_aux=False) for s in range(0, n, 256)]
                phi_t = torch.cat([c for c in phi_chunks_init if isinstance(c, torch.Tensor)], dim=0)
        # Train Branch B FIRST & completely independently (STRICT stop-grad from Branch A / UC-WM / DiT-CFM!)
        run_ids_arr = (
            np.asarray(dataset["run_ids"], dtype=str)
            if "run_ids" in dataset
            else np.asarray(emb_ids, dtype=str)
        )
        mon_b, bb_metrics = train_branch_b_drift_monitor(
            proprio_seq=np.asarray(dataset["proprio_seq"], dtype=np.float32),
            mu_raw_per_sample=mu_raw_all,
            drift_flag=np.asarray(dataset["drift_flag"], dtype=np.float32),
            run_ids=run_ids_arr,
            epochs=min(40, max(12, epochs // 2)),
            batch_size=batch_size,
            lr=2e-3,
            seed=seed,
            device=dev,
        )
        if drift_monitor is not None:
            drift_monitor.load_state_dict({k: v.detach().cpu() for k, v in mon_b.state_dict().items()}, strict=True)
            drift_monitor.eval()
        # Keep dataset["obs_emb"] strictly uncorrupted so DiT-CFM retains exact (obs_emb -> action_chunks)
        # conditioning while Branch B remains 100% decoupled (zero stop-grad / conditioning leakage).
    elif use_dim_pi and not decoupled_dual_branch and not train_proprio_encoder and "proprio_seq" in dataset:
        # Standalone --dimensionless-proprio: encode phi_t from Buckingham-Pi proprio_seq using frozen proprio_net
        assert mu_raw_all is not None and proprio_net is not None
        pi_seq_np = normalize_proprio_buckingham_pi(
            np.asarray(dataset["proprio_seq"], dtype=np.float32),
            mu_raw_all,
        )
        assert isinstance(pi_seq_np, np.ndarray)
        proprio_net.eval()
        with torch.no_grad():
            p_pi_t = torch.from_numpy(pi_seq_np).to(dev)
            phi_chunks_pi = [proprio_net(p_pi_t[s : s + 256], return_aux=False) for s in range(0, n, 256)]
            phi_t = torch.cat([c for c in phi_chunks_pi if isinstance(c, torch.Tensor)], dim=0)
    elif train_proprio_encoder:
        p_in_np = (
            normalize_proprio_buckingham_pi(np.asarray(dataset["proprio_seq"], dtype=np.float32), mu_raw_all)
            if (use_dim_pi and mu_raw_all is not None)
            else np.asarray(dataset["proprio_seq"], dtype=np.float32)
        )
        assert isinstance(p_in_np, np.ndarray)
        proprio_t = torch.from_numpy(p_in_np).to(dev)
        drift_np = np.asarray(dataset["drift_flag"], dtype=np.float32).reshape(-1)
        drift_t = torch.from_numpy(drift_np).to(dev)
        run_ids_arr = (
            np.asarray(dataset["run_ids"], dtype=str)
            if "run_ids" in dataset
            else np.asarray(emb_ids, dtype=str)
        )
        for rid in np.unique(run_ids_arr):
            m_ep = run_ids_arr == rid
            pre_idx = np.where(m_ep & (drift_np <= 0.5))[0]
            post_idx = np.where(m_ep & (drift_np > 0.5))[0]
            if pre_idx.size >= 4 and post_idx.size >= 2:
                drift_ep_pairs.append((pre_idx, post_idx))
            elif pre_idx.size >= 4:
                nom_ep_indices.append(pre_idx)

    core_params = list(wm.parameters()) + list(pol.parameters())
    param_groups: List[Dict[str, Any]] = [{"params": core_params, "lr": lr}]
    all_params = list(core_params)
    if decoupled_dual_branch and branch_a_trainable and proprio_net is not None:
        # Gentle control-only optimization of Branch A (SpectralNorm + SimNorm); STRICT stop-grad from Branch B
        ba_params = [p for p in proprio_net.parameters() if p.requires_grad]
        param_groups.append({"params": ba_params, "lr": lr * 0.15})
        all_params = all_params + ba_params
    elif train_proprio_encoder and proprio_net is not None and aux_slip_head is not None:
        prop_params = list(proprio_net.parameters()) + list(aux_slip_head.parameters())
        param_groups.append({"params": prop_params, "lr": lr * 0.4})
        all_params = all_params + prop_params
    opt = torch.optim.AdamW(param_groups, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.1)

    history: List[Dict[str, float]] = []
    rng = np.random.default_rng(seed)

    wm.train()
    pol.train()
    if decoupled_dual_branch and proprio_net is not None:
        if branch_a_trainable:
            proprio_net.train()
        else:
            proprio_net.eval()
    elif proprio_net is not None and aux_slip_head is not None:
        proprio_net.train()
        aux_slip_head.train()
    for ep in range(epochs):
        perm = rng.permutation(n)
        ep_tot, ep_wm, ep_cfm, ep_prop, batches = 0.0, 0.0, 0.0, 0.0, 0
        for start in range(0, n, batch_size):
            idx = torch.from_numpy(perm[start : start + batch_size]).to(dev)
            opt.zero_grad(set_to_none=True)

            loss_proprio = torch.zeros((), device=dev, dtype=s0_t.dtype)
            if decoupled_dual_branch and branch_a_trainable and proprio_net is not None:
                assert proprio_t is not None
                phi_batch = proprio_net(proprio_t[idx], return_aux=False)
                assert isinstance(phi_batch, torch.Tensor)
            elif (not decoupled_dual_branch) and train_proprio_encoder and proprio_net is not None and aux_slip_head is not None:
                assert proprio_t is not None and drift_t is not None
                phi_batch = proprio_net(proprio_t[idx], return_aux=False)
                assert isinstance(phi_batch, torch.Tensor)
                # 1. Grounded slip prediction + bounded phi_hat norm (~2.0) to preserve retrieval/WM/CFM conditioning scale
                pred_slip_aux = torch.sigmoid(aux_slip_head(phi_batch)).squeeze(-1)
                l_slip_aux = F.mse_loss(pred_slip_aux, slip_t[idx, 0])
                phi_norm_batch = phi_batch.norm(dim=-1)
                l_norm = F.relu(phi_norm_batch - 2.5).pow(2).mean() + 0.10 * F.relu(0.8 - phi_norm_batch).pow(2).mean()

                # 2. Vectorized within-episode OnlineDriftDetector-aligned nominal tightness & Mahalanobis separation
                # Strictly contrasts pre-drift vs post-drift on the SAME episode & terrain in ONE batched proprio_net call!
                aux_idx_parts: List[np.ndarray] = []
                drift_slices: List[Tuple[int, int, int]] = []  # (offset, k_pre, k_post)
                nom_slices: List[Tuple[int, int]] = []  # (offset, k_nom)
                cursor = 0
                for pre_np, post_np in drift_ep_pairs:
                    k_pre = min(10, int(pre_np.size))
                    k_post = min(10, int(post_np.size))
                    aux_idx_parts.append(rng.choice(pre_np, size=k_pre, replace=False))
                    aux_idx_parts.append(rng.choice(post_np, size=k_post, replace=False))
                    drift_slices.append((cursor, k_pre, k_post))
                    cursor += k_pre + k_post
                if nom_ep_indices:
                    n_pick = min(3, len(nom_ep_indices))
                    for pick_i in rng.choice(len(nom_ep_indices), size=n_pick, replace=False):
                        nom_np = nom_ep_indices[int(pick_i)]
                        k_nom = min(10, int(nom_np.size))
                        aux_idx_parts.append(rng.choice(nom_np, size=k_nom, replace=False))
                        nom_slices.append((cursor, k_nom))
                        cursor += k_nom

                l_tight_terms: List[torch.Tensor] = []
                l_sep_terms: List[torch.Tensor] = []
                l_bce_terms: List[torch.Tensor] = []
                if aux_idx_parts:
                    aux_idx_t = torch.from_numpy(np.concatenate(aux_idx_parts, axis=0)).to(dev)
                    phi_aux_all = proprio_net(proprio_t[aux_idx_t], return_aux=False)
                    assert isinstance(phi_aux_all, torch.Tensor)
                    logits_aux_all = proprio_net.drift_head(phi_aux_all)[:, 0]
                    l_norm = l_norm + 0.25 * F.relu(phi_aux_all.norm(dim=-1) - 2.5).pow(2).mean()

                    for off, k_pre, k_post in drift_slices:
                        phi_pre = phi_aux_all[off : off + k_pre]
                        phi_post = phi_aux_all[off + k_pre : off + k_pre + k_post]
                        mu_ep = phi_pre.mean(dim=0)
                        std_ep = (phi_pre.var(dim=0, unbiased=False) + 1e-4).sqrt().clamp_min(0.04)
                        l_tight_terms.append(((phi_pre - mu_ep) ** 2).mean())
                        z_ep = (((phi_post - mu_ep.detach()) / std_ep.detach()) ** 2).mean(dim=-1).sqrt()
                        l_sep_terms.append(F.relu(5.5 - z_ep).mean())
                        pair_logits = logits_aux_all[off : off + k_pre + k_post]
                        pair_targets = torch.cat(
                            [
                                torch.zeros(k_pre, device=dev, dtype=phi_aux_all.dtype),
                                torch.ones(k_post, device=dev, dtype=phi_aux_all.dtype),
                            ],
                            dim=0,
                        )
                        l_bce_terms.append(F.binary_cross_entropy_with_logits(pair_logits, pair_targets))

                    for off, k_nom in nom_slices:
                        phi_nom = phi_aux_all[off : off + k_nom]
                        mu_n = phi_nom.mean(dim=0)
                        l_tight_terms.append(((phi_nom - mu_n) ** 2).mean())
                        nom_logits = logits_aux_all[off : off + k_nom]
                        l_bce_terms.append(0.35 * F.binary_cross_entropy_with_logits(nom_logits, torch.zeros_like(nom_logits)))

                l_tight = torch.stack(l_tight_terms).mean() if l_tight_terms else torch.zeros((), device=dev)
                l_sep = torch.stack(l_sep_terms).mean() if l_sep_terms else torch.zeros((), device=dev)
                l_drift_bce = torch.stack(l_bce_terms).mean() if l_bce_terms else torch.zeros((), device=dev)
                loss_proprio = 0.35 * (
                    0.45 * l_drift_bce + 0.50 * l_slip_aux + 0.40 * l_tight + 0.30 * l_sep + 0.60 * l_norm
                )
            else:
                phi_batch = phi_t[idx]

            # 1. UC-WM rollout loss conditioned on contact-footprint aerial latent sequence
            wm_out = wm.rollout(s0_t[idx], act_t[idx], z_wm_t[idx], mu_t[idx], phi_batch)
            l_state = F.mse_loss(wm_out["pred_states"], nxt_t[idx])
            l_slip = F.mse_loss(wm_out["pred_slip"], slip_t[idx])
            l_fail = F.mse_loss(wm_out["pred_fail_risk"], fail_t[idx])
            l_eng = 0.05 * F.mse_loss(wm_out["pred_energy"], eng_t[idx])
            loss_wm = l_state + l_slip + l_fail + l_eng

            # 2. DiT-CFM conditional flow matching weighted by ARN normalized returns (normalized by weights.sum())
            a_tgt = act_t[idx]
            bsz = a_tgt.shape[0]
            a_0 = torch.randn_like(a_tgt)
            tau = torch.rand(bsz, device=dev, dtype=a_tgt.dtype)
            tau_v = tau.view(bsz, 1, 1)
            a_tau = (1.0 - tau_v) * a_0 + tau_v * a_tgt
            u_tgt = a_tgt - a_0
            v_pred = pol(a_tau, tau, obs_t[idx], z_pol_t[idx], mu_t[idx], phi_batch)
            per_sample_cfm = ((v_pred - u_tgt) ** 2).mean(dim=(1, 2))
            batch_w = wt_t[idx]
            loss_cfm = (batch_w * per_sample_cfm).sum() / batch_w.sum().clamp_min(1e-6)

            loss_total = loss_wm + loss_cfm + loss_proprio
            if not torch.isfinite(loss_total):
                raise RuntimeError(
                    f"Non-finite training loss at epoch {ep}: wm={loss_wm.item()}, cfm={loss_cfm.item()}, proprio={loss_proprio.item()}"
                )
            loss_total.backward()
            torch.nn.utils.clip_grad_norm_(all_params, max_norm=2.0)
            opt.step()

            ep_tot += float(loss_total.item())
            ep_wm += float(loss_wm.item())
            ep_cfm += float(loss_cfm.item())
            ep_prop += float(loss_proprio.item())
            batches += 1

        sched.step()
        history.append(
            {
                "epoch": ep + 1,
                "loss_total": round(ep_tot / max(1, batches), 6),
                "loss_wm": round(ep_wm / max(1, batches), 6),
                "loss_cfm": round(ep_cfm / max(1, batches), 6),
                "loss_proprio": round(ep_prop / max(1, batches), 6),
                "lr": round(float(sched.get_last_lr()[0]), 6),
            }
        )

    wm.eval()
    pol.eval()
    proprio_metrics: Dict[str, float] = {}
    if decoupled_dual_branch and proprio_net is not None:
        assert proprio_t is not None and mu_raw_all is not None
        proprio_net.eval()
        if proprio_encoder is not None:
            proprio_encoder.load_state_dict({k: v.detach().cpu() for k, v in proprio_net.state_dict().items()}, strict=True)
            proprio_encoder.eval()
        with torch.no_grad():
            phi_chunks_ba = [proprio_net(proprio_t[s : s + 256], return_aux=False) for s in range(0, n, 256)]
            phi_eval_t = torch.cat([c for c in phi_chunks_ba if isinstance(c, torch.Tensor)], dim=0)
            phi_norm_mean = float(phi_eval_t.norm(dim=-1).mean().item())
        proprio_metrics = {
            "branch_a_phi_norm_mean": round(phi_norm_mean, 4),
            "branch_a_frozen_ortho": bool(branch_a_frozen_ortho),
            **bb_metrics,
        }
    elif train_proprio_encoder and proprio_net is not None and aux_slip_head is not None:
        assert proprio_t is not None and drift_t is not None
        proprio_net.eval()
        aux_slip_head.eval()
        # Synchronize trained weights back onto caller's CPU proprio_encoder if supplied
        if proprio_encoder is not None:
            proprio_encoder.load_state_dict({k: v.detach().cpu() for k, v in proprio_net.state_dict().items()}, strict=True)
            proprio_encoder.eval()
        with torch.no_grad():
            phi_chunks: List[torch.Tensor] = []
            for start in range(0, n, 256):
                p_c = proprio_net(proprio_t[start : start + 256], return_aux=False)
                assert isinstance(p_c, torch.Tensor)
                phi_chunks.append(p_c)
            phi_eval_t = torch.cat(phi_chunks, dim=0)
            d_logits_all = proprio_net.drift_head(phi_eval_t)[:, 0]
            d_probs_all = torch.sigmoid(d_logits_all)
            d_acc = float(((d_probs_all >= 0.5).float() == drift_t).float().mean().item())
            s_aux_mse = float(F.mse_loss(torch.sigmoid(aux_slip_head(phi_eval_t)).squeeze(-1), slip_t[:, 0]).item())
            # Measure within-episode post-drift Mahalanobis z-score & bounded phi_hat norm
            z_scores: List[float] = []
            phi_np_all = phi_eval_t.detach().cpu().numpy()
            phi_norm_mean = float(np.mean(np.linalg.norm(phi_np_all, axis=-1)))
            for pre_np, post_np in drift_ep_pairs:
                mu_n = np.mean(phi_np_all[pre_np], axis=0)
                sd_n = np.maximum(1e-3, np.std(phi_np_all[pre_np], axis=0))
                z_dr = np.sqrt(np.mean(((phi_np_all[post_np] - mu_n) / sd_n) ** 2, axis=-1))
                z_scores.append(float(np.mean(z_dr)))
            proprio_metrics = {
                "final_loss_proprio": history[-1]["loss_proprio"],
                "train_drift_acc": round(d_acc, 4),
                "train_slip_aux_mse": round(s_aux_mse, 6),
                "train_within_ep_drift_z_score": round(float(np.mean(z_scores)) if z_scores else 0.0, 3),
                "final_phi_norm_mean": round(phi_norm_mean, 4),
            }
    else:
        phi_eval_t = phi_t

    # Deterministic per-embodiment evaluation breakdown (fixed noise draw across ARN vs No-ARN)
    emb_arr = np.asarray(emb_ids, dtype=str)
    per_emb_metrics: Dict[str, Dict[str, float]] = {}
    eval_gen = torch.Generator(device="cpu").manual_seed(int(seed) + 1009)
    with torch.no_grad():
        for emb_name in TRAIN_EMBODIMENTS:
            idx_np = np.where(emb_arr == emb_name)[0]
            if idx_np.size == 0:
                continue
            idx_e = torch.from_numpy(idx_np).to(dev)
            wm_e = wm.rollout(s0_t[idx_e], act_t[idx_e], z_wm_t[idx_e], mu_t[idx_e], phi_eval_t[idx_e])
            e_state = float(F.mse_loss(wm_e["pred_states"], nxt_t[idx_e]).item())
            e_slip = float(F.mse_loss(wm_e["pred_slip"], slip_t[idx_e]).item())
            e_fail = float(F.mse_loss(wm_e["pred_fail_risk"], fail_t[idx_e]).item())
            e_eng = float(F.mse_loss(wm_e["pred_energy"], eng_t[idx_e]).item())
            e_wm = e_state + e_slip + e_fail + 0.05 * e_eng

            a_e = act_t[idx_e]
            a_0_e = torch.randn(a_e.shape, generator=eval_gen, dtype=a_e.dtype).to(dev)
            tau_e = torch.rand((a_e.shape[0],), generator=eval_gen, dtype=a_e.dtype).to(dev)
            tau_ev = tau_e.view(-1, 1, 1)
            a_tau_e = (1.0 - tau_ev) * a_0_e + tau_ev * a_e
            u_tgt_e = a_e - a_0_e
            v_pred_e = pol(a_tau_e, tau_e, obs_t[idx_e], z_pol_t[idx_e], mu_t[idx_e], phi_eval_t[idx_e])
            e_cfm = float(((v_pred_e - u_tgt_e) ** 2).mean().item())
            w_e = adv_weights[idx_np]
            per_emb_metrics[emb_name] = {
                "num_samples": int(idx_np.size),
                "adv_weight_mean": round(float(np.mean(w_e)), 6),
                "adv_weight_std": round(float(np.std(w_e)), 6),
                "wm_loss": round(e_wm, 6),
                "wm_state_mse": round(e_state, 6),
                "wm_slip_mse": round(e_slip, 6),
                "wm_fail_mse": round(e_fail, 6),
                "wm_energy_mse": round(e_eng, 6),
                "cfm_loss": round(e_cfm, 6),
                "total_loss": round(e_wm + e_cfm, 6),
            }

    w_means = [m["adv_weight_mean"] for m in per_emb_metrics.values()]
    cfm_vals = [m["cfm_loss"] for m in per_emb_metrics.values()]
    wm_vals = [m["wm_loss"] for m in per_emb_metrics.values()]
    balance_metrics = {
        "adv_weight_ratio_max_to_min": round(max(w_means) / max(min(w_means), 1e-6), 4) if w_means else 1.0,
        "cfm_loss_ratio_max_to_min": round(max(cfm_vals) / max(min(cfm_vals), 1e-6), 4) if cfm_vals else 1.0,
        "wm_loss_ratio_max_to_min": round(max(wm_vals) / max(min(wm_vals), 1e-6), 4) if wm_vals else 1.0,
    }

    summary = {
        "device": str(dev),
        "epochs": epochs,
        "arn_enabled": not bool(disable_arn),
        "proprio_encoder_trained": bool(train_proprio_encoder or (decoupled_dual_branch and not branch_a_frozen_ortho)),
        "dimensionless_proprio": bool(use_dim_pi),
        "decoupled_dual_branch": bool(decoupled_dual_branch),
        "branch_a_frozen_ortho": bool(branch_a_frozen_ortho),
        "initial_loss_total": history[0]["loss_total"],
        "final_loss_total": history[-1]["loss_total"],
        "initial_loss_wm": history[0]["loss_wm"],
        "final_loss_wm": history[-1]["loss_wm"],
        "initial_loss_cfm": history[0]["loss_cfm"],
        "final_loss_cfm": history[-1]["loss_cfm"],
        "loss_decreased": history[-1]["loss_total"] < history[0]["loss_total"],
        "arn_summary": arn.summary(),
        "proprio_metrics": proprio_metrics,
        "per_embodiment_metrics": per_emb_metrics,
        "balance_metrics": balance_metrics,
        "model_config": {
            "wm_hidden_dim": wm_hidden_dim,
            "dit_d_model": dit_d_model,
            "dit_n_layers": dit_n_layers,
        },
        "history": history,
    }
    return wm, pol, arn, summary


# ---------------------------------------------------------------------------
# Full-Stack Checkpoint Save, Reload, Verification, and Atomic Publication
# ---------------------------------------------------------------------------

def _write_artifacts_to_dir(
    target_dir: Path,
    final_dir: Path,
    wm: UmweltConditionedWorldModel,
    pol: DiTCFMPolicy,
    proprio_encoder: Union[ProprioDynamicsEncoder, SpectralSimNormControlEncoder],
    arn: AdaptiveRewardNormalizer,
    store: CrossEmbodimentExperienceStore,
    aerial_adapter: AerialLatentAdapter,
    train_mean_z: np.ndarray,
    dataset_meta: Dict[str, Any],
    train_summary: Dict[str, Any],
    seed: int,
    drift_monitor: Optional[TemporalConvDriftMonitor] = None,
) -> Dict[str, Path]:
    """Write full-stack checkpoint, experience store, and curves into `target_dir`."""
    target_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = target_dir / "ucwm_cfm_checkpoint.pt"
    store_path = target_dir / "experience_store.npz"
    curves_path = target_dir / "training_curves.json"

    is_branch_a = isinstance(proprio_encoder, SpectralSimNormControlEncoder)
    gate_cfg = ConfidenceGateConfig(max_guidance_scale=1.2, uncertainty_cutoff=0.60, ode_steps=4, target_control_hz=20.0)
    payload: Dict[str, Any] = {
        "schema": "u_physreuse_phase2_ucwm_cfm_v2",
        "seed": int(seed),
        "train_embodiments": list(TRAIN_EMBODIMENTS),
        "heldout_embodiments": list(HELD_OUT_EMBODIMENTS),
        "model_config": train_summary["model_config"],
        "dimensionless_proprio": bool(train_summary.get("dimensionless_proprio", False)),
        "decoupled_dual_branch": bool(train_summary.get("decoupled_dual_branch", False)),
        "branch_a_frozen_ortho": bool(train_summary.get("branch_a_frozen_ortho", False)),
        "proprio_encoder_config": {
            "encoder_type": "spectral_simnorm_v1" if is_branch_a else "legacy_gru",
            "in_channels": int(proprio_encoder.in_channels),
            "latent_dim": int(proprio_encoder.latent_dim),
            "hidden_dim": int(proprio_encoder.hidden_dim),
            "window_steps": int(proprio_encoder.window_steps),
            "simplex_dim": int(proprio_encoder.simplex_dim) if is_branch_a else 0,
            "frozen_orthogonal": bool(proprio_encoder.frozen_orthogonal) if is_branch_a else False,
        },
        "gate_config": {
            "max_guidance_scale": gate_cfg.max_guidance_scale,
            "uncertainty_cutoff": gate_cfg.uncertainty_cutoff,
            "ode_steps": gate_cfg.ode_steps,
            "target_control_hz": gate_cfg.target_control_hz,
        },
        "world_model_state_dict": {k: v.detach().cpu() for k, v in wm.state_dict().items()},
        "policy_state_dict": {k: v.detach().cpu() for k, v in pol.state_dict().items()},
        "proprio_encoder_state_dict": {k: v.detach().cpu() for k, v in proprio_encoder.state_dict().items()},
        "aerial_adapter_state_dict": aerial_adapter.state_dict(),
        "projection_matrix": aerial_adapter.proj_mat.astype(np.float32),
        "train_mean_z": np.asarray(train_mean_z, dtype=np.float32),
        "arn_enabled": bool(train_summary.get("arn_enabled", True)),
        "arn_state": serialize_arn_state(arn),
        "arn_summary": train_summary.get("arn_summary") if train_summary.get("arn_summary") is not None else arn.summary(),
        "experience_store_filename": "experience_store.npz",
    }
    if drift_monitor is not None:
        payload["drift_monitor_config"] = {
            "in_channels": int(drift_monitor.in_channels),
            "hidden_dim": int(drift_monitor.hidden_dim),
            "embed_dim": int(drift_monitor.embed_dim),
        }
        payload["drift_monitor_state_dict"] = {k: v.detach().cpu() for k, v in drift_monitor.state_dict().items()}
        bb_m = train_summary.get("proprio_metrics") or train_summary.get("branch_b_metrics") or {}
        if "branch_b_prob_threshold" in bb_m:
            payload["drift_monitor_thresholds"] = {
                "prob_threshold": float(bb_m["branch_b_prob_threshold"]),
                "z_threshold": float(bb_m["branch_b_z_threshold"]),
                "confirm_ticks": int(bb_m["branch_b_confirm_ticks"]),
                "train_calibrated_onset_tpr": float(bb_m.get("branch_b_train_calibrated_onset_tpr", 0.0)),
                "train_calibrated_ep_fpr": float(bb_m.get("branch_b_train_calibrated_ep_fpr", 0.0)),
            }
    torch.save(payload, str(ckpt_path))

    n_lt = store.active_long_term_count
    np.savez_compressed(
        str(store_path),
        long_term_records=store.memory.long_term[:n_lt],
        long_term_count=np.array([n_lt], dtype=np.int64),
        record_bytes=np.array([int(store.record_dtype.itemsize)], dtype=np.int64),
    )

    curves = {
        "dataset_meta": dataset_meta,
        "training_summary": train_summary,
        "artifacts": {
            "checkpoint": str(final_dir / "ucwm_cfm_checkpoint.pt"),
            "experience_store": str(final_dir / "experience_store.npz"),
            "training_curves": str(final_dir / "training_curves.json"),
        },
    }
    curves_path.write_text(json.dumps(curves, indent=2, allow_nan=False), encoding="utf-8")
    return {
        "checkpoint": ckpt_path,
        "experience_store": store_path,
        "training_curves": curves_path,
    }


def load_phase2_stack_from_checkpoint(
    ckpt_path: Path,
    store_path: Optional[Path] = None,
    device: Optional[torch.device] = None,
    require_store: bool = True,
) -> Phase2LoadedStack:
    """Reload complete Phase 2 inference stack (WM, Policy, Guider, ProprioEncoder, AerialAdapter, ARN, Store)."""
    dev = device or torch.device("cpu")
    ckpt_p = Path(ckpt_path)
    ckpt = torch.load(str(ckpt_p), map_location=dev, weights_only=False)
    _assert_zero_embodiment_leakage(ckpt["train_embodiments"])

    mcfg = ckpt["model_config"]
    wm = UmweltConditionedWorldModel(
        state_dim=12,
        action_dim=6,
        z_phys_dim=96,
        mu_dim=16,
        phi_dim=32,
        hidden_dim=int(mcfg["wm_hidden_dim"]),
    ).to(dev)
    pol = DiTCFMPolicy(
        obs_dim=64,
        z_phys_dim=96,
        mu_dim=16,
        phi_dim=32,
        action_horizon=16,
        action_dim=6,
        d_model=int(mcfg["dit_d_model"]),
        n_heads=4,
        n_layers=int(mcfg["dit_n_layers"]),
    ).to(dev)
    wm.load_state_dict(ckpt["world_model_state_dict"], strict=True)
    pol.load_state_dict(ckpt["policy_state_dict"], strict=True)
    wm.eval()
    pol.eval()
    for p in wm.parameters():
        p.requires_grad_(False)
    for p in pol.parameters():
        p.requires_grad_(False)

    pcfg = ckpt.get("proprio_encoder_config") or {}
    enc_type = str(pcfg.get("encoder_type", "legacy_gru"))
    proprio_enc: Union[ProprioDynamicsEncoder, SpectralSimNormControlEncoder]
    if enc_type == "spectral_simnorm_v1":
        proprio_enc = SpectralSimNormControlEncoder(
            in_channels=int(pcfg.get("in_channels", 5)),
            latent_dim=int(pcfg.get("latent_dim", 32)),
            hidden_dim=int(pcfg.get("hidden_dim", 48)),
            simplex_dim=int(pcfg.get("simplex_dim", 8)),
            window_steps=int(pcfg.get("window_steps", 200)),
            frozen_orthogonal=bool(pcfg.get("frozen_orthogonal", False)),
        ).to(dev)
    else:
        proprio_enc = ProprioDynamicsEncoder(
            in_channels=int(pcfg.get("in_channels", 5)),
            latent_dim=int(pcfg.get("latent_dim", 32)),
            hidden_dim=int(pcfg.get("hidden_dim", 48)),
            window_steps=int(pcfg.get("window_steps", 200)),
        ).to(dev)
    proprio_enc.load_state_dict(ckpt["proprio_encoder_state_dict"], strict=True)
    proprio_enc.eval()
    for p in proprio_enc.parameters():
        p.requires_grad_(False)

    drift_mon: Optional[TemporalConvDriftMonitor] = None
    if "drift_monitor_state_dict" in ckpt:
        dmcfg = ckpt.get("drift_monitor_config") or {}
        drift_mon = TemporalConvDriftMonitor(
            in_channels=int(dmcfg.get("in_channels", 10)),
            hidden_dim=int(dmcfg.get("hidden_dim", 48)),
            embed_dim=int(dmcfg.get("embed_dim", 16)),
        ).to(dev)
        drift_mon.load_state_dict(ckpt["drift_monitor_state_dict"], strict=True)
        drift_mon.eval()
        for p in drift_mon.parameters():
            p.requires_grad_(False)

    if "aerial_adapter_state_dict" in ckpt:
        aerial_adapter = AerialLatentAdapter.from_state_dict(ckpt["aerial_adapter_state_dict"])
    else:
        aerial_adapter = AerialLatentAdapter(proj_mat=np.asarray(ckpt["projection_matrix"], dtype=np.float32))

    if "arn_state" in ckpt:
        arn = deserialize_arn_state(ckpt["arn_state"])
    else:
        arn = AdaptiveRewardNormalizer()

    gcfg_raw = ckpt["gate_config"]
    gcfg = ConfidenceGateConfig(
        max_guidance_scale=float(gcfg_raw["max_guidance_scale"]),
        uncertainty_cutoff=float(gcfg_raw["uncertainty_cutoff"]),
        ode_steps=int(gcfg_raw["ode_steps"]),
        target_control_hz=float(gcfg_raw["target_control_hz"]),
    )
    guider = ConfidenceGatedFlowGuidance(pol, wm, config=gcfg)

    resolved_store = store_path or (ckpt_p.parent / str(ckpt.get("experience_store_filename", "experience_store.npz")))
    exp_store: Optional[CrossEmbodimentExperienceStore] = None
    retriever: Optional[CrossEmbodimentExperienceRetriever] = None
    if resolved_store.is_file():
        exp_store = load_experience_store_npz(resolved_store)
        retriever = CrossEmbodimentExperienceRetriever(store=exp_store, k_long_term=8, k_episodic=4)
    elif require_store:
        raise FileNotFoundError(f"Required experience store missing alongside checkpoint: {resolved_store}")

    train_mean_z = np.asarray(
        ckpt.get("train_mean_z", np.zeros(aerial_adapter.z_phys_dim, dtype=np.float32)),
        dtype=np.float32,
    )

    return Phase2LoadedStack(
        world_model=wm,
        policy=pol,
        guider=guider,
        proprio_encoder=proprio_enc,
        aerial_adapter=aerial_adapter,
        arn=arn,
        experience_store=exp_store,
        retriever=retriever,
        train_mean_z=train_mean_z,
        train_embodiments=tuple(str(e) for e in ckpt["train_embodiments"]),
        model_config=dict(mcfg),
        gate_config=gcfg,
        drift_monitor=drift_mon,
        drift_monitor_thresholds=dict(ckpt["drift_monitor_thresholds"]) if ckpt.get("drift_monitor_thresholds") is not None else None,
        dimensionless_proprio=bool(ckpt.get("dimensionless_proprio", False)),
        decoupled_dual_branch=bool(ckpt.get("decoupled_dual_branch", False)),
        branch_a_frozen_ortho=bool(ckpt.get("branch_a_frozen_ortho", False)),
    )


def load_phase2_guidance_from_checkpoint(
    ckpt_path: Path,
    device: Optional[torch.device] = None,
) -> Tuple[UmweltConditionedWorldModel, DiTCFMPolicy, ConfidenceGatedFlowGuidance]:
    """Backward-compatible helper returning `(UC-WM, DiTCFMPolicy, ConfidenceGatedFlowGuidance)`."""
    stack = load_phase2_stack_from_checkpoint(ckpt_path, device=device, require_store=False)
    return stack.world_model, stack.policy, stack.guider


def verify_staged_phase2_artifacts(
    staged_artifacts: Dict[str, Path],
    dataset: Dict[str, np.ndarray],
    train_summary: Dict[str, Any],
    epochs: int,
) -> Dict[str, Any]:
    """Verify full-stack reload, finite losses, guided ODE, proprio encoder, aerial adapter, ARN, & store."""
    for loss_key in ("initial_loss_total", "final_loss_total", "initial_loss_wm", "final_loss_wm", "initial_loss_cfm", "final_loss_cfm"):
        val = float(train_summary[loss_key])
        if not math.isfinite(val):
            raise AssertionError(f"Non-finite training metric {loss_key}={val}")

    if int(epochs) >= 2 and not bool(train_summary["loss_decreased"]):
        raise AssertionError(
            f"Expected strict loss decrease for epochs={epochs}, got "
            f"{train_summary['initial_loss_total']} -> {train_summary['final_loss_total']}"
        )

    stack = load_phase2_stack_from_checkpoint(
        ckpt_path=staged_artifacts["checkpoint"],
        store_path=staged_artifacts["experience_store"],
        device=torch.device("cpu"),
        require_store=True,
    )

    # 1. Verify ProprioDynamicsEncoder / Branch A + optional Branch B DriftMonitor reload & forward pass
    dummy_win = np.zeros((200, 5), dtype=np.float32)
    phi_check = stack.proprio_encoder.encode_numpy(dummy_win)
    assert phi_check.shape == (32,) and np.all(np.isfinite(phi_check))
    if stack.decoupled_dual_branch:
        assert stack.drift_monitor is not None, "decoupled_dual_branch checkpoint missing drift_monitor!"
        p_b, e_b = stack.drift_monitor.predict_prob_numpy(np.zeros((200, 10), dtype=np.float32))
        assert math.isfinite(p_b) and 0.0 <= p_b <= 1.0 and e_b.shape == (16,) and np.all(np.isfinite(e_b))

    # 2. Verify AerialLatentAdapter reload & projection
    z_check = stack.aerial_adapter.encode(AERIAL_OBS_CENTER.copy())
    assert z_check.shape == (96,) and np.all(np.isfinite(z_check))

    # 3. Verify ARN state reload matches trained summary
    arn_enabled = bool(train_summary.get("arn_enabled", True))
    arn_reloaded_summary = stack.arn.summary()
    if arn_enabled:
        assert set(arn_reloaded_summary.keys()) == set(TRAIN_EMBODIMENTS), (
            f"Reloaded ARN missing training embodiments: {arn_reloaded_summary}"
        )
        for emb_id in TRAIN_EMBODIMENTS:
            norm_val = stack.arn.normalize(emb_id, np.array([0.0], dtype=np.float32), update_stats=False)
            assert np.all(np.isfinite(norm_val))
    else:
        assert arn_reloaded_summary == {}, f"Expected empty ARN summary when --disable-arn, got {arn_reloaded_summary}"

    # 4. Verify 296-B FP16 experience store & retriever reload
    assert stack.experience_store is not None and stack.retriever is not None
    assert stack.experience_store.active_long_term_count > 0
    mu_sample = load_embodiment_mu_16d(TRAIN_EMBODIMENTS[0], cohort_yaml=DEFAULT_COHORT_YAML)
    risk_pred, _ = stack.retriever.query_and_predict(dataset["z_phys"][0], mu_sample, dataset["phi_hat"][0])
    assert np.all(np.isfinite(risk_pred.y_hat_phys)) and math.isfinite(float(risk_pred.sigma_unc))

    # 5. Verify ConfidenceGatedFlowGuidance guided ODE & chunk-to-command decoder
    guided = stack.guider.sample_guided(
        state_0=torch.from_numpy(dataset["states_0"][:2]),
        obs_emb=torch.from_numpy(dataset["obs_emb"][:2]),
        z_phys_far=torch.from_numpy(dataset["z_phys"][:2]),
        mu_b=torch.from_numpy(dataset["mu_norm"][:2]),
        phi_hat=torch.from_numpy(dataset["phi_hat"][:2]),
        sigma_unc=torch.tensor([0.15, 0.75], dtype=torch.float32),
        r_policy=torch.tensor([0.65, 0.65], dtype=torch.float32),
        ode_steps=4,
    )
    assert guided.actions.shape == (2, 16, 6)
    assert torch.isfinite(guided.actions).all()
    assert float(guided.lambda_gate[0]) > 0.0 and float(guided.lambda_gate[1]) == 0.0

    v_cmd, w_cmd = stack.decode_action_chunk_to_command(
        guided.actions[0].detach().cpu().numpy(), current_yaw=0.0, nominal_vmax=1.8
    )
    assert math.isfinite(v_cmd) and math.isfinite(w_cmd)

    return {
        "actions_shape": list(guided.actions.shape),
        "lambda_gate": [round(float(v), 4) for v in guided.lambda_gate.tolist()],
        "control_hz": guided.control_hz,
        "reloaded_store_records": int(stack.experience_store.active_long_term_count),
        "reloaded_arn_embodiments": sorted(arn_reloaded_summary.keys()),
        "decoded_cmd_sample": [round(v_cmd, 4), round(w_cmd, 4)],
    }


def save_and_verify_phase2_artifacts(
    out_dir: Path,
    wm: UmweltConditionedWorldModel,
    pol: DiTCFMPolicy,
    proprio_encoder: Union[ProprioDynamicsEncoder, SpectralSimNormControlEncoder],
    arn: AdaptiveRewardNormalizer,
    store: CrossEmbodimentExperienceStore,
    aerial_adapter: AerialLatentAdapter,
    dataset: Dict[str, np.ndarray],
    dataset_meta: Dict[str, Any],
    train_summary: Dict[str, Any],
    epochs: int,
    seed: int,
    drift_monitor: Optional[TemporalConvDriftMonitor] = None,
) -> Tuple[Dict[str, str], Dict[str, Any]]:
    """Stage artifacts -> verify full-stack reload -> atomically publish to `out_dir`."""
    safe_dir = _require_under_root(out_dir, NAS_ROOT, label="checkpoint_dir")
    safe_dir.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = safe_dir.parent / f".{safe_dir.name}.staging.{os.getpid()}.{int(time.time() * 1000)}"
    try:
        train_mean_z = dataset.get("train_mean_z")
        if train_mean_z is None:
            train_mean_z = np.mean(dataset["z_phys"], axis=0).astype(np.float32)

        staged = _write_artifacts_to_dir(
            target_dir=stage_dir,
            final_dir=safe_dir,
            wm=wm,
            pol=pol,
            proprio_encoder=proprio_encoder,
            arn=arn,
            store=store,
            aerial_adapter=aerial_adapter,
            train_mean_z=train_mean_z,
            dataset_meta=dataset_meta,
            train_summary=train_summary,
            seed=seed,
            drift_monitor=drift_monitor,
        )
        # Verification MUST succeed on staged files BEFORE touching `safe_dir`
        verify_info = verify_staged_phase2_artifacts(
            staged_artifacts=staged,
            dataset=dataset,
            train_summary=train_summary,
            epochs=epochs,
        )

        # Atomic per-file publish onto `safe_dir` (same NAS filesystem -> atomic os.replace)
        safe_dir.mkdir(parents=True, exist_ok=True)
        published: Dict[str, str] = {}
        for key, src_path in staged.items():
            dst_path = safe_dir / src_path.name
            os.replace(str(src_path), str(dst_path))
            published[key] = str(dst_path)
        return published, verify_info
    finally:
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Colab A100 Remote Session Discovery & Dispatch (`--colab-session`)
# ---------------------------------------------------------------------------

def discover_colab_session(session_name: str, daemon_dir: Path = DEFAULT_DAEMON_DIR) -> Dict[str, Any]:
    """Locate status.json & isolated colab_sessions.json for `session_name` (including pool sessions)."""
    if not SESSION_NAME_RE.fullmatch(session_name):
        raise ValueError(f"Invalid Colab session name {session_name!r}")
    candidates = [
        daemon_dir / "pool" / session_name / "status.json",
        daemon_dir / "sessions" / session_name / "status.json",
        daemon_dir / "status.json",
    ]
    for st_path in candidates:
        if not st_path.is_file():
            continue
        data = json.loads(st_path.read_text(encoding="utf-8"))
        if str(data.get("session_name", "")) == session_name or st_path != candidates[-1]:
            cfg_path = _require_under_root(
                Path(str(data.get("colab_config_path", st_path.parent / "colab_sessions.json"))),
                SCRATCH_ROOT,
                label="colab_config_path",
            )
            return {
                "status_json": str(st_path),
                "session_name": str(data.get("session_name", session_name)),
                "colab_config_path": str(cfg_path),
                "state": str(data.get("state", "UNKNOWN")),
                "allocated_gpu": data.get("allocated_gpu"),
                "allocated_vram_mib": int(data.get("allocated_vram_mib") or 0),
                "allocated_endpoint": data.get("allocated_endpoint"),
                "is_live_a100": (
                    str(data.get("state", "")) in LIVE_SESSION_STATES
                    and int(data.get("allocated_vram_mib") or 0) >= HARD_MIN_COLAB_VRAM_MIB
                ),
            }
    return {
        "status_json": None,
        "session_name": session_name,
        "colab_config_path": None,
        "state": "NOT_FOUND",
        "allocated_gpu": None,
        "allocated_vram_mib": 0,
        "allocated_endpoint": None,
        "is_live_a100": False,
    }


def build_colab_upload_tarball(
    tar_path: Path,
    dataset: Dict[str, np.ndarray],
    aerial_adapter: AerialLatentAdapter,
    ds_npz_path: Path,
) -> Path:
    """Create self-contained tensor-only tarball for remote Colab A100 training (no MuJoCo needed)."""
    # Exclude local-only `store_proprio_seq` to keep upload compact; keep `proprio_seq` & `drift_flag` for joint training
    upload_ds = {k: v for k, v in dataset.items() if k != "store_proprio_seq"}
    np.savez_compressed(
        str(ds_npz_path),
        **upload_ds,
        proj_mat=aerial_adapter.proj_mat,
    )
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "w:gz") as tf:
        for py_file in (PROJECT_ROOT / "u_physreuse").rglob("*.py"):
            if "__pycache__" in py_file.parts:
                continue
            tf.add(py_file, arcname=str(py_file.relative_to(PROJECT_ROOT)))
        tf.add(DEFAULT_COHORT_YAML, arcname="configs/u_physreuse/embodiment_cohort.yaml")
        tf.add(Path(__file__), arcname="scripts/u_physreuse/train_phase2_ucwm_cfm.py")
        tf.add(ds_npz_path, arcname="phase2_train_dataset.npz")
    return tar_path


def _run_remote_colab_training(
    session_info: Dict[str, Any],
    dataset: Dict[str, np.ndarray],
    store: CrossEmbodimentExperienceStore,
    aerial_adapter: AerialLatentAdapter,
    proprio_encoder: Union[ProprioDynamicsEncoder, SpectralSimNormControlEncoder],
    dataset_meta: Dict[str, Any],
    out_dir: Path,
    epochs: int,
    batch_size: int,
    lr: float,
    wm_hidden_dim: int,
    dit_d_model: int,
    seed: int,
    disable_arn: bool = False,
    train_proprio_encoder: bool = False,
    dimensionless_proprio: bool = False,
    decoupled_dual_branch: bool = False,
    branch_a_frozen_ortho: bool = False,
    exec_timeout_s: float = 420.0,
) -> Dict[str, Any]:
    """Upload collected MuJoCo trajectories & tensor-only code to live Colab A100 session and train."""
    if not session_info.get("is_live_a100"):
        raise RuntimeError(f"Colab session is not live >=A100: {session_info}")
    if not DEFAULT_COLAB_BIN.is_file():
        raise FileNotFoundError(f"Colab CLI missing: {DEFAULT_COLAB_BIN}")

    staging = SCRATCH_ROOT / "colab_staging" / f"phase2_{session_info['session_name']}_{out_dir.name}"
    staging.mkdir(parents=True, exist_ok=True)
    ds_npz = staging / "phase2_train_dataset.npz"
    tar_path = staging / "phase2_bundle.tar.gz"
    build_colab_upload_tarball(tar_path, dataset=dataset, aerial_adapter=aerial_adapter, ds_npz_path=ds_npz)

    safe_home = SCRATCH_ROOT / "logs" / "colab_daemon" / "colab_home"
    safe_home.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["U_PHYSREUSE_REAL_HOME"] = REAL_HOME
    env["HOME"] = str(safe_home)
    env["XDG_CONFIG_HOME"] = str(safe_home / ".config")
    env["XDG_DATA_HOME"] = str(safe_home / ".local" / "share")

    def _colab_call(args: Sequence[str], stdin_txt: Optional[str] = None, timeout: float = 180.0) -> subprocess.CompletedProcess:
        # Wrap with `timeout -k 10` and `start_new_session=True` so hung colab_cli WS threads are cleanly reaped
        t_sec = max(30, int(math.ceil(timeout)))
        cmd = ["timeout", "-k", "10", str(t_sec), str(DEFAULT_COLAB_BIN), "--config", str(session_info["colab_config_path"]), "--auth=oauth2", *args]
        if DEFAULT_PROXY_SCRIPT.is_file() and not (env.get("https_proxy") or env.get("HTTPS_PROXY")):
            q = " ".join(shlex.quote(c) for c in cmd)
            full_cmd = ["bash", "-lc", f"source {shlex.quote(str(DEFAULT_PROXY_SCRIPT))} && proxy_on && exec {q}"]
        else:
            full_cmd = cmd
        proc = subprocess.Popen(
            full_cmd,
            stdin=subprocess.PIPE if stdin_txt is not None else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
            start_new_session=True,
        )
        try:
            stdout, stderr = proc.communicate(input=stdin_txt, timeout=t_sec + 15.0)
            return subprocess.CompletedProcess(full_cmd, proc.returncode, stdout, stderr)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except OSError:
                pass
            stdout, stderr = proc.communicate()
            return subprocess.CompletedProcess(full_cmd, 124, stdout, (stderr or "") + "\n[timeout killed process group]")

    up_res: Optional[subprocess.CompletedProcess] = None
    for _up_try in range(3):
        up_res = _colab_call(["upload", "-s", session_info["session_name"], str(tar_path), "/content/phase2_bundle.tar.gz"], timeout=360.0)
        if up_res.returncode == 0:
            break
        time.sleep(2.5 * (_up_try + 1))
    assert up_res is not None
    if up_res.returncode != 0:
        raise RuntimeError(f"Colab upload failed: {(up_res.stderr or up_res.stdout)[-500:]}")

    remote_code = f"""
import importlib, json, os, shutil, sys, tarfile
import numpy as np, torch
os.environ["U_PHYSREUSE_COLAB_WORKER"] = "1"
work = "/content/u_physreuse_p2"
if os.path.exists(work):
    shutil.rmtree(work)
os.makedirs(work, exist_ok=True)
with tarfile.open("/content/phase2_bundle.tar.gz", "r:gz") as tf:
    tf.extractall(work)
if work not in sys.path:
    sys.path.insert(0, work)
for _m in list(sys.modules):
    if _m == "scripts" or _m.startswith("scripts.") or _m == "u_physreuse" or _m.startswith("u_physreuse."):
        del sys.modules[_m]
importlib.invalidate_caches()
from u_physreuse.memory.dimensionless_proprio import SpectralSimNormControlEncoder, TemporalConvDriftMonitor
from u_physreuse.memory.proprio_dynamics import ProprioDynamicsEncoder
from scripts.u_physreuse.train_phase2_ucwm_cfm import serialize_arn_state, train_ucwm_cfm_joint
npz = np.load(os.path.join(work, "phase2_train_dataset.npz"), allow_pickle=False)
ds = {{k: npz[k] for k in npz.files if k != "proj_mat"}}
dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
torch.manual_seed({int(seed)})
decoupled = {bool(decoupled_dual_branch)}
p_enc = SpectralSimNormControlEncoder(frozen_orthogonal={bool(branch_a_frozen_ortho)}) if decoupled else ProprioDynamicsEncoder()
d_mon = TemporalConvDriftMonitor() if decoupled else None
wm, pol, arn, summary = train_ucwm_cfm_joint(
    ds, epochs={int(epochs)}, batch_size={int(batch_size)}, lr={float(lr)},
    wm_hidden_dim={int(wm_hidden_dim)}, dit_d_model={int(dit_d_model)}, seed={int(seed)},
    device=dev, remote_colab=True, disable_arn={bool(disable_arn)},
    train_proprio_encoder={bool(train_proprio_encoder)}, proprio_encoder=p_enc,
    dimensionless_proprio={bool(dimensionless_proprio)}, decoupled_dual_branch=decoupled,
    branch_a_frozen_ortho={bool(branch_a_frozen_ortho)}, drift_monitor=d_mon,
)
out_pt = os.path.join(work, "remote_ckpt.pt")
payload = {{
    "model_config": summary["model_config"],
    "world_model_state_dict": {{k: v.detach().cpu() for k, v in wm.state_dict().items()}},
    "policy_state_dict": {{k: v.detach().cpu() for k, v in pol.state_dict().items()}},
    "proprio_encoder_state_dict": {{k: v.detach().cpu() for k, v in p_enc.state_dict().items()}},
    "proprio_encoder_trained": {bool(train_proprio_encoder or (decoupled_dual_branch and not branch_a_frozen_ortho))},
    "arn_state": serialize_arn_state(arn),
    "arn_summary": arn.summary(),
    "training_summary": summary,
}}
if d_mon is not None:
    payload["drift_monitor_state_dict"] = {{k: v.detach().cpu() for k, v in d_mon.state_dict().items()}}
torch.save(payload, out_pt)
print("COLAB_PHASE2_DONE::" + out_pt)
"""
    ex_res: Optional[subprocess.CompletedProcess] = None
    for _ex_try in range(2):
        ex_res = _colab_call(["exec", "-s", session_info["session_name"], "--timeout", str(int(exec_timeout_s))], stdin_txt=remote_code, timeout=exec_timeout_s + 60.0)
        if ex_res.returncode == 0 and "COLAB_PHASE2_DONE::" in (ex_res.stdout or ""):
            break
        time.sleep(3.0)
    assert ex_res is not None
    if ex_res.returncode != 0 or "COLAB_PHASE2_DONE::" not in (ex_res.stdout or ""):
        raise RuntimeError(f"Colab Phase 2 training failed rc={ex_res.returncode}: {(ex_res.stderr or ex_res.stdout)[-800:]}")

    local_pt = staging / "remote_ckpt.pt"
    dl_res: Optional[subprocess.CompletedProcess] = None
    for _dl_try in range(3):
        dl_res = _colab_call(["download", "-s", session_info["session_name"], "/content/u_physreuse_p2/remote_ckpt.pt", str(local_pt)], timeout=180.0)
        if dl_res.returncode == 0 and local_pt.is_file():
            break
        time.sleep(2.5 * (_dl_try + 1))
    assert dl_res is not None
    if dl_res.returncode != 0 or not local_pt.is_file():
        raise RuntimeError(f"Colab download failed: {(dl_res.stderr or dl_res.stdout)[-400:]}")

    remote_data = torch.load(str(local_pt), map_location="cpu", weights_only=False)
    mcfg = remote_data["model_config"]
    wm = UmweltConditionedWorldModel(state_dim=12, action_dim=6, z_phys_dim=96, mu_dim=16, phi_dim=32, hidden_dim=int(mcfg["wm_hidden_dim"]))
    pol = DiTCFMPolicy(obs_dim=64, z_phys_dim=96, mu_dim=16, phi_dim=32, action_horizon=16, action_dim=6, d_model=int(mcfg["dit_d_model"]), n_heads=4, n_layers=int(mcfg["dit_n_layers"]))
    wm.load_state_dict(remote_data["world_model_state_dict"], strict=True)
    pol.load_state_dict(remote_data["policy_state_dict"], strict=True)
    use_dim_pi = bool(dimensionless_proprio or decoupled_dual_branch)
    drift_mon: Optional[TemporalConvDriftMonitor] = None
    if decoupled_dual_branch and "drift_monitor_state_dict" in remote_data:
        drift_mon = TemporalConvDriftMonitor()
        drift_mon.load_state_dict(remote_data["drift_monitor_state_dict"], strict=True)
        drift_mon.eval()
    if (train_proprio_encoder or decoupled_dual_branch or use_dim_pi) and "proprio_encoder_state_dict" in remote_data:
        proprio_encoder.load_state_dict(remote_data["proprio_encoder_state_dict"], strict=True)
        proprio_encoder.eval()
        if "store_proprio_seq" in dataset:
            store = reencode_experience_store_phi(
                store,
                proprio_encoder,
                dataset["store_proprio_seq"],
                dimensionless_proprio=use_dim_pi,
            )
        if "proprio_seq" in dataset:
            dataset = dict(dataset)
            p_seq_in = (
                normalize_proprio_buckingham_pi(
                    dataset["proprio_seq"],
                    _build_mu_raw_per_sample(dataset["embodiment_ids"].tolist()),
                )
                if use_dim_pi
                else dataset["proprio_seq"]
            )
            assert isinstance(p_seq_in, np.ndarray)
            dataset["phi_hat"] = np.concatenate(
                [proprio_encoder.encode_numpy(p_seq_in[i : i + 256]) for i in range(0, len(p_seq_in), 256)],
                axis=0,
            )
            if use_dim_pi:
                mu_pi = normalize_mu_buckingham_pi(_build_mu_raw_per_sample(dataset["embodiment_ids"].tolist()))
                assert isinstance(mu_pi, np.ndarray)
                dataset["mu_norm"] = mu_pi
    arn = deserialize_arn_state(remote_data["arn_state"])
    summary = remote_data["training_summary"]
    artifacts, verify_info = save_and_verify_phase2_artifacts(
        out_dir=out_dir,
        wm=wm,
        pol=pol,
        proprio_encoder=proprio_encoder,
        arn=arn,
        store=store,
        aerial_adapter=aerial_adapter,
        dataset=dataset,
        dataset_meta=dataset_meta,
        train_summary=summary,
        epochs=epochs,
        seed=seed,
        drift_monitor=drift_mon,
    )
    return {
        "mode": "colab_a100",
        "session": session_info,
        "artifacts": artifacts,
        "training_summary": summary,
        "verify_info": verify_info,
    }


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 2 Multi-Embodiment MuJoCo Collector + UC-WM(ARN)/DiT-CFM Trainer")
    p.add_argument("--smoke", action="store_true", help="Fast CPU smoke mode (isolated scratch output dir)")
    p.add_argument("--colab-session", type=str, default=None, help="Target Colab >=A100 session name (e.g. u_physreuse_a100_b2)")
    p.add_argument("--dry-run", action="store_true", help="Validate embodiment isolation, paths, and Colab session status only")
    p.add_argument("--episodes-per-emb", type=int, default=None, help="MuJoCo rollout episodes per training embodiment (default: 4 in --smoke, 8 full)")
    p.add_argument("--ctrl-steps", type=int, default=None, help="Control steps (20 Hz) per episode (default: 48 in --smoke, 96 full)")
    p.add_argument("--epochs", type=int, default=None, help="Joint training epochs (default: 16 in --smoke, 80 full)")
    p.add_argument("--batch-size", type=int, default=64, help="Training batch size")
    p.add_argument("--lr", type=float, default=3e-3, help="AdamW learning rate")
    p.add_argument("--wm-hidden-dim", type=int, default=64)
    p.add_argument("--dit-d-model", type=int, default=48)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--disable-arn", action="store_true", help="Ablation flag: disable per-embodiment ARN quantile normalization")
    p.add_argument("--train-proprio-encoder", action="store_true", help="Jointly optimize ProprioDynamicsEncoder end-to-end with UC-WM + DiT-CFM + auxiliary drift/slip heads")
    p.add_argument("--dimensionless-proprio", action="store_true", help="Enable node_017 Buckingham-Pi dimensionless proprioception & morphology normalization")
    p.add_argument("--decoupled-dual-branch", action="store_true", help="Enable node_018 Decoupled Dual-Branch (Branch A SpectralNorm+SimNorm + Branch B independent TemporalConvDriftMonitor)")
    p.add_argument("--branch-a-frozen-ortho", action="store_true", help="Fallback option for node_018: freeze Branch A as orthogonal SpectralNorm+SimNorm projection while training Branch B only")
    p.add_argument("--dataset-npz", type=Path, default=None, help="Optional cached leak-free training dataset .npz under NAS to reuse across ablation seeds")
    p.add_argument("--store-npz", type=Path, default=None, help="Optional cached 296-B FP16 experience_store.npz under NAS (paired with --dataset-npz)")
    p.add_argument("--save-dataset-npz", type=Path, default=None, help="Optional path under NAS to cache collected dataset .npz (including proprio_seq & drift_flag)")
    p.add_argument("--save-store-npz", type=Path, default=None, help="Optional path under NAS to cache collected FP16 experience_store.npz")
    p.add_argument(
        "--legacy-296b-memory",
        action="store_true",
        help="Use legacy outcome-only 296-B memory schema instead of default 304-B action-conditioned schema.",
    )
    p.add_argument("--proprio-ckpt", type=Path, default=None, help="Optional checkpoint .pt under NAS providing matched ProprioDynamicsEncoder weights")
    p.add_argument("--cpu-only", action="store_true", help="Force CPU locally")
    p.add_argument("--output-dir", type=Path, default=None, help="Checkpoint & curve directory under NAS (isolated scratch dir for --smoke)")
    return p.parse_args(argv)


def _resolve_output_dir(args: argparse.Namespace) -> Path:
    if args.smoke:
        if args.output_dir is None:
            raw_out = DEFAULT_SMOKE_OUTPUT_DIR
        else:
            cand = args.output_dir.expanduser().resolve(strict=False)
            # Never allow --smoke to overwrite production checkpoints dir
            if cand == DEFAULT_OUTPUT_DIR.resolve(strict=False):
                raw_out = DEFAULT_SMOKE_OUTPUT_DIR
            else:
                raw_out = args.output_dir
    else:
        raw_out = args.output_dir if args.output_dir is not None else DEFAULT_OUTPUT_DIR
    return _require_under_root(raw_out, NAS_ROOT, label="output_dir")


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    _apply_cpu_nice(min_nice=10)
    safe_out = _resolve_output_dir(args)

    _assert_zero_embodiment_leakage(TRAIN_EMBODIMENTS)

    if args.dry_run:
        sess_info = discover_colab_session(args.colab_session) if args.colab_session else None
        print(json.dumps({
            "mode": "dry_run",
            "train_embodiments": list(TRAIN_EMBODIMENTS),
            "heldout_embodiments": list(HELD_OUT_EMBODIMENTS),
            "output_dir": str(safe_out),
            "nice": os.nice(0),
            "colab_session": sess_info,
        }, indent=2))
        return

    episodes = int(args.episodes_per_emb) if args.episodes_per_emb is not None else (4 if args.smoke else 8)
    ctrl_steps = int(args.ctrl_steps) if args.ctrl_steps is not None else (48 if args.smoke else 96)
    epochs = int(args.epochs) if args.epochs is not None else (16 if args.smoke else 80)

    t0 = time.perf_counter()
    torch.manual_seed(args.seed)
    use_decoupled = bool(args.decoupled_dual_branch)
    use_dim_pi = bool(args.dimensionless_proprio or use_decoupled)
    proprio_enc: Union[ProprioDynamicsEncoder, SpectralSimNormControlEncoder] = (
        SpectralSimNormControlEncoder(frozen_orthogonal=bool(args.branch_a_frozen_ortho))
        if use_decoupled
        else ProprioDynamicsEncoder()
    )
    drift_mon: Optional[TemporalConvDriftMonitor] = TemporalConvDriftMonitor() if use_decoupled else None
    aerial_adapter = AerialLatentAdapter()

    if args.dataset_npz is not None:
        ds_path = _require_under_root(args.dataset_npz, NAS_ROOT, label="dataset_npz")
        if not ds_path.is_file():
            raise FileNotFoundError(f"Cached dataset_npz not found: {ds_path}")
        if args.store_npz is None:
            raise ValueError("--store-npz must be provided when reusing --dataset-npz")
        st_path = _require_under_root(args.store_npz, NAS_ROOT, label="store_npz")
        if not st_path.is_file():
            raise FileNotFoundError(f"Cached store_npz not found: {st_path}")
        npz = np.load(str(ds_path), allow_pickle=False)
        dataset = {k: npz[k] for k in npz.files if k != "proj_mat"}
        if "proj_mat" in npz.files:
            aerial_adapter = AerialLatentAdapter(proj_mat=np.asarray(npz["proj_mat"], dtype=np.float32))
        _assert_zero_embodiment_leakage(dataset["embodiment_ids"].tolist())
        store = load_experience_store_npz(st_path)
        if args.proprio_ckpt is not None:
            p_ckpt_path = _require_under_root(args.proprio_ckpt, NAS_ROOT, label="proprio_ckpt")
            p_ckpt = torch.load(str(p_ckpt_path), map_location="cpu", weights_only=False)
            proprio_enc.load_state_dict(p_ckpt["proprio_encoder_state_dict"], strict=True)
            proprio_enc.eval()
        emb_arr = np.asarray(dataset["embodiment_ids"], dtype=str)
        dataset_meta = {
            "num_samples": int(dataset["states_0"].shape[0]),
            "num_episodes": int(len(np.unique(dataset["run_ids"]))) if "run_ids" in dataset else 0,
            "train_embodiments": list(TRAIN_EMBODIMENTS),
            "heldout_embodiments": list(HELD_OUT_EMBODIMENTS),
            "per_embodiment_samples": {e: int(np.sum(emb_arr == e)) for e in TRAIN_EMBODIMENTS},
            "store_records": int(store.active_long_term_count),
            "store_footprint_mb": store.memory_footprint_mb(),
            "reused_dataset_npz": str(ds_path),
            "reused_store_npz": str(st_path),
        }
    else:
        dataset, store, aerial_adapter, dataset_meta = collect_mujoco_training_dataset(
            proprio_encoder=proprio_enc,
            aerial_adapter=aerial_adapter,
            episodes_per_embodiment=episodes,
            control_steps_per_episode=ctrl_steps,
            action_horizon=16,
            seed=args.seed,
            action_conditioned_memory=not bool(args.legacy_296b_memory),
        )
        if args.save_dataset_npz is not None:
            s_ds = _require_under_root(args.save_dataset_npz, NAS_ROOT, label="save_dataset_npz")
            s_ds.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(str(s_ds), **dataset, proj_mat=aerial_adapter.proj_mat)
        if args.save_store_npz is not None:
            s_st = _require_under_root(args.save_store_npz, NAS_ROOT, label="save_store_npz")
            s_st.parent.mkdir(parents=True, exist_ok=True)
            n_lt = store.active_long_term_count
            np.savez_compressed(
                str(s_st),
                long_term_records=store.memory.long_term[:n_lt],
                long_term_count=np.array([n_lt], dtype=np.int64),
                record_bytes=np.array([int(store.record_dtype.itemsize)], dtype=np.int64),
            )

    if args.colab_session and not args.smoke:
        sess_info = discover_colab_session(args.colab_session)
        out = _run_remote_colab_training(
            session_info=sess_info,
            dataset=dataset,
            store=store,
            aerial_adapter=aerial_adapter,
            proprio_encoder=proprio_enc,
            dataset_meta=dataset_meta,
            out_dir=safe_out,
            epochs=epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            wm_hidden_dim=args.wm_hidden_dim,
            dit_d_model=args.dit_d_model,
            seed=args.seed,
            disable_arn=bool(args.disable_arn),
            train_proprio_encoder=bool(args.train_proprio_encoder),
            dimensionless_proprio=use_dim_pi,
            decoupled_dual_branch=use_decoupled,
            branch_a_frozen_ortho=bool(args.branch_a_frozen_ortho),
        )
        artifacts = out["artifacts"]
        train_summary = out["training_summary"]
        verify_info = out["verify_info"]
        mode_used = f"colab_a100:{args.colab_session}"
    else:
        req_dev: Optional[torch.device] = torch.device("cpu") if (args.smoke or args.cpu_only) else None
        wm, pol, arn, train_summary = train_ucwm_cfm_joint(
            dataset=dataset,
            epochs=epochs,
            batch_size=min(args.batch_size, max(8, dataset_meta["num_samples"] // 2)),
            lr=args.lr,
            wm_hidden_dim=args.wm_hidden_dim,
            dit_d_model=args.dit_d_model,
            seed=args.seed,
            device=req_dev,
            remote_colab=False,
            disable_arn=bool(args.disable_arn),
            train_proprio_encoder=bool(args.train_proprio_encoder),
            proprio_encoder=proprio_enc,
            dimensionless_proprio=use_dim_pi,
            decoupled_dual_branch=use_decoupled,
            branch_a_frozen_ortho=bool(args.branch_a_frozen_ortho),
            drift_monitor=drift_mon,
        )
        if args.train_proprio_encoder or use_decoupled or use_dim_pi:
            if "store_proprio_seq" in dataset:
                store = reencode_experience_store_phi(
                    store,
                    proprio_enc,
                    dataset["store_proprio_seq"],
                    dimensionless_proprio=use_dim_pi,
                )
            if "proprio_seq" in dataset:
                dataset = dict(dataset)
                p_seq_in = (
                    normalize_proprio_buckingham_pi(
                        dataset["proprio_seq"],
                        _build_mu_raw_per_sample(dataset["embodiment_ids"].tolist()),
                    )
                    if use_dim_pi
                    else dataset["proprio_seq"]
                )
                assert isinstance(p_seq_in, np.ndarray)
                dataset["phi_hat"] = np.concatenate(
                    [proprio_enc.encode_numpy(p_seq_in[i : i + 256]) for i in range(0, len(p_seq_in), 256)],
                    axis=0,
                )
                if use_dim_pi:
                    mu_pi = normalize_mu_buckingham_pi(_build_mu_raw_per_sample(dataset["embodiment_ids"].tolist()))
                    assert isinstance(mu_pi, np.ndarray)
                    dataset["mu_norm"] = mu_pi
        artifacts, verify_info = save_and_verify_phase2_artifacts(
            out_dir=safe_out,
            wm=wm,
            pol=pol,
            proprio_encoder=proprio_enc,
            arn=arn,
            store=store,
            aerial_adapter=aerial_adapter,
            dataset=dataset,
            dataset_meta=dataset_meta,
            train_summary=train_summary,
            epochs=epochs,
            seed=args.seed,
            drift_monitor=drift_mon,
        )
        mode_used = "smoke_cpu" if args.smoke else f"local_{train_summary['device']}"

    elapsed = round(time.perf_counter() - t0, 2)
    print(json.dumps({
        "status": "OK",
        "mode": mode_used,
        "arn_enabled": bool(train_summary.get("arn_enabled", True)),
        "proprio_encoder_trained": bool(train_summary.get("proprio_encoder_trained", False)),
        "nice": os.nice(0),
        "elapsed_sec": elapsed,
        "dataset_meta": dataset_meta,
        "loss_initial_to_final": [train_summary["initial_loss_total"], train_summary["final_loss_total"]],
        "wm_loss_initial_to_final": [train_summary["initial_loss_wm"], train_summary["final_loss_wm"]],
        "cfm_loss_initial_to_final": [train_summary["initial_loss_cfm"], train_summary["final_loss_cfm"]],
        "arn_summary": train_summary["arn_summary"],
        "proprio_metrics": train_summary.get("proprio_metrics", {}),
        "per_embodiment_metrics": train_summary.get("per_embodiment_metrics", {}),
        "balance_metrics": train_summary.get("balance_metrics", {}),
        "guided_check": verify_info,
        "artifacts": artifacts,
    }, indent=2))


if __name__ == "__main__":
    main()
