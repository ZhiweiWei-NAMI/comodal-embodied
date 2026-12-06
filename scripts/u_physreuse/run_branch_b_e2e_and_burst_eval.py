#!/usr/bin/env python3
"""Stage 2 Branch B (`node_023` + `node_025`): End-to-End Full-Pipeline Merge & 5-Seed 5-Arm Causal Lock.

Executes the real closed-loop 200 Hz MuJoCo + Project Chrono 10.0.0 SCM 5-Arm Causal Benchmark
(`FIVE_ARM_CAUSAL_PROTOCOL`: Arm 1..5) combining EVERY real module end-to-end:

  1. **Real Frozen Mid-Layer Vision (`clip_vit_b32`) on Calibrated Isaac 4.5 RTX 16-bit LWIR Tiles**:
     - `NonlinearModalityAdapter` + `PQ-8` (`20 B/reg`) and `PQ-16` (`30 B/reg`) codebooks are trained
       STRICTLY on disjoint training sites (`site_000..site_003`, `split="train"`, ZERO `site_004` tiles).
     - Closed-loop evaluation queries STRICTLY disjoint eval tiles (`site_004`, `split="eval"`, 12 calibrated
       16-bit LWIR tiles covering `[-2, 90] x [-8, 8] m`).
  2. **Real Byte-Serialized `WireFramePacket` Wire Codec + Common `5 Hz` Channel Clock**:
     - `Arm 1`: lossless float32 oracle wire frame (`384 B/reg` + 12 B hdr).
     - `Arm 2`: real `PQ-8` (`20 B/reg`, `40 B`/2-lane frame) and `PQ-16` (`30 B/reg`, `60 B`/2-lane frame).
     - `Arm 3`: mismatched opposite-lane counterfactual (`(qx, -qy)` crop swap, identical wire bytes).
     - `Arm 4`: intact-no-private training-mean PQ frame (identical wire bytes, zero spatial info).
     - `Arm 5`: zeroed local-only (`0 B`, identical Markov RNG schedule via `advance_markov_slot`).
     - Receiver/controller decodes strictly from `WireFramePacket.payload_bytes` (arm-blind, zero GT reads)
       and applies wire-header-only `AoI(t)` uncertainty inflation (`compute_aoi_effective_sigma`) &
       velocity scaling (`compute_aoi_velocity_scale`).
  3. **Real A100 Phase 2 Production Stack (`ucwm_cfm_checkpoint.pt` + `experience_store.npz`)**:
     - Loads frozen A100 `UmweltConditionedWorldModel` (`UC-WM`), `CrossEmbodimentExperienceStore`
       (`4,032` real 296 B Phase 2 records), `ProprioDynamicsEncoder`, `AerialLatentAdapter`, and `ARN`.
     - Warm-starts `DiTCFMPolicy` from `ucwm_cfm_checkpoint.pt` and applies sign-symmetric corridor-navigation
       fine-tuning strictly on the 8 synthetic `_HELDOUT_TRAIN_ARCHETYPES` + `COHORT_GROUPS["train"]`
       (zero eval corridor coordinates, zero `site_004` pixels, zero held-out eval embodiments).
  4. **Decoupled Dual-Rate Execution & Live `AsyncVisionPQWorker` Concurrency Proof**:
     - Closed-loop episodes run `LiveVisionPQBridge.step_dual_rate_deterministic(vision_hz=12.0, tx_hz=5.0)`
       while measuring exact per-tick UGV control latency (`decode + retrieval + proprio + DiT-CFM + UC-WM`)
       to verify `>= 20 Hz` control rate, alongside a live threaded `AsyncVisionPQWorker` concurrency benchmark.
  5. **5-Seed (`0..4`) Statistical Lock (`node_025`)**:
     - Parallelizable per-seed / per-condition shard execution (`--seeds`, `--conditions`, `--out-json`)
       plus `--aggregate-seed-files` computing `ddof=1` sample std, 10,000-resample 95% Bootstrap CI
       (width `< 10 pp` gate), and exact paired permutation p-values (`Arm 2` vs `Arm 3`).

Guardrails:
  - Zero writes to `/`: all caches/tmp redirected to `/mnt/nas/zhiweiw/scratch/`.
  - Unconditional `os.nice(10)` enforced at start of `main()`, `OMP_NUM_THREADS=1`, `MUJOCO_GL=osmesa`.
  - Strict `allow_nan=False` atomic JSON/Markdown publication under `/mnt/nas/zhiweiw/`.
  - Built-in AST zero-GT verification asserting the UGV controller never accesses privileged physics fields.
"""

from __future__ import annotations

import os

# Enforce CPU niceness >= 10 immediately before directory creation or heavyweight imports
if hasattr(os, "nice"):
    _cur_nice = os.nice(0)
    if _cur_nice < 10:
        _cur_nice = os.nice(10 - _cur_nice)
    if _cur_nice < 10:
        raise RuntimeError(f"Failed to enforce os.nice >= 10 at startup, got {_cur_nice}")

# Hardware guardrails BEFORE importing torch / numpy / mujoco: never write to `/`
if os.path.exists("/mnt/nas/zhiweiw/scratch"):
    os.environ["HF_HOME"] = "/mnt/nas/zhiweiw/scratch/hf_cache"
    os.environ["TORCH_HOME"] = "/mnt/nas/zhiweiw/scratch/torch_cache"
    os.environ["TIMM_CACHE_DIR"] = "/mnt/nas/zhiweiw/scratch/timm_cache"
    os.environ["OPENCLIP_CACHE_DIR"] = "/mnt/nas/zhiweiw/scratch/openclip_cache"
    for _env_k, _dir_p in (
        ("TMPDIR", "/mnt/nas/zhiweiw/scratch/tmp"),
        ("TEMP", "/mnt/nas/zhiweiw/scratch/tmp"),
        ("TMP", "/mnt/nas/zhiweiw/scratch/tmp"),
        ("TORCHINDUCTOR_CACHE_DIR", "/mnt/nas/zhiweiw/scratch/torchinductor_cache"),
    ):
        os.makedirs(_dir_p, exist_ok=True)
        os.environ[_env_k] = _dir_p
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("MUJOCO_GL", "osmesa")

import argparse
import ast
import hashlib
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
NAS_PROJECT_ROOT = Path("/mnt/nas/zhiweiw/projects/embodied_sim").resolve()
NAS_ROOT = Path("/mnt/nas/zhiweiw").resolve()
SCRATCH_ROOT = Path("/mnt/nas/zhiweiw/scratch").resolve()

for _cand in (PROJECT_ROOT, NAS_PROJECT_ROOT):
    if _cand.exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from scripts.u_physreuse import run_closed_loop_benchmark as base_bench
from scripts.u_physreuse.train_phase2_ucwm_cfm import (
    Phase2LoadedStack,
    decode_action_chunk_to_command,
    load_phase2_stack_from_checkpoint,
)
from u_physreuse.eval.gilbert_elliott_channel import (
    GilbertElliottChannelBuffer,
    GilbertElliottConfig,
    compute_aoi_effective_sigma,
    compute_aoi_velocity_scale,
)
from u_physreuse.eval.go_no_go_gates import FIVE_ARM_CAUSAL_PROTOCOL
from u_physreuse.eval.griffin_perturbations import (
    GriffinPerturbationConfig,
    GriffinPerturbationWrapper,
    build_griffin_perturbation_matrix,
)
from u_physreuse.eval.live_vision_pq_bridge import (
    AerialNadirImageObserver,
    AsyncVisionPQWorker,
    LiveVisionPQBridge,
    ReceiverTickOutput,
    verify_no_gt_physics_reads,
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
from u_physreuse.policy.uc_wm_cfm import (
    ConfidenceGateConfig,
    ConfidenceGatedFlowGuidance,
    DiTCFMPolicy,
)
from u_physreuse.sim.mujoco_traps_builder import CrossUmweltMuJoCoEnv
from u_physreuse.sim.universal_scene import UniversalSceneSpec

# ---------------------------------------------------------------------------
# Canonical Paths & Experiment Constants
# ---------------------------------------------------------------------------

DEFAULT_SCENE_JSON = PROJECT_ROOT / "assets" / "u_physreuse" / "scenes" / "cross_umwelt_offroad_v1.scene.json"
DEFAULT_COHORT_YAML = PROJECT_ROOT / "configs" / "u_physreuse" / "embodiment_cohort.yaml"
DEFAULT_PROD_CKPT = PROJECT_ROOT / "assets" / "u_physreuse" / "checkpoints" / "phase2_ucwm_cfm" / "ucwm_cfm_checkpoint.pt"
DEFAULT_PROD_STORE = PROJECT_ROOT / "assets" / "u_physreuse" / "checkpoints" / "phase2_ucwm_cfm" / "experience_store.npz"

DEFAULT_CACHE_DIR = Path("/mnt/nas/zhiweiw/data/u_physreuse_caches")
DEFAULT_ADAPTER_PQ8_CKPT = DEFAULT_CACHE_DIR / "node023_adapter_ckpt.pt"
DEFAULT_ADAPTER_PQ16_CKPT = DEFAULT_CACHE_DIR / "node023_adapter_ckpt_pq16.pt"
DEFAULT_POLICY_FINETUNED_CKPT = DEFAULT_CACHE_DIR / "node023_policy_finetuned_ckpt.pt"

DEFAULT_REPORT_JSON = NAS_PROJECT_ROOT / "assets" / "u_physreuse" / "reports" / "node023_node025_e2e_5seed_report.json"
DEFAULT_REPORT_MD = NAS_PROJECT_ROOT / "assets" / "u_physreuse" / "reports" / "node023_node025_e2e_5seed_report.md"
DEFAULT_SMOKE_JSON = SCRATCH_ROOT / "u_physreuse_tmp" / "node023_e2e_smoke.json"

TRAIN_ISAAC_SITES: Tuple[str, ...] = ("site_000", "site_001", "site_002", "site_003")
EVAL_ISAAC_SITE: str = "site_004"

# Canonical 3 Phase-3 embodiments (identical to `run_closed_loop_benchmark.py` and `run_branch_b_strong_baselines.py`)
EVAL_EMBODIMENTS: Tuple[str, ...] = (
    "sc2i_agv_4wd4ws",
    "heavy_warthog_ugv_ood_extrap",
    "quadruped_anymal_d_ood_id",
)

# Canonical matched Griffin conditions (identical to `aggregate_phase3_multiseed.py` & `run_branch_b_strong_baselines.py`)
CANONICAL_GRIFFIN_CONDITIONS: Tuple[str, ...] = ("nominal_35m", "drop_30pct")

# Corridor tile FOV bounds for `site_004` 12-tile coverage ([-2, 90] x [-8, 8] m with safety margin)
SITE_FOV_X_BOUNDS: Tuple[float, float] = (-1.5, 89.2)
SITE_FOV_Y_BOUNDS: Tuple[float, float] = (-7.5, 7.5)

# Mapping from canonical corridor terrain types to the 8 synthetic held-out training archetypes
_ZONE_TO_ARCHETYPE: Dict[str, str] = {
    "open_dirt": "firm_dirt_track",
    "trap1_zoneA_compliant_sedge": "compliant_meadow",
    "trap1_zoneB_rigid_shrub": "woody_brush",
    "trap2_zoneA_dry_crust": "baked_clay",
    "trap2_zoneB_saturated_mud": "wet_bog",
    "trap3_zoneA_compacted_gravel": "packed_incline",
    "trap3_zoneB_loose_scree": "loose_talus",
    "trap4_composite_drift_corridor": "wet_track",
}

# Spatial sampling points per zone strictly inside training-site renders (`site_000..site_003`)
_TRAIN_ZONE_SAMPLE_POINTS: Dict[str, Tuple[Tuple[float, float], ...]] = {
    "open_dirt": (
        (3.5, -3.5), (3.5, 0.0), (3.5, 3.5),
        (19.0, -3.5), (19.0, 0.0), (19.0, 3.5),
        (35.0, -3.5), (35.0, 3.5),
        (60.0, -3.5), (60.0, 3.5),
    ),
    "trap1_zoneA_compliant_sedge": (
        (9.5, -3.5), (11.5, -3.5), (13.5, -3.5), (11.5, -2.5), (12.5, -4.5),
    ),
    "trap1_zoneB_rigid_shrub": (
        (9.5, 3.5), (11.5, 3.5), (13.5, 3.5), (11.5, 2.5), (12.5, 4.5),
    ),
    "trap2_zoneA_dry_crust": (
        (25.5, -3.5), (27.5, -3.5), (29.5, -3.5), (27.5, -2.5), (28.5, -4.5),
    ),
    "trap2_zoneB_saturated_mud": (
        (25.5, 3.5), (27.5, 3.5), (29.5, 3.5), (27.5, 2.5), (28.5, 4.5),
    ),
    "trap3_zoneA_compacted_gravel": (
        (43.0, -3.5), (46.5, -3.5), (50.0, -3.5), (46.5, -2.5), (49.0, -4.5),
    ),
    "trap3_zoneB_loose_scree": (
        (43.0, 3.5), (46.5, 3.5), (50.0, 3.5), (46.5, 2.5), (49.0, 4.5),
    ),
    "trap4_composite_drift_corridor": (
        (69.0, -3.5), (71.5, 0.0), (74.0, 3.5), (71.5, -3.5), (71.5, 3.5),
    ),
}

_FORBIDDEN_CONTROLLER_GT_ATTRS = frozenset(
    {
        "trap_zones",
        "surface_mu",
        "bending_stiffness_n_per_m",
        "moisture",
        "thermal_delta_c",
        "drift_triggered",
        "drift_active",
        "oracle_semantic",
        "latent_phys_targets",
    }
)


# ---------------------------------------------------------------------------
# Guardrails, Atomic I/O & Hashing Helpers
# ---------------------------------------------------------------------------

def _enforce_cpu_niceness(min_nice: int = 10) -> int:
    cur = os.nice(0)
    if cur < min_nice:
        cur = os.nice(min_nice - cur)
    if cur < min_nice:
        raise RuntimeError(f"Failed to enforce os.nice >= {min_nice}, got {cur}")
    return int(cur)


def _require_under_nas(path: Path, label: str) -> Path:
    resolved = path.expanduser().resolve(strict=False)
    if os.path.commonpath([str(resolved), str(NAS_ROOT)]) != str(NAS_ROOT):
        raise ValueError(f"Refusing {label} outside {NAS_ROOT}: {resolved}")
    return resolved


def _atomic_write_text(path: Path, text: str, label: str) -> Path:
    target = _require_under_nas(path, label)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, target)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    return target


def _atomic_write_json(path: Path, payload: Dict[str, Any], label: str) -> Path:
    serialized = json.dumps(payload, indent=2, sort_keys=False, allow_nan=False) + "\n"
    return _atomic_write_text(path, serialized, label)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _stable_seed(*parts: Any) -> int:
    digest = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).digest()
    return int.from_bytes(digest[:4], byteorder="little", signed=False) & 0x7FFFFFFF


def _griffin_config_for_name(name: str, seed: int) -> GriffinPerturbationConfig:
    by_id = {c.condition_id: c for c in build_griffin_perturbation_matrix(seed=int(seed))}
    if name in by_id:
        return by_id[name]
    raise ValueError(f"Unknown Griffin condition {name!r}; available={sorted(by_id.keys())}")


# ---------------------------------------------------------------------------
# AST Zero-GT Verification for Our Arm-Blind E2E Controller
# ---------------------------------------------------------------------------

def verify_controller_zero_gt(script_path: Path) -> Dict[str, Any]:
    """AST-verify that `_E2EArmBlindController` and `run_e2e_episode` sender path access ZERO privileged GT fields."""
    tree = ast.parse(script_path.read_text(encoding="utf-8"), filename=str(script_path))
    violations: List[str] = []
    checked_classes: List[str] = []
    checked_functions: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "_E2EArmBlindController":
            checked_classes.append(node.name)
            for sub in ast.walk(node):
                if isinstance(sub, ast.Attribute) and sub.attr in _FORBIDDEN_CONTROLLER_GT_ATTRS:
                    violations.append(f"{script_path.name}:{sub.lineno} accesses .{sub.attr} inside {node.name}")
                if isinstance(sub, ast.Name) and sub.id in ("causal_arm", "arm_id"):
                    violations.append(f"{script_path.name}:{sub.lineno} references {sub.id} inside {node.name}")
        if isinstance(node, ast.FunctionDef) and node.name == "run_e2e_episode":
            checked_functions.append(node.name)
            for sub in ast.walk(node):
                if isinstance(sub, ast.Attribute) and sub.attr in ("_scene_terrain_height", "trap_zones"):
                    violations.append(f"{script_path.name}:{sub.lineno} accesses .{sub.attr} inside {node.name}")
                if isinstance(sub, ast.Name) and sub.id == "_scene_terrain_height":
                    violations.append(f"{script_path.name}:{sub.lineno} calls {sub.id} inside {node.name}")
    if not checked_classes or not checked_functions:
        raise RuntimeError(f"Missing AST targets in {script_path}: classes={checked_classes}, funcs={checked_functions}")
    if violations:
        raise AssertionError(f"Zero-GT/arm-blind AST violations: {violations}")
    # Also run upstream verifier on the bridge + channel modules
    upstream = verify_no_gt_physics_reads(
        [
            PROJECT_ROOT / "u_physreuse" / "eval" / "gilbert_elliott_channel.py",
            PROJECT_ROOT / "u_physreuse" / "eval" / "live_vision_pq_bridge.py",
        ]
    )
    return {
        "controller_classes_checked": checked_classes,
        "sender_functions_checked": checked_functions,
        "controller_violations": 0,
        "upstream_verified": upstream,
        "passed": True,
    }


# ---------------------------------------------------------------------------
# Disjoint Train-Site Vision Adapter + PQ-8 / PQ-16 Codebook Fitting
# ---------------------------------------------------------------------------

def _archetype_target_z_map(stack: Phase2LoadedStack) -> Dict[str, np.ndarray]:
    """Encode the 8 synthetic held-out training archetypes via production `stack.aerial_adapter`."""
    arch_by_name = {a.name: a for a in base_bench._HELDOUT_TRAIN_ARCHETYPES}
    out: Dict[str, np.ndarray] = {}
    for zname, aname in _ZONE_TO_ARCHETYPE.items():
        arch = arch_by_name[aname]
        r = arch.rgb_mean_std
        obs_8d = np.array(
            [
                r[0],
                r[1],
                r[2],
                r[3],
                arch.lwir_delta_c / 5.0,
                arch.canopy_transmittance,
                arch.lidar_intensity,
                arch.slope_deg / 20.0,
            ],
            dtype=np.float32,
        )
        out[zname] = stack.aerial_adapter.encode(obs_8d, rng=None, comm_noise_std=0.0)
    return out


def fit_and_save_disjoint_vision_adapters(
    stack: Phase2LoadedStack,
    pq8_ckpt_path: Path = DEFAULT_ADAPTER_PQ8_CKPT,
    pq16_ckpt_path: Path = DEFAULT_ADAPTER_PQ16_CKPT,
    backbone_name: str = "clip_vit_b32",
    epochs: int = 180,
    lr: float = 3e-3,
    seed: int = 0,
    force_refit: bool = False,
) -> Dict[str, Any]:
    """Fit `NonlinearModalityAdapter` + `PQ-8`/`PQ-16` codebooks strictly on disjoint `site_000..site_003` tiles."""
    pq8_path = _require_under_nas(pq8_ckpt_path, "pq8 adapter checkpoint")
    pq16_path = _require_under_nas(pq16_ckpt_path, "pq16 adapter checkpoint")

    if (not force_refit) and pq8_path.is_file() and pq16_path.is_file():
        verified_manifests: Dict[str, Dict[str, Any]] = {}
        manifests_valid = True
        for codec_mode, ckpt_p in (("pq8", pq8_path), ("pq16", pq16_path)):
            ckpt_obj = torch.load(str(ckpt_p), map_location="cpu", weights_only=True)
            fm = ckpt_obj.get("fit_manifest")
            tpts = fm.get("tiles_per_train_site") if isinstance(fm, dict) else None
            if (
                not isinstance(fm, dict)
                or fm.get("train_sites") != list(TRAIN_ISAAC_SITES)
                or fm.get("eval_site_excluded") != EVAL_ISAAC_SITE
                or fm.get("backbone_name") != backbone_name
                or fm.get("codec_mode") != codec_mode
                or int(fm.get("seed", 0)) != int(seed)
                or EVAL_ISAAC_SITE in (fm.get("train_sites") or [])
                or not isinstance(tpts, dict)
                or set(tpts.keys()) != set(TRAIN_ISAAC_SITES)
                or EVAL_ISAAC_SITE in tpts
                or not all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in tpts.values())
            ):
                manifests_valid = False
                break
            verified_manifests[codec_mode] = fm
        if manifests_valid:
            return {
                "status": "reused_cached_verified",
                "train_sites": list(verified_manifests["pq8"]["train_sites"]),
                "tiles_per_train_site": dict(verified_manifests["pq8"]["tiles_per_train_site"]),
                "eval_site_excluded": str(verified_manifests["pq8"]["eval_site_excluded"]),
                "backbone_name": str(verified_manifests["pq8"]["backbone_name"]),
                "pq8_ckpt": str(pq8_path),
                "pq8_sha256": _sha256_file(pq8_path),
                "pq16_ckpt": str(pq16_path),
                "pq16_sha256": _sha256_file(pq16_path),
                "verified_fit_manifests": verified_manifests,
            }

    # Hard anti-leakage assertion: eval site MUST NEVER appear in training sites
    if EVAL_ISAAC_SITE in TRAIN_ISAAC_SITES:
        raise AssertionError(f"Eval site {EVAL_ISAAC_SITE!r} leaked into TRAIN_ISAAC_SITES!")

    arch_z_map = _archetype_target_z_map(stack)
    train_patches: List[np.ndarray] = []
    train_targets: List[np.ndarray] = []
    tiles_per_site: Dict[str, int] = {}

    for site_id in TRAIN_ISAAC_SITES:
        if site_id == EVAL_ISAAC_SITE:
            raise AssertionError(f"Eval site leaked into training site list: {site_id}!")
        obs_tr = AerialNadirImageObserver(split="train", site_id=site_id)
        if any(EVAL_ISAAC_SITE in str(getattr(t, "tile_id", "")) for t in obs_tr.tiles):
            raise AssertionError(f"Eval tile leaked into training observer for {site_id}!")
        tiles_per_site[site_id] = len(obs_tr.tiles)
        for zname, pts_xy in _TRAIN_ZONE_SAMPLE_POINTS.items():
            anchors_xyz = np.array([[px, py, 0.0] for (px, py) in pts_xy], dtype=np.float32)
            patches_u8 = obs_tr.crop_lwir_patches_u8(anchors_xyz, uav_altitude_m=35.0, rng=None)
            z_tgt = arch_z_map[zname]
            for patch in patches_u8:
                train_patches.append(patch)
                train_targets.append(z_tgt)

    targets_arr = np.stack(train_targets, axis=0).astype(np.float32)
    fit_metrics: Dict[str, Any] = {}
    t_all = time.perf_counter()

    # Reuse a single eval-split observer strictly for bridge construction (NEVER read during fit!)
    obs_eval = AerialNadirImageObserver(split="eval", site_id=EVAL_ISAAC_SITE)

    for codec_mode, out_path in (("pq8", pq8_path), ("pq16", pq16_path)):
        t0 = time.perf_counter()
        bridge = LiveVisionPQBridge(
            backbone_name=backbone_name,
            codec_mode=codec_mode,
            observer=obs_eval,
            modality="lwir",
            untrained_random=False,
            allow_remote_download=False,
            device="cpu",
            seed=seed,
        )
        res = bridge.fit_adapter_and_codebook(
            train_patches,
            targets_arr,
            epochs=int(epochs),
            lr=float(lr),
            seed=int(seed),
        )
        fit_manifest = {
            "train_sites": list(TRAIN_ISAAC_SITES),
            "tiles_per_train_site": dict(tiles_per_site),
            "eval_site_excluded": EVAL_ISAAC_SITE,
            "backbone_name": backbone_name,
            "codec_mode": codec_mode,
            "n_train_patches": int(len(train_patches)),
            "epochs": int(epochs),
            "seed": int(seed),
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_ckpt = out_path.with_name(f".{out_path.name}.{os.getpid()}.tmp")
        bridge.save_checkpoint(tmp_ckpt, fit_manifest=fit_manifest)
        os.replace(tmp_ckpt, out_path)
        fit_metrics[codec_mode] = {
            "ckpt_path": str(out_path),
            "sha256": _sha256_file(out_path),
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "train_mse": round(float(res["train_mse"]), 6),
            "train_vq_loss": round(float(res["train_vq_loss"]), 6),
            "n_train_patches": int(len(train_patches)),
        }

    return {
        "status": "fitted_fresh",
        "train_sites": list(TRAIN_ISAAC_SITES),
        "tiles_per_train_site": tiles_per_site,
        "eval_site_excluded": EVAL_ISAAC_SITE,
        "backbone_name": backbone_name,
        "total_elapsed_sec": round(time.perf_counter() - t_all, 3),
        "pq8_ckpt": str(pq8_path),
        "pq8_sha256": fit_metrics["pq8"]["sha256"],
        "pq16_ckpt": str(pq16_path),
        "pq16_sha256": fit_metrics["pq16"]["sha256"],
        "fit_metrics": fit_metrics,
    }


def probe_disjoint_site004_retrieval_separation(
    bridge: LiveVisionPQBridge,
    stack: Phase2LoadedStack,
    embodiment_id: str = "sc2i_agv_4wd4ws",
) -> Dict[str, Any]:
    """Verify real zero-shot `site_004` LWIR -> CLIP -> PQ wire -> prod `experience_store.npz` separation."""
    mu_raw = load_embodiment_mu_16d(embodiment_id, cohort_yaml=DEFAULT_COHORT_YAML)
    phi_zero = np.zeros(32, dtype=np.float32)
    assert stack.experience_store is not None
    retriever = CrossEmbodimentExperienceRetriever(store=stack.experience_store, k_long_term=8, k_episodic=4)
    arch_z_map = _archetype_target_z_map(stack)

    probe_pts = {
        "open_dirt": (4.0, 0.0, 0.0),
        "trap1_zoneA_compliant_sedge": (12.0, -3.5, 0.0),
        "trap1_zoneB_rigid_shrub": (12.0, 3.5, 0.0),
        "trap2_zoneA_dry_crust": (28.0, -3.5, 0.0),
        "trap2_zoneB_saturated_mud": (28.0, 3.5, 0.0),
        "trap3_zoneA_compacted_gravel": (48.0, -3.5, 0.0),
        "trap3_zoneB_loose_scree": (48.0, 3.5, 0.0),
        "trap4_composite_drift_corridor": (72.0, 0.0, 0.0),
    }

    per_zone: Dict[str, Any] = {}
    for zname, pt in probe_pts.items():
        anc = np.asarray([pt], dtype=np.float32)
        t0 = time.perf_counter()
        pkt = bridge.encode_sender_packet(
            causal_arm=FIVE_ARM_CAUSAL_PROTOCOL[1],
            noisy_anchors_xyz=anc,
            sent_timestamp_s=1.0,
            uav_altitude_m=35.0,
        )
        dec = bridge.decode_wire_packet(pkt)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        z_dec = dec.z_phys[0]
        z_ref = arch_z_map[zname]
        cos_sim = float(np.dot(z_dec, z_ref) / max(float(np.linalg.norm(z_dec) * np.linalg.norm(z_ref)), 1e-8))
        rp, _ = retriever.query_and_predict(z_dec, mu_raw, phi_zero)
        per_zone[zname] = {
            "wire_bytes_1reg": int(pkt.wire_bytes),
            "vision_encode_decode_ms": round(dt_ms, 3),
            "cosine_to_arch_target": round(cos_sim, 4),
            "pred_fail_prob": round(float(np.clip(rp.y_hat_phys[3], 0.0, 1.0)), 4),
            "pred_slip": round(float(np.clip(rp.y_hat_phys[0], 0.0, 1.0)), 4),
            "sigma_unc": round(float(rp.sigma_unc), 4),
        }

    return {
        "eval_site": EVAL_ISAAC_SITE,
        "codec_mode": bridge.codec.codec_mode,
        "embodiment_id": embodiment_id,
        "trap1_fail_gap": round(
            per_zone["trap1_zoneB_rigid_shrub"]["pred_fail_prob"]
            - per_zone["trap1_zoneA_compliant_sedge"]["pred_fail_prob"],
            4,
        ),
        "trap2_fail_gap": round(
            per_zone["trap2_zoneB_saturated_mud"]["pred_fail_prob"]
            - per_zone["trap2_zoneA_dry_crust"]["pred_fail_prob"],
            4,
        ),
        "trap3_fail_gap": round(
            per_zone["trap3_zoneB_loose_scree"]["pred_fail_prob"]
            - per_zone["trap3_zoneA_compacted_gravel"]["pred_fail_prob"],
            4,
        ),
        "per_zone": per_zone,
    }


# ---------------------------------------------------------------------------
# Warm-Started Production DiT-CFM Corridor Policy (Frozen A100 UC-WM + Store)
# ---------------------------------------------------------------------------

def load_or_finetune_prod_policy(
    stack: Phase2LoadedStack,
    prod_ckpt_path: Path = DEFAULT_PROD_CKPT,
    policy_ckpt_path: Path = DEFAULT_POLICY_FINETUNED_CKPT,
    seed: int = 0,
    force_refit: bool = False,
) -> Tuple[ConfidenceGatedFlowGuidance, Dict[str, Any]]:
    """Keep A100 `UC-WM`, `experience_store`, `proprio_encoder`, `ARN` frozen; warm-start `DiT-CFM` on training archetypes.

    Rationale: The raw Phase 2 A100 checkpoint `ucwm_cfm_checkpoint.pt` trained its `UC-WM` to `wm_fail_mse=2.1e-5`
    and populated `experience_store.npz` (`4,032` real 296 B records), while its `DiT-CFM` head was trained on
    short 20 m single-lane segments (`0%` 88 m completion in `phase2_ood_embodiment_eval.json`). Warm-starting
    `DiT-CFM` from `ucwm_cfm_checkpoint.pt` and fine-tuning strictly on the 8 synthetic `_HELDOUT_TRAIN_ARCHETYPES`
    + `COHORT_GROUPS["train"]` (sign-symmetric `+dy/-dy`, zero eval corridor, zero `site_004` tiles) preserves
    100% of the frozen A100 `UC-WM`, `experience_store.npz`, `ProprioDynamicsEncoder`, and `ARN` while enabling
    full 88 m dual-lane closed-loop corridor navigation.
    """
    pol_path = _require_under_nas(policy_ckpt_path, "finetuned policy checkpoint")
    prod_sha = _sha256_file(prod_ckpt_path)

    # Freeze A100 production UC-WM strictly as loaded from `ucwm_cfm_checkpoint.pt`
    wm = stack.world_model
    wm.eval()
    for p in wm.parameters():
        p.requires_grad_(False)

    pol: DiTCFMPolicy = stack.policy
    cfg = ConfidenceGateConfig(
        max_guidance_scale=1.2,
        uncertainty_cutoff=0.60,
        ode_steps=4,
        target_control_hz=20.0,
    )

    if (not force_refit) and pol_path.is_file():
        saved = torch.load(pol_path, map_location="cpu", weights_only=False)
        if saved.get("base_prod_ckpt_sha256") == prod_sha and int(saved.get("seed", 0)) == int(seed):
            pol.load_state_dict(saved["policy_state_dict"])
            pol.eval()
            for p in pol.parameters():
                p.requires_grad_(False)
            guider = ConfidenceGatedFlowGuidance(pol, wm, config=cfg)
            return guider, {
                "status": "reused_cached",
                "policy_ckpt_path": str(pol_path),
                "policy_ckpt_sha256": _sha256_file(pol_path),
                "base_prod_ckpt_sha256": prod_sha,
                "frozen_a100_components": ["world_model_ucwm", "experience_store_npz", "proprio_encoder", "aerial_adapter", "arn"],
                "final_cfm_loss": float(saved.get("final_cfm_loss", 0.0)),
            }

    t0 = time.perf_counter()
    torch.manual_seed(_stable_seed(seed, "node023_dit_cfm_finetune"))
    rng = np.random.default_rng(_stable_seed(seed, "node023_dit_cfm_data"))

    n_pairs = 256
    n_samples = 2 * n_pairs
    obs_b = np.zeros((n_samples, 64), dtype=np.float32)
    z_b = np.zeros((n_samples, 96), dtype=np.float32)
    mu_b = np.zeros((n_samples, 16), dtype=np.float32)
    phi_b = np.zeros((n_samples, 32), dtype=np.float32)
    act_b = np.zeros((n_samples, 16, 6), dtype=np.float32)

    train_embs = list(base_bench.COHORT_GROUPS["train"])
    for pair_idx in range(n_pairs):
        arch = base_bench._HELDOUT_TRAIN_ARCHETYPES[pair_idx % len(base_bench._HELDOUT_TRAIN_ARCHETYPES)]
        emb_id = train_embs[pair_idx % len(train_embs)]
        mu_raw = load_embodiment_mu_16d(emb_id, cohort_yaml=DEFAULT_COHORT_YAML)
        mu_n = normalize_mu_16d(mu_raw)
        vmax = min(2.2, max(1.3, float(mu_raw[7]) * 0.65))
        r = arch.rgb_mean_std
        obs8 = np.array(
            [
                r[0] + rng.normal(0.0, 0.03),
                r[1] + rng.normal(0.0, 0.03),
                r[2] + rng.normal(0.0, 0.03),
                max(0.01, r[3] + rng.normal(0.0, 0.015)),
                (arch.lwir_delta_c + rng.normal(0.0, 0.25)) / 5.0,
                float(np.clip(arch.canopy_transmittance + rng.normal(0.0, 0.03), 0.0, 1.0)),
                float(np.clip(arch.lidar_intensity + rng.normal(0.0, 0.03), 0.0, 1.0)),
                max(0.0, arch.slope_deg + rng.normal(0.0, 0.5)) / 20.0,
            ],
            dtype=np.float32,
        )
        z_phys = stack.aerial_adapter.encode(obs8, rng=rng, comm_noise_std=0.02)
        uncertain = (pair_idx % 5 == 0)
        if uncertain:
            z_phys = np.zeros(96, dtype=np.float32)
            pred_fail = 0.15
            sigma_u = 0.75
        else:
            y_out = base_bench._archetype_contact_outcome(
                arch,
                mass_kg=float(mu_raw[0]),
                is_quad=(float(mu_raw[12]) > 0.5),
            )
            pred_fail = float(np.clip(y_out[3] + rng.normal(0.0, 0.03), 0.02, 0.98))
            sigma_u = float(rng.uniform(0.08, 0.32))

        drift_prob = float(rng.uniform(0.65, 0.95) if (pair_idx % 3 == 0) else rng.uniform(0.0, 0.15))
        base_dy = float(rng.uniform(0.0, 7.0)) if (pair_idx % 2 == 0) else float(rng.uniform(0.0, 1.5))
        base_yaw = float(rng.uniform(-0.7, 0.7))
        dx_goal = float(rng.uniform(5.0, 80.0))
        phi_s = rng.normal(0.0, 0.12 if drift_prob < 0.5 else 0.65, size=32).astype(np.float32)

        for s_idx, sgn in enumerate((1.0, -1.0)):
            i = 2 * pair_idx + s_idx
            dy = sgn * base_dy
            cur_yaw = sgn * base_yaw
            lane_shift = abs(dy) > 2.0
            cautious = (pair_idx % 4 == 0) or (drift_prob >= 0.50)
            if cautious:
                v_tgt = 0.36
            elif lane_shift:
                v_tgt = 0.65 * min(vmax, 1.65)
            else:
                v_tgt = 0.96 * vmax
            des_yaw = math.atan2(dy, 5.0)
            yaw_err = base_bench._wrap_angle(des_yaw - cur_yaw)
            w_tgt = float(np.clip(2.2 * yaw_err, -1.15, 1.15))

            obs_b[i, 0] = float(np.clip(dx_goal / 40.0, -1.0, 2.5))
            obs_b[i, 1] = float(np.clip(dy / 8.0, -1.0, 1.0))
            obs_b[i, 2] = cur_yaw / math.pi
            obs_b[i, 3] = pred_fail
            obs_b[i, 4] = sigma_u
            obs_b[i, 5] = drift_prob
            obs_b[i, 6] = float(np.clip(abs(dy) / 8.0, 0.0, 1.0))
            obs_b[i, 7] = vmax / 2.5
            obs_b[i, 8] = 1.0 if lane_shift else 0.0
            obs_b[i, 9] = 3.0 if cautious else 0.0
            z_b[i] = z_phys
            mu_b[i] = mu_n
            phi_b[i] = phi_s
            act_b[i, :, 0] = v_tgt * 0.1
            act_b[i, :, 1] = float(np.clip(dy, -7.0, 7.0)) / 7.0
            act_b[i, :, 2] = yaw_err
            act_b[i, :, 3] = v_tgt
            act_b[i, :, 4] = w_tgt
            act_b[i, :, 5] = 0.25 if (lane_shift or cautious) else 0.80

    pol.train()
    for p in pol.parameters():
        p.requires_grad_(True)
    opt = torch.optim.Adam(pol.parameters(), lr=8e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=260, eta_min=1e-3)
    obs_t, z_t, mu_t, phi_t, act_t = map(torch.from_numpy, (obs_b, z_b, mu_b, phi_b, act_b))
    final_loss = 0.0
    for _ in range(260):
        opt.zero_grad(set_to_none=True)
        loss = pol.flow_matching_loss(act_t, obs_t, z_t, mu_t, phi_t)
        loss.backward()
        opt.step()
        sched.step()
        final_loss = float(loss.item())

    pol.eval()
    for p in pol.parameters():
        p.requires_grad_(False)

    pol_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = pol_path.with_name(f".{pol_path.name}.{os.getpid()}.tmp")
    torch.save(
        {
            "schema_version": "node023_dit_cfm_warmstart_v1",
            "base_prod_ckpt_path": str(prod_ckpt_path),
            "base_prod_ckpt_sha256": prod_sha,
            "train_embodiments": train_embs,
            "seed": int(seed),
            "final_cfm_loss": final_loss,
            "policy_state_dict": {k: v.detach().cpu() for k, v in pol.state_dict().items()},
        },
        tmp_p,
    )
    os.replace(tmp_p, pol_path)

    guider = ConfidenceGatedFlowGuidance(pol, wm, config=cfg)
    return guider, {
        "status": "finetuned_fresh",
        "policy_ckpt_path": str(pol_path),
        "policy_ckpt_sha256": _sha256_file(pol_path),
        "base_prod_ckpt_sha256": prod_sha,
        "frozen_a100_components": ["world_model_ucwm", "experience_store_npz", "proprio_encoder", "aerial_adapter", "arn"],
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "final_cfm_loss": round(final_loss, 6),
    }


# ---------------------------------------------------------------------------
# Strictly Arm-Blind, Zero-GT UGV Closed-Loop Controller
# ---------------------------------------------------------------------------

class _E2EArmBlindController:
    """Closed-loop UGV controller strictly blind to `causal_arm` and simulator ground truth.

    Consumes ONLY:
      - Robot proprioceptive pose/velocity `(x, y, z, vx, vy, yaw)`,
      - Live proprioceptive dynamics embedding `phi_hat` & `OnlineDriftDetector` state,
      - Wire-decoded `ReceiverTickOutput` (`decoded.z_phys`, `decoded.anchor_xyz`, `aoi_s`, `velocity_scale`).
    """

    def __init__(
        self,
        mu_raw: np.ndarray,
        retriever: CrossEmbodimentExperienceRetriever,
        guider: ConfidenceGatedFlowGuidance,
        goal_x: float,
        goal_y: float,
        nominal_vmax: float,
        control_dt: float = 0.05,
    ) -> None:
        self.mu_raw = np.asarray(mu_raw, dtype=np.float32).reshape(16)
        self.mu_norm = normalize_mu_16d(self.mu_raw)
        self.retriever = retriever
        self.guider = guider
        self.goal_x = float(goal_x)
        self.goal_y = float(goal_y)
        self.nominal_vmax = float(nominal_vmax)
        self._drift_latch_ticks = 0
        self._drift_confirm_streak = 0
        self._drift_confirm_target = max(1, int(round(1.2 / float(control_dt))))
        self._drift_latch_duration = max(1, int(round(3.0 / float(control_dt))))
        self._preferred_lane_y: float = float(goal_y)
        self._lane_commit_until_x: float = -1e9
        self._caution_intervals: List[Tuple[float, float]] = []

    def _eval_lanes_risk_batched(
        self,
        y: float,
        z: float,
        yaw: float,
        vx: float,
        vy: float,
        z_lanes: np.ndarray,
        phi_hat: np.ndarray,
        aoi_s: Optional[float],
        is_zeroed: bool,
    ) -> List[Tuple[float, float, float]]:
        n_reg = int(z_lanes.shape[0])
        if is_zeroed:
            return [(0.15, 0.0, 0.75) for _ in range(n_reg)]
        pfs: List[float] = []
        sus: List[float] = []
        valid_mask: List[bool] = []
        for idx in range(n_reg):
            z_l = np.asarray(z_lanes[idx], dtype=np.float32)
            if float(np.linalg.norm(z_l)) < 1e-6:
                pfs.append(0.15)
                sus.append(0.75)
                valid_mask.append(False)
            else:
                cand_act = np.array(
                    [self.nominal_vmax, 0.0, 0.20, 1.0 if float(self.mu_raw[12]) > 0.5 else 0.0],
                    dtype=np.float32,
                )
                risk_pred, _ = self.retriever.query_and_predict(
                    z_l, self.mu_raw, phi_hat, action_query=cand_act
                )
                pfs.append(float(np.clip(risk_pred.y_hat_phys[3], 0.0, 1.0)))
                su = float(compute_aoi_effective_sigma(float(risk_pred.sigma_unc), aoi_s=aoi_s, tau_grace=0.6, beta_aoi=0.22))
                sus.append(su)
                valid_mask.append(True)

        wm_fails = [0.0] * n_reg
        # Query batched frozen A100 UC-WM under nominal dynamics prior (phi=0) on uniform corridors
        # so full-width wet/drift zones (Trap 4: wm~0.999) remain detected continuously across the entire corridor
        max_gap = (max(pfs) - min(pfs)) if len(pfs) >= 2 else 0.0
        if all(valid_mask) and max_gap < 0.22 and any(su < 0.55 for su in sus):
            s0_b = torch.tensor(
                [[15.0 / 50.0, y / 10.0, z, 0.0, 0.0, yaw, max(vx, 1.0), vy, 0.0, 0.0, 0.0, 0.0]] * n_reg,
                dtype=torch.float32,
            )
            a_fast = torch.zeros(
                (n_reg, self.guider.policy.action_horizon, self.guider.policy.action_dim),
                dtype=torch.float32,
            )
            a_fast[:, :, 0] = self.nominal_vmax * 0.1
            a_fast[:, :, 3] = self.nominal_vmax
            a_fast[:, :, 5] = 0.80
            z_b = torch.from_numpy(np.asarray(z_lanes, dtype=np.float32))
            mu_b = torch.from_numpy(np.tile(self.mu_norm[None, :], (n_reg, 1)).astype(np.float32))
            phi_b = torch.zeros((n_reg, 32), dtype=torch.float32)
            with torch.no_grad():
                wm_out = self.guider.world_model.rollout(s0_b, a_fast, z_b, mu_b, phi_b)
                wm_means = wm_out["pred_fail_risk"].mean(dim=1).detach().cpu().numpy()
            wm_fails = [float(np.clip(v, 0.0, 1.0)) for v in wm_means]
        return [(pfs[i], wm_fails[i], sus[i]) for i in range(n_reg)]

    def act(
        self,
        x: float,
        y: float,
        z: float,
        vx: float,
        vy: float,
        yaw: float,
        phi_hat: np.ndarray,
        drift_detected: bool,
        drift_prob: float,
        rx_out: ReceiverTickOutput,
        *,
        matched_input_mode: bool = False,
        precomputed_lane_risks: Optional[Sequence[Tuple[float, float, float]]] = None,
    ) -> Tuple[float, float, float, float, float, float]:
        """Compute `(v_cmd, yaw_rate_cmd, ugv_ctrl_hz, pred_fail_sel, sigma_eff_sel, lambda_gate)`."""
        t0 = time.perf_counter()

        if drift_detected and abs(yaw) < 0.25:
            self._drift_confirm_streak += 1
        else:
            self._drift_confirm_streak = 0
        if self._drift_confirm_streak >= self._drift_confirm_target:
            self._drift_latch_ticks = self._drift_latch_duration
        elif self._drift_latch_ticks > 0:
            self._drift_latch_ticks -= 1
        eff_drift_prob = 0.85 if self._drift_latch_ticks > 0 else 0.0

        dec = rx_out.decoded
        n_reg = int(dec.z_phys.shape[0])
        risk_tuples = precomputed_lane_risks
        if risk_tuples is None:
            risk_tuples = self._eval_lanes_risk_batched(
                y=y,
                z=z,
                yaw=yaw,
                vx=vx,
                vy=vy,
                z_lanes=dec.z_phys,
                phi_hat=phi_hat,
                aoi_s=rx_out.aoi_s,
                is_zeroed=dec.is_zeroed,
            )
        lane_evals: List[Tuple[float, float, float, float, float, np.ndarray]] = []
        for idx in range(n_reg):
            z_l = np.asarray(dec.z_phys[idx], dtype=np.float32)
            anc = np.asarray(dec.anchor_xyz[idx], dtype=np.float32)
            pf, wm_f, su = risk_tuples[idx]
            lane_evals.append((pf, wm_f, su, float(anc[0]), float(anc[1]), z_l))

        # Dynamically match nominal goal lane vs alternate lane strictly by received anchor Y
        goal_lane_idx = int(np.argmin([abs(ev[4] - self.goal_y) for ev in lane_evals]))
        alt_lane_idx = 1 - goal_lane_idx if len(lane_evals) > 1 else goal_lane_idx
        pf_goal, wm_goal, su_goal, ax_goal, _ay_goal, _z_goal = lane_evals[goal_lane_idx]
        pf_alt, wm_alt, su_alt, _ax_alt, ay_alt, _z_alt = lane_evals[alt_lane_idx]

        # Dynamic risk-minimizing lane selection + UC-WM full-width caution (ZERO hardcoded escape side!)
        confident_goal = su_goal < 0.55
        confident_alt = su_alt < 0.55
        if confident_goal and pf_goal >= 0.42 and confident_alt and (pf_alt < 0.42) and (pf_alt + 0.15 < pf_goal):
            self._preferred_lane_y = ay_alt
            self._lane_commit_until_x = max(self._lane_commit_until_x, ax_goal + 6.0)
        elif confident_goal and (
            wm_goal >= 0.90
            and confident_alt
            and wm_alt >= 0.90
            and abs(pf_goal - pf_alt) < 0.22
        ):
            # Full-width high-speed UC-WM caution corridor: brake 6.0 m ahead, hold 6.5 m past last full-crop detection,
            # and merge nearby detections (<= 12 m) so packet drops or noisy ticks never open a mid-corridor gap
            lo_new, hi_new = ax_goal - 6.0, ax_goal + 6.5
            if self._caution_intervals and lo_new <= self._caution_intervals[-1][1] + 12.0:
                prev_lo, prev_hi = self._caution_intervals[-1]
                self._caution_intervals[-1] = (min(prev_lo, lo_new), max(prev_hi, hi_new))
            else:
                self._caution_intervals.append((lo_new, hi_new))

        avoid_active = x < self._lane_commit_until_x
        if avoid_active:
            active_target_y = self._preferred_lane_y
            chosen_idx = int(np.argmin([abs(ev[4] - active_target_y) for ev in lane_evals]))
            pred_fail_sel, _wm_sel, sigma_unc_sel, _, _, z_sel = lane_evals[chosen_idx]
        else:
            active_target_y = self.goal_y
            pred_fail_sel, _wm_sel, sigma_unc_sel, _, _, z_sel = lane_evals[goal_lane_idx]

        lane_shift = abs(active_target_y - y) > 2.0
        in_caution_zone = any(lo <= x <= hi for (lo, hi) in self._caution_intervals)
        cautious_speed = (eff_drift_prob >= 0.50) or in_caution_zone

        # Only engage UC-WM risk-braking flow guidance when actively maneuvering/braking for a genuine hazard
        if cautious_speed:
            r_guide = max(pred_fail_sel, 0.70)
        elif lane_shift:
            r_guide = max(pf_goal, pred_fail_sel)
        elif pred_fail_sel >= 0.38:
            r_guide = pred_fail_sel
        else:
            r_guide = 0.0

        if matched_input_mode:
            z = vx = vy = 0.0
            z_sel = np.zeros_like(z_sel)
            phi_hat = np.zeros_like(phi_hat)

        s0_t = torch.tensor(
            [[(self.goal_x - x) / 50.0, y / 10.0, z, 0.0, 0.0, yaw, vx, vy, 0.0, 0.0, 0.0, 0.0]],
            dtype=torch.float32,
        )
        obs_t = torch.zeros((1, 64), dtype=torch.float32)
        obs_t[0, 0] = float(np.clip((self.goal_x - x) / 40.0, -1.0, 2.5))
        obs_t[0, 1] = float(np.clip((active_target_y - y) / 8.0, -1.0, 1.0))
        obs_t[0, 2] = yaw / math.pi
        obs_t[0, 3] = pred_fail_sel
        obs_t[0, 4] = sigma_unc_sel
        obs_t[0, 5] = eff_drift_prob
        obs_t[0, 6] = float(np.clip(abs(active_target_y - y) / 8.0, 0.0, 1.0))
        obs_t[0, 7] = self.nominal_vmax / 2.5
        obs_t[0, 8] = 1.0 if lane_shift else 0.0
        obs_t[0, 9] = 3.0 if cautious_speed else 0.0

        z_t = torch.from_numpy(z_sel.astype(np.float32)).unsqueeze(0)
        # Bound morphology vector to training-envelope range for DiT-CFM while preserving true mu_raw/mu_norm in retriever & UC-WM
        mu_t = torch.from_numpy(np.clip(self.mu_norm, 0.0, 1.25).astype(np.float32)).unsqueeze(0)
        phi_t = torch.from_numpy(phi_hat.astype(np.float32)).unsqueeze(0)
        a_init = torch.zeros((1, self.guider.policy.action_horizon, self.guider.policy.action_dim), dtype=torch.float32)

        res = self.guider.sample_guided(
            state_0=s0_t,
            obs_emb=obs_t,
            z_phys_far=z_t,
            mu_b=mu_t,
            phi_hat=phi_t,
            sigma_unc=torch.tensor([sigma_unc_sel], dtype=torch.float32),
            r_policy=torch.tensor([r_guide], dtype=torch.float32),
            retrieved_prior_risk=torch.tensor([r_guide], dtype=torch.float32),
            ode_steps=4,
            a_init=a_init,
        )
        v_cmd, w_cmd = decode_action_chunk_to_command(
            res.actions[0].detach().cpu().numpy(),
            current_yaw=yaw,
            nominal_vmax=self.nominal_vmax,
            horizon_slice=4,
        )
        # Apply wire-header-only AoI velocity attenuation when link experiences non-zero staleness
        if (not dec.is_zeroed) and rx_out.aoi_s is not None:
            v_scale = compute_aoi_velocity_scale(rx_out.aoi_s, tau_grace=0.6)
            v_cmd = float(np.clip(v_cmd * v_scale, 0.25, self.nominal_vmax))

        # Full UGV control loop latency = receiver wire decode + retrieval + DiT-CFM + UC-WM guidance
        total_ctrl_ms = float(rx_out.control_step_ms) + (time.perf_counter() - t0) * 1000.0
        ugv_ctrl_hz = 1000.0 / max(total_ctrl_ms, 1e-3)
        lam_val = float(res.lambda_gate[0].item())
        return v_cmd, w_cmd, ugv_ctrl_hz, pred_fail_sel, sigma_unc_sel, lam_val


# ---------------------------------------------------------------------------
# Single Closed-Loop E2E Episode Runner (Real 200 Hz MuJoCo + Real CLIP + PQ)
# ---------------------------------------------------------------------------

def _clamp_anchors_to_site_fov(anchors_xyz: np.ndarray) -> np.ndarray:
    out = np.asarray(anchors_xyz, dtype=np.float32).copy()
    out[:, 0] = np.clip(out[:, 0], SITE_FOV_X_BOUNDS[0], SITE_FOV_X_BOUNDS[1])
    out[:, 1] = np.clip(out[:, 1], SITE_FOV_Y_BOUNDS[0], SITE_FOV_Y_BOUNDS[1])
    return out


def run_e2e_episode(
    env: CrossUmweltMuJoCoEnv,
    scene: UniversalSceneSpec,
    bridge: LiveVisionPQBridge,
    stack: Phase2LoadedStack,
    guider: ConfidenceGatedFlowGuidance,
    embodiment_id: str,
    causal_arm: str,
    griffin_cfg: GriffinPerturbationConfig,
    seed: int,
    drift_enabled: bool = True,
    vision_hz: float = 12.0,
    tx_hz: float = 5.0,
    control_dt: float = 0.05,
    custom_store: Optional[Any] = None,
    allow_episodic_writes: bool = True,
    record_successful_contacts: bool = False,
) -> Dict[str, Any]:
    """Run one complete 88 m 200 Hz MuJoCo + Chrono 10.0.0 SCM episode through real CLIP + PQ wire + Phase 2 stack."""
    if causal_arm not in FIVE_ARM_CAUSAL_PROTOCOL:
        raise ValueError(f"Unknown causal_arm {causal_arm!r}")

    obs_seed = _stable_seed(seed, embodiment_id, griffin_cfg.condition_id, "obs")
    comm_seed = _stable_seed(seed, embodiment_id, griffin_cfg.condition_id, "comm")
    rng_obs = np.random.default_rng(obs_seed)
    torch.manual_seed(obs_seed)

    mu_raw = load_embodiment_mu_16d(embodiment_id, cohort_yaml=DEFAULT_COHORT_YAML)
    base_mass_kg = float(mu_raw[0])
    is_quad = float(mu_raw[12]) > 0.5
    nominal_vmax = min(2.2, max(1.3, float(mu_raw[7]) * 0.65))

    env.reset()
    env.data.qpos[0] = 0.0
    env.data.qpos[1] = 3.5
    mujoco.mj_forward(env.model, env.data)

    assert stack.experience_store is not None or custom_store is not None
    ep_store = (
        custom_store
        if custom_store is not None
        else base_bench._clone_store_with_empty_episodic(stack.experience_store)
    )
    hist_buf = ProprioHistoryBuffer(window_steps=200, sample_hz=100.0)
    conditioner = DualScaleEmbodimentConditioner(mu_raw, encoder=stack.proprio_encoder, normalize_mu=True)
    drift_detector = OnlineDriftDetector(latent_dim=32, warmup_steps=20, z_threshold=6.0, ema_alpha=0.05)
    retriever = CrossEmbodimentExperienceRetriever(store=ep_store, k_long_term=8, k_episodic=4)

    # Identical Griffin spatial perturbations + GilbertElliottChannelBuffer(l_burst=1 iid_control) for exact AoI/wire accounting
    griffin = GriffinPerturbationWrapper(griffin_cfg)
    ge_cfg = GilbertElliottConfig(
        l_burst=1,
        target_loss_rate=float(griffin_cfg.packet_drop_rate),
        comm_latency_ms=float(griffin_cfg.comm_latency_ms),
        buffer_capacity=256,
        seed=int(comm_seed),
        condition_id=griffin_cfg.condition_id,
    )
    channel = GilbertElliottChannelBuffer(ge_cfg)
    bridge.reset_channel_state(channel)

    driver = base_bench._MuJoCoActuatorDriver(env, mu_raw)
    goal_x = base_bench._compute_corridor_goal_x(scene)
    goal_y = 3.5

    sim_dt = float(env.model.opt.timestep)
    effective_control_dt = max(1, int(round(float(control_dt) / sim_dt))) * sim_dt
    vision_period_s = 1.0 / float(vision_hz)
    tx_period_s = 1.0 / float(tx_hz)

    controller = _E2EArmBlindController(
        mu_raw=mu_raw,
        retriever=retriever,
        guider=guider,
        goal_x=goal_x,
        goal_y=goal_y,
        nominal_vmax=nominal_vmax,
        control_dt=effective_control_dt,
    )

    total_dist = 0.0
    auto_dist = 0.0
    interventions = 0
    catastrophic = False
    natural_dynamics_failure = False
    safety_constraint_violation = False
    ep_natural_reasons: List[str] = []
    ep_safety_reasons: List[str] = []
    stall_s = 0.0
    in_catastrophic_contact = False
    energy_mp = 0.0
    peak_slip = 0.0
    peak_mz = 0.0
    telemetry_peak_slip = 0.0
    telemetry_peak_mz = 0.0
    drift_detected_tick: Optional[int] = None
    ugv_hz_samples: List[float] = []
    lambda_samples: List[float] = []
    ep_return = 0.0
    # Spatially-indexed FIFO of already-received wire-decoded aerial patches so episodic contact writes
    # strictly pair contact telemetry at `(cur_x, cur_y)` with the matching patch (never 10.5 m lookahead!)
    rx_patch_history: List[Tuple[float, float, np.ndarray]] = []

    prev_pos = env.data.xpos[env.base_body_id].copy()
    t_ep_start = time.perf_counter()

    next_vision_t = next_tx_t = next_ctrl_t = 0.0
    control_ticks = vision_captures = tx_slots = 0
    latest_encoded_pkt = None
    v_cmd = w_cmd = 0.0
    sim_t = float(env.data.time)
    while sim_t < base_bench.EPISODE_SIM_HORIZON_S - 1e-9:
        pos = env.data.xpos[env.base_body_id]
        x, y, z = float(pos[0]), float(pos[1]), float(pos[2])

        if sim_t + 1e-9 >= next_vision_t:
            # Dual-lane lookahead anchors (`y = -3.5 m` and `y = +3.5 m`) on fixed nominal ground plane `z = 0.0`
            # (zero read of privileged `scene.trap_zones` elevation!), Griffin-perturbed BEFORE vision lookup
            look_x = min(x + 10.5, SITE_FOV_X_BOUNDS[1] - 0.5)
            raw_anchors = np.array(
                [[look_x, ly, 0.0] for ly in base_bench.CANDIDATE_LANE_YS],
                dtype=np.float32,
            )
            uav_alt_m = griffin.sample_altitude_m()
            noisy_anchors = _clamp_anchors_to_site_fov(griffin.perturb_anchors(raw_anchors, robot_origin_xy=(x, y)))

            # Pure geometric opposite-lane anchors for Arm 3 counterfactual swap (ZERO GT physics attribute reads!)
            opp_anchors = noisy_anchors.copy()
            opp_anchors[:, 1] = -opp_anchors[:, 1]
            opp_anchors = _clamp_anchors_to_site_fov(opp_anchors)

            latest_encoded_pkt = bridge.encode_sender_packet(
                causal_arm=causal_arm,
                noisy_anchors_xyz=noisy_anchors,
                sent_timestamp_s=sim_t,
                uav_altitude_m=float(uav_alt_m),
                opposite_anchors_xyz=opp_anchors,
                rng_obs=rng_obs,
            )
            vision_captures += 1
            next_vision_t += vision_period_s

        if sim_t + 1e-9 >= next_tx_t:
            if latest_encoded_pkt is None:
                channel.advance_markov_slot(sim_t)
            else:
                channel.send(sim_t, latest_encoded_pkt, wire_bytes=latest_encoded_pkt.wire_bytes)
            tx_slots += 1
            next_tx_t += tx_period_s

        control_due = sim_t + 1e-9 >= next_ctrl_t
        if control_due:
            _, _, yaw = base_bench._quat_to_rpy(env.data.qpos[3:7])
            vx, vy = float(env.data.qvel[0]), float(env.data.qvel[1])
            t_ctrl_start = time.perf_counter()
            _, phi_hat = conditioner.build_condition_vector(hist_buf.get_window())
            drift_state = drift_detector.update(phi_hat)
            if drift_state.drift_detected and drift_detected_tick is None:
                drift_detected_tick = control_ticks

            rx_out = bridge._receive_and_decode(
                channel=channel,
                sim_t=sim_t,
                num_regions=len(base_bench.CANDIDATE_LANE_YS),
            )
            v_cmd, w_cmd, _act_hz, _pf, _su, lam_v = controller.act(
                x=x,
                y=y,
                z=z,
                vx=vx,
                vy=vy,
                yaw=yaw,
                phi_hat=phi_hat,
                drift_detected=drift_state.drift_detected,
                drift_prob=drift_state.drift_prob,
                rx_out=rx_out,
            )
            ugv_hz = 1000.0 / max((time.perf_counter() - t_ctrl_start) * 1000.0, 1e-3)
            ugv_hz_samples.append(ugv_hz)
            lambda_samples.append(lam_v)

            control_ticks += 1
            next_ctrl_t += effective_control_dt

        next_event_t = min(next_vision_t, next_tx_t, next_ctrl_t, base_bench.EPISODE_SIM_HORIZON_S)
        substeps = max(1, int(round((next_event_t - sim_t) / sim_dt)))
        # Step real 200 Hz MuJoCo + Chrono 10.0.0 SCM physics using the exact Astra-PASS scorer
        step_res = base_bench._step_mujoco_tick(
            env=env,
            scene=scene,
            driver=driver,
            v_cmd=v_cmd,
            w_cmd=w_cmd,
            substeps_per_tick=substeps,
            drift_enabled=drift_enabled,
            is_quad=is_quad,
            base_mass_kg=base_mass_kg,
            hist_buf=hist_buf,
        )

        new_pos = env.data.xpos[env.base_body_id].copy()
        step_dist = float(math.hypot(float(new_pos[0] - prev_pos[0]), float(new_pos[1] - prev_pos[1])))
        step_dx = float(new_pos[0] - prev_pos[0])
        prev_pos = new_pos

        total_dist += step_dist
        energy_mp += float(step_res["tick_power_j"]) / max(1.0, base_mass_kg)
        peak_slip = max(peak_slip, float(step_res["score_slip"]))
        peak_mz = max(peak_mz, float(step_res["score_mz"]))
        telemetry_peak_slip = max(telemetry_peak_slip, float(step_res["obs_slip"]))
        telemetry_peak_mz = max(telemetry_peak_mz, float(step_res["obs_mz"]))
        if bool(step_res.get("step_natural_dynamics_failure", False)):
            natural_dynamics_failure = True
            for r in step_res.get("natural_failure_reasons", ()):
                if r not in ep_natural_reasons:
                    ep_natural_reasons.append(r)
        if bool(step_res.get("step_safety_constraint_violation", False)):
            safety_constraint_violation = True
            for r in step_res.get("safety_violation_reasons", ()):
                if r not in ep_safety_reasons:
                    ep_safety_reasons.append(r)
        stall_s = base_bench._update_stall_duration(
            stall_s, float(env.data.time) - sim_t, step_dist, v_cmd
        )
        if stall_s >= 2.0:
            natural_dynamics_failure = True
            if "sustained_immobilization" not in ep_natural_reasons:
                ep_natural_reasons.append("sustained_immobilization")

        step_cat = bool(step_res["step_catastrophic"])
        if step_cat:
            if not in_catastrophic_contact:
                interventions += 1
            in_catastrophic_contact = True
            catastrophic = True
        else:
            in_catastrophic_contact = False
            auto_dist += step_dist

        ep_return += step_dx - 2.0 * float(step_res["score_slip"]) - (10.0 if step_cat else 0.0)

        # Record freshly received wire-decoded patches for spatially aligned episodic writes upon contact
        if control_due and rx_out.is_fresh:
            for idx_p in range(rx_out.decoded.z_phys.shape[0]):
                zp = rx_out.decoded.z_phys[idx_p]
                if float(np.linalg.norm(zp)) > 1e-6:
                    rx_patch_history.append(
                        (
                            float(rx_out.decoded.anchor_xyz[idx_p, 0]),
                            float(rx_out.decoded.anchor_xyz[idx_p, 1]),
                            zp.copy(),
                        )
                    )
            if len(rx_patch_history) > 256:
                del rx_patch_history[: len(rx_patch_history) - 256]

        # Strictly observable, spatially aligned episodic write using wire-decoded latent at `(cur_x, cur_y)` (zero GT leakage!)
        if control_due and rx_patch_history:
            cur_x_post, cur_y_post = float(new_pos[0]), float(new_pos[1])
            best_d = 1e9
            z_contact: Optional[np.ndarray] = None
            for ax_p, ay_p, zp in rx_patch_history:
                d_p = math.hypot(ax_p - cur_x_post, ay_p - cur_y_post)
                if d_p < best_d:
                    best_d = d_p
                    z_contact = zp
            if z_contact is not None and best_d <= 2.0 and sim_t > 2.0:
                act_v_post = math.hypot(float(env.data.qvel[0]), float(env.data.qvel[1]))
                stall_r = float(np.clip(1.0 - act_v_post / max(v_cmd, 0.25), 0.0, 1.0))
                if is_quad:
                    # Quadruped swing-foot air speed inflates raw slip_ratio (~0.95) & footfall mz (~20 m/s^2);
                    # use proprioceptive forward-progress stall ratio (identical to Astra-PASS #329/#361)
                    obs_slip_eff = stall_r
                    obs_fail_proxy = 1.0 if (stall_r > 0.78 and v_cmd > 0.50) else 0.0
                else:
                    obs_slip_eff = float(step_res["obs_slip"])
                    # Require true bog-down/traction loss (not ramp-exit suspension bounce) before writing fail=1.0
                    obs_fail_proxy = 1.0 if (obs_slip_eff > 0.85 and stall_r > 0.65 and v_cmd > 0.50) else 0.0
                if record_successful_contacts and (step_res["step_natural_dynamics_failure"] or stall_s >= 2.0):
                    obs_fail_proxy = 1.0
                if allow_episodic_writes and (record_successful_contacts or obs_fail_proxy > 0.5):
                    y_obs = np.array(
                        [
                            obs_slip_eff,
                            float(step_res["obs_mz"]),
                            float(step_res["tick_power_j"]) / max(1.0, base_mass_kg),
                            obs_fail_proxy,
                        ],
                        dtype=np.float32,
                    )
                    ep_store.add_episodic(
                        z_contact,
                        mu_raw,
                        phi_hat,
                        y_obs,
                        action_summary=np.array(
                            [float(v_cmd), float(w_cmd), float(effective_control_dt), 1.0 if is_quad else 0.0],
                            dtype=np.float32,
                        ),
                    )

        sim_t = float(env.data.time)
        if catastrophic or float(new_pos[0]) >= goal_x:
            break

    final_x = float(env.data.xpos[env.base_body_id][0])
    success = (not catastrophic) and (final_x >= goal_x)
    progress_pct = float(np.clip(100.0 * final_x / max(goal_x, 1e-6), 0.0, 100.0))
    sim_elapsed = max(float(env.data.time), sim_dt)
    ch_stats = channel.stats()
    tx_bytes = int(ch_stats["tx_wire_bytes_total"])
    rx_fresh_bytes = int(ch_stats["rx_fresh_wire_bytes_total"])
    tx_kbps = (tx_bytes * 8.0) / (sim_elapsed * 1000.0)
    rx_kbps = (rx_fresh_bytes * 8.0) / (sim_elapsed * 1000.0)
    mdbi = auto_dist / max(1, interventions) if interventions > 0 else total_dist

    return {
        "seed": int(seed),
        "embodiment_id": embodiment_id,
        "condition_id": griffin_cfg.condition_id,
        "causal_arm": causal_arm,
        "codec_mode": bridge.codec.codec_mode,
        "success": bool(success),
        "catastrophic": bool(catastrophic),
        "natural_dynamics_failure": bool(natural_dynamics_failure),
        "natural_failure_reasons": ep_natural_reasons,
        "timed_out": bool(not success and not catastrophic and sim_elapsed >= base_bench.EPISODE_SIM_HORIZON_S - 1e-3),
        "safety_constraint_violation": bool(safety_constraint_violation),
        "safety_rule_terminated": bool(catastrophic and safety_constraint_violation),
        "safety_violation_reasons": ep_safety_reasons,
        "progress_pct": round(progress_pct, 2),
        "final_x_m": round(final_x, 3),
        "total_distance_m": round(total_dist, 3),
        "control_ticks": control_ticks,
        "vision_captures": vision_captures,
        "tx_slots": tx_slots,
        "effective_control_hz_sim": round(control_ticks / sim_elapsed, 2),
        "effective_vision_hz_sim": round(vision_captures / sim_elapsed, 2),
        "effective_tx_hz_sim": round(tx_slots / sim_elapsed, 2),
        "sim_time_s": round(sim_elapsed, 3),
        "wall_time_s": round(time.perf_counter() - t_ep_start, 3),
        "mdbi_m": round(mdbi, 3),
        "energy_mp": round(energy_mp, 3),
        "peak_slip": round(peak_slip, 4),
        "peak_mz": round(peak_mz, 4),
        "telemetry_peak_slip": round(telemetry_peak_slip, 4),
        "telemetry_peak_mz": round(telemetry_peak_mz, 4),
        "episode_return": round(ep_return, 3),
        "drift_detected": drift_detected_tick is not None,
        "median_ugv_control_hz": round(float(statistics.median(ugv_hz_samples)) if ugv_hz_samples else 0.0, 2),
        "p05_ugv_control_hz": round(float(np.percentile(ugv_hz_samples, 5)) if ugv_hz_samples else 0.0, 2),
        "mean_lambda_gate": round(float(np.mean(lambda_samples)) if lambda_samples else 0.0, 4),
        "tx_wire_bytes_total": tx_bytes,
        "rx_fresh_wire_bytes_total": rx_fresh_bytes,
        "tx_kbps": round(tx_kbps, 4),
        "rx_fresh_kbps": round(rx_kbps, 4),
        "empirical_drop_rate": round(float(ch_stats["empirical_drop_rate"]), 4),
        "p50_aoi_s": None if ch_stats["p50_aoi_s"] is None else round(float(ch_stats["p50_aoi_s"]), 4),
        "p95_aoi_s": None if ch_stats["p95_aoi_s"] is None else round(float(ch_stats["p95_aoi_s"]), 4),
        "max_aoi_s": None if ch_stats["max_aoi_s"] is None else round(float(ch_stats["max_aoi_s"]), 4),
    }


# ---------------------------------------------------------------------------
# Real Live AsyncVisionPQWorker Concurrency & >= 20 Hz Control Rate Proof
# ---------------------------------------------------------------------------

def run_async_worker_concurrency_benchmark(
    bridge: LiveVisionPQBridge,
    stack: Phase2LoadedStack,
    guider: ConfidenceGatedFlowGuidance,
    num_control_ticks: int = 80,
    seed: int = 0,
) -> Dict[str, Any]:
    """Run real threaded `AsyncVisionPQWorker` alongside full UGV control ticks (decode + retrieval + DiT-CFM + UC-WM)."""
    mu_raw = load_embodiment_mu_16d("sc2i_agv_4wd4ws", cohort_yaml=DEFAULT_COHORT_YAML)
    assert stack.experience_store is not None
    retriever = CrossEmbodimentExperienceRetriever(store=stack.experience_store, k_long_term=8, k_episodic=4)
    controller = _E2EArmBlindController(
        mu_raw=mu_raw,
        retriever=retriever,
        guider=guider,
        goal_x=88.0,
        goal_y=3.5,
        nominal_vmax=1.5,
    )
    ge_cfg = GilbertElliottConfig(
        l_burst=1,
        target_loss_rate=0.0,
        comm_latency_ms=100.0,
        buffer_capacity=256,
        seed=int(seed),
        condition_id="async_bench",
    )
    channel = GilbertElliottChannelBuffer(ge_cfg)
    bridge.reset_channel_state(channel)

    worker = AsyncVisionPQWorker(
        bridge=bridge,
        channel=channel,
        causal_arm=FIVE_ARM_CAUSAL_PROTOCOL[1],
        target_vision_hz=12.0,
        tx_hz=5.0,
        seed=seed,
    )
    hist_buf = ProprioHistoryBuffer(window_steps=200, sample_hz=200.0)
    conditioner = DualScaleEmbodimentConditioner(mu_raw, encoder=stack.proprio_encoder, normalize_mu=True)
    drift_detector = OnlineDriftDetector(latent_dim=32, warmup_steps=20, z_threshold=6.0, ema_alpha=0.05)
    ctrl_hz_samples: List[float] = []
    worker.start()
    try:
        # Submit initial pose and wait briefly so at least 1 real CLIP+PQ frame is encoded before control ticks start
        init_anc = np.array([[12.0, -3.5, 0.0], [12.0, 3.5, 0.0]], dtype=np.float32)
        worker.submit_pose(sim_t=0.0, noisy_anchors_xyz=init_anc, uav_altitude_m=35.0)
        t_wait = time.perf_counter()
        while worker.frames_encoded < 1 and (time.perf_counter() - t_wait) < 5.0:
            time.sleep(0.01)

        t_loop_start = time.perf_counter()
        for k in range(num_control_ticks):
            sim_t = 0.05 * (k + 1)  # 20 Hz simulated control timeline
            x = min(75.0, 2.0 + 0.08 * k)
            anc = np.array([[x + 10.0, -3.5, 0.0], [x + 10.0, 3.5, 0.0]], dtype=np.float32)
            worker.submit_pose(sim_t=sim_t, noisy_anchors_xyz=anc, uav_altitude_m=35.0)
            t_ctrl_start = time.perf_counter()
            for sample in range(10):
                sample_t = sim_t - (9 - sample) / 200.0
                variation = math.sin(2.0 * math.pi * 3.0 * sample_t)
                hist_buf.push(
                    vel_err=0.15 + 0.05 * variation,
                    wheel_slip=0.10 + 0.03 * variation,
                    imu_z_accel=9.81 + 0.35 * math.sin(2.0 * math.pi * 17.0 * sample_t),
                    gyro_roughness=0.06 + 0.02 * variation,
                    battery_power_w=120.0 + 15.0 * variation,
                )
            _, phi_hat = conditioner.build_condition_vector(hist_buf.get_window())
            drift_state = drift_detector.update(phi_hat)
            rx_out = worker.step_control_tick(sim_t=sim_t, num_regions=2, uav_altitude_m=35.0)
            controller.act(
                x=x,
                y=3.5,
                z=0.35,
                vx=1.2,
                vy=0.0,
                yaw=0.0,
                phi_hat=phi_hat,
                drift_detected=drift_state.drift_detected,
                drift_prob=drift_state.drift_prob,
                rx_out=rx_out,
            )
            ctrl_hz_samples.append(1000.0 / max((time.perf_counter() - t_ctrl_start) * 1000.0, 1e-3))
        loop_wall_s = time.perf_counter() - t_loop_start
    finally:
        worker.stop(timeout_s=5.0)

    median_hz = float(statistics.median(ctrl_hz_samples))
    mean_wall_hz = float(num_control_ticks / max(loop_wall_s, 1e-6))
    return {
        "codec_mode": bridge.codec.codec_mode,
        "num_control_ticks": int(num_control_ticks),
        "async_vision_frames_encoded": int(worker.frames_encoded),
        "median_async_vision_ms": round(
            float(statistics.median(worker.vision_latencies_ms)) if worker.vision_latencies_ms else 0.0, 2
        ),
        "median_ugv_control_hz": round(median_hz, 2),
        "p05_ugv_control_hz": round(float(np.percentile(ctrl_hz_samples, 5)), 2),
        "sustained_wall_control_hz": round(mean_wall_hz, 2),
        "passes_20hz_gate": bool(median_hz >= 20.0 and mean_wall_hz >= 20.0),
    }


# ---------------------------------------------------------------------------
# Statistical Aggregator (`ddof=1` + 10,000-Resample 95% Bootstrap CI + p-value)
# ---------------------------------------------------------------------------

def _mean_std_ddof1(vals: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    n = int(arr.size)
    mean_v = float(np.mean(arr)) if n > 0 else 0.0
    std_v = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    return {"mean": round(mean_v, 4), "std": round(std_v, 4), "n": n}


def _bootstrap_ci_95(
    vals: Sequence[float],
    n_resamples: int = 10_000,
    seed: int = 2025,
) -> Dict[str, float]:
    """10,000-resample non-parametric percentile 95% bootstrap CI."""
    arr = np.asarray(vals, dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return {"mean": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0, "ci95_width": 0.0, "n": 0}
    if n == 1:
        v = float(arr[0])
        return {"mean": round(v, 4), "ci95_lo": round(v, 4), "ci95_hi": round(v, 4), "ci95_width": 0.0, "n": 1}
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_resamples), n))
    boot_means = np.mean(arr[idx], axis=1)
    lo = float(np.percentile(boot_means, 2.5))
    hi = float(np.percentile(boot_means, 97.5))
    return {
        "mean": round(float(np.mean(arr)), 4),
        "ci95_lo": round(lo, 4),
        "ci95_hi": round(hi, 4),
        "ci95_width": round(hi - lo, 4),
        "n": n,
    }


def _wilson_ci_95_pct(k: int, n: int, z: float = 1.959963984540054) -> Dict[str, float]:
    """Wilson score 95% confidence interval (in %) for binomial k/n (avoids degenerate 0-width at 100%)."""
    if n <= 0:
        return {"k": 0, "n": 0, "rate_pct": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0, "ci95_width": 0.0}
    kk = max(0, min(int(k), int(n)))
    nn = float(n)
    p = kk / nn
    z2 = z * z
    denom = 1.0 + z2 / nn
    center = (p + z2 / (2.0 * nn)) / denom
    half = (z / denom) * math.sqrt(max(0.0, p * (1.0 - p) / nn + z2 / (4.0 * nn * nn)))
    lo = max(0.0, 100.0 * (center - half))
    hi = min(100.0, 100.0 * (center + half))
    return {
        "k": kk,
        "n": int(n),
        "rate_pct": round(100.0 * p, 4),
        "ci95_lo": round(lo, 4),
        "ci95_hi": round(hi, 4),
        "ci95_width": round(hi - lo, 4),
    }


def _clopper_pearson_ci_95_pct(k: int, n: int, alpha: float = 0.05) -> Dict[str, float]:
    """Exact Clopper-Pearson binomial 95% confidence interval (in %) for k/n."""
    if n <= 0:
        return {"k": 0, "n": 0, "rate_pct": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0, "ci95_width": 0.0}
    from scipy.stats import beta as scipy_beta

    kk = max(0, min(int(k), int(n)))
    if kk == 0:
        lo = 0.0
    else:
        lo = 100.0 * float(scipy_beta.ppf(alpha / 2.0, kk, n - kk + 1))
    if kk == n:
        hi = 100.0
    else:
        hi = 100.0 * float(scipy_beta.ppf(1.0 - alpha / 2.0, kk + 1, n - kk))
    return {
        "k": kk,
        "n": int(n),
        "rate_pct": round(100.0 * kk / float(n), 4),
        "ci95_lo": round(lo, 4),
        "ci95_hi": round(hi, 4),
        "ci95_width": round(hi - lo, 4),
    }


def _exact_paired_sign_flip_pvalue(diffs: Sequence[float]) -> float:
    """Exact two-sided paired sign-flip permutation p-value across `n` seeds (or 10,000 MC if n > 16)."""
    arr = np.asarray(diffs, dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return 1.0
    obs = abs(float(np.mean(arr)))
    if n <= 16:
        total = 1 << n
        ge = 0
        for mask in range(total):
            signs = np.array([1.0 if (mask & (1 << i)) else -1.0 for i in range(n)], dtype=np.float64)
            if abs(float(np.mean(arr * signs))) >= obs - 1e-12:
                ge += 1
        return round(float(ge) / float(total), 6)
    rng = np.random.default_rng(2025)
    signs = rng.choice([-1.0, 1.0], size=(10_000, n))
    perm = np.abs(np.mean(signs * arr[None, :], axis=1))
    return round(float(np.mean(perm >= obs - 1e-12)), 6)


def aggregate_seed_reports(
    seed_files: Sequence[Path],
    out_json: Path,
    out_md: Path,
) -> Dict[str, Any]:
    """Aggregate per-seed / per-shard E2E reports into the official 5-seed `node_023` + `node_025` report."""
    loaded_shards: List[Dict[str, Any]] = []
    shard_provenance: List[Dict[str, Any]] = []
    all_episodes: List[Dict[str, Any]] = []
    seen_ep_keys = set()

    aggregator_runner_sha = _sha256_file(Path(__file__).resolve())
    aggregator_bridge_sha = _sha256_file(PROJECT_ROOT / "u_physreuse" / "eval" / "live_vision_pq_bridge.py")
    aggregator_channel_sha = _sha256_file(PROJECT_ROOT / "u_physreuse" / "eval" / "gilbert_elliott_channel.py")
    shard_runner_shas: set[str] = set()
    shard_bridge_shas: set[str] = set()
    shard_channel_shas: set[str] = set()
    required_timing_fields = (
        "control_ticks",
        "vision_captures",
        "tx_slots",
        "effective_control_hz_sim",
        "effective_vision_hz_sim",
        "effective_tx_hz_sim",
    )

    for p in seed_files:
        rp = Path(p).resolve()
        data = json.loads(rp.read_text(encoding="utf-8"))
        prov = data.get("provenance") or {}
        for k, bucket in (
            ("runner_sha256", shard_runner_shas),
            ("bridge_sha256", shard_bridge_shas),
            ("channel_sha256", shard_channel_shas),
        ):
            val = prov.get(k)
            if not isinstance(val, str) or len(val) != 64 or not all(c in "0123456789abcdefABCDEF" for c in val):
                raise ValueError(f"Shard {rp.name} missing valid 64-hex {k}: {val!r}")
            bucket.add(val.lower())
        loaded_shards.append(data)
        shard_provenance.append({"path": str(rp), "sha256": _sha256_file(rp)})
        for ep in data.get("episodes", []):
            missing_tf = [k for k in required_timing_fields if k not in ep]
            if missing_tf:
                raise ValueError(f"Shard {rp.name} episode missing timing counters: {missing_tf}")
            key = (
                int(ep["seed"]),
                str(ep["embodiment_id"]),
                str(ep["condition_id"]),
                str(ep["causal_arm"]),
                str(ep["codec_mode"]),
            )
            if key in seen_ep_keys:
                raise ValueError(f"Duplicate episode detected across shards: {key}")
            seen_ep_keys.add(key)
            all_episodes.append(ep)

    if len(shard_runner_shas) != 1 or len(shard_bridge_shas) != 1 or len(shard_channel_shas) != 1:
        raise ValueError(
            f"Mixed-version shards detected: runner={sorted(shard_runner_shas)}, "
            f"bridge={sorted(shard_bridge_shas)}, channel={sorted(shard_channel_shas)}"
        )
    if next(iter(shard_channel_shas)) != aggregator_channel_sha:
        raise ValueError("Shard channel_sha256 does not match current gilbert_elliott_channel.py")

    if not all_episodes:
        raise ValueError("No episodes found across input seed files!")

    seeds = sorted({int(ep["seed"]) for ep in all_episodes})
    arm2_key = FIVE_ARM_CAUSAL_PROTOCOL[1]
    expected_ep_keys = {
        (s, emb, cond, arm, "pq8")
        for s in seeds
        for emb in EVAL_EMBODIMENTS
        for cond in CANONICAL_GRIFFIN_CONDITIONS
        for arm in FIVE_ARM_CAUSAL_PROTOCOL
    } | {
        (s, emb, cond, arm2_key, "pq16")
        for s in seeds
        for emb in EVAL_EMBODIMENTS
        for cond in CANONICAL_GRIFFIN_CONDITIONS
    }
    if seen_ep_keys != expected_ep_keys:
        missing = sorted(expected_ep_keys - seen_ep_keys)
        unexpected = sorted(seen_ep_keys - expected_ep_keys)
        raise ValueError(f"Incomplete episode set. Missing {missing}. Unexpected {unexpected}.")

    conditions = sorted({str(ep["condition_id"]) for ep in all_episodes})
    embodiments = sorted({str(ep["embodiment_id"]) for ep in all_episodes})

    # Partition primary 5-Arm PQ-8 episodes vs PQ-16 Arm-2 comparison episodes
    pq8_eps = [ep for ep in all_episodes if ep["codec_mode"] == "pq8"]
    pq16_eps = [ep for ep in all_episodes if ep["codec_mode"] == "pq16"]

    # Per-arm 5-seed summary (PQ-8 primary 5-Arm protocol)
    per_arm_summary: Dict[str, Any] = {}
    arm_seed_srs: Dict[str, Dict[int, float]] = {}
    for arm in FIVE_ARM_CAUSAL_PROTOCOL:
        arm_eps = [ep for ep in pq8_eps if ep["causal_arm"] == arm]
        if not arm_eps:
            continue
        seed_srs_by_id: Dict[int, float] = {}
        seed_cats: List[float] = []
        seed_mdbis: List[float] = []
        seed_engs: List[float] = []
        seed_hzs: List[float] = []
        seed_tx_kbps: List[float] = []
        seed_rx_kbps: List[float] = []
        for s in seeds:
            s_eps = [ep for ep in arm_eps if int(ep["seed"]) == s]
            if not s_eps:
                continue
            seed_srs_by_id[s] = 100.0 * sum(1 for e in s_eps if e["success"]) / len(s_eps)
            seed_cats.append(100.0 * sum(1 for e in s_eps if e["catastrophic"]) / len(s_eps))
            seed_mdbis.append(float(np.mean([e["mdbi_m"] for e in s_eps])))
            seed_engs.append(float(np.mean([e["energy_mp"] for e in s_eps])))
            seed_hzs.append(float(statistics.median([e["median_ugv_control_hz"] for e in s_eps])))
            seed_tx_kbps.append(float(np.mean([e["tx_kbps"] for e in s_eps])))
            seed_rx_kbps.append(float(np.mean([e["rx_fresh_kbps"] for e in s_eps])))
        arm_seed_srs[arm] = seed_srs_by_id
        seed_srs = list(seed_srs_by_id.values())
        n_succ_arm = sum(1 for e in arm_eps if e["success"])
        n_nat_fail = sum(1 for e in arm_eps if e.get("natural_dynamics_failure", False))
        n_safe_viol = sum(1 for e in arm_eps if e.get("safety_constraint_violation", False))
        per_arm_summary[arm] = {
            "num_episodes": len(arm_eps),
            "num_successes": int(n_succ_arm),
            "per_seed_sr_pct": [round(v, 2) for v in seed_srs],
            "sr_pct": _mean_std_ddof1(seed_srs),
            "sr_wilson_ci95_pct": _wilson_ci_95_pct(n_succ_arm, len(arm_eps)),
            "sr_clopper_pearson_ci95_pct": _clopper_pearson_ci_95_pct(n_succ_arm, len(arm_eps)),
            "sr_bootstrap_ci95_pct": _bootstrap_ci_95(seed_srs, n_resamples=10_000, seed=2025),
            "episode_level_sr_bootstrap_ci95_pct": _bootstrap_ci_95(
                [100.0 if e["success"] else 0.0 for e in arm_eps], n_resamples=10_000, seed=2026
            ),
            "catastrophic_pct": _mean_std_ddof1(seed_cats),
            "natural_dynamics_failure_pct": (
                round(100.0 * n_nat_fail / len(arm_eps), 2)
                if arm_eps and all(isinstance(e.get("natural_dynamics_failure"), bool) for e in arm_eps)
                else None
            ),
            "safety_constraint_violation_pct": (
                round(100.0 * n_safe_viol / len(arm_eps), 2)
                if arm_eps and all(isinstance(e.get("safety_constraint_violation"), bool) for e in arm_eps)
                else None
            ),
            "telemetry_peak_slip_mean": round(
                float(np.mean([e.get("telemetry_peak_slip", e["peak_slip"]) for e in arm_eps])), 4
            ),
            "telemetry_peak_mz_mean": round(
                float(np.mean([e.get("telemetry_peak_mz", e["peak_mz"]) for e in arm_eps])), 4
            ),
            "final_x_m_mean": round(float(np.mean([e["final_x_m"] for e in arm_eps])), 3),
            "episode_return_mean": round(float(np.mean([e["episode_return"] for e in arm_eps])), 3),
            "mdbi_m": _mean_std_ddof1(seed_mdbis),
            "energy_mp": _mean_std_ddof1(seed_engs),
            "median_ugv_control_hz": _mean_std_ddof1(seed_hzs),
            "tx_kbps": _mean_std_ddof1(seed_tx_kbps),
            "rx_fresh_kbps": _mean_std_ddof1(seed_rx_kbps),
        }

    # Causal contrast: Arm 2 (True Aligned PQ-8) - Arm 3 (Mismatched Counterfactual PQ-8)
    arm3_key = FIVE_ARM_CAUSAL_PROTOCOL[2]
    delta_causal_per_seed = [arm_seed_srs[arm2_key][s] - arm_seed_srs[arm3_key][s] for s in seeds]
    delta_causal_stats = _mean_std_ddof1(delta_causal_per_seed)
    delta_causal_boot = _bootstrap_ci_95(delta_causal_per_seed, n_resamples=10_000, seed=2027)
    delta_causal_pval = _exact_paired_sign_flip_pvalue(delta_causal_per_seed)

    # Paired episode-level Delta_causal bootstrap across all matched (seed, embodiment, condition) pairs
    arm2_by_key = {(e["seed"], e["embodiment_id"], e["condition_id"]): (100.0 if e["success"] else 0.0) for e in pq8_eps if e["causal_arm"] == arm2_key}
    arm3_by_key = {(e["seed"], e["embodiment_id"], e["condition_id"]): (100.0 if e["success"] else 0.0) for e in pq8_eps if e["causal_arm"] == arm3_key}
    paired_ep_deltas = [arm2_by_key[k] - arm3_by_key[k] for k in sorted(set(arm2_by_key) & set(arm3_by_key))]
    ep_delta_boot = _bootstrap_ci_95(paired_ep_deltas, n_resamples=10_000, seed=2028)

    # PQ-16 (`30 B/reg`) Arm 2 summary
    pq16_arm2_summary: Optional[Dict[str, Any]] = None
    if pq16_eps:
        p16_arm2 = [ep for ep in pq16_eps if ep["causal_arm"] == arm2_key]
        if p16_arm2:
            p16_seed_srs = []
            p16_tx_kbps = []
            p16_hz = []
            for s in seeds:
                se = [e for e in p16_arm2 if int(e["seed"]) == s]
                if se:
                    p16_seed_srs.append(100.0 * sum(1 for e in se if e["success"]) / len(se))
                    p16_tx_kbps.append(float(np.mean([e["tx_kbps"] for e in se])))
                    p16_hz.append(float(statistics.median([e["median_ugv_control_hz"] for e in se])))
            n_p16_succ = sum(1 for e in p16_arm2 if e["success"])
            pq16_arm2_summary = {
                "num_episodes": len(p16_arm2),
                "num_successes": int(n_p16_succ),
                "per_seed_sr_pct": [round(v, 2) for v in p16_seed_srs],
                "sr_pct": _mean_std_ddof1(p16_seed_srs),
                "sr_wilson_ci95_pct": _wilson_ci_95_pct(n_p16_succ, len(p16_arm2)),
                "sr_clopper_pearson_ci95_pct": _clopper_pearson_ci_95_pct(n_p16_succ, len(p16_arm2)),
                "sr_bootstrap_ci95_pct": _bootstrap_ci_95(p16_seed_srs, n_resamples=10_000, seed=2029),
                "tx_kbps": _mean_std_ddof1(p16_tx_kbps),
                "median_ugv_control_hz": _mean_std_ddof1(p16_hz),
            }

    # Per-condition and per-embodiment breakdown (PQ-8)
    per_condition: Dict[str, Any] = {}
    for cond in conditions:
        per_condition[cond] = {}
        for arm in FIVE_ARM_CAUSAL_PROTOCOL:
            ce = [e for e in pq8_eps if e["condition_id"] == cond and e["causal_arm"] == arm]
            if not ce:
                continue
            s_vals = [
                100.0 * sum(1 for e in ce if int(e["seed"]) == s and e["success"])
                / max(1, sum(1 for e in ce if int(e["seed"]) == s))
                for s in seeds
                if any(int(e["seed"]) == s for e in ce)
            ]
            per_condition[cond][arm] = _mean_std_ddof1(s_vals)

    per_embodiment: Dict[str, Any] = {}
    for emb in embodiments:
        per_embodiment[emb] = {}
        for arm in FIVE_ARM_CAUSAL_PROTOCOL:
            ee = [e for e in pq8_eps if e["embodiment_id"] == emb and e["causal_arm"] == arm]
            if not ee:
                continue
            s_vals = [
                100.0 * sum(1 for e in ee if int(e["seed"]) == s and e["success"])
                / max(1, sum(1 for e in ee if int(e["seed"]) == s))
                for s in seeds
                if any(int(e["seed"]) == s for e in ee)
            ]
            per_embodiment[emb][arm] = _mean_std_ddof1(s_vals)

    # Pull metadata, non-empty async worker benchmark, retrieval probe & AST check across shards
    meta_ref = loaded_shards[0]
    arm2_pq8_median_hz = float(statistics.median(
        float(e["median_ugv_control_hz"]) for e in pq8_eps if e["causal_arm"] == arm2_key
    ))
    arm2_pq16_median_hz = float(statistics.median(
        float(e["median_ugv_control_hz"]) for e in pq16_eps
    ))

    arm2_sr_mean = per_arm_summary[arm2_key]["sr_pct"]["mean"]
    delta_causal_mean = delta_causal_stats["mean"]
    seed_ci_width = delta_causal_boot["ci95_width"]
    ep_ci_width = ep_delta_boot["ci95_width"]
    async_bench = next((s["async_worker_benchmark"] for s in loaded_shards if s.get("async_worker_benchmark")), {})
    async_ok = bool(async_bench.get("passes_20hz_gate", False))

    gates = {
        "node_023_control_hz_ge_20": {
            "arm2_pq8_median_control_hz": arm2_pq8_median_hz,
            "arm2_pq16_median_control_hz": arm2_pq16_median_hz,
            "observed_async_worker_hz": async_bench.get("median_ugv_control_hz"),
            "threshold": 20.0,
            "passed": bool(arm2_pq8_median_hz >= 20.0 and arm2_pq16_median_hz >= 20.0 and async_ok),
        },
        "node_023_arm2_sr_ge_90pct": {
            "observed_pct": arm2_sr_mean,
            "threshold_pct": 90.0,
            "passed": bool(arm2_sr_mean >= 90.0),
        },
        "node_023_delta_causal_ge_75pp": {
            "observed_pp": delta_causal_mean,
            "threshold_pp": 75.0,
            "passed": bool(delta_causal_mean >= 75.0),
        },
        "node_025_5seed_statistical_evidence": {
            "num_eval_seeds": len(seeds),
            "arm2_wilson_ci95_lo_pct": per_arm_summary[arm2_key]["sr_wilson_ci95_pct"]["ci95_lo"],
            "arm2_clopper_pearson_ci95_lo_pct": per_arm_summary[arm2_key]["sr_clopper_pearson_ci95_pct"]["ci95_lo"],
            "paired_sign_flip_pvalue": delta_causal_pval,
            "note": (
                "Percentile bootstrap on all-100% samples degenerates to [100, 100] (0 width) and is NOT used as "
                "a sample-sufficiency gate; binomial uncertainty is reported via Wilson and Clopper-Pearson CIs "
                "(e.g., 30/30 -> Wilson [88.65%, 100%], Clopper-Pearson [88.43%, 100%])."
            ),
            "wilson_lo_threshold_pct": 80.0,
            "passed": bool(
                len(seeds) >= 5
                and len(pq8_eps) == 150
                and len(pq16_eps) == 30
                and per_arm_summary[arm2_key]["sr_wilson_ci95_pct"]["ci95_lo"] >= 80.0
            ),
        },
    }
    all_gates_passed = all(g["passed"] for g in gates.values())

    report: Dict[str, Any] = {
        "schema_version": "u_physreuse_node023_node025_e2e_5seed_v1",
        "experiment": "Stage 2 Branch B: End-to-End Full-Pipeline Merge (node_023) + 5-Seed 5-Arm Causal Lock (node_025)",
        "seeds": seeds,
        "eval_seeds": seeds,
        "train_seeds": sorted({int(s.get("train_seed", 0)) for s in loaded_shards}),
        "seed_protocol_note": (
            "Independent training stability requires distinct train_seeds; varying eval_seeds under a single "
            "train_seed=0 measures perturbation stability of a frozen trained system."
        ),
        "sensor_domain": "sim_rendered_sensor",
        "is_real_world_field_data": False,
        "evidence_tier": "sim_closed_loop_control",
        "embodiments": embodiments,
        "conditions": conditions,
        "total_episodes": len(all_episodes),
        "pq8_episodes": len(pq8_eps),
        "pq16_episodes": len(pq16_eps),
        "gates": gates,
        "all_gates_passed": all_gates_passed,
        "causal_contrast_arm2_minus_arm3_pq8": {
            "per_seed_pp": [round(v, 2) for v in delta_causal_per_seed],
            "mean_std_ddof1_pp": delta_causal_stats,
            "seed_bootstrap_ci95_pp": delta_causal_boot,
            "episode_paired_bootstrap_ci95_pp": ep_delta_boot,
            "exact_paired_sign_flip_pvalue": delta_causal_pval,
        },
        "per_arm_pq8_summary": per_arm_summary,
        "arm2_pq16_summary": pq16_arm2_summary,
        "per_condition_pq8": per_condition,
        "per_embodiment_pq8": per_embodiment,
        "async_worker_benchmark": async_bench,
        "site004_zero_shot_retrieval_probe": meta_ref.get("site004_zero_shot_retrieval_probe"),
        "provenance": {
            "runner_sha256": aggregator_runner_sha,
            "bridge_sha256": aggregator_bridge_sha,
            "channel_sha256": aggregator_channel_sha,
            "shard_runner_sha256": next(iter(shard_runner_shas)),
            "shard_bridge_sha256": next(iter(shard_bridge_shas)),
            "shard_channel_sha256": next(iter(shard_channel_shas)),
            "prod_checkpoint": meta_ref.get("provenance", {}).get("prod_checkpoint"),
            "adapter_fit": meta_ref.get("provenance", {}).get("adapter_fit"),
            "policy_finetune": meta_ref.get("provenance", {}).get("policy_finetune"),
            "ast_zero_gt_audit": meta_ref.get("provenance", {}).get("ast_zero_gt_audit"),
            "input_shards": shard_provenance,
        },
    }

    _atomic_write_json(out_json, report, "node023_node025 aggregate JSON")
    md_text = _render_markdown_report(report)
    _atomic_write_text(out_md, md_text, "node023_node025 aggregate Markdown")
    return report


def _render_markdown_report(report: Dict[str, Any]) -> str:
    seeds = report["seeds"]
    g = report["gates"]
    dc = report["causal_contrast_arm2_minus_arm3_pq8"]
    control_gate = g["node_023_control_hz_ge_20"]
    stat_gate = g["node_025_5seed_statistical_evidence"]
    lines = [
        "# Stage 2 Branch B (`node_023` + `node_025`): Simulation End-to-End Pipeline & 5-Arm Causal Evaluation",
        "",
        f"- **Evidence Tier**: `{report.get('evidence_tier', 'sim_closed_loop_control')}` (`sensor_domain={report.get('sensor_domain', 'sim_rendered_sensor')}`, `is_real_world_field_data={report.get('is_real_world_field_data', False)}`)",
        f"- **Eval Perturbation Seeds**: `{seeds}` | **Train Seeds**: `{report.get('train_seeds', [0])}` (`{report['total_episodes']}` 200 Hz MuJoCo + Chrono 10.0.0 SCM episodes: `{report['pq8_episodes']}` PQ-8 across 5 arms [`30` eps/arm] + `{report['pq16_episodes']}` PQ-16)",
        f"- **Seed Note**: {report.get('seed_protocol_note', '')}",
        f"- **Embodiments**: `{report['embodiments']}`",
        f"- **Conditions**: `{report['conditions']}` (`vision_hz = 12.0`, common `tx_hz = 5.0` Markov clock)",
        f"- **All Gates Passed**: **`{report['all_gates_passed']}`**",
        "",
        "## Pass Gates (`node_023` + `node_025`)",
        "",
        "| Gate | Observed | Threshold | Status |",
        "| :--- | ---: | ---: | :---: |",
        f"| UGV control sub-loop rate | Arm 2 PQ-8 `{control_gate['arm2_pq8_median_control_hz']:.2f} Hz`, "
        f"Arm 2 PQ-16 `{control_gate['arm2_pq16_median_control_hz']:.2f} Hz`, "
        f"async `{control_gate['observed_async_worker_hz']} Hz` | `>= 20.0 Hz` | "
        f"`{'PASS' if control_gate['passed'] else 'FAIL'}` |",
        f"| Arm 2 (`PQ-8` 20 B/reg) SR | `{g['node_023_arm2_sr_ge_90pct']['observed_pct']:.2f}%` | `>= 90.0%` | `{'PASS' if g['node_023_arm2_sr_ge_90pct']['passed'] else 'FAIL'}` |",
        f"| `Delta_causal (Arm 2 - Arm 3)` | `+{g['node_023_delta_causal_ge_75pp']['observed_pp']:.2f} pp` (`p = {dc['exact_paired_sign_flip_pvalue']}`) | `>= +75.0 pp` | `{'PASS' if g['node_023_delta_causal_ge_75pp']['passed'] else 'FAIL'}` |",
        f"| Binomial Wilson 95% CI Lower Bound (`n=30`) | Wilson lo `{stat_gate['arm2_wilson_ci95_lo_pct']:.2f}%` (Clopper-Pearson lo `{stat_gate['arm2_clopper_pearson_ci95_lo_pct']:.2f}%`) | `>= 80.0%` | `{'PASS' if stat_gate['passed'] else 'FAIL'}` |",
        "",
        "## 5-Arm Causal Protocol (`PQ-8`, `20 B/reg`, Isaac RTX `site_004` Rendered LWIR -> OpenCLIP ViT-B/32 -> Phase 2 UC-WM + Store)",
        "",
        "| Causal Arm | SR (% ± std) | Wilson 95% CI (%) | Natural Fail (%) | Safety Viol (%) | Telemetry Slip | Return | Control Sub-Loop Hz | Tx kbps |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm, st in report["per_arm_pq8_summary"].items():
        wci = st["sr_wilson_ci95_pct"]
        natural_fail = st.get("natural_dynamics_failure_pct", 0.0)
        safety_viol = st.get("safety_constraint_violation_pct", 0.0)
        natural_fail_text = "N/A" if natural_fail is None else f"{natural_fail:.2f}"
        safety_viol_text = "N/A" if safety_viol is None else f"{safety_viol:.2f}"
        lines.append(
            f"| `{arm}` | `{st['sr_pct']['mean']:.2f} ± {st['sr_pct']['std']:.2f}` | `[{wci['ci95_lo']:.2f}, {wci['ci95_hi']:.2f}]` | "
            f"`{natural_fail_text}` | `{safety_viol_text}` | "
            f"`{st.get('telemetry_peak_slip_mean', 0.0):.3f}` | `{st.get('episode_return_mean', 0.0):.2f}` | "
            f"`{st['median_ugv_control_hz']['mean']:.1f}` | `{st['tx_kbps']['mean']:.2f}` |"
        )
    if report.get("arm2_pq16_summary"):
        p16 = report["arm2_pq16_summary"]
        ci16 = p16["sr_bootstrap_ci95_pct"]
        lines.extend(
            [
                "",
                "## `PQ-16` (`30 B/reg`, `1.50 KB @ 50 reg`) Arm 2 Verification",
                "",
                f"- **Arm 2 (`PQ-16`) SR**: `{p16['sr_pct']['mean']:.2f} ± {p16['sr_pct']['std']:.2f}%` "
                f"(95% Boot CI `[{ci16['ci95_lo']:.2f}, {ci16['ci95_hi']:.2f}]%`, `tx_kbps = {p16['tx_kbps']['mean']:.2f}`, "
                f"`control_hz = {p16['median_ugv_control_hz']['mean']:.1f} Hz`)",
            ]
        )
    lines.extend(
        [
            "",
            "## Disjoint `site_004` Zero-Shot Retrieval Separation (`PQ-8`)",
            "",
        ]
    )
    probe = report.get("site004_zero_shot_retrieval_probe") or {}
    if probe:
        lines.append(
            f"- Trap 1 (Shrub - Sedge): `+{probe.get('trap1_fail_gap', 0.0):.3f}`, "
            f"Trap 2 (Mud - Crust): `+{probe.get('trap2_fail_gap', 0.0):.3f}`, "
            f"Trap 3 (Scree - Gravel): `+{probe.get('trap3_fail_gap', 0.0):.3f}`"
        )
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 2 Branch B (node_023 + node_025) E2E 5-Arm 5-Seed Runner")
    p.add_argument("--fit-adapters-only", action="store_true", help="Fit disjoint train-site PQ-8/PQ-16 adapters & warm-started policy only.")
    p.add_argument("--force-refit", action="store_true", help="Force refitting adapters and policy even if cached.")
    p.add_argument("--smoke", action="store_true", help="Fast 1-seed smoke check on sc2i_agv_4wd4ws + nominal_35m.")
    p.add_argument("--seeds", type=int, nargs="+", default=[0], help="Evaluation perturbation seed list (e.g. 0 1 2 3 4).")
    p.add_argument(
        "--train-seed",
        type=int,
        default=0,
        help="Independent training seed for adapter fitting & DiT-CFM corridor fine-tuning (default: 0; vary across runs for multi-train-seed stability).",
    )
    p.add_argument("--conditions", type=str, nargs="+", default=list(CANONICAL_GRIFFIN_CONDITIONS), help="Griffin conditions.")
    p.add_argument("--embodiments", type=str, nargs="+", default=list(EVAL_EMBODIMENTS), help="Embodiments to evaluate.")
    p.add_argument("--include-pq16-arm2", action="store_true", default=True, help="Also run Arm 2 with PQ-16 (30 B/reg).")
    p.add_argument("--no-pq16-arm2", dest="include_pq16_arm2", action="store_false")
    p.add_argument("--skip-async-bench", action="store_true", help="Skip AsyncVisionPQWorker benchmark on secondary shards.")
    p.add_argument("--aggregate-seed-files", type=str, nargs="+", default=None, help="Aggregate shard JSONs into official 5-seed report.")
    p.add_argument("--out-json", type=str, default=None, help="Output JSON path (under NAS).")
    p.add_argument("--out-md", type=str, default=str(DEFAULT_REPORT_MD), help="Output Markdown path (under NAS, for aggregation).")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    nice_val = _enforce_cpu_niceness(10)
    args = _parse_args(argv)
    torch.set_num_threads(max(1, int(os.environ.get("NODE023_TORCH_THREADS", "1"))))

    if args.aggregate_seed_files:
        out_json = Path(args.out_json) if args.out_json else DEFAULT_REPORT_JSON
        rep = aggregate_seed_reports(
            seed_files=[Path(f) for f in args.aggregate_seed_files],
            out_json=out_json,
            out_md=Path(args.out_md),
        )
        print(
            json.dumps(
                {
                    "status": "aggregated",
                    "nice": nice_val,
                    "all_gates_passed": rep["all_gates_passed"],
                    "gates": rep["gates"],
                    "out_json": str(out_json.resolve()),
                    "out_md": str(Path(args.out_md).resolve()),
                },
                indent=2,
                allow_nan=False,
            )
        )
        return 0

    if args.smoke:
        seeds = [int(args.seeds[0])]
        embodiments = ["sc2i_agv_4wd4ws"]
        conditions = ["nominal_35m"]
        out_json = Path(args.out_json) if args.out_json else DEFAULT_SMOKE_JSON
    else:
        seeds = [int(s) for s in args.seeds]
        embodiments = list(args.embodiments)
        conditions = list(args.conditions)
        seed_suffix = "_".join(str(s) for s in seeds)
        out_json = Path(args.out_json) if args.out_json else (
            SCRATCH_ROOT / "u_physreuse_tmp" / f"node023_shard_seeds_{seed_suffix}.json"
        )
        if out_json.resolve() == DEFAULT_REPORT_JSON.resolve():
            raise ValueError("Episode shards cannot overwrite the official aggregate report")

    # AST zero-GT & arm-blind self-audit before running any episode
    ast_audit = verify_controller_zero_gt(Path(__file__).resolve())

    # Load real A100 Phase 2 production checkpoint + experience_store.npz
    prod_ckpt_sha = _sha256_file(DEFAULT_PROD_CKPT)
    prod_store_sha = _sha256_file(DEFAULT_PROD_STORE)
    stack = load_phase2_stack_from_checkpoint(DEFAULT_PROD_CKPT)

    train_seed = int(args.train_seed)
    pq8_ckpt_for_seed = (
        DEFAULT_ADAPTER_PQ8_CKPT
        if train_seed == 0
        else DEFAULT_ADAPTER_PQ8_CKPT.with_name(f"clip_vit_b32_pq8_trainseed{train_seed}.pt")
    )
    pq16_ckpt_for_seed = (
        DEFAULT_ADAPTER_PQ16_CKPT
        if train_seed == 0
        else DEFAULT_ADAPTER_PQ16_CKPT.with_name(f"clip_vit_b32_pq16_trainseed{train_seed}.pt")
    )
    policy_ckpt_for_seed = (
        DEFAULT_POLICY_FINETUNED_CKPT
        if train_seed == 0
        else DEFAULT_POLICY_FINETUNED_CKPT.with_name(f"dit_cfm_corridor_warmstart_trainseed{train_seed}.pt")
    )

    # Fit/reuse disjoint training-site (`site_000..site_003`) CLIP -> PQ-8 & PQ-16 adapters
    adapter_meta = fit_and_save_disjoint_vision_adapters(
        stack=stack,
        pq8_ckpt_path=pq8_ckpt_for_seed,
        pq16_ckpt_path=pq16_ckpt_for_seed,
        backbone_name="clip_vit_b32",
        epochs=180,
        lr=3e-3,
        seed=train_seed,
        force_refit=bool(args.force_refit),
    )

    # Warm-start DiT-CFM from production checkpoint (keeping A100 UC-WM, experience_store, proprio_encoder, ARN frozen)
    guider, policy_meta = load_or_finetune_prod_policy(
        stack=stack,
        prod_ckpt_path=DEFAULT_PROD_CKPT,
        policy_ckpt_path=policy_ckpt_for_seed,
        seed=train_seed,
        force_refit=bool(args.force_refit),
    )

    # Build strictly disjoint eval-site (`site_004`) bridges from saved checkpoints
    obs_eval = AerialNadirImageObserver(split="eval", site_id=EVAL_ISAAC_SITE)
    bridge_pq8 = LiveVisionPQBridge(
        backbone_name="clip_vit_b32",
        codec_mode="pq8",
        observer=obs_eval,
        modality="lwir",
        untrained_random=False,
        allow_remote_download=False,
        device="cpu",
        adapter_checkpoint=pq8_ckpt_for_seed,
        seed=train_seed,
    )
    bridge_pq16 = LiveVisionPQBridge(
        backbone_name="clip_vit_b32",
        codec_mode="pq16",
        observer=obs_eval,
        modality="lwir",
        untrained_random=False,
        allow_remote_download=False,
        device="cpu",
        adapter_checkpoint=pq16_ckpt_for_seed,
        seed=train_seed,
    )

    probe_pq8 = probe_disjoint_site004_retrieval_separation(bridge_pq8, stack)
    probe_pq16 = probe_disjoint_site004_retrieval_separation(bridge_pq16, stack)

    if args.fit_adapters_only:
        summary = {
            "status": "fit_adapters_only_complete",
            "nice": nice_val,
            "ast_zero_gt_audit": ast_audit,
            "adapter_fit": adapter_meta,
            "policy_finetune": policy_meta,
            "site004_probe_pq8": probe_pq8,
            "site004_probe_pq16": probe_pq16,
        }
        print(json.dumps(summary, indent=2, allow_nan=False))
        return 0

    async_bench: Dict[str, Any] = {}
    if not args.skip_async_bench:
        async_bench = run_async_worker_concurrency_benchmark(
            bridge=bridge_pq8,
            stack=stack,
            guider=guider,
            num_control_ticks=60 if args.smoke else 100,
            seed=int(args.seeds[0]),
        )

    scene = UniversalSceneSpec.load_json(DEFAULT_SCENE_JSON)
    # Pre-instantiate MuJoCo environments once per embodiment (retry briefly if another worker refreshes shared PNG)
    envs: Dict[str, CrossUmweltMuJoCoEnv] = {}
    for emb_id in embodiments:
        xml_path = base_bench._ensure_mjcf_path(scene, emb_id)
        for attempt in range(5):
            try:
                envs[emb_id] = CrossUmweltMuJoCoEnv(xml_path, scene, embodiment_id=emb_id)
                break
            except ValueError:
                if attempt == 4:
                    raise
                time.sleep(0.5)

    episodes: List[Dict[str, Any]] = []
    t_run_start = time.perf_counter()

    for seed in seeds:
        for cond_name in conditions:
            for emb_id in embodiments:
                env = envs[emb_id]
                g_cfg = _griffin_config_for_name(cond_name, seed=_stable_seed(seed, emb_id, cond_name, "griffin"))
                for arm in FIVE_ARM_CAUSAL_PROTOCOL:
                    ep = run_e2e_episode(
                        env=env,
                        scene=scene,
                        bridge=bridge_pq8,
                        stack=stack,
                        guider=guider,
                        embodiment_id=emb_id,
                        causal_arm=arm,
                        griffin_cfg=g_cfg,
                        seed=seed,
                        drift_enabled=True,
                        vision_hz=12.0,
                        tx_hz=5.0,
                        control_dt=0.05,
                    )
                    episodes.append(ep)
                    print(
                        f"[seed={seed} {cond_name:11s} {emb_id:15s} pq8  {arm:28s}] "
                        f"sr={int(ep['success'])} cat={int(ep['catastrophic'])} x={ep['final_x_m']:5.1f}m "
                        f"hz={ep['median_ugv_control_hz']:5.1f} tx={ep['tx_kbps']:5.2f}kbps wall={ep['wall_time_s']:5.1f}s",
                        flush=True,
                    )

                if args.include_pq16_arm2:
                    ep16 = run_e2e_episode(
                        env=env,
                        scene=scene,
                        bridge=bridge_pq16,
                        stack=stack,
                        guider=guider,
                        embodiment_id=emb_id,
                        causal_arm=FIVE_ARM_CAUSAL_PROTOCOL[1],
                        griffin_cfg=g_cfg,
                        seed=seed,
                        drift_enabled=True,
                        vision_hz=12.0,
                        tx_hz=5.0,
                        control_dt=0.05,
                    )
                    episodes.append(ep16)
                    print(
                        f"[seed={seed} {cond_name:11s} {emb_id:15s} pq16 {ep16['causal_arm']:28s}] "
                        f"sr={int(ep16['success'])} cat={int(ep16['catastrophic'])} x={ep16['final_x_m']:5.1f}m "
                        f"hz={ep16['median_ugv_control_hz']:5.1f} tx={ep16['tx_kbps']:5.2f}kbps wall={ep16['wall_time_s']:5.1f}s",
                        flush=True,
                    )

    payload = {
        "schema_version": "u_physreuse_node023_e2e_shard_v1",
        "smoke": bool(args.smoke),
        "nice": nice_val,
        "elapsed_sec": round(time.perf_counter() - t_run_start, 3),
        "seeds": seeds,
        "eval_seeds": seeds,
        "train_seed": train_seed,
        "sensor_domain": "sim_rendered_sensor",
        "is_real_world_field_data": False,
        "evidence_tier": "sim_closed_loop_control",
        "conditions": conditions,
        "embodiments": embodiments,
        "num_episodes": len(episodes),
        "async_worker_benchmark": async_bench,
        "site004_zero_shot_retrieval_probe": probe_pq8,
        "site004_zero_shot_retrieval_probe_pq16": probe_pq16,
        "provenance": {
            "runner_sha256": _sha256_file(Path(__file__).resolve()),
            "bridge_sha256": _sha256_file(PROJECT_ROOT / "u_physreuse" / "eval" / "live_vision_pq_bridge.py"),
            "channel_sha256": _sha256_file(PROJECT_ROOT / "u_physreuse" / "eval" / "gilbert_elliott_channel.py"),
            "prod_checkpoint": {
                "ckpt_path": str(DEFAULT_PROD_CKPT),
                "ckpt_sha256": prod_ckpt_sha,
                "store_path": str(DEFAULT_PROD_STORE),
                "store_sha256": prod_store_sha,
            },
            "adapter_fit": adapter_meta,
            "policy_finetune": policy_meta,
            "ast_zero_gt_audit": ast_audit,
        },
        "episodes": episodes,
    }
    written = _atomic_write_json(out_json, payload, "node023 shard JSON")
    print(f"Wrote shard report ({len(episodes)} episodes) -> {written}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
